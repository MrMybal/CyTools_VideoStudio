"""Separable, antialiased resizing on CUDA. No AI model or scratch video."""
from __future__ import annotations

from ..i18n import tr
import numpy as np


def _bilinear(d):
    return 1-np.abs(d)


def _bicubic(d):
    # Catmull-Rom: the same curve as the native engine's resize pass.
    a = np.abs(d)
    return np.where(a <= 1, 1.5*a**3-2.5*a**2+1, -.5*a**3+2.5*a**2-4*a+2)


def _lanczos(d):
    return np.sinc(d)*np.sinc(d/3)


# Filter radius in source pixels, and its curve.
FILTERS = {"bilinear": (1, _bilinear), "bicubic": (2, _bicubic), "lanczos": (3, _lanczos)}


def resize_weights(input_size, output_size, method="lanczos"):
    """Pixel-centred resampling; widen the filter when reducing an image."""
    if input_size == output_size:
        return np.arange(input_size, dtype=np.int32)[:, None], np.ones((input_size, 1), np.float32)
    reach, curve = FILTERS[method]
    scale = input_size / output_size
    support = max(1., scale)
    centres = (np.arange(output_size, dtype=np.float64)+.5)*scale-.5
    radius = reach*support
    taps = int(np.ceil(2*radius))+1
    positions = np.floor(centres-radius).astype(np.int32)[:, None]+1+np.arange(taps, dtype=np.int32)
    distance = (centres[:, None]-positions)/support
    weights = curve(distance)
    weights[np.abs(distance)>=reach] = 0
    # Ignore taps beyond the image, then renormalise (also preserves flat colour).
    weights[(positions<0) | (positions>=input_size)] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    return np.clip(positions, 0, input_size-1).astype(np.int32), weights.astype(np.float32)


KERNELS = r'''
extern "C" __global__ void resize_horizontal(const float* src, float* dst,
    const int* indices, const float* weights, int iw, int ih, int ow, int taps) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=3*ih*ow)return;
    int x=i%ow, row=i/ow;
    float value=0.f;
    for(int t=0;t<taps;t++)value+=src[row*iw+indices[x*taps+t]]*weights[x*taps+t];
    dst[i]=value;
}
extern "C" __global__ void resize_vertical(const float* src, float* dst,
    const int* indices, const float* weights, int iw, int ih, int oh, int taps) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=3*oh*iw)return;
    int x=i%iw, y=(i/iw)%oh, c=i/(iw*oh);
    float value=0.f;
    for(int t=0;t<taps;t++)value+=src[(c*ih+indices[y*taps+t])*iw+x]*weights[y*taps+t];
    dst[i]=value;
}
extern "C" __global__ void packed_horizontal(const unsigned char* src, float* dst,
    const int* indices, const float* weights, int full_width, int sx, int sy,
    int iw, int ih, int ow, int taps) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=ih*ow)return;
    int x=i%ow,y=i/ow,n=ih*ow;
    float r=0.f,g=0.f,b=0.f;
    for(int t=0;t<taps;t++) {
        int p=((y+sy)*full_width+sx+indices[x*taps+t])*3;
        float w=weights[x*taps+t];
        r+=(src[p]/255.f)*w;g+=(src[p+1]/255.f)*w;b+=(src[p+2]/255.f)*w;
    }
    dst[i]=r;dst[n+i]=g;dst[2*n+i]=b;
}
extern "C" __global__ void packed_vertical(const float* src, unsigned char* dst,
    const int* indices, const float* weights, int iw, int ih, int oh, int taps,
    int full_width, int dx, int dy) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=oh*iw)return;
    int x=i%iw,y=i/iw,n=iw*ih;
    float r=0.f,g=0.f,b=0.f;
    for(int t=0;t<taps;t++) {
        int p=indices[y*taps+t]*iw+x;float w=weights[y*taps+t];
        r+=src[p]*w;g+=src[n+p]*w;b+=src[2*n+p]*w;
    }
    int p=((y+dy)*full_width+x+dx)*4;
    dst[p]=(unsigned char)(fminf(1.f,fmaxf(0.f,r))*255.f);
    dst[p+1]=(unsigned char)(fminf(1.f,fmaxf(0.f,g))*255.f);
    dst[p+2]=(unsigned char)(fminf(1.f,fmaxf(0.f,b))*255.f);
    dst[p+3]=255;
}
'''


class ResizeEngine:
    def __init__(self, backend, source_size, target_size, method="lanczos"):
        self.backend = backend
        self.cp = backend.cp
        self.iw, self.ih = source_size
        self.ow, self.oh = target_size
        self.horizontal = self.cp.RawKernel(KERNELS, "resize_horizontal")
        self.vertical = self.cp.RawKernel(KERNELS, "resize_vertical")
        self.packed_horizontal = self.cp.RawKernel(KERNELS, "packed_horizontal")
        self.packed_vertical = self.cp.RawKernel(KERNELS, "packed_vertical")
        self.xi, self.xw = (self.cp.asarray(a) for a in resize_weights(self.iw, self.ow, method))
        self.yi, self.yw = (self.cp.asarray(a) for a in resize_weights(self.ih, self.oh, method))
        self.intermediate = self.cp.empty((3, self.ih, self.ow), self.cp.float32)
        self.output = None

    def __enter__(self): return self

    def __exit__(self, *exc): pass

    def run_frame(self, frame):
        if frame.shape != (3, self.ih, self.iw):
            raise ValueError(tr('La résolution source du redimensionnement a changé.'))
        if (self.iw, self.ih) == (self.ow, self.oh): return frame
        if self.output is None:
            self.output = self.cp.empty((3, self.oh, self.ow), self.cp.float32)
        stream = self.backend._stream
        n = 3*self.ih*self.ow
        self.horizontal(((n+255)//256,), (256,), (frame, self.intermediate, self.xi, self.xw,
            np.int32(self.iw), np.int32(self.ih), np.int32(self.ow), np.int32(self.xw.shape[1])), stream=stream)
        n = 3*self.oh*self.ow
        self.vertical(((n+255)//256,), (256,), (self.intermediate, self.output, self.yi, self.yw,
            np.int32(self.ow), np.int32(self.ih), np.int32(self.oh), np.int32(self.yw.shape[1])), stream=stream)
        return self.output

    def run_packed(self, source, output, input_width, output_width, sx, sy, dx, dy):
        """Same weights; fuse RGB unpacking and RGBA output packing.

        Avoid materialising the full-resolution float RGB image before NVENC.
        Eye offsets keep the filter support inside each eye independently.
        """
        ints=lambda *values: tuple(np.int32(v) for v in values)
        n=self.ih*self.ow
        self.packed_horizontal(((n+255)//256,), (256,),
            (source,self.intermediate,self.xi,self.xw,*ints(input_width,sx,sy,
                self.iw,self.ih,self.ow,self.xw.shape[1])),stream=self.backend._stream)
        n=self.oh*self.ow
        self.packed_vertical(((n+255)//256,), (256,),
            (self.intermediate,output,self.yi,self.yw,*ints(self.ow,self.ih,self.oh,
                self.yw.shape[1],output_width,dx,dy)),stream=self.backend._stream)
