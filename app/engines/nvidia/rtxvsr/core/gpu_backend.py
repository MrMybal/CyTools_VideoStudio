"""GPU array backend for moving frames in and out of the VFX SDK.

The SDK only speaks DLPack, so any DLPack-capable CUDA array library works.
CuPy is the default because it costs roughly 500 MB in a frozen build against
~2.5 GB for torch (see docs/PHASE0_SPIKE.md); torch is kept as a fallback for
environments that already have it.

Everything here operates on a single frame: shape (3, H, W), float32, [0, 1],
which is exactly what ``VideoSuperRes.run`` requires.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from abc import ABC, abstractmethod

import numpy as np

LOGGER = logging.getLogger(__name__)


class GpuBackend(ABC):
    """Frame transfer and the few elementwise ops the pipeline needs."""

    name: str
    supports_frame_packing = False

    @abstractmethod
    def from_rgb24(self, buf: bytes, height: int, width: int):
        """Raw interleaved rgb24 bytes -> (3, H, W) float32 [0, 1] on GPU."""

    @abstractmethod
    def to_rgb24(self, frame) -> bytes:
        """(3, H, W) float32 [0, 1] on GPU -> raw interleaved rgb24 bytes."""

    @abstractmethod
    def from_dlpack_copy(self, capsule):
        """Copy out of an SDK-owned DLPack capsule immediately (required)."""

    @abstractmethod
    def resize_bicubic(self, frame, height: int, width: int):
        """Resample to an exact size, for the >15360 px hybrid fallback."""

    @abstractmethod
    def channel_means(self, frame) -> tuple[float, float, float]:
        """Mean of each RGB channel, sampled, for the integrity check."""

    @abstractmethod
    def all_finite(self, frame) -> bool:
        """False if the frame contains NaN or infinity."""

    @abstractmethod
    def synchronize(self) -> None:
        """Block until queued GPU work completes."""

    @property
    def stream_ptr(self) -> int:
        """Stream handle to hand to ``VideoSuperRes.run``; 0 is the default stream."""
        return 0

    def free_memory(self) -> None:
        """Release cached device memory. Best effort."""


# Sampling stride target for the integrity check: the SDK failure kills a whole
# channel, so ~512x512 samples detect it without materialising a 16K-sized mask.
_SAMPLE_TARGET = 512


def _strides(height: int, width: int) -> tuple[int, int]:
    return max(1, height // _SAMPLE_TARGET), max(1, width // _SAMPLE_TARGET)


class CupyBackend(GpuBackend):
    name = "cupy"
    supports_frame_packing = True

    def __init__(self, device: int = 0) -> None:
        root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
        cache = root / ".cache" / "cupy"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("CUPY_CACHE_DIR", str(cache))
        import importlib.util
        runtime_spec = importlib.util.find_spec("nvidia.cuda_runtime")
        if runtime_spec and runtime_spec.submodule_search_locations:
            os.environ.setdefault("CUDA_PATH", next(iter(runtime_spec.submodule_search_locations)))
        import cupy as cp

        self.cp = cp
        self.device = cp.cuda.Device(device)
        self.device.use()
        # VFX 1.3 can return zeroed images on a non-default stream even when
        # NvVFX_Run succeeds. The decode/encode stages still overlap on CPU;
        # transfers, inference and DLPack copies share CUDA's default stream.
        self._stream = cp.cuda.Stream.null
        self._pinned: dict[int, np.ndarray] = {}
        self._input_rgb = None
        self._unpack_rgb = cp.RawKernel(r'''
        extern "C" __global__ void unpack_rgb(const unsigned char* src, float* dst,
            int full_width, int eye_width, int eye_height, int offset_x, int offset_y) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            int n = eye_width * eye_height;
            if (i >= n) return;
            int p = ((i / eye_width + offset_y) * full_width + i % eye_width + offset_x) * 3;
            dst[i] = src[p] / 255.0f;
            dst[n+i] = src[p+1] / 255.0f;
            dst[2*n+i] = src[p+2] / 255.0f;
        }''', 'unpack_rgb')
        self._pack_rgb = cp.RawKernel(r'''
        extern "C" __global__ void pack_rgb(const float* src, unsigned char* dst,
            int full_width, int eye_width, int eye_height, int offset_x, int offset_y) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            int n = eye_width * eye_height;
            if (i >= n) return;
            int p = ((i / eye_width + offset_y) * full_width + i % eye_width + offset_x) * 3;
            dst[p] = (unsigned char)(fminf(1.f, fmaxf(0.f, src[i])) * 255.f);
            dst[p+1] = (unsigned char)(fminf(1.f, fmaxf(0.f, src[n+i])) * 255.f);
            dst[p+2] = (unsigned char)(fminf(1.f, fmaxf(0.f, src[2*n+i])) * 255.f);
        }''', 'pack_rgb')
        self._pack_rgba = cp.RawKernel(r'''
        extern "C" __global__ void pack_rgba(const float* src, unsigned char* dst,
            int full_width, int eye_width, int eye_height, int offset_x, int offset_y) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            int n = eye_width * eye_height;
            if (i >= n) return;
            int p = ((i / eye_width + offset_y) * full_width + i % eye_width + offset_x) * 4;
            dst[p] = (unsigned char)(fminf(1.f, fmaxf(0.f, src[i])) * 255.f);
            dst[p+1] = (unsigned char)(fminf(1.f, fmaxf(0.f, src[n+i])) * 255.f);
            dst[p+2] = (unsigned char)(fminf(1.f, fmaxf(0.f, src[2*n+i])) * 255.f);
            dst[p+3] = 255;
        }''', 'pack_rgba')
        self._decode_nv12 = cp.RawKernel(r'''
        extern "C" __global__ void decode_nv12(const unsigned char* src, unsigned char* dst,
            int width, int height, int bt709, int full_range) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= width*height) return;
            int x=i%width, y=i/width;
            float luma=src[i];
            int uv=width*height+(y/2)*width+(x/2)*2;
            float u=src[uv]-128.f, v=src[uv+1]-128.f;
            float yy=full_range ? luma : (luma-16.f)*1.16438356f;
            float r=yy+v*(bt709 ? (full_range?1.5748f:1.79274107f) : (full_range?1.402f:1.59602678f));
            float g=yy-u*(bt709 ? (full_range?.187324f:.21324861f) : (full_range?.344136f:.39176229f))
                       -v*(bt709 ? (full_range?.468124f:.53290933f) : (full_range?.714136f:.81296764f));
            float b=yy+u*(bt709 ? (full_range?1.8556f:2.11240179f) : (full_range?1.772f:2.01723214f));
            dst[i*3]=(unsigned char)fminf(255.f,fmaxf(0.f,floorf(r+.5f)));
            dst[i*3+1]=(unsigned char)fminf(255.f,fmaxf(0.f,floorf(g+.5f)));
            dst[i*3+2]=(unsigned char)fminf(255.f,fmaxf(0.f,floorf(b+.5f)));
        }''', 'decode_nv12')
        self._rgba_to_nv12 = cp.RawKernel(r'''
        extern "C" __global__ void rgba_to_nv12(const unsigned char* src, unsigned char* dst, int width, int height) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            int n = width*height, half = width/2;
            if (i >= n + half*(height/2)) return;
            if (i < n) {
                const unsigned char* p = src + i*4;
                dst[i] = (unsigned char)(16.5f + .18258588f*p[0] + .61423059f*p[1] + .06200706f*p[2]);
                return;
            }
            int k = i-n;
            const unsigned char* a = src + ((k/half)*2*width + (k%half)*2)*4;
            const unsigned char* b = a + width*4;
            float r = (a[0]+a[4]+b[0]+b[4])*.25f, g = (a[1]+a[5]+b[1]+b[5])*.25f, c = (a[2]+a[6]+b[2]+b[6])*.25f;
            dst[n+k*2] = (unsigned char)(128.5f - .10064373f*r - .33857078f*g + .43921451f*c);
            dst[n+k*2+1] = (unsigned char)(128.5f + .43921451f*r - .39894216f*g - .04027235f*c);
        }''', 'rgba_to_nv12')
        self._input_nv12 = None

    def rgba_to_nv12(self, frame):
        """Limited-range BT.709, which NVENC's own RGB input does not produce."""
        height, width = frame.shape[:2]
        output = self.cp.empty((height*3//2, width), self.cp.uint8)
        total = width*height + (width//2)*(height//2)
        self._rgba_to_nv12(((total+255)//256,), (256,), (frame, output, np.int32(width), np.int32(height)), stream=self._stream)
        return output

    def nv12_to_rgb24(self, source, height, width, color_space="", color_range="", *, stream=None):
        stream = self._stream if stream is None else stream
        if isinstance(source, (bytes, bytearray, memoryview)):
            nbytes=height*width*3//2
            staging=self._pinned_buffer(nbytes)
            staging[:]=np.frombuffer(source,np.uint8,count=nbytes)
            if self._input_nv12 is None or self._input_nv12.size!=nbytes:
                self._input_nv12=self.cp.empty(nbytes,self.cp.uint8)
            self._input_nv12.set(staging,stream=stream)
            source=self._input_nv12
        output=self.cp.empty(height*width*3,self.cp.uint8)
        n=height*width
        self._decode_nv12(((n+255)//256,),(256,), (source,output,np.int32(width),np.int32(height),
            np.int32(color_space=="bt709"),np.int32(color_range=="pc")),stream=stream)
        return output

    def upload_rgb24(self, buf, height, width):
        nbytes = height * width * 3
        staging = self._pinned_buffer(nbytes)
        staging[:] = np.frombuffer(buf, np.uint8, count=nbytes)
        if self._input_rgb is None or self._input_rgb.size != nbytes:
            self._input_rgb = self.cp.empty(nbytes, self.cp.uint8)
        self._input_rgb.set(staging, stream=self._stream)
        return self._input_rgb

    def unpack_rgb_eye(self, packed, full_width, eye_width, eye_height, offset_x, offset_y):
        out = self.cp.empty((3, eye_height, eye_width), self.cp.float32)
        n = eye_width * eye_height
        self._unpack_rgb(((n+255)//256,), (256,), (packed, out,
            np.int32(full_width), np.int32(eye_width), np.int32(eye_height), np.int32(offset_x), np.int32(offset_y)), stream=self._stream)
        return out

    def pack_rgb_eye(self, frame, packed, full_width, eye_width, eye_height, offset_x, offset_y):
        n = eye_width * eye_height
        self._pack_rgb(((n+255)//256,), (256,), (frame, packed,
            np.int32(full_width), np.int32(eye_width), np.int32(eye_height), np.int32(offset_x), np.int32(offset_y)), stream=self._stream)

    def download_rgb24_buffer(self, packed):
        # Each queued frame owns its pinned allocation. CuPy's pinned pool
        # recycles it only after the encoder has dropped the last reference.
        memory = self.cp.cuda.alloc_pinned_memory(packed.nbytes)
        host = np.frombuffer(memory, np.uint8, count=packed.size)
        packed.get(out=host, stream=self._stream, blocking=True)
        return host

    def pack_rgba_eye(self, frame, packed, full_width, eye_width, eye_height, offset_x, offset_y):
        n = eye_width * eye_height
        self._pack_rgba(((n+255)//256,), (256,), (frame, packed,
            np.int32(full_width), np.int32(eye_width), np.int32(eye_height), np.int32(offset_x), np.int32(offset_y)), stream=self._stream)

    @property
    def stream_ptr(self) -> int:
        return int(self._stream.ptr)

    def _pinned_buffer(self, nbytes: int) -> np.ndarray:
        """Reuse a page-locked staging buffer per size; DMA needs pinned host memory."""
        buf = self._pinned.get(nbytes)
        if buf is None:
            mem = self.cp.cuda.alloc_pinned_memory(nbytes)
            buf = np.frombuffer(mem, dtype=np.uint8, count=nbytes)
            self._pinned[nbytes] = buf
        return buf

    def from_rgb24(self, buf: bytes, height: int, width: int):
        cp = self.cp
        nbytes = height * width * 3
        staging = self._pinned_buffer(nbytes)
        staging[:] = np.frombuffer(buf, dtype=np.uint8, count=nbytes)

        with self._stream:
            hwc = cp.empty((height, width, 3), dtype=cp.uint8)
            hwc.set(staging.reshape(height, width, 3), stream=self._stream)
            chw = cp.ascontiguousarray(hwc.transpose(2, 0, 1)).astype(cp.float32)
            chw /= 255.0
        self._stream.synchronize()
        return chw

    def to_rgb24(self, frame) -> bytes:
        cp = self.cp
        with self._stream:
            hwc = cp.clip(frame, 0.0, 1.0).transpose(1, 2, 0) * 255.0
            out = cp.ascontiguousarray(hwc).astype(cp.uint8)
        self._stream.synchronize()
        nbytes = int(out.nbytes)
        staging = self._pinned_buffer(nbytes)
        out.get(out=staging.reshape(out.shape), stream=self._stream)
        self._stream.synchronize()
        return staging.tobytes()

    def from_dlpack_copy(self, capsule):
        return self.cp.from_dlpack(capsule).copy()

    def resize_bicubic(self, frame, height: int, width: int):
        from cupyx.scipy.ndimage import zoom

        _, h, w = frame.shape
        if (h, w) == (height, width):
            return frame
        # Only ever used to grow past the verified 15360 px VSR limit, where
        # antialiasing is a no-op, so plain cubic interpolation is correct here.
        return zoom(frame, (1, height / h, width / w), order=3, mode="nearest")

    def channel_means(self, frame) -> tuple[float, float, float]:
        sy, sx = _strides(frame.shape[1], frame.shape[2])
        sample = frame[:, ::sy, ::sx]
        means = sample.mean(axis=(1, 2))
        return tuple(float(v) for v in means.get())  # type: ignore[return-value]

    def all_finite(self, frame) -> bool:
        sy, sx = _strides(frame.shape[1], frame.shape[2])
        return bool(self.cp.isfinite(frame[:, ::sy, ::sx]).all())

    def synchronize(self) -> None:
        self._stream.synchronize()

    def free_memory(self) -> None:
        self.cp.get_default_memory_pool().free_all_blocks()


class TorchBackend(GpuBackend):
    name = "torch"

    def __init__(self, device: int = 0) -> None:
        import torch

        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("torch backend requested but CUDA is unavailable")
        self.device = torch.device(f"cuda:{device}")

    def from_rgb24(self, buf: bytes, height: int, width: int):
        torch = self.torch
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
        t = torch.from_numpy(arr.copy()).pin_memory().to(self.device, non_blocking=True)
        return t.permute(2, 0, 1).contiguous().float().div_(255.0)

    def to_rgb24(self, frame) -> bytes:
        out = frame.clamp(0.0, 1.0).mul(255.0).permute(1, 2, 0).contiguous().to(self.torch.uint8)
        return out.cpu().numpy().tobytes()

    def from_dlpack_copy(self, capsule):
        return self.torch.from_dlpack(capsule).clone()

    def resize_bicubic(self, frame, height: int, width: int):
        import torch.nn.functional as F

        if frame.shape[1:] == (height, width):
            return frame
        return F.interpolate(
            frame.unsqueeze(0), size=(height, width),
            mode="bicubic", align_corners=False, antialias=True,
        ).squeeze(0)

    def channel_means(self, frame) -> tuple[float, float, float]:
        sy, sx = _strides(frame.shape[1], frame.shape[2])
        means = frame[:, ::sy, ::sx].float().mean(dim=(1, 2))
        return tuple(float(v) for v in means.cpu())  # type: ignore[return-value]

    def all_finite(self, frame) -> bool:
        sy, sx = _strides(frame.shape[1], frame.shape[2])
        return bool(self.torch.isfinite(frame[:, ::sy, ::sx]).all())

    def synchronize(self) -> None:
        self.torch.cuda.synchronize(self.device)

    def free_memory(self) -> None:
        self.torch.cuda.empty_cache()


def get_backend(name: str = "auto", device: int = 0) -> GpuBackend:
    """Build a backend. ``auto`` prefers CuPy and falls back to torch."""
    if name == "cupy":
        return CupyBackend(device)
    if name == "torch":
        return TorchBackend(device)
    if name != "auto":
        raise ValueError(f"Unknown backend {name!r}")

    errors: list[str] = []
    for cls in (CupyBackend, TorchBackend):
        try:
            return cls(device)
        except Exception as exc:  # noqa: BLE001 - report every failure together
            errors.append(f"{cls.name}: {exc}")
            LOGGER.debug("backend %s unavailable: %s", cls.name, exc)
    raise RuntimeError(
        "GPU engine unavailable. Open Components and install the GPU engine / CUDA / NVDEC / NVENC.\n"
        "From source: install the requirements.txt dependencies.\n"
        "Tried -- " + "; ".join(errors)
    )
