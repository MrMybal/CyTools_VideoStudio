"""Direct CUDA -> NVENC encoding; only compressed packets reach CPU memory."""
from __future__ import annotations

from pathlib import Path
import os

from . import ffmpeg_io


class CudaFrame:
    def __init__(self, array):
        self.array = array

    def cuda(self):
        # PyNvVideoCodec 2.2 expects tensor.cuda() to return a CAI object.
        return self

    @property
    def __cuda_array_interface__(self):
        interface = dict(self.array.__cuda_array_interface__)
        interface["strides"] = self.array.strides
        return interface


class CudaPlanes:
    """NV12 as PyNvVideoCodec expects it: one interface per plane."""

    def __init__(self, nv12, height):
        width = nv12.shape[1]
        self.planes = [CudaFrame(nv12[:height].reshape(height, width, 1)),
                       CudaFrame(nv12[height:].reshape(height//2, width//2, 2))]

    def cuda(self):
        return self.planes


class CudaFrameWriter:
    def __init__(self, path, width, height, fps, encode, backend, *, legacy_rgba=False):
        self.path, self.width, self.height = Path(path), width, height
        self.fps, self.encode, self.backend = fps, encode, backend
        # NVENC converts RGBA with BT.601. Only a resumed job keeps it, for one look.
        self.legacy_rgba = legacy_rgba
        self.frames = 0
        self.packets = 0
        self.encoder = self.muxer = None
        self.stream = None
        self.temporary = self.path.with_suffix(".nvenc.mp4")

    def __enter__(self):
        import PyNvVideoCodec as nvc
        self.nvc = nvc
        self.backend.device.use()
        self.stream = (self.backend.cp.cuda.Stream(non_blocking=True)
                       if os.environ.get("CYVR_CUDA_OVERLAP") == "1" else self.backend._stream)
        context = self.backend.cp.cuda.driver.ctxGetCurrent()
        codec = "hevc" if self.encode.resolve().codec == "hevc_nvenc" else "h264"
        self.encoder = nvc.CreateEncoder(self.width, self.height, "ABGR" if self.legacy_rgba else "NV12", False,
            codec=codec, preset=self.encode.preset.upper(), rc="vbr", cq=self.encode.cq,
            bitrate=0, fps=f"{self.fps.numerator}/{self.fps.denominator}",
            bf=2 if self.encode.bframes is None else self.encode.bframes,
            cudacontext=context, cudastream=int(self.stream.ptr))
        settings = self.encoder.GetEncodeReconfigureParams()
        if settings.targetQuality != self.encode.cq:
            raise RuntimeError("NVENC did not retain the requested CQ")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        multiplier = max(1, (90000+self.fps.numerator-1)//self.fps.numerator)
        self.ticks_per_frame = self.fps.denominator*multiplier
        self.reorder_delay = self.encoder.GetNumBFrames()
        self.muxer = nvc.FFmpegMuxer(str(self.temporary), nvc.MEDIA_FORMAT.MP4, codec,
            self.width, self.height, self.fps.numerator, self.fps.denominator,
            1, self.fps.numerator*multiplier, self.encoder.GetSequenceParams())
        self.muxer.SetUniformPtsIncrement(self.fps.denominator*multiplier)
        return self

    def _packets(self, packets):
        for packet in packets:
            # Keep a fixed DTS delay even for a final one-frame segment. Inferring
            # the delay from each segment's observed B frames inserts DTS gaps.
            if not self.muxer.Mux(packet["data"], packet["timestamp"]*self.ticks_per_frame,
                    (self.packets-self.reorder_delay)*self.ticks_per_frame, self.ticks_per_frame,
                    0, int(packet["picture_type"] in (2,3)), self.packets):
                raise RuntimeError("NVENC packet mux failed")
            self.packets += 1

    def write(self, array):
        params = self.nvc.NV_ENC_PIC_PARAMS()
        params.inputTimeStamp = self.frames
        params.inputDuration = 1
        params.frameIdx = self.frames
        if self.legacy_rgba:
            frame = CudaFrame(array)
        else:
            frame = CudaPlanes(self.backend.rgba_to_nv12(array), self.height)
            self.backend.synchronize()
        self._packets(self.encoder.Encode(frame, params))
        # Upscale publishes complete, owned arrays. Wait only for this encoder's
        # upload, so an unrelated VSR frame cannot stall the encode thread.
        self.stream.synchronize()
        self.frames += 1

    def __exit__(self, *exc):
        if self.encoder is None:
            return
        try:
            self._packets(self.encoder.EndEncode())
            self.muxer.Finalize()
        finally:
            self.muxer = None  # write trailer before opening the file in FFmpeg
            self.encoder = None
        if self.frames:
            result = ffmpeg_io._run([ffmpeg_io._tool("ffmpeg"), "-v", "error", "-nostdin", "-y",
                "-i", str(self.temporary), "-map", "0:v:0", "-c", "copy",
                *ffmpeg_io.bt709_tags(self.encode.resolve().codec),
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                *(["-tag:v", "hvc1"] if self.encode.format == "hevc" else []), str(self.path)])
            if result.returncode:
                raise RuntimeError(f"NVENC segment mux failed: {result.stderr}")
            self.temporary.unlink(missing_ok=True)


def available(spec, backend):
    if (os.environ.get("CYVR_CUDA_ENCODE") == "0"
            or not getattr(backend, "supports_frame_packing", False) or not spec.encode.resolve().hardware
            or spec.sharpen or spec.encode.extra_args):
        return False
    try:
        import PyNvVideoCodec
        return True
    except ImportError:
        return False
