"""NVDEC reader returning owned, contiguous RGB CUDA frames."""
import os


def available(spec, info, tonemap, backend):
    return (os.environ.get("CYVR_CUDA_DECODE") != "0"
        and getattr(backend, "supports_frame_packing", False)
        and info.codec in {"h264", "hevc", "vp9", "av1"}
        and info.pix_fmt in {"yuv420p", "nv12"}
        and info.color_space in {"", "unknown", "bt709", "smpte170m", "bt470bg"}
        and info.path.suffix.lower() in {".mp4", ".m4v", ".mov"}
        and not info.variable_rate and not tonemap and not spec.denoise)


class CudaFrameReader:
    def __init__(self, info, backend, start_frame=0, end_frame=None):
        self.info, self.backend = info, backend
        self.start_frame, self.end_frame = start_frame, end_frame
        self.decoder = None
        self.stream = None

    def __enter__(self):
        import PyNvVideoCodec as nvc
        b = self.backend
        b.device.use()
        self.stream = (b.cp.cuda.Stream(non_blocking=True)
                       if os.environ.get("CYVR_CUDA_OVERLAP") == "1" else b._stream)
        options = dict(gpu_id=b.device.id, cuda_context=b.cp.cuda.driver.ctxGetCurrent(),
                       cuda_stream=int(self.stream.ptr), use_device_memory=True,
                       output_color_type=nvc.OutputColorType.NATIVE, decoder_cache_size=1)
        if os.environ.get("CYVR_THREADED_DECODE") == "1":
            self.decoder = nvc.ThreadedDecoder(str(self.info.path), buffer_size=4,
                                              start_frame=self.start_frame, **options)
        else:
            self.decoder = nvc.SimpleDecoder(str(self.info.path), **options)
            if self.start_frame:
                self.decoder.seek_to_index(self.start_frame)
        return self

    def frames(self):
        remaining = self.end_frame-self.start_frame if self.end_frame is not None else None
        while remaining is None or remaining > 0:
            frames = self.decoder.get_batch_frames(1)
            if not frames:
                break
            for frame in frames:
                # Decode surfaces can be recycled; detach before decoding again.
                with self.stream:
                    native = self.backend.cp.from_dlpack(frame).copy(order="C")
                    out = self.backend.nv12_to_rgb24(native, self.info.height, self.info.width,
                        self.info.color_space, self.info.color_range, stream=self.stream)
                self.stream.synchronize()
                yield out
                if remaining is not None:
                    remaining -= 1

    def __exit__(self, *exc):
        self.stream.synchronize()
        if hasattr(self.decoder, "end"):
            self.decoder.end()
        self.decoder = None
