"""Thin lifecycle wrapper around ``nvvfx.VideoSuperRes``.

Configuration order matters to the SDK: output dimensions and quality must be
set before ``load()``, and ``load()`` before ``run()``. The DLPack capsule that
``run()`` returns points at SDK-owned memory and must be copied before the next
call, so every path here copies immediately.
"""

from __future__ import annotations

import logging

from .dimensions import DimensionPlan
from .gpu_backend import GpuBackend
from .integrity import assert_channel_integrity

LOGGER = logging.getLogger(__name__)


def quality_level(name: str):
    """Resolve a quality name to the SDK enum, importing nvvfx lazily."""
    from nvvfx.effects import QualityLevel

    try:
        return QualityLevel[name]
    except KeyError as exc:
        valid = ", ".join(q.name for q in QualityLevel)
        raise ValueError(f"Unknown quality {name!r}. Valid: {valid}") from exc


def sdk_version() -> str:
    import nvvfx

    return f"nvvfx {nvvfx.__version__} / VFX SDK {nvvfx.get_sdk_version()}"


class VsrEngine:
    """Upscales one frame at a time. Use as a context manager.

    Frames are processed individually and never batched: VRAM then depends only
    on frame size, not video length, which is what keeps a 2-hour job inside
    8 GB (measured peak 1.6 GB for 1080p->4K, see docs/PHASE0_SPIKE.md).
    """

    def __init__(
        self,
        backend: GpuBackend,
        plan: DimensionPlan,
        quality: str = "HIGH",
        *,
        device: int = 0,
        check_integrity: bool = True,
    ) -> None:
        self.backend = backend
        self.plan = plan
        self.quality = quality
        self.device = device
        # The collapse only appears at the 16K boundary, so after the first
        # frame validates, checking every frame is wasted work.
        self.check_integrity = check_integrity
        self._sr = None

    def __enter__(self) -> "VsrEngine":
        import nvvfx

        self._sr = nvvfx.VideoSuperRes(quality=quality_level(self.quality), device=self.device)
        self._sr.output_width = self.plan.vsr_width
        self._sr.output_height = self.plan.vsr_height
        # SDK 1.3 initializes its model against the stream supplied at load time.
        # Switching away from stream 0 only in run() fails with NVVFX_ERR_INITIALIZATION.
        self._sr._effect.set_cuda_stream(self.backend.stream_ptr)
        self._sr.load()
        LOGGER.info(
            "VSR loaded: %s, target %dx%d%s",
            self.quality, self.plan.output_width, self.plan.output_height,
            f" via {self.plan.vsr_width}x{self.plan.vsr_height} intermediate"
            if self.plan.uses_hybrid_fallback else "",
        )
        return self

    def __exit__(self, *exc) -> None:
        if self._sr is not None:
            self._sr.close()
            self._sr = None
        self.backend.free_memory()

    def run_frame(self, frame):
        """Upscale one (3, H, W) float32 [0, 1] GPU frame; returns the same layout."""
        if self._sr is None:
            raise RuntimeError("VsrEngine used outside its context manager")

        result = self._sr.run(frame, stream_ptr=self.backend.stream_ptr)
        # SDK-owned memory: copy before anything else touches the effect.
        out = self.backend.from_dlpack_copy(result.image)
        del result

        if self.check_integrity:
            assert_channel_integrity(self.backend, frame, out)
            self.check_integrity = False

        if self.plan.uses_hybrid_fallback:
            out = self.backend.resize_bicubic(
                out, self.plan.output_height, self.plan.output_width
            )
        return out

    def run_rgb24(self, buf: bytes, in_height: int, in_width: int) -> bytes:
        """Convenience path for one raw frame in, one raw frame out."""
        frame = self.backend.from_rgb24(buf, in_height, in_width)
        return self.backend.to_rgb24(self.run_frame(frame))
