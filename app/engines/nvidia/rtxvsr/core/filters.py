"""Denoise and sharpen, as ffmpeg filter stages around the VSR pass.

The VSR SDK cannot do this itself: its denoise and deblur modes run at 1x only,
so the SDK physically cannot denoise *and* upscale in one pass. Doing it with
ffmpeg filters instead means both controls are real rather than decorative.

Placement matters and is not symmetric:

* **Denoise runs before** the upscale, on the source-resolution frame. That is
  both cheaper (fewer pixels) and the entire point -- cleaning compression
  blocks first means the AI reconstructs real detail instead of amplifying
  noise into it.
* **Sharpen runs after** the upscale, on the output frame, because sharpening
  first would give the model exaggerated edges to work from.
"""

from __future__ import annotations

# hqdn3d's defaults are 4:3:6:4.5. Those ratios are kept and scaled together,
# with luma_spatial 8 as full strength -- past that, fine texture visibly melts.
_MAX_LUMA_SPATIAL = 8.0
_CHROMA_RATIO = 3.0 / 4.0
_LUMA_TEMPORAL_RATIO = 6.0 / 4.0
_CHROMA_TEMPORAL_RATIO = 4.5 / 4.0


def denoise_filter(strength: int) -> str | None:
    """ffmpeg filter for a 0-100 denoise strength, or None when off.

    hqdn3d is partly *temporal*, so its output depends on preceding frames. That
    matters on resume: the decoder seeks ~10 s early and discards frames up to
    the resume point, which doubles as filter warm-up, so a resumed segment
    matches a continuous run instead of showing a visible seam.
    """
    strength = _clamp(strength)
    if strength == 0:
        return None
    luma_spatial = _MAX_LUMA_SPATIAL * strength / 100.0
    return (
        f"hqdn3d={luma_spatial:.2f}:"
        f"{luma_spatial * _CHROMA_RATIO:.2f}:"
        f"{luma_spatial * _LUMA_TEMPORAL_RATIO:.2f}:"
        f"{luma_spatial * _CHROMA_TEMPORAL_RATIO:.2f}"
    )


def sharpen_filter(strength: int) -> str | None:
    """ffmpeg filter for a 0-100 sharpen strength, or None when off.

    Contrast Adaptive Sharpening rather than unsharp: it lifts detail without
    the bright halos unsharp draws around high-contrast edges, which is the
    failure mode people actually notice on upscaled footage.
    """
    strength = _clamp(strength)
    if strength == 0:
        return None
    return f"cas=strength={strength / 100.0:.3f}"


def _clamp(value: int) -> int:
    return max(0, min(100, int(value)))


def describe(denoise: int, sharpen: int) -> str:
    """One-line summary for the GUI and the log."""
    parts = []
    if _clamp(denoise):
        parts.append(f"denoise {_clamp(denoise)}")
    if _clamp(sharpen):
        parts.append(f"sharpen {_clamp(sharpen)}")
    return ", ".join(parts) if parts else "no filtering"
