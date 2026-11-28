"""Output/intermediate dimension planning for RTX VSR.

Ported from ComfyUI-NVIDIA-RTX-VSR-Pro (Apache-2.0); see NOTICE. The torch
dependency of the original is dropped -- this module is pure Python so it can
be unit tested without a GPU.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import floor

LOGGER = logging.getLogger(__name__)

ALIGNMENT = 8
MAX_OUTPUT_EDGE = 16384
# The stock ComfyUI node returned a zeroed blue channel at exactly
# 16384x16384. 15360x15360 is the largest edge verified good, so anything
# beyond it is routed through a 15360 intermediate and finished with an
# antialiased bicubic resize.
VERIFIED_VSR_MAX_EDGE = 15360

MIN_INPUT_EDGE = 360  # SDK guidance: below ~360p quality degrades sharply.

# NVIDIA's sample script exposes scales 1-4, but the SDK itself imposes no such
# limit: 5x, 6x and even 21x were verified to run and return sound frames.
# Above 4x you are simply past what NVIDIA documents, so warn rather than refuse
# -- refusing would block ordinary jobs like 864x480 to 4K, which is 4.44x.
DOCUMENTED_MAX_SCALE = 4.0
# A guard against a mistyped target, not an SDK limit.
ABSURD_SCALE = 16.0

# The choices a non-expert actually thinks in. Each is a bounding box: the
# source is fitted inside it with its aspect ratio preserved, so a 1.85:1 or
# 2.39:1 film is never stretched to fill a 16:9 frame.
RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4K": (3840, 2160),
    "6K": (5760, 3240),
    "8K": (7680, 4320),
    "8K DCI": (8192, 4320),
}


@dataclass(frozen=True)
class DimensionPlan:
    output_width: int
    output_height: int
    vsr_width: int
    vsr_height: int

    @property
    def uses_hybrid_fallback(self) -> bool:
        return (self.output_width, self.output_height) != (self.vsr_width, self.vsr_height)


def align_nearest(value: float) -> int:
    return max(ALIGNMENT, round(value / ALIGNMENT) * ALIGNMENT)


def align_down(value: float) -> int:
    return max(ALIGNMENT, floor(value / ALIGNMENT) * ALIGNMENT)


def plan_dimensions(
    *,
    input_width: int,
    input_height: int,
    requested_width: int,
    requested_height: int,
    allow_same_size: bool = False,
) -> DimensionPlan:
    """Plan an exact output size plus a verified VSR intermediate, 8px aligned.

    ``allow_same_size`` must be set for the 1x denoise/deblur modes, where the
    SDK requires output dimensions to equal input dimensions.
    """
    if min(input_width, input_height, requested_width, requested_height) <= 0:
        raise ValueError("Input and output dimensions must be positive")

    output_width = align_nearest(requested_width)
    output_height = align_nearest(requested_height)

    if max(output_width, output_height) > MAX_OUTPUT_EDGE:
        raise ValueError(
            f"Maximum supported output edge is {MAX_OUTPUT_EDGE} px; "
            f"requested {output_width}x{output_height}."
        )

    if allow_same_size:
        if (output_width, output_height) != (input_width, input_height):
            raise ValueError(
                "Denoise and deblur modes cannot rescale: output must equal input "
                f"({input_width}x{input_height}), got {output_width}x{output_height}."
            )
        return DimensionPlan(output_width, output_height, output_width, output_height)

    if output_width < input_width or output_height < input_height:
        raise ValueError(
            "RTX Video Super Resolution only upscales. Input is "
            f"{input_width}x{input_height}, requested {output_width}x{output_height}."
        )

    scale = max(output_width / input_width, output_height / input_height)
    if scale > ABSURD_SCALE:
        raise ValueError(
            f"{scale:.1f}x is beyond anything useful "
            f"({input_width}x{input_height} -> {output_width}x{output_height}). "
            "Check the requested output size."
        )
    if scale > DOCUMENTED_MAX_SCALE + 1e-6:
        LOGGER.info(
            "%.2fx upscale (%dx%d -> %dx%d) exceeds the 4x NVIDIA documents. "
            "This runs, but detail is invented rather than recovered.",
            scale, input_width, input_height, output_width, output_height,
        )

    if max(output_width, output_height) <= VERIFIED_VSR_MAX_EDGE:
        return DimensionPlan(output_width, output_height, output_width, output_height)

    reduction = VERIFIED_VSR_MAX_EDGE / max(output_width, output_height)
    vsr_width = align_down(output_width * reduction)
    vsr_height = align_down(output_height * reduction)

    if vsr_width < input_width or vsr_height < input_height:
        raise ValueError(
            "The requested aspect ratio cannot be routed through the verified VSR "
            f"intermediate without downscaling ({vsr_width}x{vsr_height})."
        )

    return DimensionPlan(output_width, output_height, vsr_width, vsr_height)


def scale_to_dimensions(*, input_width: int, input_height: int, scale: float) -> tuple[int, int]:
    """Apply an integer-ish scale factor, 8px aligned."""
    if scale <= 0:
        raise ValueError("Scale must be positive")
    return align_nearest(input_width * scale), align_nearest(input_height * scale)


class AlreadyLargeEnough(ValueError):
    """The source already meets or exceeds the requested preset."""


def preset_dimensions(
    *,
    input_width: int,
    input_height: int,
    preset: str,
    sample_aspect: float = 1.0,
) -> tuple[int, int]:
    """Fit a source inside a named resolution box, preserving its shape.

    ``sample_aspect`` is the pixel aspect ratio (ffprobe's SAR). Anamorphic
    sources such as DVD store non-square pixels, so 720x480 with SAR 32:27 is
    meant to be shown as 16:9. Scaling the stored dimensions directly would
    keep it squashed; folding SAR in here both corrects the shape and squares
    the pixels in one pass, which costs nothing extra.

    Raises AlreadyLargeEnough if no upscaling is needed -- VSR cannot downscale.
    """
    if preset not in RESOLUTION_PRESETS:
        valid = ", ".join(RESOLUTION_PRESETS)
        raise ValueError(f"Unknown preset {preset!r}. Valid: {valid}")
    if min(input_width, input_height) <= 0:
        raise ValueError("Input dimensions must be positive")
    if sample_aspect <= 0:
        sample_aspect = 1.0

    box_width, box_height = RESOLUTION_PRESETS[preset]
    display_width = input_width * sample_aspect

    scale = min(box_width / display_width, box_height / input_height)
    if scale <= 1.0:
        raise AlreadyLargeEnough(
            f"Source is {input_width}x{input_height}"
            f"{f' (displays as {round(display_width)}x{input_height})' if sample_aspect != 1.0 else ''}"
            f", which already fills {preset} ({box_width}x{box_height}). "
            "RTX VSR only upscales; pick a larger target."
        )

    return align_nearest(display_width * scale), align_nearest(input_height * scale)


def describe_scale(input_width: int, input_height: int, out_width: int, out_height: int) -> str:
    """Human-readable scale factor, for the GUI's summary line."""
    scale = max(out_width / input_width, out_height / input_height)
    return f"{scale:.2f}".rstrip("0").rstrip(".") + "x"


def fit_dimensions_preserving_aspect(
    *,
    input_width: int,
    input_height: int,
    target_width: int,
    target_height: int,
) -> tuple[int, int]:
    """Fit the source aspect ratio inside a target box without cropping."""
    if min(input_width, input_height, target_width, target_height) <= 0:
        raise ValueError("Input and target dimensions must be positive")
    scale = min(target_width / input_width, target_height / input_height)
    # Align downward so fitting never exceeds the target box merely to satisfy
    # the effect's 8-pixel alignment.
    return align_down(input_width * scale), align_down(input_height * scale)
