"""Detection of the catastrophic channel collapse seen at the 16K boundary.

Logic ported from ComfyUI-NVIDIA-RTX-VSR-Pro (Apache-2.0); see NOTICE. The
decision is expressed over plain floats so it is unit testable without a GPU.
"""

from __future__ import annotations

CHANNEL_NAMES = ("red", "green", "blue")

# A source channel carrying real signal.
SOURCE_SIGNAL_FLOOR = 0.02
# An output channel that has effectively gone to zero.
OUTPUT_COLLAPSE_CEILING = 0.003


class ChannelCollapseError(RuntimeError):
    """Raised when the SDK returns an image with a dead colour channel."""


def find_collapsed_channel(
    source_means: tuple[float, float, float],
    output_means: tuple[float, float, float],
) -> int | None:
    """Index of a channel that died in the output, or None if the frame is sound.

    A channel counts as collapsed only when it carried signal in the source, is
    ~zero in the output, and at least one *other* output channel still has
    signal -- so a legitimately dark frame is not flagged.
    """
    for channel in range(3):
        if source_means[channel] <= SOURCE_SIGNAL_FLOOR:
            continue
        if output_means[channel] >= OUTPUT_COLLAPSE_CEILING:
            continue
        others = [output_means[i] for i in range(3) if i != channel]
        if max(others) > SOURCE_SIGNAL_FLOOR:
            return channel
    return None


def assert_channel_integrity(backend, input_frame, output_frame) -> None:
    """Validate one VSR result, raising on NaN or a collapsed channel."""
    if not backend.all_finite(output_frame):
        raise ChannelCollapseError("RTX VSR returned NaN or infinite pixel values")

    source_means = backend.channel_means(input_frame)
    output_means = backend.channel_means(output_frame)
    if max(source_means) > SOURCE_SIGNAL_FLOOR and max(output_means) < OUTPUT_COLLAPSE_CEILING:
        raise ChannelCollapseError("RTX VSR returned an all-black frame from a non-black source")

    channel = find_collapsed_channel(source_means, output_means)
    if channel is not None:
        raise ChannelCollapseError(
            "RTX VSR returned a corrupted frame: the "
            f"{CHANNEL_NAMES[channel]} channel collapsed from mean "
            f"{source_means[channel]:.4f} to {output_means[channel]:.4f}."
        )
