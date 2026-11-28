"""Content presets: starting points for common kinds of footage.

A preset only fills in the other controls; nothing is locked, and touching any
control afterwards switches the selection to Custom. Deliberately excluded is
output resolution -- that is picked separately, because what you are upscaling
(a DVD, an anime episode) and how big you want it are independent choices.
"""

from __future__ import annotations

from dataclasses import dataclass

CUSTOM = "Custom"


@dataclass(frozen=True)
class ContentPreset:
    key: str
    hint: str
    quality: str          # VSR QualityLevel name
    denoise: int          # 0-100, ffmpeg hqdn3d
    sharpen: int          # 0-100, ffmpeg cas
    format: str           # output format key
    cq: int               # NVENC quality target


PRESETS: dict[str, ContentPreset] = {
    "Balanced": ContentPreset(
        key="Balanced", hint="Good for most video",
        quality="HIGH", denoise=25, sharpen=20, format="hevc", cq=22,
    ),
    "Anime": ContentPreset(
        key="Anime", hint="Flat art, clean lines",
        # Flat cel shading has little real texture to preserve, so the strongest
        # model and heavier cleanup both help rather than hurt.
        quality="ULTRA", denoise=42, sharpen=34, format="hevc", cq=20,
    ),
    "Film": ContentPreset(
        key="Film", hint="Keeps natural grain",
        # Grain is part of the look; denoising it away makes film look like video.
        quality="HIGH", denoise=12, sharpen=10, format="hevc", cq=21,
    ),
    "Screen capture": ContentPreset(
        key="Screen capture", hint="Text and UI",
        # Screen content is already clean and razor-edged: almost no denoise, and
        # heavy sharpening to keep text crisp.
        quality="MEDIUM", denoise=5, sharpen=44, format="h264", cq=24,
    ),
    "Old / DVD": ContentPreset(
        key="Old / DVD", hint="Soft, blocky sources",
        quality="ULTRA", denoise=58, sharpen=26, format="hevc", cq=20,
    ),
    "Editing / ProRes": ContentPreset(
        key="Editing / ProRes", hint="For Final Cut or Resolve",
        # Intra-frame output for a timeline; cq is ignored by ProRes.
        quality="HIGH", denoise=20, sharpen=12, format="prores_422", cq=22,
    ),
    CUSTOM: ContentPreset(
        key=CUSTOM, hint="Your own settings",
        quality="HIGH", denoise=25, sharpen=20, format="hevc", cq=22,
    ),
}

DEFAULT_PRESET = "Balanced"

# Order shown in the GUI grid; Custom is implicit and never offered as a button.
PRESET_ORDER = [
    "Balanced", "Anime", "Film", "Screen capture", "Old / DVD", "Editing / ProRes",
]


def get_preset(key: str) -> ContentPreset:
    try:
        return PRESETS[key]
    except KeyError:
        raise ValueError(
            f"Unknown preset {key!r}. Valid: {', '.join(PRESET_ORDER)}"
        ) from None


def matching_preset(*, quality: str, denoise: int, sharpen: int,
                    format: str, cq: int) -> str:
    """Name the preset these settings correspond to, or Custom.

    Lets the GUI re-highlight a preset button when the user happens to dial the
    settings back to it, instead of stranding them on Custom forever.
    """
    for key in PRESET_ORDER:
        p = PRESETS[key]
        if (p.quality, p.denoise, p.sharpen, p.format, p.cq) == (
            quality, denoise, sharpen, format, cq
        ):
            return key
    return CUSTOM
