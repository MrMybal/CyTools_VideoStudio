"""Job description and quality-mode metadata.

Deliberately free of GPU, ffmpeg and Qt imports so it can be used anywhere.
"""

from __future__ import annotations

from ..i18n import tr
import hashlib
import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path

from .formats import DEFAULT_FORMAT, OutputFormat, get_format
from .presets import DEFAULT_PRESET

# Mirrors nvvfx.effects.QualityLevel without importing it, so the GUI and the
# job model stay usable on machines where nvidia-vfx is not installed.
QUALITY_LEVELS: dict[str, int] = {
    "BICUBIC": 0,
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "ULTRA": 4,
    "DENOISE_LOW": 8,
    "DENOISE_MEDIUM": 9,
    "DENOISE_HIGH": 10,
    "DENOISE_ULTRA": 11,
    "DEBLUR_LOW": 12,
    "DEBLUR_MEDIUM": 13,
    "DEBLUR_HIGH": 14,
    "DEBLUR_ULTRA": 15,
    "HIGHBITRATE_LOW": 16,
    "HIGHBITRATE_MEDIUM": 17,
    "HIGHBITRATE_HIGH": 18,
    "HIGHBITRATE_ULTRA": 19,
}

# Modes 8-15 process at native resolution only; the SDK rejects a differing
# output size for them.
SAME_SIZE_ONLY = {name for name, v in QUALITY_LEVELS.items() if 8 <= v <= 15}

QUALITY_GROUPS: dict[str, list[str]] = {
    "Upscale": ["BICUBIC", "LOW", "MEDIUM", "HIGH", "ULTRA"],
    "Upscale (clean/high-bitrate source)": [
        "HIGHBITRATE_LOW", "HIGHBITRATE_MEDIUM", "HIGHBITRATE_HIGH", "HIGHBITRATE_ULTRA",
    ],
    "Denoise (no rescale)": ["DENOISE_LOW", "DENOISE_MEDIUM", "DENOISE_HIGH", "DENOISE_ULTRA"],
    "Deblur (no rescale)": ["DEBLUR_LOW", "DEBLUR_MEDIUM", "DEBLUR_HIGH", "DEBLUR_ULTRA"],
}

DLSS_SR_MODES = {"DLAA": 1., "Quality": 1.5, "Balanced": 1.724,
                 "Performance": 2., "Ultra Performance": 3.}

# Video has no engine motion vectors: DLSS estimates them, and High doubles NR's cost.
FLOW_QUALITIES = ("High", "Medium", "Low")

# "off" keeps the size the AI stages reach; the others name the classic filter.
RESIZE_FILTERS = ("off", "bilinear", "bicubic", "lanczos")

# Stable names match the provider preset, and old jobs retain their order.
DEFAULT_CHAIN = ("neural_model", "dlss_super_resolution", "vfx_vsr", "scale_method", "reshade")
CHAIN_LABELS = {"neural_model": "DLSS 5 NR", "dlss_super_resolution": "DLSS SR",
                "vfx_vsr": "RTX VSR", "scale_method": "Redimensionnement", "reshade": "ReShade"}


def active_chain(spec, order=None):
    switches = {"neural_model": spec.dlss5, "dlss_super_resolution": spec.dlss_sr,
                "vfx_vsr": spec.rtx_vsr, "scale_method": spec.scale_filter != "off", "reshade": spec.reshade}
    return tuple(stage for stage in (spec.chain_order if order is None else order) if switches[stage])


def is_same_size_mode(quality: str) -> bool:
    return quality in SAME_SIZE_ONLY


def native_target_required(quality, rtx_vsr, dlss_sr, chain_order=DEFAULT_CHAIN):
    return (rtx_vsr and not dlss_sr and is_same_size_mode(quality)
            and chain_order.index("vfx_vsr") < chain_order.index("scale_method"))


class SizeMode(str, Enum):
    PRESET = "preset"        # a named target resolution -- the default
    SCALE = "scale"          # multiply source dimensions
    EXACT = "exact"          # explicit width x height
    FIT = "fit"              # fit inside a box, preserving aspect


class HdrPolicy(str, Enum):
    REFUSE = "refuse"        # stop with an explanation (default -- no silent surprises)
    TONEMAP = "tonemap"      # convert HDR/10-bit to 8-bit bt709 before VSR


@dataclass
class EncodeSettings:
    """How the output is encoded. ``format`` picks the codec and container."""

    format: str = DEFAULT_FORMAT
    preset: str = "p5"            # NVENC speed/quality; ignored by ProRes/DNxHR
    cq: int = 21                  # NVENC quality target; ignored by ProRes/DNxHR
    extra_args: list[str] = field(default_factory=list)
    # None keeps legacy encoder defaults and the identity of resumable jobs.
    bframes: int | None = None

    def __post_init__(self):
        if self.bframes is not None and (type(self.bframes) is not int or not 0 <= self.bframes <= 4):
            raise ValueError(tr('Images B : entier de 0 à 4 requis'))

    def resolve(self) -> OutputFormat:
        return get_format(self.format)

    @property
    def suffix(self) -> str:
        return self.resolve().suffix


@dataclass
class JobSpec:
    source: Path
    output: Path
    quality: str = "HIGH"
    size_mode: SizeMode = SizeMode.PRESET
    preset: str = "1080p"
    scale: float = 2.0
    # ffmpeg-side cleanup, applied around the VSR pass. See core/filters.py.
    denoise: int = 0
    sharpen: int = 0
    content_preset: str = DEFAULT_PRESET
    width: int = 0
    height: int = 0
    start_seconds: float | None = None
    end_seconds: float | None = None
    hdr_policy: HdrPolicy = HdrPolicy.REFUSE
    encode: EncodeSettings = field(default_factory=EncodeSettings)
    segment_frames: int = 2000
    copy_audio: bool = True
    copy_subtitles: bool = True
    # Off by default: an upscale is expensive enough that silently destroying
    # a previous result is never the safe assumption.
    overwrite: bool = False
    layout: str = "mono"
    projection: str = "flat"
    swap_eyes: bool = False
    dlss5: bool = False
    dlss_style: int = 0
    dlss_strength: float = 1.0
    reshade: bool = False
    reshade_preset: str = ""
    reshade_mix: float = 1.0
    reshade_shaders: str = ""
    reshade_textures: str = ""
    visual_enhancer: str = ""
    rtx_vsr: bool = True
    dlss_sr: bool = False
    dlss_sr_mode: str = "Quality"
    chain_order: tuple[str, ...] = DEFAULT_CHAIN
    nr_flow_quality: str = "High"
    sr_flow_quality: str = "High"
    scale_filter: str = "lanczos"

    @property
    def final_filter(self) -> str:
        """Filter of the exact-size correction, which still runs with resizing off."""
        return "bicubic" if self.scale_filter == "off" else self.scale_filter

    def __post_init__(self) -> None:
        self.source = Path(self.source)
        self.output = Path(self.output)
        # Qt returns enum members from currentData() as plain strings, and JSON
        # round-trips do the same, so normalise here rather than making every
        # consumer defensive about identity comparisons.
        self.size_mode = SizeMode(self.size_mode)
        self.hdr_policy = HdrPolicy(self.hdr_policy)
        self.chain_order = tuple(self.chain_order)
        if len(self.chain_order) != len(DEFAULT_CHAIN) or set(self.chain_order) != set(DEFAULT_CHAIN):
            raise ValueError(tr('Chaîne invalide : chaque étape doit apparaître exactement une fois.'))
        from .vr import LAYOUTS, PROJECTIONS
        if self.layout not in LAYOUTS or self.projection not in PROJECTIONS:
            raise ValueError("Unknown stereo layout or VR projection")
        if self.segment_frames < 1:
            raise ValueError("segment_frames must be positive")
        if self.dlss_sr_mode not in DLSS_SR_MODES:
            raise ValueError("Unknown DLSS Super Resolution mode")
        if self.nr_flow_quality not in FLOW_QUALITIES or self.sr_flow_quality not in FLOW_QUALITIES:
            raise ValueError("Unknown optical flow quality")
        if self.scale_filter not in RESIZE_FILTERS:
            raise ValueError("Unknown resize method")
        if self.dlss_style not in (0, 1, 2) or not 0 <= self.dlss_strength <= 2:
            raise ValueError(tr('DLSS 5 : style 0–2 et intensité 0–2 requis'))
        if not 0 <= self.reshade_mix <= 1:
            raise ValueError(tr('ReShade : intensité 0–1 requise'))
        if not 0 <= self.encode.cq <= 51 or self.encode.preset not in {f"p{i}" for i in range(1, 8)}:
            raise ValueError("Invalid encoding: CQ must be 0–51 and preset p1–p7")
        if self.start_seconds is not None and self.start_seconds < 0:
            raise ValueError(tr('Le début doit être positif'))
        if self.quality not in QUALITY_LEVELS:
            raise ValueError(f"Unknown quality mode {self.quality!r}")
        if native_target_required(self.quality, self.rtx_vsr, self.dlss_sr, self.chain_order) and not (
            self.size_mode is SizeMode.SCALE and self.scale == 1.0
        ):
            raise ValueError(
                f"{self.quality} processes at native resolution only; "
                "use size_mode=SCALE with scale=1.0."
            )

    def settings_fingerprint(self) -> str:
        """Identity of everything that affects pixels, for resume validation.

        Output path and segment size are excluded: neither changes the decoded
        or upscaled result, so changing them should not invalidate a resume.
        """
        payload = asdict(self)
        if self.encode.bframes is None:
            payload["encode"].pop("bframes")
        payload.pop("output", None)
        payload.pop("segment_frames", None)
        # Neither renaming the output nor toggling overwrite changes a pixel,
        # so neither should invalidate a resumable run.
        payload.pop("overwrite", None)
        # Preserve fingerprints of existing VSR-only resumable jobs exactly.
        for key in ("dlss5", "dlss_style", "dlss_strength", "reshade", "reshade_preset",
                    "reshade_mix", "reshade_shaders", "reshade_textures", "visual_enhancer",
                    "rtx_vsr", "dlss_sr", "dlss_sr_mode", "chain_order",
                    "nr_flow_quality", "sr_flow_quality", "scale_filter"):
            payload.pop(key, None)
        if self.scale_filter != "lanczos":
            payload["scale_filter"] = self.scale_filter
        if not self.rtx_vsr:
            payload["rtx_vsr"] = False
            payload.pop("quality", None)
        if self.dlss5 or self.dlss_sr or self.reshade or active_chain(self) != active_chain(self, DEFAULT_CHAIN):
            from .optional_effects import effects_identity
            payload["optional_effects"] = effects_identity(self)
        payload["source"] = str(self.source)
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]
