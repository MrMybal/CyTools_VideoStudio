"""Output formats, chosen for what editors can actually import.

Matroska was the wrong default: Final Cut Pro cannot open .mkv at all without
third-party plugins. Everything here is either QuickTime (.mov) or MP4, both of
which Final Cut Pro and DaVinci Resolve import natively.

Two axes matter to an editor, and they pull in opposite directions:

* **Editing codecs** (ProRes, DNxHR) are intra-frame: every frame decodes
  independently, so scrubbing and trimming are instant. They are also enormous
  and encode on the CPU, since NVENC cannot produce them.
* **Delivery codecs** (H.264, HEVC) are long-GOP: small files, hardware
  encoded, but every frame depends on its neighbours, which makes them sluggish
  on a timeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OutputFormat:
    key: str
    label: str
    container: str              # file extension, no dot
    codec: str                  # ffmpeg encoder name
    pix_fmt: str
    hardware: bool              # True when NVENC does the work
    profile: str | None = None
    # Approximate data rate at 3840x2160 / 24 fps, in megabits per second.
    # Used to warn before a job fills the disk.
    mbps_4k24: float = 0.0
    notes: str = ""
    extra: list[str] = field(default_factory=list)

    @property
    def suffix(self) -> str:
        return f".{self.container}"

    @property
    def uses_quality_scale(self) -> bool:
        """Whether the cq control means anything for this format.

        ProRes and DNxHR rates are fixed by their profile, so exposing a
        quality slider for them would be a lie.
        """
        return self.hardware

    def gigabytes_for(self, seconds: float, width: int, height: int, fps: float) -> float:
        """Rough output size, scaled from the reference 4K24 data rate."""
        if self.mbps_4k24 <= 0 or seconds <= 0:
            return 0.0
        pixel_ratio = (width * height) / (3840 * 2160)
        rate = self.mbps_4k24 * pixel_ratio * (fps / 24.0)
        return rate * seconds / 8 / 1024

    def codec_args(self, cq: int, preset: str, bframes: int | None = None) -> list[str]:
        args = ["-c:v", self.codec]
        if self.hardware:
            args += ["-preset", preset, "-rc", "vbr", "-cq", str(cq), "-b:v", "0"]
            if bframes is not None:
                args += ["-bf", str(bframes)]
        if self.profile is not None:
            args += ["-profile:v", self.profile]
        args += [*self.extra, "-pix_fmt", self.pix_fmt]
        # Tag the colour space explicitly. Untagged output makes editors guess,
        # and a wrong guess shifts every colour in the timeline.
        args += [
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
        ]
        if self.container == "mp4":
            args += ["-movflags", "+faststart"]
        return args


FORMATS: dict[str, OutputFormat] = {
    "hevc_mkv": OutputFormat(
        key="hevc_mkv", label="HEVC / H.265 (.mkv)", container="mkv",
        codec="hevc_nvenc", pix_fmt="yuv420p", hardware=True, mbps_4k24=30,
        notes="VR 8K avec audio et sous-titres copiés. SDR BT.709.",
    ),
    "h264": OutputFormat(
        key="h264", label="H.264 (.mp4)", container="mp4",
        codec="h264_nvenc", pix_fmt="yuv420p", hardware=True, mbps_4k24=45,
        notes="Universal. Opens anywhere, including the free version of Resolve. "
              "Small and fast, but long-GOP, so timeline scrubbing is sluggish.",
    ),
    "hevc": OutputFormat(
        key="hevc", label="HEVC / H.265 (.mp4)", container="mp4",
        codec="hevc_nvenc", pix_fmt="yuv420p", hardware=True, mbps_4k24=30,
        extra=["-tag:v", "hvc1"],   # hvc1, not hev1: Apple will not play hev1
        notes="Half the size of H.264 at similar quality. Note that the FREE "
              "version of DaVinci Resolve on Windows cannot decode HEVC.",
    ),
    "prores_lt": OutputFormat(
        key="prores_lt", label="ProRes 422 LT (.mov)", container="mov",
        codec="prores_ks", pix_fmt="yuv422p10le", hardware=False, profile="1",
        mbps_4k24=330,
        notes="Edit-friendly and the lightest ProRes. CPU encoded.",
    ),
    "prores_422": OutputFormat(
        key="prores_422", label="ProRes 422 (.mov)", container="mov",
        codec="prores_ks", pix_fmt="yuv422p10le", hardware=False, profile="2",
        mbps_4k24=475,
        notes="The standard editing format for Final Cut Pro. CPU encoded.",
    ),
    "prores_hq": OutputFormat(
        key="prores_hq", label="ProRes 422 HQ (.mov)", container="mov",
        codec="prores_ks", pix_fmt="yuv422p10le", hardware=False, profile="3",
        mbps_4k24=710,
        notes="Highest practical ProRes for 4:2:2 material. Very large files.",
    ),
    "dnxhr_hq": OutputFormat(
        key="dnxhr_hq", label="DNxHR HQ (.mov)", container="mov",
        codec="dnxhd", pix_fmt="yuv422p", hardware=False, profile="dnxhr_hq",
        mbps_4k24=440,
        notes="Resolve's preferred intra-frame codec; also imports into Final "
              "Cut Pro. CPU encoded.",
    ),
}

DEFAULT_FORMAT = "h264"

# Grouping for the GUI, so the trade-off is visible at the point of choosing.
FORMAT_GROUPS: dict[str, list[str]] = {
    "Delivery - small files, plays anywhere": ["h264", "hevc"],
    "Editing - large files, smooth on a timeline": [
        "prores_lt", "prores_422", "prores_hq", "dnxhr_hq",
    ],
}


def get_format(key: str) -> OutputFormat:
    try:
        return FORMATS[key]
    except KeyError:
        raise ValueError(
            f"Unknown output format {key!r}. Valid: {', '.join(FORMATS)}"
        ) from None
