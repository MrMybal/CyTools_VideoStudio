"""ffmpeg/ffprobe process management: probe, raw frame IO, concat and mux."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

from .filters import denoise_filter, sharpen_filter

LOGGER = logging.getLogger(__name__)

# Transfer characteristics that mean HDR. VSR is 8-bit SDR only.
HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


def bt709_tags(codec: str, crop: tuple[int, int] = (0, 0)) -> list[str]:
    """Tag the bitstream. Encoder -colorspace options ask the filter graph to
    convert an untagged source, which CUDA surfaces cannot do. ``crop`` removes
    right and bottom pixels from the decoded picture without encoding them away."""
    name = "hevc_metadata" if "hevc" in codec else "h264_metadata"
    window = f"crop_right={crop[0]}:crop_bottom={crop[1]}:" if any(crop) else ""
    return ["-bsf:v", name + "=" + window + "colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0"]


# Intermediate clips: mathematically lossless on 4:2:0, encoded by NVENC.
LOSSLESS_NVENC = ["-c:v", "hevc_nvenc", "-preset", "p1", "-tune", "lossless", "-bf", "0"]


def _tool(name: str) -> str:
    """Resolve ffmpeg/ffprobe, preferring binaries shipped beside the app."""
    configured = os.environ.get('VIDEOSTUDIO_' + name.upper())
    if configured and Path(configured).is_file():
        return configured
    exe = f"{name}.exe" if sys.platform == "win32" else name
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    bundled = root / "bin" / exe
    if bundled.is_file():
        return str(bundled)
    from ..runtime import ffmpeg_bin
    downloaded = ffmpeg_bin()
    if downloaded is not None and (downloaded / exe).is_file():
        return str(downloaded / exe)
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(
            f"{name} not found. In Components, install FFmpeg, add FFmpeg to PATH, "
            f"or place {exe} in the application's bin/ folder."
        )
    return found


def _popen(cmd: list[str], **kw) -> subprocess.Popen:
    LOGGER.debug("exec: %s", " ".join(cmd))
    # stdin is pinned to DEVNULL unless the caller wants the pipe: a windowed
    # frozen build has no console, so an inherited stdin handle is invalid and
    # the child can die before it reads a byte.
    kw.setdefault("stdin", subprocess.DEVNULL)
    return subprocess.Popen(cmd, creationflags=_CREATE_NO_WINDOW, **kw)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    LOGGER.debug("exec: %s", " ".join(cmd))
    return subprocess.run(
        cmd, capture_output=True, text=True, errors="replace",
        stdin=subprocess.DEVNULL, creationflags=_CREATE_NO_WINDOW,
    )


class ProbeError(RuntimeError):
    """ffprobe could not read a file, with enough detail to act on."""

    def __init__(self, path: Path, returncode: int, stderr: str) -> None:
        self.path = Path(path)
        self.returncode = returncode
        self.stderr = (stderr or "").strip()
        super().__init__(self._describe())

    def _describe(self) -> str:
        detail = self.stderr or f"ffprobe exited with code {self.returncode}"
        parts = [f"{self.path.name} could not be read.", detail]
        hint = self._hint()
        if hint:
            parts.append(hint)
        return "\n\n".join(parts)

    def _hint(self) -> str:
        """Turn the common causes into something actionable."""
        lowered = self.stderr.lower()
        try:
            size = self.path.stat().st_size
        except OSError:
            return "The file is missing or cannot be opened. Has it been moved?"

        if size == 0:
            return "The file is empty (0 bytes)."
        if "moov atom not found" in lowered or "invalid data found" in lowered:
            return (
                "This usually means the file is incomplete — still downloading, "
                "or the download was interrupted. Wait for it to finish and try "
                "again."
            )
        if "permission denied" in lowered:
            return "Another program may be holding the file open."
        if "no such file" in lowered:
            return "The file is missing or cannot be opened. Has it been moved?"
        return ""


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    width: int
    height: int
    fps: Fraction
    duration: float
    nb_frames: int          # best available estimate; 0 when unknown
    pix_fmt: str
    color_transfer: str
    color_primaries: str
    codec: str
    sample_aspect: float      # pixel aspect ratio; 1.0 for square pixels
    has_audio: bool
    has_subtitles: bool
    stereo_mode: str = ""
    variable_rate: bool = False
    color_space: str = ""
    color_range: str = ""

    @property
    def is_anamorphic(self) -> bool:
        return abs(self.sample_aspect - 1.0) > 0.01

    @property
    def display_width(self) -> int:
        """Width as the source is meant to be shown, correcting for SAR."""
        return int(round(self.width * self.sample_aspect))

    @property
    def is_hdr(self) -> bool:
        return self.color_transfer in HDR_TRANSFERS or self.color_primaries == "bt2020"

    @property
    def is_high_bit_depth(self) -> bool:
        return any(tag in self.pix_fmt for tag in ("10", "12", "14", "16"))

    @property
    def needs_sdr_conversion(self) -> bool:
        return self.is_hdr or self.is_high_bit_depth


def probe(path: Path) -> MediaInfo:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    res = _run([
        _tool("ffprobe"), "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", str(path),
    ])
    if res.returncode != 0:
        raise ProbeError(path, res.returncode, res.stderr)

    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise ProbeError(
            path, res.returncode, f"ffprobe returned unreadable output: {exc}"
        ) from exc
    streams = data.get("streams", [])

    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"No video stream in {path}")

    fps = Fraction(video.get("avg_frame_rate") or "0/1")
    if fps <= 0:
        fps = Fraction(video.get("r_frame_rate") or "0/1")
    if fps <= 0:
        raise ValueError(f"Could not determine frame rate for {path}")

    # Anamorphic sources (DVD, some broadcast) store non-square pixels; without
    # SAR a 720x480 DVD upscales to a squashed 4:3 image instead of 16:9.
    sar_text = video.get("sample_aspect_ratio") or "1:1"
    try:
        sar_num, sar_den = (int(v) for v in sar_text.replace(":", "/").split("/"))
        sample_aspect = sar_num / sar_den if sar_num > 0 and sar_den > 0 else 1.0
    except (ValueError, ZeroDivisionError):
        sample_aspect = 1.0

    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0.0)

    nb_frames = int(video.get("nb_frames") or 0)
    if nb_frames <= 0 and duration > 0:
        nb_frames = int(round(duration * float(fps)))

    return MediaInfo(
        path=path,
        width=int(video["width"]),
        height=int(video["height"]),
        fps=fps,
        duration=duration,
        nb_frames=nb_frames,
        pix_fmt=video.get("pix_fmt", ""),
        color_transfer=video.get("color_transfer", ""),
        color_primaries=video.get("color_primaries", ""),
        codec=video.get("codec_name", ""),
        sample_aspect=sample_aspect,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        has_subtitles=any(s.get("codec_type") == "subtitle" for s in streams),
        stereo_mode=video.get("tags", {}).get("stereo_mode", ""),
        variable_rate=_variable_rate(video),
        color_space=video.get("color_space", ""),
        color_range=video.get("color_range", ""),
    )


def _variable_rate(video):
    try:
        average = Fraction(video.get("avg_frame_rate") or "0/1")
        nominal = Fraction(video.get("r_frame_rate") or "0/1")
        return average <= 0 or nominal <= 0 or abs(float(average/nominal)-1.) > .0001
    except (ValueError, ZeroDivisionError):
        return True


def effective_color_space(info) -> str:
    """Matrix of an untagged source: encoders and players assume BT.709 from HD up."""
    if info.color_space in ("", "unknown"):
        return "bt709" if max(info.width, info.height) >= 1280 else "smpte170m"
    return info.color_space


def tonemap_filter() -> str:
    """HDR/10-bit to 8-bit bt709."""
    return (
        "zscale=transfer=linear:npl=100,"
        "tonemap=hable:desat=0,"
        "zscale=primaries=bt709:transfer=bt709:matrix=bt709,"
        "format=rgb24"
    )


class FrameReader:
    """Decodes a source to raw rgb24 frames on stdout.

    Output is forced to CFR at ``info.fps`` so the frame count is exact and
    A/V stays in sync on variable-frame-rate sources.
    """

    # Seconds of coarse/fine split for the two-stage seek on variable-rate sources.
    SEEK_BACKOFF = 10.0

    def __init__(
        self,
        info: MediaInfo,
        *,
        start_frame: int = 0,
        end_frame: int | None = None,
        tonemap: bool = False,
        denoise: int = 0,
        pixel_format: str = "rgb24",
        hwaccel: bool = False,
    ) -> None:
        self.info = info
        self.width = info.width
        self.height = info.height
        self.pixel_format = pixel_format
        self.hwaccel = hwaccel
        self.frame_bytes = self.width * self.height * 3 // 2 if pixel_format == "nv12" else self.width * self.height * 3
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.tonemap = tonemap
        self.denoise = denoise
        self._proc: subprocess.Popen | None = None

    def build_cmd(self) -> list[str]:
        fps = float(self.info.fps)
        cmd = [_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin"]
        if self.hwaccel:
            cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-extra_hw_frames", "2"]

        # An input seek is frame-accurate when transcoding and only decodes from the
        # previous keyframe. Variable-rate sources keep the two-stage seek: their
        # output frames are counted by the CFR normalization, not by source time.
        if self.start_frame > 0 and not self.info.variable_rate:
            cmd += ["-ss", f"{self.start_frame / fps:.6f}", "-noautorotate", "-i", str(self.info.path)]
        elif self.start_frame > 0:
            target = self.start_frame / fps
            coarse = max(0.0, target - self.SEEK_BACKOFF)
            if coarse > 0:
                cmd += ["-ss", f"{coarse:.6f}"]
            cmd += ["-noautorotate", "-i", str(self.info.path), "-ss", f"{target - coarse:.6f}"]
        else:
            cmd += ["-noautorotate", "-i", str(self.info.path)]

        cmd += ["-map", "0:v:0"]
        if self.end_frame is not None:
            cmd += ["-frames:v", str(self.end_frame - self.start_frame)]

        # Denoise before the pixel-format conversion, at source resolution.
        stages = []
        if self.hwaccel:
            stages.append("hwdownload")
        if self.tonemap:
            stages.append(tonemap_filter())
        denoise = denoise_filter(self.denoise)
        if denoise:
            stages.append(denoise)
        if not self.tonemap:
            if self.pixel_format == "rgb24" and self.info.color_space in ("", "unknown") \
                    and effective_color_space(self.info) == "bt709":
                # swscale would read an untagged HD source as BT.601.
                stages.append("scale=in_color_matrix=bt709")
            stages.append(f"format={self.pixel_format}")

        cmd += [
            "-vf", ",".join(stages),
            "-fps_mode", "cfr",
            "-r", f"{self.info.fps.numerator}/{self.info.fps.denominator}",
            "-f", "rawvideo", "-pix_fmt", self.pixel_format, "-",
        ]
        return cmd

    def __enter__(self) -> "FrameReader":
        self._proc = _popen(
            self.build_cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=self.frame_bytes * 2,
        )
        return self

    def frames(self) -> Iterator[bytes]:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        read = proc.stdout.read
        n = self.frame_bytes
        while True:
            buf = read(n)
            if not buf:
                break
            if len(buf) < n:
                # A short read at EOF is a truncated frame; drop it rather than
                # emitting a torn image.
                LOGGER.warning("discarding %d trailing bytes (partial frame)", len(buf))
                break
            yield buf

    def __exit__(self, *exc) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.stdout:
            with contextlib.suppress(OSError):
                proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        proc.wait()
        if proc.returncode not in (0, None) and exc[0] is None:
            raise RuntimeError(f"ffmpeg decode failed ({proc.returncode}): {err.strip()}")


class FrameWriter:
    """Encodes raw rgb24 frames from stdin into a video-only segment file."""

    def __init__(self, path: Path, width: int, height: int, fps: Fraction, encode,
                 sharpen: int = 0) -> None:
        self.path = Path(path)
        self.width = width
        self.height = height
        self.fps = fps
        self.encode = encode
        self.sharpen = sharpen
        self._proc: subprocess.Popen | None = None

    def build_cmd(self) -> list[str]:
        return [
            _tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}",
            "-r", f"{self.fps.numerator}/{self.fps.denominator}",
            "-i", "-",
            "-an", "-sn",
            # Sharpen after the upscale, at output resolution.
            *(["-vf", sharpen_filter(self.sharpen)] if sharpen_filter(self.sharpen) else []),
            *self.encode.resolve().codec_args(self.encode.cq, self.encode.preset, self.encode.bframes),
            *self.encode.extra_args,
            str(self.path),
        ]

    def __enter__(self) -> "FrameWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = _popen(
            self.build_cmd(), stdin=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=self.width * self.height * 3 * 2,
        )
        return self

    def write(self, frame: bytes) -> None:
        proc = self._proc
        assert proc is not None and proc.stdin is not None
        try:
            proc.stdin.write(frame)
        except (BrokenPipeError, OSError) as exc:
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            raise RuntimeError(f"ffmpeg encoder died: {err.strip()}") from exc

    def __exit__(self, *exc) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.stdin:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        proc.wait()
        if proc.returncode not in (0, None) and exc[0] is None:
            raise RuntimeError(f"ffmpeg encode failed ({proc.returncode}): {err.strip()}")


def concat_and_mux(
    segments: list[Path],
    source: Path,
    output: Path,
    *,
    copy_audio: bool = True,
    copy_subtitles: bool = True,
    audio_offset: float = 0.0,
    duration: float | None = None,
    overwrite: bool = False,
    stereo_mode: str = "",
    projection: str = "flat",
) -> None:
    """Concatenate video segments and remux with the source's other streams."""
    if not segments:
        raise ValueError("No segments to concatenate")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    listing = output.parent / f".{output.stem}.concat.txt"
    listing.write_text(
        "".join("file '" + Path(s).resolve().as_posix().replace("'", "'\\''") + "'\n" for s in segments),
        encoding="utf-8",
    )

    if not overwrite and output.exists():
        raise FileExistsError(f"{output} already exists")

    # -n makes ffmpeg itself refuse an existing file. The name was already made
    # unique, so this is a backstop against something appearing in the gap
    # between that check and this write.
    cmd = [
        _tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-y" if overwrite else "-n",
        "-f", "concat", "-safe", "0", "-i", str(listing),
    ]
    if copy_audio or copy_subtitles:
        # Seeking the second input keeps audio aligned when the job renders only
        # a time range of the source.
        if audio_offset:
            cmd += ["-ss", f"{audio_offset:.6f}"]
        if duration is not None:
            cmd += ["-t", f"{duration:.6f}"]
        cmd += ["-i", str(source)]

    cmd += ["-map", "0:v:0"]
    if copy_audio:
        cmd += ["-map", "1:a?"]
    if copy_subtitles:
        cmd += ["-map", "1:s?"]
    cmd += ["-c", "copy"]
    if stereo_mode:
        cmd += ["-metadata:s:v:0", f"stereo_mode={stereo_mode}"]
    cmd += ["-metadata:s:v:0", f"VIDEOSTUDIO_PROJECTION={projection}", "-metadata", "encoder=CyTools VideoStudio"]
    # Re-apply the colour tags. They are set on each segment, but a stream copy
    # into a new container does not carry the container-level primaries and
    # transfer, leaving them "unknown" for the editor to guess at.
    cmd += [
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
    ]
    if output.suffix.lower() == ".mp4":
        cmd += ["-movflags", "+faststart"]
    cmd += [str(output)]

    try:
        res = _run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg mux failed: {res.stderr.strip()}")
    finally:
        with contextlib.suppress(OSError):
            os.unlink(listing)


def extract_preview_frame(info: MediaInfo, timestamp: float, *, max_edge=None):
    """Fast, bounded CPU-only source preview, independently of an RTX export."""
    import numpy as np
    ratio = min(1., max_edge / max(info.width, info.height)) if max_edge else 1.
    width, height = ((max(2, int(round(value * ratio)) // 2 * 2) for value in (info.width, info.height))
                     if max_edge else (info.width, info.height))
    index = max(0, min(max(0, info.nb_frames-1), int(round(timestamp * float(info.fps)))))
    stages = [tonemap_filter()] if info.needs_sdr_conversion else []
    stages += [f"scale={width}:{height}", "format=rgb24"]
    result = subprocess.run([_tool("ffmpeg"), "-v", "error", "-nostdin", "-ss", f"{index / float(info.fps):.6f}",
        "-noautorotate", "-i", str(info.path), "-map", "0:v:0", "-frames:v", "1", "-an", "-sn", "-dn",
        "-vf", ",".join(stages), "-threads", "2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdin=subprocess.DEVNULL, capture_output=True, creationflags=_CREATE_NO_WINDOW, timeout=20)
    if result.returncode or len(result.stdout) != width*height*3:
        raise RuntimeError("Source preview failed: " + result.stderr.decode("utf-8", "replace").strip())
    return np.frombuffer(result.stdout, np.uint8).reshape(height, width, 3).copy()


def extract_frame(info: MediaInfo, timestamp: float, *, tonemap: bool = False) -> bytes:
    """Decode a single rgb24 frame at ``timestamp`` seconds, for the preview."""
    frame_index = int(round(timestamp * float(info.fps)))
    reader = FrameReader(
        info, start_frame=frame_index, end_frame=frame_index + 1, tonemap=tonemap
    )
    with reader as r:
        for buf in r.frames():
            return buf
    raise RuntimeError(f"Could not decode a frame at {timestamp:.3f}s")


def probe_encoder(codec: str) -> bool:
    """Confirm an encoder actually works on this GPU.

    ffmpeg advertises av1_nvenc on any build, but AV1 encode needs Ada or newer,
    so the only reliable check is to encode a frame.
    """
    res = _run([
        _tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
        "-c:v", codec, "-frames:v", "1", "-f", "null", "-",
    ])
    return res.returncode == 0
