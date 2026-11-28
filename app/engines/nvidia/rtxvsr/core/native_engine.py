"""Native D3D12 chain: DLSS 5 NR, DLSS SR and ReShade on the GPU, without the provider CLI.

The engine reads NV12 on stdin and writes NV12 on stdout, so decoding and encoding
stay ordinary FFmpeg processes joined by OS pipes. Python only supervises them.
"""
from __future__ import annotations

from ..i18n import tr
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import ffmpeg_io
from .vr import StereoGeometry

LOGGER = logging.getLogger(__name__)

ENGINE_STAGES = {"neural_model": "nr", "dlss_super_resolution": "sr", "reshade": "reshade", "scale_method": "scale"}
SR_QUALITY = {"Performance": 0, "Balanced": 1, "Quality": 2, "Ultra Performance": 3, "DLAA": 5}
# (working height, NV_OF_PERF_LEVEL): flow runs on a reduced image, which keeps real motion cheap.
FLOW_PROFILES = {"High": (720, 5), "Medium": (360, 10), "Low": (180, 20)}
RUNTIME_FILES = {"dlssnr/nvngx_dlssnr.dll": "nvngx_dlssnr.dll", "dlsssr/nvngx_dlss.dll": "nvngx_dlss.dll"}


def _bundle() -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2])) / "native" / "bin"


def engine_path() -> Path | None:
    path = _bundle() / "cyvr_engine.exe"
    return path if path.is_file() else None


def _stage(source: Path, target: Path) -> None:
    """Hard links spare hundreds of megabytes when both sides share a volume."""
    if target.is_file() and target.stat().st_size == source.stat().st_size:
        return
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def runtime_dir(cli: Path) -> Path:
    """NGX loads its snippets from one folder; the provider keeps them in separate ones."""
    from ..runtime import runtime_root
    base = runtime_root() / "native-effects" / cli.parent.name
    (base / "caller").mkdir(parents=True, exist_ok=True)
    for relative, name in RUNTIME_FILES.items():
        _stage(cli.parent / "bin" / "runtime" / relative, base / name)
    _stage(_bundle() / "nvngx.dll_comfy.dll", base / "caller" / "nvngx.dll_comfy.dll")
    return base


def chain_for(stages) -> list[str] | None:
    """Engine chain for these provider stages, or None when one needs the provider."""
    if not stages or any(stage not in ENGINE_STAGES for stage in stages):
        return None
    # Motion vectors are measured at source size, so NR and SR must run before any resize.
    if "scale_method" in stages and any(stage != "reshade" for stage in stages[stages.index("scale_method")+1:]):
        return None
    return [ENGINE_STAGES[stage] for stage in stages]


def available(spec, info, stages) -> bool:
    return (os.environ.get("CYVR_NATIVE_ENGINE") != "0" and engine_path() is not None
            and chain_for(stages) is not None and not (info.width % 2 or info.height % 2))


def flow_profile(spec) -> tuple[int, int]:
    """The active engine that asks for the finest motion decides for the shared flow."""
    levels = []
    if spec.dlss5: levels.append(spec.nr_flow_quality)
    if spec.dlss_sr: levels.append(spec.sr_flow_quality)
    return max((FLOW_PROFILES[level] for level in levels), default=FLOW_PROFILES["Medium"])


def _engine_command(spec, info, planned, chain, cli, skip, eye_size) -> list[str]:
    geometry = StereoGeometry(spec.layout, info.width, info.height)
    flow_height, flow_level = flow_profile(spec)
    command = [str(engine_path()), "--runtime", str(runtime_dir(cli)), "--width", str(info.width), "--height", str(info.height),
        "--columns", str(geometry.columns), "--rows", str(geometry.rows), "--chain", ",".join(chain),
        "--target-width", str(eye_size[0]), "--target-height", str(eye_size[1]), "--skip", str(skip),
        "--swap", str(int(spec.swap_eyes)), "--style", str(spec.dlss_style), "--strength", str(spec.dlss_strength),
        "--flow-height", str(flow_height), "--flow-level", str(flow_level), "--scale-filter", spec.final_filter]
    if "sr" in chain:
        sr = next(d for d in planned["details"] if d["stage"] == "dlss_super_resolution")
        command += ["--sr-width", str(sr["output"][0]), "--sr-height", str(sr["output"][1]),
                    "--sr-quality", str(SR_QUALITY[spec.dlss_sr_mode])]
    if "scale" in chain:
        scale = next(d for d in planned["details"] if d["stage"] == "scale_method")
        command += ["--scale-width", str(scale["output"][0]), "--scale-height", str(scale["output"][1])]
    if "reshade" in chain:
        command += ["--reshade-preset", str(Path(spec.reshade_preset).resolve()), "--reshade-mix", str(spec.reshade_mix),
                    "--reshade-shaders", spec.reshade_shaders or str(Path(spec.reshade_preset).resolve().parent),
                    "--reshade-textures", spec.reshade_textures or str(Path(spec.reshade_preset).resolve().parent)]
    return command


def _decode_command(spec, info, start, end, tonemap) -> list[str]:
    """The engine expects limited-range BT.709 NV12; convert anything else on the way out."""
    space = ffmpeg_io.effective_color_space(info)
    convert = tonemap or space != "bt709" or info.color_range == "pc"
    direct = (not convert and not spec.denoise and info.pix_fmt in {"yuv420p", "nv12"}
              and info.codec in {"h264", "hevc", "vp9", "av1"})
    reader = ffmpeg_io.FrameReader(info, start_frame=start, end_frame=end, tonemap=tonemap, denoise=spec.denoise,
                                   pixel_format="nv12", hwaccel=direct)
    command = reader.build_cmd()
    if convert:
        source = {"smpte170m": ":in_color_matrix=bt601", "bt470bg": ":in_color_matrix=bt601"}.get(space, "")
        vf = command.index("-vf") + 1
        command[vf] += f",scale=out_color_matrix=bt709:out_range=tv{source},format=nv12"
    return command


def _encode_command(info, plan_size, arguments, output) -> list[str]:
    return [ffmpeg_io._tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "nv12", "-color_range", "tv", "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-s", f"{plan_size[0]}x{plan_size[1]}",
        "-r", f"{info.fps.numerator}/{info.fps.denominator}", "-i", "-", *arguments, str(output)]


def _tail(handle, limit=2000) -> str:
    handle.seek(0, 2)
    handle.seek(max(0, handle.tell()-limit))
    return handle.read().decode("utf-8", "replace").strip()


class EngineStream:
    """Decoder and engine kept alive for a whole job, so temporal history never restarts.

    Frames come out here and the caller feeds them to one encoder per segment.
    """

    STALL_SECONDS = 300

    def __init__(self, spec, info, planned, chain, cli, start, end, warmup, eye_size, folder, cancel):
        from .pipeline import _check_hdr
        geometry = StereoGeometry(spec.layout, info.width, info.height)
        self.frame_bytes = eye_size[0]*geometry.columns*eye_size[1]*geometry.rows*3//2
        self.cancel = cancel
        self.logs = [tempfile.TemporaryFile(dir=folder) for _ in range(2)]
        self.decode = ffmpeg_io._popen(_decode_command(spec, info, start-warmup, end, _check_hdr(spec, info)),
                                       stdout=subprocess.PIPE, stderr=self.logs[0])
        self.engine = ffmpeg_io._popen(_engine_command(spec, info, planned, chain, cli, warmup, eye_size),
                                       stdin=self.decode.stdout, stdout=subprocess.PIPE, stderr=self.logs[1], bufsize=0)
        self.decode.stdout.close()
        self.progress = time.monotonic()
        self.finished = threading.Event()
        self.watchdog = threading.Thread(target=self._watch, name="engine-watchdog", daemon=True)
        self.watchdog.start()

    def _kill(self):
        for process in (self.engine, self.decode):
            if process.poll() is None:
                process.kill()

    def _watch(self):
        # A blocked pipe read cannot see Stop or a hung process; killing them releases it.
        while not self.finished.wait(.2):
            if self.cancel.is_set() or time.monotonic() - self.progress > self.STALL_SECONDS:
                self._kill()
                return

    def read(self, buffer) -> bool:
        view = memoryview(buffer)
        position = 0
        while position < self.frame_bytes:
            count = self.engine.stdout.readinto(view[position:])
            if not count:
                return False
            position += count
            self.progress = time.monotonic()
        return True

    def error(self) -> str:
        self.engine.poll()
        return _tail(self.logs[1], 600) or str(self.engine.returncode)

    def close(self):
        self.finished.set()
        self._kill()
        for process in (self.engine, self.decode):
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        self.watchdog.join(timeout=5)
        self.engine.stdout.close()
        for log in self.logs:
            log.close()


def render(spec, info, plan, planned, chain, cli, start, end, warmup, eye_size, arguments, output, folder, cancel, *, tick=None, on_frame=None, timeout=1800):
    """Run decode -> engine -> encode for one clip. ``warmup`` frames feed temporal history only."""
    from .pipeline import _check_hdr
    from .optional_effects import _cancelled
    geometry = StereoGeometry(spec.layout, info.width, info.height)
    packed = (eye_size[0]*geometry.columns, eye_size[1]*geometry.rows)
    decode_log, engine_log, encode_log = (tempfile.TemporaryFile(dir=folder) for _ in range(3))
    with decode_log, engine_log, encode_log:
        decode = ffmpeg_io._popen(_decode_command(spec, info, start-warmup, end, _check_hdr(spec, info)),
                                  stdout=subprocess.PIPE, stderr=decode_log)
        engine = ffmpeg_io._popen(_engine_command(spec, info, planned, chain, cli, warmup, eye_size),
                                  stdin=decode.stdout, stdout=subprocess.PIPE, stderr=engine_log)
        decode.stdout.close()
        encode = ffmpeg_io._popen(_encode_command(info, packed, arguments, output), stdin=engine.stdout, stderr=encode_log)
        engine.stdout.close()
        processes = (decode, engine, encode)
        started, reported = time.monotonic(), 0
        try:
            while encode.poll() is None or engine.poll() is None:
                if cancel.wait(.2): _cancelled()
                if time.monotonic() - started > timeout:
                    raise TimeoutError(tr('Le moteur optionnel ne répond pas dans le délai de {v0:g} s. Traitement interrompu ; réduisez les réglages ou la charge GPU.', v0=timeout))
                if engine.poll() not in (None, 0): break
                if tick: tick()
                if on_frame:
                    lines = _tail(engine_log, 80).splitlines()
                    frame = next((int(line[6:]) for line in reversed(lines) if line.startswith("frame ") and line[6:].isdigit()), reported)
                    if frame != reported:
                        reported = frame
                        on_frame(max(0, frame-warmup))
        finally:
            for process in processes:
                if process.poll() is None and (cancel.is_set() or engine.poll() not in (None, 0)):
                    process.kill()
            for process in processes:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
        if engine.returncode:
            raise RuntimeError(f"Native engine: {_tail(engine_log, 600) or engine.returncode}")
        if encode.returncode:
            raise RuntimeError(f"Encoding: {_tail(encode_log, 600) or encode.returncode}")
        LOGGER.info("Native engine: %s", _tail(engine_log, 120).splitlines()[-1:])
