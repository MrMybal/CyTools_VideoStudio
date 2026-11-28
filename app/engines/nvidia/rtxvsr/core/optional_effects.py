"""Optional effects through the publisher's isolated command-line runtime.

Independent switches and user-defined stage order, separately for each eye.
Bounded clips isolate its native DLLs from our CUDA/ImGui process. Compatible
sources stay on the GPU: NVDEC and NVENC carry them to and from the provider,
and FFV1 remains the transport for everything else.
The VSR-only CUDA pipeline remains available when other effects are off.
"""
from __future__ import annotations

from ..i18n import tr
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ffmpeg_io, native_engine
from .jobspec import QUALITY_LEVELS, DLSS_SR_MODES, DEFAULT_CHAIN, CHAIN_LABELS, active_chain, is_same_size_mode
from .segments import Segment
from .vr import StereoGeometry

LOGGER = logging.getLogger(__name__)
WARMUP_FRAMES = 8
PREVIEW_PROCESS_TIMEOUT = 180
# Bound scratch estimates, even with a 10,000-frame user segment. Short clips
# restart the provider and its temporal history, so use free space when it exists.
SCRATCH_BUDGET = 4 * 1024**3
SCRATCH_CEILING = 32 * 1024**3
# Per-pixel upper bounds for the NVENC transport: lossless NV12 in, CQ-max out.
GPU_INPUT_BYTES = 1.5
GPU_OUTPUT_BYTES = .5
# NVDEC and NVENC on current GeForce cards stop at 8192 pixels per side.
GPU_MAX_SIDE = 8192
GPU_CODECS = {"h264", "hevc", "av1", "vp9"}
VIDEO_STAGES = ["neural_model", "dlss_super_resolution",
    "dlss_ray_reconstruction", "super_resolution", "rtx_video_hdr", "frame_generation",
    "fsr_frame_generation", "vfx_vsr", "scale_method", "reshade", "coloring", "cas_sharpening", "grain",
    "vfx_upscale", "vfx_frame_generation"]
RESIZE_LABELS = {"off": "Réencodage GPU · taille conservée", "bilinear": "Redimensionnement GPU · Bilinéaire",
    "bicubic": "Redimensionnement GPU · Bicubique", "lanczos": "Redimensionnement GPU · Lanczos"}


def enabled(spec):
    return (spec.dlss5 or spec.dlss_sr or spec.reshade or not spec.rtx_vsr
            or active_chain(spec) != active_chain(spec, DEFAULT_CHAIN))


def resize_only(spec):
    return not (spec.dlss5 or spec.dlss_sr or spec.rtx_vsr or spec.reshade)


def engine_labels(spec):
    return [CHAIN_LABELS[stage] for stage in active_chain(spec) if stage != "scale_method"]


def processing_label(spec):
    if resize_only(spec): return RESIZE_LABELS[spec.scale_filter]
    if active_chain(spec) == active_chain(spec, DEFAULT_CHAIN):
        return " → ".join(engine_labels(spec)) or "Redimensionnement sans IA"
    return " → ".join(CHAIN_LABELS[s] for s in active_chain(spec))


def stage_geometry(spec, info, plan):
    """Resolve every active stage in the user's order, separately for each eye."""
    source = StereoGeometry(spec.layout, info.width, info.height).eye_size
    target = StereoGeometry(spec.layout, plan.output_width, plan.output_height).eye_size
    current = source
    steps, stages, details = [], [], []
    vsr = target
    factor = 1.
    scale = False
    for stage in spec.chain_order:
        before = current
        active = stage in active_chain(spec)
        label = CHAIN_LABELS[stage]
        if active:
            if stage == "dlss_super_resolution":
                ratio = DLSS_SR_MODES[spec.dlss_sr_mode]
                current = tuple(2*math.ceil(v*ratio/2) for v in current)
                if min(before) < 32 or max(current) > 16384:
                    raise ValueError(tr('DLSS SR : {v0}×{v1} → {v2}×{v3} / œil. Entrée minimale 32×32 ; sortie maximale 16384 pixels par côté.', v0=before[0], v1=before[1], v2=current[0], v3=current[1]))
                label += " " + spec.dlss_sr_mode
            elif stage == "vfx_vsr":
                vsr = current if is_same_size_mode(spec.quality) else tuple(max(t, 8*math.ceil(c/8)) for t, c in zip(target, current))
                current = vsr
            elif stage == "scale_method":
                if current != target:
                    factor = target[0] / current[0]
                    current = tuple(2*math.ceil(v*factor/2-1e-9) for v in current)
                    scale = current != before
                label = "Ajustement de taille"
            if stage != "scale_method" or scale:
                stages.append(stage)
                steps.append((label, current))
        details.append({"stage": stage, "label": label, "input": before, "output": current,
                        "active": active, "applied": active and (stage != "scale_method" or scale)})
    if current != target: steps.append(("Ajustement final", target))
    return {"source": source, "target": target, "vsr": vsr, "output": current,
            "scale": scale, "scale_factor": factor, "steps": steps, "stages": stages, "details": details}


def find_cli(configured="") -> Path | None:
    if configured.strip():
        path = Path(configured).expanduser()
        if path.is_dir(): path /= "VE_CLI.exe"
        return path.resolve() if path.is_file() else None
    from ..runtime import effects_dir
    downloaded = effects_dir()
    if downloaded is not None and (downloaded / 'VE_CLI.exe').is_file():
        return downloaded / 'VE_CLI.exe'
    return None


@lru_cache(maxsize=32)
def _file_hash(path, size, mtime):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def effects_identity(spec):
    identity = {}
    if active_chain(spec) != active_chain(spec, DEFAULT_CHAIN):
        identity["chain"] = active_chain(spec)
    if spec.dlss5:
        identity["dlss5"] = [spec.dlss_style, spec.dlss_strength]
        if spec.nr_flow_quality != "High":
            identity["nr_flow"] = spec.nr_flow_quality
    if spec.dlss_sr:
        identity["dlss_sr"] = spec.dlss_sr_mode
        if spec.sr_flow_quality != "High":
            identity["sr_flow"] = spec.sr_flow_quality
    if spec.reshade:
        path = Path(spec.reshade_preset)
        try:
            stat = path.stat()
            digest = _file_hash(str(path.resolve()), stat.st_size, stat.st_mtime_ns) if stat.st_size <= 1024**2 else "too-large"
        except OSError: digest = "missing"
        identity["reshade"] = [str(path), digest, spec.reshade_mix, spec.reshade_shaders, spec.reshade_textures]
    cli = find_cli(spec.visual_enhancer)
    identity["provider"] = str(cli or spec.visual_enhancer or "missing")
    # A changed provider must not silently resume segments from the old runtime.
    if cli:
        files = [cli]
        if spec.rtx_vsr: files += [cli.parent / "bin/runtime/vfx/neuroframe_engine_video_effects.dll"]
        if spec.dlss5: files += [cli.parent / "bin/runtime/dlssnr/nvngx_dlssnr.dll"]
        if spec.dlss_sr: files += [cli.parent / "bin/runtime/dlsssr/nvngx_dlss.dll"]
        if spec.reshade: files += [cli.parent / "bin/runtime/reshade/neuroframe_engine_reshade.dll"]
        identity["runtime"] = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.is_file()]
    return identity


def validate(spec):
    if not (spec.dlss5 or spec.dlss_sr or spec.rtx_vsr or spec.reshade):
        return None
    cli = find_cli(spec.visual_enhancer)
    if cli is None:
        raise RuntimeError(tr('DLSS / ReShade : moteur Visual Enhancer absent. Ouvrez Composants et installez DLSS SR / DLSS 5 NR / ReShade, ou sélectionnez un VE_CLI.exe existant.'))
    if not (cli.parent / "Visual Enhancer.exe").is_file():
        raise RuntimeError(tr('Installation Visual Enhancer incomplète : conservez le dossier complet de la version officielle.'))
    if spec.reshade:
        path = Path(spec.reshade_preset)
        if not spec.reshade_preset.strip() or not path.is_file() or path.suffix.lower() != ".ini":
            raise ValueError(tr('ReShade : choisissez un preset .ini existant avant de calculer l’aperçu ou l’export.'))
        if path.stat().st_size > 1024**2:
            raise ValueError(tr('Le preset ReShade dépasse 1 Mio.'))
        for label, paths in (("shaders", spec.reshade_shaders), ("textures", spec.reshade_textures)):
            for folder in paths.split(";"):
                if folder.strip() and not Path(folder.strip()).is_dir():
                    raise ValueError(f"ReShade: {label} folder not found: {folder}")
    return cli


def provider_route(spec, geometry, *, vsr_tail=False):
    """Stages the provider must run, and the eye size it returns.

    A final resize belongs to our assembly: inside the provider it is a CPU pipe
    that costs four times the DLSS pass it follows. A final VSR can likewise run
    on the direct CUDA pipeline when it lands exactly on the target.
    """
    stages = list(geometry["stages"])
    if len(stages) > 1 and stages[-1] == "scale_method":
        stages.pop()
    size = lambda: next(d["output"] for d in reversed(geometry["details"]) if d["stage"] == stages[-1])
    tail = (vsr_tail and len(stages) > 1 and stages[-1] == "vfx_vsr" and not is_same_size_mode(spec.quality)
            and geometry["vsr"] == geometry["target"])
    if tail:
        stages.pop()
        # The SDK refuses a same-size pass in its upscaling modes.
        tail = (max(size()) <= GPU_MAX_SIDE and all(a <= b for a, b in zip(size(), geometry["target"]))
                and size() != geometry["target"])
        if not tail: stages.append("vfx_vsr")
    return stages, size(), tail


def provider_preset(spec, plan, info=None, *, stages=None):
    ow, oh = StereoGeometry(spec.layout, plan.output_width, plan.output_height).eye_size
    geometry = stage_geometry(spec, info, plan) if info is not None else None
    if geometry: ow, oh = geometry["vsr"]
    if stages is None:
        stages = geometry["stages"] if geometry else [s for s in active_chain(spec) if s != "scale_method"]
    order = list(spec.chain_order) + [s for s in VIDEO_STAGES if s not in spec.chain_order]
    return {"format": "dlss5-visual-enhancer-settings-preset", "schema_version": 41,
        "name": "VideoStudio video pipeline", "settings": {
            "video_stage_order": order, "video_enabled_stages": stages,
            "image_enabled_stages": [], "nr_style": f"Style {spec.dlss_style}",
            "nr_intensity": spec.dlss_strength, "nr_passes": 1,
            "nr_optical_flow_quality": spec.nr_flow_quality,
            "vfx_vsr_enabled": spec.rtx_vsr, "vfx_vsr_mode": QUALITY_LEVELS[spec.quality],
            "vfx_vsr_strength": 1.0, "vfx_size_mode": "Custom dimensions",
            "vfx_width": ow, "vfx_height": oh, "vfx_aspect_lock": False,
            "upscale_dlss_mode": spec.dlss_sr_mode, "upscale_dlss_preset": "Default",
            "upscale_optical_flow_quality": spec.sr_flow_quality,
            "upscaling_factor": geometry["scale_factor"] if geometry else 1.,
            "reshade_preset_path": str(Path(spec.reshade_preset).resolve()) if spec.reshade else "",
            "reshade_shader_search_paths": spec.reshade_shaders,
            "reshade_texture_search_paths": spec.reshade_textures,
            "reshade_mix": round(spec.reshade_mix * 100),
            # Do not download AI depth models or invent game depth for video.
            "reshade_depth_mode": "Off", "reshade_temporal_stability": "Spatial Only (Off)",
            "hdr_mode": False}}


def _cancelled():
    from .pipeline import JobCancelled
    raise JobCancelled(tr('Traitement arrêté. Les segments terminés sont conservés ; le segment en cours sera recalculé.'))


def scratch_root(required):
    """Keep each export's temporary video clips within its task workspace."""
    from ..runtime import runtime_root
    root = Path(os.environ.get("VIDEOSTUDIO_JOB_SCRATCH") or runtime_root() / "scratch")
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < required + 256*1024**2:
        raise RuntimeError(f'VideoStudio needs {required / 1024**3:.1f} GiB of scratch space for this segment.')
    return root


def _run(cmd, folder, cancel, *, cwd=None, tick=None, timeout=1800):
    """Cancellable subprocess without pipe deadlocks or inherited console handles."""
    if cancel.is_set(): _cancelled()
    with tempfile.TemporaryFile(dir=folder) as stdout, tempfile.TemporaryFile(dir=folder) as stderr:
        # PyInstaller modifies PATH/DLL search globally. Keep provider DLLs isolated.
        env = os.environ.copy()
        env["PATH"] = str(Path(cmd[0]).parent) + os.pathsep + os.environ.get("SystemRoot", r"C:\Windows") + r"\System32"
        env["TEMP"] = env["TMP"] = str(Path(folder).resolve())
        for key in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QML2_IMPORT_PATH"):
            env.pop(key, None)
        proc = ffmpeg_io._popen([str(x) for x in cmd], stdout=stdout, stderr=stderr, cwd=cwd, env=env)
        started = time.monotonic()
        try:
            while proc.poll() is None:
                if cancel.wait(.2): _cancelled()
                if time.monotonic() - started > timeout:
                    raise TimeoutError(tr('Le moteur optionnel ne répond pas dans le délai de {v0:g} s. Traitement interrompu ; réduisez les réglages ou la charge GPU.', v0=timeout))
                if tick: tick()
        finally:
            if proc.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        stdin=subprocess.DEVNULL, creationflags=0x08000000, timeout=15)
                else: proc.terminate()
                proc.wait(timeout=15)
        stdout.seek(0); result = stdout.read().decode("utf-8", "replace")
        stderr.seek(0, 2); stderr.seek(max(0, stderr.tell()-12000))
        detail = stderr.read().decode("utf-8", "replace").strip()
        report = None
        for line in reversed(result.splitlines()):
            try: report = json.loads(line); break
            except ValueError: pass
        if proc.returncode or (isinstance(report, dict) and report.get("ok") is False):
            message = report.get("error", "") if isinstance(report, dict) else ""
            if not message and isinstance(report, dict):
                message = next((x.get("error", "") for x in report.get("items", []) if x.get("error")), "")
            message = message or detail or "échec sans diagnostic"
            log_path = report.get("log_path", "") if isinstance(report, dict) else ""
            LOGGER.error("%s exited %s: %s\nProvider log: %s\n%s", Path(cmd[0]).name,
                         proc.returncode, message, log_path or "unavailable", detail)
            diagnostic = f" Journal du moteur : {log_path}" if log_path else ""
            raise RuntimeError(f"Optional engine: {message}{diagnostic}")
        return report


def _provider_pass(cli, source, output, preset, folder, cancel, tick, label, timeout=1800, *, gpu_output=False):
    config = output.with_suffix(".json")
    config.write_text(json.dumps(preset, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("%s", label)
    codec = ["--codec", "hevc", "--quality", "max"] if gpu_output else ["--codec", "ffv1"]
    try:
        _run([cli, "render", source, "--preset", config, *codec,
              "--container", "mkv", "--json", "--quiet", "-o", output],
             folder, cancel, cwd=cli.parent, tick=tick, timeout=timeout)
    except (RuntimeError, TimeoutError) as exc:
        from .pipeline import JobCancelled
        if isinstance(exc, JobCancelled): raise
        raise RuntimeError(f"{label} : {exc}") from exc


def gpu_source(spec, info):
    """Whether NVDEC can feed the provider without changing the decoded picture."""
    return (os.environ.get("CYVR_EFFECTS_GPU") != "0" and info.codec in GPU_CODECS
        and info.pix_fmt in {"yuv420p", "nv12"} and not info.needs_sdr_conversion
        and not info.variable_rate and not info.is_anamorphic and not spec.denoise and info.color_range != "pc"
        and ffmpeg_io.effective_color_space(info) == "bt709")


def _extract_eye_gpu(info, spec, eye, start, end, path, cancel, timeout=1800):
    """Crop one eye on the decoder. The provider then keeps its native NVDEC path."""
    geometry = StereoGeometry(spec.layout, info.width, info.height)
    iw, ih = geometry.eye_size
    y, x = divmod(eye, geometry.columns)
    crop = f"{y*ih}x{info.height-(y+1)*ih}x{x*iw}x{info.width-(x+1)*iw}"
    seek = ["-ss", f"{start/float(info.fps):.6f}"] if start else []
    cmd = [ffmpeg_io._tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-c:v", info.codec+"_cuvid", "-crop", crop,
        *seek, "-noautorotate", "-i", str(info.path), "-map", "0:v:0", "-frames:v", str(end-start),
        "-fps_mode", "passthrough", "-an", "-sn", "-dn",
        *ffmpeg_io.LOSSLESS_NVENC, *ffmpeg_io.bt709_tags("hevc"), str(path)]
    _run(cmd, path.parent, cancel, timeout=timeout)


def _extract_eye(info, spec, eye, start, end, path, cancel, tick, timeout=1800):
    geometry = StereoGeometry(spec.layout, info.width, info.height)
    iw, ih = geometry.eye_size
    y, x = divmod(eye, geometry.columns)
    from .pipeline import _check_hdr
    reader = ffmpeg_io.FrameReader(info, start_frame=start, end_frame=end,
        tonemap=_check_hdr(spec, info), denoise=spec.denoise)
    cmd = reader.build_cmd()
    vf = cmd.index("-vf") + 1
    cmd[vf] += f",crop={iw}:{ih}:{x*iw}:{y*ih},setsar=1"
    cmd = cmd[:cmd.index("-f")]  # replace rawvideo/rgb24/stdout with lossless RGB
    cmd += ["-an", "-sn", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0", "-threads", "8", str(path)]
    _run(cmd, path.parent, cancel, tick=tick, timeout=timeout)


def same_cadence(actual, expected):
    """Matroska rounds timestamps to 1 ms, so a short clip cannot report an exact rate."""
    return abs(1/float(actual)-1/float(expected)) <= .0015


def _render_eye(eye, spec, info, cli, planned, stages, expected, preset, gpu_output, start, end,
                folder, cancel, timeout):
    """One eye in its own folder: both eyes run at once and share nothing on disk."""
    folder = folder / f"eye-{eye}"
    folder.mkdir()
    source, output = folder / "source.mkv", folder / "result.mkv"
    if gpu_source(spec, info):
        source = source.with_suffix(".mp4")
        try:
            _extract_eye_gpu(info, spec, eye, start, end, source, cancel, timeout)
        except RuntimeError as exc:
            from .pipeline import JobCancelled
            if isinstance(exc, JobCancelled): raise
            LOGGER.warning("NVDEC eye extraction unavailable; using FFV1: %s", exc)
            source.unlink(missing_ok=True)
            source = source.with_suffix(".mkv")
            _extract_eye(info, spec, eye, start, end, source, cancel, None, timeout)
    else:
        _extract_eye(info, spec, eye, start, end, source, cancel, None, timeout)
    if cli is None:
        return source
    description = "; ".join(f"{name} {w}×{h}" for name, (w, h) in planned["steps"])
    try:
        _provider_pass(cli, source, output, preset, folder, cancel, None, description + f" · œil {eye+1}", timeout, gpu_output=gpu_output)
    except RuntimeError as exc:
        from .pipeline import JobCancelled
        if isinstance(exc, JobCancelled): raise
        sr = next((d for d in planned["details"] if d["stage"] == "dlss_super_resolution" and d["active"]), None)
        if sr and max(sr["output"]) > 8192 and "Native engine call failed" in str(exc):
            w, h = sr["output"]
            raise RuntimeError(tr('Le moteur natif a refusé la chaîne avec DLSS SR {v0} à {v1}×{v2} / œil. Un redimensionnement placé après DLSS ne diminue pas la taille calculée par DLSS. Essayez Performance ×2 ou Qualité ×1,5. Détails : {v3}', v0=spec.dlss_sr_mode, v1=w, v2=h, v3=exc)) from exc
        raise
    result_info = ffmpeg_io.probe(output)
    actual = (result_info.width, result_info.height)
    rounding = 2 if planned["scale"] else 0
    if any(abs(a-b) > rounding for a, b in zip(actual, expected)):
        raise RuntimeError(tr('Le moteur a renvoyé {v0}×{v1} ; attendu {v2}×{v3} par œil.', v0=result_info.width, v1=result_info.height, v2=expected[0], v3=expected[1]))
    if not same_cadence(result_info.fps, info.fps):
        raise RuntimeError(tr('Le moteur optionnel a modifié la cadence vidéo.'))
    source.unlink(missing_ok=True)
    return output


def render_clip(spec, info, plan, start, end, folder, cancel, *, warmup=0, tick=None, timeout=1800, vsr_tail=False):
    """Return independent eye clips at the size reached by the provider's stages."""
    from .pipeline import JobCancelled
    cli = validate(spec)
    planned = stage_geometry(spec, info, plan)
    stages, expected, _ = provider_route(spec, planned, vsr_tail=vsr_tail)
    preset = provider_preset(spec, plan, info, stages=stages)
    # NVENC would quantise a further intermediate for CPU-encoded editing formats.
    gpu_output = spec.encode.resolve().hardware and max(expected) <= GPU_MAX_SIDE
    geometry = StereoGeometry(spec.layout, info.width, info.height)
    eyes = geometry.rows * geometry.columns
    # A failed eye must stop the other one, which would otherwise run to its end.
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=eyes, thread_name_prefix="eye") as pool:
        jobs = [pool.submit(_render_eye, eye, spec, info, cli, planned, stages, expected, preset, gpu_output,
                            start-warmup, end, folder, stop, timeout) for eye in range(eyes)]
        pending = set(jobs)
        while pending:
            finished, pending = wait(pending, timeout=.2)
            if cancel.is_set() or any(job.exception() for job in finished): stop.set()
            if tick: tick()
    failures = [job.exception() for job in jobs if job.exception()]
    real = next((exc for exc in failures if not isinstance(exc, JobCancelled)), None)
    if real is not None or failures: raise real or failures[0]
    outputs = [job.result() for job in jobs]
    return outputs[::-1] if spec.swap_eyes else outputs


def _pack_command(paths, spec, warmup, plan=None):
    cmd = [ffmpeg_io._tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin"]
    for path in paths: cmd += ["-i", str(path)]
    filters = ""
    labels = []
    for index, path in enumerate(paths):
        size = ffmpeg_io.probe(path)
        target = StereoGeometry(spec.layout, plan.output_width, plan.output_height).eye_size if plan else (size.width, size.height)
        resize = f"scale={target[0]}:{target[1]}:flags={spec.final_filter}," if (size.width, size.height) != target else ""
        filters += f"[{index}:v]{resize}setsar=1[eye{index}];"
        labels.append(f"[eye{index}]")
    filters += "".join(labels)
    if len(paths) == 2: filters += "hstack=inputs=2," if spec.layout in ("sbs", "hsbs") else "vstack=inputs=2,"
    filters += f"trim=start_frame={warmup},setpts=PTS-STARTPTS,setsar=1"
    if spec.sharpen:
        from .filters import sharpen_filter
        filters += "," + sharpen_filter(spec.sharpen)
    return cmd + ["-filter_threads", "8", "-filter_complex_threads", "8", "-filter_complex", filters + "[out]", "-map", "[out]", "-an", "-sn"]


def _gpu_packable(paths, spec):
    """Sharpening and custom encoder arguments still need CPU pixels."""
    encode = spec.encode.resolve()
    return (encode.hardware and not spec.sharpen and not spec.encode.extra_args
            and all(ffmpeg_io.probe(path).codec == "hevc" for path in paths))


def _packed_size(paths, spec, eye_size):
    width, height = eye_size
    if len(paths) == 1: return width, height
    return (width*2, height) if spec.layout in ("sbs", "hsbs") else (width, height*2)


def _gpu_pack_command(paths, spec, warmup, eye_size):
    """Assemble both eyes through NVDEC and CUDA: no frame reaches system memory."""
    cmd = [ffmpeg_io._tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin",
           "-init_hw_device", "cuda=gpu", "-filter_hw_device", "gpu"]
    for path in paths:
        cmd += ["-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda", "-i", str(path)]
    width, height = eye_size
    resized = []
    for index, path in enumerate(paths):
        size = ffmpeg_io.probe(path)
        scale = f"scale_cuda={width}:{height}:interp_algo={spec.final_filter}:format=nv12" if (size.width, size.height) != eye_size else "scale_cuda=format=nv12"
        resized.append(f"[{index}:v]{scale}")
    tail = f"trim=start_frame={warmup},setpts=PTS-STARTPTS,setsar=1[out]"
    if len(paths) == 1:
        filters = f"{resized[0]},{tail}"
    else:
        full = _packed_size(paths, spec, eye_size)
        offset = f"{width}:0" if spec.layout in ("sbs", "hsbs") else f"0:{height}"
        filters = (f"{resized[0]},pad_cuda={full[0]}:{full[1]}:0:0[left];{resized[1]}[right];"
                   f"[left][right]overlay_cuda={offset},{tail}")
    return cmd + ["-filter_complex", filters, "-map", "[out]", "-an", "-sn"]


def _gpu_codec_args(spec):
    """The job's encoder settings without options that need a software conversion."""
    fmt = spec.encode.resolve()
    args = fmt.codec_args(spec.encode.cq, spec.encode.preset, spec.encode.bframes)
    for option in ("-pix_fmt", "-colorspace", "-color_primaries", "-color_trc"):
        index = args.index(option)
        del args[index:index+2]
    return args


def _assemble(paths, spec, plan, warmup, folder, cancel, tick, encoder, output, *, eye_size=None):
    """Encode the eyes into one clip, on the GPU when the transport allows it."""
    from .pipeline import JobCancelled
    eye_size = eye_size or StereoGeometry(spec.layout, plan.output_width, plan.output_height).eye_size
    timeout = encoder["timeout"]
    full = _packed_size(paths, spec, eye_size)
    if _gpu_packable(paths, spec) and max(full) <= GPU_MAX_SIDE:
        # pad_cuda and overlay_cuda round the canvas up to 32 pixels; the extra
        # black border stays outside the decoded picture.
        crop = (-full[0] % 32, -full[1] % 32) if len(paths) == 2 else (0, 0)
        try:
            _run(_gpu_pack_command(paths, spec, warmup, eye_size) + encoder["gpu"]
                 + ffmpeg_io.bt709_tags(encoder["codec"], crop) + [str(output)], folder, cancel, tick=tick, timeout=timeout)
            return
        except RuntimeError as exc:
            if isinstance(exc, JobCancelled): raise
            LOGGER.warning("CUDA assembly unavailable; using FFmpeg CPU filters: %s", exc)
            output.unlink(missing_ok=True)
    cmd = _pack_command(paths, spec, warmup, plan if encoder["resize"] else None)
    _run(cmd + encoder["cpu"] + [str(output)], folder, cancel, tick=tick, timeout=timeout)


def _native_preview(spec, info, plan, geometry, frame, warmup, cancel):
    """The same engine as the export, or None when this chain still needs the provider."""
    from .pipeline import JobCancelled
    stages, _, _ = provider_route(spec, geometry)
    if not native_engine.available(spec, info, stages):
        return None
    target = StereoGeometry(spec.layout, plan.output_width, plan.output_height).eye_size
    pixels = plan.output_width * plan.output_height * 3
    with tempfile.TemporaryDirectory(prefix="preview-", dir=scratch_root(pixels*2), ignore_cleanup_errors=True) as name:
        folder = Path(name)
        output = folder / "preview.rgb"
        arguments = ["-vf", "scale=in_color_matrix=bt709:in_range=tv,format=rgb24", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        try:
            native_engine.render(spec, info, plan, geometry, native_engine.chain_for(stages), validate(spec), frame, frame+1, warmup,
                                 target, arguments, output, folder, cancel, timeout=PREVIEW_PROCESS_TIMEOUT)
            data = output.read_bytes()
        except (RuntimeError, TimeoutError, OSError) as exc:
            if isinstance(exc, JobCancelled): raise
            LOGGER.warning("Native engine unavailable for this preview; using the provider: %s", exc)
            return None
        if len(data) != pixels:
            return None
        return np.frombuffer(data, np.uint8).reshape(plan.output_height, plan.output_width, 3)


def render_preview(spec, info, plan, timestamp, *, cancel=None):
    if resize_only(spec):
        from .gpu_backend import get_backend
        from .pipeline import _check_hdr
        from .stereo_engine import StereoEngine
        if cancel is not None and cancel.is_set(): _cancelled()
        raw = ffmpeg_io.extract_frame(info, timestamp, tonemap=_check_hdr(spec, info))
        backend = get_backend()
        try:
            with StereoEngine(backend, plan, layout=spec.layout, swap_eyes=spec.swap_eyes, resize_only=True, resize_filter=spec.final_filter) as engine:
                result = engine.run_rgb24(raw, info.height, info.width)
        finally: backend.free_memory()
        return np.frombuffer(result, np.uint8).reshape(plan.output_height, plan.output_width, 3)
    # Use video mode, with the same VFX/NR/ReShade pipeline as the export.
    frame = min(max(0, round(timestamp * float(info.fps))), max(0, info.nb_frames-1))
    warmup = min(frame, WARMUP_FRAMES) if spec.dlss5 or spec.dlss_sr else 0
    geometry = stage_geometry(spec, info, plan)
    native = _native_preview(spec, info, plan, geometry, frame, warmup, cancel or threading.Event())
    if native is not None:
        return native
    eyes = 1 if spec.layout == "mono" else 2
    largest = max([plan.output_width*plan.output_height] + [w*h*eyes for _, (w, h) in geometry["steps"]])
    required = (warmup+1) * (info.width*info.height*4 + largest*6)
    cache = scratch_root(required)
    cancel = cancel or threading.Event()
    with tempfile.TemporaryDirectory(prefix="preview-", dir=cache, ignore_cleanup_errors=True) as name:
        folder = Path(name)
        paths = render_clip(spec, info, plan, frame, frame+1, folder, cancel, warmup=warmup, timeout=PREVIEW_PROCESS_TIMEOUT)
        output = folder / "preview.rgb"
        cmd = _pack_command(paths, spec, warmup, plan) + ["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", str(output)]
        _run(cmd, folder, cancel, timeout=PREVIEW_PROCESS_TIMEOUT)
        data = output.read_bytes()
        if len(data) != plan.output_width * plan.output_height * 3:
            raise RuntimeError(tr('Le moteur optionnel n’a pas produit l’image d’aperçu attendue.'))
        return np.frombuffer(data, np.uint8).reshape(plan.output_height, plan.output_width, 3)


def _vsr_backend(spec, planned):
    """The CUDA pipeline for a final VSR stage, when every part of it is usable."""
    if not provider_route(spec, planned, vsr_tail=True)[2]:
        return None
    from . import cuda_encode
    from .gpu_backend import get_backend
    try:
        import nvvfx  # noqa: F401
        backend = get_backend()
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("CUDA VSR unavailable; the provider keeps this stage: %s", exc)
        return None
    if cuda_encode.available(spec, backend):
        return backend
    backend.free_memory()
    return None


def _run_vsr_tail(spec, info, plan, manifest, packed, done, count, total_frames, backend, relay, cancel):
    """Finish a clip on the direct VSR pipeline, as one segment of the real job."""
    from .pipeline import _process
    # The eyes are already swapped and the cuts are already applied.
    tail = replace(spec, swap_eyes=False, denoise=0, segment_frames=count, start_seconds=None, end_seconds=None)
    source = replace(ffmpeg_io.probe(packed), fps=info.fps, nb_frames=count)
    manifest.decode_backend = "nvdec"
    _process(tail, source, plan, manifest, decode_start=0, decode_end=count, frames_done=done,
        total_frames=done+count, tonemap=False, backend=backend, progress=relay, cancel=cancel)


def _commit_segment(spec, plan, manifest, segment, candidate, count, fingerprint, cancel):
    verification = ffmpeg_io._run([ffmpeg_io._tool("ffprobe"), "-v", "error", "-count_packets", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_packets,width,height", "-of", "json", str(candidate)])
    streams = json.loads(verification.stdout).get("streams", []) if verification.returncode == 0 else []
    if (not streams or int(streams[0].get("nb_read_packets", 0)) != count
            or (streams[0]["width"], streams[0]["height"]) != (plan.output_width, plan.output_height)):
        raise RuntimeError(tr('Segment optionnel incomplet ou dimensions incorrectes ; aucun segment invalide n’a été enregistré.'))
    if cancel.is_set(): _cancelled()
    if spec.settings_fingerprint() != fingerprint:
        raise RuntimeError(tr('Le preset ou le moteur a changé pendant le calcul du segment ; le segment modifié n’a pas été enregistré.'))
    # Scratch and export may be on different volumes.
    destination = manifest.work_dir / segment.filename
    staging = destination.with_suffix(destination.suffix + ".partial")
    try:
        if candidate.parent != destination.parent:
            shutil.copyfile(candidate, staging)
            candidate = staging
        os.replace(candidate, destination)
    finally:
        if staging.exists(): staging.unlink()
    segment.frames, segment.done = count, True
    manifest.record(segment)


def _native_arguments(spec, info):
    from .filters import sharpen_filter
    encode = spec.encode.resolve()
    rate = ["-r", f"{info.fps.numerator}/{info.fps.denominator}"]
    if encode.hardware and not spec.sharpen:
        return rate + _gpu_codec_args(spec) + ["-pix_fmt", "nv12"] + ffmpeg_io.bt709_tags(encode.codec) + spec.encode.extra_args
    sharpen = ["-vf", sharpen_filter(spec.sharpen)] if spec.sharpen else []
    return sharpen + rate + encode.codec_args(spec.encode.cq, spec.encode.preset, spec.encode.bframes) + spec.encode.extra_args


def _stream_native(spec, info, plan, manifest, geometry, route, cli, range_start, done, total_frames, per_frame, started, initial, fingerprint, progress, cancel):
    """One engine for the rest of the job, one encoder per segment. Returns the frames finished."""
    from .pipeline import JobCancelled, Progress
    size = StereoGeometry(spec.layout, plan.output_width, plan.output_height).eye_size
    absolute = range_start+done
    warmup = min(absolute, WARMUP_FRAMES) if spec.dlss5 or spec.dlss_sr else 0
    stage = processing_label(spec)
    last_report = 0.
    cache = scratch_root(per_frame * min(spec.segment_frames, total_frames-done))
    with tempfile.TemporaryDirectory(prefix="effects-", dir=cache, ignore_cleanup_errors=True) as name:
        folder = Path(name)
        stream = native_engine.EngineStream(spec, info, geometry, native_engine.chain_for(route[0]), cli, absolute, range_start+total_frames, warmup, size, folder, cancel)
        buffer = bytearray(stream.frame_bytes)
        arguments = _native_arguments(spec, info)
        packed = plan.output_width, plan.output_height
        try:
            while done < total_frames:
                if spec.settings_fingerprint() != fingerprint:
                    raise RuntimeError(tr('Le preset ou le moteur a changé pendant l’export. Recalculez un aperçu avec les nouveaux réglages.'))
                count = min(spec.segment_frames, total_frames-done)
                segment = Segment(manifest.next_index(), done, container=spec.encode.resolve().container)
                candidate = folder / segment.filename
                with tempfile.TemporaryFile(dir=folder) as log:
                    encoder = ffmpeg_io._popen(native_engine._encode_command(info, packed, arguments, candidate),
                                               stdin=subprocess.PIPE, stderr=log, bufsize=0)
                    try:
                        for written in range(count):
                            if not stream.read(buffer):
                                if cancel.is_set(): _cancelled()
                                raise RuntimeError(f"Native engine: {stream.error()}")
                            view, sent = memoryview(buffer), 0
                            while sent < len(view):
                                sent += encoder.stdin.write(view[sent:])
                            now = time.monotonic()
                            if progress and now - last_report >= .5:
                                last_report = now
                                moved = done+written+1-initial
                                progress(Progress(done+written+1, total_frames, moved/max(now-started, 1e-6), now-started, stage=stage))
                        encoder.stdin.close()
                        if encoder.wait() != 0:
                            log.seek(0)
                            raise RuntimeError(f"Encoding: {log.read().decode('utf-8', 'replace')[-400:]}")
                    finally:
                        if encoder.poll() is None:
                            encoder.kill()
                            encoder.wait()
                _commit_segment(spec, plan, manifest, segment, candidate, count, fingerprint, cancel)
                candidate.unlink(missing_ok=True)
                done += count
                elapsed = time.monotonic()-started
                if progress: progress(Progress(done, total_frames, (done-initial)/max(elapsed, 1e-6), elapsed))
        except (RuntimeError, OSError) as exc:
            if isinstance(exc, JobCancelled): raise
            if cancel.is_set(): _cancelled()
            LOGGER.warning("Native engine unavailable; using the provider: %s", exc)
        finally:
            stream.close()
    return done


def scratch_budget():
    try:
        free = shutil.disk_usage(tempfile.gettempdir()).free
    except OSError:
        return SCRATCH_BUDGET
    return max(SCRATCH_BUDGET, min(SCRATCH_CEILING, free//2))


def process_segments(spec, info, plan, manifest, range_start, range_end, total_frames, progress, cancel):
    from .pipeline import Progress
    cli = validate(spec)
    started, initial = time.monotonic(), manifest.resume_frame()
    done = initial
    last_rate, last_completed_elapsed = 0., 0.
    fingerprint = spec.settings_fingerprint()
    geometry = stage_geometry(spec, info, plan)
    eyes = 1 if spec.layout == "mono" else 2
    largest = max(w*h for _, (w, h) in geometry["steps"]) if geometry["steps"] else info.width*info.height//eyes
    biggest = max(plan.output_width*plan.output_height, largest*eyes)
    backend = _vsr_backend(spec, geometry)
    route = provider_route(spec, geometry, vsr_tail=backend is not None)
    native = native_engine.available(spec, info, route[0])
    if native:
        # No intermediate per-eye clips: only the final segment, or a lossless clip for the VSR tail.
        per_frame = int(biggest * GPU_OUTPUT_BYTES)
    elif gpu_source(spec, info) and spec.encode.resolve().hardware:
        per_frame = int(info.width * info.height * GPU_INPUT_BYTES + biggest * GPU_OUTPUT_BYTES)
    else:
        # Source RGB8 and output RGB10 stored losslessly, for both eyes combined.
        per_frame = info.width * info.height * 4 + biggest * 6
    chunk = min(spec.segment_frames, max(1, scratch_budget() // per_frame - WARMUP_FRAMES))
    # Segments from any transport concatenate: all of them are FFmpeg BT.709 output.
    manifest.encode_matrix = "bt709"
    manifest.save()
    LOGGER.info("Processing: %s, %d frames/segment; %s; %s", processing_label(spec), chunk,
                "native D3D12 engine" if native else "NVDEC/NVENC clips" if gpu_source(spec, info) else "lossless scratch clips",
                "final VSR on CUDA" if backend else "provider stages only")
    try:
        if native and backend is None and done < total_frames:
            done = _stream_native(spec, info, plan, manifest, geometry, route, cli, range_start, done, total_frames, per_frame, started, initial, fingerprint, progress, cancel)
            # Anything left means the engine stopped: the provider finishes from the last whole segment.
            native = False
            if done < total_frames:
                elapsed = time.monotonic()-started
                last_rate, last_completed_elapsed = (done-initial)/max(elapsed, 1e-6), elapsed
        while done < total_frames:
            if cancel.is_set(): _cancelled()
            if spec.settings_fingerprint() != fingerprint:
                raise RuntimeError(tr('Le preset ou le moteur a changé pendant l’export. Recalculez un aperçu avec les nouveaux réglages.'))
            count = min(chunk, total_frames-done)
            absolute = range_start+done
            warmup = min(absolute, WARMUP_FRAMES) if spec.dlss5 or spec.dlss_sr else 0
            required = per_frame * (count+warmup)
            cache = scratch_root(required)
            stage = processing_label(spec)
            def tick():
                elapsed = time.monotonic()-started
                remaining = max(1., (total_frames-done)/last_rate-(elapsed-last_completed_elapsed)) if last_rate > 0 else None
                if progress: progress(Progress(done, total_frames, last_rate, elapsed, stage=stage, eta_override=remaining))
            def relay(update):
                # _process counts this clip; the interface follows the whole job.
                elapsed = time.monotonic()-started
                rate = (update.frames_done-initial)/max(elapsed, 1e-6)
                if progress: progress(Progress(update.frames_done, total_frames, rate, elapsed, stage=stage))
            tick()
            timeout = max(1800, 20*(count+warmup))
            def frame_done(frames):
                # The engine reports inside a clip; the interface follows the whole job.
                elapsed = time.monotonic()-started
                moved = done+frames-initial
                if progress and moved > 0:
                    progress(Progress(done+frames, total_frames, moved/max(elapsed, 1e-6), elapsed, stage=stage))
            def run_native(arguments, output, size):
                nonlocal native
                from .pipeline import JobCancelled
                if not native: return False
                try:
                    native_engine.render(spec, info, plan, geometry, native_engine.chain_for(route[0]), cli, absolute, absolute+count,
                        warmup, size, arguments, output, folder, cancel, tick=tick, on_frame=frame_done, timeout=timeout)
                    return True
                except (RuntimeError, TimeoutError, OSError) as exc:
                    if isinstance(exc, JobCancelled): raise
                    LOGGER.warning("Native engine unavailable; using the provider: %s", exc)
                    native = False
                    Path(output).unlink(missing_ok=True)
                    return False
            with tempfile.TemporaryDirectory(prefix="effects-", dir=cache, ignore_cleanup_errors=True) as name:
                folder = Path(name)
                if backend is not None:
                    packed = folder / "packed.mp4"
                    size = route[1]
                    lossless = ["-frames:v", str(count), "-r", f"{info.fps.numerator}/{info.fps.denominator}", *ffmpeg_io.LOSSLESS_NVENC]
                    if not run_native([*ffmpeg_io.LOSSLESS_NVENC, *ffmpeg_io.bt709_tags("hevc")], packed, size):
                        paths = render_clip(spec, info, plan, absolute, absolute+count, folder, cancel, warmup=warmup, tick=tick,
                                            timeout=timeout, vsr_tail=True)
                        _assemble(paths, spec, plan, warmup, folder, cancel, tick,
                            {"gpu": lossless, "cpu": lossless + ffmpeg_io.bt709_tags("hevc"), "codec": "hevc", "resize": False, "timeout": timeout},
                            packed, eye_size=size)
                    _run_vsr_tail(spec, info, plan, manifest, packed, done, count, total_frames, backend, relay, cancel)
                    if cancel.is_set(): _cancelled()
                else:
                    segment = Segment(manifest.next_index(), done, container=spec.encode.resolve().container)
                    candidate = folder / segment.filename
                    rate = ["-frames:v", str(count), "-r", f"{info.fps.numerator}/{info.fps.denominator}"]
                    codec = [*spec.encode.resolve().codec_args(spec.encode.cq, spec.encode.preset, spec.encode.bframes),
                             *spec.encode.extra_args]
                    gpu = _gpu_codec_args(spec) if spec.encode.resolve().hardware else []
                    eye_target = StereoGeometry(spec.layout, plan.output_width, plan.output_height).eye_size
                    if not run_native(_native_arguments(spec, info), candidate, eye_target):
                        paths = render_clip(spec, info, plan, absolute, absolute+count, folder, cancel, warmup=warmup, tick=tick, timeout=timeout)
                        _assemble(paths, spec, plan, warmup, folder, cancel, tick,
                            {"gpu": rate+gpu, "cpu": rate+codec, "codec": spec.encode.resolve().codec, "resize": True, "timeout": timeout}, candidate)
                    _commit_segment(spec, plan, manifest, segment, candidate, count, fingerprint, cancel)
            done += count
            elapsed = time.monotonic()-started
            last_rate, last_completed_elapsed = (done-initial)/max(elapsed, 1e-6), elapsed
            if progress: progress(Progress(done, total_frames, last_rate, elapsed))
    finally:
        if backend is not None:
            backend.free_memory()
