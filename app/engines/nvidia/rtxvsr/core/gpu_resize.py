"""Resize without AI in one FFmpeg process: NVDEC, scale_cuda, NVENC.

No frame reaches system memory, so only the hardware decoder and encoder set the rate.
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import threading
import time

from . import ffmpeg_io
from .filters import denoise_filter, sharpen_filter
from .optional_effects import GPU_MAX_SIDE, _cancelled, _commit_segment, _gpu_codec_args, gpu_source, processing_label
from .segments import Segment
from .vr import StereoGeometry

LOGGER = logging.getLogger(__name__)
# A new process costs about a second, so segments stay long; a stop loses at most one minute of work.
SEGMENT_FRAMES = 3000
STALL_SECONDS = 300


def available(spec, info, plan) -> bool:
    return (os.environ.get("CYVR_GPU_RESIZE") != "0" and gpu_source(spec, info)
            and spec.encode.resolve().hardware and not spec.sharpen and not spec.encode.extra_args
            and not (info.width % 2 or info.height % 2)
            and max(info.width, info.height, plan.output_width, plan.output_height) <= GPU_MAX_SIDE)


def command(spec, info, plan, start, count, output) -> list[str]:
    source = StereoGeometry(spec.layout, info.width, info.height)
    target = StereoGeometry(spec.layout, plan.output_width, plan.output_height)
    iw, ih = source.eye_size
    ow, oh = target.eye_size
    eyes = source.rows * source.columns
    seek = ["-ss", f"{start/float(info.fps):.6f}"] if start else []
    cmd = [ffmpeg_io._tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-nostats",
           "-progress", "pipe:1", "-init_hw_device", "cuda=gpu", "-filter_hw_device", "gpu"]
    for eye in reversed(range(eyes)) if spec.swap_eyes else range(eyes):
        y, x = divmod(eye, source.columns)
        crop = ["-crop", f"{y*ih}x{info.height-(y+1)*ih}x{x*iw}x{info.width-(x+1)*iw}"] if eyes > 1 else []
        cmd += ["-hwaccel", "cuda", "-hwaccel_device", "gpu", "-hwaccel_output_format", "cuda",
                "-c:v", info.codec+"_cuvid", *crop, *seek, "-noautorotate", "-i", str(info.path)]
    scale = "scale_cuda=format=nv12" if (iw, ih) == (ow, oh) else f"scale_cuda={ow}:{oh}:interp_algo={spec.final_filter}:format=nv12"
    crop = 0, 0
    if eyes == 1:
        filters = f"[0:v]{scale},setsar=1[out]"
    else:
        # pad_cuda and overlay_cuda round the canvas up to 32 pixels; the extra
        # black border stays outside the decoded picture.
        crop = -target.width % 32, -target.height % 32
        offset = f"{ow}:0" if source.columns == 2 else f"0:{oh}"
        filters = (f"[0:v]{scale},pad_cuda={target.width}:{target.height}:0:0[left];[1:v]{scale}[right];"
                   f"[left][right]overlay_cuda={offset},setsar=1[out]")
    codec = spec.encode.resolve().codec
    return [*cmd, "-filter_complex", filters, "-map", "[out]", "-frames:v", str(count), "-an", "-sn", "-dn",
            "-r", f"{info.fps.numerator}/{info.fps.denominator}", *_gpu_codec_args(spec),
            *ffmpeg_io.bt709_tags(codec, crop), str(output)]


def software_command(spec, info, plan, start, count, output, tonemap):
    source = StereoGeometry(spec.layout, info.width, info.height)
    target = StereoGeometry(spec.layout, plan.output_width, plan.output_height)
    iw, ih = source.eye_size
    ow, oh = target.eye_size
    warmup = min(start, round(10 * float(info.fps))) if spec.denoise else 0
    seek = max(0, start - warmup) / float(info.fps)
    flags = spec.final_filter
    chain = [ffmpeg_io.tonemap_filter() if tonemap else None,
             denoise_filter(spec.denoise),
             f"trim=start_frame={warmup}" if warmup else None,
             "setpts=PTS-STARTPTS"]
    prefix = ",".join(stage for stage in chain if stage)
    scale = f"scale={ow}:{oh}:flags={flags},setsar=1"
    if spec.layout == "mono":
        filters = f"[0:v]{prefix},{scale}"
    else:
        crops = [f"crop={iw}:{ih}:{eye % source.columns * iw}:{eye // source.columns * ih}"
                 for eye in range(2)]
        if spec.swap_eyes:
            crops.reverse()
        stack = "hstack" if source.columns == 2 else "vstack"
        filters = (f"[0:v]{prefix},split[a][b];"
                   f"[a]{crops[0]},{scale}[left];[b]{crops[1]},{scale}[right];"
                   f"[left][right]{stack}=inputs=2")
    sharpen = sharpen_filter(spec.sharpen)
    if sharpen:
        filters += "," + sharpen
    encode = spec.encode
    threads = str(min(4, os.cpu_count() or 1))
    return [ffmpeg_io._tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-nostats",
            "-progress", "pipe:1", "-ss", f"{seek:.9f}", "-threads", threads,
            "-noautorotate", "-i", str(info.path), "-filter_complex_threads", threads,
            "-filter_complex", filters + "[out]", "-map", "[out]", "-frames:v", str(count),
            "-an", "-sn", "-dn", "-r", f"{info.fps.numerator}/{info.fps.denominator}", "-threads", threads,
            *encode.resolve().codec_args(encode.cq, encode.preset, encode.bframes),
            *encode.extra_args, str(output)]


def _encode(cmd, folder, cancel, report):
    """Run one segment, relaying FFmpeg's frame counter until it exits."""
    with tempfile.TemporaryFile(dir=folder) as log:
        process = ffmpeg_io._popen(cmd, stdout=subprocess.PIPE, stderr=log)
        frames = [0, time.monotonic()]

        def read():
            for line in process.stdout:
                if line.startswith(b"frame=") and int(line[6:]) != frames[0]:
                    frames[:] = int(line[6:]), time.monotonic()

        reader = threading.Thread(target=read, name="resize-progress", daemon=True)
        reader.start()
        try:
            while process.poll() is None:
                if cancel.wait(.2): _cancelled()
                if time.monotonic() - frames[1] > STALL_SECONDS:
                    raise RuntimeError("FFmpeg stopped producing frames")
                report(frames[0])
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            reader.join(timeout=5)
            process.stdout.close()
        if process.returncode:
            log.seek(0)
            raise RuntimeError(f"FFmpeg resize: {log.read().decode('utf-8', 'replace')[-400:]}")


def process_segments(spec, info, plan, manifest, range_start, total_frames, progress, cancel, *,
                     software=False, tonemap=False):
    from .pipeline import Progress
    initial = done = manifest.resume_frame()
    fingerprint = spec.settings_fingerprint()
    manifest.decode_backend, manifest.encode_matrix = ("ffmpeg" if software else "nvdec"), "bt709"
    manifest.save()
    started = time.monotonic()
    stage = "FFmpeg resize" if software else processing_label(spec)
    LOGGER.info("Video transport: %s", "FFmpeg software resize" if software else "NVDEC → scale_cuda → NVENC")

    def report(frames):
        if progress:
            elapsed = time.monotonic()-started
            moved = done+frames-initial
            progress(Progress(done+frames, total_frames, moved/max(elapsed, 1e-6), elapsed, stage=stage))

    while done < total_frames:
        count = min(max(spec.segment_frames, SEGMENT_FRAMES), total_frames-done)
        segment = Segment(manifest.next_index(), done, container=spec.encode.resolve().container)
        candidate = manifest.work_dir / f"partial-{segment.filename}"
        try:
            args = (software_command(spec, info, plan, range_start + done, count, candidate, tonemap) if software
                    else command(spec, info, plan, range_start + done, count, candidate))
            _encode(args, manifest.work_dir, cancel, report)
            _commit_segment(spec, plan, manifest, segment, candidate, count, fingerprint, cancel)
        finally:
            candidate.unlink(missing_ok=True)
        done += count
    report(0)
