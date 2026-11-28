"""Threaded decode -> VSR -> encode pipeline with segmented, resumable output.

Three stages run concurrently, joined by bounded queues so a slow stage applies
backpressure instead of growing memory without limit. Measured on an A4000, VSR
runs at ~109 fps for 1080p->4K while a single NVENC session sustains far less,
so the encoder is normally the limiting stage and the queues sit full.
"""

from __future__ import annotations

from ..i18n import tr
import logging
import json
import queue
import threading
import time
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from typing import Callable

from . import ffmpeg_io
from .dimensions import (
    DimensionPlan, fit_dimensions_preserving_aspect, plan_dimensions,
    preset_dimensions, scale_to_dimensions,
)
from .ffmpeg_io import FrameReader, FrameWriter, MediaInfo
from .gpu_backend import GpuBackend, get_backend
from .jobspec import DLSS_SR_MODES, HdrPolicy, JobSpec, SizeMode, native_target_required
from .naming import resolve_output
from .segments import Manifest, Segment, open_or_create
from .vsr_engine import VsrEngine
from .stereo_engine import StereoEngine
from .vr import StereoGeometry, align_packed, metadata, validate_export
from . import cuda_encode, cuda_decode

LOGGER = logging.getLogger(__name__)

# Bounded so host RAM stays flat: a 4K rgb24 frame is ~25 MB, so 6 slots per
# queue caps the in-flight buffers at a few hundred MB.
QUEUE_DEPTH = 2

_SENTINEL = object()


class JobCancelled(RuntimeError):
    """Raised when a job stops because its cancel event was set."""


class HdrSourceError(RuntimeError):
    """Raised when an HDR/10-bit source is given and the policy is REFUSE."""


@dataclass
class Progress:
    frames_done: int
    total_frames: int
    fps: float
    elapsed: float
    stage: str = "processing"
    eta_override: float | None = None

    @property
    def fraction(self) -> float:
        return self.frames_done / self.total_frames if self.total_frames else 0.0

    @property
    def eta_seconds(self) -> float:
        if self.eta_override is not None: return max(0., self.eta_override)
        remaining = max(0, self.total_frames - self.frames_done)
        return remaining / self.fps if self.fps > 0 else 0.0


ProgressCallback = Callable[[Progress], None]


def _unscaled_plan(spec: JobSpec, info: MediaInfo) -> DimensionPlan:
    """With resizing off, the file keeps the size DLSS SR reaches, or the source size."""
    source = StereoGeometry(spec.layout, info.width, info.height)
    eye = source.eye_size
    if spec.dlss_sr:
        eye = tuple(2*ceil(value*DLSS_SR_MODES[spec.dlss_sr_mode]/2) for value in eye)
    width, height = 2*(eye[0]//2)*source.columns, 2*(eye[1]//2)*source.rows
    return DimensionPlan(width, height, width, height)


def resolve_plan(spec: JobSpec, info: MediaInfo) -> DimensionPlan:
    """Turn the job's sizing request into a concrete dimension plan."""
    StereoGeometry(spec.layout, info.width, info.height)
    if spec.scale_filter == "off" and not spec.rtx_vsr:
        return _unscaled_plan(spec, info)
    if spec.size_mode == SizeMode.PRESET:
        if spec.projection != "flat":
            from .dimensions import RESOLUTION_PRESETS, AlreadyLargeEnough
            edge = RESOLUTION_PRESETS[spec.preset][0]
            factor = edge / max(info.width, info.height)
            if factor <= 1:
                raise AlreadyLargeEnough(tr('La source atteint déjà cette cible. Choisissez une cible supérieure ou le mode natif.'))
            width, height = info.width * factor, info.height * factor
        else:
            width, height = preset_dimensions(
                input_width=info.width, input_height=info.height,
                preset=spec.preset, sample_aspect=info.sample_aspect,
            )
    elif spec.size_mode == SizeMode.SCALE:
        width, height = scale_to_dimensions(
            input_width=info.width, input_height=info.height, scale=spec.scale
        )
    elif spec.size_mode == SizeMode.EXACT:
        width, height = spec.width, spec.height
    elif spec.size_mode == SizeMode.FIT:
        width, height = fit_dimensions_preserving_aspect(
            input_width=info.width, input_height=info.height,
            target_width=spec.width, target_height=spec.height,
        )
    else:
        raise ValueError(f"Unhandled size mode {spec.size_mode}")

    same_size = native_target_required(spec.quality, spec.rtx_vsr, spec.dlss_sr, spec.chain_order)
    if same_size:
        # Denoise/deblur cannot rescale; alignment rounding must not shift the size.
        width, height = info.width, info.height

    if spec.layout != "mono":
        if spec.size_mode == SizeMode.EXACT or same_size:
            g = StereoGeometry(spec.layout, int(width), int(height))
            if any(v % 8 for v in g.eye_size):
                raise ValueError(tr('La taille exacte doit être un multiple de 8 pour chaque œil (16 sur l’axe partagé).'))
        else:
            width, height = align_packed(width, height, spec.layout)

    return plan_dimensions(
        input_width=info.width,
        input_height=info.height,
        requested_width=width,
        requested_height=height,
        allow_same_size=same_size,
    )


def _frame_range(spec: JobSpec, info: MediaInfo) -> tuple[int, int]:
    """Absolute [start, end) frame indices selected by the job's time range."""
    fps = float(info.fps)
    start = int(round((spec.start_seconds or 0.0) * fps))
    if spec.end_seconds is not None:
        end = int(round(spec.end_seconds * fps))
    else:
        end = info.nb_frames
    start = max(0, start)
    if info.nb_frames:
        end = min(end, info.nb_frames)
    if end <= start:
        raise ValueError(
            f"Empty time range: frames [{start}, {end}) of {info.nb_frames}"
        )
    return start, end


def _check_hdr(spec: JobSpec, info: MediaInfo) -> bool:
    """Decide whether to tonemap, or refuse. Returns True to insert a tonemap."""
    if not info.needs_sdr_conversion:
        return False
    if spec.hdr_policy == HdrPolicy.TONEMAP:
        LOGGER.warning(
            "%s is HDR/high-bit-depth (%s, transfer=%s); tonemapping to 8-bit bt709",
            info.path.name, info.pix_fmt, info.color_transfer or "unset",
        )
        return True
    raise HdrSourceError(
        f"{info.path.name} is HDR or high-bit-depth (pix_fmt={info.pix_fmt}, "
        f"transfer={info.color_transfer or 'unset'}). RTX VSR processes 8-bit SDR "
        "only. Choose the tonemap policy to convert to SDR bt709 first, which "
        "will visibly change the grade."
    )


def work_dir_for(spec: JobSpec) -> Path:
    return spec.output.parent / f".{spec.output.stem}.rtxvsr"


def run_job(
    spec: JobSpec,
    *,
    backend: GpuBackend | None = None,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
    resume: bool = True,
) -> Path:
    """Process one job end to end and return the muxed output path."""
    cancel = cancel or threading.Event()
    info = ffmpeg_io.probe(spec.source)
    tonemap = _check_hdr(spec, info)
    plan = resolve_plan(spec, info)
    validate_export(spec, plan)
    range_start, range_end = _frame_range(spec, info)
    total_frames = range_end - range_start

    fmt = spec.encode.resolve()
    if fmt.hardware and not ffmpeg_io.probe_encoder(fmt.codec):
        raise RuntimeError(
            f"{fmt.codec} is not usable on this GPU. ffmpeg lists encoders its "
            "build supports, not ones the hardware has (AV1 encode needs Ada or "
            "newer). Pick a different output format."
        )

    if spec.output.suffix.lower() != fmt.suffix:
        spec.output = spec.output.with_suffix(fmt.suffix)
        LOGGER.info("output container set to %s for %s", fmt.suffix, fmt.label)

    # Pick the final name before the work directory is derived from it, so a
    # resumed run lands in the same place. A partial job has not written its
    # output yet, so resuming reuses the same name rather than sliding to (2).
    spec.output = resolve_output(spec.output, overwrite=spec.overwrite)

    work_dir = work_dir_for(spec)
    manifest, resume_frame = open_or_create(
        work_dir=work_dir,
        source=spec.source,
        fingerprint=spec.settings_fingerprint(),
        resume=resume,
        fps_num=info.fps.numerator,
        fps_den=info.fps.denominator,
        total_frames=total_frames,
        out_width=plan.output_width,
        out_height=plan.output_height,
        segment_frames=spec.segment_frames,
    )

    LOGGER.info(
        "%s: %dx%d -> %dx%d, %s, frames %d..%d%s",
        spec.source.name, info.width, info.height,
        plan.output_width, plan.output_height, spec.quality,
        range_start, range_end,
        f" (resuming at +{resume_frame})" if resume_frame else "",
    )

    if resume_frame >= total_frames:
        LOGGER.info("all segments already complete; muxing")
    else:
        from . import gpu_resize, optional_effects
        if optional_effects.resize_only(spec):
            if not fmt.hardware:
                gpu_resize.process_segments(spec, info, plan, manifest, range_start, total_frames, progress, cancel,
                                            software=True, tonemap=tonemap)
            elif gpu_resize.available(spec, info, plan):
                try:
                    gpu_resize.process_segments(spec, info, plan, manifest, range_start, total_frames, progress, cancel)
                except (RuntimeError, OSError) as exc:
                    if isinstance(exc, JobCancelled): raise
                    LOGGER.warning("Direct GPU resize unavailable; using the CUDA pipeline: %s", exc)
            resume_frame = manifest.resume_frame()
            if resume_frame < total_frames:
                _run_vsr(spec, info, plan, manifest, range_start, range_end, resume_frame,
                    total_frames, tonemap, backend, progress, cancel, resize_only=True)
        elif optional_effects.enabled(spec):
            optional_effects.process_segments(spec, info, plan, manifest, range_start,
                range_end, total_frames, progress, cancel)
        else:
            _run_vsr(spec, info, plan, manifest, range_start, range_end, resume_frame,
                total_frames, tonemap, backend, progress, cancel)

    if cancel.is_set():
        raise JobCancelled(
            f"Cancelled. {manifest.resume_frame()} frames are saved in "
            f"{work_dir}; rerun the same job to resume."
        )

    if progress:
        progress(Progress(total_frames, total_frames, 0.0, 0.0, stage="muxing"))

    ffmpeg_io.concat_and_mux(
        manifest.segment_paths(), spec.source, spec.output,
        copy_audio=spec.copy_audio,
        copy_subtitles=spec.copy_subtitles,
        audio_offset=range_start / float(info.fps),
        duration=total_frames / float(info.fps),
        overwrite=spec.overwrite,
        stereo_mode={"sbs": "left_right", "hsbs": "left_right", "tb": "top_bottom", "htb": "top_bottom"}.get(spec.layout, "mono"),
        projection=spec.projection,
    )
    sidecar = spec.output.with_suffix(spec.output.suffix + ".videostudio.json")
    sidecar.write_text(json.dumps(metadata(spec, plan), ensure_ascii=False, indent=2), encoding="utf-8")
    manifest.cleanup()
    LOGGER.info("wrote %s", spec.output)
    return spec.output


def _run_vsr(spec, info, plan, manifest, range_start, range_end, resume_frame,
             total_frames, tonemap, backend, progress, cancel, *, resize_only=False):
    own_backend = backend is None
    backend = backend or get_backend()
    try:
        _process(
            spec, info, plan, manifest,
            decode_start=range_start + resume_frame,
            decode_end=range_end,
            frames_done=resume_frame,
            total_frames=total_frames,
            tonemap=tonemap,
            backend=backend,
            progress=progress,
            cancel=cancel,
            resize_only=resize_only,
        )
    finally:
        if own_backend:
            backend.free_memory()

def _process(
    spec: JobSpec,
    info: MediaInfo,
    plan: DimensionPlan,
    manifest: Manifest,
    *,
    decode_start: int,
    decode_end: int,
    frames_done: int,
    total_frames: int,
    tonemap: bool,
    backend: GpuBackend,
    progress: ProgressCallback | None,
    cancel: threading.Event,
    resize_only: bool = False,
) -> None:
    q_raw: queue.Queue = queue.Queue(maxsize=QUEUE_DEPTH)
    q_out: queue.Queue = queue.Queue(maxsize=QUEUE_DEPTH)
    errors: list[BaseException] = []
    direct_encode = cuda_encode.available(spec, backend)
    direct_decode = direct_encode and cuda_decode.available(spec, info, tonemap, backend)
    nv12_decode = (direct_encode and not tonemap and not spec.denoise and info.pix_fmt in {"yuv420p", "nv12"}
        and info.color_space in {"", "unknown", "bt709", "smpte170m", "bt470bg"})
    # Old manifests were decoded with FFmpeg. Keep the same color conversion
    # while resuming them; NVENC can still consume the new GPU output directly.
    if frames_done and manifest.decode_backend != "nvdec":
        direct_decode = False
    manifest.decode_backend = "nvdec" if direct_decode else "ffmpeg"
    legacy_color = direct_encode and bool(frames_done) and manifest.encode_matrix != "bt709"
    if not legacy_color:
        manifest.encode_matrix = "bt709"
    color_space = info.color_space if legacy_color else ffmpeg_io.effective_color_space(info)
    manifest.save()
    LOGGER.info("Video transport: decode=%s, encode=%s", "NVDEC CUDA" if direct_decode else "FFmpeg NV12 + CUDA color conversion" if nv12_decode else "FFmpeg CPU",
                "CUDA -> NVENC direct" if direct_encode else "FFmpeg RGB pipe")

    def fail(exc: BaseException) -> None:
        LOGGER.error("pipeline stage failed: %s", exc)
        errors.append(exc)
        cancel.set()

    def put(q: queue.Queue, item) -> bool:
        """Blocking put that stays responsive to cancellation."""
        while not cancel.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def take(q: queue.Queue):
        while not cancel.is_set():
            try:
                return q.get(timeout=0.2)
            except queue.Empty:
                continue
        return _SENTINEL

    # ---- stage 1: decode ------------------------------------------------
    def decode() -> None:
        try:
            if direct_decode:
                emitted = 0
                try:
                    with cuda_decode.CudaFrameReader(replace(info, color_space=color_space), backend, decode_start, decode_end) as reader:
                        for buf in reader.frames():
                            if not put(q_raw, buf):
                                return
                            emitted += 1
                except Exception as exc:
                    if emitted or cancel.is_set():
                        raise
                    LOGGER.warning("NVDEC initialization failed; using FFmpeg decode: %s", exc)
                    manifest.decode_backend = "ffmpeg"
                    manifest.save()
                else:
                    return
            hardware = nv12_decode and info.codec in {"h264", "hevc", "vp9", "av1"}
            for accelerated in ([True, False] if hardware else [False]):
                emitted = 0
                try:
                    with FrameReader(info, start_frame=decode_start, end_frame=decode_end,
                            tonemap=tonemap, denoise=spec.denoise,
                            pixel_format="nv12" if nv12_decode else "rgb24", hwaccel=accelerated) as reader:
                        for buf in reader.frames():
                            if not put(q_raw, buf):
                                return
                            emitted += 1
                except Exception as exc:
                    if accelerated and not emitted and not cancel.is_set():
                        LOGGER.warning("FFmpeg NVDEC unavailable; using software decode: %s", exc)
                        continue
                    raise
                return
        except BaseException as exc:  # noqa: BLE001
            if not cancel.is_set():
                fail(exc)
        finally:
            put(q_raw, _SENTINEL)

    # ---- stage 2: upscale ------------------------------------------------
    def upscale() -> None:
        try:
            LOGGER.info("Image processing: %s", f"CUDA {spec.final_filter} resize (no AI)" if resize_only else "RTX VSR")
            with StereoEngine(backend, plan, spec.quality, layout=spec.layout, swap_eyes=spec.swap_eyes,
                              resize_only=resize_only, resize_filter=spec.final_filter) as engine:
                while True:
                    item = take(q_raw)
                    if item is _SENTINEL:
                        return
                    if direct_encode:
                        if isinstance(item, bytes):
                            if nv12_decode:
                                rgb = backend.nv12_to_rgb24(item, info.height, info.width, color_space, info.color_range)
                                out = engine.run_cuda_frame(rgb, info.height, info.width)
                            else:
                                out = engine.run_cuda_rgb24(item, info.height, info.width)
                        else:
                            out = engine.run_cuda_frame(item, info.height, info.width)
                    else:
                        out = engine.run_rgb24_buffer(item, info.height, info.width)
                    if not put(q_out, out):
                        return
        except BaseException as exc:  # noqa: BLE001
            fail(exc)
        finally:
            put(q_out, _SENTINEL)

    # ---- stage 3: encode into rotating segments ---------------------------
    def encode() -> None:
        writer: FrameWriter | None = None
        segment: Segment | None = None
        done = frames_done
        started = time.perf_counter()
        last_report = 0.0

        def close_segment() -> None:
            nonlocal writer, segment
            if writer is None or segment is None:
                return
            writer.__exit__(None, None, None)
            segment.done = True
            manifest.record(segment)
            LOGGER.info("segment %s complete (%d frames)", segment.filename, segment.frames)
            writer, segment = None, None
            if progress:
                elapsed = time.perf_counter()-started
                progress(Progress(done, total_frames, (done-frames_done)/max(elapsed, 1e-6), elapsed))

        try:
            while True:
                item = take(q_out)
                if item is _SENTINEL:
                    break

                if writer is None:
                    segment = Segment(
                        index=manifest.next_index(), start_frame=done,
                        container=spec.encode.resolve().container,
                    )
                    if direct_encode:
                        writer = cuda_encode.CudaFrameWriter(manifest.work_dir / segment.filename,
                            plan.output_width, plan.output_height, info.fps, spec.encode, backend, legacy_rgba=legacy_color)
                    else:
                        writer = FrameWriter(manifest.work_dir / segment.filename,
                            plan.output_width, plan.output_height, info.fps, spec.encode, sharpen=spec.sharpen)
                    writer.__enter__()

                writer.write(item)
                segment.frames += 1
                done += 1

                if segment.frames >= spec.segment_frames:
                    close_segment()

                now = time.perf_counter()
                if progress and now - last_report >= 0.5:
                    elapsed = now - started
                    rate = (done - frames_done) / elapsed if elapsed > 0 else 0.0
                    progress(Progress(done, total_frames, rate, elapsed))
                    last_report = now

            close_segment()
            if progress:
                elapsed = time.perf_counter() - started
                rate = (done - frames_done) / elapsed if elapsed > 0 else 0.0
                progress(Progress(done, total_frames, rate, elapsed))
        except BaseException as exc:  # noqa: BLE001
            # Keep whatever is already flushed: a partial segment is discarded on
            # resume, but every closed one is reusable.
            if writer is not None:
                try:
                    writer.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass
            fail(exc)

    threads = [
        threading.Thread(target=decode, name="decode", daemon=True),
        threading.Thread(target=upscale, name="upscale", daemon=True),
        threading.Thread(target=encode, name="encode", daemon=True),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        raise errors[0]
    if not cancel.is_set() and manifest.resume_frame() != total_frames:
        raise RuntimeError(tr('Décodage incomplet : {v0} / {v1} images. Les segments sont conservés.', v0=manifest.resume_frame(), v1=total_frames))
