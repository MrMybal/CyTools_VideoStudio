"""The conversion itself, orchestrated as two streaming passes over the source.

Pass A estimates the depth segment by segment, aligns consecutive segments on their
overlap so the stereo never jumps, filters the sequence in time and stores it as float16
next to the job. Pass B decodes the frames again, synthesises the two eyes, fills the
disocclusions, upscales if asked and writes the packed file.

Two passes instead of one are deliberate: the disparity of a whole clip must be mapped
from one depth range, and that range is only known once the clip has been measured.
Everything is bounded by the segment size, so a long file costs disk, not memory.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

import media
from pipeline_spec import (MATROSKA_STEREO_MODE, MP4_STEREO_MODE, even, final_eye_size,
                           packed_size)
from . import depth as depth_module, inpaint, warp

MAX_TEMPORAL_CANDIDATES = 4


class PipelineError(RuntimeError):
    """A business failure with a message meant for the person running the Tool."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class Progress:
    """Atomic single-file progress, polled by the handler that owns the job."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.last = 0.0
        self.state = {'phase': 'Starting', 'percent': 0.0}

    def publish(self, **fields):
        if not self.path:
            return
        self.state.update(fields)
        now = time.monotonic()
        if now - self.last < 0.4 and self.state.get('percent', 0) < 100:
            return
        self.last = now
        temporary = self.path.with_name(self.path.name + '.tmp')
        try:
            temporary.write_text(json.dumps(self.state), encoding='utf-8')
            temporary.replace(self.path)
        except OSError:
            pass


# --------------------------------------------------------------------------- devices

def resolve_device(request, gpu_index):
    """Return (device string, description). `auto` never claims a GPU it cannot use."""
    available = torch.cuda.is_available()
    count = torch.cuda.device_count() if available else 0
    if request == 'cpu' or (request == 'auto' and not available):
        return 'cpu', {'device': 'cpu', 'reason': 'requested' if request == 'cpu'
                       else 'no usable CUDA device was found',
                       'cudaAvailable': bool(available)}
    if request == 'cuda' and not available:
        raise PipelineError('MissingDependency',
                            'CUDA was requested but this engine environment reports no usable '
                            'NVIDIA device. Run diagnose_backend, or select the cpu device.')
    index = int(gpu_index)
    if index >= count:
        raise PipelineError('InvalidParameters',
                            'GPU index {} does not exist: {} CUDA device(s) visible.'
                            .format(index, count))
    name = torch.cuda.get_device_name(index)
    return f'cuda:{index}', {'device': f'cuda:{index}', 'name': name,
                             'totalVramBytes': int(torch.cuda.get_device_properties(index)
                                                   .total_memory),
                             'cudaAvailable': True}


def peak_vram(device):
    if device.startswith('cuda'):
        try:
            return int(torch.cuda.max_memory_allocated(device))
        except Exception:
            return 0
    return 0


# ---------------------------------------------------------------------- frame helpers

def to_tensor(frame_bytes, width, height, device):
    array = np.frombuffer(frame_bytes, dtype=np.uint8).reshape(height, width, 3)
    tensor = torch.from_numpy(array.copy()).to(device)
    return tensor.permute(2, 0, 1).to(torch.float32) / 255.0


def to_bytes(tensor):
    array = (tensor.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)
    return array.permute(1, 2, 0).contiguous().cpu().numpy().tobytes()


def resize(tensor, width, height, mode='bilinear'):
    if tensor.shape[-1] == width and tensor.shape[-2] == height:
        return tensor
    single = tensor.ndim == 3
    batch = tensor.unsqueeze(0) if single else tensor
    kwargs = {'antialias': True, 'align_corners': False} if mode in ('bilinear', 'bicubic') else {}
    result = torch.nn.functional.interpolate(batch, size=(height, width), mode=mode, **kwargs)
    return result[0] if single else result


def fit_inside(width, height, maximum):
    """Keep the aspect ratio while capping the longest side."""
    longest = max(width, height)
    if longest <= maximum:
        return even(width), even(height)
    ratio = maximum / float(longest)
    return even(width * ratio), even(height * ratio)


def pack(left, right, output_format, per_eye):
    """Assemble the two eyes into the requested layout. Returns [3, H, W]."""
    width, height = per_eye
    if output_format == 'sbs_full':
        return torch.cat([left, right], dim=2)
    if output_format == 'sbs_half':
        half = even(width // 2)
        return torch.cat([resize(left, half, height), resize(right, half, height)], dim=2)
    if output_format == 'top_bottom_full':
        return torch.cat([left, right], dim=1)
    if output_format == 'top_bottom_half':
        half = even(height // 2)
        return torch.cat([resize(left, width, half), resize(right, width, half)], dim=1)
    if output_format == 'anaglyph_red_cyan':
        return torch.stack([left[0], right[1], right[2]], dim=0)
    raise PipelineError('InvalidParameters', 'Unsupported output format: ' + str(output_format))


# ------------------------------------------------------------------------- pass A

def estimate_depth_pass(parameters, workspace, device, progress, *, ffmpeg='',
                        span=(0.0, 45.0), log=None):
    """Pass A. Returns the description of the stored depth segments."""
    started = time.monotonic()
    info = parameters['_source_info']
    width, height = fit_inside(info['width'], info['height'],
                               int(parameters['depth_max_resolution']))
    estimator = DepthResources.acquire_depth(parameters, device)
    overlap = int(parameters['segment_overlap'])
    segment_frames = max(int(parameters['segment_frames']), overlap + 8)
    store = Path(workspace) / 'depth'
    store.mkdir(parents=True, exist_ok=True)
    reader = media.FrameReader(parameters['_input_path'], ffmpeg=ffmpeg, width=width,
                               height=height, start_seconds=parameters['start_seconds'],
                               duration_seconds=parameters['duration_seconds'],
                               fps=parameters.get('output_fps') or None)
    expected = parameters['_expected_frames']
    frame_limit = int(parameters['frame_limit']) or 0
    low, high = span
    segments, samples = [], []
    cuts_total = []
    previous_tail_depth = None
    produced = 0
    carry_frames = []
    try:
        while True:
            frames = list(carry_frames)
            fresh = 0
            while len(frames) < segment_frames:
                raw = reader.read()
                if raw is None:
                    break
                frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3))
                fresh += 1
                if frame_limit and produced + fresh >= frame_limit:
                    break
            if fresh == 0:
                break
            stack = np.stack(frames)
            cuts = depth_module.detect_cuts(frames, float(parameters['scene_cut_threshold']))
            raw_depth = estimator.infer(stack, input_size=int(parameters['depth_input_size']),
                                        window=int(parameters['depth_window_frames']))
            carried = len(carry_frames)
            if previous_tail_depth is not None and carried:
                # A cut inside the overlap means the two segments describe different shots,
                # so their depth ranges must not be forced onto each other.
                if any(index < carried for index in cuts):
                    scale, offset = 1.0, 0.0
                else:
                    scale, offset = depth_module.align_to_reference(raw_depth[:carried],
                                                                    previous_tail_depth)
                raw_depth = raw_depth * scale + offset
            filtered = depth_module.temporal_filter(raw_depth,
                                                    float(parameters['temporal_strength']), cuts)
            emitted = filtered[carried:]
            if frame_limit:
                emitted = emitted[:max(0, frame_limit - produced)]
            if emitted.shape[0]:
                path = store / f'segment-{len(segments):05d}.npy'
                np.save(path, emitted.astype(np.float16))
                segments.append({'file': path.name, 'start': produced,
                                 'frames': int(emitted.shape[0])})
                step = max(1, emitted.shape[0] // 4)
                samples.append(emitted[::step, ::4, ::4].astype(np.float32).reshape(-1))
                cuts_total += [produced + index - carried for index in cuts if index >= carried]
                produced += int(emitted.shape[0])
            percent = low + (high - low) * min(1.0, produced / max(expected, 1)) if expected \
                else low
            progress.publish(phase='Estimating video depth', percent=round(percent, 2),
                             frames=produced, segments=len(segments))
            if frame_limit and produced >= frame_limit:
                break
            if len(frames) < segment_frames:
                break
            carry_frames = frames[-overlap:] if overlap else []
            previous_tail_depth = filtered[-overlap:] if overlap else None
    finally:
        reader.close()
    if not produced:
        raise PipelineError('InvalidInput', 'No frame could be decoded from this source.')
    all_samples = np.concatenate(samples) if samples else np.zeros(1, dtype=np.float32)
    mode = parameters['normalization']
    if mode == 'auto':
        mode = 'global' if produced <= 900 else 'progressive'
    if mode == 'progressive':
        warmup = min(len(samples), max(1, len(samples) // 4))
        all_samples = np.concatenate(samples[:warmup])
    lowest, highest = depth_module.robust_range(all_samples,
                                                float(parameters['depth_percentile_low']),
                                                float(parameters['depth_percentile_high']))
    manifest = {'width': width, 'height': height, 'frames': produced, 'segments': segments,
                'range': {'low': lowest, 'high': highest, 'mode': mode},
                'sceneCuts': sorted(set(int(x) for x in cuts_total if x >= 0)),
                'encoder': parameters['depth_encoder'],
                'inputSize': int(parameters['depth_input_size']),
                'elapsedSeconds': round(time.monotonic() - started, 2),
                'unexpectedTensors': estimator.unexpected}
    (store / 'depth.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    DepthResources.release_depth()
    if log:
        log('Depth pass: {} frames in {} segment(s), range [{:.4f}, {:.4f}] ({}).'
            .format(produced, len(segments), lowest, highest, mode))
    return manifest


class DepthResources:
    """One loaded depth model and one loaded upscaler per worker process."""

    _depth = None
    _upscaler = None

    @classmethod
    def acquire_depth(cls, parameters, device):
        if cls._depth is None:
            cls._depth = depth_module.DepthEstimator(
                parameters['_depth_source'], parameters['_depth_checkpoint'],
                parameters['depth_encoder'], device,
                fp32=parameters['precision'] == 'fp32')
        return cls._depth

    @classmethod
    def release_depth(cls):
        if cls._depth is not None:
            cls._depth.close()
            cls._depth = None

    @classmethod
    def acquire_upscaler(cls, parameters, device):
        if cls._upscaler is None:
            from .upscale import Upscaler
            cls._upscaler = Upscaler(parameters['_upscale_checkpoint'], device,
                                     half=parameters['precision'] != 'fp32',
                                     tile=int(parameters['upscale_tile']),
                                     overlap=int(parameters['upscale_tile_overlap']))
        return cls._upscaler

    @classmethod
    def release_all(cls):
        cls.release_depth()
        if cls._upscaler is not None:
            cls._upscaler.close()
            cls._upscaler = None


class DepthStore:
    """Random access to the depth written by pass A, one segment in memory at a time."""

    def __init__(self, workspace):
        self.root = Path(workspace) / 'depth'
        self.manifest = json.loads((self.root / 'depth.json').read_text(encoding='utf-8'))
        self.segments = self.manifest['segments']
        self._loaded = (-1, None)

    @property
    def frames(self):
        return self.manifest['frames']

    def get(self, index):
        for position, segment in enumerate(self.segments):
            if segment['start'] <= index < segment['start'] + segment['frames']:
                if self._loaded[0] != position:
                    self._loaded = (position, np.load(self.root / segment['file']))
                return self._loaded[1][index - segment['start']]
        raise PipelineError('InvalidOutput', 'Depth is missing for frame ' + str(index))


# ------------------------------------------------------------------------- pass B

def _candidate_offsets(count, limit=MAX_TEMPORAL_CANDIDATES):
    """Offsets to try for the temporal background, farthest first."""
    count = int(count)
    if count <= 0:
        return []
    picks = []
    for step in sorted({count, max(1, count // 2), max(1, count // 4)}, reverse=True):
        picks += [-step, step]
    seen, ordered = set(), []
    for value in picks:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered[:limit]


def synthesise_frame(frame, depth01, parameters, *, neighbours=(), device='cpu'):
    """One frame in, the two eyes out, with the report of what had to be filled."""
    width = frame.shape[-1]
    disparity, shaped = warp.disparity_from_depth(depth01, parameters, width)
    left_shift, right_shift = warp.eye_shifts(disparity, parameters['eye_mode'])
    supersample = int(parameters['supersample_factor'])
    softness = float(parameters['splat_softness'])
    quality = parameters['inpainting_quality']
    statistics = {}
    eyes = {}
    for name, shift in (('left', left_shift), ('right', right_shift)):
        if shift is None:
            eyes[name] = frame
            statistics[name] = {'holePixels': 0, 'source': 'original'}
            continue
        colour, coverage, warped_depth = warp.splat(frame, shift, shaped,
                                                    supersample=supersample, softness=softness)
        mask = warp.hole_mask(coverage, int(parameters['occlusion_dilate']))
        candidates = []
        if neighbours and bool(mask.any()):
            for neighbour_frame, neighbour_depth, offset in neighbours:
                dx, dy = inpaint.global_translation(frame, neighbour_frame,
                                                    maximum=min(width // 4, 160))
                aligned_colour = inpaint.translate(neighbour_frame, dx, dy)
                aligned_depth = inpaint.translate(neighbour_depth.unsqueeze(0), dx, dy)[0]
                neighbour_disparity, neighbour_shaped = warp.disparity_from_depth(
                    aligned_depth, parameters, width)
                neighbour_left, neighbour_right = warp.eye_shifts(neighbour_disparity,
                                                                  parameters['eye_mode'])
                neighbour_shift = neighbour_left if name == 'left' else neighbour_right
                if neighbour_shift is None:
                    continue
                candidates.append(warp.splat(aligned_colour, neighbour_shift, neighbour_shaped,
                                             supersample=supersample, softness=softness))
        filled, report = inpaint.fill(colour, warped_depth, mask, quality, candidates=candidates,
                                      threshold=float(parameters['consistency_threshold']),
                                      feather_width=int(parameters['hole_feather']))
        eyes[name] = filled
        report['coveragePixels'] = int((coverage >= warp.HOLE_COVERAGE).sum())
        statistics[name] = report
    return eyes['left'], eyes['right'], statistics


def convert(parameters, workspace, progress, *, ffmpeg='', log=None):
    """Run the whole conversion and return the result payload."""
    started = time.monotonic()
    workspace = Path(workspace)
    outputs = workspace / 'outputs'
    outputs.mkdir(parents=True, exist_ok=True)
    info = parameters['_source_info']
    device, device_info = resolve_device(parameters['device'], parameters['gpu_index'])
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    parameters['_device'] = device

    upscale_scale = int(parameters.get('_upscale_scale') or 1)
    final_w, final_h = final_eye_size(info['width'], info['height'], parameters, upscale_scale)
    if parameters['upscale_enabled'] and parameters['upscale_stage'] == 'after_stereo':
        work_w, work_h = even(final_w / upscale_scale), even(final_h / upscale_scale)
    else:
        work_w, work_h = final_w, final_h
    fps = float(parameters.get('output_fps') or info['fps'])
    duration = parameters['duration_seconds'] or max(
        0.0, info['duration_seconds'] - float(parameters['start_seconds']))
    expected = int(duration * fps) if duration else info.get('frames', 0)
    if parameters['frame_limit']:
        expected = min(expected or parameters['frame_limit'], int(parameters['frame_limit']))
    parameters['_expected_frames'] = expected

    manifest = estimate_depth_pass(parameters, workspace, device, progress, ffmpeg=ffmpeg,
                                   span=(2.0, 45.0), log=log)
    store = DepthStore(workspace)
    total = store.frames
    low, high = manifest['range']['low'], manifest['range']['high']

    upscaler = None
    if parameters['upscale_enabled']:
        upscaler = DepthResources.acquire_upscaler(parameters, device)

    output_format = parameters['output_format']
    packed_w, packed_h = packed_size(final_w, final_h, output_format)
    container = parameters['container']
    suffix = '.' + container
    tag = {'sbs_half': '_SBS_LR', 'sbs_full': '_SBSF_LR', 'top_bottom_half': '_TB',
           'top_bottom_full': '_TBF', 'separate_eyes': '', 'anaglyph_red_cyan': '_anaglyph'}
    stem = 'stereo3d' + (tag.get(output_format, '') if parameters['vr_metadata'] else '')
    stereo_mode = MATROSKA_STEREO_MODE.get(output_format, '') if parameters['vr_metadata'] else ''
    encode = {'codec': parameters['video_codec'], 'crf': parameters['quality_crf'],
              'preset': parameters['encoder_preset'],
              'pixel_format': parameters['pixel_format'], 'ffmpeg': ffmpeg,
              'threads': int(parameters.get('encoder_threads') or 0)}
    # The previews are diagnostics, not deliverables: encoding them with the same slow
    # preset as the result would triple the memory the encoders hold for no benefit.
    preview_encode = dict(encode, preset='veryfast', crf=min(28, int(encode['crf']) + 6))
    audio = {'audio_source': parameters['_input_path'] if (parameters['copy_audio']
                                                           and info['has_audio']) else '',
             'audio_start': float(parameters['start_seconds']),
             'audio_duration': parameters['duration_seconds']}

    writers = {}
    if output_format == 'separate_eyes':
        writers['left'] = media.FrameWriter(outputs / ('left' + suffix), final_w, final_h, fps,
                                            **encode, **audio)
        writers['right'] = media.FrameWriter(outputs / ('right' + suffix), final_w, final_h, fps,
                                             **encode)
    else:
        writers['packed'] = media.FrameWriter(outputs / (stem + suffix), packed_w, packed_h, fps,
                                              stereo_mode=stereo_mode, **encode, **audio)
    preview_frames = int(float(parameters['preview_seconds']) * fps)
    if parameters['write_depth_preview']:
        writers['depth'] = media.FrameWriter(outputs / ('depth' + suffix), work_w, work_h, fps,
                                             **dict(preview_encode, pixel_format='yuv420p'))
    if parameters['write_anaglyph_preview'] and output_format != 'anaglyph_red_cyan':
        writers['anaglyph'] = media.FrameWriter(outputs / ('anaglyph' + suffix), final_w, final_h,
                                                fps, **preview_encode)

    search = _candidate_offsets(parameters['background_search_frames'])
    lookahead = max([abs(x) for x in search], default=0)
    reader = media.FrameReader(parameters['_input_path'], ffmpeg=ffmpeg,
                               width=info['width'] if parameters['upscale_enabled'] and
                               parameters['upscale_stage'] == 'before_stereo' else work_w,
                               height=info['height'] if parameters['upscale_enabled'] and
                               parameters['upscale_stage'] == 'before_stereo' else work_h,
                               start_seconds=parameters['start_seconds'],
                               duration_seconds=parameters['duration_seconds'],
                               fps=parameters.get('output_fps') or None)
    read_width = reader.width
    read_height = reader.height
    buffer = {}
    hole_statistics = {'left': 0, 'right': 0, 'temporal': 0, 'wide': 0, 'pixels': 0}
    written = 0
    try:
        def load(index):
            if index in buffer:
                return buffer[index]
            raw = reader.read()
            if raw is None:
                return None
            frame = to_tensor(raw, read_width, read_height, device)
            if parameters['upscale_enabled'] and parameters['upscale_stage'] == 'before_stereo':
                frame = upscaler.run(frame)
                frame = resize(frame, work_w, work_h)
            depth_raw = torch.from_numpy(
                np.asarray(store.get(index), dtype=np.float32)).to(device)
            depth01 = depth_module_normalise(depth_raw, low, high)
            depth01 = resize(depth01.view(1, 1, *depth_raw.shape), work_w, work_h)[0]
            depth01 = warp.refine_depth_edges(depth01.unsqueeze(0), frame.unsqueeze(0),
                                              float(parameters['depth_sharpness']))[0, 0]
            buffer[index] = (frame, depth01)
            return buffer[index]

        for index in range(total):
            current = load(index)
            if current is None:
                break
            for ahead in range(index + 1, min(total, index + lookahead + 1)):
                load(ahead)
            frame, depth01 = current
            neighbours = []
            for offset in search:
                neighbour = index + offset
                if 0 <= neighbour < total and neighbour in buffer:
                    neighbour_frame, neighbour_depth = buffer[neighbour]
                    neighbours.append((neighbour_frame, neighbour_depth, offset))
            left, right, statistics = synthesise_frame(frame, depth01, parameters,
                                                       neighbours=neighbours, device=device)
            if upscaler is not None and parameters['upscale_stage'] == 'after_stereo':
                left = upscaler.run(left)
                right = upscaler.run(right)
            left = resize(left, final_w, final_h)
            right = resize(right, final_w, final_h)
            if 'packed' in writers:
                writers['packed'].write(to_bytes(pack(left, right, output_format,
                                                      (final_w, final_h))))
            else:
                writers['left'].write(to_bytes(left))
                writers['right'].write(to_bytes(right))
            if 'depth' in writers and written < preview_frames:
                grey = depth01.unsqueeze(0).expand(3, -1, -1)
                writers['depth'].write(to_bytes(grey))
            if 'anaglyph' in writers and written < preview_frames:
                writers['anaglyph'].write(to_bytes(pack(left, right, 'anaglyph_red_cyan',
                                                        (final_w, final_h))))
            for eye in ('left', 'right'):
                hole_statistics[eye] += statistics[eye].get('holePixels', 0)
                hole_statistics['wide'] += statistics[eye].get('wideHolePixels', 0)
                hole_statistics['temporal'] += statistics[eye].get('temporalPixels', 0)
            hole_statistics['pixels'] += final_w * final_h * 2
            written += 1
            for stale in [key for key in buffer if key < index - lookahead]:
                buffer.pop(stale, None)
            percent = 45.0 + 50.0 * (written / max(total, 1))
            progress.publish(phase='Synthesising the stereo pair', percent=round(percent, 2),
                             frames=written, total=total)
    finally:
        reader.close()
        for writer in writers.values():
            try:
                writer.close()
            except media.MediaError:
                if writer is writers.get('packed'):
                    raise
        DepthResources.release_all()

    if not written:
        raise PipelineError('InvalidOutput', 'No frame was written.')
    progress.publish(phase='Finishing the file', percent=96.0)
    result = _finish(parameters, workspace, outputs, writers, {
        'stem': stem, 'suffix': suffix, 'format': output_format, 'fps': fps,
        'final': (final_w, final_h), 'packed': (packed_w, packed_h), 'frames': written,
        'holes': hole_statistics, 'depth': manifest, 'device': device_info,
        'started': started, 'work': (work_w, work_h)}, log=log)
    progress.publish(phase='Finished', percent=100.0)
    return result


def depth_module_normalise(depth, low, high):
    return ((depth - low) / max(high - low, 1e-6)).clamp(0.0, 1.0)


def _finish(parameters, workspace, outputs, writers, context, log=None):
    """Tag the stereo layout, gather the measurements and write the report."""
    output_format = context['format']
    final_w, final_h = context['final']
    packed_w, packed_h = context['packed']
    metadata = {'layout': output_format, 'matroskaStereoMode':
                MATROSKA_STEREO_MODE.get(output_format, ''),
                'filenameTag': bool(parameters['vr_metadata']),
                'mp4Box': None, 'mp4BoxError': ''}
    if 'packed' in writers:
        main = outputs / (context['stem'] + context['suffix'])
    else:
        main = outputs / ('left' + context['suffix'])
    if parameters['vr_metadata'] and parameters['container'] == 'mp4' \
            and output_format in MP4_STEREO_MODE and 'packed' in writers:
        import mp4_stereo
        try:
            metadata['mp4Box'] = mp4_stereo.write_stereo_mode(main,
                                                              MP4_STEREO_MODE[output_format])
        except Exception as exc:
            metadata['mp4BoxError'] = '{}: {}'.format(type(exc).__name__, exc)
            if log:
                log('The st3d box could not be written: ' + metadata['mp4BoxError'])
    holes = context['holes']
    hole_total = holes['left'] + holes['right']
    quality = {
        'holePixelRatio': round(hole_total / max(holes['pixels'], 1), 6),
        'wideHolePixelRatio': round(holes['wide'] / max(holes['pixels'], 1), 6),
        'temporalFillRatio': round(holes['temporal'] / max(hole_total, 1), 4),
        'sceneCuts': len(context['depth']['sceneCuts']),
        'depthRange': context['depth']['range'],
        'depthElapsedSeconds': context['depth']['elapsedSeconds'],
    }
    # A narrow hole is filled invisibly from its two borders; only a wide one, left after
    # the temporal search, is where a visible artifact can appear. The score therefore
    # reads the wide holes that no real background could cover.
    unresolved = quality['wideHolePixelRatio'] * (1.0 - min(1.0, quality['temporalFillRatio']))
    quality['unresolvedWideRatio'] = round(unresolved, 6)
    quality['expected_stereo_quality'] = (
        'excellent' if unresolved < 0.004 else 'good' if unresolved < 0.015 else
        'fair' if unresolved < 0.04 else 'poor')
    quality['confidence'] = round(max(0.0, 1.0 - unresolved * 16.0), 3)
    quality['notes'] = ('holePixelRatio is the share of pixels that had to be reconstructed; '
                        'wideHolePixelRatio counts only the ones in a run wider than {} pixels, '
                        'which is where a visible artifact can appear. These are measurements of '
                        'how much of the picture is synthetic, not a judgement of how correct '
                        'the reconstruction looks.'.format(inpaint.WIDE_HOLE_PIXELS))
    settings = {key: value for key, value in parameters.items() if not key.startswith('_')}
    report = {'settings': settings, 'source': parameters['_source_info'],
              'depth': context['depth'], 'quality': quality, 'stereoMetadata': metadata,
              'device': context['device'],
              'perEye': {'width': final_w, 'height': final_h},
              'packed': {'width': packed_w, 'height': packed_h},
              'frames': context['frames'], 'fps': context['fps'],
              'elapsedSeconds': round(time.monotonic() - context['started'], 2),
              'peakVramBytes': peak_vram(parameters['_device'])}
    report_path = outputs / 'report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    if not parameters['keep_intermediate']:
        for item in (Path(workspace) / 'depth').glob('*.npy'):
            item.unlink(missing_ok=True)
    result = {
        'video_file': str(main), 'mimeType': 'video/mp4' if context['suffix'] == '.mp4'
        else 'video/x-matroska',
        'output_format': output_format,
        'width': packed_w if 'packed' in writers else final_w,
        'height': packed_h if 'packed' in writers else final_h,
        'per_eye_width': final_w, 'per_eye_height': final_h,
        'frames': context['frames'], 'fps': context['fps'],
        'duration_seconds': round(context['frames'] / max(context['fps'], 1e-6), 3),
        'file_size_bytes': main.stat().st_size,
        'left_file': str(outputs / ('left' + context['suffix'])) if 'left' in writers else None,
        'right_file': str(outputs / ('right' + context['suffix'])) if 'right' in writers else None,
        'depth_preview_file': str(outputs / ('depth' + context['suffix']))
        if 'depth' in writers else None,
        'anaglyph_preview_file': str(outputs / ('anaglyph' + context['suffix']))
        if 'anaglyph' in writers else None,
        'report_file': str(report_path), 'quality': quality, 'settings': settings,
        'stereo_metadata': metadata, 'peak_vram_bytes': report['peakVramBytes'],
        'device_used': context['device']['device'],
        'elapsed_seconds': report['elapsedSeconds'],
    }
    return result
