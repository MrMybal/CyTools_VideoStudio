"""Adapters for the two external stereo engines.

Both are driven exactly as their authors document them: their own scripts, their own
arguments, their own outputs. Nothing about their internal tensor layouts is guessed here,
and no upstream file is modified. If an engine or its weights are missing, or if its own
run fails, the adapter reports it instead of silently producing something else.

Neither adapter has been executed during this delivery; see Docs/CapabilityCoverage.md.
StereoCrafter needs the Stability AI base model, which is gated behind a licence the user
must accept personally, and its splatting stage needs a CUDA extension built with nvcc.
StereoPilot needs flash-attn and about 23 GiB of VRAM, and fixes the clip geometry.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import media
from pipeline_spec import (MATROSKA_STEREO_MODE, MP4_STEREO_MODE, even, max_disparity_pixels,
                           packed_size)

CREATE_NO_WINDOW = 0x08000000 if os.name == 'nt' else 0


def _run(command, cwd, log, timeout):
    """Run an upstream script and stream its output into the worker diagnostics."""
    process = subprocess.Popen([str(x) for x in command], cwd=str(cwd),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace',
                               creationflags=CREATE_NO_WINDOW)
    deadline = time.monotonic() + timeout
    lines = []
    try:
        for line in process.stdout:
            lines.append(line.rstrip())
            if log:
                log(line.rstrip())
            if time.monotonic() > deadline:
                process.kill()
                raise TimeoutError('The upstream script exceeded its time budget.')
    finally:
        process.stdout.close()
        code = process.wait()
    if code:
        raise RuntimeError('The upstream script exited with code {}:\n{}'
                           .format(code, '\n'.join(lines[-30:])))
    return lines


def run_stereocrafter(parameters, workspace, progress, *, log=None, timeout=48 * 3600):
    """Two upstream stages: depth splatting, then diffusion inpainting.

    Returns the path of the video upstream wrote. The caller repacks it with this Tool's
    own packaging so the container, the metadata and the audio stay consistent.
    """
    source = Path(parameters['_stereocrafter_source'])
    weights = parameters['_stereocrafter_models']
    python = parameters['_engine_python']
    outputs = Path(workspace) / 'stereocrafter'
    outputs.mkdir(parents=True, exist_ok=True)
    splatting = outputs / 'splatting.mp4'
    for script in ('depth_splatting_inference.py', 'inpainting_inference.py'):
        if not (source / script).is_file():
            raise RuntimeError('The StereoCrafter checkout is incomplete: ' + script
                               + ' is missing.')
    progress.publish(phase='StereoCrafter: depth splatting', percent=10.0)
    _run([python, str(source / 'depth_splatting_inference.py'),
          '--pre_trained_path', weights['svd-img2vid-xt-1-1'],
          '--unet_path', weights.get('depthcrafter', weights['svd-img2vid-xt-1-1']),
          '--input_video_path', parameters['_input_path'],
          '--output_video_path', str(splatting),
          '--max_disp', str(int(parameters['_max_disparity_pixels']))],
         cwd=source, log=log, timeout=timeout)
    if not splatting.is_file():
        raise RuntimeError('The splatting stage produced no file.')
    progress.publish(phase='StereoCrafter: diffusion inpainting', percent=55.0)
    _run([python, str(source / 'inpainting_inference.py'),
          '--pre_trained_path', weights['svd-img2vid-xt-1-1'],
          '--unet_path', weights['stereocrafter-inpainting'],
          '--input_video_path', str(splatting),
          '--save_dir', str(outputs),
          '--tile_num', str(int(parameters.get('_stereocrafter_tiles', 1)))],
         cwd=source, log=log, timeout=timeout)
    produced = sorted(path for path in outputs.glob('*.mp4') if path != splatting)
    if not produced:
        raise RuntimeError('The inpainting stage produced no file in ' + str(outputs))
    return produced[-1]


def run_stereopilot(parameters, workspace, progress, *, log=None, timeout=48 * 3600):
    """One upstream feed-forward pass. Returns the directory upstream filled.

    Upstream expects a prompt file next to the clip and a fixed 81 frame 832x480 16 fps
    geometry; the caller is responsible for preparing a clip that matches.
    """
    source = Path(parameters['_stereopilot_source'])
    python = parameters['_engine_python']
    outputs = Path(workspace) / 'stereopilot'
    outputs.mkdir(parents=True, exist_ok=True)
    config = source / 'toml' / 'infer.toml'
    if not (source / 'sample.py').is_file() or not config.is_file():
        raise RuntimeError('The StereoPilot checkout is incomplete: sample.py or '
                           'toml/infer.toml is missing.')
    clip = Path(parameters['_stereopilot_clip'])
    prompt = clip.with_suffix('.txt')
    if not prompt.is_file():
        prompt.write_text(parameters.get('scene_prompt') or 'a video clip', encoding='utf-8')
    progress.publish(phase='StereoPilot: synthesising the opposite view', percent=20.0)
    _run([python, str(source / 'sample.py'), '--config', str(config),
          '--input', str(clip), '--output_folder', str(outputs),
          '--device', parameters['_device']],
         cwd=source, log=log, timeout=timeout)
    produced = sorted(outputs.rglob('*.mp4'))
    if not produced:
        raise RuntimeError('StereoPilot produced no file in ' + str(outputs))
    return outputs, produced


def _measure_layout(path, declared, source_info, ffmpeg=''):
    """Read an upstream result and decide how its two eyes are arranged.

    The layout is measured, never assumed: a file about twice as wide as the source
    carries the eyes side by side, one about twice as tall carries them stacked, and a
    file of the source size carries the synthesised eye alone.
    """
    produced = media.probe(path, ffmpeg=ffmpeg)
    if declared and declared != 'auto':
        return produced, declared
    if produced['width'] / max(source_info['width'], 1) > 1.6:
        return produced, 'side_by_side'
    if produced['height'] / max(source_info['height'], 1) > 1.6:
        return produced, 'top_bottom'
    return produced, 'right_eye'


def convert(parameters, workspace, progress, *, ffmpeg='', log=None):
    """Run an external engine, then repack its result with this Tool's own packaging.

    The upstream engine owns the view synthesis; the container, the stereo tagging, the
    audio and the announced resolution stay the responsibility of this Tool, so the output
    contract is identical whichever backend produced the pixels.
    """
    from .pipeline import (PipelineError, pack, peak_vram, resize, resolve_device, to_bytes,
                           to_tensor)
    started = time.monotonic()
    outputs = Path(workspace) / 'outputs'
    outputs.mkdir(parents=True, exist_ok=True)
    info = parameters['_source_info']
    device, device_info = resolve_device(parameters['device'], parameters['gpu_index'])
    parameters['_device'] = device
    backend = parameters['_external_backend']
    parameters['_max_disparity_pixels'] = int(max_disparity_pixels(info['width'], parameters))
    if backend == 'stereocrafter':
        produced_path = run_stereocrafter(parameters, workspace, progress, log=log)
    else:
        parameters['_stereopilot_clip'] = parameters['_input_path']
        _folder, files = run_stereopilot(parameters, workspace, progress, log=log)
        produced_path = files[-1]
    progress.publish(phase='Repacking the upstream result', percent=88.0)
    produced, layout = _measure_layout(produced_path,
                                       parameters.get('external_output_layout', 'auto'),
                                       info, ffmpeg=ffmpeg)
    width, height = even(info['width']), even(info['height'])
    output_format = parameters['output_format']
    packed_w, packed_h = packed_size(width, height, output_format)
    suffix = '.' + parameters['container']
    tag = {'sbs_half': '_SBS_LR', 'sbs_full': '_SBSF_LR', 'top_bottom_half': '_TB',
           'top_bottom_full': '_TBF'}
    stem = 'stereo3d' + (tag.get(output_format, '') if parameters['vr_metadata'] else '')
    path = outputs / (stem + suffix)
    fps = float(produced['fps'] or info['fps'])
    stereo_mode = MATROSKA_STEREO_MODE.get(output_format, '') if parameters['vr_metadata'] else ''
    reader = media.FrameReader(produced_path, ffmpeg=ffmpeg, width=produced['width'],
                               height=produced['height'])
    source_reader = media.FrameReader(parameters['_input_path'], ffmpeg=ffmpeg, width=width,
                                      height=height) if layout == 'right_eye' else None
    writer = media.FrameWriter(path, packed_w, packed_h, fps, ffmpeg=ffmpeg,
                               codec=parameters['video_codec'], crf=parameters['quality_crf'],
                               preset=parameters['encoder_preset'],
                               pixel_format=parameters['pixel_format'], stereo_mode=stereo_mode,
                               threads=int(parameters.get('encoder_threads') or 0),
                               audio_source=parameters['_input_path']
                               if (parameters['copy_audio'] and info['has_audio']) else '',
                               audio_start=float(parameters['start_seconds']),
                               audio_duration=parameters['duration_seconds'])
    written = 0
    try:
        while True:
            raw = reader.read()
            if raw is None:
                break
            frame = to_tensor(raw, produced['width'], produced['height'], 'cpu')
            if layout == 'side_by_side':
                half = frame.shape[-1] // 2
                left, right = frame[:, :, :half], frame[:, :, half:half * 2]
            elif layout == 'top_bottom':
                half = frame.shape[-2] // 2
                left, right = frame[:, :half, :], frame[:, half:half * 2, :]
            else:
                raw_left = source_reader.read() if source_reader else None
                if raw_left is None:
                    break
                left, right = to_tensor(raw_left, width, height, 'cpu'), frame
            left, right = resize(left, width, height), resize(right, width, height)
            writer.write(to_bytes(pack(left, right, output_format, (width, height))))
            written += 1
            if written % 8 == 0:
                progress.publish(phase='Repacking the upstream result', frames=written,
                                 percent=min(97.0, 88.0 + written / 200.0))
    finally:
        reader.close()
        if source_reader:
            source_reader.close()
        writer.close()
    if not written:
        raise PipelineError('InvalidOutput', 'The upstream engine produced no usable frame.')
    metadata = {'layout': output_format,
                'matroskaStereoMode': MATROSKA_STEREO_MODE.get(output_format, ''),
                'filenameTag': bool(parameters['vr_metadata']), 'mp4Box': None,
                'mp4BoxError': '', 'upstreamLayout': layout,
                'upstreamFile': str(produced_path)}
    if parameters['vr_metadata'] and parameters['container'] == 'mp4' \
            and output_format in MP4_STEREO_MODE:
        import mp4_stereo
        try:
            metadata['mp4Box'] = mp4_stereo.write_stereo_mode(path, MP4_STEREO_MODE[output_format])
        except Exception as exc:
            metadata['mp4BoxError'] = '{}: {}'.format(type(exc).__name__, exc)
    quality = {'holePixelRatio': 0.0, 'temporalFillRatio': 0.0, 'sceneCuts': 0,
               'depthRange': {}, 'depthElapsedSeconds': 0.0,
               'expected_stereo_quality': 'unknown', 'confidence': 0.0,
               'notes': 'The view synthesis was produced by the {} engine, which reports no '
                        'hole ratio. No quality figure is invented here.'.format(backend)}
    settings = {k: v for k, v in parameters.items() if not k.startswith('_')}
    report = {'settings': settings, 'source': info, 'backend': backend, 'quality': quality,
              'stereoMetadata': metadata, 'device': device_info,
              'upstream': {'file': str(produced_path), 'width': produced['width'],
                           'height': produced['height'], 'fps': produced['fps']}}
    report_path = outputs / 'report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    progress.publish(phase='Finished', percent=100.0)
    return {'video_file': str(path),
            'mimeType': 'video/mp4' if suffix == '.mp4' else 'video/x-matroska',
            'output_format': output_format, 'width': packed_w, 'height': packed_h,
            'per_eye_width': width, 'per_eye_height': height, 'frames': written, 'fps': fps,
            'duration_seconds': round(written / max(fps, 1e-6), 3),
            'file_size_bytes': path.stat().st_size,
            'left_file': None, 'right_file': None, 'depth_preview_file': None,
            'anaglyph_preview_file': None, 'report_file': str(report_path),
            'quality': quality, 'settings': settings, 'stereo_metadata': metadata,
            'peak_vram_bytes': peak_vram(device), 'device_used': device_info['device'],
            'elapsed_seconds': round(time.monotonic() - started, 2)}
