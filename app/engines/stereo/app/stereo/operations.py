"""The operations that are not the full conversion: analysis, depth only, upscale, packing.

They reuse the same decoding, device resolution and resource ownership as pipeline.convert,
so a chain of Tools sees exactly the same behaviour whichever entry point it calls.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

import media
from pipeline_spec import MATROSKA_STEREO_MODE, MP4_STEREO_MODE, even, final_eye_size, packed_size
from . import analysis
from .pipeline import (DepthResources, DepthStore, PipelineError, estimate_depth_pass,
                       fit_inside, pack, peak_vram, resize, resolve_device, to_bytes, to_tensor)


def sample_pairs(parameters, count, ffmpeg='', width=640):
    """Consecutive frame pairs spread over the clip, so motion stays measurable."""
    info = parameters['_source_info']
    duration = parameters['duration_seconds'] or max(
        0.0, info['duration_seconds'] - float(parameters['start_seconds']))
    positions = max(2, int(count) // 2)
    target_w, target_h = fit_inside(info['width'], info['height'], width)
    frames = []
    for step in range(positions):
        offset = float(parameters['start_seconds'])
        if duration:
            offset += duration * (step + 0.5) / positions
        reader = media.FrameReader(parameters['_input_path'], ffmpeg=ffmpeg, width=target_w,
                                   height=target_h, start_seconds=offset, duration_seconds=1.0)
        try:
            for _ in range(2):
                raw = reader.read()
                if raw is None:
                    break
                frames.append(np.frombuffer(raw, dtype=np.uint8)
                              .reshape(target_h, target_w, 3).copy())
        finally:
            reader.close()
    return frames, (target_w, target_h)


def analyse(parameters, workspace, progress, *, ffmpeg='', log=None):
    """Measure the source and report what a conversion will be worth on it."""
    started = time.monotonic()
    outputs = Path(workspace) / 'outputs'
    outputs.mkdir(parents=True, exist_ok=True)
    info = parameters['_source_info']
    device, device_info = resolve_device(parameters['device'], parameters['gpu_index'])
    progress.publish(phase='Sampling the source', percent=8.0)
    frames, (sample_w, sample_h) = sample_pairs(parameters, int(parameters['sample_count']),
                                                ffmpeg=ffmpeg)
    if not frames:
        raise PipelineError('InvalidInput', 'No frame could be decoded from this source.')
    tensors = [to_tensor(frame.tobytes(), sample_w, sample_h, device) for frame in frames]
    depth_sample = None
    window_frames = 0
    if parameters['run_depth']:
        progress.publish(phase='Estimating depth on a sampled window', percent=35.0)
        estimator = DepthResources.acquire_depth(parameters, device)
        duration = parameters['duration_seconds'] or max(
            0.0, info['duration_seconds'] - float(parameters['start_seconds']))
        middle = float(parameters['start_seconds']) + (duration * 0.45 if duration else 0.0)
        reader = media.FrameReader(parameters['_input_path'], ffmpeg=ffmpeg, width=sample_w,
                                   height=sample_h, start_seconds=middle, duration_seconds=3.0)
        window = []
        try:
            while len(window) < 32:
                raw = reader.read()
                if raw is None:
                    break
                window.append(np.frombuffer(raw, dtype=np.uint8)
                              .reshape(sample_h, sample_w, 3).copy())
        finally:
            reader.close()
        if len(window) >= 8:
            depth_sample = estimator.infer(np.stack(window), input_size=392, window=32)
            window_frames = int(depth_sample.shape[0])
        DepthResources.release_depth()
    progress.publish(phase='Scoring the source', percent=80.0)
    summary = analysis.summarise(tensors, depth=depth_sample, source=info)
    from pipeline_spec import apply_preset, predicted_resolution
    recommended = summary['recommended_parameters']
    predicted = predicted_resolution(
        info['width'], info['height'],
        apply_preset({**recommended, 'output_format': 'sbs_half',
                      'target_resolution': 'source',
                      'upscale_enabled': recommended.get('upscale_enabled', False)}),
        2 if recommended.get('upscale_model') == 'realesrgan_x2plus' else 4)
    payload = {'source': info, 'metrics': summary['metrics'], 'risks': summary['risks'],
               'confidence': summary['confidence'],
               'expected_stereo_quality': summary['expected_stereo_quality'],
               'recommended_parameters': recommended,
               'predicted_resolution': predicted,
               'sampled_frames': len(frames), 'depth_window_frames': window_frames,
               'device': device_info,
               'elapsed_seconds': round(time.monotonic() - started, 2)}
    report_path = outputs / 'analysis.json'
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    payload['report_file'] = str(report_path)
    progress.publish(phase='Finished', percent=100.0)
    return payload


def depth_only(parameters, workspace, progress, *, ffmpeg='', log=None):
    """Run pass A alone and turn the stored depth into a grayscale video."""
    started = time.monotonic()
    outputs = Path(workspace) / 'outputs'
    outputs.mkdir(parents=True, exist_ok=True)
    info = parameters['_source_info']
    device, device_info = resolve_device(parameters['device'], parameters['gpu_index'])
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    parameters['_device'] = device
    fps = float(parameters.get('output_fps') or info['fps'])
    duration = parameters['duration_seconds'] or max(
        0.0, info['duration_seconds'] - float(parameters['start_seconds']))
    expected = int(duration * fps) if duration else int(info.get('frames') or 0)
    if parameters['frame_limit']:
        expected = min(expected or int(parameters['frame_limit']), int(parameters['frame_limit']))
    parameters['_expected_frames'] = expected
    manifest = estimate_depth_pass(parameters, workspace, device, progress, ffmpeg=ffmpeg,
                                   span=(2.0, 80.0), log=log)
    store = DepthStore(workspace)
    low, high = manifest['range']['low'], manifest['range']['high']
    suffix = '.' + parameters['container']
    path = outputs / ('depth' + suffix)
    writer = media.FrameWriter(path, manifest['width'], manifest['height'], fps, ffmpeg=ffmpeg,
                               codec=parameters['video_codec'], crf=parameters['quality_crf'],
                               preset=parameters['encoder_preset'], pixel_format='yuv420p',
                               threads=int(parameters.get('encoder_threads') or 0))
    try:
        for index in range(store.frames):
            value = np.asarray(store.get(index), dtype=np.float32)
            normalised = np.clip((value - low) / max(high - low, 1e-6), 0.0, 1.0)
            grey = (normalised * 255.0 + 0.5).astype(np.uint8)
            writer.write(np.repeat(grey[:, :, None], 3, axis=2).tobytes())
            if index % 8 == 0:
                progress.publish(phase='Writing the depth video',
                                 percent=round(80.0 + 18.0 * index / max(store.frames, 1), 2))
    finally:
        writer.close()
        DepthResources.release_all()
    arrays = None
    if parameters['save_depth_arrays']:
        arrays = outputs / 'depth-arrays'
        arrays.mkdir(parents=True, exist_ok=True)
        for segment in manifest['segments']:
            data = np.load(Path(workspace) / 'depth' / segment['file'])
            np.savez_compressed(arrays / segment['file'].replace('.npy', '.npz'), depth=data,
                                start=segment['start'], low=np.float32(low),
                                high=np.float32(high))
        (arrays / 'README.txt').write_text(
            'float16 relative inverse depth. Normalise with (value - low) / (high - low); '
            '1 is the nearest plane.\n', encoding='utf-8')
    for item in (Path(workspace) / 'depth').glob('*.npy'):
        item.unlink(missing_ok=True)
    report = {'settings': {k: v for k, v in parameters.items() if not k.startswith('_')},
              'source': info, 'depth': manifest, 'device': device_info}
    report_path = outputs / 'depth-report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    progress.publish(phase='Finished', percent=100.0)
    return {'depth_video_file': str(path),
            'depth_arrays_dir': str(arrays) if arrays else None,
            'report_file': str(report_path),
            'mimeType': 'video/mp4' if suffix == '.mp4' else 'video/x-matroska',
            'frames': store.frames, 'width': manifest['width'], 'height': manifest['height'],
            'fps': fps, 'device_used': device_info['device'],
            'depth_range': manifest['range'], 'scene_cuts': manifest['sceneCuts'],
            'elapsed_seconds': round(time.monotonic() - started, 2),
            'peak_vram_bytes': peak_vram(device)}


def upscale_only(parameters, workspace, progress, *, ffmpeg='', log=None):
    """Run the upscaler alone over a whole file."""
    started = time.monotonic()
    outputs = Path(workspace) / 'outputs'
    outputs.mkdir(parents=True, exist_ok=True)
    info = parameters['_source_info']
    device, device_info = resolve_device(parameters['device'], parameters['gpu_index'])
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    upscaler = DepthResources.acquire_upscaler(parameters, device)
    scale = upscaler.scale
    final_w, final_h = final_eye_size(info['width'], info['height'],
                                      {**parameters, 'upscale_enabled': True}, scale)
    fps = float(parameters.get('output_fps') or info['fps'])
    suffix = '.' + parameters['container']
    path = outputs / ('upscaled' + suffix)
    reader = media.FrameReader(parameters['_input_path'], ffmpeg=ffmpeg, width=info['width'],
                               height=info['height'],
                               start_seconds=parameters['start_seconds'],
                               duration_seconds=parameters['duration_seconds'],
                               fps=parameters.get('output_fps') or None)
    writer = media.FrameWriter(path, final_w, final_h, fps, ffmpeg=ffmpeg,
                               codec=parameters['video_codec'], crf=parameters['quality_crf'],
                               preset=parameters['encoder_preset'],
                               pixel_format=parameters['pixel_format'],
                               threads=int(parameters.get('encoder_threads') or 0),
                               audio_source=parameters['_input_path']
                               if (parameters['copy_audio'] and info['has_audio']) else '',
                               audio_start=float(parameters['start_seconds']),
                               audio_duration=parameters['duration_seconds'])
    duration = parameters['duration_seconds'] or max(
        0.0, info['duration_seconds'] - float(parameters['start_seconds']))
    expected = int(duration * fps) if duration else int(info.get('frames') or 0)
    limit = int(parameters['frame_limit']) or 0
    written = 0
    try:
        while True:
            raw = reader.read()
            if raw is None:
                break
            frame = to_tensor(raw, info['width'], info['height'], device)
            writer.write(to_bytes(resize(upscaler.run(frame), final_w, final_h)))
            written += 1
            if limit and written >= limit:
                break
            progress.publish(phase='Upscaling', frames=written,
                             percent=round(min(98.0, 98.0 * written / max(expected, 1)), 2))
    finally:
        reader.close()
        writer.close()
        DepthResources.release_all()
    if not written:
        raise PipelineError('InvalidOutput', 'No frame was written.')
    report = {'settings': {k: v for k, v in parameters.items() if not k.startswith('_')},
              'source': info, 'scale': scale, 'geometry': upscaler.geometry, 'device': device_info}
    report_path = outputs / 'upscale-report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    progress.publish(phase='Finished', percent=100.0)
    return {'video_file': str(path),
            'mimeType': 'video/mp4' if suffix == '.mp4' else 'video/x-matroska',
            'width': final_w, 'height': final_h, 'frames': written, 'fps': fps,
            'file_size_bytes': path.stat().st_size, 'report_file': str(report_path),
            'device_used': device_info['device'],
            'elapsed_seconds': round(time.monotonic() - started, 2),
            'peak_vram_bytes': peak_vram(device)}


def package(parameters, workspace, progress, *, ffmpeg='', log=None):
    """Pack an existing left/right pair. No model is loaded and the CPU is enough."""
    started = time.monotonic()
    outputs = Path(workspace) / 'outputs'
    outputs.mkdir(parents=True, exist_ok=True)
    left_info, right_info = parameters['_left_info'], parameters['_right_info']
    if (left_info['width'], left_info['height']) != (right_info['width'], right_info['height']):
        raise PipelineError('InvalidParameters',
                            'The two eyes must have the same picture size: {}x{} and {}x{}.'
                            .format(left_info['width'], left_info['height'],
                                    right_info['width'], right_info['height']))
    width, height = even(left_info['width']), even(left_info['height'])
    fps = float(left_info['fps'])
    output_format = parameters['output_format']
    packed_w, packed_h = packed_size(width, height, output_format)
    suffix = '.' + parameters['container']
    tag = {'sbs_half': '_SBS_LR', 'sbs_full': '_SBSF_LR', 'top_bottom_half': '_TB',
           'top_bottom_full': '_TBF', 'anaglyph_red_cyan': '_anaglyph'}
    stem = 'stereo3d' + (tag.get(output_format, '') if parameters['vr_metadata'] else '')
    path = outputs / (stem + suffix)
    stereo_mode = MATROSKA_STEREO_MODE.get(output_format, '') if parameters['vr_metadata'] else ''
    left_reader = media.FrameReader(parameters['_left_path'], ffmpeg=ffmpeg, width=width,
                                    height=height)
    right_reader = media.FrameReader(parameters['_right_path'], ffmpeg=ffmpeg, width=width,
                                     height=height)
    writer = media.FrameWriter(path, packed_w, packed_h, fps, ffmpeg=ffmpeg,
                               codec=parameters['video_codec'], crf=parameters['quality_crf'],
                               preset=parameters['encoder_preset'],
                               pixel_format=parameters['pixel_format'], stereo_mode=stereo_mode,
                               threads=int(parameters.get('encoder_threads') or 0),
                               audio_source=parameters['_left_path']
                               if (parameters['copy_audio'] and left_info['has_audio']) else '')
    written = 0
    expected = int(left_info.get('frames') or 0)
    try:
        while True:
            raw_left = left_reader.read()
            raw_right = right_reader.read()
            if raw_left is None or raw_right is None:
                break
            left = to_tensor(raw_left, width, height, 'cpu')
            right = to_tensor(raw_right, width, height, 'cpu')
            if parameters['swap_eyes']:
                left, right = right, left
            writer.write(to_bytes(pack(left, right, output_format, (width, height))))
            written += 1
            if written % 8 == 0:
                progress.publish(phase='Packing the two eyes', frames=written,
                                 percent=round(min(98.0, 98.0 * written / max(expected, 1)), 2))
    finally:
        left_reader.close()
        right_reader.close()
        writer.close()
    if not written:
        raise PipelineError('InvalidOutput', 'No frame pair could be read.')
    metadata = {'layout': output_format,
                'matroskaStereoMode': MATROSKA_STEREO_MODE.get(output_format, ''),
                'filenameTag': bool(parameters['vr_metadata']), 'mp4Box': None,
                'mp4BoxError': ''}
    if parameters['vr_metadata'] and parameters['container'] == 'mp4' \
            and output_format in MP4_STEREO_MODE:
        import mp4_stereo
        try:
            metadata['mp4Box'] = mp4_stereo.write_stereo_mode(path, MP4_STEREO_MODE[output_format])
        except Exception as exc:
            metadata['mp4BoxError'] = '{}: {}'.format(type(exc).__name__, exc)
    report = {'settings': {k: v for k, v in parameters.items() if not k.startswith('_')},
              'left': left_info, 'right': right_info, 'stereoMetadata': metadata}
    report_path = outputs / 'package-report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    progress.publish(phase='Finished', percent=100.0)
    return {'video_file': str(path),
            'mimeType': 'video/mp4' if suffix == '.mp4' else 'video/x-matroska',
            'output_format': output_format, 'width': packed_w, 'height': packed_h,
            'per_eye_width': width, 'per_eye_height': height, 'frames': written, 'fps': fps,
            'file_size_bytes': path.stat().st_size, 'stereo_metadata': metadata,
            'report_file': str(report_path),
            'elapsed_seconds': round(time.monotonic() - started, 2)}
