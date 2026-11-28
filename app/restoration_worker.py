"""Headless video restoration worker used by VideoStudio and Google Colab."""
import argparse
import contextlib
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from restoration_spec import params

FORMATS = 'mov,matroska,webm,avi,mpegts,asf,mxf,mpeg,flv,mp4'
COLOR_NAMES = {
    'bt709': ('bt709', 'bt709', 'bt709'),
    'smpte170m': ('smpte170m', 'smpte170m', 'smpte170m'),
    'bt470bg': ('bt470bg', 'gamma28', 'bt470bg'),
}
ENCODERS = {
    'h264': ('libx264', '.mp4'),
    'hevc': ('libx265', '.mp4'),
    'prores': ('prores_ks', '.mov'),
    'h264_nvenc': ('h264_nvenc', '.mp4'),
    'hevc_nvenc': ('hevc_nvenc', '.mp4'),
}
HIDDEN_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


class Cancelled(RuntimeError):
    pass


def save_json(path, data):
    pending = path.with_name(path.name + '.tmp')
    pending.write_text(json.dumps(data, ensure_ascii=False), 'utf-8')
    pending.replace(path)


def save_progress(path, data):
    # The parent polls progress.json; on Windows replacing a file it holds open
    # raises PermissionError. A skipped progress update must not fail the run.
    try:
        save_json(path, data)
    except PermissionError:
        pass


def media_info(source, ffprobe):
    result = subprocess.run(
        [ffprobe, '-v', 'error', '-protocol_whitelist', 'file', '-format_whitelist', FORMATS,
         '-show_streams', '-show_format', '-of', 'json', source],
        capture_output=True, timeout=30, check=False, creationflags=HIDDEN_WINDOW,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode('utf-8', 'replace').strip() or 'FFprobe failed.')
    if len(result.stdout) > 4 * 1024 ** 2:
        raise ValueError('Video metadata exceeds 4 MiB.')
    data = json.loads(result.stdout)
    streams = data.get('streams', [])
    video = next((row for row in streams if row.get('codec_type') == 'video'
                  and not row.get('disposition', {}).get('attached_pic')), None)
    if not video:
        raise ValueError('No playable video stream was found.')
    duration = 0.0
    for origin in (video, data.get('format', {})):
        try:
            value = float(origin.get('duration'))
            if math.isfinite(value) and value > 0:
                duration = value
                break
        except (TypeError, ValueError):
            pass
    return video, duration, any(row.get('codec_type') == 'audio' for row in streams)


def frame_rate(video, value):
    if value:
        return Fraction(str(value)).limit_denominator(100100)
    for entry in ('avg_frame_rate', 'r_frame_rate'):
        try:
            fps = Fraction(video[entry])
            if 0 < fps <= 240:
                return fps
        except (KeyError, ValueError, ZeroDivisionError):
            continue
    raise ValueError('Unable to determine a frame rate. Set fps explicitly.')


def video_shape(video):
    width, height = int(video.get('width', 0)), int(video.get('height', 0))
    for item in video.get('side_data_list', []):
        if item.get('side_data_type') == 'Display Matrix' and int(item.get('rotation', 0)) % 180:
            width, height = height, width
            break
    if not (0 < width <= 8192 and 0 < height <= 8192):
        raise ValueError('Source dimensions must be within 8192 × 8192.')
    return width, height


def validate_signal(video):
    transfer = video.get('color_transfer', '')
    format_name = video.get('pix_fmt', '')
    high_depth_names = ('10', '12', '14', '16', 'p010', 'p012', 'p016', 'rgb48', 'rgba64', 'xyz')
    bits = str(video.get('bits_per_raw_sample', ''))
    if (transfer in ('smpte2084', 'arib-std-b67') or
            (bits.isdecimal() and int(bits) > 8) or
            any(marker in format_name for marker in high_depth_names)):
        raise ValueError('Neural restoration currently accepts 8-bit SDR. Convert HDR or higher bit depth to SDR first.')


def media_input(source, start):
    return ['-ss', str(start), '-protocol_whitelist', 'file', '-format_whitelist', FORMATS, '-i', str(source)]


def decode_command(ffmpeg, source, video, fps, p):
    command = [ffmpeg, '-v', 'error', '-nostdin', '-threads', str(p['threads']), '-filter_threads', str(p['threads']),
               *media_input(source, p['start_seconds']), '-map', f"0:{video['index']}", '-an', '-sn',
               '-vf', f'fps={fps}', '-pix_fmt', 'rgb24']
    if p['frame_limit']:
        command += ['-frames:v', str(p['frame_limit'])]
    return [*command, '-f', 'rawvideo', 'pipe:1']


def encode_command(ffmpeg, source, target, width, height, fps, audio, color, sar, p):
    codec, _ = ENCODERS[p['encoder']]
    command = [ffmpeg, '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0']
    if audio:
        if p['frame_limit']:
            command += ['-t', str(float(Fraction(p['frame_limit']) / fps))]
        command += [*media_input(source, p['start_seconds'])]
    matrix, transfer, primaries = color
    scale_matrix = {'bt709': 'bt709', 'smpte170m': 'bt601', 'bt470bg': 'bt601'}[matrix]
    filters = f'pad=ceil(iw/2)*2:ceil(ih/2)*2,setsar={sar},scale=out_color_matrix={scale_matrix}:out_range=tv'
    command += ['-map', '0:v:0', '-c:v', codec, '-vf', filters,
                '-colorspace', matrix, '-color_trc', transfer, '-color_primaries', primaries, '-color_range', 'tv',
                '-filter_threads', str(p['threads']), '-threads', str(p['threads'])]
    if audio:
        command += ['-map', '1:a:0?', '-af', 'apad', '-c:a', 'aac', '-b:a', '192k', '-shortest']
    if p['encoder'] == 'prores':
        command += ['-profile:v', '2', '-pix_fmt', 'yuv422p10le']
    elif codec.endswith('_nvenc'):
        command += ['-preset', 'p5', '-rc', 'vbr', '-cq', str(p['quality']), '-b:v', '0', '-pix_fmt', 'yuv420p']
    else:
        command += ['-preset', 'veryfast', '-crf', str(p['quality']), '-pix_fmt', 'yuv420p']
        if codec == 'libx265':
            command += ['-x265-params', f"pools={p['threads']}:frame-threads=1", '-tag:v', 'hvc1']
    if target.suffix.lower() == '.mp4':
        command += ['-movflags', '+faststart']
    return [*command, str(target)]


def monitor_stop(cancelled, stopping, processes):
    while not stopping.wait(0.15):
        if cancelled():
            for process in processes:
                if process.poll() is None:
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
            return


def end_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
    process.wait()


@contextlib.contextmanager
def ffmpeg_pipeline(commands, root, cancelled):
    stopping = threading.Event()
    with contextlib.ExitStack() as stack:
        logs, processes = [], []
        for index, (name, command) in enumerate(zip(('decode', 'encode'), commands)):
            path = root / f'{name}.log'
            logs.append(path)
            log = stack.enter_context(path.open('wb'))
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE if index else subprocess.DEVNULL,
                stdout=subprocess.DEVNULL if index else subprocess.PIPE, stderr=log,
                creationflags=HIDDEN_WINDOW,
            )
            stack.callback(end_process, process)
            stack.callback((process.stdin if index else process.stdout).close)
            processes.append(process)
        watch = threading.Thread(target=monitor_stop, args=(cancelled, stopping, processes))
        watch.start()
        try:
            yield processes[0], processes[1], logs
        finally:
            stopping.set()
            watch.join()


def read_batch(pipe, batch, width, height):
    import numpy as np
    frame = width * height * 3
    data = bytearray(batch * frame)
    with memoryview(data) as buffer:
        offset = 0
        while offset < len(buffer):
            read = pipe.readinto(buffer[offset:])
            if not read:
                break
            offset += read
    if offset % frame:
        raise RuntimeError('FFmpeg returned an incomplete decoded frame.')
    return np.frombuffer(data, dtype=np.uint8, count=offset).reshape((-1, height, width, 3))


def check_process(process, log):
    if process.wait() != 0:
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 4600))
            message = stream.read().decode('utf-8', 'replace').strip()
        raise RuntimeError(message or f'FFmpeg exited with code {process.returncode}.')


def apply_batch(pipeline, frames, handshake, sink, progress, start_frame=0):
    from restoration_models import memory_error
    cursor = 0
    while cursor < len(frames):
        handshake()
        count = min(len(frames) - cursor, pipeline.plan.batch)
        try:
            enhanced = pipeline.apply(frames[cursor:cursor + count], handshake)
        except RuntimeError as error:
            if not memory_error(error) or not pipeline.plan.shrink():
                raise
        else:
            sink.write(memoryview(enhanced).cast('B'))
            pipeline.plan.peak_batch = max(pipeline.plan.peak_batch, count)
            cursor += count
            progress(start_frame + cursor)
            continue
        # Release the exception traceback before the allocator gets a second attempt.
        pipeline.target.clear()
    return cursor


def restore(parameters, destination, *, ffmpeg, ffprobe, cancelled=lambda: False, notify=lambda *_: None):
    import psutil
    from restoration_models import Pipeline, select_target
    import torch

    def check():
        if cancelled():
            raise Cancelled('Restoration cancelled.')

    p = params(parameters)
    source = Path(p['source']).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError('Choose a local video file.')
    root = Path(destination).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    video, duration, has_audio = media_info(source, ffprobe)
    validate_signal(video)
    width, height = video_shape(video)
    fps = frame_rate(video, p['fps'])
    if duration and p['start_seconds'] >= duration:
        raise ValueError('The start timestamp must be inside the source video.')
    torch.set_num_threads(min(p['threads'], os.cpu_count() or 1))
    target = select_target(p['device'], p['gpu_index'])
    if target.kind in ('cuda', 'rocm'):
        if target.free < 128 * 1024 ** 2:
            raise ValueError('Less than 128 MiB of GPU memory is currently available.')
        torch.cuda.set_per_process_memory_fraction(target.free * p['vram_fraction'] / target.total, target.index)
        if target.kind == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = torch.cuda.get_device_capability(target.index)[0] >= 8
    check()
    notify(4, f'Loading restoration on {target.name}')
    pipeline = Pipeline(p, target, width, height, psutil.virtual_memory().available)
    out_width, out_height = width * pipeline.scale, height * pipeline.scale
    if max(out_width, out_height) > 8192:
        raise ValueError('The selected scale makes the output exceed 8192 pixels per side.')
    _, extension = ENCODERS[p['encoder']]
    out = root / ('restored' + extension)
    partial = root / ('restored.partial' + extension)
    if out.exists() or partial.exists() or source in (out, partial):
        raise ValueError('Use a fresh output folder for each restoration.')
    audio = has_audio and p['copy_audio']
    color = COLOR_NAMES.get(video.get('color_space'), COLOR_NAMES['bt709'] if height > 576 else COLOR_NAMES['smpte170m'])
    try:
        sar = Fraction((video.get('sample_aspect_ratio') or '1:1').replace(':', '/'))
        if (width, height) != (video.get('width'), video.get('height')):
            sar = 1 / sar
        if sar <= 0:
            sar = Fraction(1)
    except (ValueError, ZeroDivisionError):
        sar = Fraction(1)
    commands = (
        decode_command(ffmpeg, source, video, fps, p),
        encode_command(ffmpeg, source, partial, out_width, out_height, fps, audio, color, sar, p),
    )
    count = min(p['frame_limit'] or sys.maxsize, math.ceil(max(0, duration - p['start_seconds']) * float(fps))) if duration else p['frame_limit']
    start, last = time.monotonic(), 0
    notify(7, f'Planned video: {out_width + out_width % 2} × {out_height + out_height % 2} | {target.name}')

    def progress(frames):
        nonlocal last
        now = time.monotonic()
        if now - last >= 0.5:
            last = now
            percent = min(95, 7 + 88 * frames / count) if count else 7
            notify(percent, f'{target.name} · {frames} frames · batch {pipeline.plan.batch} · tile {pipeline.plan.tile}')

    processed = 0
    try:
        with ffmpeg_pipeline(commands, root, cancelled) as (decoder, encoder, logs):
            try:
                while True:
                    check()
                    batch = read_batch(decoder.stdout, pipeline.plan.batch, width, height)
                    if not len(batch):
                        break
                    processed += apply_batch(pipeline, batch, check, encoder.stdin, progress, processed)
                encoder.stdin.close()
            except BrokenPipeError:
                check()
                check_process(encoder, logs[1])
                raise
            check()
            check_process(decoder, logs[0])
            check_process(encoder, logs[1])
        if not processed:
            raise ValueError('The selected input range contained no decoded frames.')
        actual, elapsed_media, _ = media_info(partial, ffprobe)
        partial.replace(out)
    finally:
        partial.unlink(missing_ok=True)
    info = {
        'video_file': str(out),
        'width': actual['width'], 'height': actual['height'], 'duration': elapsed_media,
        'codec': actual['codec_name'], 'frames': processed, 'fps': float(fps),
        'processing_fps': round(processed / max(0.001, time.monotonic() - start), 2),
        'device': target.describe(), 'batch_size': pipeline.plan.batch, 'largest_batch': pipeline.plan.peak_batch,
        'tile_size': pipeline.plan.tile,
        'memory_retries': pipeline.plan.retries, 'memory_budget_bytes': pipeline.plan.budget or None,
        'peak_allocated_bytes': target.peak(), 'model_stages': [model.describe() for model in pipeline.models.values()],
        'report_file': str(root / 'restoration.json'),
    }
    save_json(root / 'restoration.json', info)
    return info


def exchange(path):
    request = json.loads(path.read_text('utf-8'))
    stopping = path.with_name('cancel')
    try:
        if request.get('mode') == 'devices':
            from restoration_models import device_inventory
            result = device_inventory()
        else:
            result = restore(
                request['parameters'], request['output'], ffmpeg=request['ffmpeg'], ffprobe=request['ffprobe'],
                cancelled=stopping.exists, notify=lambda percent, step: save_progress(
                    path.with_name('progress.json'), {'percent': percent, 'currentStep': step}),
            )
        response = {'outputs': result}
    except Exception as error:
        import traceback
        traceback.print_exc(file=sys.stderr)
        code = ('Cancelled' if isinstance(error, Cancelled) or stopping.exists() else
                'RuntimeMissing' if isinstance(error, ModuleNotFoundError) else
                'InvalidParameters' if isinstance(error, (ValueError, FileNotFoundError)) else 'RestorationFailed')
        response = {'error': {'code': code, 'message': str(error), 'recoverable': code != 'Cancelled'}}
    save_json(path.with_name('response.json'), response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    run = actions.add_parser('run', help='Restore a local video from a VideoStudio JSON request')
    run.add_argument('request', type=Path)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--ffmpeg', default=shutil.which('ffmpeg') or 'ffmpeg')
    run.add_argument('--ffprobe', default=shutil.which('ffprobe') or 'ffprobe')
    actions.add_parser('exchange').add_argument('request', type=Path)
    actions.add_parser('devices', help='List accelerators and GPU memory')
    arguments = parser.parse_args()
    if arguments.action == 'exchange':
        exchange(arguments.request)
    elif arguments.action == 'devices':
        from restoration_models import device_inventory
        print(json.dumps(device_inventory(), indent=2))
    else:
        result = restore(
            json.loads(arguments.request.read_text('utf-8-sig')), arguments.output,
            ffmpeg=arguments.ffmpeg, ffprobe=arguments.ffprobe,
            notify=lambda percent, step: print(f'{percent:.0f}% {step}', file=sys.stderr, flush=True),
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
