"""Local media work with the ffmpeg shipped by imageio-ffmpeg (no system install).

H3 reads reference and control videos at 24 fps and 2 to 15 s, so every video is
re-timed here before it is uploaded; frames are extracted for shot chaining; shots are
concatenated (cut or crossfade, audio included) for sequences longer than 15 s; and
image sequences rendered by the Unreal plugin become control videos. Every call runs
ffmpeg as a child process with an argument list (never a shell) and kills it when the
job is cancelled.
"""
import json
import os
import re
import subprocess
import time
from pathlib import Path

FPS = 24


class MediaError(RuntimeError):
    pass


def ffmpeg():
    import shutil

    executable = os.environ.get('VIDEOSTUDIO_FFMPEG') or shutil.which('ffmpeg')
    if executable:
        return executable
    raise MediaError('Install or select FFmpeg in VideoStudio Components.')


def run(arguments, cancelled=lambda: False, timeout=3600):
    import tempfile
    command = [ffmpeg(), '-hide_banner', '-nostdin', '-y', '-loglevel', 'error', *[str(a) for a in arguments]]
    # The diagnostic stream goes to a file: a full pipe would block ffmpeg while we poll it.
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log,
                                   creationflags=0x08000000 if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0)
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            if cancelled() or time.monotonic() > deadline:
                process.kill()
                process.wait()
                raise MediaError('ffmpeg was stopped (cancelled or timed out).')
            time.sleep(0.05)
        log.seek(0)
        err = log.read().decode('utf-8', 'replace')
    if process.returncode:
        lines = [l for l in err.splitlines() if l.strip()]
        raise MediaError('ffmpeg failed: ' + ' | '.join(lines[-3:]))
    return err


def probe(path):
    """Duration, size, frame rate and audio presence, parsed from ffmpeg's own report."""
    path = Path(path)
    if not path.is_file():
        raise MediaError(f'{path} does not exist.')
    process = subprocess.run([ffmpeg(), '-hide_banner', '-nostdin', '-i', str(path)], capture_output=True,
                             creationflags=0x08000000 if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0)
    text = process.stderr.decode('utf-8', 'replace')
    info = {'path': str(path), 'duration': None, 'width': None, 'height': None, 'fps': None,
            'hasVideo': False, 'hasAudio': False, 'sampleRate': None}
    match = re.search(r'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)', text)
    if match:
        h, m, s = match.groups()
        info['duration'] = int(h) * 3600 + int(m) * 60 + float(s)
    video = re.search(r'Stream #.*Video: .*?(\d{2,5})x(\d{2,5})', text)
    if video:
        info['hasVideo'] = True
        info['width'], info['height'] = int(video.group(1)), int(video.group(2))
        rate = re.search(r'(\d+(?:\.\d+)?) fps', text)
        if rate:
            info['fps'] = float(rate.group(1))
    audio = re.search(r'Stream #.*Audio: .*?(\d+) Hz', text)
    if audio:
        info['hasAudio'] = True
        info['sampleRate'] = int(audio.group(1))
    if not info['hasVideo'] and not info['hasAudio']:
        raise MediaError(f'{path.name} is not a readable image, video or audio file.')
    return info


def conform_video(source, destination, max_seconds=15.0, keep_audio=True, cancelled=lambda: False,
                  width=None, height=None):
    """Re-time to 24 fps, cap the duration and use H.264/AAC in MP4, the codecs ComfyUI reads."""
    info = probe(source)
    arguments = ['-i', source, '-t', f'{max_seconds:.3f}', '-r', FPS, '-c:v', 'libx264', '-preset', 'veryfast',
                 '-crf', '16', '-pix_fmt', 'yuv420p']
    if width and height:
        arguments += ['-vf', f'scale={int(width)}:{int(height)}:flags=lanczos']
    else:
        arguments += ['-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2']
    if keep_audio and info['hasAudio']:
        arguments += ['-c:a', 'aac', '-b:a', '192k', '-ar', '32000']
    else:
        arguments += ['-an']
    run([*arguments, destination], cancelled)
    return Path(destination)


def conform_audio(source, destination, max_seconds=15.0, cancelled=lambda: False):
    run(['-i', source, '-t', f'{max_seconds:.3f}', '-vn', '-ac', '2', '-ar', '32000', '-c:a', 'pcm_s16le',
         destination], cancelled)
    return Path(destination)


def extract_frame(source, destination, time_seconds=None, frame=None, cancelled=lambda: False):
    """A single PNG. Negative times/frames count from the end (-1 frame = last frame)."""
    info = probe(source)
    duration = info['duration'] or 0.0
    fps = info['fps'] or FPS
    last = frame == -1
    if frame is not None and not last:
        time_seconds = frame / fps if frame >= 0 else duration + frame / fps
    time_seconds = 0.0 if time_seconds is None else float(time_seconds)
    if time_seconds < 0:
        time_seconds = duration + time_seconds
    time_seconds = min(max(0.0, time_seconds), max(0.0, duration - 1.0 / fps))
    if last:
        # Seeking to the exact end is unreliable: decode the last second, keep the final frame.
        run(['-sseof', f'{-min(duration, 1.0):.3f}', '-i', source, '-update', '1', destination], cancelled)
    else:
        run(['-ss', f'{time_seconds:.3f}', '-i', source, '-frames:v', '1', destination], cancelled)
    if not Path(destination).is_file():
        raise MediaError(f'No frame could be extracted at {time_seconds:.2f} s.')
    return Path(destination)


def concat(sources, destination, transition='cut', crossfade=0.5, cancelled=lambda: False, transitions=None):
    """Join clips; crossfades blend both picture and sound. `transitions` (one per seam,
    {'type': 'cut'|'crossfade'|'fade to black'|'fade from black', 'duration': s}) overrides
    the single `transition`."""
    sources = [Path(s) for s in sources]
    if not sources:
        raise MediaError('Nothing to concatenate.')
    if len(sources) == 1:
        run(['-i', sources[0], '-c', 'copy', destination], cancelled)
        return Path(destination)
    infos = [probe(s) for s in sources]
    width, height = infos[0]['width'], infos[0]['height']
    has_audio = all(i['hasAudio'] for i in infos)
    arguments = []
    for source in sources:
        arguments += ['-i', source]
    parts = []
    for index in range(len(sources)):
        parts.append(f'[{index}:v]scale={width}:{height}:flags=lanczos,setsar=1,fps={FPS},format=yuv420p[v{index}]')
        if has_audio:
            parts.append(f'[{index}:a]aresample=32000,aformat=channel_layouts=stereo[a{index}]')
    if transitions is not None:
        # One transition per seam: cut, crossfade, or a fade through black.
        if len(transitions) != len(sources) - 1:
            raise MediaError(f'{len(sources)} clips need {len(sources) - 1} transitions, not {len(transitions)}.')
        video, audio, total = '[v0]', '[a0]', infos[0]['duration']
        for index in range(1, len(sources)):
            seam = transitions[index - 1] or {}
            kind = seam.get('type', 'cut') if isinstance(seam, dict) else str(seam)
            length = infos[index]['duration']
            fade = max(0.0, min(float(seam.get('duration', crossfade) if isinstance(seam, dict) else crossfade),
                                total - 0.05, length - 0.05))
            if kind == 'cut' or fade <= 0:
                parts.append(f'{video}[v{index}]concat=n=2:v=1:a=0[vx{index}]')
                if has_audio:
                    parts.append(f'{audio}[a{index}]concat=n=2:v=0:a=1[ax{index}]')
                total += length
            else:
                effect = 'fade' if kind == 'crossfade' else 'fadeblack'
                parts.append(f'{video}[v{index}]xfade=transition={effect}:duration={fade:.3f}:'
                             f'offset={total - fade:.3f}[vx{index}]')
                if has_audio:
                    parts.append(f'{audio}[a{index}]acrossfade=d={fade:.3f}[ax{index}]')
                total += length - fade
            video, audio = f'[vx{index}]', f'[ax{index}]'
        maps = ['-map', video] + (['-map', audio] if has_audio else [])
    elif transition == 'crossfade' and crossfade > 0:
        offset = 0.0
        video, audio = '[v0]', '[a0]'
        for index in range(1, len(sources)):
            offset += infos[index - 1]['duration'] - crossfade
            parts.append(f'{video}[v{index}]xfade=transition=fade:duration={crossfade}:offset={offset:.3f}[vx{index}]')
            video = f'[vx{index}]'
            if has_audio:
                parts.append(f'{audio}[a{index}]acrossfade=d={crossfade}[ax{index}]')
                audio = f'[ax{index}]'
        maps = ['-map', video] + (['-map', audio] if has_audio else [])
    else:
        streams = ''.join(f'[v{i}]' + (f'[a{i}]' if has_audio else '') for i in range(len(sources)))
        parts.append(f'{streams}concat=n={len(sources)}:v=1:a={1 if has_audio else 0}[vout]' + ('[aout]' if has_audio else ''))
        maps = ['-map', '[vout]'] + (['-map', '[aout]'] if has_audio else [])
    arguments += ['-filter_complex', ';'.join(parts), *maps, '-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
                  '-pix_fmt', 'yuv420p']
    if has_audio:
        arguments += ['-c:a', 'aac', '-b:a', '192k']
    run([*arguments, destination], cancelled)
    return Path(destination)


def image_sequence(pattern, destination, fps=FPS, cancelled=lambda: False):
    """Unreal writes control passes as numbered PNGs (e.g. depth.%04d.png)."""
    run(['-framerate', fps, '-i', pattern, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '12',
         '-pix_fmt', 'yuv420p', destination], cancelled)
    return Path(destination)


def image_size(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.size


def thumbnail(source, destination, width=320, cancelled=lambda: False):
    run(['-ss', '0.5', '-i', source, '-frames:v', '1', '-vf', f'scale={width}:-2', destination], cancelled)
    return Path(destination)


def describe(path):
    return json.dumps(probe(path))
