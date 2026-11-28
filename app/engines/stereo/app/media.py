"""ffmpeg based decoding, encoding and probing.

Imported by the front-end and by the private engine interpreter, so it must not import
torch, OpenCV, ImGui or cytools_core. Frames travel as raw RGB24 over pipes; nothing is
written to a temporary directory outside the job workspace.
"""
import json
import os
import re
import subprocess
import shutil

CREATE_NO_WINDOW = 0x08000000 if os.name == 'nt' else 0

VIDEO_SUFFIXES = ('.mp4', '.mkv', '.mov', '.webm', '.avi', '.m4v', '.mpg', '.mpeg', '.wmv', '.ts')


class MediaError(RuntimeError):
    """Raised when a source cannot be read or an encoder refuses to start."""


def _run(command, timeout=120):
    return subprocess.run([str(x) for x in command], capture_output=True, text=True,
                          errors='replace', timeout=timeout, creationflags=CREATE_NO_WINDOW)


def find_ffmpeg(explicit=''):
    if explicit and os.path.isfile(explicit):
        return explicit
    found = shutil.which('ffmpeg')
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on the installation
        raise MediaError('No ffmpeg binary was found. Install ffmpeg or the imageio-ffmpeg '
                         'package in the environment that runs this code.') from exc


def find_ffprobe(explicit=''):
    if explicit and os.path.isfile(explicit):
        return explicit
    return shutil.which('ffprobe') or ''


def _fraction(value, fallback=0.0):
    try:
        if '/' in str(value):
            numerator, denominator = str(value).split('/', 1)
            denominator = float(denominator)
            return float(numerator) / denominator if denominator else fallback
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _probe_with_ffprobe(ffprobe, path):
    result = _run([ffprobe, '-v', 'error', '-print_format', 'json', '-show_format',
                   '-show_streams', str(path)])
    if result.returncode:
        raise MediaError('ffprobe could not read this file: ' + (result.stderr or '').strip()[-400:])
    payload = json.loads(result.stdout)
    streams = payload.get('streams', [])
    video = next((s for s in streams if s.get('codec_type') == 'video'), None)
    if video is None:
        raise MediaError('This file has no video stream.')
    audio = next((s for s in streams if s.get('codec_type') == 'audio'), None)
    fmt = payload.get('format', {})
    fps = _fraction(video.get('avg_frame_rate'), 0.0) or _fraction(video.get('r_frame_rate'), 0.0)
    duration = _fraction(video.get('duration'), 0.0) or _fraction(fmt.get('duration'), 0.0)
    frames = int(video.get('nb_frames') or 0)
    rotation = 0
    for entry in video.get('side_data_list', []) or []:
        if 'rotation' in entry:
            rotation = int(entry['rotation'])
    return {
        'width': int(video.get('width') or 0), 'height': int(video.get('height') or 0),
        'fps': fps, 'duration_seconds': duration,
        'frames': frames, 'framesExact': bool(frames),
        'codec': video.get('codec_name', ''), 'profile': str(video.get('profile', '')),
        'pixel_format': video.get('pix_fmt', ''),
        'bit_rate': int(_fraction(video.get('bit_rate') or fmt.get('bit_rate') or 0)),
        'has_audio': audio is not None,
        'audio_codec': (audio or {}).get('codec_name', ''),
        'rotation': rotation, 'container': fmt.get('format_name', ''),
        'file_size_bytes': int(_fraction(fmt.get('size') or 0)),
        'prober': 'ffprobe',
    }


_SIZE = re.compile(r'(?<![\d])(\d{2,5})x(\d{2,5})(?![\d])')
_FPS = re.compile(r'([\d.]+)\s+fps')
_TBR = re.compile(r'([\d.]+)\s+tbr')
_DURATION = re.compile(r'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)')
_BITRATE = re.compile(r'bitrate:\s*(\d+)\s*kb/s')
_ROTATE = re.compile(r'rotate\s*:\s*(-?\d+)')


def _probe_with_ffmpeg(ffmpeg, path):
    """Fallback when only the imageio-ffmpeg binary is available: ffprobe is not shipped."""
    result = _run([ffmpeg, '-hide_banner', '-i', str(path)])
    text = (result.stderr or '') + (result.stdout or '')
    video_lines = [line for line in text.splitlines() if 'Stream #' in line and 'Video:' in line]
    if not video_lines:
        raise MediaError('ffmpeg could not read a video stream from this file: '
                         + text.strip()[-400:])
    line = video_lines[0]
    size = _SIZE.search(line)
    fps = _FPS.search(line) or _TBR.search(line)
    duration = _DURATION.search(text)
    seconds = 0.0
    if duration:
        seconds = int(duration.group(1)) * 3600 + int(duration.group(2)) * 60 + float(duration.group(3))
    codec = re.search(r'Video:\s*([A-Za-z0-9_]+)', line)
    pixel = re.search(r',\s*(yuv[a-z0-9]+|gbr[a-z0-9]*|rgb[a-z0-9]*|bgr[a-z0-9]*|gray[a-z0-9]*)', line)
    bitrate = _BITRATE.search(text)
    rotate = _ROTATE.search(text)
    rate = float(fps.group(1)) if fps else 0.0
    return {
        'width': int(size.group(1)) if size else 0, 'height': int(size.group(2)) if size else 0,
        'fps': rate, 'duration_seconds': seconds,
        'frames': int(seconds * rate) if seconds and rate else 0, 'framesExact': False,
        'codec': codec.group(1) if codec else '', 'profile': '',
        'pixel_format': pixel.group(1) if pixel else '',
        'bit_rate': int(bitrate.group(1)) * 1000 if bitrate else 0,
        'has_audio': 'Audio:' in text,
        'audio_codec': (re.search(r'Audio:\s*([A-Za-z0-9_]+)', text).group(1)
                        if 'Audio:' in text else ''),
        'rotation': int(rotate.group(1)) if rotate else 0, 'container': '',
        'file_size_bytes': os.path.getsize(path) if os.path.isfile(path) else 0,
        'prober': 'ffmpeg',
    }


def probe(path, ffmpeg='', ffprobe=''):
    """Describe a source. `framesExact` says whether the frame count is a real count."""
    ffmpeg = find_ffmpeg(ffmpeg)
    ffprobe = find_ffprobe(ffprobe)
    info = _probe_with_ffprobe(ffprobe, path) if ffprobe else _probe_with_ffmpeg(ffmpeg, path)
    if not info['width'] or not info['height']:
        raise MediaError('The video stream declares no usable picture size.')
    if info['rotation'] in (90, -90, 270, -270):
        # ffmpeg applies the display rotation while decoding, so the decoded frames are
        # already transposed. Report what the pipeline will actually receive.
        info['width'], info['height'] = info['height'], info['width']
    if not info['fps']:
        info['fps'] = 25.0
        info['fpsAssumed'] = True
    if not info['file_size_bytes'] and os.path.isfile(path):
        info['file_size_bytes'] = os.path.getsize(path)
    return info


def count_frames(path, ffmpeg='', timeout=3600):
    """Exact frame count, by decoding the stream once without writing anything."""
    ffmpeg = find_ffmpeg(ffmpeg)
    result = _run([ffmpeg, '-hide_banner', '-nostdin', '-i', str(path), '-map', '0:v:0',
                   '-f', 'null', '-'], timeout=timeout)
    matches = re.findall(r'frame=\s*(\d+)', (result.stderr or '') + (result.stdout or ''))
    return int(matches[-1]) if matches else 0


class FrameReader:
    """Decode a source into raw RGB24 frames of a fixed size."""

    def __init__(self, path, *, ffmpeg='', width=0, height=0, start_seconds=0.0,
                 duration_seconds=None, fps=None, extra_filters=()):
        self.ffmpeg = find_ffmpeg(ffmpeg)
        self.path = str(path)
        self.width, self.height = int(width), int(height)
        filters = list(extra_filters)
        if self.width and self.height:
            filters.append(f'scale={self.width}:{self.height}:flags=lanczos')
        command = [self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin']
        if start_seconds:
            command += ['-ss', f'{float(start_seconds):.6f}']
        command += ['-i', self.path]
        if duration_seconds:
            command += ['-t', f'{float(duration_seconds):.6f}']
        command += ['-map', '0:v:0']
        if fps:
            command += ['-vf', ','.join(filters + [f'fps={float(fps):.6f}'])] if filters \
                else ['-vf', f'fps={float(fps):.6f}']
        elif filters:
            command += ['-vf', ','.join(filters)]
        if not fps:
            command += ['-fps_mode', 'passthrough']
        command += ['-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
        self.command = command
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        stdin=subprocess.DEVNULL, bufsize=0,
                                        creationflags=CREATE_NO_WINDOW)
        self.frame_bytes = self.width * self.height * 3
        self.closed = False

    def read(self):
        """One frame as bytes, or None at the end of the stream."""
        if self.closed:
            return None
        buffer = bytearray()
        remaining = self.frame_bytes
        while remaining > 0:
            chunk = self.process.stdout.read(remaining)
            if not chunk:
                self.close()
                return None
            buffer += chunk
            remaining -= len(chunk)
        return bytes(buffer)

    def close(self):
        if self.closed:
            return
        self.closed = True
        process = self.process
        try:
            if process.stdout:
                process.stdout.close()
        except OSError:
            pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        try:
            self.error = (process.stderr.read() or b'').decode('utf-8', 'replace')[-2000:]
        except (OSError, ValueError):
            self.error = ''
        finally:
            try:
                process.stderr.close()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def encoder_arguments(codec, crf, preset, pixel_format, threads=0):
    """Translate the declared codec vocabulary into real ffmpeg arguments.

    `threads` bounds the frame threads of the software encoders. Their default is derived
    from the core count, and at a large frame size several encoders running at once hold
    several gigabytes of frame buffers; the measurements in
    data/reports/validation/resources.json are what set the default used by the pipeline.
    """
    from pipeline_spec import CODEC_TO_ENCODER
    name = CODEC_TO_ENCODER.get(codec, 'libx264')
    arguments = ['-c:v', name]
    if threads and name in ('libx264', 'libx265', 'ffv1'):
        arguments += ['-threads', str(int(threads))]
    if name in ('libx264', 'libx265'):
        arguments += ['-preset', preset, '-crf', str(int(crf))]
        if name == 'libx265':
            arguments += ['-tag:v', 'hvc1']
    elif name.endswith('_nvenc'):
        nvenc_preset = {'ultrafast': 'p1', 'veryfast': 'p2', 'fast': 'p3', 'medium': 'p4',
                        'slow': 'p6', 'slower': 'p7'}.get(preset, 'p5')
        arguments += ['-preset', nvenc_preset, '-rc', 'vbr', '-cq', str(int(crf)), '-b:v', '0']
        if name == 'hevc_nvenc':
            arguments += ['-tag:v', 'hvc1']
    elif name == 'ffv1':
        arguments += ['-level', '3', '-g', '1']
    arguments += ['-pix_fmt', pixel_format]
    return arguments


class FrameWriter:
    """Encode raw RGB24 frames into a container, optionally muxing the source audio."""

    def __init__(self, path, width, height, fps, *, ffmpeg='', codec='h264', crf=18,
                 preset='slow', pixel_format='yuv420p', threads=0, audio_source='',
                 audio_start=0.0, audio_duration=None, stereo_mode='', metadata=None,
                 faststart=True):
        self.ffmpeg = find_ffmpeg(ffmpeg)
        self.path, self.width, self.height = str(path), int(width), int(height)
        command = [self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                   '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                   '-s', f'{self.width}x{self.height}', '-r', f'{float(fps):.6f}', '-i', '-']
        if audio_source:
            if audio_start:
                command += ['-ss', f'{float(audio_start):.6f}']
            if audio_duration:
                command += ['-t', f'{float(audio_duration):.6f}']
            command += ['-i', str(audio_source), '-map', '0:v:0', '-map', '1:a:0?',
                        '-c:a', 'aac' if str(path).lower().endswith('.mp4') else 'copy',
                        '-shortest']
        command += encoder_arguments(codec, crf, preset, pixel_format, threads)
        for key, value in (metadata or {}).items():
            command += ['-metadata', f'{key}={value}']
        if stereo_mode:
            # Matroska carries a real StereoMode element; other containers ignore it.
            command += ['-metadata:s:v:0', f'stereo_mode={stereo_mode}',
                        '-metadata:s:v:0', f'StereoMode={stereo_mode}']
        if faststart and str(path).lower().endswith('.mp4'):
            command += ['-movflags', '+faststart']
        command += [str(path)]
        self.command = command
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, bufsize=0,
                                        creationflags=CREATE_NO_WINDOW)
        self.frames = 0
        self.closed = False

    def write(self, frame_bytes):
        if self.closed:
            raise MediaError('The encoder is already closed.')
        try:
            self.process.stdin.write(frame_bytes)
        except (BrokenPipeError, OSError) as exc:
            self.close(kill=True)
            raise MediaError('The encoder stopped accepting frames: ' + self.error) from exc
        self.frames += 1

    def close(self, kill=False):
        if self.closed:
            return self.frames
        self.closed = True
        process = self.process
        try:
            if process.stdin:
                process.stdin.close()
        except OSError:
            pass
        if kill and process.poll() is None:
            process.terminate()
        try:
            _, error = process.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            process.kill()
            _, error = process.communicate()
        self.error = (error or b'').decode('utf-8', 'replace')[-2000:]
        if not kill and process.returncode:
            raise MediaError('ffmpeg failed while encoding: ' + self.error)
        return self.frames

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.close(kill=exc_type is not None)


def available_encoders(ffmpeg=''):
    """Encoder names the available ffmpeg build really exposes."""
    try:
        ffmpeg = find_ffmpeg(ffmpeg)
    except MediaError:
        return []
    result = _run([ffmpeg, '-hide_banner', '-encoders'])
    names = []
    for line in (result.stdout or '').splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in 'VAS':
            names.append(parts[1])
    return names


def ffmpeg_version(ffmpeg=''):
    try:
        ffmpeg = find_ffmpeg(ffmpeg)
    except MediaError as exc:
        return {'path': '', 'version': '', 'error': str(exc)}
    result = _run([ffmpeg, '-version'])
    first = (result.stdout or '').splitlines()[:1]
    return {'path': ffmpeg, 'version': first[0] if first else '', 'error': ''}
