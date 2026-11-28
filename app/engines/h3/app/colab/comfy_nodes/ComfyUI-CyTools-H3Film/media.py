"""Bounded-memory segment storage and streaming assembly with FFmpeg.

Adapted from the H3DiskSampler written for this project's Colab notebooks (ComfyUI-H3-
DiskSegments): one decoded frame at a time goes to a lossless FFV1 file, audio goes to
PCM float WAV, and the film is assembled with the concat demuxer without re-encoding the
video (plus an H.264 copy for playback).
"""
import shutil
import subprocess

import numpy as np

FPS = 24


def ffmpeg():
    exe = shutil.which('ffmpeg')
    if not exe:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([exe, '-version'], check=True, capture_output=True)
    return exe


def pipe(exe, args, chunks, log, interrupt=lambda: None):
    with open(log, 'ab') as err:
        proc = subprocess.Popen([exe, '-hide_banner', '-loglevel', 'error', '-y', *args],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
        try:
            for chunk in chunks:
                interrupt()
                proc.stdin.write(chunk)
            proc.stdin.close()
            while True:
                interrupt()
                try:
                    rc = proc.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    pass
            if rc:
                raise RuntimeError(f'FFmpeg exited with code {rc}; see {log}')
        except BaseException:
            proc.kill()
            proc.wait()
            raise


def save_video(exe, images, path, interrupt=lambda: None):
    count, height, width, channels = images.shape
    if count < 1 or channels < 3:
        raise ValueError('Invalid video tensor')

    def frames():
        for frame in images:
            yield (frame[..., :3].detach().cpu().float().clamp(0, 1).numpy() * 255).round().astype(np.uint8).tobytes()
    pipe(exe, ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(FPS), '-i', 'pipe:0',
               '-an', '-c:v', 'ffv1', '-level', '3', '-threads', '2', '-pix_fmt', 'bgr0', '-f', 'nut', str(path)],
         frames(), path.parent / 'ffmpeg.log', interrupt)


def save_audio(exe, audio, start, count, path, interrupt=lambda: None):
    wave = audio['waveform']
    rate = int(audio['sample_rate'])
    if wave.ndim != 3 or wave.shape[0] != 1 or rate <= 0:
        raise ValueError('Expected a single audio batch [1, channels, samples]')
    available = int(wave.shape[-1]) - start
    if count < 1 or available < count:
        raise ValueError(f'Decoded audio too short: {available} samples available, {count} required')

    def chunks():
        for offset in range(0, count, 65536):
            part = wave[0, :, start + offset:start + min(count, offset + 65536)]
            yield part.detach().cpu().float().T.contiguous().numpy().astype('<f4', copy=False).tobytes()
    pipe(exe, ['-f', 'f32le', '-ar', str(rate), '-ac', str(wave.shape[1]), '-i', 'pipe:0',
               '-c:a', 'pcm_f32le', str(path)], chunks(), path.parent / 'ffmpeg.log', interrupt)


def assemble(exe, run, segments, sample_rate, target_frames, master=True, interrupt=lambda: None):
    """segments: [{'video': name, 'audio': name, 'frames': n, 'audio_samples': n}]"""
    if not segments:
        raise ValueError('Nothing to assemble')
    for kind in ('video', 'audio'):
        (run / f'{kind}.txt').write_text(''.join(
            f"file '{s[kind]}'\nduration {(s['frames'] / FPS if kind == 'video' else s['audio_samples'] / sample_rate):.12f}\n"
            for s in segments), encoding='utf-8')
    total = sum(s['frames'] for s in segments)
    target = min(target_frames or total, total)
    samples = round(target * sample_rate / FPS)
    common = ['-f', 'concat', '-safe', '1', '-i', str(run / 'video.txt'),
              '-f', 'concat', '-safe', '1', '-i', str(run / 'audio.txt'),
              '-map', '0:v:0', '-map', '1:a:0', '-af', f'atrim=end_sample={samples},asetpts=PTS-STARTPTS']
    lossless = run / 'film_lossless.mkv'
    pipe(exe, [*common, '-c:v', 'copy', '-c:a', 'pcm_f32le', '-t', f'{target / FPS:.12f}', str(lossless)],
         (), run / 'ffmpeg.log', interrupt)
    preview = run / 'film.mp4'
    pipe(exe, ['-i', str(lossless), '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-threads', '2',
               '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '320k', '-movflags', '+faststart', str(preview)],
         (), run / 'ffmpeg.log', interrupt)
    if not master:
        lossless.unlink(missing_ok=True)
        lossless = None
    return lossless, preview, target
