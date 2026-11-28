"""The segment loop: sample, write to disk, carry the latent, reuse what is unchanged.

`engine` hides ComfyUI (see nodes.ComfyEngine); tests drive the same loop with a fake one.
Memory stays bounded: only the previous latent (and, for a one-frame seam, its last frame)
goes from one segment to the next; decoded frames and audio are written and released.
"""
import gc
import time

from . import film_core as core
from . import media


def render_film(engine, *, output_root, film_name, seed, segment_seeds='', reuse=True, master=True,
                continue_audio=True, shared=None, interrupt=lambda: None, notify=lambda event: None,
                exe=None):
    count = engine.count
    overlaps = list(engine.overlaps)
    if len(overlaps) != count:
        raise ValueError('Inconsistent segment plan: one overlap per segment is needed.')
    trims = [0] + [0 if not x else engine.valid_guide_frames(x) for x in overlaps[1:]]
    overrides = core.parse_segment_seeds(segment_seeds, count)
    seeds = [int(overrides.get(i, seed)) for i in range(count)]
    parts = [engine.segment_parts(i) for i in range(count)]
    shared = dict(shared or {}, continueAudio=bool(continue_audio))
    fingerprints = core.segment_fingerprints(parts, overlaps, seeds, shared)

    exe = exe or media.ffmpeg()
    run = core.new_run(output_root, film_name)
    manifest = {'version': 1, 'film': film_name, 'fps': media.FPS, 'segmentCount': count, 'seed': int(seed),
                'segmentSeeds': {str(i + 1): s for i, s in overrides.items()}, 'status': 'running',
                'targetFrames': int(engine.target_frames or 0), 'overlaps': overlaps, 'segments': [],
                'fingerprints': fingerprints, 'started': time.time()}
    reused = 0
    if reuse:
        source, reusable = core.find_reusable(run.parent, fingerprints, exclude=run)
        if source is not None and reusable:
            manifest['segments'] = core.adopt_segments(source, run, reusable)
            reused = reusable
            notify({'phase': 'reused', 'segments': reused, 'count': count, 'from': source.name})
    core.write_manifest(run, manifest)

    previous = last_image = None
    audio_frames = sum(e['audioLength'] for e in manifest['segments'])
    if reused:
        last = manifest['segments'][-1]
        manifest['sampleRate'], manifest['channels'] = last['sampleRate'], last['channels']
        if reused < count:
            previous = core.load_latent(core.segment_path(run, reused - 1, 'latent.pt'), engine.nested_type)
            if overlaps[reused] == 1:
                last_image = core.load_latent(core.segment_path(run, reused - 1, 'last.pt'), engine.nested_type)
    try:
        for index in range(reused, count):
            interrupt()
            started = time.time()
            notify({'phase': 'sampling', 'segment': index + 1, 'count': count, 'seed': seeds[index]})
            previous = engine.sample(index, previous, last_image, seeds[index])
            last_image = None
            gc.collect()
            core.save_latent(core.segment_path(run, index, 'latent.pt'), previous)
            notify({'phase': 'decoding', 'segment': index + 1, 'count': count})
            images = engine.decode_video(previous)
            length = int(images.shape[0])
            if length <= trims[index]:
                raise ValueError(f'Segment {index + 1} is shorter than its overlap.')
            keep_last = index + 1 < count and overlaps[index + 1] == 1
            if keep_last:
                last_image = images[-1:].detach().cpu().clone()
                core.save_latent(core.segment_path(run, index, 'last.pt'), last_image)
            video = core.segment_path(run, index, 'nut')
            media.save_video(exe, images[trims[index]:], video, interrupt)
            del images
            gc.collect()
            audio = engine.decode_audio(previous)
            rate, channels = int(audio['sample_rate']), int(audio['waveform'].shape[1])
            if manifest.get('sampleRate') not in (None, rate) or manifest.get('channels') not in (None, channels):
                raise ValueError('The audio format changed between segments.')
            manifest.update(sampleRate=rate, channels=channels)
            # With continued audio the next segment re-generates the seam, so this segment's
            # audio stops where the next one starts; otherwise the overlap head is dropped.
            if continue_audio:
                audio_length = length - (overlaps[index + 1] if index + 1 < count else 0)
                start = 0
            else:
                audio_length = length - trims[index]
                start = round(trims[index] * rate / media.FPS)
            samples = round((audio_frames + audio_length) * rate / media.FPS) - round(audio_frames * rate / media.FPS)
            wav = core.segment_path(run, index, 'wav')
            media.save_audio(exe, audio, start, samples, wav, interrupt)
            del audio
            audio_frames += audio_length
            manifest['segments'].append({
                'index': index, 'fingerprint': fingerprints[index], 'video': video.name, 'audio': wav.name,
                'frames': length - trims[index], 'audioLength': audio_length, 'audio_samples': samples,
                'sampleRate': rate, 'channels': channels, 'lastFrame': keep_last, 'seed': seeds[index],
                'seconds': round(time.time() - started, 1)})
            core.write_manifest(run, manifest)
            engine.free()
            notify({'phase': 'saved', 'segment': index + 1, 'count': count, 'seconds': round(time.time() - started, 1)})
        previous = last_image = None
        gc.collect()
        notify({'phase': 'assembling', 'count': count})
        segments = [{'video': e['video'], 'audio': e['audio'], 'frames': e['frames'],
                     'audio_samples': e['audio_samples']} for e in manifest['segments']]
        lossless, preview, frames = media.assemble(exe, run, segments, manifest['sampleRate'],
                                                   manifest['targetFrames'], master, interrupt)
        manifest.update(status='complete', film=preview.name, lossless=lossless.name if lossless else None,
                        frames=frames, finished=time.time(), reusedSegments=reused)
        core.write_manifest(run, manifest)
        notify({'phase': 'done', 'count': count, 'reused': reused, 'film': str(preview)})
        return {'film': preview, 'lossless': lossless, 'run': run, 'reused': reused, 'frames': frames,
                'manifest': manifest}
    except BaseException as error:
        manifest.update(status='interrupted', error=f'{type(error).__name__}: {error}')
        core.write_manifest(run, manifest)
        raise
