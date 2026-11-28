"""Multi-segment films: a CyTools film file (exported by CyTools Storyboard) generated on the bridge.

The film file is a MiniMax H3 Timeline Director timeline (one window per panel, overlap
frames for continuity, pictures and prompt per segment) next to its pictures. This module
checks it with the same rules as the bridge, uploads the pictures (content-addressed, so a
re-run sends nothing again), submits one film job and downloads `film.mp4` (and the
lossless master on request). On the GPU the CyTools H3 Film Sampler renders segment by
segment to disk and reuses the unchanged segments of the previous runs of the same film.
"""
import copy
import json
import re
from pathlib import Path

from cytools_core import CyToolError

from . import generation
from .bridge_client import BridgeError
from h3_bridge import film as rules, spec

OPTION_KEYS = ('model', 'steps', 'sampler', 'scheduler', 'seed', 'segment_seeds', 'second_pass',
               'second_pass_high_steps', 'acceleration', 'precision', 'text_encoder_device', 'continue_audio',
               'ref_image_size', 'reuse', 'lossless', 'film_name')
IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp')


def film_path(value):
    path = Path(value or '')
    if path.is_dir():
        path = path / 'film.json'
    if not path.is_file():
        raise CyToolError('MissingInput', f'Film file not found: {value}')
    return path


def load(value):
    """The film document with every picture path made absolute and checked."""
    path = film_path(value)
    try:
        document = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise CyToolError('InvalidParameters', f'{path.name} is not readable JSON: {exc}') from None
    document = copy.deepcopy(document)
    timeline = document.get('timeline') or {}
    controls = [s.get('cytoolsControl') for s in (timeline.get('segmentConfig') or {}).get('segments') or []]
    for key in ('images', 'audios', 'videoClips', 'controls'):
        for asset in (controls if key == 'controls' else timeline.get(key)) or []:
            if isinstance(asset, dict) and isinstance(asset.get('file'), str):
                local = (path.parent / asset['file']).resolve()
                if not local.is_file():
                    raise CyToolError('MissingInput', f'Film file missing: {asset["file"]} (next to {path.name}).')
                asset['file'] = str(local)
    return document, path


def parse_seeds(value):
    """{"3": 1234} or "3:1234, 5:99" -> {"3": 1234, "5": 99}."""
    if isinstance(value, dict):
        return {str(k): int(v) for k, v in value.items()}
    seeds = {}
    for part in re.split(r'[,;\s]+', (value or '').strip()):
        if not part:
            continue
        match = re.fullmatch(r'(\d+)\s*[:=]\s*(\d+)', part)
        if not match:
            raise CyToolError('InvalidParameters', f'Segment seeds: {part!r} is not "segment:seed".')
        seeds[match.group(1)] = int(match.group(2))
    return seeds


def request_for(parameters):
    document, path = load(parameters['film'])
    request = {key: parameters[key] for key in OPTION_KEYS if parameters.get(key) is not None}
    if request.get('seed') == -1:  # "random" is decided when generating
        request.pop('seed')
    request['segment_seeds'] = parse_seeds(parameters.get('segment_seeds'))
    request.update(task='film', film=document)
    return request, path


def check(parameters):
    """Local validation and a summary (no network)."""
    request, path = request_for(parameters)
    try:
        normalized = rules.normalize(request)
    except spec.RequestError as exc:
        raise CyToolError('InvalidParameters', str(exc)) from None
    timeline = normalized['film']['timeline']
    segments = []
    for index, (window, segment) in enumerate(zip(normalized['film']['segments'],
                                                  timeline['segmentConfig']['segments'])):
        videos = [c for c in timeline.get('videoClips') or [] if c.get('cytoolsSegment') == index + 1]
        segments.append({'number': index + 1, 'startFrame': window['start'], 'endFrame': window['end'],
                         'overlap': window['overlap'], 'frames': window['end'] - window['start'],
                         'seconds': (window['end'] - window['start'] - window['overlap']) / spec.FPS,
                         'pictures': len(segment.get('images') or []), 'videos': len(videos),
                         'depthControl': bool(segment.get('cytoolsControl')),
                         'sounds': len(segment.get('audios') or []), 'prompt': segment['prompt']})
    return normalized, {'film': str(path), 'title': normalized['film']['title'], 'width': normalized['width'],
                        'height': normalized['height'], 'frames': normalized['frames'],
                        'duration': round(normalized['duration'], 3), 'segments': segments,
                        'model': normalized['model'], 'steps': normalized['steps'],
                        'secondPass': normalized['second_pass'],
                        'estimatedSeconds': rules.estimate_seconds(normalized)}


def conform(context, path, index, suffixes):
    """A copy in a format the bridge takes: PNG for pictures, MP4 for videos, WAV for sounds."""
    from . import media
    cancelled = context.cancellation.event.is_set
    try:
        if suffixes is rules.IMAGE_SUFFIXES:
            from PIL import Image
            target = context.path(f'prepared/film_{index:03d}.png')
            with Image.open(path) as image:
                image.convert('RGB').save(target)
        elif suffixes is rules.VIDEO_SUFFIXES:
            target = context.path(f'prepared/film_{index:03d}.mp4')
            media.conform_video(path, target, keep_audio=False, cancelled=cancelled)
        else:
            target = context.path(f'prepared/film_{index:03d}.wav')
            media.conform_audio(path, target, cancelled=cancelled)
    except (OSError, media.MediaError) as exc:
        context.cancellation.check()
        raise CyToolError('InvalidParameters', f'{path.name}: {exc}') from None
    return target


def run(context, parameters, stage=None, output_name='film'):
    generation.require_license()
    stage = stage or generation.Stage(context)
    cancelled = context.cancellation.event.is_set
    normalized, summary = check(parameters)
    stage.report(0.01, 'Checking the film')
    name, client = generation.client_for(parameters.get('connection', ''))
    try:
        health = client.health()
    except BridgeError as exc:
        raise generation._bridge_error(exc) from None
    film_engine = ((health.get('engine') or {}).get('check') or {}).get('film')
    if film_engine is None:
        raise CyToolError('BackendUnavailable', 'This Colab session runs an older bridge without films; regenerate '
                                                'the notebook from the Colab tab and start it again.')
    if film_engine.get('ok') is False:
        raise CyToolError('BackendUnavailable', 'Films are not installed on the GPU machine (notebook option '
                          'INSTALL_FILM_NODES): ' + '; '.join(film_engine.get('problems', [])[:4]))

    files = rules.request_files(normalized, kinds=True)
    upload = stage.sub(2, 8)
    remote = {}
    try:
        for index, (file, suffixes) in enumerate(files):
            path = Path(file)
            if path.suffix.lower() not in suffixes:
                path = conform(context, path, index, suffixes)
            upload.report(index / max(1, len(files)), 'Uploading the film media', path.name)
            remote[file] = client.upload(path, cancelled=cancelled)
        context.cancellation.check()
        job = client.submit(rules.replace_files(normalized, remote), client_job_id=context.job_id)
    except BridgeError as exc:
        context.cancellation.check()
        raise generation._bridge_error(exc) from None
    context.log(f'Film job {job["id"]} queued on connection {name!r}: {len(summary["segments"])} segments, '
                f'{summary["duration"]:.1f} s.')
    last_state = generation.wait_remote(context, client, job, stage.sub(8, 94))
    result = last_state['result']
    video = context.path(f'outputs/{output_name}.mp4')
    generation.download(context, client, job['id'], video, result, stage.sub(94, 97), label='Downloading the film')
    lossless = None
    if result.get('lossless'):
        lossless = context.path(f'outputs/{output_name}_lossless.mkv')
        generation.download(context, client, job['id'], lossless, result['lossless'], stage.sub(97, 100),
                            kind='lossless', label='Downloading the lossless master')
    record = {'video': str(video), 'lossless': str(lossless) if lossless else '', 'title': summary['title'],
              'film': summary['film'], 'width': result['width'], 'height': result['height'],
              'frames': result['frames'], 'duration': round(result['duration'], 3), 'fps': spec.FPS,
              'segments': result.get('segments'), 'reusedSegments': result.get('reused', 0),
              'segmentSeconds': result.get('segmentSeconds') or [], 'seed': normalized['seed'],
              'segmentSeeds': normalized['segment_seeds'], 'model': normalized['model'], 'steps': normalized['steps'],
              'gpu': result.get('gpuName', ''), 'generationSeconds': result.get('seconds'),
              'bridgeJobId': job['id'], 'connection': name, 'remoteRunFolder': result.get('runFolder', ''),
              'models': last_state.get('models') or {}}
    context.path(f'outputs/{output_name}.json').write_text(json.dumps(
        dict(record, options={k: normalized[k] for k in OPTION_KEYS if k in normalized}), indent=2,
        ensure_ascii=False), encoding='utf-8')
    stage.report(1.0, 'Completed')
    return record
