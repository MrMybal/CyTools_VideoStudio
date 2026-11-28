"""Multi-segment films: what a film request accepts, shared by the Tool and the bridge.

A film is a CyTools film document (format "cytools-h3-film", written by CyTools Storyboard
or by hand): a MiniMax H3 Timeline Director timeline with one generation window per
segment. The windows follow Timeline Director's rules, checked here before anything is
uploaded: segments of 5 + 17n frames, each starting before the previous one ends by an
overlap of 1 or 5 + 17n frames (0 = independent), at most 9 pictures per segment. On the
GPU the CyTools H3 Film nodes run it segment by segment to disk.
"""
import copy

from .spec import FPS, RequestError, SAMPLERS, SCHEDULERS, TEXT_ENCODER_PRECISIONS, TRANSFORMER_PRECISIONS, \
    VIDEO_VAE_PRECISIONS, _number

FORMAT = 'cytools-h3-film'
MODELS = ('community_turbo8', 'official')
MAX_SEGMENTS = 64
MAX_SEGMENT_FRAMES = 3592
MAX_PICTURES = 9
MAX_VIDEOS = 3
MAX_AUDIOS = 3
MAX_REFERENCES = 12
MIN_VIDEO_SECONDS = 5 / FPS
IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
VIDEO_SUFFIXES = ('.mp4', '.mov', '.webm', '.mkv')
AUDIO_SUFFIXES = ('.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac') + VIDEO_SUFFIXES
DEFAULT_STEPS = {'community_turbo8': 8, 'official': 20}
DEFAULT_SAMPLER = {'community_turbo8': 'euler', 'official': 'res_multistep'}


def valid_overlap(frames):
    frames = int(frames)
    if frames <= 0:
        return 0
    if frames < 5:
        return 1
    return frames - ((frames - 5) % 17)


def check_windows(timeline):
    """Timeline Director's window rules; returns [(start, end, overlap)]."""
    config = timeline.get('segmentConfig') or {}
    segments = config.get('segments')
    if config.get('mode') != 'timeline' or not isinstance(segments, list) or not segments:
        raise RequestError('The film has no segment windows (segmentConfig.mode must be "timeline").')
    if len(segments) > MAX_SEGMENTS or int(config.get('count', len(segments))) != len(segments):
        raise RequestError(f'A film has 1 to {MAX_SEGMENTS} segments, and count must match the windows.')
    known = {asset.get('id') for asset in timeline.get('images') or [] if isinstance(asset, dict)}
    sounds = {asset.get('id') for asset in timeline.get('audios') or [] if isinstance(asset, dict)}
    clips = [c for c in timeline.get('videoClips') or [] if isinstance(c, dict)]
    windows, previous = [], None
    for index, segment in enumerate(segments):
        label = f'Segment {index + 1}'
        start, end = segment.get('startFrame'), segment.get('endFrame')
        if type(start) is not int or type(end) is not int:
            raise RequestError(f'{label}: startFrame and endFrame must be whole frame numbers.')
        length = end - start
        if start < 0 or length < 5 or (length - 5) % 17 or length > MAX_SEGMENT_FRAMES:
            raise RequestError(f'{label}: {length} frames; a segment lasts 5 + 17n frames (at most 150 s).')
        overlap = previous[1] - start if previous else 0
        if previous is None and start != 0:
            raise RequestError('Segment 1 must start at frame 0.')
        if previous is not None and (start <= previous[0] or end <= previous[1] or overlap < 0
                                     or overlap >= min(length, previous[1] - previous[0])
                                     or (overlap and valid_overlap(overlap) != overlap)):
            raise RequestError(f'{label}: must start after segment {index} started, end after it ends, without a '
                               f'gap, and overlap it by 0, 1 or 5 + 17n frames (got {overlap}).')
        if not str(segment.get('prompt') or '').strip():
            raise RequestError(f'{label} has no prompt.')
        images = segment.get('images') or []
        if len(images) > MAX_PICTURES:
            raise RequestError(f'{label}: {len(images)} pictures; H3 takes {MAX_PICTURES} at most.')
        unknown = [i for i in images if i not in known]
        if unknown:
            raise RequestError(f'{label} uses unknown pictures: {", ".join(map(str, unknown))}.')
        audios = segment.get('audios') or []
        if len(audios) > MAX_AUDIOS:
            raise RequestError(f'{label}: {len(audios)} sounds; H3 takes {MAX_AUDIOS} at most.')
        unknown = [i for i in audios if i not in sounds]
        if unknown:
            raise RequestError(f'{label} uses unknown sounds: {", ".join(map(str, unknown))}.')
        videos = [c for c in clips if c.get('cytoolsSegment') == index + 1]
        if len(videos) > MAX_VIDEOS:
            raise RequestError(f'{label}: {len(videos)} videos; H3 takes {MAX_VIDEOS} at most.')
        if len(images) + len(audios) + len(videos) > MAX_REFERENCES:
            raise RequestError(f'{label}: H3 takes {MAX_REFERENCES} reference files at most.')
        if audios and not (images or videos):
            raise RequestError(f'{label}: a sound reference needs a picture or a video in the same segment.')
        control = segment.get('cytoolsControl')
        if control is not None:
            if not isinstance(control, dict) or not isinstance(control.get('file'), str):
                raise RequestError(f'{label}: a depth control needs a video file.')
            if not 0 < float(control.get('strength', 0)) <= 2:
                raise RequestError(f'{label}: the control strength goes from 0 to 2.')
            if not 0 <= float(control.get('start', 0)) < float(control.get('end', 1)) <= 1:
                raise RequestError(f'{label}: the control applies from start to end, shares of the steps (0 to 1).')
        for clip in videos:
            clip_start, clip_end = float(clip['start']) * FPS, (float(clip['start']) + float(clip['duration'])) * FPS
            if clip_start < start - 0.5 or clip_end > end + 0.5:
                raise RequestError(f'{label}: the video {clip.get("name") or clip["file"]} lies outside its segment.')
        windows.append((start, end, overlap))
        previous = (start, end)
    return windows


def normalize_document(document):
    """Validated copy of a film document; picture paths are left as they are."""
    if not isinstance(document, dict) or document.get('format') != FORMAT:
        raise RequestError(f'Not a CyTools film file (format "{FORMAT}").')
    if int(document.get('version', 0)) != 1:
        raise RequestError(f'Unsupported film file version {document.get("version")}.')
    timeline = copy.deepcopy(document.get('timeline') or {})
    for asset in timeline.get('images') or []:
        if not isinstance(asset, dict) or not asset.get('id') or not isinstance(asset.get('file'), str):
            raise RequestError('Every film picture needs an id and a file.')
    for asset in timeline.get('audios') or []:
        if not isinstance(asset, dict) or not asset.get('id') or not isinstance(asset.get('file'), str):
            raise RequestError('Every film sound needs an id and a file.')
        if str(asset.get('audioMode') or '').lower() == 'locked':
            raise RequestError('Locked soundtracks are not supported by the film sampler; use reference sounds.')
        duration = asset.get('duration')
        if duration not in (None, 0) and not 0 < float(duration) <= 15.0:
            raise RequestError(f'{asset.get("name") or asset["file"]}: sound references last up to 15 s.')
    segments = len(((timeline.get('segmentConfig') or {}).get('segments')) or [])
    for clip in timeline.get('videoClips') or []:
        if not isinstance(clip, dict) or not isinstance(clip.get('file'), str):
            raise RequestError('Every film video needs a file.')
        if type(clip.get('cytoolsSegment')) is not int or not 1 <= clip['cytoolsSegment'] <= max(1, segments):
            raise RequestError('Every film video must name its segment (cytoolsSegment); Timeline Director would '
                               'otherwise use it in the neighbouring segments too.')
        if clip.get('hasAudio', True) is not False:
            raise RequestError('Film videos are picture references (hasAudio false): their sound would become a '
                               'locked soundtrack. Add the sound as a reference sound instead.')
        if clip.get('referenceMode', 'guide') != 'edit':
            raise RequestError('Film videos must use referenceMode "edit" (reference, not forced frames).')
        if not MIN_VIDEO_SECONDS <= float(clip.get('duration') or 0) <= 15.0:
            raise RequestError(f'{clip.get("name") or clip["file"]}: a video reference lasts 5/24 s to 15 s.')
    windows = check_windows(timeline)
    width = int(_number(document.get('width'), 'film width', 256, 2560, int))
    height = int(_number(document.get('height'), 'film height', 256, 2560, int))
    if width % 32 or height % 32:
        raise RequestError('The film width and height must be multiples of 32.')
    return {'format': FORMAT, 'version': 1, 'title': str(document.get('title') or 'Film')[:200], 'width': width,
            'height': height, 'timeline': timeline, 'frames': windows[-1][1],
            'segments': [{'start': s, 'end': e, 'overlap': o} for s, e, o in windows]}


def normalize(request, profile_int8=True):
    """A complete, validated film request (the film document plus sampling settings)."""
    if not isinstance(request, dict):
        raise RequestError('The request must be an object.')
    film = normalize_document(request.get('film'))
    model = request.get('model', 'community_turbo8')
    if model not in MODELS:
        raise RequestError(f'model must be one of {", ".join(MODELS)}.')
    steps = request.get('steps') or DEFAULT_STEPS[model]
    steps = int(_number(steps, 'steps', 2, 100, int))
    sampler = request.get('sampler') or DEFAULT_SAMPLER[model]
    if sampler not in SAMPLERS:
        raise RequestError(f'Unknown sampler {sampler!r}.')
    scheduler = request.get('scheduler', 'simple')
    if scheduler not in SCHEDULERS:
        raise RequestError(f'Unknown scheduler {scheduler!r}.')
    timeline = film['timeline']
    second_pass = bool(request['second_pass']) if request.get('second_pass') is not None else bool(timeline.get('secondPass'))
    high = request.get('second_pass_high_steps') or timeline.get('secondPassHighSteps') or max(1, steps // 4)
    high = int(_number(high, 'second_pass_high_steps', 1, 99, int))
    if second_pass and high >= steps:
        raise RequestError(f'The high-resolution steps ({high}) must be fewer than the steps ({steps}).')
    acceleration = request.get('acceleration', 'none')
    if acceleration not in ('none', 'turbo4'):
        raise RequestError('acceleration must be none or turbo4 (films use the reference transformer).')
    if model == 'community_turbo8' and acceleration != 'none':
        raise RequestError('The community turbo transformer already contains its acceleration.')
    if model == 'community_turbo8' and not profile_int8:
        raise RequestError('The community turbo transformer is int8 only and this GPU runtime cannot run int8 '
                           '(PyTorch CUDA 13 on an Ampere or newer card). Use model "official".')
    precision = dict(request.get('precision') or {})
    for key, allowed in (('transformer', TRANSFORMER_PRECISIONS), ('text_encoder', TEXT_ENCODER_PRECISIONS),
                         ('video_vae', VIDEO_VAE_PRECISIONS)):
        precision[key] = precision.get(key) or 'auto'
        if precision[key] not in allowed:
            raise RequestError(f'precision.{key} must be one of {", ".join(allowed)}.')
    seed = int(_number(request.get('seed', 42), 'seed', 0, 2 ** 53 - 1, int))
    seeds = {}
    for key, value in (request.get('segment_seeds') or {}).items():
        number = int(_number(key, 'segment_seeds key', 1, len(film['segments']), int))
        seeds[str(number)] = int(_number(value, f'segment_seeds[{number}]', 0, 2 ** 53 - 1, int))
    name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(request.get('film_name') or film['title']))
    return {
        'task': 'film', 'film': film, 'model': model, 'steps': steps, 'sampler': sampler, 'scheduler': scheduler,
        'seed': seed, 'segment_seeds': seeds, 'second_pass': second_pass, 'second_pass_high_steps': high,
        'acceleration': acceleration, 'precision': precision,
        'text_encoder_device': 'cpu' if request.get('text_encoder_device') == 'cpu' else 'default',
        'continue_audio': bool(request.get('continue_audio', True)),
        'ref_image_size': request.get('ref_image_size', 'match') if request.get('ref_image_size', 'match') in ('match', 'max') else 'match',
        'reuse': bool(request.get('reuse', True)), 'lossless': bool(request.get('lossless', False)),
        'film_name': (name.strip('_') or 'film')[:60],
        'depth_control': any(controls(film['timeline'])),
        'width': film['width'], 'height': film['height'], 'frames': film['frames'],
        'duration': film['frames'] / FPS,
    }


MEDIA_KEYS = (('images', IMAGE_SUFFIXES), ('audios', AUDIO_SUFFIXES), ('videoClips', VIDEO_SUFFIXES),
              ('controls', VIDEO_SUFFIXES))


def controls(timeline):
    """The per-segment depth controls (Fun ControlNet), None where a segment has none."""
    return [s.get('cytoolsControl') for s in (timeline.get('segmentConfig') or {}).get('segments') or []]


def _assets(timeline, key):
    return [c for c in controls(timeline) if c] if key == 'controls' else timeline.get(key) or []


def request_files(request, kinds=False):
    """Every file of the film once; with kinds=True, (file, allowed suffixes) pairs."""
    seen, files = set(), []
    for key, suffixes in MEDIA_KEYS:
        for asset in _assets(request['film']['timeline'], key):
            if asset['file'] not in seen:
                seen.add(asset['file'])
                files.append((asset['file'], suffixes) if kinds else asset['file'])
    return files


def replace_files(request, mapping):
    result = copy.deepcopy(request)
    for key, _ in MEDIA_KEYS:
        for asset in _assets(result['film']['timeline'], key):
            asset['file'] = mapping.get(asset['file'], asset['file'])
    return result


def segment_seeds_text(request):
    return ', '.join(f'{k}:{v}' for k, v in sorted(request['segment_seeds'].items(), key=lambda kv: int(kv[0])))


def estimate_seconds(request, gpu_name='A100-SXM4-40GB'):
    """Rough wall clock: every segment sampled (reuse is not known in advance)."""
    relative = {'H100': 0.45, 'A100': 1.0, 'L4': 3.2, 'T4': 7.0, 'RTX PRO 6000': 0.6, 'G4': 0.6}
    factor = next((v for k, v in relative.items() if k in gpu_name), 1.0)
    total = 90
    for segment in request['film']['segments']:
        frames = segment['end'] - segment['start']
        latent_t = ((frames - 5) // 17) * 5 + 2
        tokens = (request['width'] // 32) * (request['height'] // 32) * latent_t
        per_step = 1.9e-4 * tokens * (tokens / 30000) ** 0.35 * factor
        if request['second_pass']:
            low = request['steps'] - request['second_pass_high_steps']
            per_segment = per_step * (low / 4 + request['second_pass_high_steps'])
        else:
            per_segment = per_step * request['steps']
        total += 40 + per_segment
    return round(total)
