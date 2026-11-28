"""What MiniMax H3-Base accepts, and the normalisation shared by the Tool and the bridge.

Everything here is plain Python with no third-party import, because the desktop Tool
validates a request with the very same rules before sending it through the tunnel.
The numbers mirror the model card and ComfyUI's `comfy_extras/nodes_minimax_h3.py`:
24 fps, 4 to 15 s, a 768 px short edge capped at 768x1344 pixels, frame counts on the
17k+5 grid of the video VAE, at most 9 images, 3 videos and 3 audio clips (12 files).
"""
import math

FPS = 24
MIN_DURATION = 4.0
MAX_DURATION = 15.0
CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
BASE_MAX_PIXELS = 768 * 1344
MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3
MAX_REF_FILES = 12
MAX_GUIDES = 16

TASKS = ('t2va', 'fl2va', 'ref2va')
ASPECTS = {'21:9': 21 / 9, '16:9': 16 / 9, '4:3': 4 / 3, '1:1': 1.0, '3:4': 3 / 4, '9:16': 9 / 16}
ACCELERATIONS = ('none', 'turbo4', 'turbo8')
CONTROL_PREPROCESS = ('none', 'canny')
CONTROL_VERSIONS = ('2.0', '1.0')
TRANSFORMER_PRECISIONS = ('auto', 'bf16', 'pruned_bf16', 'int8', 'pruned_int8', 'pruned_fp8')
TEXT_ENCODER_PRECISIONS = ('auto', 'bf16', 'int8', 'nvfp4')
VIDEO_VAE_PRECISIONS = ('auto', 'fp16', 'int8')
SAMPLERS = ('res_multistep', 'euler', 'euler_ancestral', 'dpmpp_2m', 'uni_pc', 'lcm')
SCHEDULERS = ('simple', 'normal', 'beta', 'linear_quadratic', 'sgm_uniform')
DEFAULT_STEPS = 20
TURBO_STEPS = {'turbo4': 4, 'turbo8': 8}


class RequestError(ValueError):
    """A request the model cannot run; the message is shown to the user as is."""


def align_frame_count(frames):
    """The video VAE decodes 17k+5 frames; ComfyUI snaps upwards, so do we."""
    frames = max(5, int(frames))
    while frames % 17 != 5:
        frames += 1
    return frames


def frames_for_duration(seconds):
    return align_frame_count(round(float(seconds) * FPS))


def actual_duration(seconds):
    return frames_for_duration(seconds) / FPS


def _round32(value):
    return max(CANVAS_MULTIPLE, round(value / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)


def canvas_for_ratio(ratio, short_edge=BASE_SHORT_EDGE):
    """ComfyUI's adapt_canvas, generalised to a smaller short edge for faster drafts."""
    short_edge = int(short_edge)
    max_pixels = BASE_MAX_PIXELS * (short_edge / BASE_SHORT_EDGE) ** 2
    if ratio >= 1.0:
        width, height = short_edge * ratio, short_edge
    else:
        width, height = short_edge, short_edge / ratio
    if width * height > max_pixels:
        scale = math.sqrt(max_pixels / (width * height))
        width, height = width * scale, height * scale
    return _round32(width), _round32(height)


def ratio_of(aspect):
    if aspect not in ASPECTS:
        raise RequestError(f'Unknown aspect ratio {aspect!r}; use one of {", ".join(ASPECTS)}.')
    return ASPECTS[aspect]


def _number(value, name, low, high, kind=float):
    try:
        value = kind(value)
    except (TypeError, ValueError):
        raise RequestError(f'{name} must be a number.') from None
    if not low <= value <= high:
        raise RequestError(f'{name} must be between {low} and {high} (got {value}).')
    return value


def _file(value, name):
    if value in (None, ''):
        return None
    if not isinstance(value, str):
        raise RequestError(f'{name} must be a file.')
    return value


def normalize(request, image_size=None):
    """Return a complete, validated request. `image_size(file) -> (w, h)` resolves the
    canvas of an image-anchored generation when the aspect ratio is 'auto'."""
    if not isinstance(request, dict):
        raise RequestError('The request must be an object.')
    task = request.get('task', 't2va')
    if task not in TASKS:
        raise RequestError(f'Unknown task {task!r}; use t2va, fl2va or ref2va.')
    prompt = (request.get('prompt') or '').strip()
    if not prompt:
        raise RequestError('The prompt is empty. H3 needs a text description even with references.')

    duration = _number(request.get('duration', 5.0), 'duration', MIN_DURATION, MAX_DURATION)
    frames = frames_for_duration(duration)
    if frames / FPS > MAX_DURATION + 0.2:
        raise RequestError('Duration too long once aligned on the 17k+5 frame grid.')

    first = _file(request.get('first_frame'), 'first_frame')
    last = _file(request.get('last_frame'), 'last_frame')
    if task == 't2va' and (first or last):
        task = 'fl2va'

    short_edge = int(_number(request.get('short_edge', BASE_SHORT_EDGE), 'short_edge', 256, 1440, int))
    if short_edge % CANVAS_MULTIPLE:
        raise RequestError('short_edge must be a multiple of 32.')
    aspect = request.get('aspect', 'auto')
    width, height = request.get('width'), request.get('height')
    if width or height:
        width = int(_number(width, 'width', 256, 2560, int))
        height = int(_number(height, 'height', 256, 2560, int))
        if width % CANVAS_MULTIPLE or height % CANVAS_MULTIPLE:
            raise RequestError('width and height must be multiples of 32.')
        # Keep the label a normalised request already carries, so normalising twice is stable.
        aspect = aspect if aspect in ASPECTS or aspect == 'auto' else 'custom'
    elif aspect == 'auto':
        anchor = first or last
        if anchor and image_size is not None:
            w, h = image_size(anchor)
            width, height = canvas_for_ratio(w / h, short_edge)
        else:
            aspect = '16:9'
            width, height = canvas_for_ratio(ASPECTS[aspect], short_edge)
    else:
        width, height = canvas_for_ratio(ratio_of(aspect), short_edge)

    guides = []
    for index, guide in enumerate(request.get('guides') or []):
        if not isinstance(guide, dict):
            raise RequestError(f'guides[{index}] must be an object.')
        kind = guide.get('kind', 'image')
        if kind not in ('image', 'video', 'audio', 'video_audio'):
            raise RequestError(f'guides[{index}].kind must be image, video, audio or video_audio.')
        file = _file(guide.get('file'), f'guides[{index}].file')
        if not file:
            raise RequestError(f'guides[{index}] has no file.')
        if 'frame' in guide and guide['frame'] is not None:
            frame = int(_number(guide['frame'], f'guides[{index}].frame', -frames, frames - 1, int))
        else:
            seconds = _number(guide.get('time', 0.0), f'guides[{index}].time', -MAX_DURATION, MAX_DURATION)
            frame = round(seconds * FPS)
            frame = min(frame, frames - 1) if frame >= 0 else max(frame, -frames)
        guides.append({'kind': kind, 'file': file, 'frame': frame})
    if len(guides) > MAX_GUIDES:
        raise RequestError(f'At most {MAX_GUIDES} timed guides per generation.')

    refs = request.get('references') or {}
    images = [_file(x, 'references.images') for x in refs.get('images') or []]
    videos = []
    for index, item in enumerate(refs.get('videos') or []):
        item = {'file': item} if isinstance(item, str) else dict(item or {})
        if not _file(item.get('file'), f'references.videos[{index}]'):
            raise RequestError(f'references.videos[{index}] has no file.')
        videos.append({'file': item['file'], 'with_audio': bool(item.get('with_audio', True))})
    audios = [_file(x, 'references.audios') for x in refs.get('audios') or []]
    if any(x is None for x in images + audios):
        raise RequestError('A reference entry is empty.')
    if len(images) > MAX_REF_IMAGES or len(videos) > MAX_REF_VIDEOS or len(audios) > MAX_REF_AUDIOS:
        raise RequestError('H3 accepts at most 9 reference images, 3 videos and 3 audio clips.')
    if len(images) + len(videos) + len(audios) > MAX_REF_FILES:
        raise RequestError('H3 accepts at most 12 reference files in total.')
    if audios and not (images or videos):
        raise RequestError('An audio reference must be paired with at least one image or video reference.')
    if (images or videos or audios) and task != 'ref2va':
        task = 'ref2va'

    control = request.get('control') or None
    if control:
        if not _file(control.get('video'), 'control.video') and not _file(control.get('mask'), 'control.mask'):
            raise RequestError('control needs a control video (or an inpainting mask).')
        preprocess = control.get('preprocess', 'none')
        if preprocess not in CONTROL_PREPROCESS:
            raise RequestError('control.preprocess must be none or canny.')
        version = str(control.get('version', '2.0'))
        if version not in CONTROL_VERSIONS:
            raise RequestError('control.version must be 2.0 or 1.0.')
        control = {
            'video': control.get('video') or None,
            'preprocess': preprocess,
            'canny_low': _number(control.get('canny_low', 0.4), 'control.canny_low', 0.01, 0.99),
            'canny_high': _number(control.get('canny_high', 0.8), 'control.canny_high', 0.01, 0.99),
            'strength': _number(control.get('strength', 1.0), 'control.strength', 0.0, 10.0),
            'start': _number(control.get('start', 0.0), 'control.start', 0.0, 1.0),
            'end': _number(control.get('end', 1.0), 'control.end', 0.0, 1.0),
            'mask': control.get('mask') or None,
            'source_video': control.get('source_video') or None,
            'version': version,
        }
        if control['start'] > control['end']:
            raise RequestError('control.start must not exceed control.end.')
        # The ControlNet template runs on the Ref2VA transformer; keyframes become guides.
        task = 'ref2va'

    if task == 'ref2va':
        if first:
            guides.insert(0, {'kind': 'image', 'file': first, 'frame': 0})
        if last:
            guides.append({'kind': 'image', 'file': last, 'frame': -1})
        first = last = None

    acceleration = request.get('acceleration', 'none')
    if acceleration not in ACCELERATIONS:
        raise RequestError('acceleration must be none, turbo4 or turbo8.')
    if acceleration == 'turbo8' and task == 'ref2va':
        raise RequestError('The 8-step turbo LoRA exists only for T2VA/FL2VA; use turbo4 for references.')
    steps = request.get('steps')
    steps = TURBO_STEPS.get(acceleration, DEFAULT_STEPS) if steps in (None, '', 0) else steps
    steps = int(_number(steps, 'steps', 1, 100, int))

    sampler = request.get('sampler', 'res_multistep')
    if sampler not in SAMPLERS:
        raise RequestError(f'Unknown sampler {sampler!r}.')
    scheduler = request.get('scheduler', 'simple')
    if scheduler not in SCHEDULERS:
        raise RequestError(f'Unknown scheduler {scheduler!r}.')

    precision = dict(request.get('precision') or {})
    for key, allowed in (('transformer', TRANSFORMER_PRECISIONS), ('text_encoder', TEXT_ENCODER_PRECISIONS),
                         ('video_vae', VIDEO_VAE_PRECISIONS)):
        precision[key] = precision.get(key) or 'auto'
        if precision[key] not in allowed:
            raise RequestError(f'precision.{key} must be one of {", ".join(allowed)}.')

    loras = []
    for index, lora in enumerate(request.get('loras') or []):
        name = (lora or {}).get('name', '')
        if not isinstance(name, str) or not name.strip():
            raise RequestError(f'loras[{index}] needs a file name.')
        parts = name.replace('\\', '/').split('/')
        if name.startswith(('/', '\\')) or ':' in name or '..' in parts:
            raise RequestError(f'loras[{index}] must be a file name inside the LoRA folder.')
        loras.append({'name': name, 'strength': _number(lora.get('strength', 1.0), f'loras[{index}].strength', -4.0, 4.0)})

    seed = int(_number(request.get('seed', 0), 'seed', 0, 2 ** 53 - 1, int))
    shift_video = request.get('shift_video')
    shift_audio = request.get('shift_audio')
    return {
        'task': task,
        'prompt': prompt,
        'duration': duration,
        'frames': frames,
        'width': int(width),
        'height': int(height),
        'aspect': aspect,
        'short_edge': short_edge,
        'seed': seed,
        'steps': steps,
        'sampler': sampler,
        'scheduler': scheduler,
        'shift_video': None if shift_video in (None, '') else _number(shift_video, 'shift_video', 0.01, 100.0),
        'shift_audio': None if shift_audio in (None, '') else _number(shift_audio, 'shift_audio', 0.01, 100.0),
        'first_frame': first,
        'last_frame': last,
        'guides': guides,
        'references': {'images': images, 'videos': videos, 'audios': audios},
        'ref_image_size': request.get('ref_image_size', 'match') if request.get('ref_image_size', 'match') in ('match', 'max') else 'match',
        'control': control,
        'acceleration': acceleration,
        'loras': loras,
        'precision': precision,
        'text_encoder_device': 'cpu' if request.get('text_encoder_device') == 'cpu' else 'default',
        'crf': None if request.get('crf') in (None, '') else _number(request['crf'], 'crf', 0, 51),
    }


def request_files(request):
    """Every file a normalised request points at, in a stable order, without duplicates."""
    seen, files = set(), []

    def add(value):
        if value and value not in seen:
            seen.add(value)
            files.append(value)

    add(request.get('first_frame'))
    add(request.get('last_frame'))
    for guide in request.get('guides', []):
        add(guide['file'])
    refs = request.get('references', {})
    for value in refs.get('images', []):
        add(value)
    for value in refs.get('videos', []):
        add(value['file'])
    for value in refs.get('audios', []):
        add(value)
    control = request.get('control') or {}
    for key in ('video', 'mask', 'source_video'):
        add(control.get(key))
    return files


def replace_files(request, mapping):
    """Copy of a normalised request whose file fields go through `mapping`."""
    import copy
    result = copy.deepcopy(request)
    get = lambda value: mapping.get(value, value) if value else value
    result['first_frame'] = get(result.get('first_frame'))
    result['last_frame'] = get(result.get('last_frame'))
    for guide in result.get('guides', []):
        guide['file'] = get(guide['file'])
    refs = result.get('references', {})
    refs['images'] = [get(x) for x in refs.get('images', [])]
    for video in refs.get('videos', []):
        video['file'] = get(video['file'])
    refs['audios'] = [get(x) for x in refs.get('audios', [])]
    if result.get('control'):
        for key in ('video', 'mask', 'source_video'):
            result['control'][key] = get(result['control'].get(key))
    return result


def estimate_seconds(request, gpu_name='A100-SXM4-40GB'):
    """Rough wall-clock estimate shown before a run; replaced by measured values later."""
    latent_t = ((request['frames'] - 5) // 17) * 5 + 2
    tokens = (request['width'] // 32) * (request['height'] // 32) * latent_t
    relative = {'H100': 0.45, 'A100': 1.0, 'L4': 3.2, 'T4': 7.0, 'RTX PRO 6000': 0.6, 'G4': 0.6}
    factor = next((v for k, v in relative.items() if k in gpu_name), 1.0)
    per_step = 1.9e-4 * tokens * (tokens / 30000) ** 0.35 * factor
    return round(60 + per_step * request['steps'])
