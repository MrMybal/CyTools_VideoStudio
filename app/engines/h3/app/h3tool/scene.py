"""Unreal scene packages -> H3 workflows.

The Unreal plugin exports a folder with `scene.json` (schema
`cytools.minimax_h3.unreal_scene/1`) and the images and videos it rendered: first/last
frames and timed keyframes seen through each shot's camera, subject reference images,
control passes (depth, pose, or the colour pass that becomes Canny edges on the GPU),
and the camera path sampled at 24 fps. This module turns that package into a workflow:
one generation per shot, prompts written in the structure of MiniMax's prompt guides
(integrated_multimodal_description / subject_definitions / overall_soundscape /
non_diegetic_music, dialogue in <d>[Language] ...</d>), the camera path translated into
H3's camera vocabulary, and the shots joined into one film.

Nothing here depends on the example scene of a particular project: every field is
optional except the shots and their duration, and unknown fields are ignored.
"""
import hashlib
import json
import math
from pathlib import Path
import uuid

from cytools_core import CyToolError

from . import DATA, workflow

SCHEMA = 'cytools.minimax_h3.unreal_scene/1'
CONTROL_TYPES = ('none', 'depth', 'pose', 'canny', 'custom')


def load(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'scene.json'
    try:
        scene = json.loads(path.read_text(encoding='utf-8-sig'))
    except OSError as exc:
        raise CyToolError('MissingInput', f'Cannot read the Unreal scene {path}: {exc}') from None
    except ValueError as exc:
        raise CyToolError('InvalidParameters', f'{path.name} is not valid JSON: {exc}') from None
    if scene.get('schema') != SCHEMA:
        raise CyToolError('InvalidParameters', f'{path.name} is not an Unreal scene package ({SCHEMA}).')
    if not scene.get('shots'):
        raise CyToolError('InvalidParameters', 'The scene has no shot. Add an H3 Shot actor in Unreal and export again.')
    return scene, path.parent


# ------------------------------------------------------------------ camera language

def _vector(a, b):
    return [b[i] - a[i] for i in range(3)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _forward(rotation):
    """Unreal rotator (pitch, yaw, roll in degrees) -> forward, right, up unit vectors."""
    pitch, yaw = math.radians(rotation[0]), math.radians(rotation[1])
    forward = [math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)]
    right = [-math.sin(yaw), math.cos(yaw), 0.0]
    up = [-math.sin(pitch) * math.cos(yaw), -math.sin(pitch) * math.sin(yaw), math.cos(pitch)]
    return forward, right, up


def _angle(delta):
    return (delta + 180.0) % 360.0 - 180.0


def camera_sentence(samples, duration, subject_distance=None):
    """Describe a sampled camera path with the motion types of the H3 prompt guide.

    `samples` are {"t", "location": [x,y,z] cm, "rotation": [pitch,yaw,roll] deg, "fov": deg}."""
    if not samples or len(samples) < 2:
        return 'The camera holds a static shot.'
    first, last = samples[0], samples[-1]
    move = _vector(first['location'], last['location'])
    forward, right, up = _forward(first['rotation'])
    along, lateral, vertical = _dot(move, forward), _dot(move, right), move[2]
    pitch = _angle(last['rotation'][0] - first['rotation'][0])
    yaw = _angle(last['rotation'][1] - first['rotation'][1])
    roll = _angle(last['rotation'][2] - first['rotation'][2])
    fov = (last.get('fov') or 0) - (first.get('fov') or 0)
    scale = max(subject_distance or 500.0, 100.0)
    path_length = sum(math.dist(a['location'], b['location']) for a, b in zip(samples, samples[1:]))
    rate = path_length / max(duration, 0.1)
    candidates = []
    if abs(along) > 0.05 * scale:
        candidates.append((abs(along) / scale, 'pushes in' if along > 0 else 'pulls out'))
    if abs(lateral) > 0.05 * scale:
        # Lateral move with a counter-rotation keeping the subject framed is an arc.
        if abs(yaw) > 10 and (yaw > 0) == (lateral < 0):
            candidates.append((abs(yaw) / 45.0 + abs(lateral) / scale, 'arcs around the subject'))
        else:
            candidates.append((abs(lateral) / scale, 'trucks right' if lateral > 0 else 'trucks left'))
    if abs(vertical) > 0.05 * scale:
        candidates.append((abs(vertical) / scale, 'pedestals up' if vertical > 0 else 'pedestals down'))
    if abs(yaw) > 3 and not any('arcs' in c[1] for c in candidates):
        candidates.append((abs(yaw) / 45.0, 'pans right' if yaw > 0 else 'pans left'))
    if abs(pitch) > 3:
        candidates.append((abs(pitch) / 30.0, 'tilts up' if pitch > 0 else 'tilts down'))
    if abs(roll) > 3:
        candidates.append((abs(roll) / 30.0, 'rolls clockwise' if roll > 0 else 'rolls counterclockwise'))
    if abs(fov) > 2:
        candidates.append((abs(fov) / 20.0, 'zooms in' if fov < 0 else 'zooms out'))
    if not candidates:
        return 'The camera holds a static shot.'
    candidates.sort(reverse=True)
    phrases = []
    for magnitude, verb in candidates[:2]:
        amplitude = ' with small amplitude' if magnitude < 0.25 else ' with large amplitude' if magnitude > 1.0 else ''
        speed = ''
        if verb in ('pushes in', 'pulls out', 'trucks right', 'trucks left', 'pedestals up', 'pedestals down'):
            speed = ' at slow speed' if rate < 40 else ' at fast speed' if rate > 250 else ''
        phrases.append(verb + amplitude + speed)
    return 'The camera ' + ' while it '.join(phrases) + '.'


# ------------------------------------------------------------------ prompts

def _clean(text):
    return ' '.join(str(text or '').split()).strip()


def _sentence(text):
    text = _clean(text)
    return text if not text or text[-1] in '.!?' else text + '.'


def _dialogue(lines, speakers, subjects):
    parts = []
    for line in lines or []:
        subject = line.get('subject', '')
        speaker = speakers.setdefault(subject or line.get('voice', 'narrator'), len(speakers) + 1)
        who = _clean(line.get('speakerDescription')) or _clean((subjects.get(subject) or {}).get('description')) \
            or _clean((subjects.get(subject) or {}).get('name')) or 'a voice'
        language = _clean(line.get('language')) or 'English'
        verb = 'says in an off-screen voiceover' if line.get('offScreen') else _clean(line.get('delivery')) or 'says'
        text = str(line.get('line', '')).strip()
        if not text:
            continue
        sentence = f'{who[0].upper() + who[1:]} (S{speaker}) {verb}: <d>[{language}] {text}</d>'
        if line.get('offScreen'):
            sentence += ' while their lips remain completely closed.'
        parts.append(sentence)
    return ' '.join(parts)


def compose_prompt(scene, shot, subject_order, picture_map, audio_map, keyframe_notes):
    """Return the H3 prompt of one shot. Free text in shot['prompt']['override'] wins."""
    prompt = shot.get('prompt') or {}
    if isinstance(prompt, str):
        return prompt
    if _clean(prompt.get('override')):
        return prompt['override'].strip()
    subjects = {s['id']: s for s in scene.get('subjects') or [] if s.get('id')}
    speakers = {}
    style = _clean(prompt.get('style') or scene.get('style')) or 'Cinematic, live-action'
    camera = _clean(prompt.get('camera')) or camera_sentence(shot.get('cameraPath') or [], float(shot['duration']),
                                                             shot.get('subjectDistance'))
    from .blocking import describe as describe_blocking
    staged = describe_blocking(shot['blocking']) if shot.get('blocking') else {'layout': '', 'events': ''}
    body = [f'[Shot 1] {style}, {_clean(prompt.get("scene")) or "the scene"}'.rstrip('.') + '.']
    if _clean(prompt.get('composition')):
        body.append(_sentence(prompt['composition']))
    if staged['layout']:
        body.append(staged['layout'])
    body.append(_sentence(camera))
    if _clean(prompt.get('action')):
        body.append(_sentence(prompt['action']))
    if staged['events']:
        body.append(staged['events'])
    dialogue = _dialogue(prompt.get('dialogue'), speakers, subjects)
    if dialogue:
        body.append(dialogue)
    for index, cut in enumerate(prompt.get('cuts') or [], start=2):
        seconds = float(cut.get('time', 0.0))
        minutes, rest = divmod(seconds, 60)
        text = _sentence(cut.get('description'))
        cut_dialogue = _dialogue(cut.get('dialogue'), speakers, subjects)
        body.append(f'[Shot {index}] At {int(minutes):02d}:{rest:06.3f}, the camera cuts to {text[0].lower() + text[1:] if text else "the next angle."}'
                    + (' ' + cut_dialogue if cut_dialogue else ''))
    sound = _clean(prompt.get('sound')) or 'N/A'
    music = _clean(prompt.get('music')) or 'N/A'
    description = ' '.join(body)
    if subject_order:
        definitions = []
        for number, subject_id in enumerate(subject_order, start=1):
            subject = subjects.get(subject_id, {})
            pictures = ', '.join(f'<Picture {n}>' for n in picture_map.get(subject_id, []))
            what = _clean(subject.get('description')) or _clean(subject.get('name')) or subject_id
            line = f'<Subject {number}> is {what}' + (f' in {pictures}' if pictures else '') + '.'
            definitions.append(line)
        for subject_id, audio_number in audio_map.items():
            number = subject_order.index(subject_id) + 1 if subject_id in subject_order else None
            speaker = speakers.setdefault(subject_id, len(speakers) + 1)
            target = f'<Subject {number}> (S{speaker})' if number else f'the speaker (S{speaker})'
            definitions.append(f'<Audio {audio_number}> is the voice-timbre reference for {target}.')
        retention = [f'<Subject {n}> (appears in [Shot 1]): fully_preserved - identity, clothing and proportions '
                     f'stay as in the reference.' for n in range(1, len(subject_order) + 1)]
        for audio_number in audio_map.values():
            retention.append(f'<Audio {audio_number}>: reference - the voice timbre is followed without copying the signal.')
        summary = _clean(prompt.get('summary')) or _sentence(f'{_clean(prompt.get("scene"))} {_clean(prompt.get("action"))}')
        for number, subject_id in enumerate(subject_order, start=1):
            name = _clean(subjects.get(subject_id, {}).get('name'))
            if name:
                description = description.replace(name, f'<Subject {number}>', 1)
        text = ('subject_definitions:\n' + '\n'.join(definitions) + '\n\nsummary:\n' + summary +
                '\n\nretention_analysis:\n' + '\n'.join(retention) + '\n\ndetailed_description:\n' + description +
                '\n\noverall_soundscape:\n' + sound + '\n\nnon_diegetic_music:\n' + music)
    else:
        text = ('\n'.join(keyframe_notes) + ('\n\n' if keyframe_notes else '') +
                'integrated_multimodal_description: ' + description +
                '\n\noverall_soundscape: ' + sound + '\n\nnon_diegetic_music: ' + music)
    return text.strip()


# ------------------------------------------------------------------ fidelity to the blocking

# How strictly the generated video follows the control pass. A blocking made of placeholder
# shapes is an indication, so the default for a shot with a blocking is 'indicative': a
# blurred, posterised depth applied weakly and only during the first denoising steps, which
# fixes composition and movement and leaves the shapes free. These values are starting
# points to be tuned on real generations; 'custom' uses the shot's own numbers.
FIDELITY = {
    'text': None,
    'indicative': {'strength': 0.35, 'start': 0.0, 'end': 0.35, 'blur': 'strong'},
    'guided': {'strength': 0.6, 'start': 0.0, 'end': 0.6, 'blur': 'medium'},
    'strict': {'strength': 1.0, 'start': 0.0, 'end': 1.0, 'blur': 'none'},
}
BLUR = {'none': None, 'medium': (6, 2, 16), 'strong': (12, 3, 32)}


def control_settings(shot):
    """None when the shot uses no control pass, else strength/start/end/blur/fidelity."""
    control = shot.get('control') or {}
    if control.get('type', 'none') == 'none':
        return None
    fidelity = shot.get('fidelity') or ('indicative' if shot.get('blocking') else 'custom')
    if fidelity not in (*FIDELITY, 'custom'):
        raise CyToolError('InvalidParameters', f'Shot {shot.get("id")}: unknown fidelity {fidelity!r}.')
    if fidelity == 'text':
        return None
    if fidelity == 'custom':
        values = {'strength': float(control.get('strength', 1.0)), 'start': float(control.get('start', 0.0)),
                  'end': float(control.get('end', 1.0)), 'blur': control.get('blur', 'none')}
    else:
        values = dict(FIDELITY[fidelity])
    if values['blur'] not in BLUR:
        raise CyToolError('InvalidParameters', f'Shot {shot.get("id")}: blur must be none, medium or strong.')
    values['fidelity'] = fidelity
    return values


def degrade_filter(blur, width, height):
    """ffmpeg filter that keeps the layout of a depth pass and drops its exact shapes."""
    if not BLUR.get(blur):
        return ''
    factor, sigma, step = BLUR[blur]
    small_w, small_h = max(2, width // factor // 2 * 2), max(2, height // factor // 2 * 2)
    return (f'scale={small_w}:{small_h}:flags=area,gblur=sigma={sigma},'
            f'scale={width // 2 * 2}:{height // 2 * 2}:flags=bicubic,'
            f"lutyuv=y='floor(val/{step})*{step}':u=128:v=128")


# ------------------------------------------------------------------ scene -> workflow

def shot_params(scene, shot, base):
    render = scene.get('render') or {}
    defaults = scene.get('defaults') or {}
    duration = float(shot['duration'])
    params = {k: v for k, v in defaults.items() if k in (
        'steps', 'sampler', 'scheduler', 'acceleration', 'precision', 'crf', 'shift_video', 'shift_audio',
        'text_encoder_device', 'loras', 'ref_image_size')}
    params['duration'] = duration
    if render.get('width') and render.get('height'):
        params['width'], params['height'] = int(render['width']), int(render['height'])
    else:
        params['aspect'] = render.get('aspect', '16:9')
        params['short_edge'] = int(render.get('shortEdge', 768))
    if shot.get('seed') is not None:
        params['seed'] = int(shot['seed'])
    subjects = {s['id']: s for s in scene.get('subjects') or [] if s.get('id')}
    subject_order, picture_map, audio_map, images, audios = [], {}, {}, [], []
    for subject_id in shot.get('subjects') or []:
        subject = subjects.get(subject_id)
        if not subject:
            continue
        pictures = [p for p in subject.get('images') or [] if p][:max(0, 9 - len(images))]
        if pictures and shot.get('useSubjectImages', True):
            subject_order.append(subject_id)
            start = len(images) + 1
            images.extend(pictures)
            picture_map[subject_id] = list(range(start, start + len(pictures)))
        if subject.get('voice') and shot.get('useVoices', True) and len(audios) < 3:
            audios.append(subject['voice'])
            audio_map[subject_id] = len(audios)
    keyframe_notes = []
    number = 0
    if shot.get('useFirstFrame', True) and shot.get('firstFrame'):
        params['first_frame'] = shot['firstFrame']
        number += 1
        keyframe_notes.append(f'For the target video, at 0.00 seconds into the target video, <Picture {number}> '
                              '(from [Shot 1]) is fully referenced.')
    if shot.get('useLastFrame', False) and shot.get('lastFrame'):
        params['last_frame'] = shot['lastFrame']
        number += 1
        keyframe_notes.append(f'How the reference pictures align with the target video — <Picture {number}> '
                              f'(from [Shot 1]) aligns with the {duration:.2f}-second mark of the target video.')
    guides = []
    if shot.get('useKeyframes', True):
        for key in shot.get('keyframes') or []:
            if key.get('image'):
                guides.append({'kind': 'image', 'file': key['image'], 'time': float(key.get('time', 0.0))})
    if guides:
        params['guides'] = guides
    if images or audios:
        params['references'] = {'images': images, 'videos': [], 'audios': audios}
    control = shot.get('control') or {}
    kind = control.get('type', 'none')
    if kind not in CONTROL_TYPES:
        raise CyToolError('InvalidParameters', f'Shot {shot.get("id")}: unknown control type {kind!r}.')
    settings = control_settings(shot)
    if settings and control.get('video'):
        params['control'] = {'video': control['video'], 'preprocess': 'canny' if kind == 'canny' else 'none',
                             'strength': settings['strength'], 'start': settings['start'], 'end': settings['end'],
                             'version': str(control.get('version', '2.0'))}
    params['prompt'] = compose_prompt(scene, shot, subject_order, picture_map, audio_map,
                                      keyframe_notes if not subject_order else [])
    params.update(shot.get('overrides') or {})
    return workflow._resolve_files(params, base)


def to_workflow(scene, base, shot_ids=None, chain=None, transition=None):
    shots = [s for s in scene['shots'] if s.get('enabled', True) and (not shot_ids or s.get('id') in shot_ids)]
    if not shots:
        raise CyToolError('InvalidParameters', 'None of the requested shots exists or is enabled.')
    continuity = scene.get('continuity') or {}
    chain = continuity.get('chain', False) if chain is None else chain
    items = []
    for index, shot in enumerate(shots):
        if not shot.get('id') or float(shot.get('duration', 0)) <= 0:
            raise CyToolError('InvalidParameters', f'Shot #{index + 1} needs an id and a duration.')
        if chain and index > 0 and not (shot.get('control') or {}).get('video'):
            # Continuity: start from the last generated frame of the previous shot rather than
            # from the Unreal render, so that the generated look carries over.
            shot = dict(shot, firstFrame='${steps.' + items[-1]['id'] + '.lastFrame}', useFirstFrame=True)
        params = shot_params(scene, shot, base)
        items.append({'id': _safe_id(shot['id']), 'params': params})
    output = scene.get('output') or {}
    return {
        'schema': workflow.SCHEMA,
        'name': output.get('name') or scene.get('sequence', '').rsplit('/', 1)[-1] or 'Unreal scene',
        'description': f'Generated from the Unreal scene {scene.get("level", "")} {scene.get("sequence", "")}'.strip(),
        'defaults': {'seed_policy': 'increment', 'seed': int((scene.get('defaults') or {}).get('seed', 1234))},
        'steps': [{'id': 'film', 'type': 'sequence', 'shots': items,
                   'chain': 'none',
                   'transition': transition or continuity.get('transition', 'cut'),
                   'crossfade': float(continuity.get('crossfade', 0.5)),
                   'concat': output.get('concat', True)}],
        'output': 'film' if output.get('concat', True) and len(items) > 1 else items[-1]['id'],
    }


def _safe_id(value):
    import re
    cleaned = re.sub(r'[^A-Za-z0-9_-]+', '_', str(value)).strip('_') or 'shot'
    return cleaned if cleaned[0].isalpha() else 's_' + cleaned


def encode_control_sequences(context, scene, base):
    """Unreal writes control passes as numbered PNGs; H3 reads a 24 fps video."""
    from . import media
    for shot in scene['shots']:
        control = shot.get('control') or {}
        settings = control_settings(shot) if shot.get('enabled', True) else None
        pattern = control.get('sequence')
        if settings is None or not (pattern or control.get('video')):
            continue
        # Only a depth pass is blurred: a blurred skeleton or edge map would mean nothing.
        wanted = settings['blur'] if control.get('type') == 'depth' else 'none'
        target = context.path(f'prepared/{_safe_id(shot.get("id"))}_control.mp4')
        if control.get('video'):
            if wanted == 'none':
                continue
            path = workflow._absolute(control['video'], base)
            info = media.probe(path)
            size = (info['width'], info['height'])
            source = ['-i', path]
        else:
            # Numbering may start at 0 or 1; take the first frame that exists.
            start = 0 if '%' in pattern and (base / (pattern % 0)).is_file() else 1
            first = base / (pattern % start if '%' in pattern else pattern)
            if not first.is_file():
                raise CyToolError('MissingInput', f'Shot {shot.get("id")}: control frames {pattern} were not exported.')
            size = media.image_size(first)
            source = ['-framerate', control.get('fps', 24), '-start_number', start, '-i', base / pattern]
        blur = degrade_filter(wanted, *size)
        try:
            media.run([*source, *(['-vf', blur] if blur else []), '-an',
                       '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '12', '-pix_fmt', 'yuv420p', target],
                      context.cancellation.event.is_set)
        except media.MediaError as exc:
            context.cancellation.check()
            raise CyToolError('InvalidParameters', f'Shot {shot.get("id")}: {exc}') from None
        control['video'] = str(target)


# ------------------------------------------------------------------ interpretation

INTERPRETATION = 'interpretation.json'


def interpretation_path(base):
    key = hashlib.sha256(str(base.resolve()).encode('utf-8')).hexdigest()
    return DATA / 'scene-configurations' / key / INTERPRETATION


def write_interpretation(base, data):
    path = interpretation_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{uuid.uuid4().hex}.json')
    try:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _llm_context(scene, shot):
    """What the rewriting model gets besides the rules text: meaning, not raw samples."""
    from .blocking import describe as describe_blocking
    actors = [{'role': a.get('role'), 'name': a.get('name'), 'description': a.get('description')}
              for a in (shot.get('blocking') or {}).get('actors') or []]
    staged = describe_blocking(shot['blocking']) if shot.get('blocking') else {}
    return json.dumps({'duration': shot.get('duration'), 'style': scene.get('style', ''), 'actors': actors,
                       'layout': staged.get('layout', ''), 'events': staged.get('events', ''),
                       'camera': camera_sentence(shot.get('cameraPath') or [], float(shot['duration']),
                                                 shot.get('subjectDistance'))}, ensure_ascii=False)


def read_interpretation(base, scene):
    try:
        path = interpretation_path(base)
        data = json.loads((path if path.is_file() else base / INTERPRETATION).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    # An interpretation belongs to one export; a new export of the scene invalidates it.
    if data.get('exportedAt') != scene.get('exportedAt'):
        return {}
    return data


def interpret(scene, base, shot_ids=None, rewrite=None, cancellation=None, progress=None):
    """Per shot: the rules prompt, the optional LLM rewrite and the prompt that will be used.

    `rewrite` is None or {'provider', 'model', 'transport', 'instructions'}. Prompts the
    user already edited are kept: they are the user's decision, not ours to overwrite."""
    previous = read_interpretation(base, scene).get('shots', {})
    shots = [s for s in scene['shots'] if s.get('enabled', True) and (not shot_ids or s.get('id') in shot_ids)]
    result = {}
    for index, shot in enumerate(shots):
        if cancellation is not None:
            cancellation.check()
        if progress:
            progress(index / max(1, len(shots)), f'Shot {shot.get("id")}')
        rules = shot_params(scene, dict(shot, prompt=dict(shot.get('prompt') or {}, override='')), base)['prompt']
        entry = {'rules': rules, 'rewritten': '', 'accepted': None, 'problems': [], 'edited': False,
                 'fidelity': (control_settings(shot) or {}).get('fidelity', 'text'),
                 'control': control_settings(shot)}
        old = previous.get(shot['id'])
        if old and old.get('edited'):
            entry.update(prompt=old['prompt'], edited=True, rewritten=old.get('rewritten', ''))
        elif rewrite and rewrite.get('provider'):
            from . import llm
            answer = llm.rewrite(rules, _llm_context(scene, shot), rewrite['provider'], rewrite.get('model', ''),
                                 rewrite.get('transport', ''), cancellation, instructions=rewrite.get('instructions', ''))
            entry.update(rewritten=answer['text'] if answer['accepted'] else answer.get('rejected', ''),
                         accepted=answer['accepted'], problems=answer['problems'], prompt=answer['text'],
                         provider=answer['provider'], model=answer.get('model', ''))
        else:
            entry['prompt'] = rules
        result[shot['id']] = entry
    data = {'schema': 'cytools.minimax_h3.interpretation/1', 'exportedAt': scene.get('exportedAt'),
            'shots': {**previous, **result}}
    write_interpretation(base, data)
    return data


def save_prompt(scene_path, shot_id, text):
    """The user's own edit of a shot prompt, kept by later interpretations."""
    scene, base = load(scene_path)
    data = read_interpretation(base, scene) or {'schema': 'cytools.minimax_h3.interpretation/1',
                                                'exportedAt': scene.get('exportedAt'), 'shots': {}}
    entry = data['shots'].setdefault(shot_id, {})
    entry.update(prompt=text, edited=True)
    write_interpretation(base, data)
    return data


def interpret_operation(context, parameters):
    scene, base = load(parameters['scene'])
    rewrite = None
    if parameters.get('rewrite') == 'llm':
        from .llm_settings import load as llm_settings
        settings = llm_settings()
        rewrite = {'provider': parameters.get('provider') or settings.get('provider', ''),
                   'model': parameters.get('model') or settings.get('model', ''),
                   'transport': parameters.get('transport') or settings.get('transport', ''),
                   'instructions': parameters.get('instructions') or settings.get('instructions', '')}
        if not rewrite['provider']:
            raise CyToolError('InvalidParameters', 'Choose an LLM provider for the rewrite (Unreal tab or "provider").')
    if parameters.get('reset_edits'):
        data = read_interpretation(base, scene)
        for entry in data.get('shots', {}).values():
            entry['edited'] = False
        if data:
            write_interpretation(base, data)
    data = interpret(scene, base, parameters.get('shots') or None, rewrite, context.cancellation,
                     lambda f, step: context.progress(round(100 * f, 1), currentStep=step))
    output = context.path('outputs/interpretation.json')
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    return {'scene': str(base / 'scene.json'), 'interpretation': str(output), 'shots': data['shots']}


def run(context, parameters):
    scene, base = load(parameters['scene'])
    if parameters.get('rewrite') == 'llm' and not read_interpretation(base, scene):
        interpret_operation(context, parameters)
    if parameters.get('use_interpretation', True):
        chosen = read_interpretation(base, scene).get('shots', {})
        for shot in scene['shots']:
            text = (chosen.get(shot.get('id')) or {}).get('prompt')
            if text:
                shot['prompt'] = dict(shot.get('prompt') or {}, override=text)
    encode_control_sequences(context, scene, base)
    document = to_workflow(scene, base, parameters.get('shots') or None, parameters.get('chain'),
                           parameters.get('transition'))
    if not document.get('output'):
        document.pop('output', None)
    preview = context.path('outputs/scene_workflow.json')
    preview.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding='utf-8')
    settings = memory_settings(scene, parameters)
    if settings['mode'] == 'off':
        result = workflow.run(context, {'workflow': document, 'inputs': {}, 'connection': parameters.get('connection', '')})
    else:
        result = run_with_memory(context, scene, document, settings, parameters.get('connection', ''), base)
    result['workflowFile'] = str(preview)
    result['scene'] = str(base / 'scene.json')
    return result


def memory_settings(scene, parameters):
    from . import memory
    settings = {**memory.DEFAULTS, **(scene.get('memory') or {})}
    for key, name in (('mode', 'memory'), ('max_refs', 'memory_max_refs'), ('threshold', 'memory_threshold'),
                      ('characters', 'memory_characters'), ('interval', 'memory_interval')):
        if parameters.get(name) is not None:
            settings[key] = parameters[name]
    if settings['mode'] not in memory.MODES:
        raise CyToolError('InvalidParameters', f'memory must be one of {", ".join(memory.MODES)}.')
    return settings


def run_with_memory(context, scene, document, settings, connection_name='', base_folder=None):
    """Shots in order: recall what earlier shots showed, generate, remember what this one shows."""
    from . import generation, media, memory
    store = memory.Memory.for_scene(scene)
    sequence = document['steps'][0]
    items = sequence['shots']
    originals = {_safe_id(s['id']): s for s in scene['shots']}
    base_seed = int(document['defaults'].get('seed', 1234))
    stage = generation.Stage(context)
    cancelled = context.cancellation.event.is_set
    steps, plan, previous = {}, [], None
    for index, item in enumerate(items):
        context.cancellation.check()
        shot = originals.get(item['id'], {'id': item['id']})
        params = json.loads(json.dumps(item['params']))
        if isinstance(params.get('first_frame'), str) and params['first_frame'].startswith('${steps.'):
            params['first_frame'] = previous['lastFrame'] if previous else None
        params.setdefault('seed', base_seed + index)
        params['connection'] = connection_name
        references = params.setdefault('references', {'images': [], 'videos': [], 'audios': []})
        subjects_with_images = {s for s in shot.get('subjects') or []}
        recalled = store.recall(shot, settings, subjects_with_images)
        # The user's reference images of the locations in view come first, then what was generated.
        own = memory.Memory.location_references(scene, shot, base_folder)
        recalled['places'] = own + [e for e in recalled['places']][:max(0, int(settings['max_refs']))]
        free_images = 9 - len(references.get('images') or [])
        free_files = 12 - len(references.get('images') or []) - len(references.get('videos') or []) - len(references.get('audios') or [])
        room = max(0, min(free_images, free_files))
        recalled['places'] = recalled['places'][:room]
        recalled['characters'] = recalled['characters'][:max(0, room - len(recalled['places']))]
        used = {'places': [e['id'] for e in recalled['places']], 'characters': [e['id'] for e in recalled['characters']],
                'scores': {e['id']: e.get('score') for e in recalled['places']}, 'firstFrame': None}
        if recalled['places'] or recalled['characters']:
            params['prompt'], files = memory.apply(params['prompt'], recalled, len(references.get('images') or []) + 1)
            references['images'] = list(references.get('images') or []) + [str(store.path(e)) for e in files]
        if recalled['first_frame'] and not params.get('first_frame'):
            params['first_frame'] = str(store.path(recalled['first_frame']))
            used['firstFrame'] = recalled['first_frame']['id']
        if not any(references.get(k) for k in ('images', 'videos', 'audios')):
            params.pop('references')
        plan.append({'shot': item['id'], 'memory': used, 'params': params})
        low, high = 100.0 * index / len(items), 100.0 * (index + 1) / len(items)
        result = generation.run(context, params, stage=stage.sub(low, high * 0.97 + low * 0.03),
                                output_name=f'{index + 1:02d}_{item["id"]}')
        result['memory'] = used
        stored = store.memorize(result['video'], shot, settings, cancelled)
        result['memorized'] = len(stored)
        steps[item['id']] = result
        previous = result
    context.path('outputs/scene_plan.json').write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding='utf-8')
    videos = [steps[i['id']]['video'] for i in items]
    if sequence.get('concat', True) and len(videos) > 1:
        film = context.path('outputs/film.mp4')
        media.concat(videos, film, sequence.get('transition', 'cut'), float(sequence.get('crossfade', 0.5)), cancelled)
        last = context.path('outputs/film_last_frame.png')
        media.extract_frame(film, last, frame=-1, cancelled=cancelled)
        steps['film'] = {'video': str(film), 'duration': media.probe(film)['duration'], 'lastFrame': str(last)}
        output = 'film'
    else:
        output = items[-1]['id']
    report = context.path('outputs/workflow_run.json')
    report.write_text(json.dumps({'output': output, 'steps': steps, 'memory': store.root.as_posix()}, indent=2,
                                 ensure_ascii=False), encoding='utf-8')
    final = steps[output]
    return {'video': final.get('video', ''), 'image': '', 'lastFrame': final.get('lastFrame', ''), 'output': output,
            'steps': steps, 'report': str(report)}
