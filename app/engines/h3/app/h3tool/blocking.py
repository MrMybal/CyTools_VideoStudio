"""Read a schematic Unreal blocking and write what it means, in words.

A blocking is made of placeholder shapes: a cube stands for a wall, a capsule for a person.
Their exact geometry is not the point, their *placement* is: where they are in the frame,
how far from the camera, where they go and when. The plugin samples, for every actor that
carries an H3 Blocking component and at 24 fps through the shot's camera:

    {"t": s, "box": [x0, y0, x1, y1] (0-1 of the frame, clipped), "visible": 0-1,
     "distance": cm from the camera, "facing": degrees (0 = towards the camera, 180 = away,
     +90 = profile facing screen right, -90 = screen left), "world": [x, y, z] cm}

and this module turns those samples into sentences: a layout (set pieces and where people
start) and a timeline of events (enters, walks towards / away / across, stops, turns,
leaves). The rules are deterministic, so the same blocking always gives the same text;
an LLM can rewrite that text afterwards (h3tool.llm), and the user can edit it.
"""
import math

THIRDS = ('on the left', 'in the centre', 'on the right')
MOVING_SCREEN = 0.04     # frame widths per second
MOVING_DEPTH = 40.0      # cm per second towards / away from the camera
RUNNING = 350.0          # cm per second in the world
TURN = 60.0              # degrees
MIN_SEGMENT = 0.35       # seconds; shorter wobbles are ignored


def _mid(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _third(x):
    return THIRDS[0] if x < 1 / 3 else THIRDS[2] if x > 2 / 3 else THIRDS[1]


def _depth(sample, role):
    """The real distance decides when the plugin measured it; the size on screen otherwise."""
    height = sample['box'][3] - sample['box'][1]
    distance = sample.get('distance') or 0
    near, far = (250, 1500) if role == 'character' else (400, 1200)
    if distance:
        band = 'near' if distance < near else 'far' if distance > far else 'mid'
    elif role == 'character':
        band = 'near' if height > 0.75 else 'far' if height < 0.2 else 'mid'
    else:
        band = 'near' if height > 0.85 else 'far' if height < 0.25 else 'mid'
    if band == 'near':
        return 'in the foreground, close to the camera' if role == 'character' else 'in the foreground'
    return 'in the background' if band == 'far' else 'in the middle ground'


def _facing(angle):
    if angle is None:
        return ''
    angle = (angle + 180) % 360 - 180
    if abs(angle) <= 45:
        return 'facing the camera'
    if abs(angle) >= 135:
        return 'with their back to the camera'
    return 'in profile, facing screen right' if angle > 0 else 'in profile, facing screen left'


def _time(seconds):
    return f'at about {seconds:.1f} s'


def _name(actor):
    # A set piece or a location is best named by what it is ("a weathered stone wall"), a
    # character or an object by its label ("Lea"), which the description then qualifies.
    if actor.get('role') in ('set', 'location') and (actor.get('description') or '').strip():
        return actor['description'].strip().rstrip('.')
    return (actor.get('name') or actor.get('description') or actor.get('id') or 'someone').strip()


def _seen(sample, role):
    """A location seen from inside projects its corners far off-screen: its 'visible' ratio is
    tiny while it fills the frame, so for locations the covered part of the frame counts."""
    if role == 'location':
        x0, y0, x1, y1 = sample['box']
        return max(0.0, x1 - x0) * max(0.0, y1 - y0) > 0.05
    return sample.get('visible', 0) > 0.15


def _placement(sample, role):
    x, _ = _mid(sample['box'])
    width = sample['box'][2] - sample['box'][0]
    if role != 'character' and width > 0.6:
        side = 'across the frame'
    elif role != 'character' and width > 0.3:
        side = {THIRDS[0]: 'over the left half of the frame', THIRDS[2]: 'over the right half of the frame'}.get(
            _third(x), 'across the centre of the frame')
    else:
        side = _third(x)
    return f'{side} {_depth(sample, role)}'


def _segments(samples):
    """Split a track into moving/still stretches from smoothed velocities."""
    if len(samples) < 2:
        return []
    states = []
    for a, b in zip(samples, samples[1:]):
        dt = max(b['t'] - a['t'], 1e-3)
        dx = (_mid(b['box'])[0] - _mid(a['box'])[0]) / dt
        dd = ((b.get('distance') or 0) - (a.get('distance') or 0)) / dt
        world = math.dist(a.get('world') or (0, 0, 0), b.get('world') or (0, 0, 0)) / dt
        moving = (abs(dx) > MOVING_SCREEN or abs(dd) > MOVING_DEPTH) and (a['visible'] > 0.15 or b['visible'] > 0.15)
        states.append((a['t'], b['t'], moving, dx, dd, world))
    segments = []
    for start, end, moving, dx, dd, world in states:
        if segments and segments[-1]['moving'] == moving:
            segment = segments[-1]
            segment['end'] = end
            segment['dx'] += dx * (end - start)
            segment['dd'] += dd * (end - start)
            segment['world'] = max(segment['world'], world)
        else:
            segments.append({'start': start, 'end': end, 'moving': moving, 'dx': dx * (end - start),
                             'dd': dd * (end - start), 'world': world})
    # Absorb stretches too short to be meaningful into their neighbours.
    merged = []
    for segment in segments:
        if merged and segment['end'] - segment['start'] < MIN_SEGMENT:
            merged[-1]['end'] = segment['end']
            merged[-1]['dx'] += segment['dx']
            merged[-1]['dd'] += segment['dd']
            continue
        if merged and merged[-1]['moving'] == segment['moving']:
            merged[-1]['end'] = segment['end']
            merged[-1]['dx'] += segment['dx']
            merged[-1]['dd'] += segment['dd']
            merged[-1]['world'] = max(merged[-1]['world'], segment['world'])
            continue
        merged.append(dict(segment))
    return merged


def _motion(segment, role):
    verb = ('runs' if segment['world'] > RUNNING else 'walks') if role == 'character' else 'moves'
    parts = []
    if abs(segment['dd']) > 60:
        parts.append('towards the camera' if segment['dd'] < 0 else 'away from the camera')
    if abs(segment['dx']) > 0.08:
        parts.append('across to the right of the frame' if segment['dx'] > 0 else 'across to the left of the frame')
    return f'{verb} ' + (' and '.join(parts) if parts else 'a few steps')


def _edge(sample):
    x0, _, x1, _ = sample['box']
    return 'left' if x0 <= 0.02 and x1 < 0.5 else 'right' if x1 >= 0.98 and x0 > 0.5 else ''


def describe_actor(actor):
    """(layout sentence or '', [(time, event sentence)]) for one blocking actor."""
    role = actor.get('role', 'object')
    samples = sorted(actor.get('samples') or [], key=lambda s: s['t'])
    name = _name(actor)
    if not samples:
        return '', []
    visible = [s for s in samples if _seen(s, role)]
    if not visible:
        return '', []
    first = samples[0]
    events = []
    if role == 'location':
        return f'The scene takes place in {name[0].lower() + name[1:]}.', []
    if role == 'set':
        return f'{name} {"stands" if role == "set" else "is"} {_placement(visible[0], role)}.', []
    if first.get('visible', 0) > 0.15:
        facing = _facing(first.get('facing')) if role == 'character' else ''
        layout = f'{name} is {_placement(first, role)}' + (f', {facing}' if facing else '') + '.'
    else:
        layout = ''
        entry = visible[0]
        side = _edge(entry) or _third(_mid(entry['box'])[0]).replace('in the ', '').replace('on the ', '')
        events.append((entry['t'], 0, f'{name} enters the frame from the {side}' if side in ('left', 'right')
                       else f'{name} comes into view {_placement(entry, role)}'))
    seen = visible[0]['t']
    for segment in _segments(samples):
        # Nothing is said about an actor before it can be seen.
        if segment['end'] <= seen:
            continue
        start = max(segment['start'], seen)
        if segment['moving']:
            events.append((start, 1, f'{name} {_motion(segment, role)}'))
        elif events and start > samples[0]['t']:
            at = min(samples, key=lambda s: abs(s['t'] - start))
            if at.get('visible', 0) > 0.15:
                events.append((start, 2, f'{name} stops {_placement(at, role)}'))
    if role == 'character':
        previous = visible[0].get('facing')
        for sample in visible[1:]:
            angle = sample.get('facing')
            if angle is None or previous is None:
                continue
            delta = abs((angle - previous + 180) % 360 - 180)
            if delta > TURN:
                events.append((sample['t'], 3, f'{name} turns, now {_facing(angle)}'))
                previous = angle
    # Animations played by Sequencer, described by the user's note (or the asset name).
    for animation in actor.get('animations') or []:
        description = (animation.get('description') or '').strip().rstrip('.')
        if not description:
            continue
        start, end = float(animation.get('start', 0.0)), float(animation.get('end', 0.0))
        text = f'{name} {description}'
        if end - start >= 1.0:
            text += f' until about {end:.1f} s'
        events.append((max(start, visible[0]['t']), 1.5, text))
    was_visible = samples[0].get('visible', 0) > 0.15
    for before, after in zip(samples, samples[1:]):
        now_visible = after.get('visible', 0) > 0.15
        if was_visible and not now_visible:
            side = _edge(before)
            events.append((after['t'], 4, f'{name} leaves the frame' + (f' on the {side}' if side else '')))
        was_visible = now_visible
    return layout, sorted(events)


def describe(blocking):
    """Layout and timeline text for a shot's blocking, most important actors first."""
    # The place first, then people, objects and set pieces, each group by importance.
    actors = sorted(blocking.get('actors') or [], key=lambda a: ({'location': 0, 'character': 1, 'object': 2,
                                                               'set': 3}.get(a.get('role'), 4),
                                                              -(a.get('importance') or 0)))
    layout, timeline = [], []
    introduced = set()
    for actor in actors:
        sentence, events = describe_actor(actor)
        name = _name(actor)
        description = (actor.get('description') or '').strip()
        intro = (f'{name} ({description})' if actor.get('role') in ('character', 'object') and description
                 and description.rstrip('.').lower() != name.lower() else name)
        if sentence:
            if actor.get('role') != 'set' and intro != name:
                sentence = sentence.replace(name, intro, 1)
            introduced.add(name)
            layout.append(sentence[0].upper() + sentence[1:])
        for seconds, order, text in events:
            if name not in introduced and intro != name:
                text = text.replace(name, intro, 1)
            introduced.add(name)
            timeline.append((seconds, order, name, text))
    timeline.sort(key=lambda item: (round(item[0], 1), item[1]))
    # Events of one actor at the same moment read as one sentence: "enters ... and walks ...".
    merged = []
    for seconds, order, name, text in timeline:
        if merged and merged[-1][2] == name and round(merged[-1][0], 1) == round(seconds, 1):
            rest = text[len(name):].lstrip() if text.startswith(name) else text
            merged[-1][3] = merged[-1][3] + ' and ' + rest
            continue
        merged.append([seconds, order, name, text])
    events = []
    for seconds, _, _, text in merged:
        sentence = text[0].upper() + text[1:] + '.'
        events.append(sentence if seconds < 0.2 else f'{_time(seconds)[0].upper()}{_time(seconds)[1:]}, {text}.')
    return {'layout': ' '.join(layout), 'events': ' '.join(events)}
