"""Spatial memory: keep places and characters the same from one shot to the next.

H3 generates every shot on its own, so a street seen in shot 1 is invented again when the
camera comes back to it in shot 4. The blocking tells us, for every generated frame, where
the camera was and what it saw. After each shot, a few frames are stored with that
knowledge; before the next shot, the frames seen from the closest point of view (same set
pieces and locations on screen, similar camera position and direction) are given back to
H3 as reference pictures ("<Subject 2> is the cobbled street as already seen in
<Picture 2>"), and characters without a reference image get the best view of themselves
from earlier shots. When the camera returns to almost the same framing, the remembered
frame can also be the first frame.

The memory belongs to a project and a level, not to one export: it survives new exports and
new sessions as long as the actors keep their ids (the plugin writes actor GUIDs). A frame
can be pinned (always preferred), deleted, and a location's memory cleared after the set
changed. None of this guarantees perfect continuity; it makes it much more likely.
"""
import json
import math
import re
import time
import uuid
from pathlib import Path

from . import DATA, media

MODES = ('off', 'references', 'references_first_frame')
DEFAULTS = {'mode': 'references', 'max_refs': 3, 'threshold': 0.35, 'characters': True, 'interval': 1.0,
            'include_same_shot': False}
PLACE_ROLES = ('set', 'location', 'object')


def _safe(text):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(text or 'default')).strip('._')[:80] or 'default'


def _forward(rotation):
    pitch, yaw = math.radians(rotation[0]), math.radians(rotation[1])
    return [math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)]


def _nearest(samples, t):
    return min(samples, key=lambda s: abs(s.get('t', 0.0) - t)) if samples else None


def camera_at(shot, t):
    sample = _nearest(shot.get('cameraPath') or [], t)
    if not sample:
        return None
    return {'location': list(sample['location']), 'rotation': list(sample['rotation']), 'fov': sample.get('fov', 60)}


def visible_at(shot, t):
    """{actor id: screen coverage 0-1} and {actor id: (role, name)} at time t of a shot."""
    coverage, roles = {}, {}
    for actor in (shot.get('blocking') or {}).get('actors') or []:
        sample = _nearest(actor.get('samples') or [], t)
        # Locations are seen from inside: their 'visible' ratio is tiny while they fill the frame.
        if not sample or (actor.get('role') != 'location' and sample.get('visible', 0) <= 0.05):
            continue
        x0, y0, x1, y1 = sample['box']
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if area <= 0.002:
            continue
        coverage[actor['id']] = round(min(1.0, area), 4)
        roles[actor['id']] = (actor.get('role', 'object'), actor.get('name') or actor.get('description') or actor['id'])
    return coverage, roles


def pose_similarity(a, b):
    if not a or not b:
        return 0.0
    cos = sum(x * y for x, y in zip(_forward(a['rotation']), _forward(b['rotation'])))
    distance = math.dist(a['location'], b['location'])
    fov = abs((a.get('fov') or 60) - (b.get('fov') or 60))
    return max(0.0, cos) ** 2 * math.exp(-distance / 800.0) * math.exp(-fov / 40.0)


def content_similarity(a, b):
    """Weighted Jaccard of the places on screen (characters move, so they do not count)."""
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    top = sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    bottom = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    return top / bottom if bottom else 0.0


class Memory:
    def __init__(self, project, level):
        self.root = DATA / 'spatial_memory' / _safe(project) / _safe(level)
        self.index_path = self.root / 'index.json'
        try:
            self.entries = json.loads(self.index_path.read_text(encoding='utf-8')).get('entries', [])
        except (OSError, ValueError):
            self.entries = []

    @classmethod
    def for_scene(cls, scene):
        return cls(scene.get('project') or 'project', scene.get('level') or 'level')

    def save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.index_path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'schema': 'cytools.minimax_h3.memory/1', 'entries': self.entries}, indent=1),
                             encoding='utf-8')
        temporary.replace(self.index_path)

    # ------------------------------------------------------------------ writing
    def memorize(self, video, shot, settings=None, cancelled=lambda: False):
        """Store frames of a generated shot, and the best views of its characters."""
        settings = {**DEFAULTS, **(settings or {})}
        duration = float(shot.get('duration') or media.probe(video)['duration'] or 0)
        interval = max(0.25, float(settings['interval']))
        times = [round(t * interval, 3) for t in range(int(duration / interval) + 1) if t * interval < duration - 0.05]
        folder = self.root / 'frames'
        folder.mkdir(parents=True, exist_ok=True)
        added, best_views = [], {}
        stamp = time.strftime('%Y-%m-%dT%H:%M:%S')
        for t in times:
            image = folder / f'{uuid.uuid4().hex}.png'
            media.extract_frame(video, image, time_seconds=t, cancelled=cancelled)
            coverage, roles = visible_at(shot, t)
            places = {k: v for k, v in coverage.items() if roles[k][0] in PLACE_ROLES}
            entry = {'id': image.stem, 'kind': 'frame', 'file': str(image.relative_to(self.root)), 'shot': shot['id'],
                     't': t, 'camera': camera_at(shot, t), 'places': places,
                     'names': {k: roles[k][1] for k in places}, 'pinned': False, 'createdAt': stamp}
            self.entries.append(entry)
            added.append(entry)
            if settings['characters']:
                for actor in (shot.get('blocking') or {}).get('actors') or []:
                    if actor.get('role') != 'character':
                        continue
                    sample = _nearest(actor.get('samples') or [], t)
                    if not sample or sample.get('visible', 0) < 0.8:
                        continue
                    height = sample['box'][3] - sample['box'][1]
                    facing = abs(((sample.get('facing') or 0) + 180) % 360 - 180)
                    quality = height * max(0.0, 1 - facing / 120)
                    if height > 0.2 and quality > best_views.get(actor['id'], (0, None))[0]:
                        best_views[actor['id']] = (quality, t, sample['box'], actor, image)
        for actor_id, (quality, t, box, actor, frame) in best_views.items():
            crop = folder / f'{uuid.uuid4().hex}.png'
            self._crop(frame, box, crop)
            entry = {'id': crop.stem, 'kind': 'character', 'file': str(crop.relative_to(self.root)), 'shot': shot['id'],
                     't': t, 'actor': actor_id, 'name': actor.get('name') or actor_id,
                     'description': actor.get('description', ''), 'quality': round(quality, 4), 'pinned': False,
                     'createdAt': stamp}
            self.entries.append(entry)
            added.append(entry)
        self.save()
        return added

    @staticmethod
    def _crop(frame, box, target):
        from PIL import Image
        with Image.open(frame) as image:
            w, h = image.size
            x0, y0, x1, y1 = box
            pad_x, pad_y = (x1 - x0) * 0.15, (y1 - y0) * 0.08
            area = (max(0, int((x0 - pad_x) * w)), max(0, int((y0 - pad_y) * h)),
                    min(w, int((x1 + pad_x) * w)), min(h, int((y1 + pad_y) * h)))
            image.crop(area).save(target)

    # ------------------------------------------------------------------ reading
    def path(self, entry):
        return Path(entry['absolute']) if entry.get('absolute') else self.root / entry['file']

    def recall(self, shot, settings=None, subjects_with_images=()):
        """References for a shot: {'places': [...], 'characters': [...], 'first_frame': entry or None}."""
        settings = {**DEFAULTS, **(settings or {})}
        if settings['mode'] == 'off':
            return {'places': [], 'characters': [], 'first_frame': None}
        duration = float(shot.get('duration') or 5)
        moments = sorted({0.0, round(duration / 2, 3), round(max(0.0, duration - 0.1), 3)})
        views = [(t, camera_at(shot, t), visible_at(shot, t)) for t in moments]
        scored = []
        for entry in self.entries:
            if entry['kind'] != 'frame' or not self.path(entry).is_file():
                continue
            if entry['shot'] == shot['id'] and not settings['include_same_shot']:
                continue
            best = 0.0
            for t, camera, (coverage, roles) in views:
                places = {k: v for k, v in coverage.items() if roles[k][0] in PLACE_ROLES}
                score = 0.6 * content_similarity(places, entry['places']) + 0.4 * pose_similarity(camera, entry['camera'])
                best = max(best, score)
            if entry.get('pinned'):
                best += 0.25
            if best >= settings['threshold']:
                scored.append((best, entry))
        scored.sort(key=lambda item: -item[0])
        chosen = []
        for score, entry in scored:
            if len(chosen) >= int(settings['max_refs']):
                break
            if any(c['shot'] == entry['shot'] and abs(c['t'] - entry['t']) < 1.5 for c in chosen):
                continue
            chosen.append(dict(entry, score=round(score, 3)))
        first = None
        if settings['mode'] == 'references_first_frame' and not shot.get('firstFrame'):
            start = camera_at(shot, 0.0)
            candidates = [e for e in self.entries if e['kind'] == 'frame' and self.path(e).is_file()
                          and (e['shot'] != shot['id'] or settings['include_same_shot'])]
            if start and candidates:
                closest = max(candidates, key=lambda e: pose_similarity(start, e['camera']))
                if pose_similarity(start, closest['camera']) > 0.85:
                    first = closest
        characters = []
        if settings['characters']:
            on_screen = set()
            for _, _, (coverage, roles) in views:
                on_screen |= {k for k in coverage if roles[k][0] == 'character'}
            for actor in (shot.get('blocking') or {}).get('actors') or []:
                if actor.get('role') != 'character' or actor.get('subject') in subjects_with_images:
                    continue
                if actor['id'] not in on_screen:
                    continue
                views_of = [e for e in self.entries if e['kind'] == 'character' and e['actor'] == actor['id']
                            and self.path(e).is_file() and (e['shot'] != shot['id'] or settings['include_same_shot'])]
                if views_of:
                    characters.append(max(views_of, key=lambda e: (e.get('pinned', False), e['quality'])))
        return {'places': chosen, 'characters': characters, 'first_frame': first}

    # ------------------------------------------------------------------ user references of locations
    @staticmethod
    def location_references(scene, shot, base):
        """The user's own images of the locations this shot sees (H3 Location volumes)."""
        seen = set()
        for t in (0.0, float(shot.get('duration') or 5) / 2, max(0.0, float(shot.get('duration') or 5) - 0.1)):
            coverage, roles = visible_at(shot, t)
            seen |= {k for k, v in coverage.items() if roles[k][0] == 'location' and v > 0.05}
        refs = []
        for location in scene.get('locations') or []:
            if location.get('id') not in seen:
                continue
            for image in location.get('images') or []:
                path = Path(image) if Path(image).is_absolute() else Path(base) / image
                if path.is_file():
                    refs.append({'id': 'location:' + location['id'], 'kind': 'frame', 'absolute': str(path),
                                 'shot': '', 't': 0.0, 'places': {location['id']: 1.0},
                                 'names': {location['id']: location.get('name') or 'the place'}, 'score': None})
        return refs

    # ------------------------------------------------------------------ management
    def pin(self, entry_id, pinned=True):
        for entry in self.entries:
            if entry['id'] == entry_id:
                entry['pinned'] = bool(pinned)
        self.save()

    def delete(self, entry_id):
        kept = []
        for entry in self.entries:
            if entry['id'] == entry_id:
                self.path(entry).unlink(missing_ok=True)
            else:
                kept.append(entry)
        self.entries = kept
        self.save()

    def clear(self, place_id=''):
        """Forget everything, or only the frames that show one location or set piece."""
        kept = []
        for entry in self.entries:
            if not place_id or place_id in entry.get('places', {}) or entry.get('actor') == place_id:
                self.path(entry).unlink(missing_ok=True)
            else:
                kept.append(entry)
        self.entries = kept
        self.save()

    def summary(self):
        return {'root': str(self.root), 'frames': sum(1 for e in self.entries if e['kind'] == 'frame'),
                'characters': sum(1 for e in self.entries if e['kind'] == 'character'),
                'pinned': sum(1 for e in self.entries if e.get('pinned')), 'entries': self.entries}


# ------------------------------------------------------------------ prompt integration

def _sections(text):
    """Split an H3 prompt into (anchor lines, {section: body})."""
    names = ('subject_definitions', 'summary', 'retention_analysis', 'detailed_description',
             'integrated_multimodal_description', 'overall_soundscape', 'non_diegetic_music')
    pattern = re.compile(r'(?m)^(' + '|'.join(names) + r'):\s*')
    parts = pattern.split(text)
    anchors = parts[0].strip()
    sections = {}
    for index in range(1, len(parts) - 1, 2):
        sections[parts[index]] = parts[index + 1].strip()
    return anchors, sections


def apply(prompt, recalled, first_picture):
    """Rewrite a prompt so that remembered pictures are named, in H3's reference layout.

    `first_picture` is the <Picture N> number the first remembered image will get (after the
    shot's own reference images). Returns the new prompt and the ordered list of image files."""
    refs = [(e, 'place') for e in recalled['places']] + [(e, 'character') for e in recalled['characters']]
    if not refs:
        return prompt, []
    anchors, sections = _sections(prompt)
    definitions = [sections['subject_definitions']] if sections.get('subject_definitions') else []
    retention = [sections['retention_analysis']] if sections.get('retention_analysis') else []
    subject_number = len(re.findall(r'<Subject \d+> is ', sections.get('subject_definitions', ''))) + 1
    description = sections.get('detailed_description') or sections.get('integrated_multimodal_description', '')
    files = []
    for offset, (entry, kind) in enumerate(refs):
        picture = first_picture + offset
        label = f'<Subject {subject_number}>'
        files.append(entry)
        if kind == 'place':
            names = sorted(entry.get('names', {}).items(), key=lambda item: -entry['places'].get(item[0], 0))
            what = ', '.join(name for _, name in names[:3]) or 'the place'
            definitions.append(f'{label} is {what}, as already seen in <Picture {picture}>; its layout, materials, '
                               'colours and lighting stay the same.')
            retention.append(f'{label} (appears in [Shot 1]): fully_preserved - same place, same materials and light.')
        else:
            definitions.append(f'{label} is {entry["name"]}, whose appearance comes from <Picture {picture}>.')
            retention.append(f'{label} (appears in [Shot 1]): fully_preserved - identity, clothing and proportions.')
            if entry['name'] and entry['name'] in description:
                description = description.replace(entry['name'], label, 1)
        subject_number += 1
    summary = sections.get('summary') or re.split(r'(?<=\.)\s', description.replace('[Shot 1] ', ''), 1)[0]
    text = ('subject_definitions:\n' + '\n'.join(definitions) + '\n\nsummary:\n' + summary +
            '\n\nretention_analysis:\n' + '\n'.join(retention) + '\n\ndetailed_description:\n' + description +
            '\n\noverall_soundscape:\n' + (sections.get('overall_soundscape') or 'N/A') +
            '\n\nnon_diegetic_music:\n' + (sections.get('non_diegetic_music') or 'N/A'))
    return text, files
