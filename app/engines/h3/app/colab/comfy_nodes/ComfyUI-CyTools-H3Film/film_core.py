"""Segment bookkeeping for the film sampler, kept free of ComfyUI imports so it can be tested.

A film run lives in `<output>/H3_film/<film name>/<run id>/`. Every finished segment leaves
four files there: the lossless video (`segment_NNN.nut`), its audio (`segment_NNN.wav`),
the sampled latent (`segment_NNN.latent.pt`, needed to continue the next segment) and, when
the next segment starts on a single frame, that frame (`segment_NNN.last.pt`).

Each segment gets a fingerprint covering everything its pixels depend on: its own plan,
prompt, reference files (by content), overlap and seed, the next segment's overlap (it
decides where this segment's audio is cut), the sampling settings and the engine graph
(model files, LoRA, scheduler...), chained with the fingerprint of the previous segment
because continuity makes a segment depend on all the ones before it. A new run reuses the
longest prefix of finished segments whose fingerprints match an earlier run of the same
film: an interrupted run resumes where it stopped, and editing segment 5 regenerates
segments 5 onwards only.
"""
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

MANIFEST = 'manifest.json'
SEGMENT_FILES = ('nut', 'wav', 'latent.pt', 'last.pt')


def canonical(value):
    """JSON text that is identical for equal data, whatever the key order."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)


def digest(*parts):
    h = hashlib.sha256()
    for part in parts:
        h.update(part if isinstance(part, bytes) else str(part).encode('utf-8'))
        h.update(b'\0')
    return h.hexdigest()


def file_digest(path, cache={}):
    """Content hash of a reference file (cached on path, size and modification time)."""
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in cache:
        h = hashlib.sha256()
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(1 << 20), b''):
                h.update(block)
        cache[key] = h.hexdigest()
    return cache[key]


def parse_segment_seeds(text, count):
    """'3:1234, 5:99' -> {2: 1234, 4: 99} (0-based). Segment numbers start at 1."""
    seeds = {}
    for part in re.split(r'[,;\s]+', (text or '').strip()):
        if not part:
            continue
        match = re.fullmatch(r'(\d+)\s*[:=]\s*(\d+)', part)
        if not match:
            raise ValueError(f'Segment seeds: {part!r} is not "segment:seed" (e.g. "3:1234, 5:99").')
        number, seed = int(match.group(1)), int(match.group(2))
        if not 1 <= number <= count:
            raise ValueError(f'Segment seeds: there is no segment {number} (the film has {count}).')
        if seed > 0xFFFFFFFFFFFFFFFF:
            raise ValueError(f'Segment seeds: {seed} is too large.')
        seeds[number - 1] = seed
    return seeds


def segment_fingerprints(segment_parts, overlaps, seeds, shared):
    """Chained fingerprints. `segment_parts[i]` is any JSON-able description of segment i
    (plan, prompt, reference digests); `shared` covers settings common to all segments."""
    fingerprints, previous = [], ''
    base = digest(canonical(shared))
    for index, part in enumerate(segment_parts):
        next_overlap = overlaps[index + 1] if index + 1 < len(overlaps) else None
        own = canonical({'segment': part, 'overlap': overlaps[index], 'nextOverlap': next_overlap,
                         'seed': seeds[index]})
        previous = digest(base, previous, own)
        fingerprints.append(previous)
    return fingerprints


# ---------------------------------------------------------------------------- runs
def new_run(root, film_name):
    film = Path(root) / 'H3_film' / safe_name(film_name)
    run = film / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
    run.mkdir(parents=True)
    return run


def safe_name(value):
    name = re.sub(r'[^\w.\-]+', '_', str(value or 'film'), flags=re.UNICODE).strip('._')
    return (name or 'film')[:80]


def read_manifest(run):
    try:
        return json.loads((Path(run) / MANIFEST).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def write_manifest(run, manifest):
    temp = Path(run) / (MANIFEST + '.tmp')
    temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(Path(run) / MANIFEST)


def segment_path(run, index, kind):
    return Path(run) / f'segment_{index + 1:03d}.{kind}'


def finished_segments(run, manifest):
    """Segments of a run whose files are all present, in order, stopping at the first gap."""
    done = []
    for index, entry in enumerate(manifest.get('segments') or []):
        if entry.get('index') != index or not entry.get('fingerprint'):
            break
        needed = ['nut', 'wav', 'latent.pt'] + (['last.pt'] if entry.get('lastFrame') else [])
        if not all(segment_path(run, index, kind).is_file() for kind in needed):
            break
        done.append(entry)
    return done


def find_reusable(film_dir, fingerprints, exclude=None):
    """(run folder, number of leading segments reusable) for the best earlier run."""
    best, best_count = None, 0
    film_dir = Path(film_dir)
    if not film_dir.is_dir():
        return None, 0
    for run in sorted((p for p in film_dir.iterdir() if p.is_dir()), reverse=True):
        if exclude is not None and run.resolve() == Path(exclude).resolve():
            continue
        manifest = read_manifest(run)
        if not manifest:
            continue
        count = 0
        for entry, expected in zip(finished_segments(run, manifest), fingerprints):
            if entry['fingerprint'] != expected:
                break
            count += 1
        if count > best_count:
            best, best_count = run, count
    return best, best_count


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def adopt_segments(source_run, target_run, count):
    """Bring the first `count` finished segments of an earlier run into the new run."""
    manifest = read_manifest(source_run)
    entries = finished_segments(source_run, manifest)[:count]
    for index, entry in enumerate(entries):
        for kind in SEGMENT_FILES:
            source = segment_path(source_run, index, kind)
            if source.is_file():
                link_or_copy(source, segment_path(target_run, index, kind))
    return [dict(entry, reusedFrom=Path(source_run).name) for entry in entries]


# ---------------------------------------------------------------------------- latents
def pack(value):
    """Latent dicts hold tensors, NestedTensors (video + audio streams) and small values.
    Convert them to plain containers so torch.load(weights_only=True) can read them back."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if getattr(value, 'is_nested', False) and hasattr(value, 'tensors'):
        return {'__nested__': [pack(t) for t in value.tensors]}
    if isinstance(value, dict):
        return {'__dict__': {str(k): pack(v) for k, v in value.items()}}
    if isinstance(value, (list, tuple)):
        return {'__list__': [pack(v) for v in value], 'tuple': isinstance(value, tuple)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f'cannot store a {type(value).__name__} in a segment latent')


def unpack(value, nested_type=None):
    if isinstance(value, dict):
        if '__nested__' in value:
            if nested_type is None:
                from comfy.nested_tensor import NestedTensor as nested_type
            return nested_type([unpack(t, nested_type) for t in value['__nested__']])
        if '__dict__' in value:
            return {k: unpack(v, nested_type) for k, v in value['__dict__'].items()}
        if '__list__' in value:
            items = [unpack(v, nested_type) for v in value['__list__']]
            return tuple(items) if value.get('tuple') else items
    return value


def save_latent(path, latent):
    import torch
    temp = Path(str(path) + '.tmp')
    torch.save(pack(latent), temp)
    temp.replace(path)


def load_latent(path, nested_type=None):
    import torch
    return unpack(torch.load(path, map_location='cpu', weights_only=True), nested_type)
