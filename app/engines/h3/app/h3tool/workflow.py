"""Workflows: several generations and media steps run as one job of the Tool.

A workflow is a JSON document (schema `cytools.minimax_h3.workflow/1`):

    {
      "schema": "cytools.minimax_h3.workflow/1",
      "name": "Two chained shots",
      "inputs":   {"subject": {"type": "string", "default": "a red fox"}},
      "defaults": {"duration": 8, "aspect": "16:9", "seed_policy": "increment", "seed": 42},
      "steps": [
        {"id": "a", "type": "generate", "params": {"prompt": "${inputs.subject} runs through snow"}},
        {"id": "b", "type": "generate", "params": {"prompt": "...", "first_frame": "${steps.a.lastFrame}"}},
        {"id": "film", "type": "concat", "params": {"videos": ["${steps.a.video}", "${steps.b.video}"],
                                                   "transition": "crossfade", "crossfade": 0.5}}
      ],
      "output": "film"
    }

A concat step joins with one `transition` ('cut'|'crossfade', `crossfade` seconds), or with
`transitions`: one {"type": "cut"|"crossfade"|"fade to black"|"fade from black", "duration": s}
per seam (CyTools Storyboard writes those).

Step types: generate, extract_frame, concat, trim, conform, repeat (expands a template N
times with ${index}), sequence (a list of shots, optionally chained by their last frame,
then concatenated - the way past the 15 s limit of one H3 generation). A value that is
exactly "${...}" keeps its type; inside a longer string it is interpolated. Relative file
paths are resolved from the workflow file's folder. The same runner serves the desktop
application, the CLI, MCP clients and the Unreal plugin.
"""
import copy
import json
import random
import re
from pathlib import Path

from cytools_core import CyToolError

from . import APP, DATA, generation, media

SCHEMA = 'cytools.minimax_h3.workflow/1'
STEP_TYPES = ('generate', 'extract_frame', 'concat', 'trim', 'conform', 'repeat', 'sequence')
REFERENCE = re.compile(r'\$\{([^}]+)\}')
ID = re.compile(r'^[A-Za-z][A-Za-z0-9_-]{0,63}$')
FILE_FIELDS = ('first_frame', 'last_frame')
MAX_STEPS = 200
SEAMS = ('cut', 'crossfade', 'fade to black', 'fade from black')
WORKFLOWS = DATA / 'workflows'           # the user's own workflows (kept across updates)
EXAMPLES = APP / 'workflows'             # shipped with the application


class WorkflowError(ValueError):
    pass


# ------------------------------------------------------------------ loading

def load(source):
    """A path to a JSON file, or an already parsed object. Returns (document, base folder)."""
    if isinstance(source, dict):
        return copy.deepcopy(source), DATA / 'inputs'
    path = Path(source)
    if not path.is_absolute() and not path.is_file():
        for folder in (WORKFLOWS, EXAMPLES):
            for candidate in (folder / path, (folder / path).with_suffix('.json')):
                if candidate.is_file():
                    path = candidate
                    break
            else:
                continue
            break
    try:
        return json.loads(path.read_text(encoding='utf-8-sig')), path.parent
    except OSError as exc:
        raise WorkflowError(f'Cannot read workflow {path}: {exc}') from None
    except ValueError as exc:
        raise WorkflowError(f'{path.name} is not valid JSON: {exc}') from None


def library():
    """Workflows shipped with the Tool and saved by the user."""
    items = []
    for path in [*sorted(WORKFLOWS.glob('*.json')), *sorted(EXAMPLES.glob('*.json'))]:
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            items.append({'path': str(path), 'name': data.get('name', path.stem), 'example': path.parent == EXAMPLES,
                          'description': data.get('description', ''), 'steps': len(data.get('steps', []))})
        except (OSError, ValueError):
            items.append({'path': str(path), 'name': path.stem, 'description': 'Unreadable JSON', 'steps': 0})
    return items


def save(document, path):
    errors = validate(document)
    if errors:
        raise WorkflowError('; '.join(errors))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding='utf-8')
    return path


# ------------------------------------------------------------------ expansion

def _substitute_index(value, index):
    if isinstance(value, str):
        if value == '${index}':
            return index
        return value.replace('${index}', str(index)).replace('${index1}', str(index + 1))
    if isinstance(value, list):
        return [_substitute_index(v, index) for v in value]
    if isinstance(value, dict):
        return {k: _substitute_index(v, index) for k, v in value.items()}
    return value


def expand(document):
    """Flatten repeat/sequence steps into plain steps, keeping their order."""
    steps = []
    for step in document.get('steps') or []:
        kind = step.get('type')
        if kind == 'repeat':
            count = int(step.get('count', 1))
            if not 1 <= count <= 100:
                raise WorkflowError(f'{step.get("id")}: repeat count must be 1..100.')
            template = step.get('step') or {}
            for index in range(count):
                item = _substitute_index(copy.deepcopy(template), index)
                item['id'] = item.get('id') or f'{step["id"]}_{index + 1}'
                steps.append(item)
        elif kind == 'sequence':
            steps.extend(_sequence_steps(step))
        else:
            steps.append(copy.deepcopy(step))
    return steps


def _sequence_steps(step):
    base = step['id']
    shots = step.get('shots') or []
    if not shots:
        raise WorkflowError(f'{base}: a sequence needs at least one shot.')
    chain = step.get('chain', 'last_frame')
    produced, ids = [], []
    for index, shot in enumerate(shots):
        shot = copy.deepcopy(shot)
        shot_id = shot.pop('id', None) or f'{base}_shot{index + 1}'
        params = shot.pop('params', shot)
        if chain == 'last_frame' and index > 0 and not params.get('first_frame') and not params.get('control'):
            params['first_frame'] = '${steps.' + ids[-1] + '.lastFrame}'
        produced.append({'id': shot_id, 'type': 'generate', 'params': params})
        ids.append(shot_id)
    if step.get('concat', True) and len(ids) > 1:
        produced.append({'id': base, 'type': 'concat', 'params': {
            'videos': ['${steps.' + i + '.video}' for i in ids],
            'transition': step.get('transition', 'cut'), 'crossfade': step.get('crossfade', 0.5)}})
    return produced


# ------------------------------------------------------------------ validation

def validate(document, inputs=None):
    errors = []
    if not isinstance(document, dict):
        return ['A workflow must be a JSON object.']
    if document.get('schema', SCHEMA) != SCHEMA:
        errors.append(f'Unsupported schema {document.get("schema")!r}; expected {SCHEMA}.')
    try:
        steps = expand(document)
    except (WorkflowError, KeyError, TypeError, ValueError) as exc:
        return errors + [str(exc)]
    if not steps:
        errors.append('The workflow has no steps.')
    if len(steps) > MAX_STEPS:
        errors.append(f'At most {MAX_STEPS} steps after expansion.')
    seen = set()
    declared_inputs = set((document.get('inputs') or {}).keys())
    for step in steps:
        step_id = step.get('id', '')
        if not ID.match(str(step_id)):
            errors.append(f'Invalid step id {step_id!r} (letters, digits, - and _).')
        if step_id in seen:
            errors.append(f'Duplicate step id {step_id!r}.')
        if step.get('type') not in STEP_TYPES[:5]:
            errors.append(f'{step_id}: unknown step type {step.get("type")!r}.')
        seams = (step.get('params') or {}).get('transitions') if step.get('type') == 'concat' else None
        if seams is not None:
            videos = (step.get('params') or {}).get('videos') or []
            if not isinstance(seams, list) or len(seams) != max(0, len(videos) - 1):
                errors.append(f'{step_id}: transitions needs one entry per seam ({max(0, len(videos) - 1)}).')
            else:
                for seam in seams:
                    kind = seam.get('type') if isinstance(seam, dict) else seam
                    if kind not in SEAMS:
                        errors.append(f'{step_id}: unknown transition {kind!r} ({", ".join(SEAMS)}).')
        for reference in REFERENCE.findall(json.dumps(step.get('params', {}))):
            head = reference.split('.')
            if head[0] == 'steps':
                if len(head) < 3 or head[1] not in seen:
                    errors.append(f'{step_id}: ${{{reference}}} refers to a step that does not run before it.')
            elif head[0] == 'inputs':
                if len(head) < 2 or head[1] not in declared_inputs:
                    errors.append(f'{step_id}: ${{{reference}}} is not a declared input.')
            elif head[0] not in ('workflow', 'index', 'index1'):
                errors.append(f'{step_id}: unknown reference ${{{reference}}}.')
        seen.add(step_id)
    output = document.get('output')
    if output and output not in seen:
        errors.append(f'output {output!r} is not a step id.')
    for name, spec_ in (document.get('inputs') or {}).items():
        if spec_.get('required') and (inputs or {}).get(name) in (None, '') and spec_.get('default') in (None, ''):
            errors.append(f'Input {name!r} is required.')
    return errors


# ------------------------------------------------------------------ running

def _lookup(expression, scope):
    value = scope
    for part in expression.split('.'):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise WorkflowError(f'${{{expression}}} is not available (the step did not produce {part!r}).')
    return value


def resolve(value, scope):
    if isinstance(value, str):
        whole = REFERENCE.fullmatch(value)
        if whole:
            return _lookup(whole.group(1), scope)
        return REFERENCE.sub(lambda m: str(_lookup(m.group(1), scope)), value)
    if isinstance(value, list):
        return [resolve(v, scope) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, scope) for k, v in value.items()}
    return value


def _absolute(value, base):
    if not value or not isinstance(value, str) or '${' in value:
        return value
    path = Path(value)
    return str(path if path.is_absolute() else (base / path).resolve())


def _resolve_files(params, base):
    """Relative file paths inside a workflow are relative to the workflow file."""
    for key in FILE_FIELDS:
        params[key] = _absolute(params.get(key), base)
    for guide in params.get('guides') or []:
        guide['file'] = _absolute(guide.get('file'), base)
    refs = params.get('references') or {}
    refs['images'] = [_absolute(x, base) for x in refs.get('images') or []]
    for video in refs.get('videos') or []:
        if isinstance(video, dict):
            video['file'] = _absolute(video.get('file'), base)
    refs['videos'] = [_absolute(v, base) if isinstance(v, str) else v for v in refs.get('videos') or []]
    refs['audios'] = [_absolute(x, base) for x in refs.get('audios') or []]
    if params.get('references') is not None:
        params['references'] = refs
    control = params.get('control') or None
    if control:
        for key in ('video', 'mask', 'source_video'):
            control[key] = _absolute(control.get(key), base)
    return params


def run(context, parameters):
    document, base = load(parameters['workflow'])
    inputs = dict(parameters.get('inputs') or {})
    errors = validate(document, inputs)
    if errors:
        raise CyToolError('InvalidParameters', 'Workflow is invalid: ' + '; '.join(errors))
    for name, spec_ in (document.get('inputs') or {}).items():
        if name not in inputs:
            inputs[name] = spec_.get('default')
        if spec_.get('type') == 'file' and inputs.get(name):
            inputs[name] = _absolute(inputs[name], base)
    steps = expand(document)
    defaults = dict(document.get('defaults') or {})
    seed_policy = defaults.pop('seed_policy', 'fixed')
    next_seed = defaults.get('seed', random.randrange(2 ** 31)) if seed_policy != 'random' else None
    connection_name = parameters.get('connection', '')
    scope = {'inputs': inputs, 'steps': {}, 'workflow': {'name': document.get('name', ''), 'dir': str(base)}}
    weights = [10 if s['type'] == 'generate' else 1 for s in steps]
    total = sum(weights)
    position = 0
    stage = generation.Stage(context)
    cancelled = context.cancellation.event.is_set
    for index, step in enumerate(steps):
        context.cancellation.check()
        low = 100.0 * position / total
        high = 100.0 * (position + weights[index]) / total
        sub = stage.sub(low, high)
        sub.report(0.0, f'Step {index + 1}/{len(steps)}: {step["id"]}')
        params = resolve(copy.deepcopy(step.get('params') or {}), scope)
        kind = step['type']
        context.log(f'Workflow step {step["id"]} ({kind}) started.')
        if kind == 'generate':
            merged = {**{k: v for k, v in defaults.items() if k != 'seed'}, **params}
            if 'seed' not in params or params['seed'] in (None, ''):
                if seed_policy == 'random':
                    merged['seed'] = random.randrange(2 ** 31)
                else:
                    merged['seed'] = next_seed
                    if seed_policy == 'increment':
                        next_seed += 1
            merged.setdefault('connection', connection_name)
            merged = _resolve_files(merged, base)
            result = generation.run(context, merged, stage=sub, output_name=f'{index + 1:02d}_{step["id"]}')
        elif kind == 'extract_frame':
            target = context.path(f'outputs/{index + 1:02d}_{step["id"]}.png')
            frame = params.get('frame')
            media.extract_frame(_absolute(params['video'], base), target, time_seconds=params.get('time'),
                                frame=None if frame is None else int(frame), cancelled=cancelled)
            result = {'image': str(target)}
        elif kind == 'concat':
            target = context.path(f'outputs/{index + 1:02d}_{step["id"]}.mp4')
            media.concat([_absolute(v, base) for v in params['videos']], target, params.get('transition', 'cut'),
                         float(params.get('crossfade', 0.5)), cancelled=cancelled,
                         transitions=params.get('transitions'))
            info = media.probe(target)
            result = {'video': str(target), 'duration': info['duration'], 'width': info['width'],
                      'height': info['height']}
            last = context.path(f'outputs/{index + 1:02d}_{step["id"]}_last_frame.png')
            media.extract_frame(target, last, frame=-1, cancelled=cancelled)
            result['lastFrame'] = str(last)
        elif kind == 'trim':
            target = context.path(f'outputs/{index + 1:02d}_{step["id"]}.mp4')
            start, end = float(params.get('start', 0.0)), params.get('end')
            arguments = ['-ss', f'{start:.3f}', '-i', _absolute(params['video'], base)]
            if end is not None:
                arguments += ['-t', f'{float(end) - start:.3f}']
            media.run([*arguments, '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', target],
                      cancelled)
            result = {'video': str(target)}
        else:  # conform
            target = context.path(f'outputs/{index + 1:02d}_{step["id"]}.mp4')
            media.conform_video(_absolute(params['video'], base), target, float(params.get('max_seconds', 15.0)),
                                cancelled=cancelled)
            result = {'video': str(target)}
        scope['steps'][step['id']] = result
        position += weights[index]
        sub.report(1.0, f'Step {index + 1}/{len(steps)} done: {step["id"]}')
    output_id = document.get('output') or steps[-1]['id']
    final = scope['steps'][output_id]
    report = {'workflow': document.get('name', ''), 'output': output_id, 'steps': scope['steps'], 'inputs': inputs}
    record = context.path('outputs/workflow_run.json')
    record.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return {'video': final.get('video', ''), 'image': final.get('image', ''), 'lastFrame': final.get('lastFrame', ''),
            'output': output_id, 'steps': scope['steps'], 'report': str(record)}
