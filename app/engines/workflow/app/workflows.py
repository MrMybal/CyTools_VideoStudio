"""Workflow store under data/workflows/<id>/: original graph, analysis, converted prompt, metadata."""
import json
import shutil
import time
import zipfile
from pathlib import Path

from config import DATA, ROOT, read_json, write_json, workflows_dir, model_roots
import comfy_workflow as cw
import model_files
import node_packs


def unique_slug(base):
    root = workflows_dir(); root.mkdir(parents=True, exist_ok=True)
    candidate, index = base, 1
    while (root / candidate).exists():
        index += 1; candidate = f'{base}_{index}'
    return candidate


def list_workflows():
    result = []
    root = workflows_dir()
    if not root.is_dir(): return result
    for folder in sorted(root.iterdir()):
        meta = read_json(folder / 'meta.json', None)
        if not folder.is_dir() or not isinstance(meta, dict): continue
        analysis = read_json(folder / 'analysis.json', {}) or {}
        result.append({**meta, 'nodes': analysis.get('nodes', 0), 'nodePacks': len(analysis.get('nodePacks', [])), 'models': len(analysis.get('models', [])),
                       'inputs': len(analysis.get('inputs', [])), 'issues': analysis.get('issues', []), 'hasPrompt': (folder / 'prompt.json').is_file()})
    return result


def load_workflow(workflow_id):
    folder = workflows_dir() / str(workflow_id)
    if not folder.is_dir() or not (folder / 'meta.json').is_file(): raise KeyError(f'Unknown workflow "{workflow_id}"')
    graph = read_json(folder / 'workflow.json', None)
    if graph is None: raise ValueError('Workflow graph file is missing or invalid')
    return {'id': str(workflow_id), 'folder': folder, 'meta': read_json(folder / 'meta.json', {}), 'analysis': read_json(folder / 'analysis.json', {}) or {},
            'graph': graph, 'prompt': read_json(folder / 'prompt.json', None)}


def custom_nodes_dir(settings):
    if settings.get('backend') == 'embedded':
        from comfy_server import CUSTOM_NODES
        return CUSTOM_NODES
    value = str(settings.get('externalCustomNodesDir') or '').strip()
    return Path(value) if value else None


def engine_python(settings):
    if settings.get('backend') == 'embedded':
        from comfy_server import ENGINE_PYTHON
        return ENGINE_PYTHON
    value = str(settings.get('externalPython') or '').strip()
    return Path(value) if value else None


def pack_status(packs, settings, object_info=None, installed=None):
    folder = custom_nodes_dir(settings)
    if installed is None: installed = node_packs.installed_packs(folder) if folder else {}
    for pack in packs:
        record = node_packs.match_installed(pack, installed)
        present = bool(object_info) and all(c in object_info for c in pack.get('classes', []))
        if record:
            pack['status'] = 'installed'; pack['installed'] = {k: record.get(k, '') for k in ('dir', 'version', 'commit', 'url', 'enabled')}
            if object_info and pack.get('classes') and not present: pack['status'] = 'not-loaded'; pack['installed']['note'] = 'folder present but its nodes are not loaded by the server (import error or restart needed)'
            elif not record.get('enabled', True): pack['status'] = 'disabled'
        elif present: pack['status'] = 'installed'; pack['installed'] = {'dir': '', 'version': '', 'commit': '', 'url': '', 'enabled': True, 'detectedBy': 'server'}
        elif folder is None and not object_info: pack['status'] = 'unknown'
        else: pack['status'] = 'missing'
    return packs


def refresh(record, settings, *, object_info=None, catalog=None):
    analysis = record['analysis']
    pack_status(analysis.get('nodePacks', []), settings, object_info)
    model_files.annotate(analysis.get('models', []), settings, catalog)
    analysis['modelRoots'] = [str(r) for r in model_roots(settings)]
    analysis['missingNodePacks'] = [p['id'] for p in analysis.get('nodePacks', []) if p.get('status') == 'missing']
    analysis['missingModels'] = [m['name'] for m in analysis.get('models', []) if m.get('status') == 'missing']
    if object_info:
        active = analysis.get('activeClasses') or list(analysis.get('classes', {}))
        analysis['missingClasses'] = sorted(c for c in active if c not in object_info and c not in cw.VIRTUAL_NODES)
        # Server-dependent issues are recomputed from the live definitions; static ones are kept.
        analysis['issues'] = [i for i in analysis.get('issues', []) if 'not available on the server' not in i]
        owners = {c: p['id'] for p in analysis.get('nodePacks', []) for c in p.get('classes', [])}
        for name in analysis['missingClasses']:
            analysis['issues'].append(f'Node class "{name}" is not available on the server' + (f' (pack {owners[name]})' if name in owners else ' (unknown pack)'))
    write_json(record['folder'] / 'analysis.json', analysis)
    return analysis


def import_workflow(source, settings, *, name='', object_info=None, catalog=None, log=None):
    source = Path(source)
    if not source.is_file(): raise FileNotFoundError(f'Workflow file not found: {source}')
    if source.stat().st_size > 64 * 1024 ** 2: raise ValueError('Workflow file is larger than 64 MiB')
    document = cw.load(source)
    display = (name or source.stem).strip() or source.stem
    workflow_id = unique_slug(cw.slug(display))
    folder = workflows_dir() / workflow_id; folder.mkdir(parents=True)
    analysis = cw.analyze(document['graph'], object_info=object_info, class_index=(catalog or {}).get('classIndex'), model_index=(catalog or {}).get('modelIndex'))
    prompt, issues = (None, [])
    if document['format'] == 'api': prompt, issues = cw.to_api(document['graph'], object_info)
    elif object_info: prompt, issues = cw.to_api(document['graph'], object_info)
    for issue in issues:
        if issue not in analysis['issues']: analysis['issues'].append(issue)
    shutil.copyfile(source, folder / 'workflow.json')
    meta = {'id': workflow_id, 'name': display, 'source': str(source), 'format': document['format'], 'importedAt': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'operationId': 'wf_' + workflow_id, 'convertedWith': 'server' if object_info else ('none' if document['format'] == 'ui' else 'api')}
    write_json(folder / 'meta.json', meta)
    if prompt is not None: write_json(folder / 'prompt.json', prompt)
    record = {'id': workflow_id, 'folder': folder, 'meta': meta, 'analysis': analysis, 'graph': document['graph'], 'prompt': prompt}
    refresh(record, settings, object_info=object_info, catalog=catalog)
    if log: log(f'Imported workflow {display} as {workflow_id}: {analysis["nodes"]} nodes, {len(analysis["nodePacks"])} packs, {len(analysis["models"])} models, {len(analysis["inputs"])} inputs')
    return record


def remove_workflow(workflow_id):
    record = load_workflow(workflow_id)
    trash = workflows_dir() / '.trash'; trash.mkdir(parents=True, exist_ok=True)
    target = trash / (record['id'] + '-' + time.strftime('%Y%m%d-%H%M%S'))
    shutil.move(str(record['folder']), str(target))
    return {'workflowId': record['id'], 'movedTo': str(target)}


def export_bundle(workflow_id, destination, settings, *, include_models=False, make_zip=False, object_info=None, catalog=None, cancel=None, progress=None, log=None):
    """Write a self-describing folder: graph, API prompt, bundle.json with packs/models/engine pins."""
    record = load_workflow(workflow_id); analysis = refresh(record, settings, object_info=object_info, catalog=catalog)
    prompt = record['prompt']
    if prompt is None and object_info: prompt, _ = cw.to_api(record['graph'], object_info)
    destination = Path(destination) if destination else DATA / 'exports'
    folder = destination / (record['id'] + '.cyflow'); index = 1
    while folder.exists(): index += 1; folder = destination / f'{record["id"]}_{index}.cyflow'
    folder.mkdir(parents=True)
    shutil.copyfile(record['folder'] / 'workflow.json', folder / 'workflow.json')
    if prompt is not None: write_json(folder / 'workflow_api.json', prompt)
    installed = node_packs.installed_packs(custom_nodes_dir(settings)) if custom_nodes_dir(settings) else {}
    packs = []
    for pack in analysis.get('nodePacks', []):
        entry = {k: pack.get(k, '') for k in ('id', 'source', 'version', 'url', 'classes', 'status')}
        found = node_packs.match_installed(pack, installed)
        if found:
            entry['installedVersion'] = found.get('version', ''); entry['commit'] = found.get('commit', ''); entry['url'] = entry['url'] or found.get('url', '')
        packs.append(entry)
    models, copied = [], 0
    for position, model in enumerate(analysis.get('models', [])):
        entry = {k: model.get(k, '') for k in ('name', 'category', 'url', 'sha256', 'sizeBytes', 'status')}
        if model.get('path') and Path(model['path']).is_file():
            if progress: progress(10 + 80 * position / max(1, len(analysis['models'])), 'Hashing ' + model['name'])
            entry['sha256'] = entry['sha256'] or model_files.sha256_of(model['path'], cancel)
            entry['sizeBytes'] = Path(model['path']).stat().st_size
            if include_models:
                target = folder / 'models' / (model.get('category') or 'unknown') / model['name']
                target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(model['path'], target); copied += 1
        models.append(entry)
    engine = {}
    try:
        from comfy_server import engine_state
        state = engine_state(); engine = {'version': state.get('version', ''), 'commit': state.get('commit', ''), 'ref': state.get('ref', '')}
    except Exception: pass
    server_version = ''
    bundle = {'format': 'cytools-comfyflow-bundle', 'schemaVersion': 1, 'workflow': {'id': record['id'], 'name': record['meta'].get('name', ''), 'format': record['meta'].get('format', '')},
              'exportedAt': time.strftime('%Y-%m-%dT%H:%M:%S'), 'engine': engine, 'nodePacks': packs, 'models': models, 'inputs': analysis.get('inputs', []),
              'outputs': analysis.get('outputs', []), 'issues': analysis.get('issues', []), 'modelsIncluded': include_models}
    write_json(folder / 'bundle.json', bundle)
    result = {'folder': str(folder), 'nodePacks': len(packs), 'models': len(models), 'modelsCopied': copied}
    if make_zip:
        archive = folder.with_suffix('.cyflow.zip')
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle_zip:
            for path in folder.rglob('*'):
                if path.is_file(): bundle_zip.write(path, path.relative_to(folder.parent).as_posix())
        result['zip'] = str(archive)
    return result


def import_bundle(source, settings, **kwargs):
    """Import a .cyflow folder or zip: graph plus pinned dependency metadata."""
    source = Path(source)
    if source.is_file() and source.suffix.lower() == '.zip':
        target = ROOT / 'runtime/downloads/bundles' / source.stem; target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source) as archive:
            for info in archive.infolist():
                if '..' in Path(info.filename).parts or info.filename.startswith(('/', '\\')): raise ValueError('Unsafe bundle archive path')
            archive.extractall(target)
        candidates = [p for p in target.rglob('bundle.json')]
        if not candidates: raise ValueError('bundle.json missing from the archive')
        source = candidates[0].parent
    bundle = read_json(source / 'bundle.json', None)
    if not isinstance(bundle, dict) or bundle.get('format') != 'cytools-comfyflow-bundle':
        raise ValueError('Invalid VideoStudio workflow bundle')
    record = import_workflow(source / 'workflow.json', settings, name=kwargs.pop('name', '') or bundle.get('workflow', {}).get('name', ''), **kwargs)
    analysis = record['analysis']
    by_id = {p['id']: p for p in bundle.get('nodePacks', [])}
    for pack in analysis.get('nodePacks', []):
        pinned = by_id.get(pack['id'])
        if pinned:
            pack['version'] = pack['version'] or pinned.get('installedVersion') or pinned.get('version', '')
            pack['url'] = pack['url'] or pinned.get('url', ''); pack['commit'] = pinned.get('commit', '')
    by_name = {m['name']: m for m in bundle.get('models', [])}
    for model in analysis.get('models', []):
        pinned = by_name.get(model['name'])
        if pinned:
            for key in ('url', 'sha256', 'category', 'sizeBytes'):
                if not model.get(key) and pinned.get(key): model[key] = pinned[key]
    if (source / 'models').is_dir():
        from config import models_dir
        for path in (source / 'models').rglob('*'):
            if path.is_file():
                target = models_dir(settings) / path.relative_to(source / 'models')
                if not target.exists(): target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
    record['meta']['bundle'] = {'engine': bundle.get('engine', {}), 'exportedAt': bundle.get('exportedAt', '')}
    write_json(record['folder'] / 'meta.json', record['meta'])
    refresh(record, settings, object_info=kwargs.get('object_info'), catalog=kwargs.get('catalog'))
    return record
