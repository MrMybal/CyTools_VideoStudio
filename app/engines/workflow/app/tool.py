"""Workflow library and graph execution for VideoStudio."""
import sys
from installation_ui import configure as configure_storage
configure_storage()
import json
import random
import re
import time
from pathlib import Path

from cytools_core import Runtime, CyToolError, load_manifest, validate_manifest
from cytools_core.transports.cli import run_cli

from config import DATA, ROOT, load_settings, save_settings, model_roots, models_dir, read_json
import comfy_workflow as cw
import workflows as store
import node_packs
import model_files
from comfy_client import ComfyClient, ComfyError, output_entries
from comfy_server import EmbeddedServer, engine_state, install_engine, CUSTOM_NODES, ENGINE_PYTHON, Cancelled

APP = Path(__file__).resolve().parent
IMAGE_SUFFIXES = ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.gif']
VIDEO_SUFFIXES = ['.mp4', '.webm', '.mov', '.mkv', '.avi', '.gif']
AUDIO_SUFFIXES = ['.wav', '.mp3', '.flac', '.ogg', '.m4a', '.opus']


def dynamic_operations():
    """One typed operation per imported workflow, derived from its stored analysis."""
    result = []
    for entry in store.list_workflows():
        analysis = read_json(store.workflows_dir() / entry['id'] / 'analysis.json', None)
        if not isinstance(analysis, dict): continue
        schema = cw.input_schema(analysis)
        schema['properties']['randomize_seeds'] = {'type': 'boolean', 'default': False, 'x-cy-kind': 'Boolean', 'description': 'Draw new random seeds for seed inputs left at their default'}
        schema['properties']['timeout_seconds'] = {'type': 'integer', 'minimum': 10, 'maximum': 86400, 'default': 7200, 'x-cy-ui': {'advanced': True}}
        schema['properties']['bypass_nodes'] = {'type': 'array', 'items': {'type': 'string'},
                                               'default': [], 'x-cy-kind': 'Array'}
        result.append({'id': entry['operationId'], 'name': 'Run: ' + entry.get('name', entry['id']),
                       'description': f'Run imported workflow "{entry.get("name", entry["id"])}" ({entry["nodes"]} nodes). Inputs map to node widgets; file inputs accept absolute paths.',
                       'inputSchema': schema, 'outputSchema': cw.output_schema(), 'resourceRequirements': {'ramBytes': 1024 ** 3},
                       'supportedBackends': [], 'permissions': [], 'canRunAsync': True, 'canCancel': True, 'supportsProgress': True,
                       'estimatedDurationSeconds': 300, 'extensions': {'cyflow': {'workflowId': entry['id']}}})
    return result


def file_fields(analysis):
    return [e['key'] for e in analysis.get('inputs', []) if e.get('file')]


def create_runtime(data_dir, **options):
    manifest = load_manifest(APP / 'CyTool.json')
    dynamic = dynamic_operations()
    descriptor = validate_manifest({**manifest, 'operations': manifest['operations'] + dynamic})
    runtime = Runtime(descriptor, data_dir, **options)
    # import_workflow.path may be a .cyflow folder, which the task-file importer cannot copy; the handler reads it directly.
    fields = {}
    for operation in dynamic:
        analysis = read_json(store.workflows_dir() / operation['extensions']['cyflow']['workflowId'] / 'analysis.json', {})
        keys = file_fields(analysis)
        if keys: fields[operation['id']] = keys
    runtime.configure_inputs(DATA / 'inputs', fields=fields, max_bytes=8 * 1024 ** 3)
    server = EmbeddedServer(load_settings)
    runtime.register_worker('comfy-server', server)
    runtime.comfy_server = server

    def settings_of(): return load_settings()

    def cancel_check(context): return context.cancellation.check

    def connect(context, settings, *, need_object_info=True):
        """Return a client to the configured backend, starting the embedded server when needed."""
        if settings.get('backend') == 'embedded':
            state = engine_state()
            if not state['engineInstalled'] or not state['pythonInstalled']:
                raise CyToolError('MissingRuntime', 'The embedded ComfyUI engine is not installed. Run install_engine or use the Server tab.', recoverable=True, suggested_action='install_engine')
            if not server.alive() and not settings.get('startEmbeddedOnDemand', True):
                raise CyToolError('MissingRuntime', 'Embedded server is stopped and on-demand start is disabled', recoverable=True, suggested_action='start_server')
            url = server.start(log=context.log, cancel=cancel_check(context))
            client = ComfyClient(url)
        else:
            client = ComfyClient(settings.get('externalUrl') or 'http://127.0.0.1:8188')
            if client.stats() is None:
                raise CyToolError('MissingRuntime', f'No ComfyUI server answers at {client.url}. Start ComfyUI or switch to the embedded engine.', recoverable=True, suggested_action='Start the external ComfyUI server or change externalUrl')
        return client

    def optional_client(settings):
        """Reachable server if one is already running; never starts anything."""
        url = server.url if settings.get('backend') == 'embedded' else settings.get('externalUrl')
        if not url: return None
        client = ComfyClient(url)
        return client if client.stats() is not None else None

    def catalog_for(settings, refresh=False, log=None): return node_packs.catalogs(settings, refresh=refresh, log=log)

    def authorised(settings, parameters):
        return bool(settings.get('autoInstallNodePacks')) or bool(parameters.get('accept_third_party_code'))

    def do_install_packs(context, settings, packs, catalog, *, start_percent=0, span=100):
        folder = store.custom_nodes_dir(settings)
        if folder is None: raise CyToolError('InvalidParameters', 'No custom_nodes folder is configured for the external server (set externalCustomNodesDir) or switch to the embedded engine')
        python = store.engine_python(settings)
        results = []
        for index, pack in enumerate(packs):
            context.cancellation.check()
            context.progress(start_percent + span * index / max(1, len(packs)), currentStep='Installing node pack ' + pack['id'], currentStepIndex=index + 1, stepCount=len(packs))
            try:
                results.append(node_packs.install_pack(pack, folder, python, settings, log=context.log, cancel=cancel_check(context), catalog=catalog))
            except (RuntimeError, ValueError, OSError) as exc:
                context.log(f'Node pack {pack["id"]} failed: {exc}', level='Error')
                results.append({'id': pack['id'], 'error': str(exc)})
        return results

    def do_install_models(context, settings, models, *, destination='', urls=None, categories=None, start_percent=0, span=100):
        results = []
        for index, model in enumerate(models):
            context.cancellation.check()
            model = dict(model)
            if urls and model['name'] in urls: model['url'] = urls[model['name']]
            if categories and model['name'] in categories: model['category'] = categories[model['name']]
            base = start_percent + span * index / max(1, len(models))
            def report(done, total, _base=base, _name=model['name']):
                context.progress(_base + (span / max(1, len(models))) * (done / total if total else 0), currentStep=f'Downloading {_name}', bytesDownloaded=done, bytesTotal=total or 0)
            try:
                results.append(model_files.download_model(model, settings, destination=destination or None, cancellation=context.cancellation, progress=report, log=context.log))
            except CyToolError as exc:
                if exc.code == 'Cancelled': raise
                context.log(f'Model {model["name"]} failed: {exc}', level='Error'); results.append({'name': model['name'], 'error': str(exc), 'code': exc.code})
            except (RuntimeError, ValueError, OSError) as exc:
                context.log(f'Model {model["name"]} failed: {exc}', level='Error'); results.append({'name': model['name'], 'error': str(exc)})
        return results

    def import_workflow(context, p):
        settings = settings_of(); catalog = catalog_for(settings, p.get('refresh_catalogs'), context.log)
        client = optional_client(settings); info = client.object_info() if client else None
        context.progress(5, currentStep='Analysing workflow')
        source = Path(p['path'])
        if source.is_dir() or source.suffix.lower() == '.zip' or source.name.endswith('.cyflow'):
            record = store.import_bundle(source, settings, name=p.get('name', ''), object_info=info, catalog=catalog, log=context.log)
        else:
            record = store.import_workflow(source, settings, name=p.get('name', ''), object_info=info, catalog=catalog, log=context.log)
        analysis = record['analysis']; installed_packs, downloaded = [], []
        missing_packs = [x for x in analysis['nodePacks'] if x.get('status') in ('missing', 'not-loaded')]
        if p.get('install_node_packs') and missing_packs:
            if not authorised(settings, p):
                raise CyToolError('AccessDenied', 'Installing node packs executes third-party code: pass accept_third_party_code=true or enable "Install node packs automatically" in the application', recoverable=True)
            installed_packs = do_install_packs(context, settings, missing_packs, catalog, start_percent=20, span=40)
        missing_models = [m for m in analysis['models'] if m.get('status') == 'missing' and m.get('url')]
        if p.get('download_models') and missing_models:
            downloaded = do_install_models(context, settings, missing_models, start_percent=60, span=38)
        store.refresh(record, settings, object_info=info, catalog=catalog)
        context.progress(100, currentStep='Workflow imported')
        return {'workflowId': record['id'], 'operationId': record['meta']['operationId'], 'name': record['meta']['name'], 'format': record['meta']['format'],
                'nodes': analysis['nodes'], 'inputs': [{k: e[k] for k in ('key', 'title', 'kind', 'primary')} for e in analysis['inputs'] if e['primary']],
                'advancedInputs': sum(1 for e in analysis['inputs'] if not e['primary']),
                'nodePacks': analysis['nodePacks'], 'models': analysis['models'], 'issues': analysis['issues'], 'installedNodePacks': installed_packs, 'downloadedModels': downloaded,
                'restartRequired': False, 'note': 'Use workflow_inspect_workflow for the input schema and workflow_run_workflow to run the graph.'}

    def extract_workflow(context, p):
        import workflow_extract
        source = Path(p['path'])
        context.progress(5, currentStep='Reading embedded metadata')
        try: found = workflow_extract.extract(source)
        except FileNotFoundError as exc: raise CyToolError('MissingInput', 'File not found: ' + str(exc), recoverable=True) from exc
        if not found['workflow'] and not found['prompt']:
            raise CyToolError('MissingInput', 'No ComfyUI workflow or prompt is embedded in this file (metadata may have been stripped by a converter, a messaging app or a re-encode).', details=found['errors'], recoverable=True)
        stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', p.get('name') or source.stem).strip('._') or 'extracted'
        folder = context.path(f'outputs/extracted/{stem}/.keep').parent
        written = {}
        for key in ('workflow', 'prompt'):
            if found[key]:
                target = folder / ('workflow.json' if key == 'workflow' else 'workflow_api.json')
                target.write_text(json.dumps(found[key], indent=1, ensure_ascii=False), encoding='utf-8'); written[key] = str(target)
        result = {'file': str(source), 'sources': found['sources'], 'files': written, 'errors': found['errors'], 'hasWorkflow': bool(found['workflow']), 'hasPrompt': bool(found['prompt'])}
        if p.get('import', True):
            context.progress(50, currentStep='Importing extracted workflow')
            settings = settings_of(); catalog = catalog_for(settings, log=context.log); client = optional_client(settings)
            chosen = Path(written.get('workflow') or written['prompt'])
            record = store.import_workflow(chosen, settings, name=p.get('name') or source.stem, object_info=client.object_info() if client else None, catalog=catalog, log=context.log)
            result.update({'workflowId': record['id'], 'operationId': record['meta']['operationId'], 'format': record['meta']['format'], 'nodes': record['analysis']['nodes'],
                           'nodePacks': record['analysis']['nodePacks'], 'models': record['analysis']['models'], 'issues': record['analysis']['issues']})
        context.progress(100, currentStep='Done')
        return result

    def list_workflows(context, p): return {'workflows': store.list_workflows(), 'backend': settings_of().get('backend')}

    def inspect_workflow(context, p):
        settings = settings_of(); catalog = catalog_for(settings, p.get('refresh_catalogs'), context.log)
        record = load(p['workflowId']); client = optional_client(settings)
        analysis = store.refresh(record, settings, object_info=client.object_info() if client else None, catalog=catalog)
        return {'workflowId': record['id'], 'meta': record['meta'], 'analysis': analysis, 'serverReachable': client is not None, 'inputSchema': cw.input_schema(analysis)}

    def load(workflow_id):
        try: return store.load_workflow(workflow_id)
        except KeyError as exc: raise CyToolError('InvalidParameters', str(exc)) from exc

    def remove_workflow(context, p): return store.remove_workflow(p['workflowId'])

    def execute(context, workflow_id, values, *, randomize=False, timeout=7200, bypass=()):
        settings = settings_of(); record = load(workflow_id); analysis = record['analysis']
        context.progress(1, currentStep='Connecting to ComfyUI')
        client = connect(context, settings)
        info = client.object_info()
        graph = record['graph']
        if bypass:
            wanted = {str(b) for b in bypass}
            if record['meta'].get('format') != 'ui': raise CyToolError('InvalidParameters', 'bypass_nodes is only available for workflows imported from the ComfyUI editor format')
            graph = json.loads(json.dumps(graph)); hit = set()
            for node in graph.get('nodes', []):
                if str(node.get('id')) in wanted: node['mode'] = 4; hit.add(str(node.get('id')))
            missing = sorted(wanted - hit)
            if missing: raise CyToolError('InvalidParameters', 'Unknown node ids in bypass_nodes: ' + ', '.join(missing))
            context.log('Bypassed nodes: ' + ', '.join(sorted(hit)))
        prompt, issues = cw.to_api(graph, info)
        blocking = [i for i in issues if 'not available' in i or 'required input' in i]
        if blocking:
            missing = sorted(c for c in analysis.get('classes', {}) if c not in info and c not in cw.VIRTUAL_NODES)
            raise CyToolError('MissingDependency', 'The server lacks nodes used by this workflow: ' + ', '.join(missing or blocking)[:1500],
                              details={'issues': issues, 'missingClasses': missing}, recoverable=True, suggested_action='install_node_packs')
        lookup = {e['key']: e for e in analysis['inputs']}
        values = dict(values or {})
        for key, entry in lookup.items():
            if entry.get('file') and values.get(key):
                suffixes = {'Image': IMAGE_SUFFIXES, 'Video': VIDEO_SUFFIXES, 'Audio': AUDIO_SUFFIXES}.get(entry['kind'], IMAGE_SUFFIXES + VIDEO_SUFFIXES + AUDIO_SUFFIXES + ['.glb', '.gltf', '.obj', '.ply', '.fbx', '.txt', '.json'])
                snapshot = context.import_input(values[key], base_dir=DATA / 'inputs', suffixes=suffixes, max_bytes=4 * 1024 ** 3)
                values[key] = client.upload(snapshot, subfolder='videostudio/' + context.job_id)
                context.log(f'Uploaded {Path(snapshot).name} as {values[key]}')
        if randomize:
            for key, entry in lookup.items():
                if entry.get('seed') and key not in values: values[key] = random.randint(0, 2 ** 53 - 1)
        prompt, seeds = cw.apply_values(prompt, analysis, values)
        cw.expand_placeholders(prompt)
        context.progress(3, currentStep='Queueing prompt')
        started = time.monotonic()
        try:
            prompt_id, node_errors = client.queue(prompt, context.job_id, extra_data={'extra_pnginfo': {'workflow': graph}} if record['meta'].get('format') == 'ui' else None)
            context.log(f'Prompt {prompt_id} queued on {client.url}')
            state = {'percent': 3.}
            def on_progress(pct, label, extra):
                if pct is not None: state['percent'] = max(state['percent'], 3 + pct * 0.94)
                fields = {k: v for k, v in (extra or {}).items() if isinstance(v, (str, int, float)) and v is not None}
                context.progress(state['percent'], currentStep=label, **fields)
            history = client.track(prompt_id, context.job_id, on_progress=on_progress, cancellation=context.cancellation.event, timeout=timeout, node_count=len(prompt))
        except ComfyError as exc:
            code = exc.code if exc.code in ('Cancelled', 'Timeout', 'InvalidWorkflow', 'ExecutionFailed', 'ServerError') else 'InternalError'
            raise CyToolError('InvalidParameters' if code == 'InvalidWorkflow' else code, str(exc), details=exc.details) from exc
        finally:
            if settings.get('stopEmbeddedAfterJob') and settings.get('backend') == 'embedded': server.stop()
            elif settings.get('freeMemoryAfterJob'):
                # Same request as the "Unload models" button of the ComfyUI interface; works on any server.
                client.free(unload_models=True, free_memory=True); context.log('Asked the server to unload models and free memory')
        context.progress(97, currentStep='Collecting outputs')
        files, width, height = [], None, None
        entries = output_entries(history)
        if all(kind == 'preview' for _, kind, _ in entries) and entries: keep = entries
        else: keep = [e for e in entries if e[1] != 'preview']
        for index, (node, kind, item) in enumerate(keep):
            context.cancellation.check()
            if kind == 'text':
                target = context.path(f'outputs/node{node}_{index}.txt'); target.write_text(item['text'], encoding='utf-8')
            else:
                target = context.path(f'outputs/node{node}_{Path(item["filename"]).name}')
                client.download(item, target)
                if kind == 'image' and width is None:
                    try:
                        from PIL import Image
                        with Image.open(target) as image: width, height = image.size
                    except Exception: pass
            files.append({'path': str(target), 'node': node, 'nodeType': prompt.get(node, {}).get('class_type', ''), 'kind': kind, 'filename': item.get('filename', target.name)})
        result = {'promptId': prompt_id, 'files': files, 'seconds': round(time.monotonic() - started, 2), 'server': client.url, 'seeds': seeds, 'nodesExecuted': len(prompt)}
        if width: result['width'], result['height'] = width, height
        (context.path('outputs/result.json')).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        context.progress(100, currentStep='Done')
        return result

    def run_workflow(context, p):
        return execute(context, p['workflowId'], p.get('inputs') or {}, randomize=p.get('randomize_seeds', False), timeout=p.get('timeout_seconds', 7200), bypass=p.get('bypass_nodes') or ())

    def install_node_packs_op(context, p):
        settings = settings_of(); catalog = catalog_for(settings, log=context.log)
        if not authorised(settings, p):
            raise CyToolError('AccessDenied', 'Installing node packs executes third-party code: pass accept_third_party_code=true or enable "Install node packs automatically" in the application', recoverable=True)
        packs = list(p.get('packs') or [])
        if p.get('workflowId'):
            record = load(p['workflowId']); client = optional_client(settings)
            analysis = store.refresh(record, settings, object_info=client.object_info() if client else None, catalog=catalog)
            packs += [x for x in analysis['nodePacks'] if x.get('status') in ('missing', 'not-loaded')]
        if not packs: return {'installed': [], 'message': 'Nothing to install'}
        results = do_install_packs(context, settings, packs, catalog, span=90)
        if p.get('restart_server', True) and settings.get('backend') == 'embedded' and server.alive():
            context.progress(92, currentStep='Restarting embedded server'); server.stop(); server.start(log=context.log, cancel=cancel_check(context))
        context.progress(100, currentStep='Done')
        return {'installed': results, 'customNodesDir': str(store.custom_nodes_dir(settings)), 'errors': [r for r in results if r.get('error')]}

    def install_models_op(context, p):
        settings = settings_of(); catalog = catalog_for(settings, log=context.log)
        models = list(p.get('models') or [])
        if p.get('workflowId'):
            record = load(p['workflowId']); analysis = store.refresh(record, settings, catalog=catalog)
            models += [m for m in analysis['models'] if m.get('status') == 'missing']
        if not models: return {'downloaded': [], 'message': 'Nothing to download'}
        results = do_install_models(context, settings, models, destination=p.get('destination', ''), urls=p.get('urls') or {}, categories=p.get('categories') or {}, span=98)
        context.progress(100, currentStep='Done')
        return {'downloaded': results, 'modelsDir': str(Path(p.get('destination') or models_dir(settings))), 'errors': [r for r in results if r.get('error')]}

    def export_bundle(context, p):
        settings = settings_of(); client = optional_client(settings)
        destination = context.path('outputs/bundles/.keep').parent
        result = store.export_bundle(p['workflowId'], destination, settings, include_models=p.get('include_models', False), make_zip=p.get('zip', False),
                                     object_info=client.object_info() if client else None, catalog=catalog_for(settings, log=context.log), cancel=cancel_check(context), progress=lambda pct, step: context.progress(pct, currentStep=step), log=context.log)
        context.progress(100, currentStep='Bundle written')
        return result

    def server_status(context, p):
        settings = settings_of(); backend = settings.get('backend')
        url = server.url if backend == 'embedded' else settings.get('externalUrl', '')
        stats = ComfyClient(url).stats() if p.get('probe', True) and url else None
        folder = store.custom_nodes_dir(settings)
        return {'backend': backend, 'url': url, 'reachable': stats is not None, 'system': (stats or {}).get('system', {}), 'devices': (stats or {}).get('devices', []),
                'embedded': {**engine_state(), **server.health()}, 'customNodesDir': str(folder) if folder else '',
                'installedNodePacks': sorted({v['id'] for v in node_packs.installed_packs(folder).values()}) if folder else [],
                'modelRoots': [str(r) for r in model_roots(settings)], 'modelsDir': str(models_dir(settings)), 'settings': settings}

    def install_engine_op(context, p):
        settings = settings_of()
        if server.alive(): server.stop()
        try:
            state = install_engine(settings, log=context.log, cancel=cancel_check(context), progress=lambda pct, step: context.progress(pct, currentStep=step), ref=p.get('ref', ''))
        except RuntimeError as exc: raise CyToolError('MissingDependency', str(exc), recoverable=True) from exc
        return state

    def rollback_engine_op(context, p):
        from comfy_server import rollback_engine
        if server.alive(): server.stop()
        try: return rollback_engine(log=context.log, cancel=cancel_check(context))
        except (RuntimeError, ValueError) as exc: raise CyToolError('InvalidParameters', str(exc), recoverable=True) from exc

    def verify_models_op(context, p):
        from cytools_core.downloads import DownloadManager
        root = models_dir(settings_of()); receipts = list(root.rglob('*.installed.json')) if root.is_dir() else []
        results = []
        for index, receipt in enumerate(receipts):
            context.cancellation.check(); context.progress(100 * index / max(1, len(receipts)), currentStep='Verifying ' + receipt.name)
            info = read_json(receipt, {}) or {}; name = receipt.name[:-len('.installed.json')]
            ok = DownloadManager(receipt.parent, timeout=30).verify(name, sha256=info.get('actualSha256') or info.get('sha256'), size=info.get('actualSize') or info.get('size'))
            results.append({'path': str(receipt.parent / name), 'valid': bool(ok)})
            if not ok: context.log('Integrity mismatch: ' + str(receipt.parent / name), level='Warning')
        context.progress(100, currentStep='Done')
        return {'checked': len(results), 'invalid': [r['path'] for r in results if not r['valid']], 'results': results, 'modelsDir': str(root)}

    def start_server_op(context, p):
        settings = settings_of()
        if settings.get('backend') != 'embedded': raise CyToolError('InvalidParameters', 'Select the embedded backend first (update_settings {"backend":"embedded"})')
        if p.get('restart') and server.alive(): server.stop()
        try: url = server.start(log=context.log, cancel=cancel_check(context))
        except RuntimeError as exc: raise CyToolError('MissingRuntime', str(exc), recoverable=True) from exc
        return {'url': url, **server.health()}

    def stop_server_op(context, p): server.stop(); return server.health()

    def refresh_catalogs(context, p):
        catalog = catalog_for(settings_of(), refresh=True, log=context.log)
        return {'available': catalog['available'], 'classes': len(catalog['classIndex']), 'packs': len(catalog['packIndex']), 'models': len(catalog['modelIndex'])}

    def get_settings(context, p): return settings_of()

    def update_settings(context, p):
        settings = settings_of(); patch = p['settings']
        for key, value in patch.items():
            if key in ('embedded', 'catalogSources') and isinstance(value, dict): settings[key].update(value)
            elif key in settings: settings[key] = value
            else: raise CyToolError('InvalidParameters', 'Unknown setting: ' + str(key))
        if settings.get('backend') not in ('external', 'embedded'): raise CyToolError('InvalidParameters', 'backend must be external or embedded')
        return save_settings(settings)

    for identifier, handler in {'import_workflow': import_workflow, 'extract_workflow': extract_workflow, 'list_workflows': list_workflows, 'inspect_workflow': inspect_workflow, 'remove_workflow': remove_workflow,
                                'run_workflow': run_workflow, 'install_node_packs': install_node_packs_op, 'install_models': install_models_op, 'export_bundle': export_bundle,
                                'server_status': server_status, 'install_engine': install_engine_op, 'start_server': start_server_op, 'stop_server': stop_server_op,
                                'rollback_engine': rollback_engine_op, 'verify_models': verify_models_op,
                                'refresh_catalogs': refresh_catalogs, 'get_settings': get_settings, 'update_settings': update_settings}.items():
        runtime.register(identifier, handler)
    for operation in dynamic:
        workflow_id = operation['extensions']['cyflow']['workflowId']
        def typed(context, p, _id=workflow_id):
            values = {k: v for k, v in p.items() if k not in ('randomize_seeds', 'timeout_seconds', 'bypass_nodes')}
            return execute(context, _id, values, randomize=p.get('randomize_seeds', False), timeout=p.get('timeout_seconds', 7200), bypass=p.get('bypass_nodes') or ())
        runtime.register(operation['id'], typed)
    from cytools_core.shared_installation import register_operations
    register_operations(runtime, ROOT)
    return runtime


if __name__ == '__main__':
    argv = sys.argv[1:]
    if '--data-dir' not in argv: argv = ['--data-dir', str(DATA / 'jobs'), *argv]
    raise SystemExit(run_cli(create_runtime, argv))
