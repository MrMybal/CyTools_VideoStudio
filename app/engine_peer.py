"""Application-owned transport for portable compute operations."""
import argparse
import ctypes
from functools import partial
import json
import os
from pathlib import Path
import shutil
import re
import sys
import time
from urllib.parse import urlsplit

from cytools_core import CyToolError, validate_parameters

APP = Path(__file__).resolve().parent
ROOT = APP.parent
CONTRACT = APP/'engine_peer.json'
SETTINGS = ROOT/'data/settings/engine-peer.json'
TOKEN = 'CYTOOLS_ENGINE_PEER_TOKEN'
TERMINAL = {'Completed', 'Failed', 'Cancelled'}
_MARKER = '$engineResource'
_report = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p)
_dispatch = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_char_p)
_native = None
_draft = None
_last = 'local'


def _encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')


def _connection():
    if not SETTINGS.is_file():
        return {'provider': 'local', 'url': '', 'fingerprint': ''}
    return json.loads(SETTINGS.read_text('utf-8'))


def _library():
    global _native
    if _native is not None:
        return _native
    filename = ('cytools_engine_peer.dll' if os.name == 'nt' else
                'libcytools_engine_peer.dylib' if sys.platform == 'darwin' else 'libcytools_engine_peer.so')
    path = APP/'engine_peer_native'/filename
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as error:
        raise CyToolError('EnginePeerUnavailable', f'Cannot load the native CyEIP bridge: {path.name}') from error
    bound = {
        'invoke': ([ctypes.c_char_p, _report], ctypes.c_char_p),
        'open': ([ctypes.c_char_p, _dispatch, _report], ctypes.c_void_p),
        'host_info': ([ctypes.c_void_p], ctypes.c_char_p),
        'poll': ([ctypes.c_void_p], None),
        'close': ([ctypes.c_void_p], None),
        'result': ([ctypes.c_void_p, ctypes.c_char_p], None),
        'cancelled': ([ctypes.c_void_p], ctypes.c_int),
        'progress': ([ctypes.c_void_p, ctypes.c_float, ctypes.c_char_p], None),
    }
    for name, (arguments, result) in bound.items():
        method = getattr(lib, 'cyengine_'+name)
        method.argtypes = arguments
        method.restype = result
    _native = lib
    return lib


def _replace_refs(value, files):
    if isinstance(value, list):
        return [_replace_refs(item, files) for item in value]
    if isinstance(value, dict):
        if set(value) == {_MARKER}:
            index = value[_MARKER]
            if type(index) is not int or not 0 <= index < len(files):
                raise CyToolError('InvalidParameters', 'Invalid transferred file reference')
            return files[index]
        return {key: _replace_refs(item, files) for key, item in value.items()}
    return value


def _identity(runtime):
    return {'app': runtime.descriptor['id'], 'version': runtime.descriptor['version']}


def _capabilities(runtime):
    return {op: row for op, row in json.loads(CONTRACT.read_text('utf-8')).items()
            if op in runtime._handlers}


def _portable_parameters(parameters, capability, inputs):
    files = capability.get('files', [])
    blocked = set(capability.get('hostOnly', []))
    for key, value in parameters.items():
        if key in blocked and value:
            raise CyToolError('UnsupportedRemoteInput', f'{key} uses installation-local data')
        if key in capability.get('modelReferences', []) and value:
            if not re.fullmatch(r'sha256:[0-9a-fA-F]{64}', value):
                raise CyToolError('InvalidParameters', f'{key} must be a model SHA-256 registered on the host')
            continue
        if key in files:
            if value and (not isinstance(value, dict) or set(value) != {_MARKER}):
                raise CyToolError('InvalidParameters', f'{key} must refer to a transferred file')
            continue
        if isinstance(value, str) and key not in ('prompt', 'negative', 'negative_prompt', 'text', 'extra', 'extras'):
            if any(char in value for char in ('/', '\\', ':')) or value in ('.', '..'):
                raise CyToolError('InvalidParameters', f'{key} must be a model or preset name')
        if isinstance(value, (dict, list)) and value and key not in ('hotwords', 'views'):
            raise CyToolError('UnsupportedRemoteInput', f'{key} is not portable for this operation')
    return _replace_refs(parameters, inputs)


def _invoke(context, parameters, operation, capability, settings):
    global _last
    credentials = os.environ.get(TOKEN, '')
    if not credentials:
        raise CyToolError('EnginePeerUnavailable', f'Set {TOKEN} before starting the Tool')
    address = urlsplit(settings.get('url', ''))
    if address.scheme != 'wss' or not address.hostname or address.username or address.password:
        raise CyToolError('InvalidParameters', 'Set a wss:// host address without credentials')
    if not settings.get('fingerprint'):
        raise CyToolError('InvalidParameters', 'Set the TLS fingerprint printed by the host')
    _last = 'connecting'
    values = dict(parameters)
    files = []
    for name in capability.get('files', []):
        path = values.get(name)
        if path:
            if not Path(path).is_file():
                raise CyToolError('InvalidParameters', f'{name} must be an existing file')
            values[name] = {_MARKER:len(files)}
            files.append(str(Path(path).resolve()))
    _portable_parameters(values, capability, files)
    job = context.runtime._jobs[context.job_id]
    request = dict(parameters=values, backendId=job['backendId'], modelId=job['modelId'])
    command = {**_identity(context.runtime), 'operation':operation, 'request':request, 'files':files,
               'destination':str(context.path('outputs/peer-result').parent), 'url':settings['url'],
               'fingerprint':settings['fingerprint'], 'token':credentials}

    @_report
    def observe(raw):
        if context.cancellation.event.is_set():
            return 1
        try:
            event = json.loads(raw)
            if 'progress' in event:
                percent = max(0, min(100, event['progress']*100))
                context.progress(percent, statusMessage='[CyEIP peer] '+event.get('message', ''))
        except CyToolError:
            return 1
        return 0

    context.progress(0, statusMessage='[CyEIP] Connecting to the configured host')
    reply = json.loads(_library().cyengine_invoke(_encode(command), observe))
    context.cancellation.check()
    if reply.get('provider'):
        _last = reply['provider']
    if 'error' in reply:
        if _last == 'connecting':
            _last = 'unavailable'
        error = reply['error']
        raise CyToolError(error['code'], error['message'])
    context.progress(100, statusMessage=f'[CyEIP] {_last}')
    outputs = _replace_refs(reply['outputs'], reply['files'])
    if operation == 'generate_images' and 'pictures' in outputs:
        outputs['folder'] = command['destination']
        for picture in outputs['pictures']:
            Path(picture['file'] + '.json').write_bytes(_encode(picture))
    return outputs


def attach(runtime):
    """Route only explicit portable operations. The unselected local handlers are untouched."""
    if '--engine-host' in sys.argv:
        return
    settings = _connection()
    if settings.get('provider') != 'peer':
        return
    capabilities = _capabilities(runtime)
    original_can_run = runtime.can_run
    original_estimate = runtime.estimate_resources

    def estimate(operation_id, parameters, backend_id='', model_id=''):
        if operation_id not in capabilities:
            return original_estimate(operation_id, parameters, backend_id, model_id)
        validate_parameters(parameters, runtime.operation(operation_id)['inputSchema'])
        runtime._selection(runtime.operation(operation_id), backend_id, model_id)
        # Only the host reserves model and GPU memory.
        return {'ramBytes':16*1024**2}

    def can_run(operation_id, parameters, backend_id='', model_id=''):
        if operation_id not in capabilities:
            return original_can_run(operation_id, parameters, backend_id, model_id)
        try:
            requested = estimate(operation_id, parameters, backend_id, model_id)
            return {'status':'CanRun', 'canRun':True, 'estimate':requested, 'platformStatus':'Experimental',
                    'waitingForResources':False, 'waitingForConcurrency':False, 'suggestions':[]}
        except CyToolError as error:
            return {'status':error.code, 'canRun':False, 'error':error.to_dict(), 'suggestions':[]}

    runtime.estimate_resources = estimate
    runtime.can_run = can_run
    for operation, capability in capabilities.items():
        runtime._handlers[operation] = partial(_invoke, operation=operation, capability=capability, settings=settings)


def _export(value, workspace, destination, files):
    if isinstance(value, list):
        return [_export(item, workspace, destination, files) for item in value]
    if isinstance(value, dict):
        return {key:_export(item, workspace, destination, files) for key,item in value.items()}
    if isinstance(value, str) and len(value) < 4096:
        path = Path(value)
        if path.is_absolute() and path.is_file():
            path = path.resolve()
            if not path.is_relative_to(workspace):
                raise CyToolError('AccessDenied', 'The operation returned a file outside its workspace')
            output = destination/f'{len(files)}{path.suffix[:12]}'
            shutil.copyfile(path, output)
            reference = {_MARKER:len(files)}
            files.append(str(output))
            return reference
    return value


def serve(factory, args):
    parser = argparse.ArgumentParser(description='Host the Tool’s portable CyEIP engines')
    parser.add_argument('--engine-host', action='store_true')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data/jobs')
    parser.add_argument('--listen', default='127.0.0.1:7777')
    options = parser.parse_args(args)
    token = os.environ.get(TOKEN)
    if not token:
        parser.error(f'Set {TOKEN} in the host environment')
    lib = _library()
    with factory(options.data_dir) as runtime:
        capabilities = _capabilities(runtime)
        rights = {permission for op in capabilities for permission in runtime.operation(op).get('permissions', [])}
        actor = runtime.authenticate(runtime.create_client('CyEIP host engine', sorted(rights))['token'])

        @_dispatch
        def dispatch(native_job, data):
            session = None
            try:
                call = json.loads(data)
                operation = call['operation']
                payload = call['request']
                inputs = call['files']
                params = _portable_parameters(payload['parameters'], capabilities[operation], inputs)
                session = runtime.create_session(actor, temporary=True)['sessionId']
                job = runtime.submit(actor, session, operation, params,
                                     backend_id=payload['backendId'], model_id=payload['modelId'])
                identifier = job['jobId']
                last = None
                cancelled = False
                while True:
                    if not cancelled and lib.cyengine_cancelled(native_job):
                        runtime.cancel(actor, identifier)
                        cancelled = True
                    try:
                        state = runtime.wait(actor, identifier, timeout=.12)
                        break
                    except CyToolError as error:
                        if error.code != 'Timeout':
                            raise
                    state = runtime.get_job(actor, identifier)
                    progress = state['progress']
                    if progress != last:
                        lib.cyengine_progress(native_job, progress['percent']/100.,
                                              (progress.get('statusMessage') or progress.get('currentStep', '')).encode('utf-8'))
                        last = progress
                if state['state'] != 'Completed':
                    reply = {'error':state['error']}
                else:
                    files = []
                    directory = Path(call['outputDirectory'])/'downloads'
                    directory.mkdir(parents=True, exist_ok=True)
                    outputs = _export(state['outputs'], Path(state['workspace']).resolve(), directory, files)
                    reply = {'outputs':outputs, 'files':files}
            except CyToolError as error:
                reply = {'error':error.to_dict()}
            except Exception as error:
                reply = {'error':{'code':'EngineHostError', 'message':str(error)}}
            try:
                if session:
                    runtime.finish_task(actor, session, cancel_running=True)
            except Exception:
                pass
            lib.cyengine_result(native_job, _encode(reply))

        error = []

        @_report
        def rejected(data):
            error.append(json.loads(data)['error'])
            return 0

        config = {**_identity(runtime), 'listen':options.listen, 'token':token,
                  'operations':sorted(capabilities),
                  'certDirectory':str((options.data_dir.resolve().parent/'engine-peer-tls').resolve())}
        handle = lib.cyengine_open(_encode(config), dispatch, rejected)
        if not handle:
            raise CyToolError('EngineHostError', error[0] if error else 'Cannot start CyEIP host')
        try:
            print(lib.cyengine_host_info(handle).decode('utf-8'), flush=True)
            while True:
                lib.cyengine_poll(handle)
                time.sleep(.04)
        except KeyboardInterrupt:
            return 0
        finally:
            lib.cyengine_close(handle)


def draw_panel(native, tr, label):
    global _draft
    if _draft is None:
        _draft = _connection()
    native.separator()
    native.text(tr('Compute engines (CyEIP)'))
    native.text(f"{tr('Last engine provider')} · {_last}")
    native.text_wrapped(', '.join(json.loads(CONTRACT.read_text('utf-8'))))
    is_peer = _draft.get('provider') == 'peer'
    changed, index = native.combo(label('Engine execution'), int(is_peer), [tr('Local'), tr('Remote peer')])
    if changed:
        _draft['provider'] = 'peer' if index else 'local'
    if _draft.get('provider') == 'peer':
        for key, title in (('url', 'Peer address (wss://)'), ('fingerprint', 'Host TLS fingerprint')):
            changed, value = native.input_text(label(title), _draft.get(key, ''))
            if changed:
                _draft[key] = value.strip()
        native.text_wrapped(tr('Set CYTOOLS_ENGINE_PEER_TOKEN in the application environment.'))
        native.text_wrapped(tr('If the host is unavailable, select Local and restart to retry.'))
    if native.button(label('Save engine settings (restart required)')):
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        temp = SETTINGS.with_suffix('.tmp')
        temp.write_bytes(_encode(_draft))
        os.replace(temp, SETTINGS)

