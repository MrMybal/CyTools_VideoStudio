"""Run the bundled engines in VideoStudio-owned worker processes."""
import json
import os
import subprocess
import time

from cytools_core import CyToolError

import comfy_engine
from engine_store import activate, worker_environment
from process_tracking import track
from studio_settings import APP, COMPONENTS, component_command

WORKFLOW_SERVER_OPS = frozenset(('import_workflow', 'run_workflow', 'export_bundle',
                                'extract_workflow', 'server_status'))


def run(context, settings, component, operation, parameters, *, preset=None):
    root, python = component_command(component, settings, operation)
    if python is None:
        raise CyToolError('MissingDependency', f'Check {COMPONENTS[component]} in Components.',
                          recoverable=True)
    activate(component)
    backend = preset or {}
    command = [str(python), '-B', str(APP / 'backend_process.py'), component, str(root)]
    request = {'operation': operation, 'parameters': parameters, 'backendId': backend.get('backendId', ''),
               'modelId': backend.get('modelId', '')}
    environment = worker_environment(settings)
    if component == 'workflow':
        mode = settings['comfy']['mode']
        environment['VIDEOSTUDIO_MODEL_LOCATIONS'] = json.dumps(settings['modelLocations'])
        if mode == 'managed' and operation in WORKFLOW_SERVER_OPS:
            with comfy_engine.server(context, settings) as client:
                environment['VIDEOSTUDIO_COMFY_URL'] = client.url
                environment['VIDEOSTUDIO_COMFY_PRIVATE'] = '1'
                return run_exchange(context, command, component, request, cwd=root, env=environment)
        if mode != 'managed':
            from studio_settings import endpoint
            environment['VIDEOSTUDIO_COMFY_URL'] = endpoint(settings['comfy']['url'], loopback=mode == 'installed')
            if mode == 'network':
                environment['VIDEOSTUDIO_COMFY_TOKEN'] = os.getenv('CYVIDEOSTUDIO_COMFY_TOKEN', '')
        else:
            environment['VIDEOSTUDIO_COMFY_URL'] = 'http://127.0.0.1:1'
    return run_exchange(context, command, component, request, cwd=root, env=environment)


def run_exchange(context, command, component, request, *, cwd=None, env=None):
    exchange = context.path('adapter/request.json')
    response = exchange.with_name('response.json')
    progress_path = exchange.with_name('progress.json')
    cancel_path = exchange.with_name('cancel')
    exchange.write_text(json.dumps(request), 'utf-8')
    context.cancellation.check()
    with context.path('adapter/backend.log').open('wb') as log:
        process = subprocess.Popen([*command, str(exchange)],
                                   cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        track(context, process)
        last = None
        cancellation = None
        next_check = 0
        while process.poll() is None:
            if not cancellation:
                try:
                    context.cancellation.check()
                except CyToolError as error:
                    cancellation = error
                    cancel_path.touch()
            if cancellation is None and time.monotonic() >= next_check:
                next_check = time.monotonic() + 0.3
                try:
                    value = json.loads(progress_path.read_text('utf-8'))
                    if value != last:
                        context.progress(min(99, value['percent']), currentStep=value.get('currentStep', 'Processing'))
                        last = value
                except (OSError, ValueError, KeyError):
                    pass
                except CyToolError as error:
                    cancellation = error
                    cancel_path.touch()
            time.sleep(0.15)
        process.wait()
    if cancellation:
        raise cancellation
    if not response.is_file():
        raise CyToolError('WorkerCrashed', f'{component} exited with code {process.returncode}. See adapter/backend.log.')
    result = json.loads(response.read_text('utf-8'))
    if 'error' in result:
        error = result['error']
        raise CyToolError(error.get('code', 'BackendFailed'), error.get('message', 'Component failed.'),
                          recoverable=error.get('recoverable', False),
                          details=error.get('technicalDetails', error.get('details')))
    return result['outputs']
