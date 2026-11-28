"""One-shot worker running inside the private engine interpreter.

It reads one JSON request on stdin and writes exactly one JSON value on stdout. Every
diagnostic goes to stderr, which CyToolsCore stores in the workspace of the job. Nothing
here imports cytools_core: the SDK owns identity, scheduling and cancellation, and stops
this process itself when a job is cancelled.
"""
import json
import os
import sys
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))


def report(message):
    print(message, file=sys.stderr, flush=True)


def diagnose(parameters):
    """Everything the engine environment can say about itself, without loading weights."""
    payload = {'python': sys.executable, 'pythonVersion': sys.version.split()[0],
               'torch': '', 'torchCuda': '', 'cudaAvailable': False, 'devices': [],
               'packages': {}, 'error': ''}
    try:
        import torch
        payload['torch'] = torch.__version__
        payload['torchCuda'] = torch.version.cuda or ''
        payload['cudaAvailable'] = bool(torch.cuda.is_available())
        if payload['cudaAvailable']:
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                payload['devices'].append({
                    'index': index, 'name': properties.name,
                    'totalVramBytes': int(properties.total_memory),
                    'capability': f'{properties.major}.{properties.minor}'})
    except Exception as exc:
        payload['error'] = '{}: {}'.format(type(exc).__name__, exc)
    for name in ('numpy', 'torchvision', 'cv2', 'einops', 'easydict', 'safetensors', 'diffusers'):
        try:
            module = __import__(name)
            payload['packages'][name] = getattr(module, '__version__', 'installed')
        except Exception:
            payload['packages'][name] = ''
    source = parameters.get('depth_source', '')
    payload['depthEngine'] = {
        'source': source,
        'importable': False, 'error': ''}
    if source:
        try:
            from stereo.depth import _import_upstream
            _import_upstream(source)
            payload['depthEngine']['importable'] = True
        except Exception as exc:
            payload['depthEngine']['error'] = '{}: {}'.format(type(exc).__name__, exc)
    return payload


def main():
    request = json.load(sys.stdin)
    parameters = request['parameters']
    workspace = request.get('workspace') or os.getcwd()
    action = parameters.get('_action', 'convert')
    if action == 'diagnose':
        return diagnose(parameters)

    from stereo.pipeline import Progress, PipelineError, convert
    from stereo import external, operations
    progress = Progress(parameters.get('_progress_file'))
    handlers = {'convert': convert, 'analyse': operations.analyse,
                'depth': operations.depth_only, 'upscale': operations.upscale_only,
                'package': operations.package, 'external': external.convert}
    if action not in handlers:
        raise PipelineError('InvalidParameters', 'Unknown worker action: ' + str(action))
    try:
        return handlers[action](parameters, workspace, progress,
                                ffmpeg=parameters.get('_ffmpeg', ''), log=report)
    except PipelineError as exc:
        progress.publish(phase='Failed', percent=100.0)
        return {'error': {'code': exc.code, 'message': exc.message}}
    except MemoryError:
        progress.publish(phase='Failed', percent=100.0)
        return {'error': {'code': 'InsufficientMemory',
                          'message': 'The process ran out of memory. Lower segment_frames, the '
                                     'depth input size or the target resolution.'}}
    except Exception as exc:  # noqa: BLE001 - the worker must answer one JSON value
        message = '{}: {}'.format(type(exc).__name__, exc)
        code = 'BackendFailure'
        text = str(exc).lower()
        if 'out of memory' in text or 'cuda error' in text:
            code = 'InsufficientVRAM'
            message += (' Lower the depth input size, the supersample factor or the target '
                        'resolution, or select a lighter depth backbone.')
        report(traceback.format_exc())
        progress.publish(phase='Failed', percent=100.0)
        return {'error': {'code': code, 'message': message}}


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    # The protocol reserves stdout for exactly one JSON value. Upstream packages print
    # notices such as "xFormers not available" on import, so stdout is pointed at stderr
    # for the whole run and only restored to write the answer.
    answer = sys.stdout
    sys.stdout = sys.stderr
    try:
        payload = main()
    except Exception as error:  # noqa: BLE001
        report(traceback.format_exc())
        payload = {'error': {'code': 'WorkerFailure',
                             'message': '{}: {}'.format(type(error).__name__, error)}}
    finally:
        sys.stdout = answer
    json.dump(payload, sys.stdout, allow_nan=False)
    sys.stdout.flush()
