"""Bind the isolated GPU worker to VideoStudio jobs without importing Torch."""
from pathlib import Path

from cytools_core import CyToolError

from backend_adapter import run_exchange
from restoration_spec import GIB, MODEL_SUFFIXES, STAGES, params
from studio_settings import APP, binary, restoration_python


def interpreter(settings):
    python = restoration_python(settings)
    if python is None:
        raise CyToolError('MissingDependency', 'Install or link the GPU restoration environment in Components.',
                          recoverable=True)
    return python


def validate(settings, p):
    interpreter(settings)
    try:
        p = params(p)
    except ValueError as error:
        raise CyToolError('InvalidParameters', str(error)) from error
    for name in ('ffmpeg', 'ffprobe'):
        if not binary(name, settings):
            raise CyToolError('MissingDependency', f'Configure {name} in Components.')
    for key in STAGES:
        if p[key]:
            from shared_models import assets
            value = p[key]
            resolved = assets.shared_file(value.removeprefix('sha256:')) if value.startswith('sha256:') else None
            if resolved is not None:
                p[key] = str(resolved)
            path = Path(p[key]).expanduser()
            if not path.is_absolute() or path.suffix.lower() not in MODEL_SUFFIXES or not path.is_file():
                raise CyToolError('MissingModel', f'{key} needs an existing absolute path to a compatible model.')
    return p


def estimate(settings, p, system):
    p = validate(settings, p)
    source = Path(p['source']).expanduser()
    size = source.stat().st_size if source.is_file() else 0
    weight_bytes = sum(Path(p[role]).expanduser().stat().st_size for role in STAGES if p[role])
    resources = {
        'ramBytes': max(GIB, min(8 * GIB, 2 * weight_bytes + GIB)),
        'diskBytes': max(256 * 1024 ** 2, size * (2 if p['frame_limit'] else 3)),
        'cpuThreads': min(p['threads'], system['cpuThreads']),
    }
    # The Core detects NVIDIA VRAM via its host inventory. Other accelerators
    # have a runtime budget from PyTorch and still share the exclusive group.
    if p['device'] in ('auto', 'cuda'):
        gpu = next((gpu for gpu in system['gpus'] if gpu['id'] == str(p['gpu_index'])
                    and gpu['vendor'].lower() == 'nvidia'), None)
        if gpu and gpu['vramFreeBytes']:
            resources['vramBytes'] = {gpu['id']: int(gpu['vramFreeBytes'] * p['vram_fraction'])}
    return resources


def execute(context, settings, p):
    p = validate(settings, p)
    destination = context.path('outputs/restoration.json').parent
    result = run_exchange(context, [str(interpreter(settings)), '-B', str(APP/'restoration_worker.py'), 'exchange'],
                          'GPU restoration', {'parameters': p, 'output': str(destination),
                                             'ffmpeg': binary('ffmpeg', settings), 'ffprobe': binary('ffprobe', settings)})
    target = result['device']
    context.log(f"{target['backend']} · {target['name']} · {result['processing_fps']} frames/s · "
                f"batch {result['batch_size']} · tile {result['tile_size']} · {result['memory_retries']} memory retries")
    if target['backend'] == 'cuda' and result['peak_allocated_bytes'] is not None:
        context.observe_resources({'vramBytes': {str(target['index']): result['peak_allocated_bytes']}},
                                  profile={'engine': 'pytorch-restoration', 'batchSize': result['batch_size']})
    return result


def devices(context, settings, _params):
    return run_exchange(context, [str(interpreter(settings)), '-B', str(APP/'restoration_worker.py'), 'exchange'],
                        'GPU restoration', {'mode': 'devices'})
