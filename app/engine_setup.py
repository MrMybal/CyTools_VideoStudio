"""Install optional VideoStudio runtime components from the Components tab."""
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
import shutil
import sys
from pathlib import Path

from cytools_core.storage import RuntimeLock

import model_setup
from engine_store import activate, worker_environment
from studio_settings import APP, ROOT, load

DEPTH_ENGINES = ('video-depth-anything', 'stereocrafter', 'stereopilot')
PROMPT_PROVIDERS = ('openai', 'openrouter', 'anthropic', 'mistral', 'groq', 'deepseek', 'openai-compatible')
STEREO_TORCH = {'cpu': 'https://download.pytorch.org/whl/cpu',
                'cu128': 'https://download.pytorch.org/whl/cu128',
                'cu130': 'https://download.pytorch.org/whl/cu130'}
GAUSSIAN_RUNTIME = ('opencv-python-headless==4.11.0.86', 'numpy==1.26.4',
                    'scipy==1.15.3', 'pycolmap==3.12.6', 'plyfile==1.1.2',
                    'gsplat==1.5.3', 'ninja==1.13.0', 'imageio==2.37.0',
                    'imageio-ffmpeg==0.6.0', 'tqdm==4.67.1', 'einops==0.8.1',
                    'huggingface-hub==0.34.4', 'diffusers==0.35.1',
                    'transformers==4.49.0', 'accelerate==1.10.1',
                    'safetensors==0.6.2', 'truststore==0.10.4', 'easydict==1.13')


def nvidia_runtime(root):
    name = '_videostudio_rtx'
    if name not in sys.modules:
        location = root / 'rtxvsr/__init__.py'
        spec = spec_from_file_location(name, location, submodule_search_locations=[str(location.parent)])
        module = module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    from _videostudio_rtx import runtime
    return runtime


def install_nvidia(group, accepted, cancellation, progress):
    if not accepted:
        raise ValueError('Confirm the component licenses first.')
    if os.name != 'nt':
        raise ValueError('This optional bundle requires Windows.')
    root = activate('nvidia')
    runtime = nvidia_runtime(root)
    catalog = runtime.catalog()
    specs = [catalog[key] for key in runtime.GROUPS[group]]
    location = runtime.runtime_root()
    location.mkdir(parents=True, exist_ok=True)
    lock = RuntimeLock(location / 'install.lock')
    try:
        total = sum(spec['bytes'] for spec in specs)
        completed = 0
        for spec in specs:
            cancellation.check()
            if not runtime.installed(spec):
                archive = runtime.download(spec, location / 'downloads', cancellation.event,
                                           lambda done: progress(completed + done, total))
                runtime.install_archive(spec, archive, location, cancellation.event)
            completed += spec['bytes']
            progress(completed, total)
    finally:
        lock.close()
    return 'Component installation ready'


def stereo_packs():
    source = APP / 'engines/stereo/app/model_catalog.json'
    return {row['id']: row for row in json.loads(source.read_text('utf-8'))['packs']}


def install_stereo(action, selection, build, settings, accepted, cancellation, _progress):
    if not accepted:
        raise ValueError('Confirm the component licenses first.')
    root = activate('stereo')
    log = root / 'install.log'
    environment = worker_environment(settings)
    lock = RuntimeLock(root / 'install.lock')
    try:
        if action == 'engine-install' and selection in DEPTH_ENGINES:
            engines = tuple(dict.fromkeys(('video-depth-anything', selection)))
            environment['VIDEOSTUDIO_STEREO_TORCH_INDEX'] = STEREO_TORCH[build]
            command = [action, *engines]
        elif action == 'models' and selection in stereo_packs():
            command = [action, selection]
        else:
            raise ValueError('Unknown depth component.')
        model_setup.run_setup([sys.executable, '-B', root / 'app/maintenance.py', *command],
                              cancellation, log, root, env=environment)
    finally:
        lock.close()
    return 'Component installation ready'


def git_checkout(source, url, revision, run):
    source.parent.mkdir(parents=True, exist_ok=True)
    if not (source / '.git').is_dir():
        run(['git', 'clone', '--filter=blob:none', url, source])
    run(['git', '-C', source, 'checkout', '--detach', revision])


def install_gaussian(action, settings, accepted, source_file, cancellation, _progress):
    if not accepted:
        raise ValueError('Confirm the component licenses first.')
    root = activate('gaussian')
    source = root / 'app'
    log = root / 'install.log'
    environment = worker_environment(settings)

    def executable(name):
        return root / 'runtime' / name / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')

    def run(command):
        cancellation.check()
        model_setup.run_setup(command, cancellation, log, root, env=environment)

    python = executable('reconstruction-python')
    lock = RuntimeLock(root / 'install.lock')
    try:
        if action == 'reconstruction':
            if not python.is_file():
                run([sys.executable, '-m', 'venv', python.parent.parent])
            index = 'https://download.pytorch.org/whl/cu124'
            run([python, '-m', 'pip', 'install', 'torch==2.5.1', 'torchvision==0.20.1', '--index-url', index])
            platform = 'win_amd64' if os.name == 'nt' else 'linux'
            wheel = next((path for path in (ROOT / 'runtime/packages').glob('cytools_core-0.14.2-*.whl')
                          if platform in path.name), None)
            if not wheel:
                raise FileNotFoundError('The platform CyToolsCore wheel is missing from runtime/packages.')
            run([python, '-m', 'pip', 'install', wheel, *GAUSSIAN_RUNTIME])
            if os.name == 'nt':
                run([python, source / 'patch_gsplat_windows.py'])
            run([python, '-c', 'import cytools_core,cv2,torch,gsplat,pycolmap'])
            receipt = python.parent.parent / 'installed.json'
            receipt.write_text(json.dumps({'torch': '2.5.1', 'cuda': '12.4'}), 'utf-8')
        elif action in ('depth', 'inpaint'):
            runner = python if python.is_file() else sys.executable
            if action == 'inpaint' and not python.is_file():
                raise FileNotFoundError('Install the Gaussian reconstruction runtime first.')
            run([runner, source / 'install_models.py', action])
        elif action in ('sharp-runtime', 'sharp-model'):
            if action == 'sharp-runtime':
                uv_runtime = root / 'runtime/setup-python'
                uv_python = uv_runtime / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
                if not uv_python.is_file():
                    run([sys.executable, '-m', 'venv', uv_runtime])
                run([uv_python, '-m', 'pip', 'install', 'uv'])
                environment['VIDEOSTUDIO_UV'] = str(uv_python.with_name('uv.exe' if os.name == 'nt' else 'uv'))
            run([sys.executable, source / 'sharp_maintenance.py', action.split('-', 1)[1], '--accept-license'])
        elif action in ('c4g-runtime', 'c4g-model'):
            if action == 'c4g-runtime' and not python.is_file():
                raise FileNotFoundError('Install the Gaussian reconstruction runtime first.')
            runner = python if action == 'c4g-runtime' else sys.executable
            run([runner, source / 'c4g_maintenance.py', action.split('-', 1)[1], '--accept-license'])
        elif action in ('4d-runtime', '4d-model', '4d-smplx'):
            four_python = executable('4danyone-python')
            if action == '4d-runtime':
                catalog = json.loads((source / '4danyone-catalog.json').read_text('utf-8'))['source']
                checkout = root / 'runtime/sources/4DAnyone'
                git_checkout(checkout, catalog['url'], catalog['revision'], run)
                run(['git', '-C', checkout, 'submodule', 'update', '--init', '--recursive'])
                if not four_python.is_file():
                    run([sys.executable, '-m', 'venv', four_python.parent.parent])
                run([four_python, '-m', 'pip', 'install', '--index-url',
                     'https://download.pytorch.org/whl/cu128', 'torch==2.8.0', 'torchvision==0.23.0'])
                run([four_python, '-m', 'pip', 'install', '-r', source / 'requirements-4danyone-lock.txt'])
                if os.name == 'nt':
                    run([four_python, source / 'patch_4danyone_windows.py'])
                run([four_python, source / 'four_d_anyone.py', 'status'])
            elif not four_python.is_file():
                raise FileNotFoundError('Install the 4DAnyone runtime first.')
            elif action == '4d-model':
                run([four_python, source / 'four_d_anyone.py', 'download-public'])
            elif Path(source_file).is_file():
                run([four_python, source / 'four_d_anyone.py', 'install-smplx', source_file])
            else:
                raise ValueError('Select the licensed SMPL-X file.')
        else:
            raise ValueError('Unknown Gaussian component.')
    finally:
        lock.close()
    return 'Component installation ready'


def h3_settings(action, value, cancellation, _progress):
    root = activate('h3')
    environment = worker_environment(load())
    setup = APP / 'engine_h3_setup.py'
    model_setup.run_setup([sys.executable, '-B', setup, root, action], cancellation, root / 'install.log',
                          root, env=environment, input_bytes=json.dumps(value).encode('utf-8'))
    return 'MiniMax H3 settings saved'


def export_h3_notebook(folder):
    source = next((APP / 'engines/h3').rglob('*.ipynb'))
    target = Path(folder) / 'VideoStudio_H3_Compute.ipynb'
    with source.open('rb') as notebook, target.open('xb') as output:
        shutil.copyfileobj(notebook, output)
    return target

