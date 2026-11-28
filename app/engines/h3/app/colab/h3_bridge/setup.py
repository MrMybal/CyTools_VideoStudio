"""Colab start-up: engine install, bridge process, tunnel and connection string.

Called from the notebook cells. Each step prints what it does and how long it took, and
fails with a sentence the user can act on. Nothing here asks for a password: the tunnel
is an anonymous Cloudflare quick tunnel by default (ngrok if a token is stored in the
Colab secrets), and the bridge token is random for every session.
"""
import base64
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

COMFY_REPOSITORY = 'https://github.com/Comfy-Org/ComfyUI.git'
COMFY_TAG = 'v0.37.0'
COMFY_COMMIT = '73c9bad4d21e7addbe1d13bc92eee0f1431b017d'
try:  # an engine staged in the Tool's Updates tab travels in overrides.json
    _engine = (json.loads((Path(__file__).with_name('overrides.json')).read_text(encoding='utf-8')) or {}).get('engine')
    if _engine:
        COMFY_TAG, COMFY_COMMIT = _engine['tag'], _engine['commit']
except (OSError, ValueError, KeyError):
    pass
# Multi-segment films: Timeline Director (GPL-3.0) pinned, plus this Tool's CyTools H3 Film nodes,
# whose sources travel inside the notebook (comfy_nodes/).
TIMELINE_DIRECTOR_REPOSITORY = 'https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector.git'
TIMELINE_DIRECTOR_COMMIT = 'a81f13b8af4a162467cec4dc377f40b7354d7ffc'
FILM_NODES = 'ComfyUI-CyTools-H3Film'
CLOUDFLARED_URL ='https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'
TORCH_CU130_INDEX = 'https://download.pytorch.org/whl/cu130'


def say(message):
    print(time.strftime('[%H:%M:%S] ') + message, flush=True)


def run(command, **kwargs):
    say('$ ' + ' '.join(str(c) for c in command))
    subprocess.run([str(c) for c in command], check=True, **kwargs)


def gpus():
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version,compute_cap',
                                       '--format=csv,noheader,nounits'], text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        name, memory, driver, capability = [x.strip() for x in line.split(',')]
        rows.append({'name': name, 'vram_gib': float(memory) / 1024, 'driver': driver, 'capability': capability})
    return rows


def check_gpu():
    found = gpus()
    if not found:
        raise SystemExit('No GPU in this runtime. Runtime > Change runtime type > pick a GPU (A100, L4, H100...).')
    for gpu in found:
        say(f'GPU {gpu["name"]} - {gpu["vram_gib"]:.0f} GiB - driver {gpu["driver"]} - sm {gpu["capability"]}')
    return found


def torch_cuda():
    try:
        return subprocess.check_output([sys.executable, '-c', 'import torch;print(torch.version.cuda or "")'],
                                       text=True).strip()
    except subprocess.CalledProcessError:
        return ''


def ensure_torch(policy='auto'):
    """int8 convrot kernels need a CUDA 13 PyTorch; Colab may still ship CUDA 12."""
    current = torch_cuda()
    say(f'PyTorch CUDA: {current or "none"} (policy {policy})')
    if policy == 'keep':
        return current
    major = int((current or '0').split('.')[0] or 0)
    driver = gpus()[0]['driver'] if gpus() else '0'
    driver_major = int(driver.split('.')[0] or 0)
    if major >= 13:
        return current
    if driver_major < 580:
        say(f'Driver {driver} cannot run CUDA 13: keeping PyTorch {current}; the fp8 weights will be used.')
        return current
    if policy in ('auto', 'cu130'):
        started = time.time()
        run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'torch', 'torchvision', 'torchaudio',
             '--index-url', TORCH_CU130_INDEX])
        say(f'PyTorch CUDA 13 installed in {time.time() - started:.0f} s.')
    return torch_cuda()


def install_comfyui(root='/content/ComfyUI', sage_attention=True):
    root = Path(root)
    started = time.time()
    if not (root / '.git').is_dir():
        run(['git', 'clone', '--depth', '1', '--branch', COMFY_TAG, COMFY_REPOSITORY, root])
    head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if head != COMFY_COMMIT:
        raise SystemExit(f'ComfyUI {COMFY_TAG} resolved to {head}, expected {COMFY_COMMIT}. Delete {root} and retry.')
    requirements = root / 'requirements.txt'
    filtered = root / 'requirements.cytools.txt'
    # Keep the PyTorch chosen above: ComfyUI lists torch without a version.
    filtered.write_text(''.join(line for line in requirements.read_text().splitlines(True)
                                if not re.match(r'^(torch|torchvision|torchaudio)\s*$', line.strip())))
    run([sys.executable, '-m', 'pip', 'install', '-q', '-r', filtered])
    run([sys.executable, '-m', 'pip', 'install', '-q', 'aiohttp', 'pillow'])
    sage = False
    if sage_attention:
        try:
            run([sys.executable, '-m', 'pip', 'install', '-q', 'sageattention==1.0.6'])
            subprocess.run([sys.executable, '-c', 'import sageattention'], check=True)
            sage = True
        except subprocess.CalledProcessError:
            say('SageAttention unavailable on this runtime: PyTorch attention is used instead.')
    say(f'ComfyUI {COMFY_TAG} ready in {time.time() - started:.0f} s.')
    return sage


def install_film_nodes(root='/content/ComfyUI', sources='/content/cytools_h3_bridge/comfy_nodes'):
    """Timeline Director at its pinned commit and the CyTools H3 Film nodes, in custom_nodes/.
    Returns an error sentence instead of raising: plain generations work without them."""
    started = time.time()
    custom = Path(root) / 'custom_nodes'
    target = custom / 'ComfyUI-MiniMaxH3-TimelineDirector'
    try:
        if not (target / '.git').is_dir():
            run(['git', 'clone', '--quiet', TIMELINE_DIRECTOR_REPOSITORY, target])
        head = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
        if head != TIMELINE_DIRECTOR_COMMIT:
            run(['git', '-C', target, 'fetch', '--quiet', 'origin', TIMELINE_DIRECTOR_COMMIT])
            run(['git', '-C', target, 'checkout', '--quiet', TIMELINE_DIRECTOR_COMMIT])
        head = subprocess.check_output(['git', '-C', str(target), 'rev-parse', 'HEAD'], text=True).strip()
        if head != TIMELINE_DIRECTOR_COMMIT:
            return f'Timeline Director is at {head}, expected {TIMELINE_DIRECTOR_COMMIT}.'
        source = Path(sources) / FILM_NODES
        if not (source / '__init__.py').is_file():
            return f'The CyTools H3 Film node sources are missing from {source}.'
        destination = custom / FILM_NODES
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns('tests', '__pycache__'))
        if not shutil.which('ffmpeg'):
            run([sys.executable, '-m', 'pip', 'install', '-q', 'imageio-ffmpeg'])
    except (OSError, subprocess.CalledProcessError) as exc:
        return f'Film nodes not installed: {exc}'
    say(f'Film nodes ready (Timeline Director {TIMELINE_DIRECTOR_COMMIT[:7]}) in {time.time() - started:.0f} s.')
    return ''


def mount_drive():
    from google.colab import drive  # only on Colab
    drive.mount('/content/drive')
    return Path('/content/drive/MyDrive')


def restore_from_drive(drive_models, models_dir):
    """Copy a previous session's weights back from Drive (faster than nothing, slower than HF)."""
    drive_models, models_dir = Path(drive_models), Path(models_dir)
    if not drive_models.is_dir():
        return 0
    copied = 0
    for source in drive_models.rglob('*.safetensors'):
        target = models_dir / source.relative_to(drive_models)
        if target.is_file() and target.stat().st_size == source.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        say(f'Restoring {source.name} from Drive ({source.stat().st_size / 1024 ** 3:.1f} GiB)')
        shutil.copyfile(source, target)
        for sidecar in ('.verified',):
            companion = source.with_name(source.name + sidecar)
            if companion.is_file():
                shutil.copyfile(companion, target.with_name(target.name + sidecar))
        copied += 1
    return copied


def save_to_drive(models_dir, drive_models):
    models_dir, drive_models = Path(models_dir), Path(drive_models)
    for source in models_dir.rglob('*.safetensors'):
        if not source.with_name(source.name + '.verified').is_file():
            continue
        target = drive_models / source.relative_to(models_dir)
        if target.is_file() and target.stat().st_size == source.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        say(f'Copying {source.name} to Drive')
        shutil.copyfile(source, target)
        shutil.copyfile(source.with_name(source.name + '.verified'), target.with_name(target.name + '.verified'))


def start_bridge(package_parent, comfy_root, work_dir, models_dir, token, profile='auto', sage=False,
                 license_confirmed=False, port=8765, connections=8, skip_hash=False, extra=()):
    log = Path(work_dir) / 'logs' / 'bridge-stdout.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-m', 'h3_bridge.server', '--work-dir', work_dir, '--models-dir', models_dir,
               '--comfy-root', comfy_root, '--comfy-python', sys.executable, '--comfy-revision', COMFY_COMMIT,
               '--port', str(port), '--profile', profile, '--connections', str(connections), *extra]
    if sage:
        command.append('--sage-attention')
    if license_confirmed:
        command.append('--license-confirmed')
    if skip_hash:
        command.append('--skip-hash')
    env = dict(os.environ, CYTOOLS_H3_TOKEN=token, PYTHONPATH=str(package_parent))
    process = subprocess.Popen([str(c) for c in command], stdout=open(log, 'ab'), stderr=subprocess.STDOUT, env=env,
                               cwd=str(package_parent))
    deadline = time.time() + 1200
    while time.time() < deadline:
        if process.poll() is not None:
            raise SystemExit('The bridge stopped. Last log lines:\n' + tail(log))
        try:
            request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/health',
                                             headers={'Authorization': 'Bearer ' + token})
            with urllib.request.urlopen(request, timeout=5) as response:
                health = json.load(response)
                states = [i['state'] for i in health['engine']['instances']]
                if states and all(s in ('ready', 'failed') for s in states):
                    say(f'Bridge {health["bridgeVersion"]} up - profile {health["profile"]["name"]} - engines {states}')
                    for note in health['profile'].get('notes', []):
                        say('Note: ' + note)
                    return process, health
        except OSError:
            pass
        time.sleep(3)
    raise SystemExit('The bridge did not become ready in 20 minutes. Last log lines:\n' + tail(log))


def tail(path, lines=40):
    try:
        return '\n'.join(Path(path).read_text(errors='replace').splitlines()[-lines:])
    except OSError:
        return ''


def start_tunnel(port=8765, ngrok_token='', work_dir='/content/cytools_h3'):
    """Return (public https URL, process)."""
    log = Path(work_dir) / 'logs' / 'tunnel.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    if ngrok_token:
        run([sys.executable, '-m', 'pip', 'install', '-q', 'pyngrok'])
        from pyngrok import conf, ngrok
        conf.get_default().auth_token = ngrok_token
        tunnel = ngrok.connect(port, 'http', bind_tls=True)
        return tunnel.public_url, None
    binary = Path('/content/cloudflared')
    if not binary.is_file():
        say('Downloading cloudflared')
        urllib.request.urlretrieve(CLOUDFLARED_URL, binary)
        binary.chmod(0o755)
    process = subprocess.Popen([str(binary), 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{port}'],
                               stdout=open(log, 'ab'), stderr=subprocess.STDOUT)
    deadline = time.time() + 90
    while time.time() < deadline:
        match = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', log.read_text(errors='replace'))
        if match:
            return match.group(0), process
        if process.poll() is not None:
            break
        time.sleep(1)
    raise SystemExit('The Cloudflare tunnel did not start. Retry the cell, or store an NGROK_TOKEN secret.\n' + tail(log))


def connection_string(url, token):
    payload = json.dumps({'url': url.rstrip('/'), 'token': token, 'v': 1}, separators=(',', ':'))
    return 'cyh3:' + base64.urlsafe_b64encode(payload.encode()).decode().rstrip('=')


def new_token():
    return secrets.token_urlsafe(32)


def install_models(port, token, include_control=True, include_turbo=False, include_film=False):
    body = json.dumps({'licenseConfirmed': True, 'includeControl': include_control,
                       'includeTurbo': include_turbo, 'includeFilm': include_film}).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/models/install', data=body, method='POST',
                                     headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def watch(port, token, bridge, tunnel, drive_models=None, models_dir=None, interval=60):
    """Keep the cell busy (Colab keeps busy runtimes) and print a one-line status."""
    saved = False
    while True:
        if bridge.poll() is not None:
            raise SystemExit('The bridge stopped. Re-run the start cell.')
        if tunnel is not None and tunnel.poll() is not None:
            raise SystemExit('The tunnel stopped. Re-run the start cell and paste the new connection string.')
        try:
            request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/models',
                                             headers={'Authorization': 'Bearer ' + token})
            with urllib.request.urlopen(request, timeout=10) as response:
                models = json.load(response)
            request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/health',
                                             headers={'Authorization': 'Bearer ' + token})
            with urllib.request.urlopen(request, timeout=10) as response:
                health = json.load(response)
            installer = models['installer']
            line = f'queue {health["queue"]["waiting"]} waiting / {health["queue"]["running"]} running'
            if installer['running']:
                line += (f' | installing {installer["doneBytes"] / 1024 ** 3:.1f}/'
                         f'{installer["totalBytes"] / 1024 ** 3:.1f} GiB at '
                         f'{installer["speedBytesPerSecond"] / 1024 ** 2:.0f} MiB/s')
            elif installer.get('error'):
                line += ' | install: ' + installer['error']
            say(line)
            if drive_models and models_dir and not installer['running'] and installer.get('finishedAt') and not saved:
                save_to_drive(models_dir, drive_models)
                saved = True
        except OSError as exc:
            say(f'status unavailable: {exc}')
        time.sleep(interval)
