"""Embedded ComfyUI engine (mode A): private clone, private Python, owned server process.

The engine is never imported into the Tool process. Its server runs as a child process whose
lifetime is owned here, so the runtime can stop it through the worker release contract.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import requests

from config import ROOT, DATA, read_json, write_json, model_roots, models_dir

ENGINE = ROOT / 'runtime/ComfyUI'
ENGINE_PYTHON = ROOT / ('runtime/comfy-python/Scripts/python.exe' if os.name == 'nt' else 'runtime/comfy-python/bin/python')
ENGINE_BASE = ROOT / 'runtime/comfy-base'
ENGINE_STATE = ROOT / 'runtime/engine.json'
SERVER_LOG = DATA / 'logs/comfy-server.log'
CUSTOM_NODES = ENGINE_BASE / 'custom_nodes'


class Cancelled(Exception): pass


def run_logged(command, *, cwd=None, log=None, cancel=None, env=None, timeout=None):
    """Run a subprocess, forwarding output lines to log(); cancel() raises to stop it."""
    if log: log('$ ' + ' '.join(str(c) for c in command))
    environment = dict(os.environ); environment.update({'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8', 'GIT_TERMINAL_PROMPT': '0', 'PIP_DISABLE_PIP_VERSION_CHECK': '1'})
    if env: environment.update(env)
    process = subprocess.Popen([str(c) for c in command], cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace', env=environment,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    lines, started = [], time.monotonic()
    def reader():
        for line in process.stdout:
            line = line.rstrip('\r\n'); lines.append(line)
            if log and line.strip(): log(line[:2000])
    thread = threading.Thread(target=reader, daemon=True); thread.start()
    try:
        while process.poll() is None:
            if cancel:
                try: cancel()
                except BaseException:
                    terminate(process); raise
            if timeout and time.monotonic() - started > timeout: terminate(process); raise TimeoutError('Command timed out: ' + command[0])
            time.sleep(0.2)
    finally: thread.join(timeout=5)
    if process.returncode: raise RuntimeError(f'{Path(str(command[0])).name} failed with exit code {process.returncode}: ' + '\n'.join(lines[-8:]))
    return '\n'.join(lines)


def terminate(process):
    try:
        parent = psutil.Process(process.pid); children = parent.children(recursive=True)
        for child in children:
            try: child.terminate()
            except psutil.NoSuchProcess: pass
        if process.poll() is None: process.terminate()
        _, alive = psutil.wait_procs(children, timeout=3)
        for child in alive:
            try: child.kill()
            except psutil.NoSuchProcess: pass
    except psutil.NoSuchProcess: pass
    try: process.wait(timeout=5)
    except subprocess.TimeoutExpired: process.kill(); process.wait()


def engine_state():
    state = read_json(ENGINE_STATE, {}) or {}
    state['engineInstalled'] = (ENGINE / 'main.py').is_file()
    state['pythonInstalled'] = ENGINE_PYTHON.is_file()
    version = ''
    try: version = re.search(r'__version__\s*=\s*"([^"]+)"', (ENGINE / 'comfyui_version.py').read_text('utf-8')).group(1)
    except (OSError, AttributeError): pass
    state['version'] = version
    state['engineDir'] = str(ENGINE); state['python'] = str(ENGINE_PYTHON); state['customNodesDir'] = str(CUSTOM_NODES)
    return state


def git(args, cwd=None, log=None, cancel=None):
    return run_logged(['git', *args], cwd=cwd, log=log, cancel=cancel, timeout=3600)


def latest_release_tag(repository):
    match = re.search(r'github\.com[/:]([^/]+/[^/.]+)', repository)
    if not match: raise ValueError('Only GitHub engine repositories can resolve a latest release')
    response = requests.get('https://api.github.com/repos/' + match.group(1) + '/releases/latest', headers={'User-Agent': 'CyTools-ComfyFlow'}, timeout=30)
    response.raise_for_status()
    return response.json()['tag_name']


def uv_executable():
    return shutil.which('uv')


def pip_command(python):
    """pip invocation for a private environment; uv-created venvs carry no pip module."""
    uv = uv_executable()
    if uv: return [uv, 'pip', 'install', '--python', str(python)]
    return [str(python), '-m', 'pip', 'install', '--disable-pip-version-check']


def python_launcher():
    if os.name == 'nt':
        for version in ('3.12', '3.13', '3.11'):
            try:
                out = subprocess.run(['py', '-' + version, '-c', 'import sys;print(sys.executable)'], capture_output=True, text=True, timeout=30)
                if out.returncode == 0 and out.stdout.strip(): return [out.stdout.strip()]
            except (OSError, subprocess.TimeoutExpired): continue
        return [sys.executable]
    for name in ('python3.12', 'python3.13', 'python3.11', 'python3'):
        found = shutil.which(name)
        if found: return [found]
    return [sys.executable]


def install_engine(settings, *, log, cancel=None, progress=None, ref=''):
    """Clone/checkout ComfyUI and build its private environment. Long; run inside a job."""
    embedded = settings['embedded']; repository = embedded.get('engineRepository') or 'https://github.com/Comfy-Org/ComfyUI.git'
    if not re.fullmatch(r'https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(\.git)?', repository): raise ValueError('Engine repository must be an https GitHub URL')
    ref = ref or embedded.get('engineRef') or ''
    if not ref:
        ref = latest_release_tag(repository); log('Latest engine release: ' + ref)
    if progress: progress(2, 'Resolving engine revision ' + ref)
    ENGINE.parent.mkdir(parents=True, exist_ok=True)
    previous = read_json(ENGINE_STATE, {}) or {}
    if not (ENGINE / '.git').is_dir():
        if ENGINE.exists(): raise RuntimeError(f'{ENGINE} exists but is not a git checkout; move it away first')
        git(['clone', '--filter=blob:none', repository, str(ENGINE)], log=log, cancel=cancel)
    else:
        git(['fetch', '--tags', '--force', 'origin'], cwd=ENGINE, log=log, cancel=cancel)
    if progress: progress(15, 'Checking out ' + ref)
    git(['checkout', '--force', ref], cwd=ENGINE, log=log, cancel=cancel)
    commit = git(['rev-parse', 'HEAD'], cwd=ENGINE).strip()
    if progress: progress(20, 'Creating the private Python environment')
    venv = ENGINE_PYTHON.parents[1]
    uv = uv_executable()
    if not ENGINE_PYTHON.is_file():
        if uv: run_logged([uv, 'venv', '--python', '3.12', str(venv)], log=log, cancel=cancel)
        else: run_logged([*python_launcher(), '-m', 'venv', str(venv)], log=log, cancel=cancel)
    pip = pip_command(ENGINE_PYTHON)
    if uv: run_logged(pip + ['pip', 'setuptools', 'wheel'], log=log, cancel=cancel, timeout=1800)
    torch_index = embedded.get('torchIndex') or ''
    if progress: progress(25, 'Installing PyTorch' + (' from ' + torch_index if torch_index else ''))
    torch_args = ['torch', 'torchvision', 'torchaudio'] + (['--index-url', torch_index] if torch_index else [])
    run_logged(pip + torch_args, log=log, cancel=cancel, timeout=7200)
    if progress: progress(70, 'Installing engine requirements')
    run_logged(pip + ['-r', str(ENGINE / 'requirements.txt')], log=log, cancel=cancel, timeout=7200)
    for folder in (ENGINE_BASE, CUSTOM_NODES, DATA / 'comfy/input', DATA / 'comfy/output', DATA / 'comfy/temp', DATA / 'comfy/user', models_dir(settings)):
        folder.mkdir(parents=True, exist_ok=True)
    state = {'repository': repository, 'ref': ref, 'commit': commit, 'previousCommit': previous.get('commit', ''), 'previousRef': previous.get('ref', ''),
             'torchIndex': torch_index, 'installedAt': time.strftime('%Y-%m-%dT%H:%M:%S'), 'python': str(ENGINE_PYTHON), 'uv': bool(uv)}
    write_json(ENGINE_STATE, state)
    if progress: progress(100, 'Engine installed')
    return engine_state()


def rollback_engine(*, log, cancel=None):
    state = read_json(ENGINE_STATE, {}) or {}
    if not state.get('previousCommit'): raise ValueError('No previous engine revision recorded')
    git(['checkout', '--force', state['previousCommit']], cwd=ENGINE, log=log, cancel=cancel)
    state['commit'], state['previousCommit'] = state['previousCommit'], state['commit']
    state['ref'], state['previousRef'] = state.get('previousRef', ''), state.get('ref', '')
    write_json(ENGINE_STATE, state)
    return engine_state()


def write_extra_model_paths(settings):
    roots = [r for r in model_roots(settings) if r.resolve() != models_dir(settings).resolve()]
    lines = []
    for index, root in enumerate(roots):
        root = root.resolve()
        categories = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith('.'))
        if not categories: continue
        lines.append(f'cyflow_shared_{index}:'); lines.append(f'    base_path: {json.dumps(str(root))}')
        lines.append('    is_default: false')
        for category in categories: lines.append(f'    {category}: {category}/')
    path = ENGINE_BASE / 'extra_model_paths.yaml'; ENGINE_BASE.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path, len(roots)


class EmbeddedServer:
    """Owned ComfyUI server process. Registered as a runtime worker for release semantics."""
    def __init__(self, settings_getter):
        self.settings_getter = settings_getter; self.process = None; self.state = 'Stopped'; self.last_response = None
        self._lock = threading.RLock(); self.log_handle = None; self.error = ''

    @property
    def url(self): return 'http://127.0.0.1:%d' % int(self.settings_getter()['embedded'].get('port') or 8199)

    def alive(self): return bool(self.process and self.process.poll() is None)

    def health(self):
        with self._lock:
            return {'state': self.state, 'pid': self.process.pid if self.process else None, 'alive': self.alive(),
                    'lastResponseMonotonic': self.last_response, 'heartbeatSupported': False, 'url': self.url, 'error': self.error}

    def start(self, *, wait=240, log=None, cancel=None):
        with self._lock:
            if self.alive():
                if self.state == 'Ready': return self.url
            else: self.process = None
            state = engine_state()
            if not state['engineInstalled'] or not state['pythonInstalled']: raise RuntimeError('The embedded ComfyUI engine is not installed. Install it from the Server tab.')
            settings = self.settings_getter(); embedded = settings['embedded']
            extra, count = write_extra_model_paths(settings)
            for folder in (CUSTOM_NODES, DATA / 'comfy/input', DATA / 'comfy/output', DATA / 'comfy/temp', DATA / 'comfy/user', models_dir(settings)): folder.mkdir(parents=True, exist_ok=True)
            command = [str(ENGINE_PYTHON), str(ENGINE / 'main.py'), '--listen', '127.0.0.1', '--port', str(embedded.get('port') or 8199),
                       '--base-directory', str(ENGINE_BASE), '--models-directory', str(models_dir(settings)),
                       '--input-directory', str(DATA / 'comfy/input'), '--output-directory', str(DATA / 'comfy/output'),
                       '--temp-directory', str(DATA / 'comfy/temp'), '--user-directory', str(DATA / 'comfy/user'), '--disable-auto-launch']
            if count: command += ['--extra-model-paths-config', str(extra)]
            if embedded.get('device') == 'cpu': command.append('--cpu')
            command += [str(a) for a in embedded.get('extraArgs', []) if isinstance(a, str) and a.startswith('--')]
            SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
            self.log_handle = SERVER_LOG.open('a', encoding='utf-8')
            self.log_handle.write('\n=== ' + time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + ' '.join(command) + '\n'); self.log_handle.flush()
            environment = dict(os.environ); environment.update({'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'})
            self.process = subprocess.Popen(command, cwd=str(ENGINE), stdout=self.log_handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                            env=environment, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.state = 'Starting'; self.error = ''
            if log: log('Embedded ComfyUI starting on ' + self.url + ' (pid %d)' % self.process.pid)
        started = time.monotonic()
        while time.monotonic() - started < wait:
            if cancel: cancel()
            if not self.alive():
                self.state = 'Failed'; self.error = 'Server exited early; see ' + str(SERVER_LOG)
                raise RuntimeError(self.error + '\n' + tail(SERVER_LOG))
            try:
                if requests.get(self.url + '/system_stats', timeout=2).status_code == 200:
                    with self._lock: self.state = 'Ready'; self.last_response = time.monotonic()
                    if log: log('Embedded ComfyUI ready')
                    return self.url
            except requests.RequestException: pass
            time.sleep(1)
        self.stop(); self.state = 'Failed'; self.error = 'Server did not answer within %d s' % wait
        raise RuntimeError(self.error + '\n' + tail(SERVER_LOG))

    def stop(self):
        with self._lock:
            process = self.process
            if process is not None:
                self.state = 'Stopping'
                terminate(process)
                self.process = None
            if self.log_handle:
                try: self.log_handle.close()
                except OSError: pass
                self.log_handle = None
            self.state = 'Stopped'

    def release(self, level):
        if level in ('Worker', 'All'): self.stop()
        elif level == 'Model':
            if self.alive():
                try: requests.post(self.url + '/free', json={'unload_models': True, 'free_memory': True}, timeout=30)
                except requests.RequestException: pass
        elif level not in ('Temporary', 'Job'): raise ValueError('Unknown release level')


def tail(path, size=4000):
    try: return Path(path).read_text('utf-8', errors='replace')[-size:]
    except OSError: return ''
