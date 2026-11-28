"""Model installation, engine installation and staged GitHub updates.

Four moving parts are kept apart on purpose:

* the **weights** (their own catalogue, their own sizes, hashes and licences),
* the **engines** (pinned checkouts of the upstream repositories),
* the **engine environment** (a private interpreter holding torch),
* the **application** (this CyTool, whose GitHub repository is configured by the user).

Nothing here runs inside a job. The interface starts this module as a child process, so a
long download never blocks the window and a cancellation kills a real process tree.
"""
from installation_ui import configure as configure_installation_storage
configure_installation_storage()

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from stereo_config import (APP, DATA, ENGINES, PACKS, ROOT, RUNTIME, SETTINGS, TOOL_ID,
                           configure_tls, engine_settings, models_dir, pack_chain, pack_dir,
                           pack_installed, read_json, write_json)

UPDATES = RUNTIME / 'updates'
MAX_APP_ARCHIVE_BYTES = 256 * 1024 ** 2
USER_AGENT = 'CyTools-VideoToStereo3D-Updater'
DEFAULT_TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'
#: Packages the native pipeline needs on top of torch, in the private engine environment.
ENGINE_PACKAGES = ('numpy>=1.26,<3', 'opencv-python-headless>=4.9,<5', 'einops>=0.7',
                   'easydict>=1.11', 'safetensors>=0.4', 'imageio-ffmpeg==0.6.0',
                   'huggingface-hub==0.23.4', 'truststore>=0.10,<1', 'psutil>=5.9,<7')
#: Extra packages only the external backends need; installed on demand.
EXTERNAL_PACKAGES = {'stereocrafter': ('diffusers>=0.31,<0.36', 'transformers>=4.40,<5',
                                       'accelerate>=0.30', 'opencv-python>=4.9,<5'),
                     'stereopilot': ('diffusers>=0.31,<0.36', 'transformers>=4.40,<5',
                                     'accelerate>=0.30', 'toml>=0.10', 'imageio>=2.34',
                                     'sentencepiece>=0.2', 'ftfy>=6.1', 'opencv-python>=4.9,<5')}


def report(message):
    print(message, flush=True)


def run(command, **kwargs):
    subprocess.run([str(x) for x in command], check=True, **kwargs)


def repository(value):
    """Accept `owner/name` or its GitHub URL, and nothing that could escape the API path."""
    value = (value or '').strip().removeprefix('https://github.com/').removesuffix('.git').rstrip('/')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9_.-]+', value) \
            or value.split('/')[-1] in ('.', '..'):
        raise ValueError('Use a GitHub repository written as owner/repository.')
    return value


def github(path):
    request = urllib.request.Request(
        'https://api.github.com/' + path,
        headers={'Accept': 'application/vnd.github+json', 'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError('Repository or release not found on GitHub.') from exc
        if exc.code in (401, 403):
            raise RuntimeError('GitHub refused the request (rights or API quota).') from exc
        raise RuntimeError('GitHub answered HTTP {}.'.format(exc.code)) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError('Network unavailable: {}'.format(exc.reason)) from exc


def ensure_idle():
    """Never replace an engine or the application while a job owns the GPU."""
    import psutil
    for process in psutil.process_iter(['pid', 'cmdline']):
        try:
            if str(APP / 'worker.py') in (process.info['cmdline'] or []):
                raise RuntimeError('A worker is running. Wait for it or cancel the job before '
                                   'any maintenance.')
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


# ------------------------------------------------------------------------ the weights

def hf_token():
    """Read the token from the provider cache only; never from argv or from a job."""
    for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HUGGINGFACE_HUB_TOKEN'):
        value = os.environ.get(name, '').strip()
        if value:
            return value
    try:
        from huggingface_hub import HfFolder
        return HfFolder.get_token() or ''
    except Exception:
        try:
            return (Path.home() / '.cache' / 'huggingface' / 'token').read_text('utf-8').strip()
        except OSError:
            return ''


def pack_state(pack_id):
    """One row per declared file, for the installation screen."""
    pack = PACKS[pack_id]
    folder = pack_dir(pack_id)
    rows = []
    for entry in pack['files']:
        path = folder / entry['path']
        present = path.is_file()
        size = path.stat().st_size if present else 0
        partial = path.parent / (path.name + '.part')
        rows.append({'role': entry['role'], 'path': entry['path'], 'required': entry['required'],
                     'sizeBytes': entry['sizeBytes'], 'localBytes': size,
                     'sha256Known': bool(entry['sha256']),
                     'state': 'ok' if present and size == entry['sizeBytes']
                     else 'incomplete' if present or partial.is_file() else 'absent',
                     'resumableBytes': partial.stat().st_size if partial.is_file() else 0})
    return {'id': pack_id, 'name': pack['name'], 'kind': pack['kind'],
            'directory': str(folder), 'repository': pack['repo'], 'revision': pack['revision'],
            'license': pack['license'], 'licenseLink': pack['licenseLink'],
            'commercialUse': pack['commercialUse'], 'source': pack['source'],
            'gated': bool(pack.get('gated')), 'gatedNote': pack.get('gatedNote', ''),
            'requires': pack.get('requires', []),
            'downloadBytes': sum(row['sizeBytes'] for row in rows if row['required']),
            'installed': pack_installed(pack_id), 'files': rows}


def models_state():
    return {'modelsDir': str(models_dir()), 'tokenPresent': bool(hf_token()),
            'packs': [pack_state(pack_id) for pack_id in PACKS]}


def download_pack(pack_id, repair=False):
    """Explicit, resumable and verified. A job never triggers this path."""
    from cytools_core import CyToolError
    from cytools_core.downloads import DownloadManager
    configure_tls()
    pack = PACKS[pack_id]
    token = hf_token()
    if pack.get('gated') and not token:
        raise RuntimeError('{} is gated. Accept its conditions on {} with your account, then '
                           'use "Connect the Hugging Face account" before downloading.'
                           .format(pack['name'], pack['licenseLink']))
    folder = pack_dir(pack_id)
    for entry in pack['files']:
        target = folder / entry['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        manager = DownloadManager(target.parent)
        if repair and target.is_file():
            if manager.verify(target.name, sha256=entry['sha256'] or None,
                              size=entry['sizeBytes']):
                report('OK        ' + entry['path'])
                continue
            report('TO RESUME ' + entry['path'] + ' (size or digest mismatch)')
            manager.remove(target.name)
        elif target.is_file() and target.stat().st_size == entry['sizeBytes']:
            report('OK        ' + entry['path'])
            continue
        report('-> {} ({:.2f} MiB)'.format(entry['path'], entry['sizeBytes'] / 1024 ** 2))
        state = {'last': 0.0}

        def progress(done, expected, path=entry['path'], total=entry['sizeBytes']):
            now = time.monotonic()
            if now - state['last'] < 2 and done != total:
                return
            state['last'] = now
            report('   {}: {:.2f} / {:.2f} MiB ({:.1f} %)'
                   .format(path, done / 1024 ** 2, total / 1024 ** 2,
                           100.0 * done / total if total else 0.0))

        headers = {'Authorization': 'Bearer ' + token} if (token and 'huggingface.co'
                                                           in entry['url']) else {}
        try:
            manager.download(target.name, entry['url'], sha256=entry['sha256'] or None,
                             size=entry['sizeBytes'], headers=headers, license_accepted=True,
                             revision=pack['revision'], progress=progress)
        except CyToolError as exc:
            if exc.code in ('AuthenticationRequired', 'AccessRequired'):
                raise RuntimeError(
                    'Access refused (401/403) for {}. Accept the conditions on {} with this '
                    'account, and check that the token may read gated repositories.'
                    .format(entry['path'], pack['licenseLink'])) from exc
            if exc.code == 'IntegrityFailure':
                raise RuntimeError(entry['path'] + ': wrong digest. Run Repair again.') from exc
            raise RuntimeError('{}: {} - {}'.format(entry['path'], exc.code, exc.message)) from exc
    write_json(folder / 'installed.json',
               {'pack': pack_id, 'repository': pack['repo'], 'revision': pack['revision'],
                'license': pack['license'],
                'verifiedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'verification': 'size for every file, SHA256 where the provider publishes one'})
    report('Pack {} installed and verified.'.format(pack_id))


def download_chain(pack_id, repair=False):
    for item in pack_chain(pack_id):
        download_pack(item, repair=repair)


def verify_pack(pack_id):
    from cytools_core.downloads import DownloadManager
    folder = pack_dir(pack_id)
    failures = 0
    for entry in PACKS[pack_id]['files']:
        target = folder / entry['path']
        manager = DownloadManager(target.parent)
        ok = manager.verify(target.name, sha256=entry['sha256'] or None, size=entry['sizeBytes'])
        failures += 0 if ok or not entry['required'] else 1
        report(('OK        ' if ok else 'MISSING   ') + entry['path'])
    if failures:
        raise RuntimeError('{} required file(s) missing or corrupted.'.format(failures))
    report('Every required file is present and verified.')


def remove_pack(pack_id):
    """Explicit removal of one pack. Nothing else under data/ is touched."""
    folder = pack_dir(pack_id)
    if not folder.is_dir():
        report('Nothing to remove for ' + pack_id)
        return
    if not folder.resolve().is_relative_to(models_dir().resolve()):
        raise RuntimeError('Refusing to remove a directory outside the model storage.')
    shutil.rmtree(folder)
    report('Removed ' + str(folder))


# ------------------------------------------------------------------------- the engines

def engine_state():
    active = engine_settings()
    rows = []
    for engine_id, engine in ENGINES.items():
        source = active['sources'][engine_id]
        rows.append({'id': engine_id, 'name': engine['name'], 'repository': engine['repository'],
                     'pinnedRevision': engine['revision'],
                     'activeRevision': active['revisions'].get(engine_id, ''),
                     'source': str(source), 'required': engine['required'],
                     'installed': (source / engine['marker']).is_file(),
                     'license': engine['license'], 'licenseLink': engine['licenseLink'],
                     'note': engine.get('note', '')})
    python = active['python']
    return {'python': str(python), 'pythonPresent': python.is_file(),
            'probe': active['probe'], 'torchIndexUrl':
            read_json(SETTINGS / 'preferences.json').get('torch_index_url', DEFAULT_TORCH_INDEX),
            'engines': rows}


def clone_engine(engine_id, destination, revision):
    engine = ENGINES[engine_id]
    slug = engine['repository'].removeprefix('https://github.com/').strip('/')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not (destination / '.git').is_dir():
        run(['git', 'clone', '--no-checkout', '--filter=blob:none',
             'https://github.com/{}.git'.format(slug), destination])
    if revision and revision != 'main':
        run(['git', '-C', destination, 'fetch', '--depth', '1', 'origin', revision])
        run(['git', '-C', destination, 'checkout', '--detach', revision])
    else:
        run(['git', '-C', destination, 'fetch', '--depth', '1', 'origin', 'HEAD'])
        run(['git', '-C', destination, 'checkout', '--detach', 'FETCH_HEAD'])
    actual = subprocess.check_output(['git', '-C', str(destination), 'rev-parse', 'HEAD'],
                                     text=True).strip()
    if revision and revision != 'main' and actual != revision:
        raise RuntimeError('Unexpected git revision after checkout.')
    if not (destination / engine['marker']).is_file():
        raise RuntimeError('The {} checkout is incomplete: {} is missing.'
                           .format(engine['name'], engine['marker']))
    return destination, actual


def build_engine_environment(environment):
    """A private interpreter holding torch and the packages the pipeline imports.

    Torch is not pinned to one CUDA build here: the wheel index is a user preference,
    because it depends on the driver actually installed on the machine.
    """
    python = environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    index = os.environ.get('VIDEOSTUDIO_STEREO_TORCH_INDEX') or read_json(
        SETTINGS / 'preferences.json').get('torch_index_url', DEFAULT_TORCH_INDEX)
    if not python.is_file():
        run([sys.executable, '-m', 'venv', str(environment)])
    run([python, '-m', 'pip', '--disable-pip-version-check', 'install', '--upgrade', 'pip'])
    report('Installing torch from ' + index)
    run([python, '-m', 'pip', '--disable-pip-version-check', 'install',
         '--keyring-provider', 'disabled', '--index-url', index, 'torch', 'torchvision'])
    constraints = environment / 'cytools-torch-constraints.txt'
    frozen = subprocess.check_output([str(python), '-m', 'pip', 'freeze'], text=True)
    pins = [line for line in frozen.splitlines()
            if line.lower().startswith(('torch==', 'torchvision=='))]
    constraints.write_text('\n'.join(pins) + '\n', encoding='utf-8')
    run([python, '-m', 'pip', '--disable-pip-version-check', 'install',
         '--keyring-provider', 'disabled', '--constraint', str(constraints), *ENGINE_PACKAGES])
    return python


def probe_engine(python):
    """Refuse to activate an environment that cannot import what the pipeline needs."""
    script = ('import json, torch, torchvision, numpy, cv2, einops, easydict;'
              'print(json.dumps({"torch": torch.__version__,'
              ' "torchvision": torchvision.__version__,'
              ' "cuda": torch.version.cuda or "",'
              ' "available": bool(torch.cuda.is_available()),'
              ' "devices": [torch.cuda.get_device_name(i)'
              '             for i in range(torch.cuda.device_count())]}))')
    output = subprocess.check_output([str(python), '-c', script], text=True, timeout=900)
    result = json.loads(output.strip().splitlines()[-1])
    report('Engine environment: torch {} CUDA {} ({} device(s))'
           .format(result['torch'], result['cuda'] or 'absent', len(result['devices'])))
    if not result['available']:
        report('WARNING: no CUDA device is visible from this environment. The pipeline will '
               'only be able to run on the CPU.')
    return result


def install_engine(engine_ids=('video-depth-anything',), environment=None, activate=True,
                   extras=()):
    ensure_idle()
    environment = Path(environment) if environment else (RUNTIME / 'engine')
    python = build_engine_environment(environment)
    for name in extras:
        packages = EXTERNAL_PACKAGES.get(name, ())
        if packages:
            report('Installing the extra packages of ' + name)
            run([python, '-m', 'pip', '--disable-pip-version-check', 'install',
                 '--keyring-provider', 'disabled', '--constraint',
                 str(environment / 'cytools-torch-constraints.txt'), *packages])
    probe = probe_engine(python)
    revisions = dict(engine_settings()['revisions'])
    sources = {}
    for engine_id in engine_ids:
        engine = ENGINES[engine_id]
        destination = RUNTIME / 'source' / engine_id
        _path, actual = clone_engine(engine_id, destination, engine['revision'])
        revisions[engine_id] = actual
        sources[engine_id] = str(destination.relative_to(ROOT))
        report('{} checked out at {}'.format(engine['name'], actual))
    if activate:
        current = read_json(SETTINGS / 'engine.json')
        if current:
            write_json(SETTINGS / 'engine-previous.json', current)
        merged = dict(current.get('sources') or {})
        merged.update(sources)
        write_json(SETTINGS / 'engine.json', {
            'python': str(python.relative_to(ROOT)), 'sources': merged, 'revisions': revisions,
            'probe': probe,
            'installedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    report('Engine installed. Restart the Tool to use it.')


def check_engine(engine_id='video-depth-anything'):
    engine = ENGINES[engine_id]
    slug = engine['repository'].removeprefix('https://github.com/').strip('/')
    result = github('repos/{}/commits/HEAD'.format(slug))
    revision = result['sha']
    if not re.fullmatch('[a-f0-9]{40}', revision):
        raise ValueError('Invalid GitHub revision')
    active = engine_settings()['revisions'].get(engine_id, '')
    state = {'engine': engine_id, 'repository': slug, 'installed': active,
             'available': revision, 'update_available': revision != active,
             'url': result['html_url'],
             'checkedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    updates = read_json(SETTINGS / 'engine-update.json')
    updates[engine_id] = state
    write_json(SETTINGS / 'engine-update.json', updates)
    report('A newer revision of {} is available.'.format(engine['name'])
           if state['update_available'] else '{} is up to date.'.format(engine['name']))
    return state


def fetch_engine(engine_id='video-depth-anything'):
    state = check_engine(engine_id)
    if not state['update_available']:
        return
    target, actual = clone_engine(engine_id, UPDATES / 'engine' / engine_id / state['available'],
                                  state['available'])
    updates = read_json(SETTINGS / 'engine-update.json')
    updates[engine_id]['downloaded'] = str(target.relative_to(ROOT))
    updates[engine_id]['revision'] = actual
    write_json(SETTINGS / 'engine-update.json', updates)
    report('Sources downloaded and staged. Click Install to verify them before activation.')


def apply_engine_update(engine_id='video-depth-anything'):
    ensure_idle()
    state = read_json(SETTINGS / 'engine-update.json').get(engine_id, {})
    if not state.get('downloaded'):
        raise RuntimeError('No staged revision for ' + engine_id)
    candidate = (ROOT / state['downloaded']).resolve()
    if not candidate.is_relative_to(UPDATES.resolve()):
        raise ValueError('Invalid staged path')
    if not (candidate / ENGINES[engine_id]['marker']).is_file():
        raise ValueError('The staged checkout is incomplete')
    current = read_json(SETTINGS / 'engine.json')
    if current:
        write_json(SETTINGS / 'engine-previous.json', current)
    sources = dict(current.get('sources') or {})
    revisions = dict(current.get('revisions') or {})
    sources[engine_id] = str(candidate.relative_to(ROOT))
    revisions[engine_id] = state['available']
    current.update({'sources': sources, 'revisions': revisions,
                    'updatedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    write_json(SETTINGS / 'engine.json', current)
    report('Staged revision activated for {}. Restart the Tool.'.format(engine_id))


def rollback_engine():
    ensure_idle()
    previous = read_json(SETTINGS / 'engine-previous.json')
    if not previous:
        raise RuntimeError('No previous engine configuration is available.')
    current = read_json(SETTINGS / 'engine.json')
    write_json(SETTINGS / 'engine.json', previous)
    write_json(SETTINGS / 'engine-previous.json', current)
    report('Previous engine configuration restored. Restart the Tool.')


# -------------------------------------------------------------------- the application

def tool_settings():
    return read_json(SETTINGS / 'updates.json')


def check_tool():
    repo = repository(tool_settings().get('tool_repository', ''))
    release = github('repos/{}/releases/latest'.format(repo))
    local = read_json(APP / 'release.json').get('version', '0.0.0')
    state = {'repository': repo, 'version': release['tag_name'], 'installed': local,
             'url': release['html_url'], 'assets': release.get('assets', []),
             'update_available': release['tag_name'].lstrip('v') != local.lstrip('v'),
             'checkedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    write_json(SETTINGS / 'tool-update.json', state)
    report('A new release of the Tool is available.' if state['update_available']
           else 'The Tool is up to date.')
    return state


def safe_extract(archive, destination):
    """Refuse absolute paths, traversals, symlinks and oversized archives."""
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        if sum(info.file_size for info in bundle.infolist()) > MAX_APP_ARCHIVE_BYTES:
            raise ValueError('The application archive is too large')
        for info in bundle.infolist():
            name = info.filename
            if name.startswith('/') or '\\' in name or '..' in Path(name).parts \
                    or Path(name).is_absolute():
                raise ValueError('Archive path not allowed: ' + name)
            target = (destination / name).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Archive path not allowed: ' + name)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Symbolic links are not allowed: ' + name)
        bundle.extractall(destination)
    return destination


def verify_staged_app(candidate):
    """Identity, runtime ABI and interface must match before anything is swapped."""
    from cytools_core import load_manifest
    manifest = load_manifest(candidate / 'CyTool.json')
    if manifest['id'] != TOOL_ID:
        raise ValueError('Wrong Tool identity in the release.')
    release = read_json(candidate / 'release.json')
    local = read_json(APP / 'release.json')
    if release.get('runtime_abi') != local.get('runtime_abi'):
        raise ValueError('This release needs another runtime: a full installation is required.')
    for required in ('tool.py', 'worker.py', 'gui/main.py', 'stereo/pipeline.py'):
        if not (candidate / required).is_file():
            raise ValueError('The release is missing ' + required)
    return manifest, release


def fetch_tool():
    from cytools_core.downloads import DownloadManager
    configure_tls()
    state = check_tool()
    if not state['update_available']:
        return
    assets = {asset['name']: asset for asset in state['assets']}
    name = 'cytools-app.zip'
    if name not in assets or name + '.sha256' not in assets:
        raise RuntimeError('The release must provide cytools-app.zip and cytools-app.zip.sha256 '
                           '(see app/UPDATES.md).')

    def asset_url(asset):
        url = asset['browser_download_url']
        if not url.startswith('https://github.com/{}/releases/download/'.format(
                state['repository'])):
            raise ValueError('Unexpected asset URL')
        return url

    with urllib.request.urlopen(urllib.request.Request(
            asset_url(assets[name + '.sha256']), headers={'User-Agent': USER_AGENT}),
            timeout=30) as response:
        digest = response.read(1024).decode('ascii').split()[0]
    if not re.fullmatch('[a-fA-F0-9]{64}', digest):
        raise ValueError('Invalid release digest')
    stage = UPDATES / 'tool' / digest.lower()
    stage.mkdir(parents=True, exist_ok=True)
    DownloadManager(stage).download(name, asset_url(assets[name]), sha256=digest.lower())
    safe_extract(stage / name, stage / 'unpacked')
    candidate = stage / 'unpacked' / 'app'
    verify_staged_app(candidate)
    write_json(SETTINGS / 'tool-pending.json',
               {'app': str(candidate.relative_to(ROOT)), 'version': state['version']})
    report('Release verified. It will be activated on the next start; data/ is preserved.')


def apply_pending():
    """Swap the application directory at startup, never during a job."""
    pending = read_json(SETTINGS / 'tool-pending.json')
    if not pending:
        return False
    ensure_idle()
    source = (ROOT / pending['app']).resolve()
    if not source.is_relative_to(UPDATES.resolve()) or not (source / 'CyTool.json').is_file():
        raise ValueError('The staged application is invalid')
    verify_staged_app(source)
    backup = UPDATES / 'tool' / ('previous-' + str(time.time_ns()))
    backup.parent.mkdir(parents=True, exist_ok=True)
    APP.rename(backup)
    try:
        source.rename(APP)
    except Exception:
        backup.rename(APP)
        raise
    write_json(SETTINGS / 'tool-previous.json',
               {'app': str(backup.relative_to(ROOT)),
                'version': read_json(backup / 'release.json').get('version', '')})
    (SETTINGS / 'tool-pending.json').unlink(missing_ok=True)
    return True


def rollback_tool():
    previous = read_json(SETTINGS / 'tool-previous.json')
    if not previous:
        raise RuntimeError('No previous application is available.')
    write_json(SETTINGS / 'tool-pending.json', previous)
    report('The previous version will be restored on the next start.')


# ------------------------------------------------------------------- UI task launcher

class Task:
    """Non-blocking UI task. No token in argv, in the log or in the UI settings."""

    def __init__(self):
        self.process = None
        self.status = ''
        self.action = ''
        self.log = DATA / 'logs' / 'maintenance.log'
        self.handle = None
        self._lock = threading.RLock()

    @property
    def busy(self):
        return self.process is not None and self.process.poll() is None

    def start(self, action, token=''):
        with self._lock:
            if self.busy:
                return False
            self.log.parent.mkdir(parents=True, exist_ok=True)
            if self.handle:
                self.handle.close()
            self.handle = self.log.open('w', encoding='utf-8')
            python = RUNTIME / 'python' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
            self.process = subprocess.Popen(
                [str(python), str(APP / 'maintenance.py'), *action.split()],
                stdin=subprocess.PIPE, stdout=self.handle, stderr=self.handle, text=True,
                encoding='utf-8', cwd=str(ROOT),
                creationflags=0x08000000 if os.name == 'nt' else 0)
            if token:
                self.process.stdin.write(json.dumps({'token': token}))
            self.process.stdin.close()
            self.action = action
            self.status = 'Running: ' + action
            return True

    def poll(self):
        with self._lock:
            if self.process and self.process.poll() is not None:
                self.status = ('Finished: ' + self.action if self.process.returncode == 0
                               else 'Failed (' + self.action + '): read the log below')
                if self.handle:
                    self.handle.close()
                    self.handle = None
                self.process = None
            try:
                return self.log.read_text(encoding='utf-8', errors='replace')[-8000:]
            except OSError:
                return ''

    def cancel(self):
        with self._lock:
            if not self.busy:
                return
            import psutil
            parent = psutil.Process(self.process.pid)
            children = parent.children(recursive=True)
            for process in reversed(children):
                with contextlib.suppress(psutil.NoSuchProcess):
                    process.terminate()
            self.process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=10)
            psutil.wait_procs(children, timeout=10)
            if self.handle:
                self.handle.close()
                self.handle = None
            self.status = 'Operation cancelled; the partial files allow a resume.'


# ------------------------------------------------------------------------ entry point

def main():
    configure_tls()
    action = sys.argv[1]
    rest = sys.argv[2:]
    if action == 'login':
        from huggingface_hub import login
        token = json.load(sys.stdin)['token']
        with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), \
                contextlib.redirect_stderr(sink):
            login(token=token, add_to_git_credential=False)
        report('Hugging Face connection stored in the user cache.')
        return
    if action == 'logout':
        from huggingface_hub import logout
        with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), \
                contextlib.redirect_stderr(sink):
            logout()
        report('Hugging Face connection removed from the user cache.')
        return
    if action == 'models-state':
        report(json.dumps(models_state(), indent=2))
        return
    if action == 'engine-state':
        report(json.dumps(engine_state(), indent=2))
        return
    if action == 'models':
        download_chain(rest[0] if rest else 'depth-vda-small')
        return
    if action == 'models-repair':
        download_chain(rest[0], repair=True)
        return
    if action == 'models-verify':
        verify_pack(rest[0])
        return
    if action == 'models-remove':
        remove_pack(rest[0])
        return
    if action == 'engine-install':
        install_engine(engine_ids=tuple(rest) or ('video-depth-anything',),
                       extras=[name for name in rest if name in EXTERNAL_PACKAGES])
        return
    if action == 'engine-check':
        check_engine(rest[0] if rest else 'video-depth-anything')
        return
    if action == 'engine-fetch':
        fetch_engine(rest[0] if rest else 'video-depth-anything')
        return
    if action == 'engine-apply':
        apply_engine_update(rest[0] if rest else 'video-depth-anything')
        return
    if action == 'engine-rollback':
        rollback_engine()
        return
    if action == 'tool-check':
        check_tool()
        return
    if action == 'tool-fetch':
        fetch_tool()
        return
    if action == 'tool-rollback':
        rollback_tool()
        return
    if action in ('auto-check', 'auto-download'):
        for engine_id in ENGINES:
            if (RUNTIME / 'source' / engine_id).is_dir():
                (fetch_engine if action == 'auto-download' else check_engine)(engine_id)
        if tool_settings().get('tool_repository'):
            (fetch_tool if action == 'auto-download' else check_tool)()
        return
    raise RuntimeError('Unknown maintenance action: ' + action)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # A provider error carrying a token is deliberately not rendered.
        message = ('Connection refused: check the token and the rights of the account.'
                   if len(sys.argv) > 1 and sys.argv[1] == 'login' else str(exc))
        print(type(exc).__name__ + ': ' + message, flush=True)
        raise SystemExit(1)
