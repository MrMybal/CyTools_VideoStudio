"""Pinned, verified optional runtimes installed outside the application bundle."""
from __future__ import annotations

from .i18n import tr
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import importlib
import importlib.util
import json
import os
import re
from pathlib import Path, PurePosixPath
import shutil
import site
import stat
import sys
import threading
import urllib.parse
import urllib.request
import uuid
import zipfile

GROUPS = {
    'media': ('ffmpeg',),
    'gpu': ('ffmpeg', 'cuda-runtime', 'cuda-nvrtc', 'cuda-curand', 'cuda-jitlink',
            'cuda-pathfinder', 'cupy', 'video-codec'),
    'vsr': ('ffmpeg', 'cuda-runtime', 'cuda-nvrtc', 'cuda-curand', 'cuda-jitlink',
            'cuda-pathfinder', 'cupy', 'video-codec', 'vfx'),
    'effects': ('ffmpeg', 'visual-enhancer'),
}
_DLL_HANDLES = {}
_WHEEL_SITES = set()
_ORIGINAL_SITE_PACKAGES = site.getsitepackages


def _external_site_packages(prefixes=None):
    return list(dict.fromkeys([*sorted(_WHEEL_SITES), *_ORIGINAL_SITE_PACKAGES(prefixes)]))


class InstallCancelled(RuntimeError):
    pass


def catalog():
    path = Path(__file__).with_name('runtime-catalog.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    return {c['id']: c for c in data['components']}


def runtime_root():
    return Path(__file__).resolve().parents[1] / 'runtime'


def component_dir(component, root=None):
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', component[k]) for k in ('id', 'version')):
        raise ValueError(tr('Identité du composant non valide'))
    return (root or runtime_root()) / 'components' / (component['id'] + '-' + component['version'])


def installed(component, root=None):
    folder = component_dir(component, root)
    try:
        receipt = json.loads((folder / '.cyvr-component.json').read_text(encoding='utf-8'))
        return (receipt.get('sha256') == component['sha256']
            and receipt.get('id') == component['id'] and receipt.get('version') == component['version']
            and all((folder / name).is_file() for name in component['required_files']))
    except (OSError, ValueError):
        return False


def ffmpeg_bin():
    component = catalog()['ffmpeg']
    return component_dir(component) / 'bin' if installed(component) else None


def effects_dir():
    component = catalog()['visual-enhancer']
    return component_dir(component) if installed(component) else None


def activate_runtime():
    """Make verified wheel contents importable by the bundled CPython 3.11 ABI."""
    dll_dirs = []
    for component in catalog().values():
        if not installed(component):
            continue
        folder = component_dir(component)
        if component['kind'] == 'wheel':
            _WHEEL_SITES.add(str(folder))
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            dll_dirs.extend(sorted({str(p.parent) for p in folder.rglob('*.dll')}))
        elif component['id'] == 'ffmpeg':
            dll_dirs.append(str(folder / 'bin'))
    for directory in dict.fromkeys(dll_dirs):
        if directory not in _DLL_HANDLES and hasattr(os, 'add_dll_directory'):
            _DLL_HANDLES[directory] = os.add_dll_directory(directory)
        parts = os.environ.get('PATH', '').split(os.pathsep)
        if directory not in parts:
            os.environ['PATH'] = directory + os.pathsep + os.environ.get('PATH', '')
    importlib.invalidate_caches()
    if _WHEEL_SITES:
        # CUDA Pathfinder searches site.getsitepackages() for headers and DLLs.
        # A frozen interpreter has no ordinary pip site directory; register our
        # verified wheel roots at the application boundary, leaving vendors intact.
        site.getsitepackages = _external_site_packages


def available_locally(component):
    """Source installs and previous full packages continue to work unchanged."""
    if installed(component):
        return True
    if component['id'] == 'ffmpeg':
        from .core.ffmpeg_io import _tool
        try:
            return all(Path(_tool(name)).is_file() for name in ('ffmpeg', 'ffprobe'))
        except FileNotFoundError:
            return False
    if component['id'] == 'visual-enhancer':
        from .core.optional_effects import find_cli
        return find_cli() is not None
    probes = {'cupy': 'cupy', 'video-codec': 'PyNvVideoCodec', 'vfx': 'nvvfx',
        'cuda-pathfinder': 'cuda.pathfinder', 'cuda-runtime': 'nvidia.cuda_runtime',
        'cuda-nvrtc': 'nvidia.cuda_nvrtc', 'cuda-curand': 'nvidia.curand',
        'cuda-jitlink': 'nvidia.nvjitlink'}
    try:
        return importlib.util.find_spec(probes[component['id']]) is not None
    except (ImportError, ValueError, KeyError):
        return False


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def _cancelled(cancel):
    if cancel.is_set():
        raise InstallCancelled(tr('Téléchargement annulé. Vous pouvez le reprendre.'))


def download(component, cache, cancel, progress):
    """Resume HTTPS downloads; a complete SHA-256 check precedes extraction."""
    if urllib.parse.urlsplit(component['url']).scheme != 'https':
        raise ValueError(tr('Une adresse HTTPS est requise'))
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / (component['sha256'] + '.zip')
    partial = archive.with_suffix('.part')
    if archive.is_file():
        if sha256(archive) == component['sha256']:
            progress(component.get('bytes', archive.stat().st_size))
            return archive
        archive.unlink()
    _cancelled(cancel)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset and offset >= component.get('bytes', offset + 1):
        if sha256(partial) == component['sha256']:
            partial.replace(archive)
            progress(offset)
            return archive
        partial.unlink()
        offset = 0
    headers = {'User-Agent': 'CyTools-VideoStudio/0.3'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
    request = urllib.request.Request(component['url'], headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        if urllib.parse.urlsplit(response.geturl()).scheme != 'https':
            raise ValueError(tr('Redirection de téléchargement non HTTPS'))
        resume = (offset > 0 and response.status == 206
            and response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'))
        if not resume:
            offset = 0
        progress(offset)
        with partial.open('ab' if resume else 'wb') as target:
            while True:
                _cancelled(cancel)
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)
                offset += len(chunk)
                progress(offset)
    _cancelled(cancel)
    if sha256(partial) != component['sha256']:
        partial.unlink()
        raise RuntimeError(tr('Empreinte SHA-256 incorrecte ; le fichier a été rejeté.'))
    partial.replace(archive)
    return archive


def _archive_path(name, prefix=''):
    # ZIP names are POSIX, but Windows also interprets backslashes and colons.
    if '\\' in name or ':' in name:
        raise ValueError(tr('Chemin non valide dans l’archive'))
    parts = PurePosixPath(name).parts
    if PurePosixPath(name).is_absolute() or '..' in parts:
        raise ValueError(tr('Chemin extérieur au composant dans l’archive'))
    if prefix:
        if not parts or parts[0] != prefix:
            raise ValueError(tr('Racine d’archive inattendue'))
        parts = parts[1:]
    # Python wheels may carry purelib/platlib files in their .data subtree.
    if len(parts) >= 2 and parts[0].endswith('.data') and parts[1] in ('purelib', 'platlib'):
        parts = parts[2:]
    return Path(*parts) if parts else None


def _remove_staging(path, root):
    resolved, base = path.resolve(), root.resolve()
    if resolved == base or not resolved.is_relative_to(base) or not path.name.startswith('.install-'):
        raise ValueError(tr('Dossier temporaire extérieur au stockage des composants'))
    if path.exists():
        shutil.rmtree(path)


def install_archive(component, archive, root, cancel):
    """Validate all members, extract to staging, publish a completion receipt last."""
    if sha256(archive) != component['sha256']:
        raise RuntimeError(tr('Archive non vérifiée'))
    parent = root / 'components'
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / ('.install-' + uuid.uuid4().hex)
    staging.mkdir()
    try:
        with zipfile.ZipFile(archive) as source:
            members = []
            for info in source.infolist():
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError('Symbolic links are not allowed in a component')
                path = _archive_path(info.filename, component.get('strip_prefix', ''))
                if path and not info.is_dir():
                    members.append((info, path))
            if shutil.disk_usage(root).free < sum(i.file_size for i, _ in members) + 128 * 1024**2:
                raise RuntimeError(tr('Espace disque insuffisant pour ce composant'))
            for info, relative in members:
                _cancelled(cancel)
                target = staging / relative
                if not target.resolve().is_relative_to(staging.resolve()):
                    raise ValueError(tr('Chemin extérieur au composant'))
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(info) as src, target.open('wb') as dst:
                    while True:
                        _cancelled(cancel)
                        chunk = src.read(1024 * 1024)
                        if not chunk: break
                        dst.write(chunk)
        if not all((staging / p).is_file() for p in component['required_files']):
            raise RuntimeError('Incomplete component: required files are missing')
        (staging / '.cyvr-component.json').write_text(json.dumps({
            'id': component['id'], 'version': component['version'], 'sha256': component['sha256']
        }), encoding='utf-8')
        _cancelled(cancel)
        destination = component_dir(component, root)
        if destination.exists():
            # Preserve incomplete prior installs instead of merging DLL versions.
            destination.rename(destination.with_name(destination.name + '.previous-' + uuid.uuid4().hex))
        staging.rename(destination)
    finally:
        _remove_staging(staging, root)


@dataclass
class InstallProgress:
    busy: bool = False
    label: str = ''
    downloaded: int = 0
    total: int = 0
    message: str = ''
    error: str = ''


class RuntimeManager:
    def __init__(self, root=None):
        self.root = Path(root) if root is not None else runtime_root()
        self.components = catalog()
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.progress = InstallProgress()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cyvr-components')
        self.future = None

    def state(self):
        with self.lock:
            return InstallProgress(**asdict(self.progress))

    def _update(self, **values):
        with self.lock:
            for key, value in values.items(): setattr(self.progress, key, value)

    def missing(self, group):
        return [self.components[k] for k in GROUPS[group] if not available_locally(self.components[k])]

    def start(self, group):
        if self.future is not None and not self.future.done(): return
        if sys.version_info[:2] != (3, 11) or sys.platform != 'win32' or sys.maxsize <= 2**32:
            self._update(error='Ces composants sont prévus pour Python 3.11 / Windows x64.')
            return
        components = self.missing(group)
        self.cancel.clear()
        self._update(busy=True, label='', downloaded=0, total=sum(c['bytes'] for c in components),
                     message='', error='')
        self.future = self.executor.submit(self._install, components)

    def _install(self, components):
        completed = 0
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            for component in components:
                _cancelled(self.cancel)
                self._update(label=component['label'], message='Téléchargement…')
                archive = download(component, self.root / 'downloads', self.cancel,
                    lambda n: self._update(downloaded=completed + n))
                self._update(message='Vérification et installation…')
                install_archive(component, archive, self.root, self.cancel)
                completed += component['bytes']
                self._update(downloaded=completed)
                # Keep interrupted downloads, but avoid duplicating complete runtimes.
                archive.unlink(missing_ok=True)
            self._update(message='Installation terminée.', label='', busy=False)
        except InstallCancelled as exc:
            self._update(message=str(exc), busy=False)
        except Exception as exc:
            self._update(error=str(exc), message='Installation interrompue.', busy=False)

    def poll(self):
        if self.future is not None and self.future.done():
            self.future.result()
            self.future = None
            activate_runtime()
            return True
        return False

    def close(self):
        self.cancel.set()
        self.executor.shutdown(wait=True)
