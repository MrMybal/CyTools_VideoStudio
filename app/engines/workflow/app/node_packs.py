"""Custom node packs: catalogues, installed inventory, registry/git installation, pip requirements.

Installing a node pack executes third-party code inside the ComfyUI server. Every install call
therefore requires an explicit acceptance, either per call (accept_third_party_code) or through
the persistent autoInstallNodePacks setting chosen in the application.
"""
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import requests

from config import DATA, ROOT, read_json, write_json
from comfy_server import run_logged

CATALOGS = DATA / 'catalogs'
DOWNLOADS = ROOT / 'runtime/downloads/node-packs'
USER_AGENT = {'User-Agent': 'CyTools-ComfyFlow/0.1'}
SEMVER = re.compile(r'^v?\d+(\.\d+){1,3}([-.+][A-Za-z0-9.]+)?$')
COMMIT = re.compile(r'^[0-9a-f]{7,40}$')


def pack_id_from_url(url):
    return re.sub(r'\.git$', '', str(url).rstrip('/').split('/')[-1]).lower()


def fetch_catalog(name, url, *, refresh=False, log=None, max_age=7 * 86400):
    CATALOGS.mkdir(parents=True, exist_ok=True)
    path = CATALOGS / (name + '.json')
    if path.is_file() and not refresh and time.time() - path.stat().st_mtime < max_age:
        return read_json(path, None)
    try:
        if log: log('Fetching catalogue ' + url)
        response = requests.get(url, headers=USER_AGENT, timeout=120); response.raise_for_status()
        data = response.json()
        temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(data), encoding='utf-8'); os.replace(temp, path)
        return data
    except (requests.RequestException, ValueError) as exc:
        if log: log('Catalogue unavailable (%s): %s' % (name, exc))
        return read_json(path, None)


def catalogs(settings, *, refresh=False, log=None):
    """Return {'classIndex','packIndex','modelIndex','available'} built from the Manager catalogues."""
    sources = settings.get('catalogSources', {})
    node_map = fetch_catalog('extension-node-map', sources.get('extensionNodeMap', ''), refresh=refresh, log=log) or {}
    node_list = fetch_catalog('custom-node-list', sources.get('customNodeList', ''), refresh=refresh, log=log) or {}
    model_list = fetch_catalog('model-list', sources.get('modelList', ''), refresh=refresh, log=log) or {}
    packs, by_url = {}, {}
    for item in node_list.get('custom_nodes', []) if isinstance(node_list, dict) else []:
        url = str(item.get('reference') or (item.get('files') or [''])[0] or '')
        pack_id = str(item.get('id') or pack_id_from_url(url)).lower()
        record = {'id': pack_id, 'url': url, 'title': item.get('title', ''), 'author': item.get('author', ''), 'source': 'cnr' if item.get('id') else 'git',
                  'installType': item.get('install_type', 'git-clone')}
        packs[pack_id] = record
        for file_url in item.get('files') or []: by_url[str(file_url).rstrip('/').lower()] = record
        by_url[url.rstrip('/').lower()] = record
    class_index = {}
    for url, value in node_map.items() if isinstance(node_map, dict) else []:
        classes = value[0] if isinstance(value, list) and value else []
        record = by_url.get(str(url).rstrip('/').lower()) or {'id': pack_id_from_url(url), 'url': url, 'source': 'git', 'title': (value[1] or {}).get('title_aux', '') if isinstance(value, list) and len(value) > 1 else ''}
        for name in classes: class_index.setdefault(name, record)
    model_index = {}
    for item in model_list.get('models', []) if isinstance(model_list, dict) else []:
        if item.get('filename'): model_index.setdefault(str(item['filename']).lower(), item)
    return {'classIndex': class_index, 'packIndex': packs, 'modelIndex': model_index,
            'available': bool(node_map) and bool(node_list), 'files': {'extension-node-map': str(CATALOGS / 'extension-node-map.json')}}


def read_pyproject(folder):
    path = Path(folder) / 'pyproject.toml'
    if not path.is_file(): return {}
    try:
        import tomllib
        with path.open('rb') as stream: data = tomllib.load(stream)
        project = data.get('project', {}); comfy = data.get('tool', {}).get('comfy', {})
        return {'name': str(project.get('name', '')), 'version': str(project.get('version', '')), 'displayName': comfy.get('DisplayName', ''),
                'repository': str((project.get('urls') or {}).get('Repository', ''))}
    except Exception: return {}


def git_output(args, cwd):
    try:
        out = subprocess.run(['git', *args], cwd=str(cwd), capture_output=True, text=True, timeout=30, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return out.stdout.strip() if out.returncode == 0 else ''
    except (OSError, subprocess.TimeoutExpired): return ''


def installed_packs(custom_nodes_dir):
    """Inventory of custom_nodes: id (pyproject name or folder), version, commit, url, enabled."""
    result = {}
    folder = Path(custom_nodes_dir)
    if not folder.is_dir(): return result
    for entry in sorted(folder.iterdir()):
        if not entry.is_dir() or entry.name.startswith(('.', '__')): continue
        disabled = entry.name.endswith('.disabled'); name = entry.name[:-9] if disabled else entry.name
        meta = read_pyproject(entry)
        record = {'dir': str(entry), 'dirName': name, 'id': (meta.get('name') or name).lower(), 'version': meta.get('version', ''), 'enabled': not disabled,
                  'url': meta.get('repository', ''), 'commit': '', 'title': meta.get('displayName') or name}
        if (entry / '.git').exists():
            record['commit'] = git_output(['rev-parse', 'HEAD'], entry)
            record['url'] = record['url'] or git_output(['config', '--get', 'remote.origin.url'], entry)
        tracking = read_json(entry / '.tracking', None) if (entry / '.tracking').is_file() else None
        if isinstance(tracking, dict) and tracking.get('version'): record['version'] = record['version'] or str(tracking['version'])
        result[record['id']] = record
        result.setdefault(name.lower(), record)
    return result


def match_installed(pack, installed):
    key = str(pack.get('id', '')).lower()
    if key in installed: return installed[key]
    if pack.get('url'):
        alias = pack_id_from_url(pack['url'])
        if alias in installed: return installed[alias]
        for record in installed.values():
            if record.get('url') and pack_id_from_url(record['url']) == alias: return record
    stripped = key.replace('comfyui-', '').replace('comfyui_', '')
    for record in installed.values():
        if record['id'].replace('comfyui-', '').replace('comfyui_', '') == stripped: return record
    return None


def registry_version(settings, pack_id, version):
    base = settings.get('registryUrl', 'https://api.comfy.org').rstrip('/')
    response = requests.get(f'{base}/nodes/{pack_id}/versions/{version}', headers=USER_AGENT, timeout=60)
    if response.status_code == 404: return None
    response.raise_for_status(); return response.json()


def registry_node(settings, pack_id):
    base = settings.get('registryUrl', 'https://api.comfy.org').rstrip('/')
    response = requests.get(f'{base}/nodes/{pack_id}', headers=USER_AGENT, timeout=60)
    if response.status_code == 404: return None
    response.raise_for_status(); return response.json()


def download_file(url, destination, *, log=None, cancel=None, max_bytes=2 * 1024 ** 3):
    if not url.startswith('https://'): raise ValueError('Only https downloads are accepted: ' + url)
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(destination.suffix + '.part'); total = 0
    with requests.get(url, headers=USER_AGENT, stream=True, timeout=120) as response:
        response.raise_for_status()
        with temp.open('wb') as stream:
            for chunk in response.iter_content(1024 * 256):
                if cancel: cancel()
                if chunk: stream.write(chunk); total += len(chunk)
                if total > max_bytes: raise ValueError('Download exceeds the size limit')
    os.replace(temp, destination)
    if log: log('Downloaded %s (%d bytes)' % (destination.name, total))
    return destination


def extract_confined(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(members) > 50000 or sum(m.file_size for m in members) > 4 * 1024 ** 3: raise ValueError('Oversized node pack archive')
        for info in members:
            parts = Path(info.filename).parts
            if not parts or '..' in parts or ':' in info.filename or info.filename.startswith(('/', '\\')): raise ValueError('Unsafe archive path: ' + info.filename)
            if (info.external_attr >> 16) & 0o170000 == 0o120000: raise ValueError('Symbolic links are refused in node pack archives')
            if not (destination / info.filename).resolve().is_relative_to(destination): raise ValueError('Archive path escapes destination')
        bundle.extractall(destination)
    children = [p for p in destination.iterdir()]
    if len(children) == 1 and children[0].is_dir() and not (destination / '__init__.py').exists():
        inner = children[0]
        for item in list(inner.iterdir()): shutil.move(str(item), str(destination / item.name))
        inner.rmdir()


def install_pack(pack, custom_nodes_dir, python, settings, *, log, cancel=None, catalog=None):
    """Install one pack (registry zip at a pinned version, or git clone at a pinned commit)."""
    custom_nodes_dir = Path(custom_nodes_dir); custom_nodes_dir.mkdir(parents=True, exist_ok=True)
    pack_id = str(pack.get('id', '')).lower(); version = str(pack.get('version') or '').strip(); url = str(pack.get('url') or '')
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', pack_id): raise ValueError('Invalid node pack id: ' + pack_id)
    target = custom_nodes_dir / pack_id
    if target.exists():
        backup = custom_nodes_dir.parent / 'custom_nodes.backup' / (pack_id + '-' + time.strftime('%Y%m%d-%H%M%S'))
        backup.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(target), str(backup)); log(f'Existing {pack_id} moved to {backup}')
    info = None; method = ''
    if pack.get('source') == 'cnr' or (not url and not COMMIT.match(version)):
        try:
            if version and SEMVER.match(version): info = registry_version(settings, pack_id, version)
            if not info or not info.get('downloadUrl'):
                node = registry_node(settings, pack_id)
                if node:
                    latest = node.get('latest_version') or {}
                    if latest.get('downloadUrl'): info = latest; log(f'Registry version {version or "?"} unavailable; using latest {latest.get("version")}')
                    url = url or str(node.get('repository') or '')
        except requests.RequestException as exc: log('Registry lookup failed: ' + str(exc))
    if info and info.get('downloadUrl'):
        archive = download_file(info['downloadUrl'], DOWNLOADS / f'{pack_id}-{info.get("version", version)}.zip', log=log, cancel=cancel)
        target.mkdir(parents=True); extract_confined(archive, target); method = 'registry'
        write_json(target / '.tracking', {'id': pack_id, 'version': info.get('version', version), 'source': 'cnr', 'installedBy': 'CyTools_ComfyFlow'})
    else:
        if not url and catalog: url = (catalog.get('packIndex', {}).get(pack_id) or {}).get('url', '')
        if not url or not re.fullmatch(r'https://[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+', url): raise ValueError(f'No download source known for node pack "{pack_id}"; install it manually or provide its repository URL')
        run_logged(['git', 'clone', '--recursive', url, str(target)], log=log, cancel=cancel, timeout=3600)
        if COMMIT.match(version): run_logged(['git', 'checkout', '--force', version], cwd=target, log=log, cancel=cancel)
        elif version and SEMVER.match(version):
            try: run_logged(['git', 'checkout', '--force', version], cwd=target, log=log, cancel=cancel)
            except RuntimeError: log(f'Tag {version} not found in {url}; keeping the default branch')
        method = 'git'
    requirements = target / 'requirements.txt'
    if requirements.is_file() and python and Path(python).is_file():
        from comfy_server import pip_command
        run_logged(pip_command(python) + ['-r', str(requirements)], log=log, cancel=cancel, timeout=7200)
    elif requirements.is_file(): log('requirements.txt present but no engine Python configured; install requirements manually')
    install_script = target / 'install.py'
    if install_script.is_file():
        if settings.get('runInstallScripts') and python and Path(python).is_file():
            run_logged([str(python), str(install_script)], cwd=target, log=log, cancel=cancel, timeout=7200)
        else: log(f'{pack_id}/install.py present; not executed (enable "Run node pack install scripts" in Options to allow it)')
    commit = git_output(['rev-parse', 'HEAD'], target) if (target / '.git').exists() else ''
    return {'id': pack_id, 'dir': str(target), 'method': method, 'version': (info or {}).get('version', version), 'commit': commit, 'url': url}
