"""Unreal Engine side of the Tool: engines, plugin installation, project link, scene packages.

Engines are found the way Epic's own tools find them (launcher manifest, registry,
source builds) plus folders the user adds; nothing assumes a drive or a version. The
plugin builds live in runtime/unreal/UE5.X/CyMiniMaxH3 (app/unreal/build_plugin.ps1).
Linking a project writes Saved/CyMiniMaxH3/connection.json there: the loopback URL of
this Tool's service and a client token created for that project. Saved/ is not meant to
be versioned, and the token only opens this machine's loopback service.
"""
import json
import os
import re
import shutil
import time
from pathlib import Path

from . import DATA, ROOT, RUNTIME, SETTINGS

PLUGIN = 'CyMiniMaxH3'
SETTINGS_FILE = SETTINGS / 'unreal.json'
SOURCE = ROOT / 'app' / 'unreal' / PLUGIN


def _read(path, fallback):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return fallback


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def settings():
    value = _read(SETTINGS_FILE, {})
    value.setdefault('engineFolders', [])
    value.setdefault('projects', {})
    value.setdefault('port', 8766)
    value.setdefault('autostart', True)
    return value


def save_settings(value):
    _write(SETTINGS_FILE, value)


def engine_version(folder):
    data = _read(Path(folder) / 'Engine' / 'Build' / 'Build.version', None)
    if not data:
        return None
    return f"{data.get('MajorVersion')}.{data.get('MinorVersion')}.{data.get('PatchVersion', 0)}"


def engines():
    """[{version: '5.8.0', short: '5.8', path, source}] for every engine found on this machine."""
    found = {}

    def add(path, source):
        path = Path(path)
        version = engine_version(path)
        if version and str(path).lower() not in found:
            found[str(path).lower()] = {'version': version, 'short': '.'.join(version.split('.')[:2]),
                                        'path': str(path), 'source': source}

    manifest = Path(os.environ.get('PROGRAMDATA', r'C:\ProgramData')) / 'Epic' / 'UnrealEngineLauncher' / 'LauncherInstalled.dat'
    for item in _read(manifest, {}).get('InstallationList', []):
        if str(item.get('AppName', '')).startswith('UE_'):
            add(item.get('InstallLocation', ''), 'Epic launcher')
    if os.name == 'nt':
        import winreg
        for hive, key in ((winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\EpicGames\Unreal Engine'),):
            try:
                with winreg.OpenKey(hive, key) as root:
                    for index in range(winreg.QueryInfoKey(root)[0]):
                        name = winreg.EnumKey(root, index)
                        try:
                            with winreg.OpenKey(root, name) as sub:
                                add(winreg.QueryValueEx(sub, 'InstalledDirectory')[0], 'registry')
                        except OSError:
                            pass
            except OSError:
                pass
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Epic Games\Unreal Engine\Builds') as builds:
                for index in range(winreg.QueryInfoKey(builds)[1]):
                    _, value, _ = winreg.EnumValue(builds, index)
                    add(value, 'source build')
        except OSError:
            pass
    for folder in settings()['engineFolders']:
        add(folder, 'added by you')
        for child in Path(folder).glob('UE_*'):
            add(child, 'added by you')
    return sorted(found.values(), key=lambda e: [int(x) for x in e['version'].split('.')])


def builds():
    """Compiled plugin packages available in runtime/unreal."""
    result = {}
    for folder in sorted((RUNTIME / 'unreal').glob('UE*')):
        package = folder / PLUGIN
        if (package / f'{PLUGIN}.uplugin').is_file():
            binaries = list((package / 'Binaries' / 'Win64').glob('*.dll'))
            result[folder.name[2:]] = {'path': str(package), 'binaries': len(binaries)}
    return result


def project_info(uproject):
    uproject = Path(uproject)
    data = _read(uproject, None)
    if data is None:
        raise ValueError(f'{uproject} is not a readable .uproject file.')
    association = str(data.get('EngineAssociation', ''))
    version = association if re.fullmatch(r'\d+\.\d+', association) else ''
    if not version:
        for engine in engines():
            if association and association.lower() in engine['path'].lower():
                version = engine['short']
    enabled = any(p.get('Name') == PLUGIN and p.get('Enabled') for p in data.get('Plugins', []))
    installed = (uproject.parent / 'Plugins' / PLUGIN / f'{PLUGIN}.uplugin').is_file()
    link = uproject.parent / 'Saved' / PLUGIN / 'connection.json'
    return {'path': str(uproject), 'name': uproject.stem, 'engineAssociation': association, 'version': version,
            'pluginInstalled': installed, 'pluginEnabled': enabled, 'linked': link.is_file()}


def install_plugin(uproject, version):
    """Copy the build for `version` into the project, keeping any previous copy as a backup."""
    uproject = Path(uproject)
    available = builds()
    if version not in available:
        raise ValueError(f'No compiled plugin for Unreal {version}. Build it with app/unreal/build_plugin.ps1 '
                         f'-Versions {version} (available: {", ".join(available) or "none"}).')
    target = uproject.parent / 'Plugins' / PLUGIN
    if target.exists():
        backup = uproject.parent / 'Plugins' / f'{PLUGIN}.backup-{time.strftime("%Y%m%d-%H%M%S")}'
        target.rename(backup)
    shutil.copytree(available[version]['path'], target)
    data = _read(uproject, None)
    if data is None:
        raise ValueError(f'{uproject} is not readable.')
    shutil.copyfile(uproject, uproject.with_suffix('.uproject.backup-cymh3'))
    plugins = data.setdefault('Plugins', [])
    entry = next((p for p in plugins if p.get('Name') == PLUGIN), None)
    if entry is None:
        plugins.append({'Name': PLUGIN, 'Enabled': True})
    else:
        entry['Enabled'] = True
    uproject.write_text(json.dumps(data, indent='\t'), encoding='utf-8')
    return str(target)


def link_project(uproject, token, port):
    uproject = Path(uproject)
    folder = uproject.parent / 'Saved' / PLUGIN
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / 'connection.json', {'url': f'http://127.0.0.1:{int(port)}/v1', 'token': token,
                                        'toolRoot': str(ROOT)})
    value = settings()
    value['projects'][str(uproject)] = {'linkedAt': time.strftime('%Y-%m-%dT%H:%M:%S'), 'port': int(port)}
    save_settings(value)
    return str(folder / 'connection.json')


def unlink_project(uproject):
    uproject = Path(uproject)
    (uproject.parent / 'Saved' / PLUGIN / 'connection.json').unlink(missing_ok=True)
    value = settings()
    value['projects'].pop(str(uproject), None)
    save_settings(value)


def scene_packages(uproject):
    folder = Path(uproject).parent / 'Saved' / PLUGIN / 'Scenes'
    packages = []
    for scene in sorted(folder.glob('*/scene.json'), key=lambda p: p.stat().st_mtime, reverse=True):
        data = _read(scene, {})
        packages.append({'path': str(scene.parent), 'name': scene.parent.name,
                         'shots': [s.get('id') for s in data.get('shots', [])],
                         'exportedAt': data.get('exportedAt', ''), 'level': data.get('level', '')})
    return packages
