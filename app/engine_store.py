"""Activate the application-owned engine sources without touching optional assets."""
import hashlib
import json
import os
import shutil
import threading

from cytools_core.storage import RuntimeLock

from studio_settings import APP, absolute, binary, engine_root

_source_lock = threading.Lock()
_COPY_SUFFIXES = {'.bat', '.cpp', '.css', '.h', '.hpp', '.html', '.inl', '.ipynb', '.js',
                  '.json', '.md', '.py', '.sh', '.toml', '.txt'}


def payload_file(path, platform):
    if '__pycache__' in path.parts or any(part.startswith('.') for part in path.parts):
        return False
    if path.suffix.lower() in ('.exe', '.dll'):
        return platform == 'windows' and path.parts[:3] == ('nvidia', 'native', 'bin')
    return (path.suffix.lower() in _COPY_SUFFIXES or path.name in ('LICENSE', 'NOTICE')
            or path.name.endswith('-LICENSE'))


def activate(component):
    source = APP / 'engines' / component
    root = engine_root(component)
    root.mkdir(parents=True, exist_ok=True)
    platform = 'windows' if os.name == 'nt' else 'linux'
    files = sorted(path for path in source.rglob('*') if path.is_file()
                   and payload_file(path.relative_to(source.parent), platform))
    if not files:
        raise FileNotFoundError(f'Engine sources missing from VideoStudio: {component}')
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(source)).encode())
        digest.update(path.read_bytes())
    stamp = digest.hexdigest()
    receipt = root / '.sources.json'
    with _source_lock:
        if receipt.is_file() and json.loads(receipt.read_text(encoding='utf-8')) == stamp:
            return root
        lock = RuntimeLock(root / '.sources.lock')
        try:
            for path in files:
                target = root / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(f'.{target.name}.update')
                shutil.copyfile(path, temporary)
                temporary.replace(target)
            pending = root / '.sources.pending'
            pending.write_text(json.dumps(stamp), encoding='utf-8')
            pending.replace(receipt)
        finally:
            lock.close()
    return root


def worker_environment(settings):
    paths = dict(os.environ)
    ffmpeg = binary('ffmpeg', settings)
    ffprobe = binary('ffprobe', settings)
    if ffmpeg:
        paths['VIDEOSTUDIO_FFMPEG'] = ffmpeg
        paths['IMAGEIO_FFMPEG_EXE'] = ffmpeg
    if ffprobe:
        paths['VIDEOSTUDIO_FFPROBE'] = ffprobe
    locations = list(dict.fromkeys(os.path.dirname(path) for path in (ffmpeg, ffprobe) if path))
    paths['PATH'] = os.pathsep.join([*locations, paths.get('PATH', '')])
    for key, variable in (('stereoModelDir', 'CYTOOLS_STEREO3D_MODEL_DIR'),
                          ('gaussianModelDir', 'VIDEOSTUDIO_GAUSSIAN_MODELS')):
        setting = settings[key]
        if setting:
            paths[variable] = str(absolute(setting))
    for key in ('CYVR_RUNTIME_DIR', 'CYTOOLS_H3_DATA', 'CYTOOLS_STEREO3D_PYTHON',
                'VIDEOSTUDIO_COMFY_URL', 'VIDEOSTUDIO_COMFY_TOKEN', 'VIDEOSTUDIO_COMFY_PRIVATE'):
        paths.pop(key, None)
    return paths
