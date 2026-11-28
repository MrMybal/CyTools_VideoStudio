"""Layout, pinned assets and local configuration. No credential is ever stored here.

Nothing in this module imports torch, OpenCV or an engine package: the inference engines
live in their own private interpreter under runtime/engine, started by worker.py.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
DATA = ROOT / 'data'
RUNTIME = ROOT / 'runtime'
SETTINGS = DATA / 'settings'
REPORTS = DATA / 'reports'

TOOL_ID = 'cy.tool.videotostereo3d'
CATALOG = json.loads((APP / 'model_catalog.json').read_text(encoding='utf-8'))
PACKS = {pack['id']: pack for pack in CATALOG['packs']}
ENGINES = {engine['id']: engine for engine in CATALOG['engines']}

#: Stereo backends exposed by the manifest, in the order the interface shows them.
STEREO_BACKENDS = ('cystereo', 'stereocrafter', 'stereopilot')
#: Depth packs usable by the native pipeline, from the lightest to the heaviest.
DEPTH_PACKS = ('depth-vda-small', 'depth-vda-base', 'depth-vda-large')
UPSCALE_PACKS = ('upscale-realesrgan-x2plus', 'upscale-realesrgan-x4plus', 'upscale-realesrgan-anime')

ENCODER_TO_PACK = {PACKS[p]['encoder']: p for p in DEPTH_PACKS}
PACK_TO_ENCODER = {p: PACKS[p]['encoder'] for p in DEPTH_PACKS}


def read_json(path, fallback=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {} if fallback is None else fallback


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def _inside_runtime(path):
    try:
        return Path(path).resolve().is_relative_to(RUNTIME.resolve())
    except OSError:
        return False


# --------------------------------------------------------------------------- locations

def models_dir():
    """Where the weights live. Never moved implicitly: a change is an explicit action."""
    configured = os.environ.get('CYTOOLS_STEREO3D_MODEL_DIR') or read_json(
        SETTINGS / 'model-storage.json').get('models_dir')
    return Path(configured).resolve() if configured else (DATA / 'models').resolve()


def pack_dir(pack_id):
    return models_dir() / pack_id


def input_root():
    return Path(os.environ.get('CYTOOLS_STEREO3D_INPUT_ROOT', str(DATA / 'inputs'))).resolve()


def engine_settings():
    """The engine environment and checkouts, as written by the installer after its checks."""
    active = read_json(SETTINGS / 'engine.json')
    default_python = RUNTIME / 'engine' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    python = default_python
    selected = active.get('python')
    if selected:
        candidate = (ROOT / selected).resolve()
        if _inside_runtime(candidate) and candidate.is_file():
            python = candidate
    sources = {}
    for engine_id, engine in ENGINES.items():
        default = RUNTIME / 'source' / engine_id
        recorded = (active.get('sources') or {}).get(engine_id)
        chosen = default
        if recorded:
            candidate = (ROOT / recorded).resolve()
            if _inside_runtime(candidate) and (candidate / engine['marker']).is_file():
                chosen = candidate
        sources[engine_id] = chosen
    return {'python': python, 'sources': sources,
            'revisions': active.get('revisions') or {},
            'probe': active.get('probe') or {}}


def engine_python():
    return engine_settings()['python']


def engine_source(engine_id):
    return engine_settings()['sources'][engine_id]


def engine_installed(engine_id):
    source = engine_source(engine_id)
    return (source / ENGINES[engine_id]['marker']).is_file() and engine_python().is_file()


# ------------------------------------------------------------------------------ models

def pack_files(pack_id, required_only=True):
    return [entry for entry in PACKS[pack_id]['files'] if entry['required'] or not required_only]


def pack_download_bytes(pack_id):
    return sum(entry['sizeBytes'] for entry in pack_files(pack_id))


def pack_installed(pack_id):
    """A pack counts as installed only when every required file has its exact size and
    the marker written by the verified download is present."""
    folder = pack_dir(pack_id)
    if not (folder / 'installed.json').is_file():
        return False
    for entry in pack_files(pack_id):
        path = folder / entry['path']
        if not path.is_file() or path.stat().st_size != entry['sizeBytes']:
            return False
    return True


def pack_chain(pack_id):
    """A pack plus the base packs it needs, without duplicates and in install order."""
    chain = []
    for required in PACKS[pack_id].get('requires', []):
        for item in pack_chain(required):
            if item not in chain:
                chain.append(item)
    chain.append(pack_id)
    return chain


def installed_depth_packs():
    return [pack_id for pack_id in DEPTH_PACKS if pack_installed(pack_id)]


def installed_upscale_packs():
    return [pack_id for pack_id in UPSCALE_PACKS if pack_installed(pack_id)]


def backend_ready(backend_id):
    """What the interface and can_run report, without loading any model."""
    if backend_id == 'cystereo':
        return bool(installed_depth_packs()) and engine_installed('video-depth-anything')
    if backend_id == 'stereocrafter':
        return (all(pack_installed(p) for p in pack_chain('stereocrafter-inpainting'))
                and engine_installed('stereocrafter') and backend_ready('cystereo'))
    if backend_id == 'stereopilot':
        return (all(pack_installed(p) for p in pack_chain('stereopilot'))
                and engine_installed('stereopilot'))
    return False


# ------------------------------------------------------------------------------ ffmpeg

def ffmpeg_binary():
    """imageio-ffmpeg ships a private binary; a system ffmpeg is used when it is present."""
    configured = read_json(SETTINGS / 'ffmpeg.json').get('ffmpeg')
    if configured and Path(configured).is_file():
        return str(Path(configured).resolve())
    found = shutil.which('ffmpeg')
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return ''


def ffprobe_binary():
    configured = read_json(SETTINGS / 'ffmpeg.json').get('ffprobe')
    if configured and Path(configured).is_file():
        return str(Path(configured).resolve())
    return shutil.which('ffprobe') or ''


def ffmpeg_encoders():
    """Encoders the available ffmpeg build actually exposes. Empty when ffmpeg is absent."""
    binary = ffmpeg_binary()
    if not binary:
        return []
    try:
        output = subprocess.run([binary, '-hide_banner', '-encoders'], capture_output=True,
                                text=True, timeout=60,
                                creationflags=0x08000000 if os.name == 'nt' else 0).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    names = []
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0][:1] in ('V', 'A', 'S') and len(parts[0]) == 6:
            names.append(parts[1])
    return names


def configure_tls():
    # Honour the Windows trusted certificate store, including locally managed roots.
    # Certificate verification stays enabled.
    if os.name == 'nt':
        try:
            import truststore
            truststore.inject_into_ssl()
        except Exception:
            pass


# The local model library is deliberately not wired through model_options.decorate_config:
# models_dir() is a directory of packs while a registered reference is a single checkpoint
# file. A selected reference is resolved explicitly, per job, in tool.py and worker.py.
