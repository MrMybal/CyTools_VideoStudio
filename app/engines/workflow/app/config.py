"""Workflow analysis settings. The host supplies the connection per worker."""
import json
import os
from pathlib import Path
import uuid

APP = Path(__file__).resolve().parent
ROOT = APP.parent
DATA = ROOT / 'data'
SETTINGS_FILE = DATA / 'settings/workflows.json'
MANAGER_RAW = 'https://raw.githubusercontent.com/Comfy-Org/ComfyUI-Manager/main/'
DEFAULTS = {
    'backend': 'external',
    'externalUrl': 'http://127.0.0.1:8188',
    'externalCustomNodesDir': '',
    'externalPython': '',
    'sharedModelDirs': [],
    'modelsDir': '',
    'autoInstallNodePacks': False,
    'autoInstallModels': False,
    'runInstallScripts': False,
    'embedded': {'port': 8199, 'engineRef': '', 'torchIndex': 'https://download.pytorch.org/whl/cu128', 'device': 'auto',
                 'engineRepository': 'https://github.com/Comfy-Org/ComfyUI.git', 'extraArgs': []},
    'catalogSources': {'extensionNodeMap': MANAGER_RAW + 'extension-node-map.json',
                       'customNodeList': MANAGER_RAW + 'custom-node-list.json',
                       'modelList': MANAGER_RAW + 'model-list.json'},
    'registryUrl': 'https://api.comfy.org',
    'startEmbeddedOnDemand': True,
    'stopEmbeddedAfterJob': False,
    'freeMemoryAfterJob': False,
    'workflowTimeoutSeconds': 7200,
}


def read_json(path, default=None):
    try: return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError): return default


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def load_settings():
    stored = read_json(SETTINGS_FILE, {})
    settings = json.loads(json.dumps(DEFAULTS))
    if isinstance(stored, dict):
        for key, value in stored.items():
            if key in ('embedded', 'catalogSources') and isinstance(value, dict): settings[key].update(value)
            elif key in DEFAULTS: settings[key] = value
    if not isinstance(settings['sharedModelDirs'], list): settings['sharedModelDirs'] = []
    settings['sharedModelDirs'] = [str(d) for d in settings['sharedModelDirs'] if isinstance(d, str) and d.strip()]
    url = os.environ.get('VIDEOSTUDIO_COMFY_URL')
    if url:
        settings.update(backend='external', externalUrl=url, freeMemoryAfterJob=False)
    locations = json.loads(os.environ.get('VIDEOSTUDIO_MODEL_LOCATIONS', '[]'))
    for location in locations:
        model = Path(location['path'])
        settings['sharedModelDirs'].append(str(model if model.is_dir() else model.parent))
    return settings


def save_settings(settings):
    clean = {k: v for k, v in settings.items() if k in DEFAULTS}
    write_json(SETTINGS_FILE, clean)
    return clean


def models_dir(settings):
    value = str(settings.get('modelsDir') or '').strip()
    return Path(value) if value else DATA / 'models'


def model_roots(settings):
    roots = [models_dir(settings)]
    for item in settings.get('sharedModelDirs', []):
        path = Path(item)
        if path.is_dir() and path.resolve() not in [r.resolve() for r in roots]: roots.append(path)
    return roots


def workflows_dir(): return DATA / 'workflows'
