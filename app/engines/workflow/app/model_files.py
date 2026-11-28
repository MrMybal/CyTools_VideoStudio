"""Model files referenced by workflows: locate them in the Tool or shared folders, download missing ones."""
import hashlib
import re
from pathlib import Path

from config import model_roots, models_dir

ALIASES = {'diffusion_models': ('unet',), 'unet': ('diffusion_models',), 'text_encoders': ('clip',), 'clip': ('text_encoders',)}
CATEGORIES = ['checkpoints', 'diffusion_models', 'unet', 'vae', 'text_encoders', 'clip', 'clip_vision', 'loras', 'controlnet', 'upscale_models',
              'style_models', 'embeddings', 'hypernetworks', 'gligen', 'photomaker', 'audio_encoders', 'model_patches', 'vae_approx', 'configs',
              'LLM', 'sams', 'sam2', 'insightface', 'facerestore_models', 'ultralytics', 'depthanything', 'latent_upscale_models', 'unknown']


def candidate_dirs(root, category):
    names = [category] + list(ALIASES.get(category, ())) if category else []
    return [root / name for name in names]


def locate(name, category, roots):
    """Find a model file by its ComfyUI-relative name in the model roots; learns the category."""
    name = str(name).replace('\\', '/').strip('/')
    if not name: return None
    for root in roots:
        for folder in candidate_dirs(root, category):
            path = folder / name
            if path.is_file(): return {'path': str(path), 'category': folder.name, 'root': str(root)}
    for root in roots:
        if not root.is_dir(): continue
        try: children = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith('.')]
        except OSError: continue
        for folder in children:
            path = folder / name
            if path.is_file(): return {'path': str(path), 'category': folder.name, 'root': str(root)}
    basename = Path(name).name
    if basename != name:
        for root in roots:
            for folder in candidate_dirs(root, category):
                path = folder / basename
                if path.is_file(): return {'path': str(path), 'category': folder.name, 'root': str(root), 'renamed': True}
    return None


def annotate(models, settings, catalog=None):
    """Attach status/path/category to each model entry from the analysis."""
    roots = model_roots(settings); index = (catalog or {}).get('modelIndex', {})
    for model in models:
        found = locate(model['name'], model.get('category', ''), roots)
        model['status'] = 'present' if found else 'missing'
        model['path'] = found['path'] if found else ''
        if found:
            model['category'] = found['category']
            try: model['sizeBytes'] = Path(found['path']).stat().st_size
            except OSError: pass
        elif not model.get('url'):
            hit = index.get(Path(model['name']).name.lower())
            if hit:
                model['url'] = hit.get('url', ''); model['category'] = model.get('category') or str(hit.get('save_path', '')).split('/')[0]
                model.setdefault('catalog', {'reference': hit.get('reference', ''), 'size': hit.get('size', ''), 'base': hit.get('base', '')})
    return models


def parse_size(text):
    match = re.match(r'([\d.]+)\s*([KMGT]?)B', str(text or '').strip(), re.I)
    if not match: return None
    value = float(match.group(1)); unit = match.group(2).upper()
    return int(value * {'': 1, 'K': 1024, 'M': 1024 ** 2, 'G': 1024 ** 3, 'T': 1024 ** 4}[unit])


def download_model(model, settings, *, destination=None, cancellation=None, progress=None, log=None):
    """Download one model into <destination or models dir>/<category>/<name> with resume and verification."""
    from cytools_core.downloads import DownloadManager
    url = str(model.get('url') or '').strip()
    if not url: raise ValueError(f'No download URL known for "{model["name"]}". Provide one in the Models tab or place the file manually.')
    if not url.startswith('https://'): raise ValueError('Only https model downloads are accepted')
    category = str(model.get('category') or '').strip() or 'unknown'
    if category == 'unknown': raise ValueError(f'Choose the model folder (category) for "{model["name"]}" before downloading')
    name = str(model['name']).replace('\\', '/').strip('/')
    if '..' in name.split('/'): raise ValueError('Invalid model name')
    root = Path(destination) if destination else models_dir(settings)
    folder = (root / category / name).parent; folder.mkdir(parents=True, exist_ok=True)
    manager = DownloadManager(folder, timeout=60)
    if log: log(f'Downloading {name} -> {folder}')
    result = manager.download(Path(name).name, url, sha256=(model.get('sha256') or None), size=model.get('sizeBytes') if model.get('sha256') else None,
                              headers={'User-Agent': 'CyTools-ComfyFlow/0.1'}, cancellation=cancellation, progress=progress)
    if result.get('state') != 'Completed': raise RuntimeError('Download did not complete: ' + str(result))
    return {'path': result['path'], 'category': category, 'name': name, 'cached': bool(result.get('cached'))}


def sha256_of(path, cancel=None):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            if cancel: cancel()
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk: break
            digest.update(chunk)
    return digest.hexdigest()
