"""CyModelHub integration for this Tool’s model catalogue."""
from cytools_core.model_assets import ModelAssets, discovered, package

assets = ModelAssets()


from pathlib import Path


def detect_local_models():
    from studio_settings import ROOT, absolute, load
    from model_setup import MODEL_SUFFIXES
    config = load()
    locations = [ROOT/'data/models', *[absolute(item['path']) for item in config['modelLocations']]]
    if config.get('stereoModelDir'):
        locations.append(absolute(config['stereoModelDir']))
    paths = set()
    for location in locations:
        candidates = location.rglob('*') if location.is_dir() else [location]
        paths.update(str(path.resolve()) for path in candidates
                     if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES)
    return [{'path': path, 'verify': 'hashes'} for path in sorted(paths)]
