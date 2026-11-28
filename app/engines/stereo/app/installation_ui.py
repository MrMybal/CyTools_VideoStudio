"""VideoStudio storage binding for the isolated engine."""
from pathlib import Path
from cytools_core.shared_installation import InstallationStorage

def configure():
    storage = InstallationStorage(Path(__file__).resolve().parents[1])
    storage.apply_environment()
    return storage
