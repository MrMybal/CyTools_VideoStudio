"""Locate the pinned CyUI snapshot without importing a GUI or GPU backend."""
from pathlib import Path
import sys


def cyui_path():
    root = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))
    return root / 'vendor/cyui'


def ensure_cyui():
    path = str(cyui_path())
    if path not in sys.path:
        sys.path.insert(0, path)
