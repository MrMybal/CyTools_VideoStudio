"""Where the vendored provider code keeps its settings, inside this Tool's data folder."""
import json
import os
import uuid
from pathlib import Path

from .. import DATA, SETTINGS  # noqa: F401  (re-exported for credentials.py)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {} if default is None else default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(temp, path)
    return path
