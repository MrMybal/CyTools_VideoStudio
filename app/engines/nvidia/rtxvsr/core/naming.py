"""Choosing an output path that does not destroy an existing file.

Upscaling a two-hour film is expensive enough that silently overwriting a
previous result is unacceptable. Names are therefore made unique by default,
Windows Explorer style: ``movie.mp4``, ``movie (2).mp4``, ``movie (3).mp4``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

LOGGER = logging.getLogger(__name__)

# Refuse to spin forever if a directory somehow holds thousands of collisions.
MAX_ATTEMPTS = 9999

_SUFFIXED = re.compile(r"^(?P<stem>.*?) \((?P<index>\d+)\)$")


def unique_path(path: Path) -> Path:
    """Return ``path``, or the first free ``name (n)`` variant beside it.

    Counting resumes from an existing "(n)" suffix rather than nesting another
    one, so re-running a job never produces "movie (2) (2).mp4".
    """
    path = Path(path)
    if not path.exists():
        return path

    stem, suffix, parent = path.stem, path.suffix, path.parent
    match = _SUFFIXED.match(stem)
    if match:
        stem = match.group("stem")
        start = int(match.group("index")) + 1
    else:
        start = 2

    for index in range(start, start + MAX_ATTEMPTS):
        candidate = parent / f"{stem} ({index}){suffix}"
        if not candidate.exists():
            if candidate != path:
                LOGGER.info(
                    "%s already exists; writing %s instead", path.name, candidate.name
                )
            return candidate

    raise FileExistsError(
        f"Could not find a free name for {path.name} after {MAX_ATTEMPTS} attempts."
    )


def resolve_output(path: Path, *, overwrite: bool) -> Path:
    """Final output path for a job, honouring an explicit overwrite request."""
    if overwrite:
        return Path(path)
    return unique_path(path)
