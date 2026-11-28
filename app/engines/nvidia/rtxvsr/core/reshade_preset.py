"""ReShade presets and effect descriptions, independent of the interface."""
from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import ffmpeg_io, native_engine

DESCRIBE_TIMEOUT = 30


@dataclass
class Preset:
    """Enabled techniques in running order, plus per-file uniform values as text."""
    techniques: list[tuple[str, str]] = field(default_factory=list)
    values: dict[str, dict[str, str]] = field(default_factory=dict)
    definitions: str = ""


def _entries(value: str) -> list[tuple[str, str]]:
    return [tuple(item.strip().split("@", 1)) for item in value.split(",") if "@" in item]


def parse(text: str) -> Preset:
    preset = Preset()
    enabled, sorting, section = [], [], ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in ";#":
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        key, separator, value = line.partition("=")
        if not separator:
            continue
        key, value = key.strip(), value.strip()
        if section:
            preset.values.setdefault(section, {})[key] = value
        elif key == "Techniques":
            enabled = _entries(value)
        elif key == "TechniqueSorting":
            sorting = _entries(value)
        elif key == "PreprocessorDefinitions":
            preset.definitions = value
    preset.techniques = [item for item in sorting if item in enabled] + [item for item in enabled if item not in sorting]
    return preset


def render(preset: Preset) -> str:
    names = ",".join(f"{name}@{file}" for name, file in preset.techniques)
    lines = [f"Techniques={names}", f"TechniqueSorting={names}"]
    if preset.definitions:
        lines.append(f"PreprocessorDefinitions={preset.definitions}")
    for file in sorted(preset.values):
        if preset.values[file]:
            lines += ["", f"[{file}]"] + [f"{key}={value}" for key, value in sorted(preset.values[file].items())]
    return "\n".join(lines) + "\n"


def number_text(values) -> str:
    return ",".join(f"{value:.6g}" if isinstance(value, float) else str(value) for value in values)


def current_values(preset: Preset, file: str, uniform: dict) -> list:
    """The preset's value for a control, or the default written in the .fx file."""
    text = preset.values.get(file, {}).get(uniform["name"])
    defaults = uniform["value"]
    if text is None:
        return list(defaults)
    cast = float if uniform["type"] == "float" else int
    try:
        parsed = [cast(float(part)) for part in text.split(",")]
    except ValueError:
        return list(defaults)
    return (parsed + list(defaults)[len(parsed):])[:len(defaults)]


def slider_range(uniform: dict, values: list) -> tuple[float, float]:
    """Bounds from the effect, or room on both sides of the value when it declares none."""
    largest = max(abs(value) for value in values) if values else 0
    low = uniform.get("ui_min", min(0, min(values, default=0)*2))
    high = uniform.get("ui_max", max(1 if uniform["type"] == "float" else 10, largest*2))
    return low, high


def items(uniform: dict) -> list[str]:
    return [item for item in uniform.get("ui_items", "").split("\0") if item]


def effect_files(roots: list[Path]) -> list[Path]:
    found: dict[str, Path] = {}
    for root in roots:
        if root.is_dir():
            for path in sorted(root.rglob("*.fx")):
                found.setdefault(path.name, path)
    return list(found.values())


def describe(path: Path, roots: str) -> dict:
    """Ask the engine: it uses the real ReShade compiler, so this cannot drift from what will run."""
    engine = native_engine.engine_path()
    if engine is None:
        raise RuntimeError("cyvr_engine.exe is not built")
    result = subprocess.run([str(engine), "--describe", str(path), roots], capture_output=True, stdin=subprocess.DEVNULL,
                            timeout=DESCRIBE_TIMEOUT, creationflags=ffmpeg_io._CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", "replace").strip()[-300:] or f"exit {result.returncode}")
    return json.loads(result.stdout.decode("utf-8", "replace"))


def describe_all(roots: list[Path]) -> tuple[list[dict], list[tuple[str, str]]]:
    """Effects that compile, in file order, and the ones that do not with their reason."""
    joined = ";".join(str(root) for root in roots)
    files = effect_files(roots)
    with ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 4)//2)) as pool:
        jobs = [(path, pool.submit(describe, path, joined)) for path in files]
    effects, failures = [], []
    for path, job in jobs:
        try:
            effect = job.result()
            if effect["techniques"]:
                effects.append(effect)
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            failures.append((path.name, str(exc)))
    return effects, failures
