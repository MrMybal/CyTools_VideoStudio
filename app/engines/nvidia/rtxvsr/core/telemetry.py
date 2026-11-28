"""GPU telemetry for the status footer, sampled from nvidia-smi.

Deliberately a subprocess poll rather than a Python NVML binding: nvidia-smi is
already guaranteed present (the app needs the driver anyway), so this adds no
dependency and cannot fail the build.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import dataclass

LOGGER = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

_QUERY = "name,utilization.gpu,temperature.gpu,memory.used,memory.total,utilization.encoder,utilization.decoder"


@dataclass(frozen=True)
class GpuStats:
    name: str
    utilisation: int      # percent
    temperature: int      # degrees C
    memory_used: int      # MiB
    memory_total: int     # MiB
    encoder: int = 0
    decoder: int = 0

    @property
    def memory_fraction(self) -> float:
        return self.memory_used / self.memory_total if self.memory_total else 0.0

    def summary(self) -> str:
        return (
            f"GPU {self.utilisation}% · ENC {self.encoder}% · DEC {self.decoder}% · "
            f"VRAM {self.memory_used / 1024:.1f}/{self.memory_total / 1024:.0f} GB"
        )


def sample() -> GpuStats | None:
    """Read the GPU's current state, or None if it cannot be read."""
    try:
        res = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=_CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        LOGGER.debug("nvidia-smi unavailable: %s", exc)
        return None

    if res.returncode != 0 or not res.stdout.strip():
        return None

    try:
        name, util, temp, used, total, encoder, decoder = (
            part.strip() for part in res.stdout.strip().splitlines()[0].split(",")
        )
        return GpuStats(
            name=name,
            utilisation=int(util),
            temperature=int(temp),
            memory_used=int(used),
            memory_total=int(total),
            encoder=int(encoder), decoder=int(decoder),
        )
    except (ValueError, IndexError) as exc:
        LOGGER.debug("could not parse nvidia-smi output %r: %s", res.stdout, exc)
        return None


def gpu_name() -> str:
    stats = sample()
    return stats.name if stats else "No NVIDIA GPU detected"
