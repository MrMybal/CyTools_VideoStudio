"""VR geometry. Packing is explicit; image aspect alone cannot identify stereo."""
from __future__ import annotations

from ..i18n import tr
import re
from dataclasses import dataclass
from pathlib import Path

LAYOUTS = {"mono": "Une image (2D ou VR mono)", "sbs": "Côte à côte — SBS complet",
           "hsbs": "Side by side — demi-largeur", "tb": "Dessus / dessous — complet",
           "htb": "Dessus / dessous — demi-hauteur"}
PROJECTIONS = {"flat": "Écran plat / cinéma 3D", "180": "VR 180° équirectangulaire",
               "360": "VR 360° équirectangulaire", "fisheye180": "VR 180° fisheye (projection conservée)"}


@dataclass(frozen=True)
class StereoGeometry:
    layout: str
    width: int
    height: int

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f"Unknown layout: {self.layout}")
        if min(self.width, self.height) <= 0:
            raise ValueError("Invalid dimensions")
        if self.width % self.columns or self.height % self.rows:
            raise ValueError(tr('La séparation des yeux tombe sur un demi-pixel. Vérifiez le format.'))

    @property
    def columns(self):
        return 2 if self.layout in ("sbs", "hsbs") else 1

    @property
    def rows(self):
        return 2 if self.layout in ("tb", "htb") else 1

    @property
    def eye_size(self):
        return self.width // self.columns, self.height // self.rows

    def split(self, frame):
        w, h = self.eye_size
        return [frame[y*h:(y+1)*h, x*w:(x+1)*w]
                for y in range(self.rows) for x in range(self.columns)]


def detect_vr(path: Path, stereo_mode: str = "") -> tuple[str, str, str]:
    """Only explicit filename tokens or container metadata; never guess from pixels."""
    name = Path(path).stem.lower()
    tokens = set(re.split(r"[^a-z0-9]+", name))
    layout = "mono"
    reason = "Aucun marqueur stéréo ; vérifier manuellement si nécessaire."
    for candidates, value in [( {"hsbs", "halfsbs"}, "hsbs"), ({"sbs", "lr", "3dh"}, "sbs"),
                              ({"htb", "hou", "halfou"}, "htb"), ({"tb", "ou", "3dv"}, "tb")]:
        if tokens & candidates:
            layout, reason = value, "Disposition indiquée dans le nom du fichier."
            break
    if stereo_mode in ("left_right", "top_bottom"):
        layout = "sbs" if stereo_mode == "left_right" else "tb"
        reason = "Disposition lue dans les métadonnées du conteneur."
    projection = "360" if tokens & {"360", "vr360"} else "180" if tokens & {"180", "vr180"} else "flat"
    return layout, projection, reason


def align_packed(width: float, height: float, layout: str) -> tuple[int, int]:
    g = StereoGeometry(layout, 16, 16)
    # Each eye, not just the combined frame, must be 8-pixel aligned.
    return (max(8*g.columns, round(width / (8*g.columns)) * 8*g.columns),
            max(8*g.rows, round(height / (8*g.rows)) * 8*g.rows))


def validate_export(spec, plan):
    if spec.encode.format == "h264" and max(plan.output_width, plan.output_height) > 4096:
        raise ValueError(tr('H.264 NVENC est limité à 4096 pixels par côté. Choisissez HEVC pour la 6K / 8K.'))
    if spec.encode.resolve().hardware and max(plan.output_width, plan.output_height) > 8192:
        raise ValueError(tr('Cet export NVENC dépasse 8192 pixels par côté. Réduisez la cible.'))


def metadata(spec, plan) -> dict:
    from .optional_effects import engine_labels
    g = StereoGeometry(spec.layout, plan.output_width, plan.output_height)
    return {"application": "CyTools VideoStudio", "version": 1,
            "layout": spec.layout, "projection": spec.projection,
            "width": g.width, "height": g.height,
            "stored_eye_size": list(g.eye_size), "eyes_swapped": spec.swap_eyes,
            "color": "SDR BT.709", "engine": " → ".join(engine_labels(spec)) or "Resize only",
            "rtx_vsr": spec.rtx_vsr,
            "chain_order": list(spec.chain_order),
            "dlss_super_resolution": spec.dlss_sr,
            "dlss_super_resolution_mode": spec.dlss_sr_mode if spec.dlss_sr else None,
            "dlss5_neural_rendering": spec.dlss5,
            "dlss5_style": spec.dlss_style if spec.dlss5 else None,
            "dlss5_strength": spec.dlss_strength if spec.dlss5 else None,
            "reshade_preset": spec.reshade_preset if spec.reshade else None,
            "reshade_mix": spec.reshade_mix if spec.reshade else None,
            "effects_provider": "Visual Enhancer CLI" if spec.dlss5 or spec.dlss_sr or spec.reshade else None,
            "projection_preserved": True}
