"""Compare real VSR pixels with a matched, non-AI bilinear enlargement."""
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .vr import StereoGeometry


@dataclass
class PreviewEvidence:
    reference: np.ndarray
    difference: np.ndarray
    mean_absolute_error: float
    changed_percent: float
    max_error: int
    quality: str
    timestamp: float
    fingerprint: str
    processing: str = ""


def analyze_preview(before, after, spec, timestamp):
    source = StereoGeometry(spec.layout, before.shape[1], before.shape[0])
    target = StereoGeometry(spec.layout, after.shape[1], after.shape[0])
    reference = np.empty_like(after)
    eyes = source.split(before)
    if spec.swap_eyes and len(eyes) == 2: eyes.reverse()
    width, height = target.eye_size
    for index, eye in enumerate(eyes):
        row, column = divmod(index, target.columns)
        reference[row*height:(row+1)*height, column*width:(column+1)*width] = np.asarray(
            Image.fromarray(eye).resize((width, height), Image.Resampling.BILINEAR))
    # Compute in strips to avoid allocating a full 8K floating point image.
    difference = np.empty_like(after)
    total, changed, maximum = 0, 0, 0
    for start in range(0, after.shape[0], 128):
        delta = np.abs(after[start:start+128].astype(np.int16) - reference[start:start+128].astype(np.int16))
        total += int(delta.sum())
        changed += int(np.count_nonzero(delta.max(axis=2) > 2))
        maximum = max(maximum, int(delta.max()))
        # The diagnostic view explicitly says x4; these are never export pixels.
        difference[start:start+128] = np.minimum(delta * 4, 255).astype(np.uint8)
    from .optional_effects import processing_label
    return PreviewEvidence(reference, difference, total / after.size,
        100 * changed / (after.shape[0]*after.shape[1]), maximum,
        spec.quality, timestamp, spec.settings_fingerprint(), processing_label(spec))
