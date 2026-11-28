"""Temporally consistent video depth, from the pinned Video Depth Anything checkout.

Runs inside the private engine interpreter only. The upstream package is imported from
its checkout under runtime/source, never vendored into this Tool.
"""
import gc
import sys
from pathlib import Path

import numpy as np
import torch

#: Backbone geometry, copied from the upstream run.py of the pinned revision.
MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}


class DepthError(RuntimeError):
    pass


def _import_upstream(source):
    source = str(Path(source).resolve())
    if not (Path(source) / 'video_depth_anything' / 'video_depth.py').is_file():
        raise DepthError('The Video Depth Anything checkout is missing: ' + source)
    if source not in sys.path:
        sys.path.insert(0, source)
    try:
        from video_depth_anything.video_depth import VideoDepthAnything
    except ImportError as exc:
        raise DepthError('The engine environment cannot import Video Depth Anything: '
                         + str(exc)) from exc
    return VideoDepthAnything


class DepthEstimator:
    """One loaded backbone. Created once per job and released with the worker process."""

    def __init__(self, source, checkpoint, encoder, device, fp32=False):
        if encoder not in MODEL_CONFIGS:
            raise DepthError('Unknown depth backbone: ' + str(encoder))
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise DepthError('The depth checkpoint is missing: ' + str(checkpoint))
        model_class = _import_upstream(source)
        self.encoder = encoder
        self.device = device
        self.fp32 = bool(fp32) or device == 'cpu'
        self.model = model_class(**MODEL_CONFIGS[encoder], metric=False)
        state = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
        if isinstance(state, dict) and 'model' in state and 'pretrained.cls_token' not in state:
            state = state['model']
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            raise DepthError('This checkpoint does not match the {} backbone: {} tensors are '
                             'missing, for example {}.'.format(encoder, len(missing), missing[0]))
        self.unexpected = list(unexpected)
        self.model = self.model.to(device).eval()

    def infer(self, frames, input_size=518, window=32):
        """frames: uint8 RGB [T, H, W, 3]. Returns float32 inverse depth [T, H, W].

        Larger values are nearer. The scale is relative and only consistent inside one
        call, which is why the pipeline aligns consecutive segments on their overlap.
        """
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise DepthError('Expected a [T, H, W, 3] uint8 array')
        import video_depth_anything.video_depth as upstream
        previous = upstream.INFER_LEN
        try:
            if window and window != previous:
                upstream.INFER_LEN = int(window)
            depths, _fps = self.model.infer_video_depth(
                frames, target_fps=-1, input_size=int(input_size), device=self.device,
                fp32=self.fp32)
        finally:
            upstream.INFER_LEN = previous
        depths = np.asarray(depths, dtype=np.float32)
        if depths.shape[0] != frames.shape[0]:
            depths = depths[:frames.shape[0]]
        return depths

    def close(self):
        self.model = None
        gc.collect()
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ sequence utilities

def align_to_reference(values, reference, valid=None):
    """Least squares scale and shift bringing `values` onto `reference`.

    Both arrays hold inverse depth on the same pixels. Returns (scale, offset); the
    identity is returned when the overlap carries no usable variation.
    """
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    b = np.asarray(reference, dtype=np.float64).reshape(-1)
    if valid is not None:
        keep = np.asarray(valid).reshape(-1)
        a, b = a[keep], b[keep]
    if a.size < 64:
        return 1.0, 0.0
    mean_a, mean_b = a.mean(), b.mean()
    variance = float(((a - mean_a) ** 2).mean())
    if variance < 1e-12:
        return 1.0, float(mean_b - mean_a)
    scale = float(((a - mean_a) * (b - mean_b)).mean() / variance)
    if not np.isfinite(scale) or scale <= 1e-6 or scale > 1e6:
        return 1.0, float(mean_b - mean_a)
    return scale, float(mean_b - scale * mean_a)


def detect_cuts(frames, threshold):
    """Indices where a hard cut starts, from the mean absolute difference of luma."""
    if threshold <= 0 or len(frames) < 2:
        return []
    luma = np.asarray([frame[::4, ::4].mean(axis=2) for frame in frames], dtype=np.float32) / 255.0
    difference = np.abs(luma[1:] - luma[:-1]).mean(axis=(1, 2))
    return [int(index + 1) for index, value in enumerate(difference) if value > threshold]


def temporal_filter(depths, strength, cuts=()):
    """Forward/backward exponential smoothing of the depth sequence.

    A cut resets the filter so the two shots never bleed into each other. The filter is
    symmetric, so it introduces no delay and no directional smear.
    """
    strength = float(max(0.0, min(1.0, strength)))
    if strength <= 0.0 or len(depths) < 2:
        return depths
    alpha = 1.0 - strength * 0.8
    cuts = set(int(index) for index in cuts)
    forward = np.empty_like(depths)
    forward[0] = depths[0]
    for index in range(1, len(depths)):
        forward[index] = depths[index] if index in cuts else \
            alpha * depths[index] + (1.0 - alpha) * forward[index - 1]
    backward = np.empty_like(depths)
    backward[-1] = depths[-1]
    for index in range(len(depths) - 2, -1, -1):
        backward[index] = depths[index] if index + 1 in cuts else \
            alpha * depths[index] + (1.0 - alpha) * backward[index + 1]
    return (forward + backward) * 0.5


def robust_range(samples, low_percentile, high_percentile):
    """Percentile range of the inverse depth, ignoring the extreme outliers."""
    flat = np.asarray(samples, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        return 0.0, 1.0
    low = float(np.percentile(flat, low_percentile))
    high = float(np.percentile(flat, high_percentile))
    if not np.isfinite(low) or not np.isfinite(high) or high - low < 1e-6:
        low, high = float(flat.min()), float(flat.max())
    if high - low < 1e-6:
        high = low + 1e-6
    return low, high


def normalize(depths, low, high):
    """Map inverse depth onto [0, 1] where 1 is the nearest plane."""
    return np.clip((np.asarray(depths, dtype=np.float32) - low) / (high - low), 0.0, 1.0)
