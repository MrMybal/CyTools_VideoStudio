"""Measuring a source before converting it, and saying what it will cost in artifacts.

Everything here is measured on frames actually decoded from the file. Nothing is guessed
from the container metadata alone, and every risk carries the measurement that raised it.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)

QUALITY_ORDER = ('poor', 'fair', 'good', 'excellent')


def _luma(frame):
    weights = torch.tensor([0.2126, 0.7152, 0.0722], device=frame.device,
                           dtype=frame.dtype).view(3, 1, 1)
    return (frame * weights).sum(dim=0, keepdim=True)


def sharpness(frame):
    """Variance of the Laplacian: low means blur, whether optical or from the codec."""
    luma = _luma(frame).unsqueeze(0)
    kernel = LAPLACIAN.to(frame.device, frame.dtype)
    response = F.conv2d(F.pad(luma, (1, 1, 1, 1), mode='replicate'), kernel)
    return float(response.var())


def texture_energy(frame):
    """Mean gradient magnitude: how much the depth network has to work with."""
    luma = _luma(frame)
    dx = (luma[:, :, 1:] - luma[:, :, :-1]).abs().mean()
    dy = (luma[:, 1:, :] - luma[:, :-1, :]).abs().mean()
    return float((dx + dy) * 0.5)


def blockiness(frame):
    """Extra discontinuity on the 8 pixel grid, which is the signature of a hard codec."""
    luma = _luma(frame)[0]
    height, width = luma.shape
    if width < 24 or height < 24:
        return 0.0
    columns = (luma[:, 1:] - luma[:, :-1]).abs().mean(dim=0)
    rows = (luma[1:, :] - luma[:-1, :]).abs().mean(dim=1)
    grid_columns = columns[7::8]
    grid_rows = rows[7::8]
    other_columns = torch.cat([columns[i::8] for i in range(7)])
    other_rows = torch.cat([rows[i::8] for i in range(7)])
    reference = float(torch.cat([other_columns, other_rows]).mean()) + 1e-6
    grid = float(torch.cat([grid_columns, grid_rows]).mean())
    return max(0.0, grid / reference - 1.0)


def darkness(frame):
    luma = _luma(frame).reshape(-1)
    return {'mean': float(luma.mean()),
            'p05': float(torch.quantile(luma, 0.05)),
            'p95': float(torch.quantile(luma, 0.95)),
            'shadowFraction': float((luma < 0.08).float().mean())}


def motion(previous, current):
    """Mean absolute difference plus the dominant translation between two real frames."""
    from .inpaint import global_translation
    difference = float((current - previous).abs().mean())
    dx, dy = global_translation(current, previous, maximum=min(current.shape[-1] // 3, 200))
    return {'difference': difference, 'dx': int(dx), 'dy': int(dy),
            'translation': float(math.hypot(dx, dy))}


def zoom_factor(previous, current):
    """Best scale between two frames, searched over a small range around 1."""
    height, width = current.shape[-2:]
    crop = current[:, height // 4:3 * height // 4, width // 4:3 * width // 4]
    crop = _luma(crop)
    best, best_score = 1.0, -1.0
    source = _luma(previous).unsqueeze(0)
    for scale in (0.94, 0.97, 1.0, 1.03, 1.06):
        resized = F.interpolate(source, scale_factor=scale, mode='bilinear',
                                align_corners=False, recompute_scale_factor=False)[0]
        rh, rw = resized.shape[-2:]
        if rh < crop.shape[-2] or rw < crop.shape[-1]:
            continue
        top = (rh - crop.shape[-2]) // 2
        left = (rw - crop.shape[-1]) // 2
        window = resized[:, top:top + crop.shape[-2], left:left + crop.shape[-1]]
        a = window - window.mean()
        b = crop - crop.mean()
        score = float((a * b).mean() / (a.std() * b.std() + 1e-6))
        if score > best_score:
            best, best_score = scale, score
    return {'scale': best, 'score': round(best_score, 4)}


def depth_statistics(depth):
    """What the depth map implies for the stereo: range, edges and hole surface."""
    tensor = torch.as_tensor(depth, dtype=torch.float32)
    if tensor.ndim == 3:
        tensor = tensor[tensor.shape[0] // 2]
    low = float(torch.quantile(tensor.reshape(-1), 0.02))
    high = float(torch.quantile(tensor.reshape(-1), 0.98))
    span = max(high - low, 1e-6)
    normalised = ((tensor - low) / span).clamp(0.0, 1.0)
    gradient = (normalised[:, 1:] - normalised[:, :-1]).abs()
    strong = float((gradient > 0.08).float().mean())
    return {'span': span, 'edgeFraction': strong,
            'foregroundFraction': float((normalised > 0.65).float().mean()),
            'flat': bool(float(normalised.std()) < 0.06)}


def score(metrics, source):
    """Turn the measurements into one confidence, one expectation and a list of risks."""
    risks = []
    confidence = 1.0

    def penalise(amount, code, severity, detail, measurement):
        nonlocal confidence
        confidence -= amount
        risks.append({'code': code, 'severity': severity, 'detail': detail,
                      'measurement': measurement})

    pixels = source['width'] * source['height']
    bits_per_pixel = (source.get('bit_rate', 0) / max(source.get('fps', 1), 1)) / max(pixels, 1)
    if source.get('bit_rate') and bits_per_pixel < 0.035:
        penalise(0.20, 'heavy_compression', 'high',
                 'The source carries very few bits per pixel. Compression blocks are read as '
                 'depth edges and produce shimmering disocclusions.',
                 {'bitsPerPixel': round(bits_per_pixel, 4)})
    elif source.get('bit_rate') and bits_per_pixel < 0.08:
        penalise(0.08, 'moderate_compression', 'medium',
                 'The source is fairly compressed; expect some noise on object borders.',
                 {'bitsPerPixel': round(bits_per_pixel, 4)})
    if metrics['blockiness'] > 0.35:
        penalise(0.10, 'coding_blocks', 'medium',
                 'A regular 8 pixel grid is visible in the picture.',
                 {'blockiness': round(metrics['blockiness'], 3)})
    if metrics['sharpness'] < 1.5e-4:
        penalise(0.18, 'motion_blur', 'high',
                 'The sampled frames are soft. Blurred borders give a soft depth edge and a '
                 'wide, poorly defined disocclusion.',
                 {'laplacianVariance': metrics['sharpness']})
    elif metrics['sharpness'] < 5e-4:
        penalise(0.07, 'soft_image', 'low', 'The picture is slightly soft.',
                 {'laplacianVariance': metrics['sharpness']})
    if metrics['texture'] < 0.012:
        penalise(0.15, 'low_texture', 'high',
                 'Large flat areas. Relative depth is poorly constrained there and can drift '
                 'between frames.', {'gradientEnergy': round(metrics['texture'], 5)})
    if metrics['darkness']['mean'] < 0.12 or metrics['darkness']['shadowFraction'] > 0.55:
        penalise(0.12, 'dark_scene', 'medium',
                 'Most of the picture sits in the shadows, where the depth network has little '
                 'signal.', metrics['darkness'])
    if metrics['motion']['difference'] > 0.12:
        penalise(0.14, 'fast_motion', 'high',
                 'Consecutive frames differ a lot. Temporal filtering helps less and the '
                 'background search in neighbouring frames is refused more often.',
                 {'frameDifference': round(metrics['motion']['difference'], 4)})
    elif metrics['motion']['difference'] > 0.06:
        penalise(0.05, 'moderate_motion', 'low', 'Noticeable motion between frames.',
                 {'frameDifference': round(metrics['motion']['difference'], 4)})
    if abs(metrics['zoom']['scale'] - 1.0) > 0.04:
        penalise(0.08, 'fast_zoom', 'medium',
                 'The framing changes scale quickly, which makes the depth range move.',
                 metrics['zoom'])
    if min(source['width'], source['height']) < 480:
        penalise(0.10, 'low_resolution', 'medium',
                 'A small source leaves few pixels for the synthesised view.',
                 {'width': source['width'], 'height': source['height']})
    depth = metrics.get('depth')
    if depth:
        if depth['flat']:
            penalise(0.15, 'flat_depth', 'high',
                     'The estimated depth is almost constant: the result will look like a flat '
                     'plane whatever the disparity.', {'span': round(depth['span'], 5)})
        if depth['edgeFraction'] > 0.10:
            penalise(0.08, 'large_disocclusions', 'medium',
                     'Many strong depth edges. A large surface has to be filled; prefer the '
                     'symmetric eye mode and the high inpainting quality.',
                     {'edgeFraction': round(depth['edgeFraction'], 4)})
    confidence = max(0.0, min(1.0, confidence))
    quality = 'excellent' if confidence >= 0.85 else 'good' if confidence >= 0.65 \
        else 'fair' if confidence >= 0.4 else 'poor'
    return confidence, quality, risks


def recommend(metrics, source, confidence):
    """Parameters this clip actually needs, ready to be sent to convert_stereo3d."""
    codes = {risk['code'] for risk in metrics.get('risks', [])}
    recommended = {'quality_preset': 'high' if confidence < 0.75 else 'balanced',
                   'eye_mode': 'symmetric', 'comfort_mode': 'standard'}
    if 'fast_motion' in codes:
        recommended['temporal_strength'] = 0.35
        recommended['background_search_frames'] = 2
    if {'low_texture', 'flat_depth'} & codes:
        recommended['depth_encoder'] = 'vitl'
        recommended['temporal_strength'] = 0.75
    if {'heavy_compression', 'coding_blocks', 'motion_blur', 'soft_image'} & codes:
        recommended['depth_sharpness'] = 0.7
        recommended['upscale_enabled'] = True
        recommended['upscale_model'] = 'realesrgan_x2plus'
        recommended['upscale_stage'] = 'before_stereo'
    if 'dark_scene' in codes:
        recommended['depth_encoder'] = 'vitl'
    if 'large_disocclusions' in codes:
        recommended['inpainting_quality'] = 'high'
        recommended['background_search_frames'] = 8
    if min(source['width'], source['height']) < 480:
        recommended['upscale_enabled'] = True
        recommended['upscale_model'] = 'realesrgan_x2plus'
    if confidence < 0.4:
        recommended['max_disparity_percent'] = 1.6
        recommended['comfort_mode'] = 'strict'
    return recommended


def summarise(frames, depth=None, source=None):
    """Run every measurement on the sampled frames and build the report payload."""
    source = source or {}
    sharpnesses, textures, blocks, darks = [], [], [], []
    motions, zooms = [], []
    previous = None
    for index, frame in enumerate(frames):
        sharpnesses.append(sharpness(frame))
        textures.append(texture_energy(frame))
        blocks.append(blockiness(frame))
        darks.append(darkness(frame))
        if previous is not None and index % 2 == 1:
            motions.append(motion(previous, frame))
            zooms.append(zoom_factor(previous, frame))
        previous = frame
    metrics = {
        'sharpness': float(np.median(sharpnesses)) if sharpnesses else 0.0,
        'texture': float(np.median(textures)) if textures else 0.0,
        'blockiness': float(np.median(blocks)) if blocks else 0.0,
        'darkness': {key: float(np.median([item[key] for item in darks])) for key in darks[0]}
        if darks else {'mean': 0.0, 'p05': 0.0, 'p95': 0.0, 'shadowFraction': 0.0},
        'motion': {'difference': float(np.median([m['difference'] for m in motions])) if motions
                   else 0.0,
                   'translation': float(np.median([m['translation'] for m in motions]))
                   if motions else 0.0},
        'zoom': {'scale': float(np.median([z['scale'] for z in zooms])) if zooms else 1.0,
                 'score': float(np.median([z['score'] for z in zooms])) if zooms else 0.0},
    }
    if depth is not None:
        metrics['depth'] = depth_statistics(depth)
    confidence, quality, risks = score(metrics, source)
    metrics['risks'] = risks
    return {'metrics': metrics, 'confidence': round(confidence, 3),
            'expected_stereo_quality': quality, 'risks': risks,
            'recommended_parameters': recommend(metrics, source, confidence)}
