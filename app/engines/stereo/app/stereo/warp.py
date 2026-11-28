"""Depth to disparity, and the forward splatting that synthesises the opposite eye.

The warp is a soft z-buffer forward splat computed at a horizontal subpixel resolution:
each source sample is spread over two neighbouring subpixel bins, weighted by how near
it is, so a nearer surface wins over a farther one instead of averaging with it. The
same pass returns the coverage map, which is the real occlusion signal: a destination
pixel no source sample reached is a disocclusion, and one reached only by a stretched
neighbourhood is an unreliable pixel that must be filled rather than smeared.
"""
import torch
import torch.nn.functional as F

#: A destination pixel below this coverage is treated as a hole to fill.
HOLE_COVERAGE = 0.35


def disparity_from_depth(depth, parameters, width):
    """Signed horizontal disparity in pixels. Positive means nearer than the screen.

    `depth` is the normalised inverse depth in [0, 1], 1 being the nearest plane.
    """
    floor = float(parameters['depth_floor'])
    ceiling = float(parameters['depth_ceiling'])
    if ceiling - floor < 1e-3:
        ceiling = floor + 1e-3
    shaped = ((depth - floor) / (ceiling - floor)).clamp(0.0, 1.0)
    gamma = float(parameters['disparity_gamma'])
    if abs(gamma - 1.0) > 1e-3:
        shaped = shaped.clamp_min(1e-6) ** gamma
    convergence = float(parameters['convergence'])
    span = max(convergence, 1.0 - convergence, 1e-3)
    from pipeline_spec import max_disparity_pixels
    budget = max_disparity_pixels(width, parameters)
    return (shaped - convergence) / span * budget, shaped


def refine_depth_edges(depth, frame, strength, radius=2):
    """Edge-aware sharpening of the depth against the colour frame.

    A joint bilateral pass pulls the depth discontinuity onto the colour discontinuity,
    which is what removes the halo of background pixels dragged along an object border.
    `depth` is [1, 1, H, W] and `frame` is [1, 3, H, W], both float in [0, 1].
    """
    strength = float(max(0.0, min(1.0, strength)))
    if strength <= 0.0:
        return depth
    window = 2 * radius + 1
    guide = frame.mean(dim=1, keepdim=True)
    patches_depth = F.unfold(depth, window, padding=radius)
    patches_guide = F.unfold(guide, window, padding=radius)
    center = patches_guide[:, window * window // 2:window * window // 2 + 1, :]
    colour_weight = torch.exp(-((patches_guide - center) ** 2) / (2 * 0.06 ** 2))
    total = colour_weight.sum(dim=1, keepdim=True).clamp_min(1e-6)
    filtered = (patches_depth * colour_weight).sum(dim=1, keepdim=True) / total
    filtered = filtered.view_as(depth)
    return depth * (1.0 - strength) + filtered * strength


def splat(frame, shift, depth, *, supersample=2, softness=12.0):
    """Forward splat one frame along x.

    frame:  [3, H, W] float in [0, 1]
    shift:  [H, W] signed horizontal displacement in pixels
    depth:  [H, W] normalised depth in [0, 1], 1 nearest, used for the soft z-buffer
    Returns (colour [3, H, W], coverage [H, W], warped_depth [H, W]).
    """
    channels, height, width = frame.shape
    supersample = max(1, int(supersample))
    bins = width * supersample
    device, dtype = frame.device, torch.float32
    frame = frame.to(dtype)
    shift = shift.to(dtype)
    depth = depth.to(dtype)

    xs = torch.arange(width, device=device, dtype=dtype).unsqueeze(0).expand(height, width)
    destination = (xs + shift) * supersample
    base = torch.floor(destination)
    fraction = destination - base
    base = base.to(torch.int64)

    weight = torch.exp(softness * depth)
    rows = torch.arange(height, device=device, dtype=torch.int64).unsqueeze(1).expand(height, width)

    colour_accumulator = torch.zeros((channels, height * bins), device=device, dtype=dtype)
    weight_accumulator = torch.zeros((height * bins,), device=device, dtype=dtype)
    coverage_accumulator = torch.zeros((height * bins,), device=device, dtype=dtype)
    depth_accumulator = torch.zeros((height * bins,), device=device, dtype=dtype)

    for offset, tap in ((0, 1.0 - fraction), (1, fraction)):
        index = base + offset
        valid = (index >= 0) & (index < bins) & (tap > 0)
        flat = (rows * bins + index.clamp(0, bins - 1)).reshape(-1)
        keep = valid.reshape(-1)
        flat = flat[keep]
        tap_weight = tap.reshape(-1)[keep]
        soft = (weight.reshape(-1)[keep]) * tap_weight
        weight_accumulator.index_add_(0, flat, soft)
        coverage_accumulator.index_add_(0, flat, tap_weight)
        depth_accumulator.index_add_(0, flat, depth.reshape(-1)[keep] * soft)
        for channel in range(channels):
            colour_accumulator[channel].index_add_(
                0, flat, frame[channel].reshape(-1)[keep] * soft)

    colour_accumulator = colour_accumulator.view(channels, height, width, supersample).sum(dim=3)
    weight_sum = weight_accumulator.view(height, width, supersample).sum(dim=2)
    coverage = coverage_accumulator.view(height, width, supersample).sum(dim=2)
    depth_sum = depth_accumulator.view(height, width, supersample).sum(dim=2)

    safe = weight_sum.clamp_min(1e-8)
    colour = colour_accumulator / safe.unsqueeze(0)
    warped_depth = depth_sum / safe
    empty = coverage <= 1e-6
    colour = torch.where(empty.unsqueeze(0), torch.zeros_like(colour), colour)
    warped_depth = torch.where(empty, torch.zeros_like(warped_depth), warped_depth)
    return colour, coverage, warped_depth


def hole_mask(coverage, dilate=2, threshold=HOLE_COVERAGE):
    """True where the destination pixel must be filled instead of trusted."""
    mask = (coverage < threshold).to(torch.float32).unsqueeze(0).unsqueeze(0)
    dilate = int(max(0, dilate))
    if dilate:
        mask = F.max_pool2d(mask, kernel_size=2 * dilate + 1, stride=1, padding=dilate)
    return mask[0, 0] > 0.5


def eye_shifts(disparity, eye_mode):
    """Displacement applied to the source for each eye, following the chosen mode."""
    if eye_mode == 'symmetric':
        return disparity * 0.5, disparity * -0.5
    if eye_mode == 'right_only':
        return None, -disparity
    if eye_mode == 'left_only':
        return disparity, None
    raise ValueError('Unknown eye mode: ' + str(eye_mode))
