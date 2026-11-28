"""Filling the areas a disocclusion opened in the synthesised eye.

Three levels, from the cheapest to the one that actually looks right:

* ``fast``     copies the background side of each hole run. A disocclusion always opens
               next to the background, never next to the foreground, so choosing the
               farther of the two borders is the geometrically correct answer.
* ``balanced`` adds a masked diffusion so the copied band stops looking like a smear.
* ``high``     first looks for the *real* background in neighbouring frames: parallax and
               camera motion have already revealed, a few frames earlier or later, what
               the current frame hides. Only candidates that agree photometrically with
               the surrounding valid pixels are accepted, so fast or complex motion falls
               back to the local fill instead of ghosting.
"""
import torch
import torch.nn.functional as F


def _nearest_valid_left(values, valid):
    """For every pixel, the value of the nearest valid pixel at or to its left.

    values: [C, H, W]; valid: [H, W] boolean. Returns ([C, H, W], [H, W] found mask).
    """
    channels, height, width = values.shape
    index = torch.arange(width, device=values.device).unsqueeze(0).expand(height, width)
    marked = torch.where(valid, index, torch.full_like(index, -1))
    running = torch.cummax(marked, dim=1).values
    found = running >= 0
    source = running.clamp_min(0)
    gathered = torch.gather(values, 2, source.unsqueeze(0).expand(channels, height, width))
    return gathered, found


def _nearest_valid(values, valid, reverse=False):
    """Nearest valid pixel of the row, on the left by default or on the right."""
    if not reverse:
        return _nearest_valid_left(values, valid)
    gathered, found = _nearest_valid_left(torch.flip(values, dims=[2]),
                                          torch.flip(valid, dims=[1]))
    return torch.flip(gathered, dims=[2]), torch.flip(found, dims=[1])


def run_widths(mask):
    """Horizontal width of the hole each pixel belongs to, 0 on valid pixels.

    A narrow run is filled invisibly from its two borders; a wide one is where the
    visible artifacts live, so the two are counted separately in the report.
    """
    height, width = mask.shape
    valid = ~mask
    index = torch.arange(width, device=mask.device).unsqueeze(0).expand(height, width)
    left = torch.cummax(torch.where(valid, index, torch.full_like(index, -1)), dim=1).values
    right = torch.flip(torch.cummin(torch.flip(
        torch.where(valid, index, torch.full_like(index, width)), dims=[1]), dim=1).values,
        dims=[1])
    return torch.where(mask, (right - left - 1).clamp_min(0), torch.zeros_like(index))


def background_fill(colour, depth, mask):
    """Copy each hole run from its background border.

    colour: [3, H, W], depth: [H, W] warped depth (1 nearest), mask: [H, W] holes.
    """
    valid = ~mask
    stacked = torch.cat([colour, depth.unsqueeze(0)], dim=0)
    left, left_found = _nearest_valid(stacked, valid, reverse=False)
    right, right_found = _nearest_valid(stacked, valid, reverse=True)
    left_depth, right_depth = left[3], right[3]
    # The farther border is the background one; a smaller normalised depth is farther.
    take_left = (left_found & ~right_found) | \
                (left_found & right_found & (left_depth <= right_depth))
    chosen = torch.where(take_left.unsqueeze(0), left[:3], right[:3])
    nothing = (~left_found) & (~right_found)
    if bool(nothing.any()):
        row_mean = (colour * valid.unsqueeze(0)).sum(dim=2, keepdim=True) / \
            valid.sum(dim=1).clamp_min(1).view(1, -1, 1)
        chosen = torch.where(nothing.unsqueeze(0), row_mean.expand_as(chosen), chosen)
    return torch.where(mask.unsqueeze(0), chosen, colour)


def masked_diffusion(colour, mask, iterations=24, horizontal_bias=2.0):
    """Relax the filled band towards its border, without touching the valid pixels."""
    if iterations <= 0 or not bool(mask.any()):
        return colour
    current = colour.unsqueeze(0)
    hole = mask.to(colour.dtype).view(1, 1, *mask.shape)
    kernel = torch.tensor([[0.0, 1.0, 0.0],
                           [horizontal_bias, 0.0, horizontal_bias],
                           [0.0, 1.0, 0.0]], device=colour.device, dtype=colour.dtype)
    kernel = (kernel / kernel.sum()).view(1, 1, 3, 3).expand(colour.shape[0], 1, 3, 3)
    for _ in range(int(iterations)):
        blurred = F.conv2d(F.pad(current, (1, 1, 1, 1), mode='replicate'), kernel,
                           groups=colour.shape[0])
        current = current * (1 - hole) + blurred * hole
    return current[0]


def soften_seam(composite, mask, width):
    """Blur only the narrow band that straddles the border of a filled area.

    The valid pixels outside the band and the filled pixels inside it both keep their
    value; only the step between them is smoothed, so nothing invalid is pulled in.
    """
    width = int(max(0, width))
    if width == 0 or not bool(mask.any()):
        return composite
    hole = mask.to(composite.dtype).view(1, 1, *mask.shape)
    kernel = 2 * width + 1
    grown = F.max_pool2d(hole, kernel, stride=1, padding=width)
    shrunk = -F.max_pool2d(-hole, kernel, stride=1, padding=width)
    band = (grown - shrunk).clamp(0.0, 1.0)
    blurred = F.avg_pool2d(F.pad(composite.unsqueeze(0), (width,) * 4, mode='replicate'),
                           kernel, stride=1)
    return (composite.unsqueeze(0) * (1.0 - band) + blurred * band)[0]


def translate(image, dx, dy):
    """Integer shift with edge replication, used to compensate a global camera move."""
    dx, dy = int(round(dx)), int(round(dy))
    if dx == 0 and dy == 0:
        return image
    padded = F.pad(image.unsqueeze(0), (abs(dx), abs(dx), abs(dy), abs(dy)), mode='replicate')[0]
    height, width = image.shape[-2:]
    top = abs(dy) - dy
    left = abs(dx) - dx
    return padded[..., top:top + height, left:left + width]


def global_translation(current, other, maximum=96):
    """Dominant translation between two frames, by phase correlation.

    Returns (dx, dy) in pixels: how much `other` must move to land on `current`.
    """
    a = current.mean(dim=0)
    b = other.mean(dim=0)
    height, width = a.shape
    window_y = torch.hann_window(height, device=a.device, dtype=torch.float32).unsqueeze(1)
    window_x = torch.hann_window(width, device=a.device, dtype=torch.float32).unsqueeze(0)
    window = window_y * window_x
    fa = torch.fft.rfft2((a - a.mean()) * window)
    fb = torch.fft.rfft2((b - b.mean()) * window)
    cross = fa * torch.conj(fb)
    cross = cross / cross.abs().clamp_min(1e-8)
    correlation = torch.fft.irfft2(cross, s=(height, width))
    index = int(torch.argmax(correlation))
    dy, dx = divmod(index, width)
    if dy > height // 2:
        dy -= height
    if dx > width // 2:
        dx -= width
    if abs(dx) > maximum or abs(dy) > maximum:
        return 0, 0
    return int(dx), int(dy)


def temporal_background(target_colour, target_depth, mask, candidates, threshold=0.12):
    """Fill holes with real background pixels taken from neighbouring frames.

    `candidates` is a list of (colour [3,H,W], coverage [H,W], depth [H,W]) already warped
    into the same eye and already aligned on the current frame. A candidate is used only
    where it is valid, where it is *farther* than anything already chosen, and only if the
    whole candidate agrees with the current frame on the pixels both consider valid.
    Returns (colour, remaining mask, how many pixels each accepted candidate filled).
    """
    from .warp import HOLE_COVERAGE
    colour = target_colour.clone()
    remaining = mask.clone()
    best_depth = torch.full_like(target_depth, 2.0)
    used = []
    valid_here = ~mask
    for position, (candidate_colour, candidate_coverage, candidate_depth) in enumerate(candidates):
        if not bool(remaining.any()):
            break
        candidate_valid = candidate_coverage >= HOLE_COVERAGE
        shared = candidate_valid & valid_here
        count = int(shared.sum())
        if count < 256:
            continue
        error = ((candidate_colour - target_colour).abs().mean(dim=0)[shared]).mean()
        if float(error) > threshold:
            continue
        usable = remaining & candidate_valid & (candidate_depth < best_depth)
        filled = int(usable.sum())
        if not filled:
            continue
        colour = torch.where(usable.unsqueeze(0), candidate_colour, colour)
        best_depth = torch.where(usable, candidate_depth, best_depth)
        remaining = remaining & ~usable
        used.append({'candidate': position, 'pixels': filled, 'error': round(float(error), 4)})
    return colour, remaining, used


#: A hole wider than this many pixels cannot be reconstructed from its borders alone.
WIDE_HOLE_PIXELS = 12


def fill(colour, depth, mask, quality, *, candidates=(), threshold=0.12, feather_width=3):
    """Apply the level of filling asked for, and report what was used."""
    if not bool(mask.any()):
        return colour, {'holePixels': 0, 'wideHolePixels': 0, 'temporal': [], 'quality': quality}
    original = colour
    hole_pixels = int(mask.sum())
    wide_pixels = int((run_widths(mask) > WIDE_HOLE_PIXELS).sum())
    temporal = []
    remaining = mask
    # The temporal search is driven by background_search_frames, not by the quality level:
    # a parameter the caller sets must reach the engine whatever the preset says.
    if candidates:
        colour, remaining, temporal = temporal_background(colour, depth, mask, candidates,
                                                          threshold)
    filled = background_fill(colour, depth, remaining)
    if quality in ('balanced', 'high'):
        filled = masked_diffusion(filled, remaining, iterations=24 if quality == 'high' else 12)
    composite = torch.where(mask.unsqueeze(0), filled, original)
    composite = soften_seam(composite, mask, feather_width if quality != 'fast' else 0)
    return composite, {'holePixels': hole_pixels, 'wideHolePixels': wide_pixels,
                       'temporalPixels': sum(item['pixels'] for item in temporal),
                       'temporal': temporal, 'quality': quality}
