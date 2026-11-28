"""Real-ESRGAN upscaling, implemented directly on top of the published checkpoints.

The RRDBNet architecture is reimplemented here so the Tool does not drag in basicsr and
its pinned, ageing dependency set. The tensor names follow the official checkpoints, and
loading is strict: a checkpoint whose tensors do not match is refused instead of being
silently half-loaded.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDenseBlock(nn.Module):
    def __init__(self, features=64, growth=32):
        super().__init__()
        self.conv1 = nn.Conv2d(features, growth, 3, 1, 1)
        self.conv2 = nn.Conv2d(features + growth, growth, 3, 1, 1)
        self.conv3 = nn.Conv2d(features + 2 * growth, growth, 3, 1, 1)
        self.conv4 = nn.Conv2d(features + 3 * growth, growth, 3, 1, 1)
        self.conv5 = nn.Conv2d(features + 4 * growth, features, 3, 1, 1)
        self.activation = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.activation(self.conv1(x))
        x2 = self.activation(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.activation(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.activation(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, features, growth=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(features, growth)
        self.rdb2 = ResidualDenseBlock(features, growth)
        self.rdb3 = ResidualDenseBlock(features, growth)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    """Scale 4 by default; scale 2 unshuffles the input first, exactly like upstream."""

    def __init__(self, in_channels=3, out_channels=3, features=64, blocks=23, growth=32, scale=4):
        super().__init__()
        self.scale = scale
        first_channels = in_channels * {1: 16, 2: 4, 4: 1}[scale]
        self.conv_first = nn.Conv2d(first_channels, features, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(features, growth) for _ in range(blocks)])
        self.conv_body = nn.Conv2d(features, features, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(features, features, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(features, features, 3, 1, 1)
        self.conv_hr = nn.Conv2d(features, features, 3, 1, 1)
        self.conv_last = nn.Conv2d(features, out_channels, 3, 1, 1)
        self.activation = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        if self.scale == 2:
            feat = F.pixel_unshuffle(x, downscale_factor=2)
        elif self.scale == 1:
            feat = F.pixel_unshuffle(x, downscale_factor=4)
        else:
            feat = x
        feat = self.conv_first(feat)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.activation(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.activation(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        return self.conv_last(self.activation(self.conv_hr(feat)))


class UpscaleError(RuntimeError):
    pass


def _state_dict(checkpoint):
    payload = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
    for key in ('params_ema', 'params', 'state_dict'):
        if isinstance(payload, dict) and key in payload:
            return payload[key]
    if not isinstance(payload, dict):
        raise UpscaleError('This checkpoint does not contain a state dictionary.')
    return payload


def _infer_geometry(state):
    """Read the block count, the feature width and the scale out of the tensors."""
    blocks = 1 + max((int(name.split('.')[1]) for name in state
                      if name.startswith('body.') and name.split('.')[1].isdigit()), default=-1)
    if not blocks:
        raise UpscaleError('This checkpoint carries no RRDB body.')
    first = state.get('conv_first.weight')
    if first is None:
        raise UpscaleError('This checkpoint has no conv_first tensor: it is not an RRDBNet.')
    features, input_channels = int(first.shape[0]), int(first.shape[1])
    scale = {3: 4, 12: 2, 48: 1}.get(input_channels)
    if scale is None:
        raise UpscaleError('Unexpected input width in conv_first: ' + str(input_channels))
    growth = int(state['body.0.rdb1.conv1.weight'].shape[0])
    return {'blocks': blocks, 'features': features, 'scale': scale, 'growth': growth}


class Upscaler:
    """One loaded upscaler, applied tile by tile so the VRAM stays bounded."""

    def __init__(self, checkpoint, device, half=True, tile=384, overlap=16):
        state = _state_dict(checkpoint)
        geometry = _infer_geometry(state)
        self.scale = geometry['scale']
        self.geometry = geometry
        self.model = RRDBNet(features=geometry['features'], blocks=geometry['blocks'],
                             growth=geometry['growth'], scale=geometry['scale'])
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise UpscaleError('This checkpoint does not match the RRDBNet architecture: '
                               '{} missing and {} unexpected tensors.'
                               .format(len(missing), len(unexpected)))
        self.device = device
        self.half = bool(half) and device.startswith('cuda')
        self.model = self.model.to(device).eval()
        if self.half:
            self.model = self.model.half()
        self.tile = int(tile)
        self.overlap = int(overlap)

    @torch.no_grad()
    def run(self, image):
        """image: [3, H, W] float in [0, 1]. Returns [3, H*scale, W*scale]."""
        tensor = image.unsqueeze(0).to(self.device)
        tensor = tensor.half() if self.half else tensor.float()
        if not self.tile:
            return self.model(tensor)[0].float().clamp(0.0, 1.0)
        _batch, channels, height, width = tensor.shape
        output = torch.zeros((channels, height * self.scale, width * self.scale),
                             device=self.device, dtype=torch.float32)
        weight = torch.zeros((1, height * self.scale, width * self.scale),
                             device=self.device, dtype=torch.float32)
        step = max(16, self.tile - 2 * self.overlap)
        for top in range(0, height, step):
            for left in range(0, width, step):
                y0 = max(0, min(top, max(0, height - self.tile)))
                x0 = max(0, min(left, max(0, width - self.tile)))
                y1 = min(height, y0 + self.tile)
                x1 = min(width, x0 + self.tile)
                patch = tensor[:, :, y0:y1, x0:x1]
                result = self.model(patch)[0].float().clamp(0.0, 1.0)
                oy0, ox0 = y0 * self.scale, x0 * self.scale
                blend = torch.ones((1, result.shape[1], result.shape[2]), device=self.device)
                fade = self.overlap * self.scale
                if fade > 0:
                    ramp = torch.linspace(0.0, 1.0, fade, device=self.device)
                    if x0 > 0:
                        blend[:, :, :fade] *= ramp.view(1, 1, -1)
                    if x1 < width:
                        blend[:, :, -fade:] *= ramp.flip(0).view(1, 1, -1)
                    if y0 > 0:
                        blend[:, :fade, :] *= ramp.view(1, -1, 1)
                    if y1 < height:
                        blend[:, -fade:, :] *= ramp.flip(0).view(1, -1, 1)
                output[:, oy0:oy0 + result.shape[1], ox0:ox0 + result.shape[2]] += result * blend
                weight[:, oy0:oy0 + result.shape[1], ox0:ox0 + result.shape[2]] += blend
                if x1 >= width:
                    break
            if y1 >= height:
                break
        return (output / weight.clamp_min(1e-6)).clamp(0.0, 1.0)

    def close(self):
        self.model = None
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()
