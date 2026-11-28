"""GPU model loading and adaptive inference for frame-wise video restoration."""
from dataclasses import dataclass
from math import lcm, sqrt
from pathlib import Path

import torch
from torch.nn import functional as F

from restoration_spec import GIB, MODEL_SUFFIXES, STAGES

MIB = 1024 ** 2


@dataclass(frozen=True)
class Target:
    name: str
    kind: str
    device: torch.device
    index: int
    total: int = 0
    free: int = 0

    def remaining(self):
        if self.kind in ('cuda', 'rocm'):
            free, _ = torch.cuda.mem_get_info(self.index)
            return free + max(0, torch.cuda.memory_reserved(self.index) - torch.cuda.memory_allocated(self.index))
        if self.kind == 'xpu':
            return xpu_memory(self.index)[0] + max(0, torch.xpu.memory_reserved(self.index) - torch.xpu.memory_allocated(self.index))
        if self.kind == 'mps':
            return max(0, self.total - torch.mps.driver_allocated_memory())
        return self.free

    def clear(self):
        if self.kind in ('cuda', 'rocm'):
            torch.cuda.empty_cache()
        elif self.kind == 'xpu':
            torch.xpu.empty_cache()
        elif self.kind == 'mps':
            torch.mps.empty_cache()

    def peak(self):
        if self.kind in ('cuda', 'rocm'):
            return torch.cuda.max_memory_allocated(self.index)
        if self.kind == 'xpu':
            return torch.xpu.max_memory_allocated(self.index)
        return None

    def describe(self):
        result = {'backend': self.kind, 'name': self.name, 'index': self.index,
                  'vram_total_bytes': None if self.kind == 'mps' else self.total or None,
                  'vram_free_bytes': None if self.kind == 'mps' else self.free or None}
        if self.kind == 'mps':
            result.update(recommended_working_set_bytes=self.total, available_working_set_bytes=self.free)
        return result


def xpu_memory(index):
    query = getattr(torch.xpu.memory, 'mem_get_info', None)
    if query:
        return query(index)
    return 0, int(torch.xpu.get_device_properties(index).total_memory)


def select_target(requested, index):
    cuda_kind = 'rocm' if torch.version.hip else 'cuda'
    if requested in ('auto', cuda_kind) and torch.cuda.is_available():
        if index >= torch.cuda.device_count():
            raise ValueError(f'{cuda_kind} device {index} is unavailable.')
        torch.cuda.set_device(index)
        free, total = torch.cuda.mem_get_info(index)
        return Target(torch.cuda.get_device_name(index), cuda_kind, torch.device('cuda', index), index, total, free)
    xpu = getattr(torch, 'xpu', None)
    if requested in ('auto', 'xpu') and xpu is not None and xpu.is_available():
        if index >= xpu.device_count():
            raise ValueError(f'XPU device {index} is unavailable.')
        xpu.set_device(index)
        free, total = xpu_memory(index)
        return Target(xpu.get_device_name(index), 'xpu', torch.device('xpu', index), index, total, free)
    if requested in ('auto', 'mps') and torch.backends.mps.is_available():
        if index:
            raise ValueError('MPS exposes only device index 0.')
        budget = torch.mps.recommended_max_memory()
        free = max(0, budget - torch.mps.driver_allocated_memory())
        return Target('Apple Metal', 'mps', torch.device('mps'), 0, budget, free)
    if requested in ('auto', 'cpu'):
        return Target('CPU', 'cpu', torch.device('cpu'), 0)
    raise ValueError(f'The selected PyTorch build or driver does not provide {requested} compute.')


def device_inventory():
    targets = []
    if torch.cuda.is_available():
        kind = 'rocm' if torch.version.hip else 'cuda'
        targets.extend(select_target(kind, index).describe() for index in range(torch.cuda.device_count()))
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        targets.extend(select_target('xpu', index).describe() for index in range(torch.xpu.device_count()))
    if torch.backends.mps.is_available():
        targets.append(select_target('mps', 0).describe())
    targets.append(select_target('cpu', 0).describe())
    return {'torch_version': str(torch.__version__), 'devices': targets}


def precision_for(model, target, requested):
    half = target.kind in ('cuda', 'rocm', 'xpu', 'mps') and model.supports_half
    if target.kind in ('cuda', 'rocm'):
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    else:
        bf16 = target.kind == 'xpu' and getattr(torch.xpu, 'is_bf16_supported', lambda: False)()
    bf16 = bf16 and model.supports_bfloat16
    if requested == 'auto':
        return torch.float16 if half and target.kind != 'mps' else torch.bfloat16 if bf16 else torch.float32
    if requested == 'fp16' and not half or requested == 'bf16' and not bf16:
        raise ValueError(f'{model.architecture.id} does not support {requested} on {target.kind}.')
    return {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[requested]


class ModelStage:
    def __init__(self, role, path, target, precision):
        from spandrel import ImageModelDescriptor, ModelLoader, ModelTiling
        path = Path(path).expanduser()
        if not path.is_file() or path.suffix.lower() not in MODEL_SUFFIXES:
            raise ValueError(f'{role}: choose an existing .safetensors, .pth or .pt weights file.')
        if path.suffix.lower() == '.safetensors':
            from safetensors.torch import load_file
            weights = load_file(str(path), device='cpu')
        else:
            version = tuple(int(part) for part in str(torch.__version__).split('.')[:2])
            if version < (2, 6):
                raise ValueError('PyTorch 2.6 or newer is required for .pth and .pt files. Use safetensors or update the environment.')
            weights = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(weights, dict):
            for key in ('params_ema', 'params', 'state_dict', 'model'):
                if isinstance(weights.get(key), dict):
                    weights = weights[key]
                    break
        if not isinstance(weights, dict) or not weights or not all(isinstance(v, torch.Tensor) for v in weights.values()):
            raise ValueError(f'{role}: the file must contain an image model weights dictionary.')
        model = ModelLoader(device='cpu').load_from_state_dict(weights)
        if not isinstance(model, ImageModelDescriptor):
            raise ValueError(f'{role}: choose a single-image restoration or super-resolution architecture.')
        if not model.input_channels == model.output_channels or model.input_channels not in (1, 3):
            raise ValueError(f'{role}: the checkpoint must preserve either RGB or luminance channels.')
        if role == 'upscale_model' and not 2 <= model.scale <= 4:
            raise ValueError('The upscaler must have a native scale between 2x and 4x.')
        if role != 'upscale_model' and model.scale != 1:
            raise ValueError(f'{role}: choose a checkpoint that preserves image size (1x).')
        self.role, self.name, self.scale = role, path.name, model.scale
        architecture = model.architecture.id
        # The official SwinIR inference supports tiles. Align them to its
        # attention windows and trim a halo before stitching each output.
        self.tiled = model.tiling == ModelTiling.SUPPORTED or architecture == 'SwinIR'
        window = int(model.model.window_size) if architecture == 'SwinIR' else 1
        self.alignment = lcm(max(1, model.size_requirements.multiple_of), window)
        self.dtype = precision_for(model, target, precision)
        # BF16 uses mixed precision. SwinIR's attention bias can promote one
        # matmul operand to FP32, so its weights and input stay in FP32.
        self.mixed = self.dtype == torch.bfloat16
        self.model = model.to(device=target.device, dtype=torch.float32 if self.mixed else self.dtype).eval()

    def describe(self):
        return {'role': self.role, 'file': self.name, 'architecture': self.model.architecture.id,
                'scale': self.scale, 'dtype': str(self.dtype).removeprefix('torch.'),
                'mixed_precision': self.mixed, 'external_tiling': self.tiled}

    def apply(self, images, tile, overlap, check):
        if self.mixed:
            with torch.autocast(device_type=images.device.type, dtype=self.dtype):
                return self.apply_tiles(images, tile, overlap, check)
        return self.apply_tiles(images, tile, overlap, check)

    def apply_tiles(self, images, tile, overlap, check):
        if not self.tiled or images.shape[-2] <= tile and images.shape[-1] <= tile:
            check()
            return self.forward(images)

        n, _, height, width = images.shape
        scale = self.scale
        # Align tile origins where models use fixed attention-window multiples.
        multiple = self.alignment
        step = max(multiple, tile // multiple * multiple)
        halo = (overlap + multiple - 1) // multiple * multiple
        output = torch.empty((n, 3, height * scale, width * scale), device=images.device, dtype=images.dtype)
        for y in range(0, height, step):
            for x in range(0, width, step):
                check()
                ys, xs = max(0, y - halo), max(0, x - halo)
                ye, xe = min(height, y + step), min(width, x + step)
                patch = images[..., ys:min(height, ye + halo), xs:min(width, xe + halo)].contiguous()
                value = self.forward(patch)
                output[..., y*scale:ye*scale, x*scale:xe*scale] = value[..., (y-ys)*scale:(ye-ys)*scale,
                                                                         (x-xs)*scale:(xe-xs)*scale]
        return output

    def forward(self, rgb):
        if self.model.input_channels == 3:
            return self.infer(rgb).to(dtype=rgb.dtype)
        luminance = rgb[:, :1] * 0.299 + rgb[:, 1:2] * 0.587 + rgb[:, 2:3] * 0.114
        corrected = self.infer(luminance).to(dtype=rgb.dtype)
        if self.scale != 1:
            rgb, luminance = resize(rgb, self.scale), resize(luminance, self.scale)
        return (rgb + (corrected - luminance)).clamp_(0, 1)

    def infer(self, value):
        return self.model(value.to(dtype=torch.float32 if self.mixed else self.dtype))


def resize(images, scale):
    return F.interpolate(images, scale_factor=scale, mode='bicubic', align_corners=False).clamp_(0, 1)


def edge_detail(images, strength):
    if strength:
        smooth = F.avg_pool2d(images, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        residual = (images - smooth).clamp_(-0.12, 0.12)
        return torch.add(images, residual, alpha=strength).clamp_(0, 1)
    return images


@dataclass
class Plan:
    batch: int
    tile: int
    budget: int
    retries: int = 0
    peak_batch: int = 0

    def shrink(self):
        if self.batch > 1:
            self.batch = max(1, self.batch // 2)
        elif self.tile > 64:
            self.tile = max(64, self.tile // 2)
        else:
            return False
        self.retries += 1
        return True


def make_plan(p, target, width, height, scale, has_weights, host_free):
    pixels = width * height
    available = target.remaining()
    if target.kind == 'xpu' and not target.free:
        budget = int(target.total * p['vram_fraction'] / 2)
    else:
        budget = min(int(target.free * p['vram_fraction']), available) if target.kind != 'cpu' else 0
    workspace = max(64 * MIB, budget) if target.kind != 'cpu' else min(2 * GIB, max(64*MIB, host_free // 8))
    # Conservative first pass. Accelerators can shrink the plan after a real allocation failure.
    per_pixel = 750 if has_weights else 32
    max_edge = max(width, height, width * scale if p['detail_model'] else 0,
                   height * scale if p['detail_model'] else 0)
    suggested = int(sqrt(workspace / per_pixel / 3))
    tile = p['tile_size'] or max(64, min(2048, ((min(max_edge, suggested) + 31) // 32) * 32))
    area = min(pixels * (scale ** 2 if p['detail_model'] else 1), (tile + 2 * p['tile_overlap']) ** 2)
    working_set = area * per_pixel + pixels * 3 * 4 * (1 + 3 * scale ** 2)
    host_per_frame = pixels * 3 * (1 + scale ** 2)
    host_limit = max(1, min(32, (host_free // 12) // max(1, host_per_frame * 2)))
    auto_batch = min(32, host_limit, max(1, workspace // max(1, working_set)))
    if target.kind == 'cpu':
        auto_batch = min(4, auto_batch)
    batch = min(p['batch_size'] or auto_batch, host_limit)
    return Plan(batch, tile, budget)


def memory_error(error):
    if isinstance(error, torch.OutOfMemoryError):
        return True
    message = str(error).lower()
    return any(marker in message for marker in ('out of memory', 'failed to allocate', 'cudnn_status_alloc_failed'))


class Pipeline:
    def __init__(self, p, target, width, height, host_free):
        self.target = target
        self.models = {
            role: ModelStage(role, p[role], target, p['precision']) for role in STAGES if p[role]
        }
        upscaler = self.models.get('upscale_model')
        model_scale = upscaler.scale if upscaler else 0
        if model_scale and p['scale'] not in (0, model_scale):
            raise ValueError(f'The selected upscaler is {model_scale}x. Set scale to 0 or {model_scale}.')
        self.scale = p['scale'] or model_scale or 1
        self.strength, self.overlap = p['detail_strength'], p['tile_overlap']
        self.plan = make_plan(p, target, width, height, self.scale, bool(self.models), host_free)

    @torch.inference_mode()
    def apply(self, array, check):
        check()
        rgb = torch.from_numpy(array).permute(0, 3, 1, 2).to(self.target.device, dtype=torch.float32).div_(255)
        for role in STAGES:
            model = self.models.get(role)
            if model:
                rgb = model.apply(rgb, self.plan.tile, self.overlap, check)
            elif role == 'upscale_model' and self.scale > 1:
                rgb = resize(rgb, self.scale)
        rgb = edge_detail(rgb, self.strength)
        return rgb.mul_(255).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
