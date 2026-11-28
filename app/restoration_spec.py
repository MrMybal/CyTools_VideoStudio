"""Shared request fields and defaults for VideoStudio and the Python GPU worker."""
from copy import deepcopy

GIB = 1024 ** 3
DEVICE_OPTIONS = ('auto', 'cuda', 'rocm', 'xpu', 'mps', 'cpu')
PRECISIONS = ('auto', 'fp32', 'fp16', 'bf16')
ENCODERS = (
    'h264', 'hevc', 'prores', 'h264_nvenc', 'hevc_nvenc',
)
STAGES = ('artifact_model', 'upscale_model', 'detail_model')
MODEL_SUFFIXES = ('.safetensors', '.pth', '.pt')
MODEL_PRESETS = {
    'SwinIR Color JPEG Q10 (1×)': (
        '006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg10.pth',
        'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg10.pth',
        '0005b707e0e6f75b4d13c7447e2f184858ddbdcec95aa7eb8c07e8afa1d26bd9',
        'https://github.com/JingyunLiang/SwinIR/blob/main/LICENSE',
    ),
    'Real-ESRGAN General (4×)': (
        'realesr-general-x4v3.pth',
        'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth',
        '8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292',
        'https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE',
    ),
}


def integer(default, minimum, maximum, description):
    return dict(type='integer', default=default, minimum=minimum, maximum=maximum, description=description)


def number(default, minimum, maximum, description):
    return dict(type='number', default=default, minimum=minimum, maximum=maximum, description=description)


def choice(options, default, description):
    return dict(type='string', enum=list(options), default=default, description=description)


def checkpoint(description):
    return dict(type='string', default='', description=description + ' Use an absolute path or sha256:<digest> from CyModelHub.', **{'x-cy-kind': 'File'})


PROPERTIES = {
    'source': {'type': 'string', 'minLength': 1, 'x-cy-kind': 'Video'},
    'artifact_model': checkpoint('Scale-1 model to reduce block artifacts and ringing before resizing.'),
    'upscale_model': checkpoint('Super-resolution model. Zero scale follows its native scale.'),
    'detail_model': checkpoint('Optional scale-1 restoration model applied after upscaling.'),
    'scale': integer(0, 0, 4, '0 uses the upscale model scale, or 1 without a model. Without weights, scales above 1 use bicubic resizing.'),
    'detail_strength': number(0.2, 0, 1, 'Strength of the edge enhancement applied after the models.'),
    'device': choice(DEVICE_OPTIONS, 'auto', 'Auto selects an available accelerator, falling back to CPU if none is available.'),
    'gpu_index': integer(0, 0, 31, 'Device index in the GPU worker environment.'),
    'precision': choice(PRECISIONS, 'auto', 'Auto uses a fast precision supported by the hardware and checkpoint.'),
    'vram_fraction': number(0.82, 0.1, 0.97, 'Fraction of GPU memory currently free that the worker can use for this run.'),
    'batch_size': integer(0, 0, 32, '0 lets the worker select a batch size for the available memory.'),
    'tile_size': integer(0, 0, 2048, '0 picks a tile size for the available memory. Explicit tiles must be at least 64 pixels.'),
    'tile_overlap': integer(24, 0, 96, 'Context pixels around model tiles. Increase it to reduce edge seams.'),
    'start_seconds': number(0, 0, 86400, 'Start decoding at this timestamp.'),
    'frame_limit': integer(0, 0, 1000000, '0 processes the whole selected clip. Use a short limit to check a model.'),
    'fps': number(0, 0, 240, '0 uses the source nominal rate. A positive value at least 1 normalizes to this output frame rate.'),
    'encoder': choice(ENCODERS, 'h264', 'Software H.264/HEVC/ProRes or an optional NVIDIA NVENC encoder.'),
    'quality': integer(19, 0, 51, 'H.264/HEVC CRF or NVENC CQ. ProRes uses profile 422.'),
    'threads': integer(2, 1, 16, 'Upper bound for Torch CPU threads and the FFmpeg decoder and encoder.'),
    'copy_audio': {'type': 'boolean', 'default': True, 'description': 'Include the first audio track when present, encoded as AAC.'},
}
SCHEMA = {
    'type': 'object', 'properties': PROPERTIES, 'required': ['source'], 'additionalProperties': False,
}


def params(values):
    from jsonschema import validate
    output = {key: deepcopy(spec['default']) for key, spec in PROPERTIES.items() if 'default' in spec}
    output.update(values)
    validate(output, SCHEMA)
    if 0 < output['tile_size'] < 64 or 0 < output['fps'] < 1:
        raise ValueError('Use tile_size 0 or at least 64, and fps 0 or at least 1.')
    return output
