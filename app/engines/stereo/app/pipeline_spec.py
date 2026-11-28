"""Shared vocabulary of the conversion pipeline.

This module is imported by the manifest generator, the runtime handlers, the interface
and the worker, so a preset, an enumeration or a resolution rule exists exactly once.
It imports nothing heavy: no torch, no OpenCV, no ImGui.
"""

# --------------------------------------------------------------------------- formats

#: Packing layouts of the final file. "half" formats keep the source frame size by
#: squeezing each eye; "full" formats keep full per-eye resolution and double the frame.
OUTPUT_FORMATS = ('sbs_half', 'sbs_full', 'top_bottom_half', 'top_bottom_full',
                  'separate_eyes', 'anaglyph_red_cyan')

FORMAT_LABELS = {
    'sbs_half': 'Side-by-Side half width (most common for VR players)',
    'sbs_full': 'Side-by-Side full width (two full frames, widest file)',
    'top_bottom_half': 'Top-Bottom half height',
    'top_bottom_full': 'Top-Bottom full height',
    'separate_eyes': 'Two files, one per eye',
    'anaglyph_red_cyan': 'Single red/cyan file, for checking depth without a headset',
}

#: Matroska StereoMode values written for the formats that have one.
MATROSKA_STEREO_MODE = {'sbs_half': 'left_right', 'sbs_full': 'left_right',
                        'top_bottom_half': 'top_bottom', 'top_bottom_full': 'top_bottom'}
#: ISO/IEC 23008-12 st3d stereo_indication_type used in the MP4 box.
MP4_STEREO_MODE = {'sbs_half': 2, 'sbs_full': 2, 'top_bottom_half': 1, 'top_bottom_full': 1}

CONTAINERS = ('mp4', 'mkv')
VIDEO_CODECS = ('h264', 'h265', 'h264_nvenc', 'hevc_nvenc', 'av1_nvenc', 'ffv1')
CODEC_TO_ENCODER = {'h264': 'libx264', 'h265': 'libx265', 'h264_nvenc': 'h264_nvenc',
                    'hevc_nvenc': 'hevc_nvenc', 'av1_nvenc': 'av1_nvenc', 'ffv1': 'ffv1'}
ENCODER_PRESETS = ('ultrafast', 'veryfast', 'fast', 'medium', 'slow', 'slower')
PIXEL_FORMATS = ('yuv420p', 'yuv444p', 'yuv420p10le')

EYE_MODES = ('symmetric', 'right_only', 'left_only')
COMFORT_MODES = ('off', 'standard', 'strict')
#: Hard cap on the disparity, as a percentage of the frame width.
COMFORT_LIMITS = {'off': 8.0, 'standard': 3.0, 'strict': 1.8}

INPAINTING_BACKENDS = ('classical', 'stereocrafter')
INPAINTING_QUALITIES = ('fast', 'balanced', 'high')
NORMALIZATION_MODES = ('auto', 'global', 'progressive')
DEVICES = ('auto', 'cuda', 'cpu')
PRECISIONS = ('fp16', 'fp32')
DEPTH_ENCODERS = ('vits', 'vitb', 'vitl')
UPSCALE_STAGES = ('before_stereo', 'after_stereo')
UPSCALE_MODELS = ('realesrgan_x2plus', 'realesrgan_x4plus', 'realesrgan_anime')
UPSCALE_MODEL_TO_PACK = {'realesrgan_x2plus': 'upscale-realesrgan-x2plus',
                         'realesrgan_x4plus': 'upscale-realesrgan-x4plus',
                         'realesrgan_anime': 'upscale-realesrgan-anime'}
RESIZE_MODES = ('fit', 'cover', 'stretch')
TARGET_RESOLUTIONS = ('source', '1280x720', '1920x1080', '2560x1440', '3840x2160', 'custom')

QUALITY_PRESETS = ('fast', 'balanced', 'high', 'ultra')

#: Values a preset supplies when the caller leaves the parameter null. A value given
#: explicitly always wins: presets complete the request, they never overwrite it.
PRESET_VALUES = {
    'fast': {'depth_encoder': 'vits', 'depth_input_size': 392, 'depth_window_frames': 32,
             'temporal_strength': 0.30, 'inpainting_quality': 'fast',
             'background_search_frames': 0, 'occlusion_dilate': 1,
             'supersample_factor': 1, 'precision': 'fp16'},
    'balanced': {'depth_encoder': 'vits', 'depth_input_size': 518, 'depth_window_frames': 32,
                 'temporal_strength': 0.50, 'inpainting_quality': 'balanced',
                 'background_search_frames': 4, 'occlusion_dilate': 2,
                 'supersample_factor': 2, 'precision': 'fp16'},
    'high': {'depth_encoder': 'vitl', 'depth_input_size': 518, 'depth_window_frames': 32,
             'temporal_strength': 0.65, 'inpainting_quality': 'high',
             'background_search_frames': 8, 'occlusion_dilate': 3,
             'supersample_factor': 3, 'precision': 'fp16'},
    'ultra': {'depth_encoder': 'vitl', 'depth_input_size': 700, 'depth_window_frames': 32,
              'temporal_strength': 0.75, 'inpainting_quality': 'high',
              'background_search_frames': 12, 'occlusion_dilate': 3,
              'supersample_factor': 4, 'precision': 'fp32'},
}
PRESET_KEYS = tuple(PRESET_VALUES['fast'])


def apply_preset(parameters):
    """Return a copy where every preset-driven parameter left null carries its preset value."""
    resolved = dict(parameters)
    preset = PRESET_VALUES[resolved.get('quality_preset') or 'balanced']
    applied = []
    for key, value in preset.items():
        if resolved.get(key) is None:
            resolved[key] = value
            applied.append(key)
    resolved['_preset_applied'] = applied
    return resolved


# ------------------------------------------------------------------- resolution rules

def even(value):
    """Encoders with chroma subsampling need even dimensions."""
    value = int(round(value))
    return max(2, value - (value % 2))


def scaled_size(width, height, target_resolution, target_width, target_height, resize_mode):
    """The per-eye picture size before packing, resolved exactly like the worker does."""
    if target_resolution == 'source':
        return even(width), even(height)
    if target_resolution == 'custom':
        wanted_w, wanted_h = int(target_width or width), int(target_height or height)
    else:
        wanted_w, wanted_h = (int(part) for part in target_resolution.split('x'))
    if resize_mode == 'stretch':
        return even(wanted_w), even(wanted_h)
    ratio = min(wanted_w / width, wanted_h / height) if resize_mode == 'fit' \
        else max(wanted_w / width, wanted_h / height)
    return even(width * ratio), even(height * ratio)


def packed_size(width, height, output_format):
    """The pixel size actually written into the file, for the announced resolution."""
    if output_format == 'sbs_full':
        return even(width * 2), even(height)
    if output_format == 'sbs_half':
        return even(width), even(height)
    if output_format == 'top_bottom_full':
        return even(width), even(height * 2)
    if output_format == 'top_bottom_half':
        return even(width), even(height)
    return even(width), even(height)


def final_eye_size(source_width, source_height, parameters, upscale_scale=1):
    """The per-eye picture size written to the file.

    The rule is deliberately simple and the worker follows exactly the same one:
    an explicit target resolution always wins; otherwise an enabled upscale multiplies
    the source size by the scale of the selected model. The stage only decides *where*
    in the pipeline the upscaler runs, never the final size.
    """
    width, height = int(source_width), int(source_height)
    if parameters.get('target_resolution', 'source') != 'source':
        return scaled_size(width, height, parameters['target_resolution'],
                           parameters.get('target_width') or 0,
                           parameters.get('target_height') or 0,
                           parameters.get('resize_mode') or 'fit')
    if parameters.get('upscale_enabled'):
        return even(width * upscale_scale), even(height * upscale_scale)
    return even(width), even(height)


def predicted_resolution(source_width, source_height, parameters, upscale_scale=1):
    """Predicted per-eye and packed pixel sizes, shown by the interface before a run."""
    parameters = apply_preset(parameters)
    width, height = final_eye_size(source_width, source_height, parameters, upscale_scale)
    packed_w, packed_h = packed_size(width, height, parameters.get('output_format', 'sbs_half'))
    return {'perEyeWidth': width, 'perEyeHeight': height,
            'packedWidth': packed_w, 'packedHeight': packed_h}


def max_disparity_pixels(width, parameters):
    """Signed disparity budget in pixels, after the comfort cap."""
    parameters = apply_preset(parameters)
    percent = float(parameters.get('max_disparity_percent', 2.5))
    percent *= float(parameters.get('depth_strength', 1.0))
    percent = min(percent, COMFORT_LIMITS[parameters.get('comfort_mode', 'standard')])
    return max(0.0, percent) * float(width) / 100.0
