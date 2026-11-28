"""Regenerate CyTool.json from model_catalog.json and the vocabulary in pipeline_spec.py.

Run it after changing the catalog, a range or an enumeration, then run `cytools validate`.
Keeping the manifest generated is what stops the declared sizes, licences and parameter
ranges from drifting away from the code that uses them.
"""
import json
from pathlib import Path

import pipeline_spec as spec
from stereo_config import (APP, DEPTH_PACKS, ENGINES, PACKS, UPSCALE_PACKS,
                           pack_download_bytes, pack_installed)

VERSION = '0.1.0'
GIB = 1024 ** 3

VIDEO_INPUT = {
    'type': 'string', 'minLength': 1, 'maxLength': 1024, 'x-cy-kind': 'Video',
    'description': 'Source video. An absolute path anywhere the Tool process can read is '
                   'accepted and copied into the private job workspace automatically; a '
                   'relative name is resolved from CYTOOLS_STEREO3D_INPUT_ROOT '
                   '(data/inputs by default). MP4, MKV, MOV, WEBM, AVI.',
    'x-cy-ui': {'filter': 'Videos (*.mp4 *.mkv *.mov *.webm *.avi)'},
}


def enum(values, default, description, ui=None, labels=None):
    value = {'enum': list(values), 'default': default, 'x-cy-kind': 'Enum',
             'description': description}
    if labels:
        value['x-cy-ui'] = dict(ui or {}, labels=labels)
    elif ui:
        value['x-cy-ui'] = ui
    return value


def number(minimum, maximum, default, description, step=None, advanced=False, unit=None):
    value = {'type': 'number', 'minimum': minimum, 'maximum': maximum, 'default': default,
             'x-cy-kind': 'Float', 'description': description}
    ui = {}
    if step is not None:
        ui['step'] = step
    if advanced:
        ui['advanced'] = True
    if unit:
        ui['unit'] = unit
    if ui:
        value['x-cy-ui'] = ui
    return value


def integer(minimum, maximum, default, description, advanced=False, unit=None, multiple=None):
    value = {'type': 'integer', 'minimum': minimum, 'maximum': maximum, 'default': default,
             'x-cy-kind': 'Integer', 'description': description}
    if multiple:
        value['multipleOf'] = multiple
    ui = {}
    if advanced:
        ui['advanced'] = True
    if unit:
        ui['unit'] = unit
    if ui:
        value['x-cy-ui'] = ui
    return value


def boolean(default, description, advanced=False):
    value = {'type': 'boolean', 'default': default, 'x-cy-kind': 'Boolean',
             'description': description}
    if advanced:
        value['x-cy-ui'] = {'advanced': True}
    return value


def optional_enum(values, description, advanced=True):
    """A preset-driven choice: null means "use the quality preset"."""
    return {'type': ['string', 'null'], 'enum': [*values, None], 'default': None,
            'x-cy-kind': 'Enum', 'description': description + ' Null follows quality_preset.',
            'x-cy-ui': {'advanced': advanced}}


def optional_number(minimum, maximum, description, advanced=True, step=None):
    value = {'type': ['number', 'null'], 'minimum': minimum, 'maximum': maximum, 'default': None,
             'x-cy-kind': 'Float', 'description': description + ' Null follows quality_preset.',
             'x-cy-ui': {'advanced': advanced}}
    if step is not None:
        value['x-cy-ui']['step'] = step
    return value


def optional_integer(minimum, maximum, description, advanced=True, multiple=None):
    value = {'type': ['integer', 'null'], 'minimum': minimum, 'maximum': maximum, 'default': None,
             'x-cy-kind': 'Integer', 'description': description + ' Null follows quality_preset.',
             'x-cy-ui': {'advanced': advanced}}
    if multiple:
        value['multipleOf'] = multiple
    return value


# ---------------------------------------------------------------- parameter groups

def source_properties():
    return {
        'video_file': VIDEO_INPUT,
        'start_seconds': number(0, 86400, 0.0, 'Skip this many seconds of the source before '
                                               'converting.', step=0.5),
        'duration_seconds': {'type': ['number', 'null'], 'minimum': 0.04, 'maximum': 86400,
                             'default': None, 'x-cy-kind': 'Float',
                             'description': 'Length to convert, in seconds. Null converts to the '
                                            'end of the source.'},
        'frame_limit': integer(0, 1000000, 0, 'Hard stop after this many converted frames. '
                                              '0 means no limit.', advanced=True, unit='frames'),
    }


def device_properties():
    return {
        'device': enum(spec.DEVICES, 'auto',
                       'Where the models run. auto picks CUDA when a usable NVIDIA GPU is '
                       'present, otherwise the CPU. cpu runs the same code without any VRAM '
                       'reservation and is far slower.'),
        'gpu_index': integer(0, 15, 0, 'Index of the CUDA device, used when device resolves to '
                                       'cuda.'),
        'precision': optional_enum(spec.PRECISIONS,
                                   'Numerical precision of the depth network. fp16 halves the '
                                   'VRAM, fp32 is the safest on unusual clips.'),
    }


def encoding_properties():
    return {
        'container': enum(spec.CONTAINERS, 'mp4',
                          'File container. mkv carries a real stereo layout tag; mp4 is the most '
                          'widely accepted by headsets and players.'),
        'video_codec': enum(spec.VIDEO_CODECS, 'h264',
                            'Video encoder. The NVENC entries need a supported NVIDIA GPU and an '
                            'ffmpeg build that exposes them; diagnose_backend lists what is '
                            'actually available. ffv1 is lossless and very large.'),
        'quality_crf': integer(0, 51, 18, 'Quality for the software encoders (CRF): lower is '
                                          'better and larger. Used as CQ for the NVENC encoders '
                                          'and ignored by ffv1.'),
        'encoder_preset': enum(spec.ENCODER_PRESETS, 'slow',
                               'Speed/size trade-off passed to the encoder.'),
        'encoder_threads': integer(0, 64, 8,
                                   'Frame threads of the software encoders. 0 lets ffmpeg '
                                   'choose from the core count, which at a large frame size '
                                   'makes one encoder hold several gigabytes of buffers. The '
                                   'default bounds that without slowing the pipeline, whose '
                                   'cost is the depth and the warp, not the encoding.',
                                   advanced=True),
        'pixel_format': enum(spec.PIXEL_FORMATS, 'yuv420p',
                             'Chroma layout of the encoded file. yuv420p is the compatible '
                             'choice for headsets.', ui={'advanced': True}),
        'output_fps': {'type': ['number', 'null'], 'minimum': 1, 'maximum': 240, 'default': None,
                       'x-cy-kind': 'Float',
                       'description': 'Frame rate of the output. Null keeps the source rate. '
                                      'Frames are not interpolated: a different rate only '
                                      'changes the timing metadata and frame selection.',
                       'x-cy-ui': {'advanced': True}},
        'copy_audio': boolean(True, 'Copy the first audio track of the source into the result '
                                    'when the container accepts it.'),
        'vr_metadata': boolean(True, 'Tag the stereo layout in the file: a real StereoMode '
                                     'element in Matroska, and an st3d box in MP4. The file name '
                                     'also carries the usual _SBS / _TB suffix that players '
                                     'recognise.'),
    }


def depth_properties():
    return {
        'depth_encoder': optional_enum(spec.DEPTH_ENCODERS,
                                       'Video Depth Anything backbone. vits is Apache-2.0 and '
                                       'fast; vitb and vitl are CC-BY-NC-4.0 and sharper.',
                                       advanced=False),
        'depth_input_size': optional_integer(210, 1036,
                                             'Shorter side fed to the depth network, on the 14 '
                                             'pixel patch grid. Larger recovers finer structure '
                                             'and costs VRAM.', multiple=14),
        'depth_max_resolution': integer(256, 4096, 1280,
                                        'The depth network never sees a side longer than this; '
                                        'the depth map is then resampled to the working size.',
                                        advanced=True, unit='pixels'),
        'depth_window_frames': optional_integer(16, 64,
                                                'Frames in one temporal window of the depth '
                                                'network. The upstream model is trained for 32.'),
        'segment_frames': integer(24, 512, 96,
                                  'Frames processed per pipeline segment. Lower bounds the RAM '
                                  'used by decoding and by the temporal inpainting search.',
                                  advanced=True, unit='frames'),
        'segment_overlap': integer(4, 64, 16,
                                   'Frames shared by two consecutive segments, used to align '
                                   'their depth scale so the stereo does not jump.',
                                   advanced=True, unit='frames'),
        'temporal_strength': optional_number(0.0, 1.0,
                                             'Strength of the temporal filter applied to the '
                                             'depth sequence. Higher removes flicker, too high '
                                             'smears depth during fast motion.', advanced=False,
                                             step=0.05),
        'scene_cut_threshold': number(0.0, 1.0, 0.35,
                                      'Mean absolute frame difference above which a cut is '
                                      'declared. A cut resets the temporal filter and the depth '
                                      'alignment. 0 disables cut detection.',
                                      step=0.05, advanced=True),
        'normalization': enum(spec.NORMALIZATION_MODES, 'auto',
                              'How the relative depth is mapped to a fixed range. global reads '
                              'the whole clip first and is the most stable; progressive freezes '
                              'the range after a warm-up and suits long files; auto picks global '
                              'for short clips.', ui={'advanced': True}),
        'depth_percentile_low': number(0.0, 20.0, 2.0,
                                       'Low percentile of the depth histogram mapped to the far '
                                       'plane, which rejects outliers.', step=0.5, advanced=True,
                                       unit='percent'),
        'depth_percentile_high': number(80.0, 100.0, 98.0,
                                        'High percentile mapped to the near plane.', step=0.5,
                                        advanced=True, unit='percent'),
    }


def stereo_properties():
    return {
        'output_format': enum(spec.OUTPUT_FORMATS, 'sbs_half',
                              'Packing of the two eyes in the result.',
                              labels=spec.FORMAT_LABELS),
        'eye_mode': enum(spec.EYE_MODES, 'symmetric',
                         'symmetric synthesises both eyes from the source and halves the size of '
                         'the disoccluded areas, which is the cleanest result. right_only keeps '
                         'the source as the left eye, which preserves it untouched.'),
        'depth_strength': number(0.0, 3.0, 1.0,
                                 'Multiplier on the whole disparity budget. 0 produces a flat '
                                 'image, 1 is the calibrated value.', step=0.05),
        'max_disparity_percent': number(0.1, 8.0, 2.5,
                                        'Disparity budget as a percentage of the frame width, '
                                        'before the comfort cap. 2.5 percent of a 1920 wide frame '
                                        'is 48 pixels.', step=0.1, unit='percent'),
        'convergence': number(0.0, 1.0, 0.35,
                              'Normalised depth placed on the screen plane. Everything nearer '
                              'comes out of the screen, everything farther sits behind it.',
                              step=0.05),
        'depth_floor': number(0.0, 0.95, 0.0,
                              'Normalised depth below which everything is flattened onto the far '
                              'plane.', step=0.05, advanced=True),
        'depth_ceiling': number(0.05, 1.0, 1.0,
                                'Normalised depth above which everything is flattened onto the '
                                'near plane.', step=0.05, advanced=True),
        'disparity_gamma': number(0.3, 3.0, 1.0,
                                  'Shapes the depth-to-disparity curve. Below 1 gives more '
                                  'separation to distant planes, above 1 concentrates it on the '
                                  'foreground.', step=0.05, advanced=True),
        'comfort_mode': enum(spec.COMFORT_MODES, 'standard',
                             'Hard cap applied to the disparity: standard caps it at 3 percent of '
                             'the width, strict at 1.8 percent, off at 8 percent.'),
        'supersample_factor': optional_integer(1, 4,
                                               'Horizontal subpixel factor used while splatting. '
                                               'Higher removes aliasing along vertical edges.'),
        'depth_sharpness': number(0.0, 1.0, 0.5,
                                  'Edge-aware sharpening of the depth map against the colour '
                                  'frame before warping. Higher keeps object borders crisp and '
                                  'reduces halos.', step=0.05, advanced=True),
        'splat_softness': number(1.0, 32.0, 12.0,
                                 'How strongly a nearer sample wins over a farther one in the '
                                 'soft z-buffer. Higher is a harder occlusion decision.',
                                 step=0.5, advanced=True),
    }


def inpainting_properties():
    return {
        'inpainting_backend': enum(spec.INPAINTING_BACKENDS, 'classical',
                                   'classical fills the disoccluded areas from real background '
                                   'pixels of neighbouring frames and then from the local '
                                   'background. stereocrafter hands the splatted frames to the '
                                   'StereoCrafter diffusion model, which must be installed.'),
        'inpainting_quality': optional_enum(spec.INPAINTING_QUALITIES,
                                            'fast fills from the nearest background edge; '
                                            'balanced adds a guided diffusion of the filled area; '
                                            'high first searches real background pixels in '
                                            'neighbouring frames.', advanced=False),
        'background_search_frames': optional_integer(0, 24,
                                                     'How many frames before and after are '
                                                     'searched for the real background of a '
                                                     'disoccluded area. 0 disables the search.'),
        'occlusion_dilate': optional_integer(0, 8,
                                             'Pixels by which the hole mask is grown before '
                                             'filling, which removes the smeared border left by '
                                             'the warp.'),
        'hole_feather': integer(0, 16, 3, 'Width of the blend between filled and original pixels.',
                                advanced=True, unit='pixels'),
        'external_output_layout': enum(('auto', 'right_eye', 'side_by_side', 'top_bottom'),
                                       'auto',
                                       'How the result of an external backend is arranged. auto '
                                       'measures it against the source size. Ignored by the '
                                       'native backend.', ui={'advanced': True}),
        'scene_prompt': {'type': 'string', 'maxLength': 2000, 'default': '',
                         'x-cy-kind': 'MultilineString',
                         'description': 'Short description of the scene. Only the StereoPilot '
                                        'backend uses it; upstream requires one text file per '
                                        'clip. Ignored by the native backend.',
                         'x-cy-ui': {'advanced': True}},
        'consistency_threshold': number(0.0, 1.0, 0.12,
                                        'Maximum photometric error accepted when a neighbouring '
                                        'frame is used as background. Lower refuses more '
                                        'candidates and falls back to the local fill.',
                                        step=0.01, advanced=True),
    }


def upscale_properties():
    return {
        'upscale_enabled': boolean(False, 'Run the Real-ESRGAN upscaler inside the pipeline.'),
        'upscale_model': enum(spec.UPSCALE_MODELS, 'realesrgan_x2plus',
                              'Upscaler weights. x2plus doubles, x4plus quadruples, anime is for '
                              'drawn content. Each must be installed from the Models screen.'),
        'upscale_stage': enum(spec.UPSCALE_STAGES, 'after_stereo',
                              'before_stereo upscales the source so the depth network sees more '
                              'detail and costs more VRAM; after_stereo upscales each finished '
                              'eye, which is faster and never invents detail the depth used.'),
        'upscale_tile': integer(0, 1024, 384,
                                'Tile size used by the upscaler. 0 processes the whole frame at '
                                'once and needs much more VRAM.', advanced=True, unit='pixels'),
        'upscale_tile_overlap': integer(0, 64, 16, 'Overlap between upscaler tiles, which removes '
                                                   'their seams.', advanced=True, unit='pixels'),
        'target_resolution': enum(spec.TARGET_RESOLUTIONS, 'source',
                                  'Final per-eye picture size. source keeps the source size, or '
                                  'the upscaled size when the upscaler is enabled.'),
        'target_width': integer(0, 8192, 0, 'Per-eye width used when target_resolution is custom.',
                                advanced=True, unit='pixels'),
        'target_height': integer(0, 8192, 0, 'Per-eye height used when target_resolution is '
                                             'custom.', advanced=True, unit='pixels'),
        'resize_mode': enum(spec.RESIZE_MODES, 'fit',
                            'fit keeps the aspect ratio inside the target, cover fills it and '
                            'crops, stretch ignores the ratio.', ui={'advanced': True}),
    }


def reporting_properties():
    return {
        'quality_preset': enum(spec.QUALITY_PRESETS, 'balanced',
                               'Fills every parameter left null with a coherent set of values. '
                               'An explicit value is never overwritten.'),
        'write_depth_preview': boolean(False, 'Also write a grayscale depth video next to the '
                                              'result.'),
        'write_anaglyph_preview': boolean(False, 'Also write a short red/cyan preview, useful to '
                                                 'check the depth without a headset.'),
        'preview_seconds': number(0.0, 60.0, 4.0, 'Length of the previews, in seconds.',
                                  step=0.5, advanced=True),
        'keep_intermediate': boolean(False, 'Keep the per-eye videos and the depth data in the '
                                            'job workspace instead of removing them after '
                                            'packing.', advanced=True),
    }


def convert_properties():
    merged = {}
    for group in (source_properties(), reporting_properties(), stereo_properties(),
                  depth_properties(), inpainting_properties(), upscale_properties(),
                  encoding_properties(), device_properties()):
        merged.update(group)
    return merged


# ------------------------------------------------------------------------- outputs

VIDEO_OUTPUT_PROPERTIES = {
    'video_file': {'type': 'string', 'x-cy-kind': 'File'},
    'mimeType': {'type': 'string'},
    'output_format': {'type': 'string'},
    'width': {'type': 'integer'},
    'height': {'type': 'integer'},
    'per_eye_width': {'type': 'integer'},
    'per_eye_height': {'type': 'integer'},
    'frames': {'type': 'integer'},
    'fps': {'type': 'number'},
    'duration_seconds': {'type': 'number'},
    'file_size_bytes': {'type': 'integer'},
    'left_file': {'type': ['string', 'null'], 'x-cy-kind': 'File'},
    'right_file': {'type': ['string', 'null'], 'x-cy-kind': 'File'},
    'depth_preview_file': {'type': ['string', 'null'], 'x-cy-kind': 'File'},
    'anaglyph_preview_file': {'type': ['string', 'null'], 'x-cy-kind': 'File'},
    'report_file': {'type': 'string', 'x-cy-kind': 'File'},
    'quality': {'type': 'object'},
    'settings': {'type': 'object'},
    'stereo_metadata': {'type': 'object'},
    'peak_vram_bytes': {'type': 'integer'},
    'device_used': {'type': 'string'},
    'elapsed_seconds': {'type': 'number'},
}

VIDEO_OUTPUTS = [
    {'id': 'video_file', 'type': 'File', 'mimeType': 'video/mp4', 'fileExtension': '.mp4',
     'description': 'Packed stereo video. The container and extension follow the container '
                    'parameter; separate_eyes writes left_file and right_file instead.'},
    {'id': 'left_file', 'type': 'File', 'mimeType': 'video/mp4', 'fileExtension': '.mp4',
     'optional': True, 'description': 'Left eye as its own file.'},
    {'id': 'right_file', 'type': 'File', 'mimeType': 'video/mp4', 'fileExtension': '.mp4',
     'optional': True, 'description': 'Right eye as its own file.'},
    {'id': 'depth_preview_file', 'type': 'File', 'mimeType': 'video/mp4', 'fileExtension': '.mp4',
     'optional': True, 'description': 'Grayscale depth preview.'},
    {'id': 'anaglyph_preview_file', 'type': 'File', 'mimeType': 'video/mp4',
     'fileExtension': '.mp4', 'optional': True, 'description': 'Red/cyan preview.'},
    {'id': 'report_file', 'type': 'File', 'mimeType': 'application/json', 'fileExtension': '.json',
     'description': 'Every resolved setting, the measured timings and the quality report.'},
    {'id': 'quality', 'type': 'Object',
     'description': 'Confidence, expected stereo quality and detected artifact risks.'},
    {'id': 'stereo_metadata', 'type': 'Object',
     'description': 'Stereo layout actually written into the file, and how it was tagged.'},
]

ANALYSIS_PROPERTIES = {
    'report_file': {'type': 'string', 'x-cy-kind': 'File'},
    'confidence': {'type': 'number'},
    'expected_stereo_quality': {'type': 'string'},
    'risks': {'type': 'array', 'items': {'type': 'object'}},
    'metrics': {'type': 'object'},
    'source': {'type': 'object'},
    'recommended_parameters': {'type': 'object'},
    'predicted_resolution': {'type': 'object'},
    'sampled_frames': {'type': 'integer'},
    'depth_window_frames': {'type': 'integer'},
    'device': {'type': 'object'},
    'elapsed_seconds': {'type': 'number'},
}


def operation(identifier, name, description, properties, required, output_properties,
              output_required, outputs, backends, resources, estimated=None,
              progress=True, cancel=True):
    value = {
        'id': identifier, 'name': name, 'description': description,
        'inputSchema': {'type': 'object', 'properties': properties, 'required': required,
                        'additionalProperties': False},
        'outputSchema': {'type': 'object', 'properties': output_properties,
                         'required': output_required, 'additionalProperties': False},
        'outputs': outputs,
        'supportedBackends': backends,
        'resourceRequirements': resources,
        # No extra permission is required: inputs are imported by the SDK from the
        # configured root or from an explicit absolute path, and every artifact is written
        # inside the private job workspace.
        'permissions': [],
        'canRunAsync': True, 'canCancel': cancel, 'supportsProgress': progress,
    }
    if estimated:
        value['estimatedDurationSeconds'] = estimated
    return value


def model_file(entry, pack):
    """A declared file. sha256 is omitted when the provider publishes none."""
    value = {'path': entry['path'], 'sizeBytes': entry['sizeBytes'], 'url': entry['url'],
             'revision': pack['revision']}
    if entry['sha256']:
        value['sha256'] = entry['sha256']
    return value


def depth_models():
    models = []
    for pack_id in DEPTH_PACKS:
        pack = PACKS[pack_id]
        models.append({
            'id': pack_id, 'name': pack['name'], 'version': pack['revision'][:12],
            'source': pack['source'], 'license': pack['license'], 'location': 'Local',
            'runsLocally': True, 'installed': pack_installed(pack_id),
            'downloadSize': pack_download_bytes(pack_id),
            'computeBackends': ['CUDA', 'CPU'], 'precisions': ['fp16', 'fp32'],
            'capabilities': ['temporally-consistent-relative-depth'],
            'files': [model_file(entry, pack) for entry in pack['files']],
            'resourceRequirements': {'vramBytes': {'auto': pack['recommendedVramBytes']}},
        })
    for pack_id in UPSCALE_PACKS:
        pack = PACKS[pack_id]
        models.append({
            'id': pack_id, 'name': pack['name'], 'version': pack['revision'],
            'source': pack['source'], 'license': pack['license'], 'location': 'Local',
            'runsLocally': True, 'installed': pack_installed(pack_id),
            'downloadSize': pack_download_bytes(pack_id),
            'computeBackends': ['CUDA', 'CPU'], 'precisions': ['fp16', 'fp32'],
            'capabilities': ['spatial-upscaling'],
            'files': [model_file(entry, pack) for entry in pack['files']],
            'resourceRequirements': {'vramBytes': {'auto': pack['recommendedVramBytes']}},
        })
    return models


def external_models(*pack_ids):
    models = []
    for pack_id in pack_ids:
        pack = PACKS[pack_id]
        models.append({
            'id': pack_id, 'name': pack['name'], 'version': pack['revision'][:12],
            'source': pack['source'], 'license': pack['license'], 'location': 'Local',
            'runsLocally': True, 'installed': pack_installed(pack_id),
            'downloadSize': pack_download_bytes(pack_id),
            'computeBackends': ['CUDA'], 'precisions': ['fp16'],
            'files': [model_file(entry, pack) for entry in pack['files']],
            'resourceRequirements': {'vramBytes': {'auto': pack['recommendedVramBytes']}},
        })
    return models


def build():
    convert = convert_properties()
    package_properties = {
        'left_video': dict(VIDEO_INPUT, description='Left eye video.'),
        'right_video': dict(VIDEO_INPUT, description='Right eye video. It must have the same '
                                                     'frame count and frame rate as the left eye.'),
        'output_format': convert['output_format'],
        'container': convert['container'],
        'video_codec': convert['video_codec'],
        'quality_crf': convert['quality_crf'],
        'encoder_preset': convert['encoder_preset'],
        'pixel_format': convert['pixel_format'],
        'copy_audio': boolean(True, 'Copy the audio of the left eye file into the result.'),
        'vr_metadata': convert['vr_metadata'],
        'swap_eyes': boolean(False, 'Write the right eye on the left side, for sources whose eyes '
                                    'are inverted.'),
    }
    upscale_only = {
        'video_file': VIDEO_INPUT,
        'upscale_model': convert['upscale_model'],
        'upscale_tile': convert['upscale_tile'],
        'upscale_tile_overlap': convert['upscale_tile_overlap'],
        'target_resolution': convert['target_resolution'],
        'target_width': convert['target_width'],
        'target_height': convert['target_height'],
        'resize_mode': convert['resize_mode'],
        'start_seconds': convert['start_seconds'],
        'duration_seconds': convert['duration_seconds'],
        'frame_limit': convert['frame_limit'],
        'container': convert['container'],
        'video_codec': convert['video_codec'],
        'quality_crf': convert['quality_crf'],
        'encoder_preset': convert['encoder_preset'],
        'pixel_format': convert['pixel_format'],
        'output_fps': convert['output_fps'],
        'copy_audio': convert['copy_audio'],
        'device': convert['device'],
        'gpu_index': convert['gpu_index'],
        'precision': convert['precision'],
    }
    depth_only = {
        'video_file': VIDEO_INPUT,
        'depth_encoder': convert['depth_encoder'],
        'depth_input_size': convert['depth_input_size'],
        'depth_max_resolution': convert['depth_max_resolution'],
        'depth_window_frames': convert['depth_window_frames'],
        'segment_frames': convert['segment_frames'],
        'segment_overlap': convert['segment_overlap'],
        'temporal_strength': convert['temporal_strength'],
        'scene_cut_threshold': convert['scene_cut_threshold'],
        'normalization': convert['normalization'],
        'depth_percentile_low': convert['depth_percentile_low'],
        'depth_percentile_high': convert['depth_percentile_high'],
        'quality_preset': convert['quality_preset'],
        'start_seconds': convert['start_seconds'],
        'duration_seconds': convert['duration_seconds'],
        'frame_limit': convert['frame_limit'],
        'save_depth_arrays': boolean(False, 'Also write the depth of every frame as float16 NPZ '
                                            'segments, reusable by another Tool.'),
        'container': convert['container'],
        'video_codec': convert['video_codec'],
        'quality_crf': convert['quality_crf'],
        'encoder_preset': convert['encoder_preset'],
        'output_fps': convert['output_fps'],
        'device': convert['device'],
        'gpu_index': convert['gpu_index'],
        'precision': convert['precision'],
    }
    manifest = {
        'schemaVersion': 1,
        'protocolVersion': '1.0',
        'id': 'cy.tool.videotostereo3d',
        'name': 'CyTools_VideoToStereo3D',
        'displayName': 'CyTools VideoToStereo3D',
        'version': VERSION,
        'description': 'Local conversion of a 2D video into a high quality stereoscopic 3D video, '
                       'ready for a VR headset: temporally consistent video depth, synthesis of '
                       'the opposite eye, disocclusion filling, optional Real-ESRGAN upscaling and '
                       'Side-by-Side or Top-Bottom packaging.',
        'vendor': 'Cyberalien',
        'author': 'Cyberalien',
        'license': 'Tool code: see app/licenses.json. Each engine and each model keeps its own '
                   'licence, listed in the Options tab.',
        'documentation': 'app/README.md',
        'executable': 'runtime/python/Scripts/python.exe app/tool.py',
        'categories': ['video', 'stereoscopy', 'vr'],
        'tags': ['stereo', '3d', 'sbs', 'vr', 'depth', 'upscaling', 'video'],
        'capabilities': ['jobs', 'cancellation', 'progress', 'models', 'localModelLibrary'],
        'interfaces': ['Native', 'CLI', 'JSONL', 'HTTP', 'MCP', 'ImGui'],
        'runtimeRequirements': [
            # The two paths below are rewritten by create_runtime with the real location of
            # the installation, so can_run reflects this machine instead of a build-time guess.
            {'id': 'engine-python', 'name': 'Private engine interpreter holding PyTorch',
             'required': True, 'path': 'runtime/engine/Scripts/python.exe',
             'source': 'Created by app/Install.ps1 -Engine; never shared with the CyToolsCore '
                       'environment.'},
            {'id': 'ffmpeg', 'name': 'ffmpeg for decoding, encoding and muxing',
             'required': True, 'executable': 'ffmpeg',
             'source': 'The private binary of imageio-ffmpeg is used when no system ffmpeg is on '
                       'PATH.'},
            {'id': 'git', 'name': 'git, only to install or update an engine checkout',
             'required': False, 'executable': 'git'},
        ],
        'concurrency': {'policy': 'Sequential', 'maxWorkers': 1},
        'platforms': [
            {'os': 'Windows', 'architecture': 'x64', 'status': 'Supported',
             'computeBackends': ['CUDA', 'CPU'],
             'notes': 'Developed and executed on Windows 10 x64 with an NVIDIA RTX 3090.'},
            {'os': 'Linux', 'architecture': 'x64', 'status': 'Experimental',
             'computeBackends': ['CUDA', 'CPU'],
             'notes': 'The launcher and the installer exist but no run has been executed on '
                      'Linux for this Tool.'},
            {'os': 'macOS', 'architecture': 'ARM64', 'status': 'Unknown',
             'computeBackends': ['CPU'],
             'notes': 'Not implemented and not tested: no Metal path is provided.'},
        ],
        'backends': [
            {'id': 'cystereo', 'name': 'Native depth-warp-inpaint pipeline',
             'version': VERSION,
             'models': depth_models(),
             'threadSafe': False, 'shareableModelInstance': False, 'concurrentInference': False,
             'platforms': [
                 {'os': 'Windows', 'architecture': 'x64', 'status': 'Supported',
                  'computeBackends': ['CUDA', 'CPU']},
                 {'os': 'Linux', 'architecture': 'x64', 'status': 'Experimental',
                  'computeBackends': ['CUDA', 'CPU']}],
             'dependencies': [
                 {'id': 'video-depth-anything', 'name': 'Video Depth Anything',
                  'required': True,
                  'path': 'runtime/source/video-depth-anything/'
                          + ENGINES['video-depth-anything']['marker'],
                  'version': ENGINES['video-depth-anything']['revision'][:12],
                  'source': ENGINES['video-depth-anything']['repository']},
                 # Declared for the inventory; its real check is the engine probe at install
                 # time and the import inside the worker, not a file path.
                 {'id': 'torch', 'name': 'PyTorch in runtime/engine', 'required': False}],
             'resourceRequirements': {'ramBytes': 6 * GIB}},
            {'id': 'stereocrafter', 'name': 'StereoCrafter diffusion inpainting',
             'version': '2024.12',
             'models': external_models('stereocrafter-inpainting', 'svd-img2vid-xt-1-1'),
             'threadSafe': False, 'shareableModelInstance': False, 'concurrentInference': False,
             'platforms': [
                 {'os': 'Windows', 'architecture': 'x64', 'status': 'Experimental',
                  'computeBackends': ['CUDA'],
                  'notes': 'Implemented but not validated here: the base model is gated and must '
                           'be accepted personally on its model page.'}],
             'dependencies': [
                 {'id': 'stereocrafter', 'name': 'StereoCrafter checkout', 'required': True,
                  'path': 'runtime/source/stereocrafter/'
                          + ENGINES['stereocrafter']['marker'],
                  'source': ENGINES['stereocrafter']['repository']},
                 {'id': 'diffusers', 'name': 'diffusers in runtime/engine', 'required': False}],
             'resourceRequirements': {'ramBytes': 12 * GIB,
                                      'vramBytes': {'auto': 12 * GIB}}},
            {'id': 'stereopilot', 'name': 'StereoPilot feed-forward conversion',
             'version': '2025.12',
             'models': external_models('stereopilot', 'wan21-t2v-1_3b'),
             'threadSafe': False, 'shareableModelInstance': False, 'concurrentInference': False,
             'platforms': [
                 {'os': 'Windows', 'architecture': 'x64', 'status': 'Experimental',
                  'computeBackends': ['CUDA'],
                  'notes': 'Implemented but not validated here: upstream requires flash-attn and '
                           'about 23 GiB of VRAM, and fixes the clip to 81 frames of 832x480.'}],
             'dependencies': [
                 {'id': 'stereopilot', 'name': 'StereoPilot checkout', 'required': True,
                  'path': 'runtime/source/stereopilot/' + ENGINES['stereopilot']['marker'],
                  'source': ENGINES['stereopilot']['repository']},
                 {'id': 'flash-attn', 'name': 'flash-attn required by upstream',
                  'required': False}],
             'resourceRequirements': {'ramBytes': 24 * GIB,
                                      'vramBytes': {'auto': 23 * GIB}}},
        ],
        'operations': [
            operation(
                'convert_stereo3d', 'Convert to stereoscopic 3D',
                'Convert a 2D video into a stereoscopic 3D video: temporally consistent depth, '
                'disparity, synthesis of the opposite view, disocclusion filling, optional '
                'upscaling and packing into a VR compatible file.',
                convert, ['video_file'],
                VIDEO_OUTPUT_PROPERTIES,
                ['video_file', 'mimeType', 'output_format', 'width', 'height', 'per_eye_width',
                 'per_eye_height', 'frames', 'fps', 'duration_seconds', 'file_size_bytes',
                 'report_file', 'quality', 'settings', 'stereo_metadata', 'device_used',
                 'elapsed_seconds'],
                VIDEO_OUTPUTS, ['cystereo', 'stereocrafter', 'stereopilot'],
                {'ramBytes': 8 * GIB, 'diskBytes': 8 * GIB, 'cpuThreads': 4,
                 'vramBytes': {'auto': 6 * GIB}},
                estimated=600),
            operation(
                'analyze_video', 'Analyse a source video',
                'Measure the source and report a confidence score, the stereo quality to expect '
                'and the artifact risks, with the parameters recommended for this clip. Runs the '
                'depth model on sampled frames only.',
                {**{k: convert[k] for k in ('video_file', 'start_seconds', 'duration_seconds',
                                            'quality_preset', 'device', 'gpu_index')},
                 'sample_count': integer(4, 64, 16, 'Frames sampled across the clip.',
                                         unit='frames'),
                 'run_depth': boolean(True, 'Also run the depth model on the sampled frames, which '
                                            'gives a far better estimate of the stereo quality.'),
                 'depth_encoder': convert['depth_encoder']},
                ['video_file'], ANALYSIS_PROPERTIES,
                ['report_file', 'confidence', 'expected_stereo_quality', 'risks', 'metrics',
                 'source', 'recommended_parameters', 'sampled_frames'],
                [{'id': 'report_file', 'type': 'File', 'mimeType': 'application/json',
                  'fileExtension': '.json', 'description': 'Full analysis.'},
                 {'id': 'recommended_parameters', 'type': 'Object',
                  'description': 'Parameters ready to paste into convert_stereo3d.'}],
                ['cystereo'],
                {'ramBytes': 4 * GIB, 'diskBytes': 512 * 1024 ** 2, 'cpuThreads': 2,
                 'vramBytes': {'auto': 4 * GIB}}, estimated=60),
            operation(
                'estimate_depth', 'Estimate video depth',
                'Run only the temporally consistent depth stage and export the depth as a video '
                'and, optionally, as float16 arrays that another Tool can consume.',
                depth_only, ['video_file'],
                {'depth_video_file': {'type': 'string', 'x-cy-kind': 'File'},
                 'depth_arrays_dir': {'type': ['string', 'null'], 'x-cy-kind': 'File'},
                 'report_file': {'type': 'string', 'x-cy-kind': 'File'},
                 'mimeType': {'type': 'string'}, 'frames': {'type': 'integer'},
                 'width': {'type': 'integer'}, 'height': {'type': 'integer'},
                 'fps': {'type': 'number'}, 'device_used': {'type': 'string'},
                 'depth_range': {'type': 'object'}, 'scene_cuts': {'type': 'array',
                                                                   'items': {'type': 'integer'}},
                 'elapsed_seconds': {'type': 'number'},
                 'peak_vram_bytes': {'type': 'integer'}},
                ['depth_video_file', 'report_file', 'mimeType', 'frames', 'width', 'height', 'fps',
                 'device_used', 'depth_range', 'elapsed_seconds'],
                [{'id': 'depth_video_file', 'type': 'File', 'mimeType': 'video/mp4',
                  'fileExtension': '.mp4',
                  'description': 'Grayscale depth video, white is nearest.'},
                 {'id': 'depth_arrays_dir', 'type': 'File', 'optional': True,
                  'description': 'Directory of NPZ segments holding float16 normalised depth.'}],
                ['cystereo'],
                {'ramBytes': 6 * GIB, 'diskBytes': 4 * GIB, 'cpuThreads': 2,
                 'vramBytes': {'auto': 6 * GIB}}, estimated=180),
            operation(
                'upscale_video', 'Upscale a video',
                'Run the Real-ESRGAN upscaler alone on any video, before or after a stereo '
                'conversion. Accepts a packed stereo file as well.',
                upscale_only, ['video_file'],
                {'video_file': {'type': 'string', 'x-cy-kind': 'File'},
                 'mimeType': {'type': 'string'}, 'width': {'type': 'integer'},
                 'height': {'type': 'integer'}, 'frames': {'type': 'integer'},
                 'fps': {'type': 'number'}, 'file_size_bytes': {'type': 'integer'},
                 'report_file': {'type': 'string', 'x-cy-kind': 'File'},
                 'device_used': {'type': 'string'}, 'elapsed_seconds': {'type': 'number'},
                 'peak_vram_bytes': {'type': 'integer'}},
                ['video_file', 'mimeType', 'width', 'height', 'frames', 'fps', 'file_size_bytes',
                 'report_file', 'device_used', 'elapsed_seconds'],
                [{'id': 'video_file', 'type': 'File', 'mimeType': 'video/mp4',
                  'fileExtension': '.mp4', 'description': 'Upscaled video.'}],
                ['cystereo'],
                {'ramBytes': 4 * GIB, 'diskBytes': 8 * GIB, 'cpuThreads': 2,
                 'vramBytes': {'auto': 4 * GIB}}, estimated=300),
            operation(
                'package_stereo', 'Package two eyes into a stereo file',
                'Pack an existing left/right pair into Side-by-Side, Top-Bottom or anaglyph, with '
                'the stereo layout tagged for VR players. No model is loaded.',
                package_properties, ['left_video', 'right_video'],
                {'video_file': {'type': 'string', 'x-cy-kind': 'File'},
                 'mimeType': {'type': 'string'}, 'output_format': {'type': 'string'},
                 'width': {'type': 'integer'}, 'height': {'type': 'integer'},
                 'per_eye_width': {'type': 'integer'}, 'per_eye_height': {'type': 'integer'},
                 'frames': {'type': 'integer'}, 'fps': {'type': 'number'},
                 'file_size_bytes': {'type': 'integer'},
                 'stereo_metadata': {'type': 'object'},
                 'report_file': {'type': 'string', 'x-cy-kind': 'File'},
                 'elapsed_seconds': {'type': 'number'}},
                ['video_file', 'mimeType', 'output_format', 'width', 'height', 'per_eye_width',
                 'per_eye_height', 'frames', 'fps', 'file_size_bytes', 'stereo_metadata',
                 'report_file', 'elapsed_seconds'],
                [{'id': 'video_file', 'type': 'File', 'mimeType': 'video/mp4',
                  'fileExtension': '.mp4', 'description': 'Packed stereo video.'}],
                [], {'ramBytes': 2 * GIB, 'diskBytes': 8 * GIB, 'cpuThreads': 4}, estimated=120),
            operation(
                'diagnose_backend', 'Diagnose the installation',
                'Report the private interpreter, torch and CUDA, the ffmpeg build and its '
                'encoders, the engine checkouts, the installed model packs and the visible GPUs. '
                'Loads no model weights.',
                {'device': device_properties()['device'],
                 'gpu_index': device_properties()['gpu_index'],
                 'probe_engine': boolean(True, 'Also start the private interpreter to read the '
                                               'real torch and CUDA versions.')},
                [], {'report_file': {'type': 'string', 'x-cy-kind': 'File'},
                     'engine': {'type': 'object'}, 'ffmpeg': {'type': 'object'},
                     'models': {'type': 'object'}, 'devices': {'type': 'array',
                                                               'items': {'type': 'object'}},
                     'backends': {'type': 'object'}, 'ready': {'type': 'boolean'}},
                ['report_file', 'engine', 'ffmpeg', 'models', 'devices', 'backends', 'ready'],
                [{'id': 'report_file', 'type': 'File', 'mimeType': 'application/json',
                  'fileExtension': '.json', 'description': 'Full diagnostic.'}],
                [], {'ramBytes': 512 * 1024 ** 2, 'cpuThreads': 1}, estimated=20,
                progress=False),
        ],
        'standaloneExecutable': 'CyTools_VideoToStereo3D.exe',
    }
    from model_options import extend_manifest
    return extend_manifest(manifest)


if __name__ == '__main__':
    target = Path(APP) / 'CyTool.json'
    target.write_text(json.dumps(build(), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(target)
