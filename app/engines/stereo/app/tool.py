"""CyTools_VideoToStereo3D runtime.

Lifecycle, authorisation, jobs, sessions, workspaces and cancellation all come from
CyToolsCore. This module only declares the handlers, resolves the installation, and runs
the private engine interpreter as a one-shot worker while republishing its progress.
"""
from installation_ui import configure as configure_installation_storage
configure_installation_storage()

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path

from cytools_core import CyToolError, load_manifest
from cytools_core.transports.cli import run_cli

from model_options import Runtime, ProcessWorker
import media
import pipeline_spec as spec
from stereo_config import (APP, DATA, ENGINES, PACKS, ROOT, backend_ready, configure_tls,
                           engine_installed, engine_python, engine_settings, engine_source,
                           ffmpeg_binary, ffprobe_binary, input_root, installed_depth_packs,
                           pack_chain, pack_dir, pack_installed)

GIB = 1024 ** 3
MAX_INPUT_BYTES = 32 * GIB
#: The worker answers only once, so this is the whole budget of a conversion.
WORKER_DEADLINE = 72 * 3600
TOOL_VERSION = json.loads((APP / 'CyTool.json').read_text(encoding='utf-8'))['version']


# ------------------------------------------------------------------------ resolution

def require_engine(engine_id='video-depth-anything'):
    python = engine_python()
    if not Path(python).is_file():
        raise CyToolError('MissingRuntime',
                          'The private engine interpreter is missing. Run "app/Install.ps1 '
                          '-Engine" or use the Installation tab of the interface.',
                          suggested_action='Install the engine environment',
                          recoverable=True)
    if not engine_installed(engine_id):
        raise CyToolError('MissingDependency',
                          'The {} checkout is missing from runtime/source. Install it from the '
                          'Installation tab.'.format(ENGINES[engine_id]['name']),
                          suggested_action='Install the engine sources', recoverable=True)
    return str(python)


def depth_pack_for(parameters):
    """Which depth checkpoint this job will load, and why."""
    profile = parameters.get('_model_profile_path')
    encoder = parameters.get('depth_encoder') or 'vits'
    if profile:
        return {'path': profile, 'encoder': encoder, 'pack': '', 'source': 'local library'}
    pack_id = spec_pack_for_encoder(encoder)
    if not pack_installed(pack_id):
        installed = installed_depth_packs()
        raise CyToolError('MissingModel',
                          'The depth model {} is not installed. Install it from the Models tab; '
                          'installed packs: {}.'.format(pack_id,
                                                        ', '.join(installed) or 'none'),
                          suggested_action='Download the depth weights', recoverable=True)
    entry = PACKS[pack_id]['files'][0]
    return {'path': str(pack_dir(pack_id) / entry['path']), 'encoder': encoder,
            'pack': pack_id, 'source': PACKS[pack_id]['source']}


def spec_pack_for_encoder(encoder):
    from stereo_config import ENCODER_TO_PACK
    if encoder not in ENCODER_TO_PACK:
        raise CyToolError('InvalidParameters', 'Unknown depth backbone: ' + str(encoder))
    return ENCODER_TO_PACK[encoder]


def upscale_pack_for(parameters):
    profile = parameters.get('_model_profile_path')
    model = parameters.get('upscale_model') or 'realesrgan_x2plus'
    pack_id = spec.UPSCALE_MODEL_TO_PACK[model]
    if profile and parameters.get('_model_profile_format') == 'real-esrgan-checkpoint':
        return {'path': profile, 'pack': '', 'scale': 0}
    if not pack_installed(pack_id):
        raise CyToolError('MissingModel',
                          'The upscaler {} is not installed. Install it from the Models tab.'
                          .format(pack_id),
                          suggested_action='Download the upscaler weights', recoverable=True)
    entry = PACKS[pack_id]['files'][0]
    return {'path': str(pack_dir(pack_id) / entry['path']), 'pack': pack_id,
            'scale': int(PACKS[pack_id]['scale'])}


def probe_input(path, kind='video'):
    source = Path(path)
    if not source.is_file():
        raise CyToolError('MissingInput', 'The {} file was not found: {}'.format(kind, source))
    if source.suffix.lower() not in media.VIDEO_SUFFIXES:
        raise CyToolError('InvalidParameters',
                          'Supported video extensions: ' + ', '.join(media.VIDEO_SUFFIXES))
    if source.stat().st_size > MAX_INPUT_BYTES:
        raise CyToolError('InputTooLarge',
                          'The {} exceeds {} GiB.'.format(kind, MAX_INPUT_BYTES // GIB))
    try:
        return media.probe(source, ffmpeg=ffmpeg_binary(), ffprobe=ffprobe_binary())
    except media.MediaError as exc:
        raise CyToolError('InvalidInput', str(exc)) from exc


def apply_selection(context, parameters):
    """Read the local model library selection the Runtime already resolved for this job."""
    selection = getattr(context, 'model_selection', {}) or {}
    model = selection.get('model')
    if model:
        parameters['_model_profile_path'] = model['path']
        parameters['_model_profile_format'] = model['format']
        if model.get('base'):
            parameters['depth_encoder'] = model['base']
    return selection


def selected_backend(context, default='cystereo'):
    """The backend the caller chose for this job, as recorded in the job entry."""
    try:
        return context.runtime._jobs[context.job_id].get('backendId') or default
    except (AttributeError, KeyError):
        return default


# ------------------------------------------------------------------------- estimation

#: Resident memory of the worker process before any frame buffer: the private interpreter,
#: torch, the CUDA host allocations and the depth backbone. Measured between 2.3 and 3.1
#: GiB in data/reports/validation/resources.json; the higher figure is the one used.
WORKER_BASE_BYTES = int(2.9 * GIB)
#: Frames an x264 or x265 encoder keeps in flight at the thread count the pipeline sets,
#: plus its fixed cost. The estimate covers the worker *and* its ffmpeg children, because
#: that is what the reservation has to protect.
ENCODER_FIXED_BYTES = int(0.45 * GIB)
ENCODER_FRAMES_IN_FLIGHT = 64
#: Margin over the sum of the counted buffers. The worst measured case is the full
#: showcase conversion, where the counted buffers came to 0.93 of the real peak; 1.45
#: keeps the reservation above every case recorded in resources.json and showcase.json.
RAM_SAFETY = 1.45


def frame_bytes(width, height):
    return width * height * 3


def encoder_bytes(width, height):
    return ENCODER_FIXED_BYTES + ENCODER_FRAMES_IN_FLIGHT * frame_bytes(width, height)


#: Reference geometry the published VRAM figures of Video Depth Anything are measured at.
DEPTH_REFERENCE_INPUT = 518
DEPTH_REFERENCE_WINDOW = 32


def depth_vram(parameters):
    """VRAM of the depth stage, scaled from the figure published for its backbone.

    The attention cost grows with the number of patches, so with the square of the input
    size, and linearly with the temporal window. Asking for a smaller input size or a
    shorter window is what makes the Large backbone fit on a smaller card, and the
    estimate has to say so instead of quoting one flat number.
    """
    encoder = parameters.get('depth_encoder') or 'vits'
    pack = PACKS[{'vits': 'depth-vda-small', 'vitb': 'depth-vda-base',
                  'vitl': 'depth-vda-large'}[encoder]]
    size = float(parameters.get('depth_input_size') or DEPTH_REFERENCE_INPUT)
    window = float(parameters.get('depth_window_frames') or DEPTH_REFERENCE_WINDOW)
    scale = (size / DEPTH_REFERENCE_INPUT) ** 2 * (window / DEPTH_REFERENCE_WINDOW)
    # fp32 costs about seven percent more than fp16 in the published table.
    precision = 1.07 if (parameters.get('precision') or 'fp16') == 'fp32' else 1.0
    return int(pack['recommendedVramBytes'] * max(scale, 0.05) * precision)


def convert_estimate(parameters, backend=None, model=None):
    """Conservative budget. Every term is a real buffer the pipeline allocates."""
    parameters = spec.apply_preset(dict(parameters))
    width, height = 1920, 1080
    frames = 0
    try:
        info = media.probe(parameters.get('video_file', ''), ffmpeg=ffmpeg_binary(),
                           ffprobe=ffprobe_binary())
        width, height, frames = info['width'], info['height'], int(info.get('frames') or 0)
    except Exception:
        pass
    scale = 2
    upscale = spec.UPSCALE_MODEL_TO_PACK.get(parameters.get('upscale_model', ''), '')
    if upscale and upscale in PACKS:
        scale = int(PACKS[upscale]['scale'])
    final_w, final_h = spec.final_eye_size(width, height, parameters, scale)
    segment = int(parameters.get('segment_frames', 96))
    depth_w, depth_h = width, height
    cap = int(parameters.get('depth_max_resolution', 1280))
    if max(depth_w, depth_h) > cap:
        ratio = cap / float(max(depth_w, depth_h))
        depth_w, depth_h = int(depth_w * ratio), int(depth_h * ratio)
    lookahead = 2 * int(parameters.get('background_search_frames') or 0) + 2
    packed_w, packed_h = spec.packed_size(final_w, final_h,
                                          parameters.get('output_format', 'sbs_half'))
    writers = 2 if parameters.get('output_format') == 'separate_eyes' else 1
    writers += 1 if parameters.get('write_depth_preview') else 0
    writers += 1 if parameters.get('write_anaglyph_preview') else 0
    ram = int(WORKER_BASE_BYTES
              + segment * frame_bytes(depth_w, depth_h)          # decoded segment
              + segment * depth_w * depth_h * 4                  # depth in float32
              + lookahead * frame_bytes(final_w, final_h) * 2    # synthesis buffer
              + writers * encoder_bytes(packed_w, packed_h))     # the ffmpeg children
    ram = int(ram * RAM_SAFETY)
    disk = int(2 * GIB + max(frames, 1) * depth_w * depth_h * 2
               + max(frames, 1) * frame_bytes(final_w, final_h) // 6)
    supersample = int(parameters.get('supersample_factor') or 2)
    vram = int(depth_vram(parameters)
               + 6 * final_w * final_h * supersample * 4
               + (2 * GIB if parameters.get('upscale_enabled') else 0))
    budget = {'ramBytes': ram, 'diskBytes': disk, 'cpuThreads': 4,
              'temporaryDiskBytes': int(max(frames, 1) * depth_w * depth_h * 2)}
    return with_vram(budget, parameters, vram)


def with_vram(budget, parameters, vram):
    """Reserve VRAM the way the job will really use it, or none at all on the CPU path.

    A missing device means the schema default, which is auto: the scheduler then picks
    any GPU with enough free memory instead of pinning one index.
    """
    device = parameters.get('device') or 'auto'
    # The key is always written, including as an empty map, because the runtime merges the
    # estimate over the requirements declared in the manifest: leaving it out would keep
    # the static GPU reservation on a job the caller asked to run on the CPU.
    budget['vramBytes'] = {} if device == 'cpu' else \
        {'auto': int(vram)} if device == 'auto' else \
        {str(int(parameters.get('gpu_index') or 0)): int(vram)}
    return budget


def depth_estimate(parameters, backend=None, model=None):
    budget = convert_estimate({**parameters, 'upscale_enabled': False,
                               'output_format': 'sbs_half', 'target_resolution': 'source',
                               'supersample_factor': 1})
    budget['ramBytes'] = int(budget['ramBytes'] * 0.7)
    return budget


def upscale_estimate(parameters, backend=None, model=None):
    width, height = 1920, 1080
    try:
        info = media.probe(parameters.get('video_file', ''), ffmpeg=ffmpeg_binary(),
                           ffprobe=ffprobe_binary())
        width, height = info['width'], info['height']
    except Exception:
        pass
    scale = 2
    pack_id = spec.UPSCALE_MODEL_TO_PACK.get(parameters.get('upscale_model', ''), '')
    if pack_id in PACKS:
        scale = int(PACKS[pack_id]['scale'])
    final_w, final_h = spec.final_eye_size(width, height,
                                           {**parameters, 'upscale_enabled': True}, scale)
    tile = int(parameters.get('upscale_tile') or 0) or max(width, height)
    vram = int(1.5 * GIB + 64 * tile * tile * 4)
    ram = int((WORKER_BASE_BYTES + 8 * frame_bytes(final_w, final_h)
               + encoder_bytes(final_w, final_h)) * RAM_SAFETY)
    return with_vram({'ramBytes': ram, 'diskBytes': 8 * GIB, 'cpuThreads': 2},
                     parameters, vram)


def analyse_estimate(parameters, backend=None, model=None):
    budget = {'ramBytes': int(WORKER_BASE_BYTES * RAM_SAFETY),
              'diskBytes': 256 * 1024 ** 2, 'cpuThreads': 2}
    if not parameters.get('run_depth', True):
        return budget
    return with_vram(budget, parameters, 4 * GIB)


def package_estimate(parameters, backend=None, model=None):
    width, height = 1920, 1080
    frames = 0
    try:
        info = media.probe(parameters.get('left_video', ''), ffmpeg=ffmpeg_binary(),
                           ffprobe=ffprobe_binary())
        width, height, frames = info['width'], info['height'], int(info.get('frames') or 0)
    except Exception:
        pass
    packed_w, packed_h = spec.packed_size(width, height,
                                          parameters.get('output_format', 'sbs_half'))
    # No model is loaded here, so the torch base does not apply: the cost is the two
    # decoders, the encoder and a couple of frames.
    return {'ramBytes': int((GIB + 8 * frame_bytes(packed_w, packed_h)
                             + encoder_bytes(packed_w, packed_h)) * RAM_SAFETY),
            'diskBytes': int(2 * GIB + max(frames, 1) * frame_bytes(packed_w, packed_h) // 6),
            'cpuThreads': 4}


# ------------------------------------------------------------------------ worker glue

def unwrap(result):
    if isinstance(result, dict) and 'error' in result:
        error = result['error']
        raise CyToolError(error['code'], error['message'],
                          recoverable=error['code'] in ('MissingModel', 'MissingDependency',
                                                        'InsufficientVRAM',
                                                        'InsufficientMemory'))
    return result


def run_worker(context, worker, payload, floor=2.0, ceiling=98.0):
    """Run the one-shot worker while republishing the progress file it writes.

    ProcessWorker.run() blocks until the process answers, so the poll loop lives here.
    A cancellation raised in this thread reaches the worker through the shared token, and
    this function only returns once ProcessWorker has stopped the process tree it owns,
    so the reservation is never released while ffmpeg or CUDA are still busy.
    """
    progress_file = Path(payload.get('_progress_file', '')) if payload.get('_progress_file') else None
    published = [0.0]

    def publish():
        state = {}
        if progress_file:
            try:
                state = json.loads(progress_file.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                state = {}
        percent = min(max(float(state.get('percent', 0.0)), floor), ceiling)
        if percent >= published[0] + 0.5:
            published[0] = percent
            label = state.get('phase', 'Working')
            if state.get('frames'):
                label = '{} ({} frames)'.format(label, state['frames'])
            context.progress(percent, currentStep=label)
        else:
            context.cancellation.check()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='stereo3d-worker') as pool:
        future = pool.submit(worker.run, context, payload)
        while True:
            try:
                return unwrap(future.result(timeout=0.25))
            except FutureTimeout:
                publish()


def check_outputs(context, result, keys):
    """Refuse to report success on a file the worker did not actually produce."""
    workspace = Path(context.workspace).resolve()
    for key in keys:
        value = result.get(key)
        if value in (None, ''):
            continue
        path = Path(value).resolve()
        if not path.is_relative_to(workspace):
            raise CyToolError('InvalidOutput', 'The worker wrote {} outside the job workspace.'
                              .format(key))
        if not path.exists() or (path.is_file() and not path.stat().st_size):
            raise CyToolError('InvalidOutput', 'Missing or empty artifact: ' + key)
    return result


# ---------------------------------------------------------------------------- runtime

def resolve_dependency_paths(descriptor):
    """Point the declared dependencies at this installation.

    The manifest ships relative placeholders so it stays portable; can_run must test the
    files that exist on this machine, including a relocated engine or an ffmpeg binary
    that only lives inside the private environment.
    """
    for dependency in descriptor.get('runtimeRequirements', []):
        if dependency['id'] == 'engine-python':
            dependency['path'] = str(engine_python())
        elif dependency['id'] == 'ffmpeg':
            binary = ffmpeg_binary()
            if binary:
                dependency['path'] = binary
    for backend in descriptor.get('backends', []):
        for dependency in backend.get('dependencies', []):
            if dependency['id'] in ENGINES:
                dependency['path'] = str(engine_source(dependency['id'])
                                         / ENGINES[dependency['id']]['marker'])
    return descriptor


def create_runtime(data_dir, **options):
    configure_tls()
    descriptor = resolve_dependency_paths(load_manifest(APP / 'CyTool.json'))
    for backend in descriptor['backends']:
        for model in backend.get('models', []):
            model['installed'] = pack_installed(model['id'])
    runtime = Runtime(descriptor, data_dir, **options)
    runtime.configure_inputs(input_root(), fields={
        'convert_stereo3d': ['video_file'],
        'analyze_video': ['video_file'],
        'estimate_depth': ['video_file'],
        'upscale_video': ['video_file'],
        'package_stereo': ['left_video', 'right_video'],
    })
    worker = ProcessWorker([str(engine_python()), str(APP / 'worker.py')], cwd=str(APP),
                           idle_timeout=WORKER_DEADLINE)
    prober = ProcessWorker([str(engine_python()), str(APP / 'worker.py')], cwd=str(APP),
                           idle_timeout=600)
    runtime.register_worker('stereo3d', worker)

    def call(context, worker_instance, payload, floor=2.0, ceiling=98.0):
        try:
            return run_worker(context, worker_instance, payload, floor, ceiling)
        finally:
            worker_instance.release('All')

    def base_payload(context, parameters, action, with_selection=False):
        payload = dict(parameters)
        payload['_action'] = action
        payload['_ffmpeg'] = ffmpeg_binary()
        payload['_engine_python'] = str(engine_python())
        payload['_progress_file'] = str(context.path('worker-progress.json'))
        if with_selection:
            apply_selection(context, payload)
        return payload

    # ------------------------------------------------------------------ conversion

    def convert_stereo3d(context, parameters):
        context.cancellation.check()
        backend_id = selected_backend(context)
        payload = base_payload(context, spec.apply_preset(parameters), 'convert', True)
        info = probe_input(payload['video_file'])
        payload['_source_info'] = info
        payload['_input_path'] = str(Path(payload['video_file']).resolve())
        if backend_id == 'cystereo':
            require_engine('video-depth-anything')
            depth = depth_pack_for(payload)
            payload['_depth_checkpoint'] = depth['path']
            payload['_depth_source'] = str(engine_source('video-depth-anything'))
            payload['depth_encoder'] = depth['encoder']
        if payload['upscale_enabled'] and backend_id == 'cystereo':
            upscale = upscale_pack_for(payload)
            payload['_upscale_checkpoint'] = upscale['path']
            payload['_upscale_scale'] = upscale['scale'] or \
                PACKS[spec.UPSCALE_MODEL_TO_PACK[payload['upscale_model']]]['scale']
        if backend_id != 'cystereo':
            require_external(backend_id)
            payload['_action'] = 'external'
            payload['_external_backend'] = backend_id
            payload['_' + backend_id + '_source'] = str(engine_source(backend_id))
            chain = pack_chain('stereocrafter-inpainting' if backend_id == 'stereocrafter'
                               else 'stereopilot')
            payload['_' + backend_id + '_models'] = {pack: str(pack_dir(pack)) for pack in chain}
        predicted = spec.predicted_resolution(info['width'], info['height'], payload,
                                              payload.get('_upscale_scale', 1))
        context.progress(1.5, currentStep='Source read: {}x{}, {:.3f} fps; planned output '
                                          '{}x{}'.format(info['width'], info['height'],
                                                         info['fps'], predicted['packedWidth'],
                                                         predicted['packedHeight']))
        result = call(context, worker, payload)
        check_outputs(context, result, ('video_file', 'left_file', 'right_file', 'report_file',
                                        'depth_preview_file', 'anaglyph_preview_file'))
        actual = media.probe(result['video_file'], ffmpeg=ffmpeg_binary(),
                             ffprobe=ffprobe_binary())
        if (actual['width'], actual['height']) != (result['width'], result['height']):
            raise CyToolError('InvalidOutput',
                              'The encoded file is {}x{} but the pipeline announced {}x{}.'
                              .format(actual['width'], actual['height'], result['width'],
                                      result['height']))
        result['settings'] = dict(result.get('settings', {}))
        result['settings']['predictedResolution'] = predicted
        result['settings']['backendId'] = backend_id
        if result.get('peak_vram_bytes'):
            context.observe_resources(
                {'vramBytes': {str(payload['gpu_index']): result['peak_vram_bytes']}},
                {'backend': backend_id,
                 'measurement': 'torch.cuda.max_memory_allocated; excludes the CUDA driver and '
                                'the ffmpeg processes'})
        context.progress(100, currentStep='Stereo file written: {}x{}, {} frames'
                         .format(result['width'], result['height'], result['frames']))
        return result

    def require_external(backend_id):
        if not backend_ready(backend_id):
            missing = [pack for pack in (pack_chain('stereocrafter-inpainting')
                                         if backend_id == 'stereocrafter'
                                         else pack_chain('stereopilot'))
                       if not pack_installed(pack)]
            raise CyToolError('MissingModel',
                              'The {} backend is not installed. Missing: {}{}.'
                              .format(backend_id, ', '.join(missing) or 'engine checkout',
                                      '' if engine_installed(backend_id)
                                      else ' and the engine checkout'),
                              suggested_action='Install it from the Installation tab',
                              recoverable=True)

    # ----------------------------------------------------------------- other handlers

    def analyze_video(context, parameters):
        context.cancellation.check()
        payload = base_payload(context, spec.apply_preset(parameters), 'analyse')
        payload['_source_info'] = probe_input(payload['video_file'])
        payload['_input_path'] = str(Path(payload['video_file']).resolve())
        payload.setdefault('duration_seconds', None)
        payload['frame_limit'] = 0
        if payload['run_depth']:
            require_engine('video-depth-anything')
            depth = depth_pack_for(payload)
            payload['_depth_checkpoint'] = depth['path']
            payload['_depth_source'] = str(engine_source('video-depth-anything'))
            payload['depth_encoder'] = depth['encoder']
        else:
            payload['_depth_checkpoint'] = ''
            payload['_depth_source'] = ''
        payload['precision'] = payload.get('precision') or 'fp16'
        result = call(context, prober if not payload['run_depth'] else worker, payload)
        check_outputs(context, result, ('report_file',))
        context.progress(100, currentStep='Analysis written: confidence {:.2f}, expected {}'
                         .format(result['confidence'], result['expected_stereo_quality']))
        return result

    def estimate_depth(context, parameters):
        context.cancellation.check()
        require_engine('video-depth-anything')
        payload = base_payload(context, spec.apply_preset(parameters), 'depth', True)
        payload['_source_info'] = probe_input(payload['video_file'])
        payload['_input_path'] = str(Path(payload['video_file']).resolve())
        depth = depth_pack_for(payload)
        payload['_depth_checkpoint'] = depth['path']
        payload['_depth_source'] = str(engine_source('video-depth-anything'))
        payload['depth_encoder'] = depth['encoder']
        result = call(context, worker, payload)
        check_outputs(context, result, ('depth_video_file', 'report_file', 'depth_arrays_dir'))
        context.progress(100, currentStep='Depth written: {} frames'.format(result['frames']))
        return result

    def upscale_video(context, parameters):
        context.cancellation.check()
        require_engine('video-depth-anything')
        payload = base_payload(context, dict(parameters), 'upscale', True)
        payload = spec.apply_preset({**payload, 'quality_preset': 'balanced'})
        payload['_source_info'] = probe_input(payload['video_file'])
        payload['_input_path'] = str(Path(payload['video_file']).resolve())
        upscale = upscale_pack_for(payload)
        payload['_upscale_checkpoint'] = upscale['path']
        payload['upscale_enabled'] = True
        payload['upscale_stage'] = 'after_stereo'
        result = call(context, worker, payload)
        check_outputs(context, result, ('video_file', 'report_file'))
        context.progress(100, currentStep='Upscaled file written: {}x{}'
                         .format(result['width'], result['height']))
        return result

    def package_stereo(context, parameters):
        context.cancellation.check()
        payload = base_payload(context, dict(parameters), 'package')
        payload['_left_info'] = probe_input(payload['left_video'], 'left eye')
        payload['_right_info'] = probe_input(payload['right_video'], 'right eye')
        payload['_left_path'] = str(Path(payload['left_video']).resolve())
        payload['_right_path'] = str(Path(payload['right_video']).resolve())
        result = call(context, prober, payload)
        check_outputs(context, result, ('video_file', 'report_file'))
        context.progress(100, currentStep='Packed file written: {}x{}, {} frames'
                         .format(result['width'], result['height'], result['frames']))
        return result

    def diagnose_backend(context, parameters):
        started = time.monotonic()
        report = {
            'tool': {'version': TOOL_VERSION, 'root': str(ROOT), 'app': str(APP)},
            'engine': {'python': str(engine_python()),
                       'pythonPresent': Path(engine_python()).is_file(),
                       'sources': {engine_id: {'path': str(engine_source(engine_id)),
                                               'installed': engine_installed(engine_id),
                                               'repository': ENGINES[engine_id]['repository'],
                                               'pinnedRevision': ENGINES[engine_id]['revision']}
                                   for engine_id in ENGINES},
                       'revisions': engine_settings()['revisions']},
            'ffmpeg': dict(media.ffmpeg_version(ffmpeg_binary()),
                           ffprobe=ffprobe_binary(),
                           encoders=[name for name in media.available_encoders(ffmpeg_binary())
                                     if name in set(spec.CODEC_TO_ENCODER.values())]),
            'models': {pack_id: {'installed': pack_installed(pack_id),
                                 'directory': str(pack_dir(pack_id)),
                                 'license': PACKS[pack_id]['license'],
                                 'gated': PACKS[pack_id].get('gated', False),
                                 'downloadBytes': sum(f['sizeBytes']
                                                      for f in PACKS[pack_id]['files']
                                                      if f['required'])}
                       for pack_id in PACKS},
            'backends': {backend_id: backend_ready(backend_id)
                         for backend_id in ('cystereo', 'stereocrafter', 'stereopilot')},
            'devices': [],
        }
        context.progress(40, currentStep='Installation inspected')
        if parameters.get('probe_engine', True) and report['engine']['pythonPresent']:
            context.progress(60, currentStep='Probing the private interpreter')
            probe = call(context, prober, {'_action': 'diagnose',
                                           'depth_source': str(engine_source(
                                               'video-depth-anything'))},
                         floor=60.0, ceiling=90.0)
            report['engine'].update(probe)
            report['devices'] = probe.get('devices', [])
        report['ready'] = bool(report['backends']['cystereo'] and report['ffmpeg']['path'])
        path = context.path('outputs/diagnose.json')
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        report['report_file'] = str(path)
        report['elapsedSeconds'] = round(time.monotonic() - started, 2)
        return {'report_file': report['report_file'], 'engine': report['engine'],
                'ffmpeg': report['ffmpeg'], 'models': report['models'],
                'devices': report['devices'], 'backends': report['backends'],
                'ready': report['ready']}

    runtime.register('convert_stereo3d', convert_stereo3d, estimate=convert_estimate)
    runtime.register('analyze_video', analyze_video, estimate=analyse_estimate)
    runtime.register('estimate_depth', estimate_depth, estimate=depth_estimate)
    runtime.register('upscale_video', upscale_video, estimate=upscale_estimate)
    runtime.register('package_stereo', package_stereo, estimate=package_estimate)
    runtime.register('diagnose_backend', diagnose_backend)

    from cytools_core.shared_installation import register_operations
    register_operations(runtime, ROOT)
    return runtime


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    argv = sys.argv[1:]
    if '--data-dir' not in argv:
        argv = ['--data-dir', str(DATA / 'jobs'), *argv]
    raise SystemExit(run_cli(create_runtime, argv))
