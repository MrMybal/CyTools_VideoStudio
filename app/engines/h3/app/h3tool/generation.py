"""One H3 generation, from local files to a local MP4.

Stages and their share of the job's progress bar:
  0-5    check the licence confirmation and the connection, conform the media locally
  5-12   upload the inputs to the bridge (content-addressed, resumable)
  12-95  queue and run on the GPU (steps reported by ComfyUI through the bridge)
  95-100 download the result and extract its last frame (for shot chaining)
Cancelling the job cancels the remote job too and waits until the bridge reports it.
"""
import json
import time
from pathlib import Path

from cytools_core import CyToolError

from . import connection, license_gate, media
from .bridge_client import BridgeClient, BridgeError
from h3_bridge import spec, BRIDGE_VERSION

IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
VIDEO_SUFFIXES = ('.mp4', '.mov', '.webm', '.mkv', '.avi', '.m4v')
AUDIO_SUFFIXES = ('.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac')
PASSTHROUGH_IMAGES = ('.png', '.jpg', '.jpeg', '.webp')
REQUEST_KEYS = ('task', 'prompt', 'duration', 'aspect', 'short_edge', 'width', 'height', 'seed', 'steps', 'sampler',
                'scheduler', 'shift_video', 'shift_audio', 'first_frame', 'last_frame', 'guides', 'references',
                'ref_image_size', 'control', 'acceleration', 'loras', 'precision', 'text_encoder_device', 'crf')


def require_license():
    if not license_gate.confirmed():
        raise CyToolError('LicenseRequired',
                          'Confirm the MiniMax H3 licence in the "Models" tab of the application before generating. '
                          'The licence excludes the EU, the UK, South Korea and the USA unless MiniMax granted you '
                          'a licence (https://platform.minimax.io/h3-license).')


def client_for(name=''):
    try:
        resolved, url, token = connection.resolve(name)
    except connection.ConnectionError_ as exc:
        raise CyToolError('ConnectionRequired', str(exc)) from None
    return resolved, BridgeClient(url, token)


def _bridge_error(exc):
    code = {'Unauthorized': 'AuthenticationRequired', 'Unreachable': 'BackendUnavailable',
            'LicenseRequired': 'LicenseRequired', 'InvalidRequest': 'InvalidParameters',
            'Cancelled': 'Cancelled'}.get(exc.code, 'BackendError')
    return CyToolError(code, str(exc), recoverable=exc.code in ('Unreachable', 'Busy'))


class Stage:
    """Maps a stage's own 0..1 onto a slice of the job's progress, inside an outer slice."""

    def __init__(self, context, low=0.0, high=100.0):
        self.context, self.low, self.high = context, low, high
        self._last = 0.0

    def report(self, fraction, step, message='', eta=None):
        now = time.monotonic()
        if now - self._last < 0.25 and fraction < 1.0:
            return
        self._last = now
        fields = {'currentStep': step}
        if message:
            fields['statusMessage'] = message[:300]
        if eta is not None and eta >= 0:
            fields['etaSeconds'] = float(eta)
        self.context.progress(round(self.low + (self.high - self.low) * max(0.0, min(1.0, fraction)), 2), **fields)

    def sub(self, low, high):
        span = self.high - self.low
        return Stage(self.context, self.low + span * low / 100.0, self.low + span * high / 100.0)


def _kind(path):
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return 'image'
    if suffix in VIDEO_SUFFIXES:
        return 'video'
    if suffix in AUDIO_SUFFIXES:
        return 'audio'
    raise CyToolError('InvalidParameters', f'{Path(path).name}: unsupported file type {suffix!r}.')


def _local(path, what):
    path = Path(path)
    if not path.is_file():
        raise CyToolError('MissingInput', f'{what}: {path} does not exist.')
    return path


def build_request(parameters):
    return {key: parameters[key] for key in REQUEST_KEYS if key in parameters and parameters[key] is not None}


def prepare(context, request, stage):
    """Validate locally, then conform each input into the job workspace.

    Returns the normalised request whose file fields point at local, conformed files."""
    cancelled = context.cancellation.event.is_set
    try:
        normalized = spec.normalize(request, image_size=lambda f: media.image_size(_local(f, 'image')))
    except spec.RequestError as exc:
        raise CyToolError('InvalidParameters', str(exc)) from None
    except OSError as exc:
        raise CyToolError('InvalidParameters', f'Cannot read an input image: {exc}') from None
    files = spec.request_files(normalized)
    control = normalized.get('control') or {}
    control_files = {control.get('video'), control.get('mask'), control.get('source_video')} - {None}
    guide_kinds = {g['file']: g['kind'] for g in normalized['guides']}
    mapping = {}
    for index, source in enumerate(files):
        stage.report(index / max(1, len(files)), 'Preparing inputs', Path(source).name)
        path = _local(source, 'input')
        kind = _kind(path)
        target = context.path(f'prepared/{index:02d}_{path.stem[:40]}')
        if kind == 'image':
            if path.suffix.lower() in PASSTHROUGH_IMAGES:
                mapping[source] = str(path)
            else:
                from PIL import Image
                with Image.open(path) as image:
                    image.convert('RGB').save(target.with_suffix('.png'))
                mapping[source] = str(target.with_suffix('.png'))
        elif kind == 'video':
            size = (normalized['width'], normalized['height']) if source in control_files else (None, None)
            keep_audio = source not in control_files and guide_kinds.get(source) != 'video'
            try:
                media.conform_video(path, target.with_suffix('.mp4'), keep_audio=keep_audio, cancelled=cancelled,
                                    width=size[0], height=size[1])
            except media.MediaError as exc:
                context.cancellation.check()
                raise CyToolError('InvalidParameters', f'{path.name}: {exc}') from None
            mapping[source] = str(target.with_suffix('.mp4'))
        else:
            try:
                media.conform_audio(path, target.with_suffix('.wav'), cancelled=cancelled)
            except media.MediaError as exc:
                context.cancellation.check()
                raise CyToolError('InvalidParameters', f'{path.name}: {exc}') from None
            mapping[source] = str(target.with_suffix('.wav'))
    for source, conformed in mapping.items():
        if Path(source).suffix.lower() in VIDEO_SUFFIXES + AUDIO_SUFFIXES:
            info = media.probe(conformed)
            if info['duration'] is not None and info['duration'] < 2.0 and source not in control_files \
                    and guide_kinds.get(source) is None:
                raise CyToolError('InvalidParameters',
                                  f'{Path(source).name} lasts {info["duration"]:.1f} s; H3 references must last 2 to 15 s.')
    return spec.replace_files(normalized, mapping)


def run(context, parameters, stage=None, output_name='h3'):
    """Full generation. Returns the operation outputs (paths are inside the job workspace)."""
    require_license()
    stage = stage or Stage(context)
    name, client = client_for(parameters.get('connection', ''))
    cancelled = context.cancellation.event.is_set
    local_request = prepare(context, build_request(parameters), stage.sub(0, 5))

    try:
        health = client.health()
    except BridgeError as exc:
        raise _bridge_error(exc) from None
    if health.get('bridgeVersion') != BRIDGE_VERSION:
        context.log(f'Bridge version {health.get("bridgeVersion")} differs from the Tool ({BRIDGE_VERSION}); '
                    'regenerate the notebook from the Colab tab if something fails.', level='Warning')

    upload = stage.sub(5, 12)
    files = spec.request_files(local_request)
    sizes = {f: Path(f).stat().st_size for f in files}
    total, done, remote = sum(sizes.values()) or 1, 0, {}
    try:
        for file in files:
            remote[file] = client.upload(
                file, progress=lambda sent, size, base=done: upload.report((base + sent) / total, 'Uploading inputs',
                                                                           Path(file).name),
                cancelled=cancelled)
            done += sizes[file]
        context.cancellation.check()
        remote_request = spec.replace_files(local_request, remote)
        job = client.submit(remote_request, client_job_id=context.job_id)
    except BridgeError as exc:
        context.cancellation.check()
        raise _bridge_error(exc) from None

    context.log(f'Bridge job {job["id"]} queued on connection {name!r}.')
    last_state = wait_remote(context, client, job, stage.sub(12, 95))
    remote_id = job['id']
    result = last_state['result']
    video_path = context.path(f'outputs/{output_name}.mp4')
    download(context, client, remote_id, video_path, result, stage.sub(95, 100))
    last_frame = context.path(f'outputs/{output_name}_last_frame.png')
    try:
        media.extract_frame(video_path, last_frame, frame=-1, cancelled=cancelled)
    except media.MediaError as exc:
        context.log(f'Last frame extraction failed: {exc}', level='Warning')
        last_frame = None
    remote_request = last_state.get('request') or remote_request
    record = {
        'video': str(video_path), 'lastFrame': str(last_frame) if last_frame else '',
        'task': remote_request['task'], 'prompt': remote_request['prompt'], 'seed': remote_request['seed'],
        'steps': remote_request['steps'], 'width': result['width'], 'height': result['height'],
        'frames': result['frames'], 'duration': round(result['duration'], 3), 'fps': spec.FPS,
        'gpu': result.get('gpuName', ''), 'generationSeconds': result.get('seconds'),
        'samplingSeconds': result.get('samplingSeconds'), 'bridgeJobId': remote_id, 'connection': name,
        'models': last_state.get('models') or {}, 'precision': last_state.get('precision') or {},
    }
    context.path(f'outputs/{output_name}.json').write_text(json.dumps(
        dict(record, request=remote_request), indent=2, ensure_ascii=False), encoding='utf-8')
    stage.report(1.0, 'Completed')
    return record


def wait_remote(context, client, job, remote_stage):
    """Follow a bridge job until it ends; cancel it when the local job is cancelled."""
    cancelled = context.cancellation.event.is_set
    remote_id, cancel_sent, last_state = job['id'], False, job
    failures = 0
    while True:
        if cancelled() and not cancel_sent:
            cancel_sent = True
            try:
                client.cancel(remote_id)
            except BridgeError:
                pass
        try:
            last_state = client.job(remote_id)
            failures = 0
        except BridgeError as exc:
            failures += 1
            if exc.code == 'Unauthorized' or failures > 30:
                raise _bridge_error(exc) from None
            time.sleep(2)
            continue
        state = last_state['state']
        if state in ('completed', 'failed', 'cancelled'):
            break
        step = last_state.get('step') or [0, 0]
        message = last_state.get('message') or last_state.get('phase', '')
        eta = None
        if step[1] and step[0] and 'step' in message:
            try:
                per_step = float(message.split('-')[-1].split('s/step')[0])
                eta = per_step * (step[1] - step[0]) + 30
            except ValueError:
                pass
        remote_stage.report(last_state.get('progress', 0.0), f'GPU: {last_state.get("phase", state)}', message, eta)
        time.sleep(1.0)
    if cancelled() or last_state['state'] == 'cancelled':
        context.cancellation.check()
        raise CyToolError('Cancelled', 'Job cancelled')
    if last_state['state'] == 'failed':
        raise CyToolError('BackendError', last_state.get('error') or 'The generation failed on the GPU machine.')
    return last_state


def download(context, client, remote_id, path, expected, stage, kind='', label='Downloading result'):
    """Download a bridge result and check its SHA-256; `expected` has bytes and sha256."""
    try:
        client.download_result(remote_id, path, expected_size=expected['bytes'],
                               progress=lambda d, t: stage.report(d / max(t, 1), label),
                               cancelled=context.cancellation.event.is_set, kind=kind)
    except BridgeError as exc:
        context.cancellation.check()
        raise _bridge_error(exc) from None
    from .bridge_client import sha256_of
    if sha256_of(path) != expected['sha256']:
        Path(path).unlink(missing_ok=True)
        raise CyToolError('IntegrityFailure', 'The downloaded file does not match the bridge result; run again.')
    return path
