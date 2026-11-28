"""Authenticated HTTP API of the bridge (aiohttp).

Routes (all under /v1, all requiring `Authorization: Bearer <token>`):

  GET  /health                 GPUs, profile, engine state, disk, licence confirmation
  GET  /models                 catalogue with per-file state + installer progress
  POST /models/install         {paths?|profile?, includeControl, includeTurbo, licenseConfirmed}
  POST /models/cancel | /models/remove {path}
  GET  /files/{sha256}         upload state (resume point) of one input file
  PUT  /files/{sha256}         append a chunk (Content-Range) of an input file
  POST /validate               normalise a request and list missing models (dry run)
  POST /jobs                   queue a generation or a film  GET /jobs, GET /jobs/{id}
  POST /jobs/{id}/cancel       GET  /jobs/{id}/result[?kind=lossless] (Range supported)
  POST /free                   unload models from every ComfyUI instance
  GET  /logs?lines=N           bridge and ComfyUI log tails

The token comes from the notebook (random per session) and is compared in constant
time. Nothing here executes a command received from the network.
"""
import argparse
import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from aiohttp import web

from . import BRIDGE_VERSION, PROTOCOL, catalog, film, graph, profiles, spec
from .comfy import ComfyError, ComfyInstance, output_files
from .downloads import Installer

LOG = logging.getLogger('h3_bridge')
SHA256 = re.compile(r'^[a-f0-9]{64}$')
ALLOWED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.mp4', '.mov', '.webm', '.mkv',
                      '.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac'}
MAX_UPLOAD = 2 * 1024 ** 3


def gpu_inventory():
    """nvidia-smi is present on every Colab GPU runtime; torch is not imported here."""
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,compute_cap,driver_version',
             '--format=csv,noheader,nounits'], text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in output.strip().splitlines():
        index, name, total, used, capability, driver = [x.strip() for x in line.split(',')]
        major, _, minor = capability.partition('.')
        gpus.append({'index': int(index), 'name': name, 'vramMiB': int(float(total)),
                     'usedMiB': int(float(used)), 'computeCapability': [int(major), int(minor or 0)],
                     'driver': driver})
    return gpus


def torch_cuda(python):
    try:
        return subprocess.check_output([python, '-c', 'import torch;print(torch.version.cuda or "")'],
                                       text=True, timeout=120, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return ''


class Job:
    def __init__(self, job_id, request, client_job_id=''):
        self.id = job_id
        self.request = request
        self.client_job_id = client_job_id
        self.state = 'queued'
        self.phase = 'queued'
        self.progress = 0.0
        self.message = ''
        self.error = ''
        self.created = time.time()
        self.started = None
        self.finished = None
        self.gpu = None
        self.result = None
        self.cancel_requested = False
        self.step = [0, 0]
        self.sampling_started = None
        self.info = {}

    def to_dict(self):
        return {'id': self.id, 'clientJobId': self.client_job_id, 'state': self.state, 'phase': self.phase,
                'progress': round(self.progress, 4), 'message': self.message, 'error': self.error,
                'created': self.created, 'started': self.started, 'finished': self.finished, 'gpu': self.gpu,
                'step': self.step, 'result': self.result, 'request': self.request, 'models': self.info.get('files'),
                'precision': self.info.get('precision')}


class Bridge:
    def __init__(self, args):
        self.args = args
        self.token = args.token
        self.work = Path(args.work_dir)
        self.jobs_dir = self.work / 'jobs'
        self.input_dir = self.work / 'input'
        self.output_dir = self.work / 'output'
        self.models_dir = Path(args.models_dir)
        for folder in (self.jobs_dir, self.input_dir, self.output_dir, self.models_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self.python = args.comfy_python or sys.executable
        self.gpus = gpu_inventory()
        self.torch_cuda = torch_cuda(self.python) if self.gpus else ''
        smallest = min((g['vramMiB'] for g in self.gpus), default=0) / 1024
        capability = tuple(min((g['computeCapability'] for g in self.gpus), default=[0, 0]))
        self.int8 = profiles.int8_supported(self.torch_cuda, capability)
        self.profile = profiles.choose(smallest, self.torch_cuda, capability, args.profile)
        self.installer = Installer(self.models_dir, connections=args.connections,
                                   verify_hash=not args.skip_hash)
        self.license = self._read_license()
        self.jobs = {}
        self.queue = asyncio.Queue()
        self.instances = []
        self.engine_check = {'ok': None, 'problems': [], 'film': {'ok': None, 'problems': []}}
        self._load_jobs()

    # ------------------------------------------------------------ persistence
    def _read_license(self):
        try:
            return json.loads((self.work / 'license.json').read_text())
        except (OSError, ValueError):
            return {'confirmed': bool(self.args.license_confirmed), 'source': 'notebook' if self.args.license_confirmed else ''}

    def _save_job(self, job):
        folder = self.jobs_dir / job.id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'job.json').write_text(json.dumps(job.to_dict()))

    def _load_jobs(self):
        for path in sorted(self.jobs_dir.glob('*/job.json')):
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            job = Job(data['id'], data['request'], data.get('clientJobId', ''))
            for key in ('state', 'phase', 'progress', 'message', 'error', 'created', 'started', 'finished',
                        'gpu', 'result', 'step'):
                setattr(job, key, data.get(key, getattr(job, key)))
            if job.state in ('queued', 'running'):
                job.state, job.error = 'failed', 'The bridge restarted before this job finished. Submit it again.'
                job.finished = time.time()
            self.jobs[job.id] = job

    # ------------------------------------------------------------ engine
    async def start_engines(self):
        indexes = [g['index'] for g in self.gpus] if self.gpus else [None]
        if self.args.gpus == 'none':
            indexes = [None]
        elif self.args.gpus not in ('', 'all'):
            wanted = {int(x) for x in self.args.gpus.split(',')}
            indexes = [i for i in indexes if i in wanted]
        flags = list(self.profile['flags'])
        if self.args.sage_attention:
            flags.append('--use-sage-attention')
        flags += self.args.comfy_flag
        for n, gpu in enumerate(indexes):
            instance = ComfyInstance(n, gpu, self.args.comfy_root, self.python, self.args.comfy_port + n,
                                     self.input_dir, self.output_dir / f'gpu{n}', self.models_dir, flags,
                                     log_dir=self.work / 'logs', extra_args=['--cpu'] if gpu is None and self.args.allow_cpu else [])
            self.instances.append(instance)
        await asyncio.gather(*(instance.start() for instance in self.instances), return_exceptions=True)
        await self.check_engine()
        for instance in self.instances:
            asyncio.create_task(self._worker(instance))

    async def check_engine(self):
        """Refuse to generate with an engine whose H3 nodes do not match what graph.py emits."""
        ready = next((i for i in self.instances if i.alive and i.state == 'ready'), None)
        if ready is None:
            self.engine_check = {'ok': False, 'problems': ['no ComfyUI instance started'],
                                 'film': {'ok': False, 'problems': ['no ComfyUI instance started']}}
            return
        try:
            info = await ready.object_info()
            problems, film_problems = graph.check_engine(info), graph.check_film_engine(info)
        except Exception as exc:
            problems = film_problems = [f'object_info unavailable: {exc}']
        self.engine_check = {'ok': not problems, 'problems': problems,
                             'film': {'ok': not film_problems, 'problems': film_problems}}
        if problems:
            LOG.error('engine check failed: %s', '; '.join(problems))
        if film_problems:
            LOG.warning('films unavailable: %s', '; '.join(film_problems))

    async def _worker(self, instance):
        while True:
            job = await self.queue.get()
            if job.cancel_requested:
                job.state, job.phase, job.finished = 'cancelled', 'cancelled', time.time()
                self._save_job(job)
                continue
            if not instance.alive:
                try:
                    await instance.start()
                except ComfyError as exc:
                    self._fail(job, f'ComfyUI could not start on GPU {instance.gpu}: {exc}')
                    continue
            instance.busy_job = job.id
            try:
                await self._run(job, instance)
            finally:
                instance.busy_job = None

    def _fail(self, job, message):
        job.state, job.error, job.phase, job.finished = 'failed', message, 'failed', time.time()
        self._save_job(job)
        LOG.warning('job %s failed: %s', job.id, message)

    async def _run(self, job, instance):
        job.state, job.phase, job.started, job.gpu = 'running', 'loading', time.time(), instance.gpu
        job.progress = 0.02
        self._save_job(job)
        is_film = job.request.get('task') == 'film'
        try:
            if is_film:
                prompt, info = graph.build_film(job.request, self.profile)
            else:
                prompt, info = graph.build(job.request, self.profile, output_prefix=f'cytools_h3/{job.id}')
        except (KeyError, ValueError) as exc:
            return self._fail(job, f'Could not build the graph: {exc}')
        job.info = info
        missing = [p for p in sorted(set(info['files'].values())) if not self.installer.installed(p)]
        if missing:
            return self._fail(job, 'Missing model files on the GPU machine: ' + ', '.join(missing) +
                              '. Install them from the Models tab of the Tool.')
        sampler_node = info['sampler_node']
        decode_nodes = set(info['decode_nodes'])
        save_node = info['save_node']

        film_state = {'segment': 0, 'count': len(job.request['film']['segments']) if is_film else 0, 'step': 0.0}

        def on_film_event(kind, data):
            count = max(1, film_state['count'])
            if kind == 'cytools_h3_film':
                phase = data.get('phase')
                if phase == 'reused':
                    film_state['reused'] = int(data.get('segments') or 0)
                    job.message = f'{film_state["reused"]} unchanged segment(s) reused from an earlier run'
                elif phase in ('sampling', 'decoding', 'saved'):
                    film_state['segment'] = int(data.get('segment') or 0)
                    film_state['step'] = 0.0 if phase == 'sampling' else 1.0
                    job.phase = f'segment {film_state["segment"]}/{count}: {phase}'
                    if phase == 'sampling' and job.sampling_started is None:
                        job.sampling_started = time.time()
                elif phase == 'assembling':
                    job.phase, film_state['segment'], film_state['step'] = 'assembling', count, 1.0
                done = max(0, film_state['segment'] - 1) + film_state['step']
                job.progress = max(job.progress, 0.05 + 0.9 * done / count)
            elif kind == 'progress' and data.get('node') == sampler_node and film_state['segment']:
                value, maximum = int(data.get('value', 0)), max(1, int(data.get('max', 1)))
                job.step = [value, maximum]
                film_state['step'] = min(0.95, value / maximum)
                done = film_state['segment'] - 1 + film_state['step']
                job.progress = max(job.progress, 0.05 + 0.9 * done / count)
                job.message = f'segment {film_state["segment"]}/{count} - step {value}/{maximum}'
            elif kind == 'executing' and job.phase in ('queued', 'loading'):
                job.phase = 'loading'
                job.progress = max(job.progress, 0.03)
            self._save_job(job)

        def on_event(kind, data):
            if is_film:
                return on_film_event(kind, data)
            if kind == 'executing':
                node = data.get('node')
                if node == sampler_node:
                    job.phase, job.sampling_started = 'sampling', time.time()
                elif node in decode_nodes:
                    job.phase, job.progress = 'decoding', max(job.progress, 0.88)
                elif node == save_node:
                    job.phase, job.progress = 'encoding', max(job.progress, 0.96)
                elif job.phase in ('queued', 'loading'):
                    job.phase = 'loading'
                    job.progress = max(job.progress, 0.05)
            elif kind == 'progress' and data.get('node') == sampler_node:
                value, maximum = int(data.get('value', 0)), max(1, int(data.get('max', 1)))
                job.step = [value, maximum]
                job.progress = max(job.progress, 0.10 + 0.78 * value / maximum)
                if job.sampling_started and value:
                    per_step = (time.time() - job.sampling_started) / value
                    job.message = f'step {value}/{maximum} - {per_step:.1f} s/step'
            self._save_job(job)

        try:
            history = await instance.run(prompt, on_event, lambda: job.cancel_requested)
        except asyncio.CancelledError:
            job.state, job.phase, job.finished = 'cancelled', 'cancelled', time.time()
            self._save_job(job)
            return
        except ComfyError as exc:
            return self._fail(job, str(exc))
        except Exception as exc:  # the job, not the bridge, must carry the failure
            return self._fail(job, f'{type(exc).__name__}: {exc}')
        if job.cancel_requested:
            job.state, job.phase, job.finished = 'cancelled', 'cancelled', time.time()
            self._save_job(job)
            return
        videos = output_files(history, instance.output_dir)
        if is_film:
            return self._finish_film(job, instance, videos)
        if not videos or not videos[0].is_file():
            return self._fail(job, 'ComfyUI finished without writing a video file.')
        target = self.jobs_dir / job.id / 'result.mp4'
        shutil.move(str(videos[0]), target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        elapsed = time.time() - job.started
        sampling = (time.time() - job.sampling_started) if job.sampling_started else None
        job.result = {'bytes': target.stat().st_size, 'sha256': digest, 'width': job.request['width'],
                      'height': job.request['height'], 'frames': job.request['frames'],
                      'duration': job.request['frames'] / spec.FPS, 'seconds': round(elapsed, 1),
                      'samplingSeconds': round(sampling, 1) if sampling else None,
                      'gpuName': next((g['name'] for g in self.gpus if g['index'] == instance.gpu), 'CPU')}
        job.state, job.phase, job.progress, job.finished = 'completed', 'completed', 1.0, time.time()
        job.message = f'Done in {elapsed:.0f} s'
        self._save_job(job)

    def _finish_film(self, job, instance, videos):
        preview = next((v for v in videos if v.name == 'film.mp4' and v.is_file()), None)
        if preview is None:
            return self._fail(job, 'The film sampler finished without writing film.mp4.')
        run = preview.parent
        try:
            manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            manifest = {}
        folder = self.jobs_dir / job.id
        target = folder / 'result.mp4'
        shutil.copyfile(preview, target)  # the run folder stays: its segments are reused by later runs
        result = {'bytes': target.stat().st_size, 'sha256': _sha256(target), 'width': job.request['width'],
                  'height': job.request['height'], 'frames': manifest.get('frames', job.request['frames']),
                  'duration': manifest.get('frames', job.request['frames']) / spec.FPS,
                  'segments': len(job.request['film']['segments']), 'reused': manifest.get('reusedSegments', 0),
                  'runFolder': str(run), 'seconds': round(time.time() - job.started, 1),
                  'samplingSeconds': round(time.time() - job.sampling_started, 1) if job.sampling_started else None,
                  'segmentSeconds': [s.get('seconds') for s in manifest.get('segments', [])],
                  'gpuName': next((g['name'] for g in self.gpus if g['index'] == instance.gpu), 'CPU')}
        lossless = next((v for v in videos if v.suffix == '.mkv' and v.is_file()), None)
        if lossless is not None and job.request.get('lossless'):
            copy = folder / 'result_lossless.mkv'
            shutil.copyfile(lossless, copy)
            result['lossless'] = {'bytes': copy.stat().st_size, 'sha256': _sha256(copy)}
        job.result = result
        job.state, job.phase, job.progress, job.finished = 'completed', 'completed', 1.0, time.time()
        job.message = f'Film done in {result["seconds"]:.0f} s ({result["reused"]} segment(s) reused)'
        self._save_job(job)

    # ------------------------------------------------------------ helpers
    def _image_size(self, name):
        from PIL import Image
        with Image.open(self._input_path(name)) as image:
            return image.size

    def _input_path(self, name):
        path = (self.input_dir / name).resolve()
        if not path.is_relative_to(self.input_dir.resolve()) or not path.is_file():
            raise spec.RequestError(f'Input file {name!r} was not uploaded to the bridge.')
        return path

    def normalize(self, request):
        if isinstance(request, dict) and request.get('task') == 'film':
            normalized = film.normalize(request, profile_int8=self.int8)
            for name, suffixes in film.request_files(normalized, kinds=True):
                if Path(name).suffix.lower() not in suffixes:
                    raise spec.RequestError(f'Unsupported film file type: {name}.')
                self._input_path(name)
            return normalized
        normalized = spec.normalize(request, image_size=self._image_size)
        for name in spec.request_files(normalized):
            self._input_path(name)
        return normalized

    def build(self, normalized):
        if normalized.get('task') == 'film':
            return graph.build_film(normalized, self.profile)
        return graph.build(normalized, self.profile)

    def health(self):
        disk = shutil.disk_usage(self.models_dir)
        return {
            'protocol': PROTOCOL, 'bridgeVersion': BRIDGE_VERSION, 'gpus': gpu_inventory() or self.gpus,
            'torchCuda': self.torch_cuda, 'profile': self.profile,
            'engine': {'root': str(self.args.comfy_root), 'revision': self.args.comfy_revision,
                       'check': self.engine_check,
                       'instances': [{'gpu': i.gpu, 'state': i.state if i.alive or i.state != 'ready' else 'stopped',
                                      'error': i.error, 'busyJob': i.busy_job, 'port': i.port} for i in self.instances]},
            'disk': {'modelsDir': str(self.models_dir), 'freeBytes': disk.free, 'totalBytes': disk.total},
            'license': {'confirmed': bool(self.license.get('confirmed')), 'source': self.license.get('source', ''),
                        'name': catalog.LICENSE_NAME, 'url': catalog.LICENSE_URL, 'notice': catalog.LICENSE_NOTICE},
            'queue': {'waiting': self.queue.qsize(),
                      'running': sum(1 for j in self.jobs.values() if j.state == 'running')},
            'host': {'colab': 'COLAB_RELEASE_TAG' in os.environ or os.path.isdir('/content'),
                     'platform': sys.platform},
            'time': time.time(),
        }


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def build_app(bridge):
    routes = web.RouteTableDef()

    @web.middleware
    async def authenticate(request, handler):
        supplied = request.headers.get('Authorization', '')
        if not bridge.token or not supplied.startswith('Bearer ') or \
                not hmac.compare_digest(supplied[7:].encode(), bridge.token.encode()):
            return web.json_response({'error': 'Authentication required.'}, status=401)
        try:
            return await handler(request)
        except spec.RequestError as exc:
            return web.json_response({'error': str(exc), 'code': 'InvalidRequest'}, status=400)
        except web.HTTPException:
            raise
        except Exception as exc:
            LOG.exception('request failed')
            return web.json_response({'error': f'{type(exc).__name__}: {exc}', 'code': 'BridgeError'}, status=500)

    @routes.get('/v1/health')
    async def health(request):
        return web.json_response(bridge.health())

    @routes.get('/v1/models')
    async def models(request):
        wanted = {e['path'] for e in catalog.files_for_profile(bridge.profile, include_control=True)}
        return web.json_response({
            'repository': catalog.REPOSITORY, 'revision': catalog.REVISION, 'license': catalog.LICENSE_NAME,
            'licenseUrl': catalog.LICENSE_URL, 'notice': catalog.LICENSE_NOTICE,
            'applicationUrl': catalog.LICENSE_APPLICATION_URL, 'profile': bridge.profile,
            'recommended': sorted(wanted), 'files': bridge.installer.inventory(),
            'installer': bridge.installer.snapshot(), 'modelsDir': str(bridge.models_dir),
            'freeBytes': shutil.disk_usage(bridge.models_dir).free,
            'userLoras': sorted(p.name for p in (bridge.models_dir / 'loras').glob('*.safetensors')
                                if f'loras/{p.name}' not in catalog.FILES)})

    @routes.post('/v1/models/install')
    async def install(request):
        body = await request.json()
        if not body.get('licenseConfirmed'):
            return web.json_response({'error': 'The MiniMax H3 licence confirmation is required before any download.',
                                      'code': 'LicenseRequired'}, status=403)
        bridge.license = {'confirmed': True, 'source': 'tool', 'at': time.time()}
        (bridge.work / 'license.json').write_text(json.dumps(bridge.license))
        paths = body.get('paths') or [e['path'] for e in catalog.files_for_profile(
            bridge.profile, include_control=body.get('includeControl', True), include_turbo=body.get('includeTurbo', False))]
        if body.get('includeFilm') and not body.get('paths'):
            paths += [e['path'] for e in catalog.files_for_film(bridge.profile, 'community_turbo8', True)
                      if e['path'] not in paths]
        unknown = [p for p in paths if p not in catalog.FILES]
        if unknown:
            raise spec.RequestError('Unknown catalogue entries: ' + ', '.join(unknown))
        try:
            bridge.installer.start(paths)
        except RuntimeError as exc:
            return web.json_response({'error': str(exc), 'code': 'Busy'}, status=409)
        return web.json_response(bridge.installer.snapshot())

    @routes.post('/v1/models/cancel')
    async def cancel_install(request):
        bridge.installer.cancel()
        return web.json_response(bridge.installer.snapshot())

    @routes.post('/v1/models/remove')
    async def remove_model(request):
        body = await request.json()
        if bridge.installer.busy:
            return web.json_response({'error': 'Wait for the installation to finish.', 'code': 'Busy'}, status=409)
        if any(j.state == 'running' for j in bridge.jobs.values()):
            return web.json_response({'error': 'A generation is running.', 'code': 'Busy'}, status=409)
        if body.get('path') not in catalog.FILES:
            raise spec.RequestError('Unknown catalogue entry.')
        bridge.installer.remove(body['path'])
        return web.json_response({'removed': body['path']})

    def _upload_paths(sha, ext):
        if not SHA256.match(sha or '') or ext.lower() not in ALLOWED_EXTENSIONS:
            raise spec.RequestError('Invalid file identity or extension.')
        final = bridge.input_dir / 'cytools' / (sha + ext.lower())
        return final, final.with_name(final.name + '.part')

    @routes.get('/v1/files/{sha}')
    async def file_state(request):
        final, partial = _upload_paths(request.match_info['sha'], request.query.get('ext', ''))
        if final.is_file():
            return web.json_response({'complete': True, 'received': final.stat().st_size,
                                      'file': f'cytools/{final.name}'})
        return web.json_response({'complete': False, 'received': partial.stat().st_size if partial.is_file() else 0,
                                  'file': f'cytools/{final.name}'})

    @routes.put('/v1/files/{sha}')
    async def upload(request):
        sha = request.match_info['sha']
        final, partial = _upload_paths(sha, request.query.get('ext', ''))
        if final.is_file():
            return web.json_response({'complete': True, 'received': final.stat().st_size, 'file': f'cytools/{final.name}'})
        match = re.match(r'bytes (\d+)-(\d+)/(\d+)$', request.headers.get('Content-Range', ''))
        if not match:
            raise spec.RequestError('Content-Range: bytes start-end/total is required.')
        start, end, total = map(int, match.groups())
        if total > MAX_UPLOAD or end < start or end >= total:
            raise spec.RequestError('Invalid or oversized upload range.')
        final.parent.mkdir(parents=True, exist_ok=True)
        current = partial.stat().st_size if partial.is_file() else 0
        if start != current:
            return web.json_response({'complete': False, 'received': current, 'file': f'cytools/{final.name}',
                                      'error': 'Resume from the received offset.'}, status=409)
        data = await request.read()
        if len(data) != end - start + 1:
            raise spec.RequestError('The chunk length does not match Content-Range.')
        with open(partial, 'ab') as handle:
            handle.write(data)
        received = current + len(data)
        if received == total:
            digest = hashlib.sha256()
            with open(partial, 'rb') as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != sha:
                partial.unlink(missing_ok=True)
                raise spec.RequestError('Uploaded file is corrupted (SHA-256 mismatch). Upload it again.')
            partial.replace(final)
            return web.json_response({'complete': True, 'received': received, 'file': f'cytools/{final.name}'})
        return web.json_response({'complete': False, 'received': received, 'file': f'cytools/{final.name}'})

    @routes.post('/v1/validate')
    async def validate(request):
        body = await request.json()
        normalized = bridge.normalize(body.get('request') or {})
        prompt, info = bridge.build(normalized)
        missing = [p for p in sorted(set(info['files'].values())) if not bridge.installer.installed(p)]
        gpu = bridge.gpus[0]['name'] if bridge.gpus else 'CPU'
        estimate = film.estimate_seconds(normalized, gpu) if normalized.get('task') == 'film' else \
            spec.estimate_seconds(normalized, gpu)
        answer = {'request': normalized, 'models': info['files'], 'precision': info['precision'],
                  'missing': missing, 'nodes': len(prompt), 'estimatedSeconds': estimate}
        if normalized.get('task') == 'film':
            answer['filmEngine'] = bridge.engine_check.get('film')
        return web.json_response(answer)

    @routes.post('/v1/jobs')
    async def submit(request):
        body = await request.json()
        if not bridge.license.get('confirmed'):
            return web.json_response({'error': 'Confirm the MiniMax H3 licence first (Models tab of the Tool).',
                                      'code': 'LicenseRequired'}, status=403)
        normalized = bridge.normalize(body.get('request') or {})
        if not bridge.instances:
            return web.json_response({'error': 'No ComfyUI engine is running on the bridge.', 'code': 'EngineDown'}, status=503)
        if bridge.engine_check.get('ok') is False:
            return web.json_response({'error': 'The ComfyUI engine on the bridge does not provide the MiniMax H3 nodes '
                                               'this Tool uses: ' + '; '.join(bridge.engine_check['problems'][:5]),
                                      'code': 'EngineMismatch'}, status=503)
        film_check = bridge.engine_check.get('film') or {}
        if normalized.get('task') == 'film' and film_check.get('ok') is False:
            return web.json_response({'error': 'Films need ComfyUI-MiniMaxH3-TimelineDirector and the CyTools H3 Film '
                                               'nodes on the GPU machine (notebook option INSTALL_FILM_NODES): ' +
                                               '; '.join(film_check.get('problems', [])[:5]),
                                      'code': 'EngineMismatch'}, status=503)
        job = Job(uuid.uuid4().hex, normalized, str(body.get('clientJobId', ''))[:128])
        bridge.jobs[job.id] = job
        bridge._save_job(job)
        await bridge.queue.put(job)
        return web.json_response(job.to_dict())

    @routes.get('/v1/jobs')
    async def list_jobs(request):
        return web.json_response([j.to_dict() for j in sorted(bridge.jobs.values(), key=lambda j: j.created)][-200:])

    def _job(request):
        job = bridge.jobs.get(request.match_info['id'])
        if job is None:
            raise web.HTTPNotFound(text=json.dumps({'error': 'Unknown job.'}), content_type='application/json')
        return job

    @routes.get('/v1/jobs/{id}')
    async def get_job(request):
        return web.json_response(_job(request).to_dict())

    @routes.post('/v1/jobs/{id}/cancel')
    async def cancel_job(request):
        job = _job(request)
        if job.state in ('queued', 'running'):
            job.cancel_requested = True
            if job.state == 'queued':
                job.state, job.phase, job.finished = 'cancelled', 'cancelled', time.time()
            bridge._save_job(job)
        return web.json_response(job.to_dict())

    @routes.get('/v1/jobs/{id}/result')
    async def result(request):
        job = _job(request)
        lossless = request.query.get('kind') == 'lossless'
        path = bridge.jobs_dir / job.id / ('result_lossless.mkv' if lossless else 'result.mp4')
        if job.state != 'completed' or not path.is_file():
            return web.json_response({'error': 'No result for this job.'}, status=404)
        return web.FileResponse(path, headers={'Content-Type': 'video/x-matroska' if lossless else 'video/mp4'})

    @routes.post('/v1/free')
    async def free(request):
        for instance in bridge.instances:
            if instance.alive and not instance.busy_job:
                await instance.free()
        return web.json_response({'freed': True})

    @routes.get('/v1/logs')
    async def logs(request):
        lines = min(int(request.query.get('lines', 200)), 2000)
        bridge_log = bridge.work / 'logs' / 'bridge.log'
        try:
            text = '\n'.join(bridge_log.read_text(errors='replace').splitlines()[-lines:])
        except OSError:
            text = ''
        return web.json_response({'bridge': text, 'comfyui': {str(i.gpu): i.tail(lines) for i in bridge.instances}})

    app = web.Application(middlewares=[authenticate], client_max_size=64 * 1024 * 1024 + 1024)
    app.add_routes(routes)

    async def on_startup(app):
        await bridge.start_engines()

    async def on_cleanup(app):
        for instance in bridge.instances:
            instance.stop()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='CyTools MiniMax H3 bridge')
    parser.add_argument('--work-dir', default='/content/cytools_h3')
    parser.add_argument('--models-dir', default='/content/cytools_h3/models')
    parser.add_argument('--comfy-root', default='/content/ComfyUI')
    parser.add_argument('--comfy-python', default='')
    parser.add_argument('--comfy-revision', default='')
    parser.add_argument('--comfy-port', type=int, default=8188)
    parser.add_argument('--comfy-flag', action='append', default=[])
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--token', default=os.environ.get('CYTOOLS_H3_TOKEN', ''))
    parser.add_argument('--profile', default='auto', choices=['auto', *profiles.PROFILES])
    parser.add_argument('--gpus', default='all')
    parser.add_argument('--connections', type=int, default=8)
    parser.add_argument('--skip-hash', action='store_true')
    parser.add_argument('--sage-attention', action='store_true')
    parser.add_argument('--license-confirmed', action='store_true')
    parser.add_argument('--allow-cpu', action='store_true', help='development only: run ComfyUI on CPU')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.token:
        args.token = secrets.token_urlsafe(32)
        print('Generated bridge token:', args.token, flush=True)
    work = Path(args.work_dir)
    (work / 'logs').mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(work / 'logs' / 'bridge.log'), logging.StreamHandler()])
    bridge = Bridge(args)
    web.run_app(build_app(bridge), host=args.host, port=args.port, access_log=None, print=None)


if __name__ == '__main__':
    main()
