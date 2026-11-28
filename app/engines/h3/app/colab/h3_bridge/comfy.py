"""One headless ComfyUI process per GPU, driven through its local HTTP/WebSocket API.

ComfyUI is the engine because it ships native MiniMax H3 nodes (FL2VA, Ref2VA, timed
guides, Fun ControlNet) and a memory manager that streams a 21 GB int8 transformer and a
16 GB text encoder through a 40 GB card. The bridge never exposes ComfyUI itself: it
listens on 127.0.0.1 only, and every request goes through the bridge's authentication.
Keeping the process alive between jobs keeps the weights warm in RAM/VRAM, which is what
makes the second generation of a session much faster than the first.
"""
import asyncio
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import aiohttp


class ComfyError(RuntimeError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


class ComfyInstance:
    def __init__(self, index, gpu, comfy_root, python, port, input_dir, output_dir, models_dir,
                 flags=(), log_dir=None, extra_args=()):
        self.index = index
        self.gpu = gpu
        self.comfy_root = Path(comfy_root)
        self.python = python or sys.executable
        self.port = port
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.models_dir = Path(models_dir)
        self.flags = list(flags)
        self.extra_args = list(extra_args)
        self.log_path = Path(log_dir or output_dir) / f'comfyui-gpu{index}.log'
        self.process = None
        self.state = 'stopped'
        self.error = ''
        self.busy_job = None
        self.started_at = None
        self.client_id = uuid.uuid4().hex

    @property
    def url(self):
        return f'http://127.0.0.1:{self.port}'

    def _model_paths_config(self):
        """Point ComfyUI at the bridge's model folder, wherever the notebook put it."""
        path = self.output_dir.parent / f'extra_model_paths_gpu{self.index}.yaml'
        folders = ('diffusion_models', 'text_encoders', 'vae', 'loras', 'model_patches', 'embeddings',
                   'latent_upscale_models')
        lines = ['cytools_h3:', f'    base_path: {self.models_dir.as_posix()}']
        lines += [f'    {name}: {name}/' for name in folders]
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return path

    def command(self):
        command = [self.python, str(self.comfy_root / 'main.py'), '--listen', '127.0.0.1',
                   '--port', str(self.port), '--disable-auto-launch',
                   '--input-directory', str(self.input_dir), '--output-directory', str(self.output_dir),
                   '--extra-model-paths-config', str(self._model_paths_config())]
        if self.gpu is not None:
            command += ['--cuda-device', str(self.gpu)]
        return command + self.flags + self.extra_args

    async def start(self, timeout=900):
        if self.process and self.process.poll() is None:
            return
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, 'ab')
        self.state, self.error = 'starting', ''
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        self.process = subprocess.Popen(self.command(), cwd=str(self.comfy_root), stdout=log,
                                        stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + timeout
        async with aiohttp.ClientSession() as session:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    self.state = 'failed'
                    self.error = f'ComfyUI exited with code {self.process.returncode}; see {self.log_path.name}.'
                    raise ComfyError(self.error)
                try:
                    async with session.get(self.url + '/system_stats', timeout=aiohttp.ClientTimeout(total=5)) as r:
                        if r.status == 200:
                            self.state, self.started_at = 'ready', time.time()
                            return
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(1.0)
        self.state, self.error = 'failed', 'ComfyUI did not answer within the start-up delay.'
        raise ComfyError(self.error)

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.state = 'stopped'

    @property
    def alive(self):
        return self.process is not None and self.process.poll() is None

    def tail(self, lines=200):
        try:
            data = self.log_path.read_bytes()[-200_000:].decode('utf-8', 'replace')
            return '\n'.join(data.splitlines()[-lines:])
        except OSError:
            return ''

    async def object_info(self):
        async with aiohttp.ClientSession() as session:
            async with session.get(self.url + '/object_info') as r:
                return await r.json()

    async def system_stats(self):
        async with aiohttp.ClientSession() as session:
            async with session.get(self.url + '/system_stats', timeout=aiohttp.ClientTimeout(total=10)) as r:
                return await r.json()

    async def free(self):
        async with aiohttp.ClientSession() as session:
            async with session.post(self.url + '/free', json={'unload_models': True, 'free_memory': True}) as r:
                return r.status

    async def interrupt(self, prompt_id=None):
        async with aiohttp.ClientSession() as session:
            if prompt_id:
                await session.post(self.url + '/queue', json={'delete': [prompt_id]})
            await session.post(self.url + '/interrupt', json={'prompt_id': prompt_id} if prompt_id else {})

    async def run(self, prompt, on_event, cancelled):
        """Queue one prompt, report its events, return ComfyUI's history entry.

        `on_event(kind, data)` receives progress/executing events; `cancelled()` is polled so
        a cancellation from the Tool interrupts the sampler instead of waiting for it.
        """
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(f'{self.url}/ws?clientId={self.client_id}', heartbeat=30,
                                          max_msg_size=64 * 1024 * 1024) as ws:
                async with session.post(self.url + '/prompt', json={'prompt': prompt, 'client_id': self.client_id}) as r:
                    body = await r.json(content_type=None)
                    if r.status != 200 or 'prompt_id' not in body:
                        raise ComfyError(_describe_validation(body), body)
                prompt_id = body['prompt_id']
                on_event('queued', {'prompt_id': prompt_id})
                interrupted = False
                while True:
                    if cancelled() and not interrupted:
                        interrupted = True
                        await self.interrupt(prompt_id)
                    try:
                        message = await ws.receive(timeout=1.0)
                    except asyncio.TimeoutError:
                        if not self.alive:
                            raise ComfyError('ComfyUI stopped during the generation (out of system RAM?). '
                                             'See the ComfyUI log in the Colab diagnostics.')
                        continue
                    if message.type == aiohttp.WSMsgType.BINARY:
                        continue  # latent previews
                    if message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        raise ComfyError('Lost the ComfyUI event stream.')
                    try:
                        event = json.loads(message.data)
                    except (TypeError, ValueError):
                        continue
                    kind, data = event.get('type'), event.get('data') or {}
                    if data.get('prompt_id') not in (None, prompt_id):
                        continue
                    if kind == 'execution_error':
                        raise ComfyError(_describe_execution_error(data), data)
                    if kind == 'execution_interrupted':
                        raise asyncio.CancelledError()
                    if kind == 'executing' and data.get('node') is None and data.get('prompt_id') == prompt_id:
                        break
                    if kind == 'execution_success':
                        break
                    on_event(kind, data)
                async with session.get(f'{self.url}/history/{prompt_id}') as r:
                    history = await r.json()
                return history.get(prompt_id, {})


def output_files(history, output_dir):
    """Paths of the video files a finished prompt wrote."""
    found = []
    for node_output in (history.get('outputs') or {}).values():
        for key in ('images', 'videos', 'gifs', 'animated'):
            for item in node_output.get(key) or []:
                if isinstance(item, dict) and str(item.get('filename', '')).lower().endswith(('.mp4', '.webm', '.mov', '.mkv')):
                    folder = Path(output_dir) / (item.get('subfolder') or '')
                    found.append(folder / item['filename'])
    return found


def _describe_validation(body):
    """Turn ComfyUI's node_errors into one sentence a user can act on."""
    if not isinstance(body, dict):
        return 'ComfyUI rejected the graph.'
    error = body.get('error') or {}
    parts = [error.get('message', 'ComfyUI rejected the graph.')]
    for node_id, info in (body.get('node_errors') or {}).items():
        for item in info.get('errors', []):
            detail = item.get('details') or item.get('message')
            parts.append(f'{info.get("class_type", node_id)}: {detail}')
    text = ' | '.join(parts)
    if 'value_not_in_list' in json.dumps(body) or 'not in list' in text:
        text += ' - a required model file is probably not installed on the GPU machine (Models tab).'
    return text


def _describe_execution_error(data):
    message = data.get('exception_message', '').strip()
    node = data.get('node_type', '')
    lowered = message.lower()
    if 'out of memory' in lowered or 'outofmemory' in data.get('exception_type', '').lower():
        return (f'Out of GPU memory in {node}. Lower the short edge (e.g. 544) or the duration, '
                'or pick a lighter precision profile.')
    return f'{node}: {message}' if node else message or 'ComfyUI failed.'
