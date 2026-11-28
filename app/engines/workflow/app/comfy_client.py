"""HTTP/WebSocket client for a ComfyUI server (external or embedded). No model code here."""
import json
import os
import time
from pathlib import Path
from urllib.parse import urlencode

import requests

USER_AGENT = 'CyTools-VideoStudio/0.3'


class ComfyError(Exception):
    def __init__(self, code, message, details=None):
        super().__init__(message); self.code, self.details = code, details


class ComfyClient:
    def __init__(self, url, timeout=30):
        self.url = str(url).strip().rstrip('/')
        if not self.url.startswith(('http://', 'https://')): self.url = 'http://' + self.url
        self.timeout = timeout
        self.session = requests.Session(); self.session.headers['User-Agent'] = USER_AGENT
        token = os.environ.get('VIDEOSTUDIO_COMFY_TOKEN')
        if token and self.url == os.environ.get('VIDEOSTUDIO_COMFY_URL'):
            self.session.headers['Authorization'] = 'Bearer ' + token
        self.private = os.environ.get('VIDEOSTUDIO_COMFY_PRIVATE') == '1'
        self._info, self._info_time = None, 0.

    def get_json(self, path, params=None, timeout=None):
        response = self.session.get(self.url + path, params=params, timeout=timeout or self.timeout)
        if response.status_code >= 400: raise ComfyError('ServerError', f'{path} returned HTTP {response.status_code}', response.text[:2000])
        return response.json()

    def post_json(self, path, payload, timeout=None):
        response = self.session.post(self.url + path, json=payload, timeout=timeout or self.timeout)
        if response.status_code >= 400:
            try: body = response.json()
            except ValueError: body = response.text[:2000]
            raise ComfyError('ServerError', f'{path} returned HTTP {response.status_code}', body)
        try: return response.json()
        except ValueError: return None

    def stats(self):
        try: return self.get_json('/system_stats', timeout=5)
        except (requests.RequestException, ComfyError, ValueError): return None

    def reachable(self): return self.stats() is not None

    def object_info(self, refresh=False):
        if refresh or self._info is None or time.monotonic() - self._info_time > 300:
            self._info = self.get_json('/object_info', timeout=120); self._info_time = time.monotonic()
        return self._info

    def upload(self, path, subfolder='', kind='image', overwrite=True):
        path = Path(path)
        with path.open('rb') as stream:
            response = self.session.post(self.url + '/upload/image', files={'image': (path.name, stream)},
                                         data={'subfolder': subfolder, 'type': 'input', 'overwrite': 'true' if overwrite else 'false'}, timeout=600)
        if response.status_code >= 400: raise ComfyError('UploadFailed', f'Upload of {path.name} failed with HTTP {response.status_code}', response.text[:1000])
        data = response.json()
        name = data.get('name', path.name); folder = data.get('subfolder', subfolder)
        return (folder + '/' + name) if folder else name

    def queue(self, prompt, client_id, extra_data=None):
        payload = {'prompt': prompt, 'client_id': client_id}
        if extra_data: payload['extra_data'] = extra_data
        try: data = self.post_json('/prompt', payload)
        except ComfyError as exc:
            raise ComfyError('InvalidWorkflow', describe_prompt_error(exc.details), exc.details) from exc
        if not data or 'prompt_id' not in data: raise ComfyError('ServerError', 'Server did not return a prompt id', data)
        return data['prompt_id'], data.get('node_errors') or {}

    def interrupt(self):
        try: self.session.post(self.url + '/interrupt', timeout=10)
        except requests.RequestException: pass

    def delete_queued(self, prompt_id):
        try: self.session.post(self.url + '/queue', json={'delete': [prompt_id]}, timeout=10)
        except requests.RequestException: pass

    def history(self, prompt_id):
        data = self.get_json('/history/' + prompt_id)
        return data.get(prompt_id) if isinstance(data, dict) else None

    def free(self, unload_models=True, free_memory=True):
        try: self.session.post(self.url + '/free', json={'unload_models': unload_models, 'free_memory': free_memory}, timeout=30)
        except requests.RequestException: pass

    def download(self, entry, destination):
        params = {'filename': entry.get('filename', ''), 'subfolder': entry.get('subfolder', ''), 'type': entry.get('type', 'output')}
        destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
        with self.session.get(self.url + '/view?' + urlencode(params), stream=True, timeout=600) as response:
            if response.status_code >= 400: raise ComfyError('DownloadFailed', f'/view returned HTTP {response.status_code} for {params["filename"]}')
            with destination.open('wb') as stream:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk: stream.write(chunk)
        return destination

    def track(self, prompt_id, client_id, *, on_progress, cancellation, timeout, node_count=0):
        """Follow one prompt to completion through the WebSocket; poll /history as a fallback."""
        started = time.monotonic(); executed, cached = set(), set(); current = None; last_error = None
        try:
            import websocket
            ws_url = self.url.replace('https://', 'wss://', 1).replace('http://', 'ws://', 1) + '/ws?clientId=' + client_id
            auth = self.session.headers.get('Authorization')
            ws = websocket.create_connection(ws_url, timeout=2, suppress_origin=True,
                                             header={'Authorization': auth} if auth else None)
        except Exception as exc:
            ws = None; on_progress(0, 'WebSocket unavailable, polling history', {'warning': str(exc)})
        try:
            while True:
                if cancellation.is_set():
                    self.abort(prompt_id); raise ComfyError('Cancelled', 'Job cancelled')
                if time.monotonic() - started > timeout:
                    self.abort(prompt_id); raise ComfyError('Timeout', 'Workflow execution deadline exceeded')
                if ws is not None:
                    try: message = ws.recv()
                    except Exception as exc:
                        if 'timed out' in str(exc).lower() or type(exc).__name__ == 'WebSocketTimeoutException':
                            history = self.history(prompt_id)
                            if history and history.get('status', {}).get('completed'): return history
                            if history and history.get('status', {}).get('status_str') == 'error': raise ComfyError('ExecutionFailed', history_error(history), history.get('status'))
                            continue
                        ws = None; on_progress(None, 'WebSocket closed, polling history', {'warning': str(exc)}); continue
                    if isinstance(message, (bytes, bytearray)): continue
                    try: event = json.loads(message)
                    except ValueError: continue
                    kind, data = event.get('type'), event.get('data') or {}
                    if data.get('prompt_id') not in (None, prompt_id) and kind != 'status': continue
                    if kind == 'execution_cached': cached.update(str(n) for n in data.get('nodes', []))
                    elif kind == 'executing':
                        if data.get('node') is None and data.get('prompt_id') == prompt_id:
                            history = self.wait_history(prompt_id)
                            return history
                        if current and current != data.get('node'): executed.add(current)
                        current = data.get('node'); on_progress(percent(executed, cached, node_count), f'Node {current}', {'node': current, 'display': data.get('display_node')})
                    elif kind == 'progress':
                        value, maximum = data.get('value', 0), data.get('max', 1) or 1
                        on_progress(percent(executed, cached, node_count, value / maximum), f'Node {data.get("node")}: {value}/{maximum}', {'node': data.get('node'), 'step': value, 'steps': maximum})
                    elif kind == 'executed': executed.add(str(data.get('node')))
                    elif kind == 'execution_error':
                        last_error = data; raise ComfyError('ExecutionFailed', execution_error_message(data), redact_error(data))
                    elif kind == 'execution_interrupted': raise ComfyError('Cancelled', 'Execution interrupted on the server')
                    elif kind == 'execution_success' and data.get('prompt_id') == prompt_id: return self.wait_history(prompt_id)
                else:
                    time.sleep(1)
                    history = self.history(prompt_id)
                    if history:
                        status = history.get('status', {})
                        if status.get('completed'): return history
                        if status.get('status_str') == 'error': raise ComfyError('ExecutionFailed', history_error(history), status)
        finally:
            if ws is not None:
                try: ws.close()
                except Exception: pass

    def abort(self, prompt_id):
        """Remove the queued prompt and wait until the server releases it."""
        while True:
            try:
                self.delete_queued(prompt_id)
                queue = self.get_json('/queue', timeout=5)
                running = any(len(item) > 1 and item[1] == prompt_id for item in queue['queue_running'])
                pending = any(len(item) > 1 and item[1] == prompt_id for item in queue['queue_pending'])
                if not running and not pending:
                    return
                if running and self.private:
                    self.interrupt()
            except (requests.RequestException, ComfyError, ValueError, KeyError):
                pass
            time.sleep(0.5)

    def wait_history(self, prompt_id, attempts=30):
        for _ in range(attempts):
            history = self.history(prompt_id)
            if history and (history.get('status', {}).get('completed') or history.get('outputs')): return history
            time.sleep(0.5)
        return self.history(prompt_id) or {'outputs': {}, 'status': {}}


def percent(executed, cached, node_count, fraction=0.):
    if not node_count: return None
    done = len(executed | cached)
    return max(0., min(99., 100. * (done + fraction) / node_count))


def describe_prompt_error(details):
    if not isinstance(details, dict): return 'The server rejected the workflow: ' + str(details)[:500]
    lines = [str(details.get('error', {}).get('message') or details.get('error') or 'Invalid prompt')]
    for node_id, item in (details.get('node_errors') or {}).items():
        for error in item.get('errors', []):
            lines.append(f'Node {node_id} ({item.get("class_type", "?")}): {error.get("message", "")} {error.get("details", "")}'.strip())
    return '\n'.join(lines)[:4000]


def execution_error_message(data):
    return f'Node {data.get("node_id")} ({data.get("node_type")}): {data.get("exception_type", "")} {data.get("exception_message", "")}'.strip()[:2000]


def redact_error(data):
    keep = {k: v for k, v in data.items() if k in ('node_id', 'node_type', 'exception_type', 'exception_message', 'traceback')}
    if isinstance(keep.get('traceback'), list): keep['traceback'] = keep['traceback'][-30:]
    return keep


def history_error(history):
    for message in history.get('status', {}).get('messages', []):
        if isinstance(message, list) and message and message[0] == 'execution_error': return execution_error_message(message[1])
    return 'Execution failed on the server'


def output_entries(history):
    """Flatten history outputs into [(node_id, kind, entry)] for images, gifs, audio, video, 3d, text."""
    result = []
    for node_id, outputs in (history.get('outputs') or {}).items():
        if not isinstance(outputs, dict): continue
        for key, items in outputs.items():
            if not isinstance(items, list): continue
            for item in items:
                if isinstance(item, dict) and item.get('filename'):
                    if item.get('type', 'output') == 'temp' and key == 'images': kind = 'preview'
                    else: kind = {'images': 'image', 'gifs': 'video', 'videos': 'video', 'audio': 'audio', '3d': 'mesh', 'mesh': 'mesh'}.get(key, 'file')
                    result.append((str(node_id), kind, item))
                elif key in ('text', 'string') and isinstance(item, str): result.append((str(node_id), 'text', {'text': item}))
    return result
