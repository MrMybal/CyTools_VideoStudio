"""HTTP client of the GPU bridge, built for a tunnel that can hiccup.

Uploads are content-addressed (SHA-256) and sent in chunks with Content-Range, so a file
already on the bridge is never sent twice and an interrupted upload resumes at the byte
the bridge reports. Results are downloaded with Range requests for the same reason.
Every blocking call takes a `cancelled()` callable so a job cancellation is honoured
between chunks and polls rather than after a long transfer.
"""
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

CHUNK = 8 * 1024 * 1024
USER_AGENT = 'CyTools-MiniMaxH3'


class BridgeError(RuntimeError):
    def __init__(self, code, message, status=None):
        super().__init__(message)
        self.code = code
        self.status = status


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Credentials never follow a redirect to a different endpoint."""

    def redirect_request(self, *args, **kwargs):
        return None


def sha256_of(path, cancelled=lambda: False):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            if cancelled():
                raise BridgeError('Cancelled', 'Cancelled.')
            digest.update(block)
    return digest.hexdigest()


class BridgeClient:
    def __init__(self, url, token, timeout=60, retries=4):
        self.url = url.rstrip('/')
        self.token = token
        self.timeout = timeout
        self.retries = retries
        self._opener = urllib.request.build_opener(_NoRedirect())

    # ----------------------------------------------------------------- transport
    def _request(self, method, path, body=None, headers=None, raw=False, timeout=None, retry=True):
        data = None
        all_headers = {'Authorization': 'Bearer ' + self.token, 'User-Agent': USER_AGENT}
        if isinstance(body, (bytes, bytearray)):
            data = bytes(body)
            all_headers['Content-Type'] = 'application/octet-stream'
        elif body is not None:
            data = json.dumps(body).encode()
            all_headers['Content-Type'] = 'application/json'
        all_headers.update(headers or {})
        attempts = self.retries if retry else 1
        last = None
        for attempt in range(attempts):
            request = urllib.request.Request(self.url + path, data=data, method=method, headers=all_headers)
            try:
                response = self._opener.open(request, timeout=timeout or self.timeout)
                if raw:
                    return response
                with response:
                    payload = response.read()
                return json.loads(payload) if payload else {}
            except urllib.error.HTTPError as exc:
                try:
                    detail = json.loads(exc.read() or b'{}')
                except ValueError:
                    detail = {}
                message = detail.get('error') or f'HTTP {exc.code}'
                if exc.code == 401:
                    raise BridgeError('Unauthorized', 'The bridge refused the token. Paste the connection string '
                                      'of the current Colab session again.', 401) from None
                if exc.code in (502, 503, 504, 530) and attempt + 1 < attempts:
                    last = BridgeError('Unreachable', message, exc.code)
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if exc.code in (502, 503, 504, 530):
                    raise BridgeError('Unreachable', 'The tunnel answers but the bridge does not (HTTP '
                                      f'{exc.code}). Is the Colab session still running?', exc.code) from None
                raise BridgeError(detail.get('code') or f'HTTP{exc.code}', message, exc.code) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = BridgeError('Unreachable', f'Cannot reach the bridge at {self.url}: '
                                   f'{getattr(exc, "reason", exc)}. Check that the Colab session is running.')
                if attempt + 1 < attempts:
                    time.sleep(1.5 * (attempt + 1))
        raise last

    # ----------------------------------------------------------------- API
    def health(self):
        return self._request('GET', '/v1/health', timeout=30)

    def models(self):
        return self._request('GET', '/v1/models')

    def install(self, paths=None, include_control=True, include_turbo=False, include_film=False):
        return self._request('POST', '/v1/models/install', {
            'paths': paths or [], 'includeControl': include_control, 'includeTurbo': include_turbo,
            'includeFilm': include_film, 'licenseConfirmed': True})

    def cancel_install(self):
        return self._request('POST', '/v1/models/cancel', {})

    def remove_model(self, path):
        return self._request('POST', '/v1/models/remove', {'path': path})

    def validate(self, request):
        return self._request('POST', '/v1/validate', {'request': request})

    def submit(self, request, client_job_id=''):
        # Not retried: a lost answer must not queue the same generation twice.
        return self._request('POST', '/v1/jobs', {'request': request, 'clientJobId': client_job_id}, retry=False)

    def job(self, job_id):
        return self._request('GET', f'/v1/jobs/{job_id}')

    def jobs(self):
        return self._request('GET', '/v1/jobs')

    def cancel(self, job_id):
        return self._request('POST', f'/v1/jobs/{job_id}/cancel', {})

    def free(self):
        return self._request('POST', '/v1/free', {})

    def logs(self, lines=300):
        return self._request('GET', f'/v1/logs?lines={int(lines)}')

    def upload(self, path, progress=lambda done, total: None, cancelled=lambda: False):
        """Send a local file once; return the bridge-side name used in requests."""
        path = Path(path)
        size = path.stat().st_size
        digest = sha256_of(path, cancelled)
        ext = path.suffix.lower()
        state = self._request('GET', f'/v1/files/{digest}?ext={ext}')
        offset = state.get('received', 0)
        while not state.get('complete'):
            if cancelled():
                raise BridgeError('Cancelled', 'Cancelled.')
            with open(path, 'rb') as handle:
                handle.seek(offset)
                chunk = handle.read(CHUNK)
            if not chunk:
                raise BridgeError('UploadFailed', f'{path.name}: the bridge expects more bytes than the file has.')
            end = offset + len(chunk) - 1
            try:
                state = self._request('PUT', f'/v1/files/{digest}?ext={ext}', chunk,
                                      {'Content-Range': f'bytes {offset}-{end}/{size}'}, timeout=300)
            except BridgeError as exc:
                if exc.status != 409:
                    raise
                state = self._request('GET', f'/v1/files/{digest}?ext={ext}')
            offset = state.get('received', offset)
            progress(offset, size)
        progress(size, size)
        return state['file']

    def download_result(self, job_id, destination, expected_size=None, progress=lambda done, total: None,
                        cancelled=lambda: False, kind=''):
        destination = Path(destination)
        partial = destination.with_name(destination.name + '.part')
        for attempt in range(self.retries + 2):
            offset = partial.stat().st_size if partial.is_file() else 0
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            try:
                query = f'?kind={kind}' if kind else ''
                response = self._request('GET', f'/v1/jobs/{job_id}/result{query}', headers=headers, raw=True,
                                         timeout=300)
            except BridgeError as exc:
                if exc.code == 'Unreachable' and attempt < self.retries + 1:
                    time.sleep(2)
                    continue
                raise
            with response:
                if offset and response.status != 206:
                    offset = 0
                    partial.unlink(missing_ok=True)
                total = expected_size or (offset + int(response.headers.get('Content-Length') or 0))
                try:
                    with open(partial, 'ab') as handle:
                        while True:
                            if cancelled():
                                raise BridgeError('Cancelled', 'Cancelled.')
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            handle.write(block)
                            offset += len(block)
                            progress(offset, total)
                except (TimeoutError, ConnectionError, OSError) as exc:
                    if isinstance(exc, BridgeError):
                        raise
                    continue
            if expected_size is None or offset == expected_size:
                partial.replace(destination)
                return destination
        raise BridgeError('DownloadFailed', 'The result download keeps failing through the tunnel.')
