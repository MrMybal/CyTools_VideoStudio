"""Resumable, parallel, verified downloads of the pinned weights on the GPU machine.

A Colab VM has a fast link to the Hugging Face CDN, and a single HTTP stream leaves most
of it unused, so each file is fetched as several byte ranges at once. Progress is kept in
a sidecar `.parts.json` so a stopped download (cancel, disconnect, runtime restart with
the models on Google Drive) resumes where it was. A file is only moved into place after
its size and, unless the user turned it off, its SHA-256 match the catalogue.
"""
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import catalog

CHUNK = 64 * 1024 * 1024
BLOCK = 4 * 1024 * 1024
USER_AGENT = 'CyTools-MiniMaxH3-Bridge'


class Cancelled(Exception):
    pass


class Installer:
    """One installation at a time; its state is what the Tool's model screen shows."""

    def __init__(self, models_dir, connections=8, verify_hash=True, token_provider=None):
        self.models_dir = Path(models_dir)
        self.connections = max(1, int(connections))
        self.verify_hash = verify_hash
        self.token_provider = token_provider or (lambda: os.environ.get('HF_TOKEN', ''))
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._thread = None
        self.state = {'running': False, 'current': '', 'doneBytes': 0, 'totalBytes': 0,
                      'files': {}, 'error': '', 'finishedAt': None, 'speedBytesPerSecond': 0}

    # ------------------------------------------------------------------ inventory
    def target(self, entry):
        return self.models_dir / entry['folder'] / entry['name']

    def status(self, entry):
        target = self.target(entry)
        partial = target.with_name(target.name + '.partial')
        verified = target.with_name(target.name + '.verified')
        if target.is_file() and target.stat().st_size == entry['size']:
            return {'state': 'installed' if verified.is_file() or not self.verify_hash else 'unverified',
                    'localBytes': entry['size']}
        if partial.is_file():
            return {'state': 'partial', 'localBytes': self._partial_done(target, entry)}
        if target.is_file():
            return {'state': 'corrupt', 'localBytes': target.stat().st_size}
        return {'state': 'absent', 'localBytes': 0}

    def inventory(self):
        rows = []
        for entry in catalog.FILES.values():
            rows.append(dict(entry, **self.status(entry)))
        return rows

    def installed(self, path):
        entry = catalog.FILES.get(path)
        if entry is None:
            return (self.models_dir / path).is_file()
        return self.status(entry)['state'] in ('installed', 'unverified')

    # ------------------------------------------------------------------ control
    @property
    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, paths):
        with self._lock:
            if self.busy:
                raise RuntimeError('An installation is already running.')
            entries = [catalog.FILES[p] for p in paths]
            self._cancel.clear()
            total = sum(e['size'] for e in entries)
            self.state = {'running': True, 'current': '', 'doneBytes': 0, 'totalBytes': total,
                          'files': {e['path']: 'queued' for e in entries}, 'error': '',
                          'finishedAt': None, 'speedBytesPerSecond': 0}
            self._thread = threading.Thread(target=self._run, args=(entries,), daemon=True,
                                            name='h3-model-install')
            self._thread.start()

    def cancel(self):
        self._cancel.set()

    def snapshot(self):
        with self._lock:
            return json.loads(json.dumps(self.state))

    # ------------------------------------------------------------------ work
    def _run(self, entries):
        finished_bytes = 0
        try:
            for entry in entries:
                if self._cancel.is_set():
                    raise Cancelled()
                with self._lock:
                    self.state['current'] = entry['path']
                    self.state['files'][entry['path']] = 'downloading'
                state = self.status(entry)['state']
                if state == 'installed':
                    pass
                elif state == 'unverified':
                    self._verify(entry, self.target(entry), base=finished_bytes)
                else:
                    self._download(entry, base=finished_bytes)
                finished_bytes += entry['size']
                with self._lock:
                    self.state['files'][entry['path']] = 'installed'
                    self.state['doneBytes'] = finished_bytes
        except Cancelled:
            with self._lock:
                self.state['error'] = 'Cancelled. Partial files are kept and resume on the next install.'
        except Exception as exc:  # reported to the Tool, the thread must not die silently
            with self._lock:
                self.state['error'] = f'{type(exc).__name__}: {exc}'
                if self.state['current']:
                    self.state['files'][self.state['current']] = 'failed'
        finally:
            with self._lock:
                self.state['running'] = False
                self.state['finishedAt'] = time.time()

    def _headers(self, extra=None):
        headers = {'User-Agent': USER_AGENT}
        token = self.token_provider()
        if token:
            headers['Authorization'] = 'Bearer ' + token
        headers.update(extra or {})
        return headers

    def _partial_done(self, target, entry):
        parts = self._load_parts(target, entry)
        return sum(done for _, _, done in parts)

    def _parts_file(self, target):
        return target.with_name(target.name + '.parts.json')

    def _load_parts(self, target, entry):
        path = self._parts_file(target)
        try:
            stored = json.loads(path.read_text())
            if stored.get('size') == entry['size'] and stored.get('sha256') == entry['sha256']:
                return [tuple(x) for x in stored['parts']]
        except (OSError, ValueError, KeyError):
            pass
        return [(start, min(start + CHUNK, entry['size']), 0) for start in range(0, entry['size'], CHUNK)]

    def _download(self, entry, base):
        target = self.target(entry)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + '.partial')
        free = _free_bytes(target.parent)
        needed = entry['size'] - (partial.stat().st_size if partial.is_file() else 0)
        if free is not None and free < needed + 512 * 1024 ** 2:
            raise RuntimeError(f'Not enough disk space for {entry["name"]}: '
                               f'{needed / 1024 ** 3:.1f} GiB needed, {free / 1024 ** 3:.1f} GiB free.')
        if not partial.is_file() or partial.stat().st_size != entry['size']:
            with open(partial, 'ab') as handle:
                handle.truncate(entry['size'])
        parts = self._load_parts(target, entry)
        progress = {i: done for i, (_, _, done) in enumerate(parts)}
        parts_lock = threading.Lock()
        started, first_done = time.monotonic(), sum(progress.values())

        def save_parts():
            with parts_lock:
                data = {'size': entry['size'], 'sha256': entry['sha256'],
                        'parts': [(s, e, progress[i]) for i, (s, e, _) in enumerate(parts)]}
            temporary = self._parts_file(target).with_suffix('.tmp')
            temporary.write_text(json.dumps(data))
            temporary.replace(self._parts_file(target))

        def fetch(index):
            start, end, _ = parts[index]
            for attempt in range(6):
                offset = start + progress[index]
                if offset >= end:
                    return
                if self._cancel.is_set():
                    raise Cancelled()
                request = urllib.request.Request(catalog.url(entry), headers=self._headers(
                    {'Range': f'bytes={offset}-{end - 1}'}))
                try:
                    with urllib.request.urlopen(request, timeout=60) as response, open(partial, 'r+b') as handle:
                        if response.status != 206:
                            raise RuntimeError(f'Server ignored the byte range (HTTP {response.status}).')
                        handle.seek(offset)
                        while True:
                            if self._cancel.is_set():
                                raise Cancelled()
                            block = response.read(BLOCK)
                            if not block:
                                break
                            handle.write(block)
                            with parts_lock:
                                progress[index] += len(block)
                    return
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403):
                        raise RuntimeError(f'Hugging Face refused access (HTTP {exc.code}). Check the account '
                                           'and that the model conditions were accepted.') from exc
                    if exc.code == 404:
                        raise RuntimeError(f'{entry["path"]} is not at the pinned revision (HTTP 404).') from exc
                    time.sleep(2 * (attempt + 1))
                except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                    if self._cancel.is_set():
                        raise Cancelled()
                    time.sleep(2 * (attempt + 1))
            raise RuntimeError(f'Download of {entry["path"]} keeps failing; the network may be down.')

        stop_reporting = threading.Event()

        def report():
            while not stop_reporting.wait(1.0):
                with parts_lock:
                    done = sum(progress.values())
                elapsed = max(time.monotonic() - started, 1e-3)
                with self._lock:
                    self.state['doneBytes'] = base + done
                    self.state['speedBytesPerSecond'] = int((done - first_done) / elapsed)
                save_parts()

        reporter = threading.Thread(target=report, daemon=True)
        reporter.start()
        try:
            with ThreadPoolExecutor(self.connections) as pool:
                for future in [pool.submit(fetch, i) for i in range(len(parts))]:
                    future.result()
        finally:
            stop_reporting.set()
            reporter.join()
            save_parts()
        self._verify(entry, partial, base)
        partial.replace(target)
        self._parts_file(target).unlink(missing_ok=True)
        if self.verify_hash:
            target.with_name(target.name + '.verified').write_text(entry['sha256'])

    def _verify(self, entry, path, base):
        if path.stat().st_size != entry['size']:
            raise RuntimeError(f'{entry["path"]}: size mismatch after download.')
        if not self.verify_hash:
            return
        with self._lock:
            self.state['files'][entry['path']] = 'verifying'
        digest = hashlib.sha256()
        with open(path, 'rb') as handle:
            while True:
                if self._cancel.is_set():
                    raise Cancelled()
                block = handle.read(BLOCK * 4)
                if not block:
                    break
                digest.update(block)
        if digest.hexdigest() != entry['sha256']:
            # The ranges are unreliable now; restart this file from zero next time.
            self._parts_file(path if path.suffix != '.partial' else path.with_suffix('')).unlink(missing_ok=True)
            path.unlink(missing_ok=True)
            raise RuntimeError(f'{entry["path"]}: SHA-256 mismatch, the file was removed. Install again.')
        if path.suffix != '.partial':
            path.with_name(path.name + '.verified').write_text(entry['sha256'])

    def remove(self, path):
        entry = catalog.FILES[path]
        target = self.target(entry)
        for candidate in (target, target.with_name(target.name + '.partial'),
                          target.with_name(target.name + '.parts.json'),
                          target.with_name(target.name + '.verified')):
            candidate.unlink(missing_ok=True)


def _free_bytes(folder):
    try:
        stat = os.statvfs(folder)
        return stat.f_bavail * stat.f_frsize
    except (AttributeError, OSError):
        import shutil
        try:
            return shutil.disk_usage(folder).free
        except OSError:
            return None
