"""Where the Tool finds its GPU bridge, and where the bridge token is kept.

A connection is a public URL (Cloudflare/ngrok tunnel of a Colab session, or any HTTPS
bridge) plus a random token. The URL and a display name live in
data/settings/connections.json; the token goes to the operating system's credential
store (Windows Credential Manager through `keyring`) and never to a job, a log, argv or
a configuration file. If no credential store exists (a bare Linux box), the token falls
back to data/settings/secrets.json with owner-only permissions, and the UI says so.
"""
import base64
import json
import os
import re
import time
from urllib.parse import urlparse

from . import SETTINGS

SERVICE = 'CyTools_VideoStudio.MiniMaxH3'
CONNECTIONS = SETTINGS / 'connections.json'
FALLBACK = SETTINGS / 'secrets.json'
NAME = re.compile(r'^[A-Za-z0-9 _.-]{1,64}$')


class ConnectionError_(ValueError):
    pass


def parse(text):
    """Accept the `cyh3:` string printed by the notebook, or 'URL TOKEN'."""
    # Pipes and clipboards may add a BOM or quotes around the copied line.
    text = (text or '').replace('\ufeff', '').strip().strip('"\'').strip()
    if text.startswith('cyh3:'):
        payload = text[5:]
        payload += '=' * (-len(payload) % 4)
        try:
            data = json.loads(base64.urlsafe_b64decode(payload.encode()).decode())
        except (ValueError, UnicodeError):
            raise ConnectionError_('This connection string is damaged. Copy it again from the notebook.') from None
        url, token = data.get('url', ''), data.get('token', '')
    else:
        parts = text.split()
        if len(parts) != 2:
            raise ConnectionError_('Paste the cyh3:... line printed by the Colab notebook.')
        url, token = parts
    check_url(url)
    if len(token) < 16:
        raise ConnectionError_('The token in this connection string is too short.')
    return url.rstrip('/'), token


def check_url(url):
    parsed = urlparse(url)
    local = parsed.hostname in ('127.0.0.1', 'localhost', '::1')
    if parsed.scheme not in ('https', 'http') or not parsed.hostname or (parsed.scheme == 'http' and not local):
        raise ConnectionError_('The bridge must be reached over HTTPS (http is accepted only on this machine).')
    return url


def _read():
    try:
        data = json.loads(CONNECTIONS.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(data):
    CONNECTIONS.parent.mkdir(parents=True, exist_ok=True)
    temporary = CONNECTIONS.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(CONNECTIONS)


def _keyring():
    if os.environ.get('CYTOOLS_H3_SECRET_STORE') == 'file':
        return None
    try:
        import keyring
        backend = keyring.get_keyring()
        if 'fail' in type(backend).__module__.lower() or 'null' in type(backend).__name__.lower():
            return None
        return keyring
    except Exception:
        return None


def secret_store():
    return 'os' if _keyring() else 'file'


def _set_token(name, token):
    store = _keyring()
    if store:
        store.set_password(SERVICE, name, token)
        return
    data = {}
    try:
        data = json.loads(FALLBACK.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        pass
    data[name] = token
    FALLBACK.parent.mkdir(parents=True, exist_ok=True)
    FALLBACK.write_text(json.dumps(data), encoding='utf-8')
    try:
        os.chmod(FALLBACK, 0o600)
    except OSError:
        pass


def token(name):
    store = _keyring()
    if store:
        value = store.get_password(SERVICE, name)
        if value:
            return value
    try:
        return json.loads(FALLBACK.read_text(encoding='utf-8')).get(name, '')
    except (OSError, ValueError):
        return ''


def save(name, url, secret, kind='colab', make_default=True):
    if not NAME.match(name or ''):
        raise ConnectionError_('Connection names use letters, digits, spaces, dots, dashes or underscores.')
    check_url(url)
    data = _read()
    connections = data.setdefault('connections', {})
    connections[name] = {'url': url.rstrip('/'), 'kind': kind, 'savedAt': time.strftime('%Y-%m-%dT%H:%M:%S')}
    if make_default or not data.get('default'):
        data['default'] = name
    _set_token(name, secret)
    _write(data)
    return connections[name]


def remove(name):
    data = _read()
    data.get('connections', {}).pop(name, None)
    if data.get('default') == name:
        data['default'] = next(iter(data.get('connections', {})), '')
    _write(data)
    store = _keyring()
    if store:
        try:
            store.delete_password(SERVICE, name)
        except Exception:
            pass


def names():
    return list(_read().get('connections', {}))


def default_name():
    return _read().get('default', '')


def set_default(name):
    data = _read()
    if name not in data.get('connections', {}):
        raise ConnectionError_(f'Unknown connection {name!r}.')
    data['default'] = name
    _write(data)


def resolve(name=''):
    """(name, url, token) of the named connection, or of the default one."""
    data = _read()
    name = name or data.get('default', '')
    entry = data.get('connections', {}).get(name)
    if not entry:
        raise ConnectionError_('No GPU bridge is configured. Start the Colab notebook and paste its '
                               'connection string in the "Colab / GPU" tab (or run `tool.py connect`).')
    secret = token(name)
    if not secret:
        raise ConnectionError_(f'The token of connection {name!r} is missing from the credential store. Paste the '
                               'connection string again.')
    return name, entry['url'], secret


def describe():
    data = _read()
    return {'default': data.get('default', ''), 'secretStore': secret_store(),
            'connections': [{'name': k, **v} for k, v in data.get('connections', {}).items()]}
