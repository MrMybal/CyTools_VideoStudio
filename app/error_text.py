"""Display translation of runtime error messages. UI only: errors stay in English everywhere else.

English is the base language. locales/errors.json maps each English message to its French
version. A message may be a template: in the English key each {} stands for a runtime value
(a path, a number, a quoted name), and the French text refers to them as {0}, {1}... so the
order can change. Literal braces are written {{ and }}. Unknown messages are shown unchanged.
"""
import functools
import re
from pathlib import Path

import ui_common

LOCALE = Path(__file__).resolve().parent / 'locales/errors.json'
_exact = {}
_patterns = []
_loaded = False


def _unescape(text):
    return text.replace('{{', '{').replace('}}', '}')


def _load():
    global _loaded
    _loaded = True
    data = ui_common.read(LOCALE, {})
    if not isinstance(data, dict):
        return
    for english, entry in data.items():
        french = entry.get('fr') if isinstance(entry, dict) else None
        if not isinstance(french, str) or not french:
            continue
        if '{}' not in english:
            _exact[_unescape(english)] = _unescape(french)
            continue
        # Read left to right so '${{{}}}' is '${' + value + '}', not an ambiguous run of braces.
        literal, current = [], ''
        for token in re.split(r'(\{\{|\}\}|\{\})', english):
            if token == '{}':
                literal.append(current)
                current = ''
            else:
                current += {'{{': '{', '}}': '}'}.get(token, token)
        literal.append(current)
        letters = sum(ch.isalpha() for ch in ''.join(literal))
        if letters < 4:
            continue  # '{}: {}' and similar would match almost anything
        regex = re.compile('^' + '(.+?)'.join(re.escape(part) for part in literal) + '$', re.S)
        _patterns.append((regex, french, letters))
    _patterns.sort(key=lambda row: -row[2])


@functools.lru_cache(maxsize=1024)
def _translate(text, language):
    if language == 'en' or not text:
        return text
    if not _loaded:
        _load()
    stripped = text.strip()
    if stripped in _exact:
        return _exact[stripped]
    entry = ui_common.catalog.get(stripped)
    if isinstance(entry, dict) and entry.get(language):
        return entry[language]
    for regex, french, _ in _patterns:
        match = regex.match(stripped)
        if match:
            # Only nested sentences are translated: names, paths, states and identifiers stay as raised.
            values = [_translate(value, language) if ' ' in value.strip() else value for value in match.groups()]
            try:
                return french.format(*values)
            except (IndexError, KeyError, ValueError):
                return text
    # 'Context: message' (a field title, an operation, an error code) before a known message.
    head, separator, tail = stripped.partition(': ')
    if separator and tail and len(head) <= 80:
        translated = _translate(tail, language)
        if translated != tail:
            return f'{ui_common.tr(head)} : {translated}' if language == 'fr' else f'{head}: {translated}'
    first, newline, rest = stripped.partition('\n')
    if newline:
        translated = _translate(first, language)
        if translated != first:
            return translated + newline + rest
    return text


def translate(error):
    """The message of an exception or error text in the interface language."""
    text = error if isinstance(error, str) else str(error)
    return _translate(text, ui_common.preferences.values.get('language', 'en'))
