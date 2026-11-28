"""Application translations, independent of processing settings and queue state."""
from __future__ import annotations

import json
import os
from pathlib import Path
from .ui_dependency import ensure_cyui

ensure_cyui()
from cyui_modules.locale import (locale, set_locale, available_locales,
                                register_translations, tr as translate, tr_label)

LANGUAGES = dict(available_locales())
DEFAULT_LANGUAGE = "en"
_english = json.loads((Path(__file__).with_name("locales") / "en.json").read_text(encoding="utf-8"))
register_translations('en', {'cyvr.' + key: value for key, value in _english.items()})
register_translations('fr', {'cyvr.' + key: key for key in _english})
for _code in ('en', 'fr'):
    register_translations(_code, {'cyvr.language.' + key: name for key, name in LANGUAGES.items()})


def translation_key(text):
    """Application captions use a namespace; user content stays outside the catalogue."""
    return 'cyvr.' + text if text in _english else text


class Message(str):
    """Keep interpolation values opaque and translate a status when it is drawn."""
    def __new__(cls, template, **values):
        instance = super().__new__(cls, template.format(**values))
        instance.template, instance.values = template, values
        return instance

    def __reduce_ex__(self, protocol):
        return _restore_message, (self.template, self.values)


def _restore_message(template, values):
    return Message(template, **values)


def message(template, **values):
    return Message(template, **values)


def language():
    return locale()


def set_language(code):
    if not set_locale(code): set_locale(DEFAULT_LANGUAGE)
    return locale()


def tr(text, **values):
    if isinstance(text, Message):
        values, text = text.values, text.template
    if not isinstance(text, str):
        return text
    # Widget suffixes are identifiers and must remain byte-for-byte stable.
    visible, separator, identifier = text.partition("##")
    translated = translate(translation_key(visible), visible) if visible in _english else visible
    if values:
        translated = translated.format(**{key: tr(value) if isinstance(value, Message) else value
                                          for key, value in values.items()})
    return translated + (separator + identifier if separator else "")


def label(text):
    """Translate a widget without changing its identity when the language changes."""
    if text.startswith('##'): return text
    visible = text.split('##', 1)[0]
    identity = text.split('###', 1)[1] if '###' in text else text
    return tr_label(translation_key(visible) + '###' + identity, visible)


def load_preferences(state_dir):
    try:
        data = json.loads((Path(state_dir) / "preferences.json").read_text(encoding="utf-8"))
        return set_language(data.get("language", DEFAULT_LANGUAGE))
    except (OSError, ValueError, TypeError, AttributeError):
        return set_language(DEFAULT_LANGUAGE)


def save_preferences(state_dir, code):
    code = code if code in LANGUAGES else DEFAULT_LANGUAGE
    path = Path(state_dir) / "preferences.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict): data = {}
    except (OSError, ValueError):
        data = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    data["language"] = code
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)
