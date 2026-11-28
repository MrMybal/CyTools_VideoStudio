"""The LLM chosen for prompt rewriting: provider, model, transport, base URL, extra direction.

API keys are not here: they live in h3tool.llm.credentials (DPAPI-sealed on Windows).
"""
import json

from . import SETTINGS

PATH = SETTINGS / 'llm.json'
DEFAULTS = {'provider': '', 'model': '', 'transport': '', 'instructions': '', 'base_urls': {}}


def load():
    try:
        value = json.loads(PATH.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        value = {}
    return {**DEFAULTS, **(value if isinstance(value, dict) else {})}


def save(value):
    clean = {k: value.get(k, DEFAULTS[k]) for k in DEFAULTS}
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding='utf-8')
    return clean


def provider_settings():
    """Per-provider settings handed to the registry (base URLs of HTTP endpoints)."""
    value = load()
    return {provider: {'base_url': url} for provider, url in (value.get('base_urls') or {}).items() if url}
