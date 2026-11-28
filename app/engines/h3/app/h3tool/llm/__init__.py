"""Optional LLM rewrite of the prompts written by the rules.

The providers are a real copy of CyTools_AIChat's (itself built on CyAIConnectorLab's
connector library): agent command lines that reuse an account already signed in (Codex,
Claude Code, Antigravity, OpenCode), HTTP endpoints (OpenAI, OpenRouter, any OpenAI
compatible server such as LM Studio or a llama.cpp server, Anthropic, Ollama), and the
connectors of the catalogue that have no adapter yet, listed as not implemented. AIChat's
own local GGUF runner is not included: it would run a model on this machine.

The rules stay the source of truth. The model only rewrites their text into better
prose, and its answer is checked: every section header, every dialogue block <d>...</d>
verbatim, every <Picture N>/<Subject N>/<Audio N> label and every cut timestamp of the
rules text must still be there. When a check fails the model gets one correction round,
then the rules text is kept and the reason is reported.
"""
import re
import threading

from cytools_core import CyToolError

from .. import DATA
from .providers.agentcli import DECLARED_ONLY, IMPLEMENTED, AgentCliProvider, DeclaredProvider
from .providers.base import ChatRequest
from .providers.httpchat import (AnthropicProvider, CustomOpenAIProvider, OllamaProvider, OpenAIProvider,
                                 OpenRouterProvider)
from . import credentials

HTTP_PROVIDERS = (OpenAIProvider, OpenRouterProvider, CustomOpenAIProvider, AnthropicProvider, OllamaProvider)
SECTIONS = ('integrated_multimodal_description', 'overall_soundscape', 'non_diegetic_music', 'subject_definitions',
            'summary', 'retention_analysis', 'detailed_description')

SYSTEM = """You rewrite prompts for MiniMax H3, a video+audio generation model, from a rough scene
blocking made in a 3D editor with placeholder shapes (cubes for walls, capsules for people).

Rules you must follow exactly:
- Output only the rewritten prompt, nothing before or after it, no Markdown fences.
- Keep every section header of the input (for example integrated_multimodal_description:,
  overall_soundscape:, non_diegetic_music:, subject_definitions:, summary:, retention_analysis:,
  detailed_description:) in the same order, and keep lines such as "For the target video, at
  0.00 seconds ..." unchanged.
- Keep every dialogue block <d>[Language] ...</d> character for character, and keep every label
  <Picture N>, <Subject N>, <Video N>, <Audio N>, (S1), [Shot N] and every "At 00:03.500" cut time.
- The placement, screen positions, distances, entrances, exits, directions of movement and the
  camera motion come from the blocking: keep them, in the order of the timeline.
- The shapes are only indications: describe the real things they stand for from their
  descriptions (a cube "stone wall" is a stone wall, possibly weathered or curved), never cubes,
  capsules or placeholders.
- Write fluent, concrete, cinematic English. Add visual detail (materials, light, texture,
  clothing) only where it is consistent with the descriptions; never add characters, dialogue or
  events that the input does not contain.
- Camera motion uses this vocabulary: push in, pull out, zoom in/out, pan left/right, truck
  left/right, tilt up/down, pedestal up/down, arc shot, tracking shot, static shot, with
  "with small/large amplitude" and "at slow/fast speed" when relevant."""


class Registry:
    """Every provider, built once; the application and the jobs share it."""

    def __init__(self, settings=None):
        self.settings = dict(settings or {})
        self.lock = threading.RLock()
        workspace = DATA / 'llm-workspace'
        workspace.mkdir(parents=True, exist_ok=True)
        agent_settings = {'workspace': str(workspace), **self.settings.get('agents', {})}
        self.providers = {}
        for provider_id in IMPLEMENTED:
            try:
                self.providers[provider_id] = AgentCliProvider(provider_id, agent_settings)
            except CyToolError:
                self.providers[provider_id] = DeclaredProvider(provider_id)
        for provider_id in DECLARED_ONLY:
            self.providers[provider_id] = DeclaredProvider(provider_id)
        for factory in HTTP_PROVIDERS:
            instance = factory(self.settings.get(factory.id, {}))
            self.providers[instance.id] = instance

    def get(self, provider_id):
        provider = self.providers.get(str(provider_id))
        if provider is None:
            raise CyToolError('NotFound', 'Unknown LLM provider %s. Known: %s'
                              % (provider_id, ', '.join(sorted(self.providers))))
        return provider

    def descriptors(self):
        return [p.descriptor() for p in self.providers.values()]

    def detect(self, provider_id):
        try:
            return self.get(provider_id).detect()
        except CyToolError as exc:
            return {'id': provider_id, 'available': False, 'status': 'Error', 'detail': exc.message}


_registry = None


def registry(settings=None):
    global _registry
    if settings is None and _registry is None:
        from ..llm_settings import provider_settings
        settings = provider_settings()
    if _registry is None or settings is not None:
        _registry = Registry(settings)
    return _registry


def invariants(text):
    """What a rewrite must preserve from the rules text."""
    return {
        'sections': [s for s in SECTIONS if re.search(r'(^|\n)' + s + r':', text)],
        'dialogue': re.findall(r'<d>.*?</d>', text, flags=re.S),
        'labels': sorted(set(re.findall(r'<(?:Picture|Subject|Video|Audio) \d+>|\(S\d+\)|\[Shot \d+\]', text))),
        'cuts': re.findall(r'At \d\d:\d\d\.\d{3}', text),
        'anchors': [line for line in text.splitlines()
                    if line.startswith(('For the target video,', 'How the reference pictures align'))],
    }


def check(rules_text, candidate):
    wanted = invariants(rules_text)
    problems = []
    candidate = candidate.strip()
    if not candidate:
        return ['empty answer']
    order = [candidate.find(s + ':') for s in wanted['sections']]
    missing = [s for s, at in zip(wanted['sections'], order) if at < 0]
    problems += [f'section "{s}:" is missing' for s in missing]
    present = [at for at in order if at >= 0]
    if present != sorted(present):
        problems.append('sections are not in the original order')
    problems += [f'dialogue changed or missing: {d}' for d in wanted['dialogue'] if d not in candidate]
    problems += [f'label {l} is missing' for l in wanted['labels'] if l not in candidate]
    problems += [f'cut time "{c}" is missing' for c in wanted['cuts'] if c not in candidate]
    problems += [f'line changed: {a[:60]}...' for a in wanted['anchors'] if a not in candidate]
    for word in ('capsule', 'placeholder', 'cube '):
        if word in candidate.lower() and word not in rules_text.lower():
            problems.append(f'mentions a "{word.strip()}"')
    return problems


def _strip(text):
    text = text.strip()
    fenced = re.fullmatch(r'```[a-zA-Z]*\n(.*)\n```', text, flags=re.S)
    return fenced.group(1).strip() if fenced else text


def rewrite(rules_text, context, provider_id, model='', transport='', cancellation=None, settings=None,
            instructions=''):
    """Return {'text', 'accepted', 'problems', 'provider', 'model'}; never raises on a bad answer."""
    provider = registry().get(provider_id)
    brief = ('Blocking data (JSON, for reference):\n' + context + '\n\n' if context else '')
    if instructions:
        brief += 'Extra direction from the user: ' + instructions.strip() + '\n\n'
    prompt = brief + 'Rewrite this prompt:\n\n' + rules_text
    attempts, answer, problems = [], '', []
    for attempt in range(2):
        request = ChatRequest(prompt=prompt, system_prompt=SYSTEM, model=model, transport=transport,
                              settings=settings or {}, cancellation=cancellation)
        result = provider.chat(request, lambda channel, text: None)
        answer = _strip(result.get('text', ''))
        problems = check(rules_text, answer)
        attempts.append({'problems': problems, 'model': result.get('model', model)})
        if not problems:
            return {'text': answer, 'accepted': True, 'problems': [], 'provider': provider_id,
                    'model': result.get('model') or model, 'attempts': len(attempts)}
        prompt = (brief + 'Your previous rewrite broke these rules: ' + '; '.join(problems) +
                  '\nRewrite this prompt again, fixing them:\n\n' + rules_text)
    return {'text': rules_text, 'accepted': False, 'problems': problems, 'provider': provider_id,
            'model': model, 'attempts': len(attempts), 'rejected': answer}


__all__ = ['Registry', 'registry', 'rewrite', 'check', 'invariants', 'credentials']
