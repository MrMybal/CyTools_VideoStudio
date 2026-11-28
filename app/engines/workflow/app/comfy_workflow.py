"""ComfyUI workflow analysis and conversion. Pure logic: no network, no ImGui, no runtime.

Supports the graph format saved by the ComfyUI frontend ("UI format": nodes/links/groups)
and the prompt format used by the /prompt HTTP API ("API format"). The analysis lists the
node packs, model files and exposable inputs a workflow needs; the conversion turns a UI
graph into an API prompt using the node definitions (/object_info) of a reachable server.
"""
import copy
import json
import re
from pathlib import Path

MODEL_SUFFIXES = ('.safetensors', '.ckpt', '.pt', '.pth', '.bin', '.gguf', '.sft', '.onnx', '.pkl', '.msgpack')
CONTROL_VALUES = {'fixed', 'increment', 'decrement', 'randomize'}
UE_NODES = {'Anything Everywhere', 'Anything Everywhere3', 'Anything Everywhere?', 'Prompts Everywhere', 'Seed Everywhere'}
VIRTUAL_NODES = {'Reroute', 'PrimitiveNode', 'Note', 'MarkdownNote', 'Label (rgthree)', 'Bookmark (rgthree)',
                 'Fast Groups Bypasser (rgthree)', 'Fast Groups Muter (rgthree)', 'Fast Actions Button (rgthree)',
                 'Fast Bypasser (rgthree)', 'Fast Muter (rgthree)', 'SetNode', 'GetNode'} | UE_NODES
PRIMITIVE_NODES = {'PrimitiveNode', 'PrimitiveStringMultiline', 'PrimitiveString', 'PrimitiveInt', 'PrimitiveFloat',
                   'PrimitiveBoolean', 'easy string', 'easy int', 'easy float', 'easy boolean', 'Int Literal', 'String Literal',
                   'Float Literal', 'Text Multiline'}
FILE_INPUTS = {'LoadImage': ('image', 'Image'), 'LoadImageMask': ('image', 'Image'), 'LoadImageOutput': ('image', 'Image'),
               'LoadVideo': ('file', 'Video'), 'VHS_LoadVideo': ('video', 'Video'), 'LoadAudio': ('audio', 'Audio'),
               'VHS_LoadAudio': ('audio_file', 'Audio'), 'Load3D': ('model_file', 'File')}
INPUT_CATEGORIES = {'ckpt_name': 'checkpoints', 'unet_name': 'diffusion_models', 'vae_name': 'vae', 'clip_name': 'text_encoders',
                    'clip_name1': 'text_encoders', 'clip_name2': 'text_encoders', 'clip_name3': 'text_encoders', 'clip_name4': 'text_encoders',
                    'lora_name': 'loras', 'lora': 'loras', 'control_net_name': 'controlnet', 'model_name': 'upscale_models',
                    'upscale_model': 'upscale_models', 'style_model_name': 'style_models', 'gligen_name': 'gligen',
                    'hypernetwork_name': 'hypernetworks', 'photomaker_model_name': 'photomaker', 'audio_encoder_name': 'audio_encoders',
                    'clip_vision_name': 'clip_vision', 'embedding_name': 'embeddings', 'text_encoder_name': 'text_encoders'}
CLASS_CATEGORIES = {'CLIPVisionLoader': 'clip_vision', 'UpscaleModelLoader': 'upscale_models', 'ControlNetLoader': 'controlnet',
                    'VAELoader': 'vae', 'CheckpointLoaderSimple': 'checkpoints', 'UNETLoader': 'diffusion_models',
                    'UnetLoaderGGUF': 'diffusion_models', 'CLIPLoaderGGUF': 'text_encoders', 'DualCLIPLoaderGGUF': 'text_encoders',
                    'LoraLoader': 'loras', 'LoraLoaderModelOnly': 'loras', 'DualCLIPLoader': 'text_encoders', 'CLIPLoader': 'text_encoders',
                    'TripleCLIPLoader': 'text_encoders', 'QuadrupleCLIPLoader': 'text_encoders', 'StyleModelLoader': 'style_models'}
PRIMARY_INPUTS = {'seed', 'noise_seed', 'steps', 'cfg', 'denoise', 'sampler_name', 'scheduler', 'width', 'height', 'length',
                  'batch_size', 'text', 'value', 'frame_rate', 'guidance', 'shift', 'num_frames', 'fps', 'strength'}
SEED_INPUTS = {'seed', 'noise_seed', 'rand_seed'}


def load(path):
    """Read a workflow file and return {'format': 'ui'|'api', 'graph': dict}."""
    with open(path, encoding='utf-8-sig') as source: document = json.load(source)
    return {'format': detect_format(document), 'graph': document}


def detect_format(document):
    if not isinstance(document, dict) or not document: raise ValueError('Workflow must be a non-empty JSON object')
    if isinstance(document.get('nodes'), list) and 'links' in document: return 'ui'
    values = [v for k, v in document.items() if not k.startswith('_') and k not in ('extra_data', 'client_id', 'prompt')]
    if 'prompt' in document and isinstance(document['prompt'], dict): return 'api'
    if values and all(isinstance(v, dict) and 'class_type' in v for v in values): return 'api'
    raise ValueError('Unrecognised workflow: expected a ComfyUI graph (nodes/links) or an API prompt (class_type entries)')


def api_prompt(document):
    prompt = document['prompt'] if 'prompt' in document and isinstance(document['prompt'], dict) else document
    return {str(k): v for k, v in prompt.items() if isinstance(v, dict) and 'class_type' in v}


def slug(name):
    value = re.sub(r'[^A-Za-z0-9]+', '_', str(name)).strip('_').lower()
    return (value or 'workflow')[:48]


def is_model_reference(value):
    return isinstance(value, str) and 0 < len(value) < 512 and value.lower().endswith(MODEL_SUFFIXES) and '\n' not in value


def string_values(value):
    if isinstance(value, str): yield value
    elif isinstance(value, dict):
        for item in value.values(): yield from string_values(item)
    elif isinstance(value, list):
        for item in value: yield from string_values(item)


def widget_names(node, definition):
    """Names of the widget-backed inputs of a UI node, in widgets_values order.

    The server definition is authoritative. Graph entries only list the widgets a given
    frontend version serialised (older versions: converted widgets only), so they are
    used alone when no definition is available, and flagged when their count cannot
    account for the stored values."""
    if definition:
        names = []
        for group in ('required', 'optional'):
            for name, spec in (definition.get('input', {}).get(group) or {}).items():
                if is_widget_spec(spec): names.append(name)
        return names, 'definition'
    names = [entry['widget']['name'] for entry in node.get('inputs', []) if isinstance(entry.get('widget'), dict) and entry['widget'].get('name')]
    if names: return names, 'graph'
    return [], 'unknown'


SENTINEL_EXTRAS = CONTROL_VALUES | {'image', 'video', 'audio', 'upload', '', None}


def is_widget_spec(spec):
    if not isinstance(spec, (list, tuple)) or not spec: return False
    kind = spec[0]
    if isinstance(kind, list): return True
    if isinstance(kind, str): return kind in ('INT', 'FLOAT', 'STRING', 'BOOLEAN', 'COMBO') or kind.endswith('UPLOAD')
    return False


def widget_map(node, definition):
    """Map widget names to values for a UI node; returns (values, extra, source)."""
    raw = node.get('widgets_values')
    if isinstance(raw, dict): return dict(raw), [], 'dict'
    if not isinstance(raw, list): return {}, [], 'none'
    if node.get('type') == 'Power Lora Loader (rgthree)':
        loras = [v for v in raw if isinstance(v, dict) and 'lora' in v]
        return {f'lora_{i+1}': v for i, v in enumerate(loras)}, [], 'rgthree'
    names, source = widget_names(node, definition)
    values, extra, index = {}, [], 0
    inputs = {e['name']: e for e in node.get('inputs', []) if isinstance(e, dict)}
    for name in names:
        if index >= len(raw): break
        spec = None
        for group in ('required', 'optional'):
            spec = (definition or {}).get('input', {}).get(group, {}).get(name) if definition else None
            if spec: break
        control = bool(spec and len(spec) > 1 and isinstance(spec[1], dict) and spec[1].get('control_after_generate')) or name in SEED_INPUTS
        values[name] = raw[index]; index += 1
        if control and index < len(raw) and isinstance(raw[index], str) and raw[index] in CONTROL_VALUES: index += 1
        kind = inputs.get(name, {}).get('type', '')
        if kind and isinstance(kind, str) and kind.endswith('UPLOAD'): values.pop(name, None)
    if index < len(raw): extra = [v for v in raw[index:] if not (isinstance(v, (str, type(None))) and v in SENTINEL_EXTRAS)]
    if source == 'graph' and len(raw) > len(names) + sum(1 for n in names if n in SEED_INPUTS) + 1: extra = extra or raw[len(names):]
    return values, extra, source


def node_pack_of(node):
    props = node.get('properties') or {}
    cnr, aux, ver = props.get('cnr_id'), props.get('aux_id'), props.get('ver')
    if cnr == 'comfy-core' or (not cnr and not aux): return None
    if cnr: return {'id': str(cnr), 'source': 'cnr', 'version': str(ver or ''), 'url': ''}
    return {'id': str(aux).split('/')[-1].lower(), 'source': 'git', 'version': str(ver or ''), 'url': 'https://github.com/' + str(aux).strip('/')}


def analyze(document, *, object_info=None, class_index=None, model_index=None):
    """Describe node packs, models, inputs and outputs of a workflow without executing it."""
    fmt = detect_format(document)
    object_info = object_info or {}
    analysis = {'format': fmt, 'nodes': 0, 'classes': {}, 'nodePacks': [], 'models': [], 'inputs': [], 'outputs': [], 'issues': [],
                'bypassed': 0, 'muted': 0, 'widgetSource': {}}
    packs, models = {}, {}
    if fmt == 'ui':
        graph = document
        if graph.get('definitions', {}).get('subgraphs'): analysis['issues'].append('Subgraphs are not supported yet; expand them in ComfyUI before importing.')
        for node in graph.get('nodes', []):
            kind = node.get('type', ''); mode = node.get('mode', 0)
            analysis['nodes'] += 1; analysis['classes'][kind] = analysis['classes'].get(kind, 0) + 1
            if mode == 4: analysis['bypassed'] += 1
            if mode == 2: analysis['muted'] += 1
            pack = node_pack_of(node)
            if pack:
                entry = packs.setdefault(pack['id'], {**pack, 'classes': []})
                if kind not in entry['classes']: entry['classes'].append(kind)
                if not entry['version'] and pack['version']: entry['version'] = pack['version']
            elif kind not in object_info and kind not in VIRTUAL_NODES and class_index and kind in class_index and class_index[kind].get('id') not in ('comfyui', 'comfy-core'):
                ref = class_index[kind]
                entry = packs.setdefault(ref['id'], {'id': ref['id'], 'source': ref.get('source', 'git'), 'version': '', 'url': ref.get('url', ''), 'classes': []})
                if kind not in entry['classes']: entry['classes'].append(kind)
            definition = object_info.get(kind)
            values, extra, source = widget_map(node, definition)
            analysis['widgetSource'][source] = analysis['widgetSource'].get(source, 0) + 1
            if extra and kind not in VIRTUAL_NODES:
                analysis['issues'].append(f'Node {node.get("id")} ({kind}): {len(extra)} widget value(s) could not be named; connect a server with this node installed to import precisely.')
            title = node.get('title') or kind
            for name, value in values.items():
                for text in string_values(value):
                    if is_model_reference(text): register_model(models, text, node, name, kind, model_index)
            for item in (node.get('properties') or {}).get('models') or []:
                if isinstance(item, dict) and item.get('name'):
                    register_model(models, item['name'], node, '', kind, model_index, url=item.get('url', ''), directory=item.get('directory', ''))
            if mode in (2, 4): continue
            linked = {e['name'] for e in node.get('inputs', []) if isinstance(e, dict) and e.get('link') is not None}
            for name, value in values.items():
                if name in linked or kind in VIRTUAL_NODES and kind != 'PrimitiveNode': continue
                analysis['inputs'].append(describe_input(node.get('id'), kind, title, name, value, definition))
            if kind == 'PrimitiveNode' and values:
                pass
            if definition and definition.get('output_node'): analysis['outputs'].append({'node': str(node.get('id')), 'nodeType': kind, 'title': title})
            elif not definition and kind in ('SaveImage', 'PreviewImage', 'VHS_VideoCombine', 'SaveAnimatedWEBP', 'SaveAudio', 'SaveVideo', 'SaveWEBM', 'SaveAnimatedPNG', 'SaveGLB'):
                analysis['outputs'].append({'node': str(node.get('id')), 'nodeType': kind, 'title': title})
    else:
        prompt = api_prompt(document)
        for node_id, node in prompt.items():
            kind = node.get('class_type', '')
            analysis['nodes'] += 1; analysis['classes'][kind] = analysis['classes'].get(kind, 0) + 1
            if kind not in object_info and class_index and kind in class_index:
                ref = class_index[kind]
                entry = packs.setdefault(ref['id'], {'id': ref['id'], 'source': ref.get('source', 'git'), 'version': '', 'url': ref.get('url', ''), 'classes': []})
                if kind not in entry['classes']: entry['classes'].append(kind)
            definition = object_info.get(kind)
            title = (node.get('_meta') or {}).get('title') or kind
            for name, value in (node.get('inputs') or {}).items():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[1], int) and isinstance(value[0], (str, int)): continue
                for text in string_values(value):
                    if is_model_reference(text): register_model(models, text, {'id': node_id, 'title': title}, name, kind, model_index)
                analysis['inputs'].append(describe_input(node_id, kind, title, name, value, definition))
            if (definition and definition.get('output_node')) or kind in ('SaveImage', 'PreviewImage', 'VHS_VideoCombine', 'SaveAudio', 'SaveVideo'):
                analysis['outputs'].append({'node': str(node_id), 'nodeType': kind, 'title': title})
    active = {n.get('type') for n in graph.get('nodes', []) if n.get('mode', 0) not in (2, 4)} if fmt == 'ui' else set(analysis['classes'])
    analysis['activeClasses'] = sorted(active)
    for kind in analysis['classes']:
        if object_info and kind not in object_info and kind not in VIRTUAL_NODES and kind in active:
            owner = next((p['id'] for p in packs.values() if kind in p['classes']), None)
            analysis['issues'].append(f'Node class "{kind}" is not available on the server' + (f' (pack {owner})' if owner else ' (unknown pack)'))
    analysis['nodePacks'] = sorted(packs.values(), key=lambda p: p['id'])
    analysis['models'] = sorted(models.values(), key=lambda m: m['name'].lower())
    if not analysis['outputs']: analysis['issues'].append('No output node (SaveImage, VHS_VideoCombine...) was found; nothing would be produced.')
    return analysis


def register_model(models, name, node, input_name, kind, model_index, url='', directory=''):
    key = name.replace('\\', '/')
    entry = models.setdefault(key, {'name': key, 'category': '', 'url': '', 'sha256': '', 'sizeBytes': None, 'nodes': []})
    ref = {'node': str(node.get('id')), 'input': input_name, 'nodeType': kind}
    if ref not in entry['nodes']: entry['nodes'].append(ref)
    base_kind = kind[:-len('MultiGPU')] if kind.endswith('MultiGPU') else kind
    category = directory or CLASS_CATEGORIES.get(base_kind, '')
    if not category and 'VFI' in kind: category = 'frame_interpolation'
    if not category and 'LLM' in kind: category = 'LLM'
    if not category: category = INPUT_CATEGORIES.get(input_name, '')
    if not category and 'lora' in (input_name or '').lower(): category = 'loras'
    if not category and 'unet' in kind.lower(): category = 'diffusion_models'
    if not category and 'clip' in (input_name or '').lower(): category = 'text_encoders'
    if category and not entry['category']: entry['category'] = category
    if url and not entry['url']: entry['url'] = url
    if model_index:
        hit = model_index.get(Path(key).name.lower())
        if hit:
            entry.setdefault('catalog', hit)
            if not entry['url']: entry['url'] = hit.get('url', '')
            if not entry['category'] and hit.get('save_path'): entry['category'] = hit['save_path'].split('/')[0]


def describe_input(node_id, kind, title, name, value, definition):
    spec = None
    for group in ('required', 'optional'):
        spec = ((definition or {}).get('input', {}).get(group) or {}).get(name)
        if spec: break
    schema, ui_kind = schema_for(name, value, spec, kind)
    key = f'n{node_id}_{re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "value"}'
    primary = name in PRIMARY_INPUTS or kind in FILE_INPUTS and FILE_INPUTS[kind][0] == name or kind in PRIMITIVE_NODES or kind == 'CLIPTextEncode'
    if is_model_reference(value): primary = False
    entry = {'key': key, 'node': str(node_id), 'nodeType': kind, 'title': f'{title} / {name}', 'input': name, 'kind': ui_kind,
             'default': value, 'schema': schema, 'primary': bool(primary), 'seed': name in SEED_INPUTS}
    if kind in FILE_INPUTS and FILE_INPUTS[kind][0] == name: entry['kind'] = FILE_INPUTS[kind][1]; entry['file'] = True
    return entry


def schema_for(name, value, spec, kind):
    options = spec[1] if spec and len(spec) > 1 and isinstance(spec[1], dict) else {}
    head = spec[0] if spec else None
    if head == 'COMBO' and isinstance(options.get('options'), list): head = list(options['options'])
    if isinstance(head, list) and head and not is_model_reference(value):
        choices = [c for c in head if isinstance(c, (str, int, float, bool))]
        if value in choices or not choices: pass
        else: choices = [value] + choices
        return {'enum': choices, 'default': value, 'x-cy-kind': 'Enum'}, 'Enum'
    if isinstance(head, list): head = 'COMBO'
    if head == 'BOOLEAN' or isinstance(value, bool): return {'type': 'boolean', 'default': bool(value), 'x-cy-kind': 'Boolean'}, 'Boolean'
    if head == 'INT' or (isinstance(value, int) and head not in ('FLOAT', 'STRING')):
        schema = {'type': 'integer', 'default': int(value) if isinstance(value, (int, float)) else 0, 'x-cy-kind': 'Seed' if name in SEED_INPUTS else 'Integer'}
        if isinstance(options.get('min'), (int, float)): schema['minimum'] = int(options['min'])
        if isinstance(options.get('max'), (int, float)) and options['max'] < 2**53: schema['maximum'] = int(options['max'])
        return schema, schema['x-cy-kind']
    if head == 'FLOAT' or isinstance(value, float):
        schema = {'type': 'number', 'default': float(value) if isinstance(value, (int, float)) else 0.0, 'x-cy-kind': 'Float'}
        if isinstance(options.get('min'), (int, float)): schema['minimum'] = float(options['min'])
        if isinstance(options.get('max'), (int, float)) and abs(options['max']) < 1e300: schema['maximum'] = float(options['max'])
        if isinstance(options.get('step'), (int, float)) and options['step'] > 0: schema['x-cy-ui'] = {'step': float(options['step'])}
        return schema, 'Float'
    if isinstance(value, (dict, list)):
        return {'type': 'object' if isinstance(value, dict) else 'array', 'default': value, 'x-cy-kind': 'Object' if isinstance(value, dict) else 'Array'}, 'Object'
    multiline = bool(options.get('multiline')) or kind in ('CLIPTextEncode', 'PrimitiveStringMultiline') or (isinstance(value, str) and ('\n' in value or len(value) > 80))
    return {'type': 'string', 'default': value if isinstance(value, str) else '' if value is None else str(value),
            'x-cy-kind': 'MultilineString' if multiline else 'String'}, 'MultilineString' if multiline else 'String'


def input_schema(analysis, *, advanced_hidden=False):
    """JSON Schema exposing every widget of the workflow; primary inputs first, others advanced."""
    properties, order = {}, []
    for entry in sorted(analysis['inputs'], key=lambda e: (not e['primary'], e['node'].zfill(6), e['input'])):
        schema = copy.deepcopy(entry['schema'])
        schema['title'] = entry['title']; schema['description'] = f'{entry["nodeType"]} node {entry["node"]}, input "{entry["input"]}"'
        if entry.get('file'):
            schema = {'type': 'string', 'x-cy-kind': entry['kind'], 'title': entry['title'], 'description': schema['description'] + '. Local file path; imported into the job and uploaded to the ComfyUI server.'}
            if entry['default']: schema['default'] = entry['default']
        if not entry['primary']: schema.setdefault('x-cy-ui', {})['advanced'] = True
        properties[entry['key']] = schema; order.append(entry['key'])
    return {'type': 'object', 'properties': properties, 'required': [], 'additionalProperties': False}


def output_schema():
    return {'type': 'object', 'properties': {
        'promptId': {'type': 'string'}, 'files': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'path': {'type': 'string'}, 'node': {'type': 'string'}, 'nodeType': {'type': 'string'}, 'kind': {'type': 'string'},
            'filename': {'type': 'string'}}, 'required': ['path', 'node', 'kind'], 'additionalProperties': True}},
        'seconds': {'type': 'number'}, 'server': {'type': 'string'}, 'seeds': {'type': 'object', 'additionalProperties': True},
        'nodesExecuted': {'type': 'integer'}, 'width': {'type': 'integer'}, 'height': {'type': 'integer'}},
        'required': ['promptId', 'files', 'seconds', 'server'], 'additionalProperties': True}


class Converter:
    """UI graph -> API prompt. Requires /object_info for widget names of older graphs and bypass typing."""
    def __init__(self, graph, object_info):
        self.graph, self.info = graph, object_info or {}
        self.nodes = {str(n['id']): n for n in graph.get('nodes', []) if isinstance(n, dict) and 'id' in n}
        self.links = {}
        for link in graph.get('links', []):
            if isinstance(link, dict): link = [link.get('id'), link.get('origin_id'), link.get('origin_slot'), link.get('target_id'), link.get('target_slot'), link.get('type')]
            if isinstance(link, (list, tuple)) and len(link) >= 5: self.links[link[0]] = link
        self.issues = []

    def resolve(self, node_id, slot, depth=0):
        """Return ('link', node_id, slot) | ('value', v) | None through reroutes, bypasses and primitives."""
        node = self.nodes.get(str(node_id))
        if node is None or depth > 64: return None
        kind, mode = node.get('type'), node.get('mode', 0)
        if mode == 2: return None
        if kind == 'PrimitiveNode':
            values = node.get('widgets_values') or []
            return ('value', values[0]) if values else None
        if kind in ('Reroute', 'SetNode'):
            entry = (node.get('inputs') or [{}])[0]
            return self.follow(entry.get('link'), depth)
        if kind == 'GetNode':
            # KJNodes Get/Set are frontend-only named wires: resolve the matching SetNode input.
            name = (node.get('widgets_values') or [None])[0]
            for other in self.nodes.values():
                if other.get('type') == 'SetNode' and (other.get('widgets_values') or [None])[0] == name:
                    return self.resolve(other['id'], 0, depth + 1)
            self.issues.append(f'GetNode {node_id}: no SetNode named "{name}"'); return None
        if mode == 4:
            outputs = node.get('outputs') or []
            wanted = outputs[slot].get('type') if slot < len(outputs) else None
            candidates = [e for e in node.get('inputs') or [] if e.get('link') is not None and (e.get('type') == wanted or wanted in ('*', None) or e.get('type') == '*')]
            if not candidates: candidates = [e for e in node.get('inputs') or [] if e.get('link') is not None]
            if not candidates: return None
            return self.follow(candidates[0]['link'], depth)
        if kind in VIRTUAL_NODES: return None
        return ('link', str(node_id), slot)

    def follow(self, link_id, depth):
        link = self.links.get(link_id)
        if not link: return None
        return self.resolve(link[1], link[2], depth + 1)

    def broadcasts(self):
        """cg-use-everywhere sources: (type, name hint) -> resolved link, matched to unconnected inputs."""
        sources = []
        for node in self.nodes.values():
            kind = node.get('type')
            if kind not in UE_NODES or node.get('mode', 0) in (2, 4): continue
            if kind == 'Seed Everywhere':
                values = node.get('widgets_values') or []
                if values: sources.append(('INT', 'seed', ('value', values[0])))
                continue
            for entry in node.get('inputs') or []:
                if entry.get('link') is None: continue
                target = self.follow(entry['link'], 0)
                if target is None: continue
                link = self.links.get(entry['link']); kind_name = entry.get('type') or (link[5] if link and len(link) > 5 else '*')
                hint = {'+ve': 'positive', '-ve': 'negative'}.get(entry.get('name', ''), '')
                sources.append((kind_name, hint, target))
            if kind == 'Anything Everywhere?': self.issues.append(f'Node {node.get("id")} (Anything Everywhere?): title/input restrictions are not evaluated; matches by type only')
        return sources

    def convert(self):
        prompt = {}
        sources = self.broadcasts()
        for node_id, node in self.nodes.items():
            kind, mode = node.get('type'), node.get('mode', 0)
            if mode in (2, 4) or kind in VIRTUAL_NODES: continue
            definition = self.info.get(kind)
            if definition is None:
                if kind in PRIMITIVE_NODES and not self.info: pass
                self.issues.append(f'Node {node_id} ({kind}) is not available on the server'); continue
            values, extra, source = widget_map(node, definition)
            inputs = {}
            for name, value in values.items():
                if name == 'upload': continue
                inputs[name] = value
            for entry in node.get('inputs') or []:
                if not isinstance(entry, dict): continue
                name = entry.get('name'); link = entry.get('link')
                if link is None: continue
                target = self.follow(link, 0)
                if target is None:
                    if name in inputs: continue
                    spec = (definition.get('input', {}).get('required') or {}).get(name)
                    if spec is not None: self.issues.append(f'Node {node_id} ({kind}): required input "{name}" is connected to a muted or unavailable node')
                    continue
                if target[0] == 'value': inputs[name] = target[1]
                else: inputs[name] = [target[1], target[2]]
            if sources:
                for group in ('required', 'optional'):
                    for name, spec in (definition.get('input', {}).get(group) or {}).items():
                        if name in inputs or is_widget_spec(spec) and name not in SEED_INPUTS: continue
                        wanted = spec[0] if isinstance(spec, (list, tuple)) and spec else None
                        wanted = 'INT' if name in SEED_INPUTS else wanted
                        match = next((t for k, hint, t in sources if (k == wanted or k == '*' or wanted == '*') and (not hint or hint == name)), None)
                        if match is None: match = next((t for k, hint, t in sources if (k == wanted) and hint and name in (hint,)), None)
                        if match is not None:
                            inputs[name] = match[1] if match[0] == 'value' else [match[1], match[2]]
            seen = definition.get('input', {})
            allowed = set((seen.get('required') or {}).keys()) | set((seen.get('optional') or {}).keys())
            if allowed and kind != 'Power Lora Loader (rgthree)':
                unknown = [k for k in inputs if k not in allowed]
                for k in unknown: inputs.pop(k)
            prompt[node_id] = {'class_type': kind, 'inputs': inputs, '_meta': {'title': node.get('title') or kind}}
        return prompt


def to_api(document, object_info):
    fmt = detect_format(document)
    if fmt == 'api': return copy.deepcopy(api_prompt(document)), []
    converter = Converter(document, object_info)
    prompt = converter.convert()
    return prompt, converter.issues


def apply_values(prompt, analysis, values):
    """Write exposed input values into an API prompt copy; returns (prompt, seeds)."""
    prompt = copy.deepcopy(prompt); seeds = {}
    lookup = {e['key']: e for e in analysis['inputs']}
    for key, value in values.items():
        entry = lookup.get(key)
        if not entry: continue
        node = prompt.get(entry['node'])
        if node is None: continue
        node.setdefault('inputs', {})[entry['input']] = value
        if entry.get('seed'): seeds[key] = value
    for entry in analysis['inputs']:
        if entry.get('seed') and entry['key'] not in seeds:
            node = prompt.get(entry['node'])
            if node is not None: seeds[entry['key']] = node.get('inputs', {}).get(entry['input'])
    return prompt, seeds


def expand_placeholders(prompt, now=None):
    """Expand the frontend's %date:FORMAT% tokens in string widgets (the editor does this before queuing)."""
    import datetime
    now = now or datetime.datetime.now()
    table = {'yyyy': '%Y', 'yy': '%y', 'MM': '%m', 'dd': '%d', 'hh': '%H', 'mm': '%M', 'ss': '%S'}
    def date(match):
        result = match.group(1)
        for token, code in sorted(table.items(), key=lambda item: -len(item[0])): result = result.replace(token, now.strftime(code))
        return result
    for node in prompt.values():
        for key, value in list((node.get('inputs') or {}).items()):
            if isinstance(value, str) and '%date:' in value: node['inputs'][key] = re.sub(r'%date:([^%]+)%', date, value)
    return prompt


def output_kind(name):
    ext = Path(str(name)).suffix.lower()
    if ext in ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'): return 'image'
    if ext in ('.mp4', '.webm', '.mov', '.mkv', '.gif', '.avi'): return 'video'
    if ext in ('.wav', '.mp3', '.flac', '.ogg', '.opus'): return 'audio'
    if ext in ('.glb', '.gltf', '.obj', '.ply', '.fbx'): return 'mesh'
    return 'file'
