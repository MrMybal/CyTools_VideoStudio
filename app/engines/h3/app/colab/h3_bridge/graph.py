"""Build the ComfyUI API graph for one normalised H3 request.

The graphs follow Comfy-Org's official MiniMax H3 templates (t2v, i2v, r2v, multiframe
reference and Fun ControlNet Union): UNETLoader + minimax CLIPLoader, the task node,
MiniMaxH3AddGuide for timed anchors, SamplerCustomAdvanced with res_multistep/simple,
then the video and audio VAEs muxed by CreateVideo into one file. Pure function, no
ComfyUI import: it is unit-tested on the desktop and checked against a real ComfyUI's
/object_info before release.
"""
from . import catalog
from .profiles import resolve_precision


class Graph:
    def __init__(self):
        self.nodes = {}
        self._next = 1

    def add(self, class_type, **inputs):
        node_id = str(self._next)
        self._next += 1
        self.nodes[node_id] = {'class_type': class_type, 'inputs': inputs}
        return node_id

    @staticmethod
    def out(node_id, slot=0):
        return [node_id, slot]


def _name(path):
    """ComfyUI model combos list names relative to their folder."""
    return path.split('/', 1)[1]


def build(request, profile, output_prefix='cytools_h3/output'):
    """Return (prompt, info). `request` is spec.normalize() output with server-side files."""
    precision = resolve_precision(request['precision'], profile)
    task = request['task']
    g = Graph()
    files = {
        'transformer': catalog.transformer(task, precision['transformer']),
        'text_encoder': catalog.text_encoder(precision['text_encoder']),
        'video_vae': catalog.video_vae(precision['video_vae']),
        'audio_vae': catalog.AUDIO_VAE,
    }

    unet = g.add('UNETLoader', unet_name=_name(files['transformer']), weight_dtype='default')
    clip = g.add('CLIPLoader', clip_name=_name(files['text_encoder']), type='minimax',
                 device=request.get('text_encoder_device', 'default'))
    vae = g.add('VAELoader', vae_name=_name(files['video_vae']))
    audio_vae = g.add('VAELoader', vae_name=_name(files['audio_vae']))

    model = g.out(unet)
    if request['acceleration'] != 'none':
        lora = catalog.TURBO_LORAS[(catalog.family(task), request['acceleration'])]
        files['turbo_lora'] = lora
        model = g.out(g.add('LoraLoaderModelOnly', model=model, lora_name=_name(lora), strength_model=1.0))
    for index, lora in enumerate(request['loras']):
        files[f'lora_{index}'] = 'loras/' + lora['name']
        model = g.out(g.add('LoraLoaderModelOnly', model=model, lora_name=lora['name'],
                            strength_model=lora['strength']))
    if request.get('shift_video') is not None or request.get('shift_audio') is not None:
        model = g.out(g.add('MiniMaxH3SigmaShift', model=model,
                            shift_video=request.get('shift_video') or 12.0,
                            shift_audio=request.get('shift_audio') or 3.0))

    loaded = {}

    def image(file):
        key = ('image', file)
        if key not in loaded:
            loaded[key] = g.out(g.add('LoadImage', image=file))
        return loaded[key]

    def video_parts(file):
        key = ('video', file)
        if key not in loaded:
            source = g.add('LoadVideo', file=file)
            loaded[key] = g.add('GetVideoComponents', video=g.out(source))
        return loaded[key]

    def video_frames(file):
        return g.out(video_parts(file), 0)

    def video_audio(file):
        return g.out(video_parts(file), 1)

    def audio(file):
        key = ('audio', file)
        if key not in loaded:
            loaded[key] = g.out(g.add('LoadAudio', audio=file))
        return loaded[key]

    control = request.get('control')
    if control:
        patch_path = catalog.controlnet(control['version'], profile.get('controlnet_int8', False))
        files['controlnet'] = patch_path
        patch = g.add('ModelPatchLoader', name=_name(patch_path))
        inputs = dict(model=model, model_patch=g.out(patch), vae=g.out(vae), strength=control['strength'],
                      start_percent=control['start'], end_percent=control['end'])
        if control.get('video'):
            frames = video_frames(control['video'])
            if control['preprocess'] == 'canny':
                frames = g.out(g.add('Canny', image=frames, low_threshold=control['canny_low'],
                                     high_threshold=control['canny_high']))
            inputs['control_video'] = frames
        if control.get('mask'):
            inputs['mask'] = g.out(g.add('ImageToMask', image=video_frames(control['mask']), channel='red'))
            if control.get('source_video'):
                inputs['source_video'] = video_frames(control['source_video'])
        model = g.out(g.add('MiniMaxH3FunControlNetApply', **inputs))

    common = dict(clip=g.out(clip), prompt=request['prompt'], width=request['width'],
                  height=request['height'], length=request['frames'])
    if task == 'ref2va':
        inputs = dict(common, vae=g.out(vae), audio_vae=g.out(audio_vae), ref_image_size=request['ref_image_size'])
        refs = request['references']
        for index, file in enumerate(refs['images']):
            inputs[f'ref_images.ref_image_{index}'] = image(file)
        for index, item in enumerate(refs['videos']):
            inputs[f'ref_videos.ref_video_{index}'] = video_frames(item['file'])
            if item.get('with_audio'):
                inputs[f'ref_video_audios.ref_video_audio_{index}'] = video_audio(item['file'])
        for index, file in enumerate(refs['audios']):
            inputs[f'ref_audios.ref_audio_{index}'] = audio(file)
        condition = g.add('MiniMaxH3ReferenceToVideo', **inputs)
    else:
        inputs = dict(common, vae=g.out(vae))
        if request.get('first_frame'):
            inputs['first_frame'] = image(request['first_frame'])
        if request.get('last_frame'):
            inputs['last_frame'] = image(request['last_frame'])
        condition = g.add('MiniMaxH3ImageToVideo', **inputs)

    positive = g.out(condition, 0)
    latent = g.out(condition, 1)
    for guide in request['guides']:
        inputs = dict(positive=positive, latent=latent, frame_idx=guide['frame'])
        if guide['kind'] == 'image':
            inputs.update(vae=g.out(vae), image=image(guide['file']))
        elif guide['kind'] == 'video':
            inputs.update(vae=g.out(vae), image=video_frames(guide['file']))
        elif guide['kind'] == 'video_audio':
            inputs.update(vae=g.out(vae), audio_vae=g.out(audio_vae), image=video_frames(guide['file']),
                          audio=video_audio(guide['file']))
        else:
            inputs.update(audio_vae=g.out(audio_vae), audio=audio(guide['file']))
        positive = g.out(g.add('MiniMaxH3AddGuide', **inputs))

    noise = g.add('RandomNoise', noise_seed=request['seed'])
    sampler = g.add('KSamplerSelect', sampler_name=request['sampler'])
    sigmas = g.add('BasicScheduler', model=model, scheduler=request['scheduler'], steps=request['steps'], denoise=1.0)
    guider = g.add('BasicGuider', model=model, conditioning=positive)
    sample = g.add('SamplerCustomAdvanced', noise=g.out(noise), guider=g.out(guider), sampler=g.out(sampler),
                   sigmas=g.out(sigmas), latent_image=latent)
    decoded = g.add('VAEDecode', samples=g.out(sample), vae=g.out(vae))
    decoded_audio = g.add('VAEDecodeAudio', samples=g.out(sample), vae=g.out(audio_vae))
    video = g.add('CreateVideo', images=g.out(decoded), audio=g.out(decoded_audio), fps=24.0)
    encoding = {'format': 'mp4', 'format.codec': 'h264'}
    crf = request.get('crf')
    if crf is None:
        encoding['format.codec.encoding'] = 'auto'
    else:
        encoding.update({'format.codec.encoding': 're-encode', 'format.codec.encoding.crf': float(crf)})
    save = g.add('SaveVideo', video=g.out(video), filename_prefix=output_prefix, **encoding)
    info = {'files': files, 'precision': precision, 'sampler_node': sample, 'save_node': save,
            'decode_nodes': [decoded, decoded_audio]}
    return g.nodes, info


def build_film(request, profile, output_prefix='cytools_h3/film'):
    """Graph of a multi-segment film: loaders, sampler settings, CyTools H3 Film Plan and the
    disk-backed CyTools H3 Film Sampler (Timeline Director does the per-segment work)."""
    import json
    precision = resolve_precision(request['precision'], profile)
    g = Graph()
    if request['model'] == 'community_turbo8':
        transformer = catalog.FILM_TURBO
    else:
        transformer = catalog.transformer('ref2va', precision['transformer'])
    files = {'transformer': transformer, 'text_encoder': catalog.text_encoder(precision['text_encoder']),
             'video_vae': catalog.video_vae(precision['video_vae']), 'audio_vae': catalog.AUDIO_VAE}
    if request['second_pass']:
        files['upscaler'] = catalog.FILM_UPSCALER
    unet = g.add('UNETLoader', unet_name=_name(transformer), weight_dtype='default')
    model = g.out(unet)
    if request['acceleration'] == 'turbo4':
        lora = catalog.TURBO_LORAS[('ref2va', 'turbo4')]
        files['turbo_lora'] = lora
        model = g.out(g.add('LoraLoaderModelOnly', model=model, lora_name=_name(lora), strength_model=1.0))
    clip = g.add('CLIPLoader', clip_name=_name(files['text_encoder']), type='minimax',
                 device=request.get('text_encoder_device', 'default'))
    vae = g.add('VAELoader', vae_name=_name(files['video_vae']))
    audio_vae = g.add('VAELoader', vae_name=_name(files['audio_vae']))
    sampler = g.add('KSamplerSelect', sampler_name=request['sampler'])
    sigmas = g.add('BasicScheduler', model=model, scheduler=request['scheduler'], steps=request['steps'], denoise=1.0)
    film = request['film']
    document = {'format': film['format'], 'version': 1, 'title': film['title'], 'width': film['width'],
                'height': film['height'], 'timeline': film['timeline']}
    plan = g.add('CyH3FilmPlan', film_file='', film_json=json.dumps(document, ensure_ascii=False),
                 width=film['width'], height=film['height'], two_stage='on' if request['second_pass'] else 'off',
                 upscaler_model=_name(catalog.FILM_UPSCALER) if request['second_pass'] else '',
                 high_res_steps=request['second_pass_high_steps'] if request['second_pass'] else 0)
    from . import film as film_rules
    extra = {}
    if request.get('depth_control'):
        patch_path = catalog.controlnet('2.0', profile.get('controlnet_int8', False))
        files['controlnet'] = patch_path
        extra['control_patch'] = g.out(g.add('ModelPatchLoader', name=_name(patch_path)))
    sample = g.add('CyH3FilmSampler', model=model, clip=g.out(clip), vae=g.out(vae), audio_vae=g.out(audio_vae),
                   finite_plan=g.out(plan, 1), sampler=g.out(sampler), sigmas=g.out(sigmas), seed=request['seed'],
                   continue_audio_latent=request['continue_audio'], ref_image_size=request['ref_image_size'],
                   film_name=request['film_name'], reuse_segments=request['reuse'],
                   segment_seeds=film_rules.segment_seeds_text(request), lossless_master=request['lossless'],
                   **extra)
    info = {'files': files, 'precision': precision, 'sampler_node': sample, 'save_node': sample, 'plan_node': plan,
            'decode_nodes': [], 'film': True}
    return g.nodes, info


REQUIRED_FILM_NODES = {
    'CyH3FilmPlan': ['film_file', 'film_json', 'width', 'height', 'two_stage', 'upscaler_model', 'high_res_steps'],
    'CyH3FilmSampler': ['model', 'clip', 'vae', 'audio_vae', 'finite_plan', 'sampler', 'sigmas', 'seed',
                        'continue_audio_latent', 'ref_image_size', 'film_name', 'reuse_segments', 'segment_seeds',
                        'lossless_master', 'control_patch'],
    'MiniMaxH3FunControlNetApply': ['model', 'model_patch', 'vae', 'strength', 'start_percent', 'end_percent',
                                    'control_video'],
    'ModelPatchLoader': ['name'],
    'MiniMaxH3TimelineEncoder': ['clip', 'vae', 'audio_vae', 'plan', 'prompt', 'ref_image_size'],
    'MiniMaxH3FiniteLatentContinuation': ['positive', 'target_latent', 'iteration', 'overlap_frames',
                                          'continue_audio_latent', 'model', 'sigmas'],
    'MiniMaxH3TimelineSelfLiftSampler': ['model', 'positive', 'negative', 'vae', 'latent_image', 'sampler', 'sigmas',
                                         'seed', 'cfg'],
    'CyH3FilmPlan.two_stage': ['from film', 'on', 'off'], 'CyH3FilmSampler.ref_image_size': ['match', 'max'],
}


def check_film_engine(object_info):
    """Film nodes present with the inputs build_film emits (empty list = films can run)."""
    return _check(object_info, REQUIRED_FILM_NODES)


REQUIRED_NODES = {
    'UNETLoader': ['unet_name', 'weight_dtype'], 'CLIPLoader': ['clip_name', 'type', 'device'],
    'VAELoader': ['vae_name'], 'LoraLoaderModelOnly': ['model', 'lora_name', 'strength_model'],
    'MiniMaxH3SigmaShift': ['model', 'shift_video', 'shift_audio'], 'LoadImage': ['image'], 'LoadVideo': ['file'],
    'GetVideoComponents': ['video'], 'LoadAudio': ['audio'], 'ModelPatchLoader': ['name'],
    'Canny': ['image', 'low_threshold', 'high_threshold'], 'ImageToMask': ['image', 'channel'],
    'MiniMaxH3FunControlNetApply': ['model', 'model_patch', 'vae', 'strength', 'start_percent', 'end_percent',
                                    'control_video', 'mask', 'source_video'],
    'MiniMaxH3ImageToVideo': ['clip', 'vae', 'prompt', 'width', 'height', 'length', 'first_frame', 'last_frame'],
    'MiniMaxH3ReferenceToVideo': ['clip', 'vae', 'audio_vae', 'prompt', 'width', 'height', 'length', 'ref_image_size',
                                  'ref_images', 'ref_videos', 'ref_video_audios', 'ref_audios'],
    'MiniMaxH3AddGuide': ['positive', 'vae', 'audio_vae', 'latent', 'image', 'audio', 'frame_idx'],
    'RandomNoise': ['noise_seed'], 'KSamplerSelect': ['sampler_name'],
    'BasicScheduler': ['model', 'scheduler', 'steps', 'denoise'], 'BasicGuider': ['model', 'conditioning'],
    'SamplerCustomAdvanced': ['noise', 'guider', 'sampler', 'sigmas', 'latent_image'],
    'VAEDecode': ['samples', 'vae'], 'VAEDecodeAudio': ['samples', 'vae'], 'CreateVideo': ['images', 'audio', 'fps'],
    'SaveVideo': ['video', 'filename_prefix', 'format'],
    'CLIPLoader.type': ['minimax'], 'MiniMaxH3ReferenceToVideo.ref_image_size': ['match', 'max'],
}


def _check(object_info, required):
    problems = []
    for key, names in required.items():
        node, _, field = key.partition('.')
        spec_ = object_info.get(node)
        if spec_ is None:
            problems.append(f'node {node} is missing')
            continue
        inputs = {**(spec_.get('input', {}).get('required') or {}), **(spec_.get('input', {}).get('optional') or {})}
        if field:
            entry = inputs.get(field) or [[]]
            options = entry[0] if isinstance(entry[0], list) else (entry[1] or {}).get('options', [])
            problems += [f'{node}.{field} has no option {o!r}' for o in names if o not in options]
        else:
            problems += [f'{node} has no input {name!r}' for name in names if name not in inputs]
    return problems


def check_engine(object_info):
    """Every node, input and option this module emits must exist in the running ComfyUI."""
    problems = _check(object_info, REQUIRED_NODES)
    samplers = object_info.get('KSamplerSelect', {}).get('input', {}).get('required', {}).get('sampler_name')
    if samplers:
        options = samplers[0] if isinstance(samplers[0], list) else (samplers[1] or {}).get('options', [])
        if 'res_multistep' not in options:
            problems.append('sampler res_multistep is missing')
    save_format = (object_info.get('SaveVideo', {}).get('input', {}).get('required', {}) or {}).get('format')
    if save_format:
        keys = [o.get('key') for o in (save_format[1] or {}).get('options', []) if isinstance(o, dict)]
        if keys and 'mp4' not in keys:
            problems.append('SaveVideo cannot write mp4')
    return problems


def required_models(request, profile):
    """Catalogue paths a request needs, to fail before queueing when one is missing."""
    _, info = build(request, profile)
    return sorted(set(info['files'].values()))
