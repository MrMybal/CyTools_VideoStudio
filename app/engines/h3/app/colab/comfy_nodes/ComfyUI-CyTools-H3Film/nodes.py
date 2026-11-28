"""ComfyUI nodes: a film plan read from a CyTools film file, and a disk-backed film sampler.

Both build on MiniMax H3 Timeline Director (Songssx/ComfyUI-MiniMaxH3-TimelineDirector,
GPL-3.0), which must be installed: its planner code validates the segment windows, and its
encoder, Drift-Control latent continuation and SelfLift two-stage sampler do the sampling.
Those helpers are private functions of that pack, so this pack is tested against one
pinned commit (see README.md) and says so when an update changed them.
"""
import copy
import gc
import json
import sys
from pathlib import Path

import torch

import comfy.model_management as mm
import folder_paths
import nodes

from . import film_core as core
from .film_runner import render_film

PINNED_TIMELINE_DIRECTOR = 'a81f13b8af4a162467cec4dc377f40b7354d7ffc'
FILM_FORMAT = 'cytools-h3-film'
_DIRECTOR_NEEDS = ('_create_timeline_plan', '_require_timeline_plan', '_safe_input_path', '_build_references',
                   '_decode_video')
_FINITE_NEEDS = ('_prepare_timeline_segments', '_require_finite_plan', '_finite_plan_for_segment',
                 '_finite_locked_audio_asset', '_finite_video_audio_muted', '_selflift_settings',
                 '_valid_guide_frames', 'drift_control_step_count')
_NODES_NEEDED = ('MiniMaxH3TimelinePlanner', 'MiniMaxH3FiniteSegmentSampler', 'MiniMaxH3TimelineEncoder',
                 'MiniMaxH3FiniteLatentContinuation', 'MiniMaxH3TimelineSelfLiftSampler', 'RandomNoise',
                 'BasicGuider', 'SamplerCustomAdvanced', 'VAEDecode', 'VAEDecodeAudio')


def timeline_director():
    """(planner module, finite-segment module) of the installed Timeline Director."""
    missing = [n for n in _NODES_NEEDED if n not in nodes.NODE_CLASS_MAPPINGS]
    if missing:
        raise RuntimeError('Install ComfyUI-MiniMaxH3-TimelineDirector (commit ' + PINNED_TIMELINE_DIRECTOR[:7] +
                           ') and a ComfyUI with native MiniMax H3 nodes first; missing nodes: ' + ', '.join(missing))
    director = sys.modules[nodes.NODE_CLASS_MAPPINGS['MiniMaxH3TimelinePlanner'].__module__]
    finite = sys.modules[nodes.NODE_CLASS_MAPPINGS['MiniMaxH3FiniteSegmentSampler'].__module__]
    absent = [n for n in _DIRECTOR_NEEDS if not hasattr(director, n)] + \
             [n for n in _FINITE_NEEDS if not hasattr(finite, n)]
    if absent:
        raise RuntimeError('This version of ComfyUI-MiniMaxH3-TimelineDirector changed functions the CyTools film '
                           f'nodes use ({", ".join(absent)}); install commit {PINNED_TIMELINE_DIRECTOR[:7]}.')
    return director, finite


def invoke(name, **kwargs):
    """Run another node's code directly, synchronously (v1 and v3 nodes)."""
    cls = nodes.NODE_CLASS_MAPPINGS[name]
    result = cls.execute(**kwargs) if hasattr(cls, 'execute') else getattr(cls(), cls.FUNCTION)(**kwargs)
    if getattr(result, 'expand', None) or (isinstance(result, dict) and result.get('expand')):
        raise RuntimeError(f'{name} expands a sub-graph and cannot be called directly')
    if isinstance(result, dict):
        return result['result']
    return result.result if hasattr(result, 'result') else result


# ---------------------------------------------------------------------------- film files
def _inside(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError(f'{path} is outside the ComfyUI input folder') from None
    return path


def load_film(film_file, film_json, input_root):
    """The film document and its Timeline Director timeline with every media path made
    relative to the ComfyUI input folder (files next to film.json, or inline JSON whose
    paths are already relative to that folder)."""
    input_root = Path(input_root).resolve()
    if (film_json or '').strip():
        data, base = json.loads(film_json), input_root
    else:
        path = _inside(input_root, input_root / (film_file or '').strip())
        if not path.is_file():
            raise FileNotFoundError(f'Film file not found in the input folder: {film_file}')
        data, base = json.loads(path.read_text(encoding='utf-8')), path.parent
    if not isinstance(data, dict) or data.get('format') != FILM_FORMAT:
        raise ValueError(f'Not a CyTools film file (format "{FILM_FORMAT}" expected).')
    if int(data.get('version', 0)) != 1:
        raise ValueError(f'Unsupported film file version {data.get("version")}.')
    timeline = copy.deepcopy(data.get('timeline') or {})
    controls = [s.get('cytoolsControl') for s in (timeline.get('segmentConfig') or {}).get('segments') or []
                if isinstance(s, dict)]
    for key in ('images', 'audios', 'videoClips', 'controls'):
        for asset in (controls if key == 'controls' else timeline.get(key)) or []:
            if isinstance(asset, dict) and asset.get('file'):
                path = _inside(input_root, base / asset['file'])
                if not path.is_file():
                    raise FileNotFoundError(f'Reference file missing: {asset["file"]}')
                asset['file'] = path.relative_to(input_root).as_posix()
    return data, timeline


def film_length(timeline):
    segments = (timeline.get('segmentConfig') or {}).get('segments') or []
    return max((int(s.get('endFrame', 0)) for s in segments), default=0)


def keep_videos_in_their_segment(finite):
    """Timeline Director keeps every video clip in every segment plan (a clip is global to the
    timeline, and a segment without one gets gap guides from its neighbours). A clip marked
    `cytoolsSegment: k` belongs to segment k only: remove it from the other segment plans."""
    for index, plan in enumerate(finite.get('segment_plans') or []):
        clips = plan['timeline'].get('videoClips') or []
        plan['timeline']['videoClips'] = [c for c in clips if not isinstance(c, dict) or
                                          c.get('cytoolsSegment') in (None, index + 1)]
    return finite


def attach_controls(finite, timeline):
    """Per-segment depth (Fun ControlNet) controls of a CyTools film, aligned with the segments."""
    segments = (timeline.get('segmentConfig') or {}).get('segments') or []
    controls = [dict(s['cytoolsControl']) if isinstance(s, dict) and s.get('cytoolsControl') else None
                for s in segments]
    if any(controls):
        if len(controls) != int(finite['segment_count']):
            raise ValueError('The film controls do not match its segments.')
        finite['cytools_controls'] = controls
    return finite


def decode_report(director, finite):
    """Decode every segment's references exactly as the H3 encoder will (no model needed)."""
    lines = []
    for index, plan in enumerate(finite['segment_plans']):
        images, videos, video_audios, audios, guides = director._build_references(
            plan['timeline'], plan['width'], plan['height'], plan['length'])
        shapes = ', '.join(f'{v.shape[0]} frames' for v in videos.values())
        control = (finite.get('cytools_controls') or [None] * (index + 1))[index]
        if control:
            depth = director._decode_video(director._safe_input_path(control['file']), 0.0, plan['length'] / 24.0,
                                           24.0, plan['width'], plan['height'])
            shapes += (', ' if shapes else '') + f'depth control {tuple(depth.shape) if depth is not None else None}'
        lines.append(f'  {index + 1}: decoded {len(images)} picture(s), {len(videos)} video(s)'
                     f'{" (" + shapes + ")" if shapes else ""}, {len(audios)} sound(s), {len(guides)} guide(s)')
    return lines


def plan_report(finite):
    lines = [f'{finite["segment_count"]} segments, {finite.get("target_output_frames", 0)} frames '
             f'({finite.get("target_output_frames", 0) / 24:.2f} s), two-stage sampling '
             f'{"on" if finite.get("second_pass") else "off"}']
    start = 0
    for index, (length, overlap) in enumerate(zip(finite['segment_lengths'], finite['segment_overlaps'])):
        timeline = finite['segment_plans'][index]['timeline']
        start = start + (finite['segment_lengths'][index - 1] - overlap if index else 0)
        lines.append(f'  {index + 1}: frames {start}-{start + length} ({length / 24:.2f} s), overlap {overlap}, '
                     f'{len(timeline.get("images") or [])} picture(s), {len(timeline.get("videoClips") or [])} '
                     f'video(s), {len(timeline.get("audios") or [])} sound(s)')
    return '\n'.join(lines)


class CyH3FilmPlan:
    """A whole film planned by CyTools Storyboard (or written by hand), as a Timeline
    Director plan. Works with this pack's Film Sampler and with Timeline Director's own
    Finite Segment Sampler."""

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'film_file': ('STRING', {'default': 'cytools_film/film/film.json',
                                     'tooltip': 'film.json exported by CyTools Storyboard, relative to the ComfyUI '
                                                'input folder; its pictures sit next to it.'}),
        }, 'optional': {
            'film_json': ('STRING', {'default': '', 'multiline': True,
                                     'tooltip': 'Inline film document (overrides film_file); media paths relative '
                                                'to the input folder.'}),
            'width': ('INT', {'default': 0, 'min': 0, 'max': 4096, 'step': 32, 'tooltip': '0 = from the film'}),
            'height': ('INT', {'default': 0, 'min': 0, 'max': 4096, 'step': 32, 'tooltip': '0 = from the film'}),
            'two_stage': (['from film', 'on', 'off'], {'default': 'from film'}),
            'upscaler_model': ('STRING', {'default': '', 'tooltip': 'Latent upscaler file for two-stage sampling '
                                                                    '(empty = from the film, else the first H3 one).'}),
            'high_res_steps': ('INT', {'default': 0, 'min': 0, 'max': 100, 'tooltip': '0 = from the film'}),
            'inspect_media': ('BOOLEAN', {'default': False, 'tooltip': 'Decode every reference picture, video and '
                                                                       'sound now and list them in the report.'}),
        }}

    RETURN_TYPES = ('MINIMAX_H3_TIMELINE_PLAN', 'MINIMAX_H3_FINITE_SEGMENT_PLAN', 'STRING')
    RETURN_NAMES = ('Material Plan', 'Segment Plan', 'Plan report')
    FUNCTION = 'plan'
    CATEGORY = 'MiniMax H3/CyTools Film'

    def plan(self, film_file, film_json='', width=0, height=0, two_stage='from film', upscaler_model='',
             high_res_steps=0, inspect_media=False):
        director, finite_module = timeline_director()
        data, timeline = load_film(film_file, film_json, folder_paths.get_input_directory())
        if two_stage != 'from film':
            timeline['secondPass'] = two_stage == 'on'
        if upscaler_model.strip():
            timeline['secondPassModel'] = upscaler_model.strip()
        if high_res_steps:
            timeline['secondPassHighSteps'] = int(high_res_steps)
        frames = film_length(timeline)
        if frames < 5:
            raise ValueError('The film has no segment.')
        width, height = int(width or data.get('width') or 0), int(height or data.get('height') or 0)
        if width < 32 or height < 32:
            raise ValueError('The film has no resolution; set width and height.')
        plan = director._create_timeline_plan(json.dumps(timeline, ensure_ascii=False), width, height, frames / 24, None)
        # The planner's own validation, then each video kept in its own segment. The finite plan
        # goes out as the Segment Plan so both film samplers see the per-segment videos.
        finite = keep_videos_in_their_segment(finite_module._prepare_timeline_segments(plan))
        attach_controls(finite, timeline)
        report = f'{data.get("title") or "Film"} - {width}x{height}\n' + plan_report(finite)
        controls = finite.get('cytools_controls') or []
        if any(controls):
            report += '\n  depth control (Fun ControlNet) on segment(s) ' + ', '.join(
                f'{i + 1} ({c["strength"]:g}, to {c["end"]:.0%})' for i, c in enumerate(controls) if c)
        if inspect_media:
            report += '\n' + '\n'.join(decode_report(director, finite))
        return (plan, finite, report)


# ---------------------------------------------------------------------------- sampler
def engine_signature(prompt, node_id, inputs=('model', 'clip', 'vae', 'audio_vae', 'sampler', 'sigmas',
                                             'control_patch')):
    """Content of every node upstream of the sampling inputs (loaders, LoRA, scheduler...),
    independent of node ids, so another model or step count invalidates reused segments."""
    if not isinstance(prompt, dict) or str(node_id) not in prompt:
        return ''
    seen, stack = set(), []
    for name in inputs:
        link = prompt[str(node_id)].get('inputs', {}).get(name)
        if isinstance(link, list) and len(link) == 2:
            stack.append(str(link[0]))
    while stack:
        current = stack.pop()
        if current in seen or current not in prompt:
            continue
        seen.add(current)
        for value in prompt[current].get('inputs', {}).values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[1], int):
                stack.append(str(value[0]))
    described = sorted(core.canonical({'class': prompt[n].get('class_type'), 'inputs': {
        k: v for k, v in prompt[n].get('inputs', {}).items() if not isinstance(v, list)}}) for n in seen)
    return core.digest(*described)


class ComfyEngine:
    """What film_runner needs, implemented with Timeline Director's nodes."""

    def __init__(self, finite_module, finite, model, clip, vae, audio_vae, sampler, sigmas, soft_audio,
                 ref_image_size, selflift, director=None, control_patch=None):
        from comfy.nested_tensor import NestedTensor
        self.nested_type = NestedTensor
        self.finite_module = finite_module
        self.finite = finite
        self.model, self.clip, self.vae, self.audio_vae = model, clip, vae, audio_vae
        self.sampler, self.sigmas = sampler, sigmas
        self.soft_audio, self.ref_image_size, self.selflift = soft_audio, ref_image_size, selflift
        self.count = int(finite['segment_count'])
        self.overlaps = list(finite.get('segment_overlaps') or [finite['overlap_frames']] * self.count)
        self.target_frames = int(finite.get('target_output_frames') or 0)
        self.director, self.control_patch = director, control_patch
        self.controls = list(finite.get('cytools_controls') or [None] * self.count)

    def control_video(self, index):
        """The segment's control video, decoded at the canvas size, one frame per output frame."""
        control = self.controls[index]
        plan = self.segment_plan(index)
        path = self.director._safe_input_path(control['file'])
        frames = self.director._decode_video(path, 0.0, int(plan['length']) / 24.0, 24.0,
                                             int(plan['width']), int(plan['height']))
        if frames is None:
            raise ValueError(f'Segment {index + 1}: the control video {control["file"]} has no picture.')
        return frames

    def model_for(self, index):
        """The model of one segment: with its depth control applied when it has one."""
        control = self.controls[index] if index < len(self.controls) else None
        if not control:
            return self.model
        return invoke('MiniMaxH3FunControlNetApply', model=self.model, model_patch=self.control_patch, vae=self.vae,
                      strength=float(control['strength']), start_percent=float(control.get('start', 0.0)),
                      end_percent=float(control.get('end', 1.0)), control_video=self.control_video(index))[0]

    def valid_guide_frames(self, frames):
        return self.finite_module._valid_guide_frames(int(frames))

    def segment_plan(self, index):
        return self.finite_module._finite_plan_for_segment(self.finite, index + 1)

    def segment_parts(self, index):
        plan = self.segment_plan(index)
        timeline = plan.get('timeline') or {}
        files = {}
        for key in ('images', 'audios', 'videoClips'):
            for asset in timeline.get(key) or []:
                if isinstance(asset, dict) and asset.get('file'):
                    path = Path(folder_paths.get_input_directory()) / asset['file']
                    files[asset['file']] = core.file_digest(path) if path.is_file() else 'missing'
        control = self.controls[index] if index < len(self.controls) else None
        if control:
            path = Path(folder_paths.get_input_directory()) / control['file']
            control = dict(control, digest=core.file_digest(path) if path.is_file() else 'missing')
        return {'plan': json.loads(core.canonical(plan)), 'prompt': self.finite['prompts'][index], 'files': files,
                'control': control}

    def sample(self, index, previous, last_image, seed):
        encoded = invoke('MiniMaxH3TimelineEncoder', clip=self.clip, vae=self.vae, audio_vae=self.audio_vae,
                         plan=self.segment_plan(index), prompt=self.finite['prompts'][index],
                         ref_image_size=self.ref_image_size)
        overlap = self.overlaps[index]
        kwargs = dict(positive=encoded[0], target_latent=encoded[1], iteration=index, overlap_frames=overlap,
                      continue_audio_latent=self.soft_audio, model=self.model_for(index), sigmas=self.sigmas)
        if previous is not None and overlap > 0:
            kwargs['previous_latent'] = previous
            if overlap == 1:
                kwargs.update(previous_images=last_image, vae=self.vae, audio_vae=self.audio_vae)
        carry = invoke('MiniMaxH3FiniteLatentContinuation', **kwargs)
        if self.selflift is not None:
            return invoke('MiniMaxH3TimelineSelfLiftSampler', model=carry[3], positive=carry[0], negative=carry[0],
                          vae=self.vae, latent_image=carry[1], sampler=self.sampler, sigmas=self.sigmas,
                          seed=int(seed), cfg=1.0, **self.selflift)[0]
        noise = invoke('RandomNoise', noise_seed=int(seed))[0]
        guider = invoke('BasicGuider', model=carry[3], conditioning=carry[0])[0]
        return invoke('SamplerCustomAdvanced', noise=noise, guider=guider, sampler=self.sampler, sigmas=self.sigmas,
                      latent_image=carry[1])[0]

    def decode_video(self, latent):
        return invoke('VAEDecode', vae=self.vae, samples=latent)[0]

    def decode_audio(self, latent):
        return invoke('VAEDecodeAudio', vae=self.audio_vae, samples=latent)[0]

    def free(self):
        gc.collect()
        mm.soft_empty_cache()


class CyH3FilmSampler:
    """Sample a multi-segment MiniMax H3 film one segment at a time, straight to disk.

    Memory stays at one segment. Finished segments are kept, so an interrupted film resumes
    and, after editing a segment, only that segment and the following ones are sampled again.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model': ('MODEL',), 'clip': ('CLIP',), 'vae': ('VAE',), 'audio_vae': ('VAE',),
            'finite_plan': ('MINIMAX_H3_FINITE_SEGMENT_PLAN',), 'sampler': ('SAMPLER',), 'sigmas': ('SIGMAS',),
            'seed': ('INT', {'default': 42, 'min': 0, 'max': 0xFFFFFFFFFFFFFFFF}),
            'continue_audio_latent': ('BOOLEAN', {'default': True}),
            'ref_image_size': (['match', 'max'], {'default': 'match'}),
            'film_name': ('STRING', {'default': 'film', 'tooltip': 'Folder under output/H3_film/'}),
            'reuse_segments': ('BOOLEAN', {'default': True, 'tooltip': 'Reuse the unchanged finished segments of '
                                                                      'earlier runs of this film (resume, re-take).'}),
        }, 'optional': {
            'segment_seeds': ('STRING', {'default': '', 'tooltip': 'Other seeds for some segments, e.g. "3:1234, '
                                                                  '5:99"; the following segments are re-sampled.'}),
            'lossless_master': ('BOOLEAN', {'default': True, 'tooltip': 'Keep film_lossless.mkv (FFV1 + PCM).'}),
            'control_patch': ('MODEL_PATCH', {'tooltip': 'Fun ControlNet Union (ModelPatchLoader), needed when the '
                                                         'film has depth controls.'}),
        }, 'hidden': {'prompt': 'PROMPT', 'unique_id': 'UNIQUE_ID'}}

    RETURN_TYPES = ('STRING', 'STRING', 'STRING')
    RETURN_NAMES = ('Film MP4', 'Run folder', 'Status')
    FUNCTION = 'render'
    CATEGORY = 'MiniMax H3/CyTools Film'
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')  # always runs; unchanged segments are reused from disk

    @torch.inference_mode()
    def render(self, model, clip, vae, audio_vae, finite_plan, sampler, sigmas, seed=42, continue_audio_latent=True,
               ref_image_size='match', film_name='film', reuse_segments=True, segment_seeds='', lossless_master=True,
               control_patch=None, prompt=None, unique_id=None):
        director, finite_module = timeline_director()
        finite = dict(finite_module._require_finite_plan(finite_plan))
        if finite_module._finite_locked_audio_asset(finite) is not None or finite_module._finite_video_audio_muted(finite):
            raise ValueError('The film sampler generates its own audio; remove locked soundtracks or muted video '
                             "audio, or use Timeline Director's Finite Segment Sampler for those.")
        count = int(finite['segment_count'])
        finite['segment_overlaps'] = list(finite.get('segment_overlaps') or [finite['overlap_frames']] * count)
        if len(finite['segment_overlaps']) != count or len(finite['prompts']) != count:
            raise ValueError('Inconsistent segment plan.')
        steps = finite_module.drift_control_step_count(sigmas)
        selflift = finite_module._selflift_settings(steps, finite.get('second_pass_model', ''),
                                                    finite.get('second_pass_high_steps')) if finite.get('second_pass') else None
        if any(finite.get('cytools_controls') or []):
            if control_patch is None:
                raise ValueError('This film has depth controls: connect a Fun ControlNet Union model patch '
                                 '(ModelPatchLoader) to control_patch, or export it without depth control.')
            if 'MiniMaxH3FunControlNetApply' not in nodes.NODE_CLASS_MAPPINGS:
                raise RuntimeError('This ComfyUI has no MiniMaxH3FunControlNetApply node.')
        engine = ComfyEngine(finite_module, finite, model, clip, vae, audio_vae, sampler, sigmas,
                             bool(continue_audio_latent), ref_image_size, selflift, director, control_patch)
        shared = {'engine': engine_signature(prompt, unique_id), 'refImageSize': ref_image_size,
                  'sigmas': [round(float(s), 6) for s in sigmas.flatten().tolist()], 'selflift': selflift,
                  'pack': 1}

        def notify(event):
            text = ' '.join(f'{k}={v}' for k, v in event.items())
            print(f'[CyH3Film] {text}', flush=True)
            try:
                from server import PromptServer
                server = PromptServer.instance
                server.send_sync('cytools_h3_film', dict(event, node=unique_id,
                                                         prompt_id=getattr(server, 'last_prompt_id', None)),
                                 server.client_id)
            except Exception:
                pass

        output_root = Path(folder_paths.get_output_directory())
        result = render_film(engine, output_root=output_root, film_name=film_name, seed=int(seed),
                             segment_seeds=segment_seeds, reuse=bool(reuse_segments), master=bool(lossless_master),
                             continue_audio=bool(continue_audio_latent), shared=shared,
                             interrupt=mm.throw_exception_if_processing_interrupted, notify=notify)
        run = result['run']
        status = (f'{count} segments, {result["frames"]} frames ({result["frames"] / 24:.2f} s); '
                  f'{result["reused"]} reused from an earlier run, {count - result["reused"]} sampled. Folder: {run}')
        subfolder = run.relative_to(output_root).as_posix()
        videos = [{'filename': result['film'].name, 'subfolder': subfolder, 'type': 'output'}]
        if result['lossless'] is not None:
            videos.append({'filename': result['lossless'].name, 'subfolder': subfolder, 'type': 'output'})
        return {'ui': {'videos': videos, 'text': [status]}, 'result': (str(result['film']), str(run), status)}


NODE_CLASS_MAPPINGS = {'CyH3FilmPlan': CyH3FilmPlan, 'CyH3FilmSampler': CyH3FilmSampler}
NODE_DISPLAY_NAME_MAPPINGS = {'CyH3FilmPlan': 'CyTools H3 Film Plan', 'CyH3FilmSampler': 'CyTools H3 Film Sampler (disk)'}
