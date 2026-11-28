"""Pinned catalogue of the MiniMax H3 files the bridge can install.

The files are the ComfyUI repackaging of the official weights (Comfy-Org/MiniMax-H3),
pinned to one revision with the size and SHA-256 that Hugging Face publishes for each
LFS object. Every file inherits the MiniMax H3 Community License: the bridge refuses to
download anything until the person running it has confirmed they are entitled to use
the weights where the GPU runs (see LICENSE_NOTICE).
"""

REPOSITORY = 'Comfy-Org/MiniMax-H3'
REVISION = 'bf92c4091e333e69b8ca1998e0a669f15cb0832b'
OFFICIAL_REPOSITORY = 'MiniMaxAI/MiniMax-H3'
OFFICIAL_REVISION = '42ed227ee7df40d41602854ae760620d6eb651fe'
LICENSE_NAME = 'MiniMax H3 Community License Agreement'
LICENSE_URL = 'https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE'
LICENSE_QA_URL = 'https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/QA-about-License.md'
LICENSE_APPLICATION_URL = 'https://platform.minimax.io/h3-license'
LICENSE_NOTICE = (
    'The MiniMax H3 Community License grants rights only within its Applicable Territory, '
    'which excludes the European Union, the United Kingdom, the Republic of Korea and the '
    'United States of America. Using the weights from an excluded territory, or on a machine '
    'located in one (Google Colab machines usually run in the United States), requires a '
    'separate licence from MiniMax. Commercial products must display "MiniMax H3". Distilling '
    'another model on H3 outputs is prohibited.')

_ROWS = (
    ('diffusion_models/minimax_h3_fl2va_bf16.safetensors', 66280487368, '907d4add438438ec1544f5240c3b38532ed934fe6be75677a6bbda2a6fdd6182'),
    ('diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors', 34038892334, '7ad4c73e6e378b822ffd1629f27f632d3787d95f5e468e3af958f98c58df96a5'),
    ('diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors', 40225724176, 'a32572fb90b5508b201ec7c2eddcc184b13ddfd3c6f6d2cf06a0b46535d541b4'),
    ('diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors', 20958205608, '12944c1f7791637e7de12208aef04da82bd26b95271b1b47d817364315ade993'),
    ('diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors', 20970379616, 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'),
    ('diffusion_models/minimax_h3_ref2va_bf16.safetensors', 66280487368, 'e32c54c1a7b4f5f397f195cea267ccb18806303bb665678c4bee60953bdf3026'),
    ('diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors', 34038894550, '9eef934046a0671bc8a5daf87100705e1478419c574cfde70c50fbe6885f76a9'),
    ('diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors', 40225724176, '37c0da793e20ca735272ec2be655f08a2e10f97a3ec8fdfb40f5b39a736ed6fe'),
    ('diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors', 20958205608, 'f86f2f79ebd2d76eb8eeb46091e83982e6ff51d255747e7b16e92834b392b8e9'),
    ('diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors', 20970379616, '9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779'),
    ('loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors', 1956192992, 'c396a9a06f58399e9df9754b18299818d84a2ddd371724ba48fe4a41221437dc'),
    ('loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors', 1956193000, '2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e'),
    ('loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors', 1956193000, '5b9ab5ade15d0775676d01a907268a69a1468dc6033b3b0d3ded5502f3ebb84c'),
    ('model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_bf16.safetensors', 8382288792, 'cd48bdc11b1f1a3b934746c898d25123754b335c13d37d5c421f8373079282b4'),
    ('model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors', 4531220608, '890af58bb350f0c2f6c409b1c67ea8f4196654297d037769b72de1e6f504c612'),
    ('model_patches/minimax_h3_fun_controlnet_union_pruned_bf16.safetensors', 4222169456, '57fe1e64928a63a55e3cd4586b55cd5d0eb4980648b6f31e5d9dac16fe7f1c48'),
    ('model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors', 2296635360, '9c645c0a308c8af361efd43b409710f6f8fec0db297c29503e141a84991fed0c'),
    ('text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors', 51506295256, '600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d'),
    ('text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors', 27141342152, 'bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923'),
    ('text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 15687142551, '35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6'),
    ('vae/minimax_h3_audio_vae_fp32.safetensors', 605254808, '8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48'),
    ('vae/minimax_h3_video_vae_fp16.safetensors', 5207808496, '7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522'),
    ('vae/minimax_h3_video_vae_int8_convrot.safetensors', 2811065184, '52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e'),
)

FILES = {path: {'path': path, 'size': size, 'sha256': sha256,
                'folder': path.split('/', 1)[0], 'name': path.split('/', 1)[1]}
         for path, size, sha256 in _ROWS}

# Files used by multi-segment films (CyTools H3 Film nodes + Timeline Director). They come
# from other repositories, pinned the same way. The fused turbo transformer is a community
# merge of the H3 weights, so it carries the MiniMax H3 Community License as well.
_FILM_ROWS = (
    ('diffusion_models/minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors', 20980178976,
     '4262e4e9963c553fa00016bbe83961407a4fc0a888be95fd836c8d4f2304e48b', 'MATLOWAI/minimax-h3-fused-turbo-int8-convrot',
     '8a8dffaa0cd99c6184833ae0a3b4e9b0089c17b3',
     'diffusion_models/minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors',
     'MiniMax H3 Community License (community merge: pruned Ref-Delta fused r1024 + lightx2v turbo 8-step '
     'v1.0 + Mystic v2.0 at 0.7, int8 convrot)'),
    ('latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors', 690592672,
     '043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2', 'LBH-123-AI/Minimax_h3_latent_Upscaler',
     '3f941d5d182014dd5c0a5e16330420ee2d4aa0c6',
     'minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors', 'Apache-2.0'),
)
for _path, _size, _sha, _repo, _rev, _remote, _licence in _FILM_ROWS:
    FILES[_path] = {'path': _path, 'size': _size, 'sha256': _sha, 'folder': _path.split('/', 1)[0],
                    'name': _path.split('/', 1)[1], 'repository': _repo, 'revision': _rev, 'remote': _remote,
                    'licence': _licence, 'group': 'film'}
FILM_TURBO = 'diffusion_models/minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors'
FILM_UPSCALER = 'latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors'
FILM_MODELS = ('community_turbo8', 'official')

_TRANSFORMER = {'bf16': 'bf16', 'pruned_bf16': 'pruned_bf16', 'int8': 'int8_convrot',
                'pruned_int8': 'pruned_int8_convrot', 'pruned_fp8': 'pruned_fp8_scaled'}
_TEXT_ENCODER = {'bf16': 'bf16', 'int8': 'int8_convrot', 'nvfp4': 'nvfp4_awq'}
_VIDEO_VAE = {'fp16': 'fp16', 'int8': 'int8_convrot'}
TURBO_LORAS = {
    ('fl2va', 'turbo4'): 'loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors',
    ('fl2va', 'turbo8'): 'loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors',
    ('ref2va', 'turbo4'): 'loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors',
}
AUDIO_VAE = 'vae/minimax_h3_audio_vae_fp32.safetensors'


def family(task):
    return 'ref2va' if task == 'ref2va' else 'fl2va'


def transformer(task, precision):
    return f'diffusion_models/minimax_h3_{family(task)}_{_TRANSFORMER[precision]}.safetensors'


def text_encoder(precision):
    return f'text_encoders/qwen3vl_32b_minimax_h3_{_TEXT_ENCODER[precision]}.safetensors'


def video_vae(precision):
    return f'vae/minimax_h3_video_vae_{_VIDEO_VAE[precision]}.safetensors'


def controlnet(version, int8):
    stem = 'minimax_h3_fun_controlnet_union' + ('_2.0' if version == '2.0' else '')
    return f'model_patches/{stem}_pruned_{"int8_convrot" if int8 else "bf16"}.safetensors'


def files_for_profile(profile, include_control=True, include_turbo=False):
    """Everything one hardware profile needs to run all three tasks."""
    wanted = [transformer('fl2va', profile['transformer']), transformer('ref2va', profile['transformer']),
              text_encoder(profile['text_encoder']), video_vae(profile['video_vae']), AUDIO_VAE]
    if include_control:
        wanted.append(controlnet('2.0', profile['controlnet_int8']))
    if include_turbo:
        wanted.extend(TURBO_LORAS.values())
    return [FILES[path] for path in wanted]


def url(entry):
    if entry.get('repository'):
        return f'https://huggingface.co/{entry["repository"]}/resolve/{entry["revision"]}/{entry["remote"]}'
    return f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{entry["path"]}'


def files_for_film(profile, model='community_turbo8', second_pass=True, precision=None, depth_control=True):
    """What a film needs: its transformer, the profile's text encoder and VAEs, the upscaler."""
    precision = precision or {}
    wanted = [FILM_TURBO if model == 'community_turbo8' else
              transformer('ref2va', precision.get('transformer') or profile['transformer']),
              text_encoder(precision.get('text_encoder') or profile['text_encoder']),
              video_vae(precision.get('video_vae') or profile['video_vae']), AUDIO_VAE]
    if second_pass:
        wanted.append(FILM_UPSCALER)
    if depth_control:
        wanted.append(controlnet('2.0', profile.get('controlnet_int8', False)))
    return [FILES[path] for path in wanted]


def _apply_overrides():
    """A weights revision staged in the Tool travels in overrides.json inside the notebook."""
    import json
    import os
    global REVISION
    try:
        with open(os.path.join(os.path.dirname(__file__), 'overrides.json'), encoding='utf-8') as handle:
            weights = (json.load(handle) or {}).get('weights')
    except (OSError, ValueError):
        return
    if not weights:
        return
    REVISION = weights['revision']
    for path, values in weights.get('files', {}).items():
        if path in FILES and not FILES[path].get('repository'):
            FILES[path].update(size=int(values['size']), sha256=values['sha256'])


_apply_overrides()
