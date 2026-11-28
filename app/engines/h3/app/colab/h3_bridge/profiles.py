"""Choose weights and ComfyUI memory flags for the GPU that Colab actually handed out.

H3 is a 33B transformer with a 32B text encoder, so the right file set depends on the
card: bf16 fits only on 80-96 GB cards, the pruned int8 build (21 GB) is what makes an
A100 40 GB practical, and the nvfp4 text encoder (15.7 GB) runs on any CUDA card. The
int8 "convrot" kernels come from comfy-kitchen and need a CUDA 13 PyTorch; without it the
fp8-scaled build is used instead (upcast on the fly on cards without native fp8).

Every choice can be overridden per request (`precision`) or for the whole session
(`--profile`), because the user decides the trade-off; `auto` only picks the default.
"""

PROFILES = {
    # name: min VRAM (GiB), transformer, text encoder, video VAE, ControlNet int8, ComfyUI flags
    'xl': dict(min_vram=88, transformer='pruned_bf16', text_encoder='int8', video_vae='fp16',
               controlnet_int8=False, flags=['--highvram'], short_edge=768, max_duration=15.0),
    'large': dict(min_vram=70, transformer='pruned_bf16', text_encoder='nvfp4', video_vae='fp16',
                  controlnet_int8=False, flags=[], short_edge=768, max_duration=15.0),
    'medium': dict(min_vram=36, transformer='pruned_int8', text_encoder='nvfp4', video_vae='int8',
                   controlnet_int8=True, flags=[], short_edge=768, max_duration=15.0),
    'small': dict(min_vram=20, transformer='pruned_int8', text_encoder='nvfp4', video_vae='int8',
                  controlnet_int8=True, flags=['--reserve-vram', '1.5'], short_edge=544, max_duration=10.0),
    'tiny': dict(min_vram=0, transformer='pruned_fp8', text_encoder='nvfp4', video_vae='int8',
                 controlnet_int8=True, flags=['--lowvram'], short_edge=544, max_duration=6.0),
}
ORDER = ('xl', 'large', 'medium', 'small', 'tiny')


def int8_supported(torch_cuda, compute_capability):
    """comfy-kitchen's int8 convrot kernels: CUDA 13 wheels on Ampere or newer."""
    try:
        major = int(str(torch_cuda or '0').split('.')[0])
    except ValueError:
        major = 0
    return major >= 13 and compute_capability >= (8, 0)


def choose(vram_gib, torch_cuda='', compute_capability=(8, 0), override='auto'):
    name = override if override in PROFILES else next(n for n in ORDER if vram_gib >= PROFILES[n]['min_vram'])
    profile = dict(PROFILES[name], name=name)
    notes = []
    if not int8_supported(torch_cuda, compute_capability):
        if profile['transformer'] in ('int8', 'pruned_int8'):
            profile['transformer'] = 'pruned_fp8'
            notes.append('int8 convrot needs PyTorch CUDA 13 on Ampere+: using the fp8-scaled transformer.')
        if profile['video_vae'] == 'int8':
            profile['video_vae'] = 'fp16'
        if profile['text_encoder'] == 'int8':
            profile['text_encoder'] = 'nvfp4'
        profile['controlnet_int8'] = False
    if name in ('small', 'tiny'):
        notes.append(f'{vram_gib:.0f} GiB is below what H3 was built for: short edge {profile["short_edge"]} px '
                     f'and at most {profile["max_duration"]:.0f} s are recommended, and weights are streamed '
                     'from system RAM.')
    profile['notes'] = notes
    return profile


def resolve_precision(request_precision, profile):
    """Per-request overrides fall back to the session profile."""
    return {
        'transformer': request_precision.get('transformer') if request_precision.get('transformer', 'auto') != 'auto' else profile['transformer'],
        'text_encoder': request_precision.get('text_encoder') if request_precision.get('text_encoder', 'auto') != 'auto' else profile['text_encoder'],
        'video_vae': request_precision.get('video_vae') if request_precision.get('video_vae', 'auto') != 'auto' else profile['video_vae'],
    }
