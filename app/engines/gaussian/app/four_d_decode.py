"""Job-local low-memory decode and recovery; does not change upstream defaults."""
from contextlib import contextmanager
from pathlib import Path
from fractions import Fraction
import json, logging, time

TILE_SIZE = (32, 24)
TILE_STRIDE = (16, 12)

def tile_count(height, width):
    count = 0
    for h in range(0, height, TILE_STRIDE[0]):
        if h-TILE_STRIDE[0] >= 0 and h-TILE_STRIDE[0]+TILE_SIZE[0] >= height: continue
        for w in range(0, width, TILE_STRIDE[1]):
            if w-TILE_STRIDE[1] >= 0 and w-TILE_STRIDE[1]+TILE_SIZE[1] >= width: continue
            count += 1
    return count

@contextmanager
def bounded_decode(workspace):
    import torch
    from safetensors.torch import save_file
    from fdanyone.model.vae import VaeExecutor
    from video_analysis import progress
    workspace=Path(workspace)
    recovery=workspace/'outputs/decode-recovery'
    original_decode=VaeExecutor._decode_view
    original_publish=VaeExecutor.publish_targets
    state={'views':1,'started':0,'finished':0}
    def publish(self, latents, output_dir, fps):
        recovery.mkdir(parents=True,exist_ok=True)
        temporary=recovery/'target-latents.tmp'
        save_file({'latents':latents.detach().cpu().contiguous()},str(temporary))
        temporary.replace(recovery/'target-latents.safetensors')
        (recovery/'decode.json').write_text(json.dumps({'fps':str(fps),'shape':list(latents.shape),'tile_size':TILE_SIZE,'tile_stride':TILE_STRIDE,'complete':False},indent=2))
        state.update(views=len(latents),started=0,finished=0)
        logging.getLogger('fdanyone').info('Saved target latents before tiled decode: %s',recovery)
        progress(workspace,70,'Generated latents saved; starting tiled video decode')
        result=original_publish(self,latents,output_dir,fps)
        metadata=json.loads((recovery/'decode.json').read_text())
        metadata['complete']=True
        (recovery/'decode.json').write_text(json.dumps(metadata,indent=2))
        return result
    def decode(model, latent, device):
        state['started']+=1
        view=state['started']; count=tile_count(*latent.shape[-2:]); done=0
        raw_decode=model.model.decode
        def tile(*args,**kwargs):
            nonlocal done
            started=time.monotonic()
            progress(workspace,70+24*(view-1+done/count)/state['views'],f'Decoding view {view}/{state["views"]}, tile {done+1}/{count}')
            result=raw_decode(*args,**kwargs)
            done+=1
            logging.getLogger('fdanyone').info('Decoded view %d tile %d/%d in %.2fs',view,done,count,time.monotonic()-started)
            return result
        model.model.decode=tile
        try:
            batched=latent.unsqueeze(0).to(dtype=torch.bfloat16,device='cpu')
            result=model.tiled_decode(batched,device,TILE_SIZE,TILE_STRIDE)
            state['finished']+=1
            return result
        finally:
            model.model.decode=raw_decode
    VaeExecutor._decode_view=staticmethod(decode)
    VaeExecutor.publish_targets=publish
    try: yield
    finally:
        VaeExecutor._decode_view=staticmethod(original_decode)
        VaeExecutor.publish_targets=original_publish
