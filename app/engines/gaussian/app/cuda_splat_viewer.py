"""CUDA scene-only renderer with a bounded LRU cache. No SHARP model loading."""
import bisect,math,time
from collections import OrderedDict
import numpy as np
from splat_viewer import SplatRenderer
class CudaSplatRenderer(SplatRenderer):
    def _loop(self):
        cache=OrderedDict();used=0
        try:
            from compute_env import configure
            configure()
            import torch
            from gsplat import rasterization
            import gsplat.cuda._backend as backend
            if backend._C is None:
                import importlib.util
                from pathlib import Path
                extension=Path(__file__).resolve().parents[1]/'runtime/extensions/gsplat_cuda/gsplat_cuda.pyd'
                if extension.is_file():
                    spec=importlib.util.spec_from_file_location('gsplat_cuda',extension)
                    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                    backend._C=module
            torch.set_num_threads(4)
            device=torch.device('cuda',self.meta.get('gpu_index',0));torch.cuda.set_device(device)
            free,_=torch.cuda.mem_get_info(device)
            budget=min(3*1024**3,max(0,free-3*1024**3))
            if budget<128*1024**2:raise RuntimeError('Insufficient free VRAM for the CUDA viewer. Close other GPU tasks.')
            records=self.sequence['frames'] if self.sequence else [None]
            self.cache_bytes=0
            with torch.inference_mode():
                while not self.closed.is_set():
                    started=time.perf_counter()
                    with self.lock:
                        width,height=self.size;t=self.time;limit=self.limit
                        view=np.eye(4,dtype=np.float32);view[:3,:3]=np.diag([1,-1,-1])@self.camera.basis.T;view[:3,3]=-view[:3,:3]@self.camera.eye
                    index=max(0,min(len(records)-1,bisect.bisect_right(self.sequence_times,t*self.meta['duration_seconds'])-1)) if self.sequence else 0
                    if index not in cache:
                        record=records[index]
                        a=np.fromfile(self.path.parent/record['data'],dtype='<f4').reshape(-1,14) if record else self.data[:,:14]
                        if not np.isfinite(a).all():raise ValueError('Non-finite scene values')
                        size=a.shape[0]*56
                        if size>budget:raise RuntimeError('Scene exceeds the CUDA viewer cache budget.')
                        while cache and used+size>budget:
                            _,old=cache.popitem(last=False);used-=old[1];del old
                        tensors=tuple(torch.from_numpy(np.ascontiguousarray(a[:,s])).to(device) for s in (slice(0,3),slice(6,10),slice(3,6),13,slice(10,13)))
                        cache[index]=(tensors,size);used+=size;self.cache_bytes=used
                        del tensors,a
                    cache.move_to_end(index)
                    arrays=cache[index][0];step=max(1,math.ceil(len(arrays[0])/limit))
                    if step>1:arrays=tuple(x[::step].contiguous() for x in arrays)
                    intrinsics=self.meta.get('intrinsics',{})
                    focal=intrinsics.get('focal_px',height/(2*math.tan(math.radians(45)/2)))*height/intrinsics.get('height',height)
                    k=np.array([[focal,0,width*.5],[0,focal,height*.5],[0,0,1]],np.float32)
                    rendered,_,_=rasterization(*arrays,torch.from_numpy(view[None]).to(device),torch.from_numpy(k[None]).to(device),width,height,packed=False,sh_degree=None,render_mode='RGB')
                    self.frame=(rendered[0].clamp(0,1)*255).byte().cpu().numpy();self.sequence_index=index
                    del arrays,rendered
                    self.closed.wait(max(0.,1/60-(time.perf_counter()-started)))
                    self.fps=1/max(.001,time.perf_counter()-started)
        except Exception as exc:
            self.error=str(exc)
        finally:
            cache.clear()
            if 'torch' in locals():torch.cuda.empty_cache()
    def close(self):
        self.closed.set();self.thread.join()
