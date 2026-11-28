"""Lightweight C4G operation, no model imports in the application."""
import hashlib,json,sys,threading
from pathlib import Path
from cytools_core import CyToolError
from cytools_core.workers import ProcessWorker
ROOT=Path(__file__).resolve().parents[1]
from depth_adapter import MODELS
MODEL=MODELS/'c4g/t4gs.ckpt'
SOURCE=ROOT/'runtime/sources/c4g'
COMMIT='bf7014a6461a03e9226ed6077013d13db0139050'
REVISION='d75ad3b1b364afff1e078ce44782619cbc828670'
SHA='d4341ac4cf8214eba19792def02102d65442484ef14e7bce954662b4196310b1'
SIZE=4055309594
def status():
    return dict(source_present=(SOURCE/'src/model/encoder/encoder_vggt.py').is_file(),model_present=MODEL.is_file(),
        model_size_valid=MODEL.is_file() and MODEL.stat().st_size==SIZE,model_path=str(MODEL),
        license='CC-BY-NC-4.0',source='https://github.com/cvlab-kaist/C4G',revision=COMMIT,
        validation='Experimental; checkpoint is verified before inference.')
def verify():
    if not MODEL.is_file():raise CyToolError('ModelMissing','Install C4G weights from Installation.')
    with MODEL.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise CyToolError('ModelInvalid','C4G checkpoint checksum mismatch.')
def estimate(p,b=None,m=None):
    source=Path(p.get('video_file',''))
    return dict(ramBytes=12*1024**3,vramBytes={str(p.get('gpu_index',0)):int((8+.5*p.get('context_frames',8))*1024**3)},
        diskBytes=(source.stat().st_size if source.is_file() else 0)+256*1024**2+p.get('max_frames',240)*2048*56,cpuThreads=p.get('cpu_threads',4))
def register(runtime):
    worker=ProcessWorker([sys.executable,str(ROOT/'app/c4g_worker.py')],cwd=ROOT/'app',idle_timeout=86400)
    runtime.register_worker('c4g-worker',worker)
    def generate(context,p):
        if not status()['source_present']:raise CyToolError('RuntimeMissing','Install C4G runtime from Installation.')
        context.progress(0,currentStep='Verifying C4G checkpoint');verify();context.cancellation.check()
        context.path('outputs/.keep').write_text('')
        finished=threading.Event()
        def monitor():
            while not finished.wait(.25):
                try:
                    state=json.loads(context.path('progress.json').read_text())
                    context.progress(state['percent'],currentStep=state['step'])
                except (OSError,ValueError,KeyError):pass
        thread=threading.Thread(target=monitor,daemon=True);thread.start()
        try:result=worker.run(context,{**p,'checkpoint_path':str(MODEL),'checkpoint_sha256':SHA,'source_revision':COMMIT})
        finally:finished.set();thread.join()
        if not result.get('ok'):raise CyToolError(result.get('code','C4GFailed'),result.get('message','C4G failed'),recoverable=True)
        return result['outputs']
    runtime.register('generate_c4g_video',generate,estimate=estimate)
    runtime.register('c4g_status',lambda c,p:status())
