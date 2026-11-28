"""Lightweight SHARP adapter and resource planning. No AI/UI imports."""
from pathlib import Path
import json,math,sys,threading
from cytools_core import CyToolError
from cytools_core.workers import ProcessWorker
ROOT=Path(__file__).resolve().parents[1]
from depth_adapter import MODELS
MODEL=MODELS/'sharp/sharp_2572gikvuh.pt'
PYTHON=ROOT/'runtime/sharp-python'/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')
COUNT=1179648

from sharp_plan import frame_plan

def status():
    return dict(runtime_installed=PYTHON.is_file(),model_present=MODEL.is_file(),model_path=str(MODEL),runtime_path=str(PYTHON),
                model_valid_size=MODEL.is_file() and MODEL.stat().st_size==2809738232,
                validation='CUDA inference validated on RTX 3090; dependencies and selected weights are checked again on generation.',
                license='Apple ML Research Model License; research use only',source='https://github.com/apple-aiml-research/ml-sharp')

def selected_frame_count(p):
    import cv2
    source=Path(p.get('video_file',''))
    if not source.is_file():return int(p.get('max_frames',240))
    cap=cv2.VideoCapture(str(source))
    try:
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        indices,_=frame_plan(total,fps,p.get('start_seconds',0),p.get('duration_seconds',2),p.get('sampling_fps',0),p.get('max_frames',240))
        return len(indices)
    except (ValueError,OverflowError):return int(p.get('max_frames',240))
    finally:cap.release()


def estimate(p,b=None,m=None):
    count=selected_frame_count(p)
    source=Path(p.get('video_file',''))
    source_bytes=source.stat().st_size if source.is_file() else 0
    return dict(ramBytes=12*1024**3,vramBytes={str(p.get('gpu_index',0)):10*1024**3},
                diskBytes=source_bytes+512*1024**2+count*COUNT*(112 if p.get('export_ply',False) else 56)+COUNT*88,
                cpuThreads=p.get('cpu_threads',4))


def resource_error(runtime,p):
    """Explain actual shortages without bypassing the runtime reservations."""
    import shutil
    need=estimate(p);capacity=runtime.ledger.snapshot()['capacity'];messages=[]
    disk_free=min(capacity.get('diskBytes',0),shutil.disk_usage(runtime.root).free)
    for label,required,available in [('Disk',need['diskBytes'],disk_free),('RAM',need['ramBytes'],capacity.get('ramBytes',0))]:
        if required>available:messages.append(f'{label}: {required/1e9:.2f} GB required / {available/1e9:.2f} GB available')
    for gpu,required in need['vramBytes'].items():
        available=capacity.get('vramBytes',{}).get(gpu,0)
        if required>available:messages.append(f'GPU {gpu} VRAM: {required/1e9:.2f} GB required / {available/1e9:.2f} GB available')
    return '; '.join(messages)

def register(runtime):
    worker=ProcessWorker([str(PYTHON),str(ROOT/'app/sharp_worker.py')],cwd=ROOT/'app',idle_timeout=86400)
    runtime.register_worker('sharp-video',worker)
    def generate(context,p):
        if not PYTHON.is_file():raise CyToolError('RuntimeMissing','Install the private SHARP runtime from Installation.')
        checkpoint=Path(p.get('checkpoint_path') or MODEL)
        if not checkpoint.is_file():raise CyToolError('ModelMissing','Install SHARP weights from Installation or select compatible local weights.')
        context.path('outputs/.keep').write_text('')
        finished=threading.Event()
        def monitor():
            while not finished.wait(.25):
                try:
                    state=json.loads(context.path('progress.json').read_text())
                    context.progress(state['percent'],currentStep=state['step'])
                except (OSError,ValueError,KeyError):pass
        watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
        try:result=worker.run(context,{**p,'checkpoint_path':str(checkpoint.resolve())})
        finally:finished.set();watcher.join()
        if not result.get('ok'):raise CyToolError(result.get('code','SharpFailed'),result.get('message','SHARP failed'),recoverable=True)
        return result['outputs']
    runtime.register('generate_sharp_video',generate,estimate=estimate)
    runtime.register('sharp_status',lambda c,p:status())
