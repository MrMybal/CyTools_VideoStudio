from pathlib import Path
import json,sys,threading
from installation_ui import configure
configure()
from cytools_core import Runtime,load_manifest,CyToolError
from cytools_core.workers import ProcessWorker
from cytools_core.transports.cli import run_cli
ROOT=Path(__file__).resolve().parents[1]

def create_runtime(data_dir,**options):
    runtime=Runtime(load_manifest(ROOT/'app/CyTool.json'),data_dir,**options)
    runtime.configure_inputs(ROOT/'data/inputs',fields={'analyze_video':['video_file'],'reconstruct_scene':['video_file'],'generate_four_d_views':['video_file'],'generate_sharp_video':['video_file'],'generate_c4g_video':['video_file']})
    worker=ProcessWorker([sys.executable,str(ROOT/'app/worker.py')],cwd=ROOT/'app',idle_timeout=86400)
    runtime.register_worker('video-gaussian',worker)
    def dispatch(operation):
        def handler(context,parameters):
            source=Path(parameters['video_file'])
            if source.suffix.lower() not in ('.mp4','.mov','.mkv','.avi'):raise CyToolError('InvalidVideo','Supported video extensions: MP4, MOV, MKV, AVI.')
            if source.stat().st_size>4*1024**3:raise CyToolError('InputTooLarge','Maximum video size is 4 GiB.')
            context.path('outputs/.keep').write_text('',encoding='utf-8')
            done=threading.Event()
            def monitor():
                while not done.wait(.5):
                    try:
                        state=json.loads((Path(context.workspace)/'progress.json').read_text('utf-8'))
                        context.progress(state['percent'],currentStep=state['step'])
                    except (OSError,ValueError):pass
            thread=threading.Thread(target=monitor,daemon=True);thread.start()
            try:response=worker.run(context,{**parameters,'_operation':operation})
            finally:done.set();thread.join()
            if not response.get('ok'):raise CyToolError(response.get('code','PipelineFailed'),response.get('message','Worker failed'),recoverable=True)
            return response['outputs']
        return handler
    def estimate(parameters,backend,model):
        from presets import resolve
        parameters=resolve(parameters)
        frames=parameters.get('sequence_max_frames',1500) if parameters.get('temporal_representation')=='sequence' and parameters.get('scene_mode')!='static' else parameters.get('max_frames',48);res=parameters.get('target_resolution',640)
        return {'ramBytes':int(2*1024**3+frames*res*res*24),'diskBytes':int(5*1024**3+frames*res*res*64),
            'vramBytes':{str(parameters.get('gpu_index',0)):int(6*1024**3+parameters.get('gaussian_count',50000)*800+(res*res*24 if parameters.get('temporal_representation')=='sequence' else frames*res*res*24))},'cpuThreads':parameters.get('cpu_threads',4)}
    runtime.register('analyze_video',dispatch('analyze_video'))
    runtime.register('reconstruct_scene',dispatch('reconstruct_scene'),estimate=estimate)
    def diagnose(context,parameters):
        import importlib.metadata
        from depth_adapter import state
        from install_models import INPAINT
        return {'components':{name:importlib.metadata.version(name) for name in ('torch','gsplat','pycolmap','opencv-python-headless','diffusers')},
            'depth':state(),'completion':{'state':'AvailableForVerification' if (INPAINT/'verified.json').is_file() else 'NotInstalled','path':str(INPAINT)},
            'limitations':['Fixed-camera geometry and unseen completion are hypotheses.','Dynamic deformation is experimental; no validated articulated 4D reconstruction.','Quest headset not validated.']}
    runtime.register('backend_status',diagnose)
    four_python=ROOT/'runtime/4danyone-python/Scripts/python.exe' if sys.platform=='win32' else ROOT/'runtime/4danyone-python/bin/python'
    four_worker=ProcessWorker([str(four_python),str(ROOT/'app/four_d_anyone.py')],cwd=ROOT/'app',idle_timeout=86400)
    runtime.register_worker('4danyone-worker',four_worker)
    def four_dispatch(operation):
        def handler(context,parameters):
            if not four_python.is_file():raise CyToolError('RuntimeMissing','Install the private 4DAnyone runtime first.')
            context.path('outputs/.keep').write_text('')
            done=threading.Event()
            def monitor():
                while not done.wait(.5):
                    try:
                        state=json.loads((Path(context.workspace)/'progress.json').read_text('utf-8'))
                        context.progress(state['percent'],currentStep=state['step'])
                    except (OSError,ValueError):pass
            thread=threading.Thread(target=monitor,daemon=True);thread.start()
            try:result=four_worker.run(context,{**parameters,'_operation':operation})
            finally:done.set();thread.join()
            if not result.get('ok'):raise CyToolError(result.get('code','FourDAnyoneFailed'),result.get('message','4DAnyone failed'),recoverable=True)
            return result['outputs']
        return handler
    runtime.register('generate_four_d_views',four_dispatch('generate_four_d_views'),
        estimate=lambda p,b,m:{'ramBytes':16*1024**3,'diskBytes':max(10*1024**3,p['views_per_layer']*len(p['layer_pitches'])*121*704*1280*6),'vramBytes':{str(gpu):int((21.75 if p['views_per_layer']*len(p['layer_pitches'])<=6 else 22.5)*1024**3) for gpu in p['gpu_ids']}})
    runtime.register('four_d_anyone_status',four_dispatch('four_d_anyone_status'))
    from sharp_backend import register as register_sharp
    register_sharp(runtime)
    from c4g_backend import register as register_c4g
    register_c4g(runtime)
    from cytools_core.shared_installation import register_operations
    register_operations(runtime,ROOT)
    return runtime
if __name__=='__main__':
    argv=sys.argv[1:]
    if '--data-dir' not in argv:argv=['--data-dir',str(ROOT/'data/jobs'),*argv]
    raise SystemExit(run_cli(create_runtime,argv))

