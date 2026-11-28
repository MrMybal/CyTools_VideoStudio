"""Private 4DAnyone installation and protocol worker, never imported by Core."""
from pathlib import Path
import json,sys,os,hashlib,logging,traceback
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'runtime/sources/4DAnyone'
MODELS=Path(os.getenv('VIDEOSTUDIO_GAUSSIAN_MODELS') or ROOT/'data/models')/'4danyone'
GVHMR=SOURCE/'third_party/GVHMR'
PYTHON=ROOT/'runtime/4danyone-python/Scripts/python.exe' if os.name=='nt' else ROOT/'runtime/4danyone-python/bin/python'

def setup():
    import truststore
    truststore.inject_into_ssl()
    sys.path.insert(0,str(SOURCE))
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
    os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS','1')
    # Upstream uses file symlinks. Same-volume hardlinks support normal Windows users.
    import fdanyone.download as download
    original=download._ensure_link
    def link(source,destination):
        try:original(source,destination)
        except OSError as exc:
            if os.name!='nt' or getattr(exc,'winerror',None)!=1314:raise
            source=Path(source).resolve();destination=Path(destination)
            destination.parent.mkdir(parents=True,exist_ok=True)
            os.link(source,destination)
    download._ensure_link=link

def status():
    from fdanyone.assets import MODEL_FILES,BIREFNET_FILES,BIREFNET_DIR,SMPLX_MODEL,HF_REVISION
    missing=[str(x) for x in MODEL_FILES if not (MODELS/x).is_file()]
    missing += [str(Path(BIREFNET_DIR)/x) for x in BIREFNET_FILES if not (MODELS/BIREFNET_DIR/x).is_file()]
    smplx=(MODELS/SMPLX_MODEL).is_file()
    verification=ROOT/'data/settings/4danyone-assets.json'
    verified=verification.is_file()
    import torch
    gpu={'available':torch.cuda.is_available(),'torch':torch.__version__,'cuda':torch.version.cuda}
    if gpu['available']:gpu.update(name=torch.cuda.get_device_name(0),total_bytes=torch.cuda.get_device_properties(0).total_memory)
    return {'state':'AccessRequired' if not smplx else ('ModelsMissing' if missing else ('VerificationRequired' if not verified else ('InstalledUnvalidated' if gpu['available'] else 'CUDAUnavailable'))),
        'smplx_present':smplx,'public_models_missing':missing,'verified_manifest':str(verification) if verified else '',
        'model_revision':HF_REVISION,'gpu':gpu,'access_url':'https://smpl-x.is.tue.mpg.de/',
        'required_file':str(MODELS/SMPLX_MODEL),'inference_validated':False,'reconstruction_4dgs_available':False}

def download_public():
    from fdanyone.assets import MODEL_FILES,HF_REPO_ID,HF_REVISION,BIREFNET_FILES,BIREFNET_REPO_ID,BIREFNET_REVISION
    from huggingface_hub import HfApi,hf_hub_download
    records=[]
    for repo,revision,names,directory in [(HF_REPO_ID,HF_REVISION,MODEL_FILES,MODELS),(BIREFNET_REPO_ID,BIREFNET_REVISION,BIREFNET_FILES,MODELS/'birefnet')]:
        info=HfApi().model_info(repo,revision=revision,files_metadata=True)
        items={f.rfilename:f for f in info.siblings}
        for name in names:
            print('Downloading / verifying '+name,flush=True)
            entry=items[name]
            path=Path(hf_hub_download(repo_id=repo,revision=revision,filename=name,local_dir=directory))
            with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            expected=getattr(entry.lfs,'sha256',None) if entry.lfs else None
            if path.stat().st_size!=entry.size or (expected and digest!=expected):raise ValueError('Model verification failed: '+name)
            if not expected:
                gitdigest=hashlib.sha1(b'blob '+str(path.stat().st_size).encode()+b'\0'+path.read_bytes()).hexdigest()
                if gitdigest!=entry.blob_id:raise ValueError('Source verification failed: '+name)
            records.append({'repository':repo,'revision':revision,'file':name,'sizeBytes':entry.size,'sha256':digest})
    from fdanyone.download import create_classic_gvhmr_links
    create_classic_gvhmr_links(MODELS,GVHMR,require_smplx=False)
    dest=ROOT/'data/settings/4danyone-assets.json';dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(records,indent=2),encoding='utf-8')
    return {'verified_files':len(records)}

def inference_arguments(p,workspace):
    names=('views_per_layer','layer_pitches','start_yaw','yaw_span','enable_rcp','enable_tcr','enable_turbo','gpu_ids','attention_backend','start_time','seed')
    return dict(target_fps='auto' if p['preserve_source_fps'] else p['target_fps'],video_path=p['video_file'],output_dir=str(Path(workspace)/'outputs/multiview'),
        model_dir=str(MODELS),gvhmr_root=str(GVHMR),
        checkpoint_path=p.get('checkpoint_path') or None,mhr70_regressor_path=p.get('mhr70_regressor_path') or None,
        **{name:p[name] for name in names})

def perform(request):
    operation=request['parameters'].get('_operation')
    if operation=='four_d_anyone_status':return status()
    p=request['parameters'];workspace=Path(request['workspace'])
    from fdanyone.views import resolve_view_plan
    resolve_view_plan(**{k:p[k] for k in ('views_per_layer','layer_pitches','start_yaw','yaw_span','enable_rcp','enable_tcr')})
    diagnostic=status()
    if not diagnostic['smplx_present']:
        error=RuntimeError('SMPL-X required: obtain models_smplx_v1_1.zip or SMPLX_NEUTRAL.npz from https://smpl-x.is.tue.mpg.de/ and install it in the 4DAnyone panel.')
        error.code='SMPLXAccessRequired';raise error
    if diagnostic['public_models_missing'] or not diagnostic['verified_manifest']:
        error=RuntimeError('Install and verify the public 4DAnyone models in Installation before inference.')
        error.code='ModelsMissing';raise error
    if not diagnostic['gpu']['available']:raise RuntimeError('CUDA PyTorch is required by 4DAnyone.')
    class Progress(logging.Handler):
        def emit(self,record):
            if hasattr(record,'fraction'):
                from video_analysis import progress
                progress(workspace,record.fraction*100,record.getMessage())
    handler=Progress();logging.getLogger('fdanyone.progress').addHandler(handler)
    from inference import inference
    from four_d_decode import bounded_decode
    log_dir=workspace/'logs';log_dir.mkdir(parents=True,exist_ok=True)
    live_log=logging.FileHandler(log_dir/'4danyone-live.log',encoding='utf-8')
    live_log.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
    logger=logging.getLogger('fdanyone');logger.addHandler(live_log)
    try:
        with bounded_decode(workspace):
            summary=inference(**inference_arguments(p,workspace))
    finally:
        logger.removeHandler(live_log);live_log.close()
        logging.getLogger('fdanyone.progress').removeHandler(handler)
    output=workspace/'outputs/multiview'
    metadata=output/'metadata.json';cameras=output/'cameras.json'
    if not metadata.is_file() or not cameras.is_file():raise RuntimeError('4DAnyone did not return its expected output bundle.')
    videos=sorted((output/'videos').glob('*.mp4'))
    if len(videos)!=p['views_per_layer']*len(p['layer_pitches']):raise RuntimeError('Missing generated camera views.')
    return {'bundle_directory':str(output),'metadata_file':str(metadata),'cameras_file':str(cameras),
        'video_files':[str(x) for x in videos],'output_kind':'synchronized_multiview_videos',
        'navigable_scene':False,'summary':summary}

def worker():
    request=json.load(sys.stdin);protocol=os.dup(1)
    try:
        os.dup2(2,1)
        setup()
        result=perform(request)
        response={'ok':True,'outputs':result}
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        response={'ok':False,'code':getattr(exc,'code','FourDAnyoneFailed'),'message':str(exc)}
    finally:sys.stdout.flush();os.dup2(protocol,1);os.close(protocol)
    print(json.dumps(response),flush=True)

def main():
    if len(sys.argv)==1:return worker()
    setup()
    if sys.argv[1]=='status':result=status()
    elif sys.argv[1]=='download-public':result=download_public()
    elif sys.argv[1]=='install-smplx':
        from fdanyone.download import install_smplx
        result={'installed':str(install_smplx(sys.argv[2],MODELS,GVHMR))}
    else:raise ValueError('Unknown installation command')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
