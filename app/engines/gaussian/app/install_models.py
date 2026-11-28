"""Explicit local installation, pinned upstream files and checksums."""
from pathlib import Path
import hashlib,json,subprocess,sys,urllib.request
from depth_adapter import ROOT,MODELS,REVISION,MODEL_REVISION,SHA256,SIZE,WEIGHT,SOURCE
INPAINT_REPO='stable-diffusion-v1-5/stable-diffusion-inpainting'
INPAINT_REV='8a4288a76071f7280aedbdb3253bdb9e9d5d84bb'
INPAINT=MODELS/'sd15-inpainting'

def install_depth():
    from cytools_core.shared_installation import InstallationStorage
    storage=InstallationStorage(ROOT);storage.apply_environment()
    if not (SOURCE/'.git').is_dir():
        SOURCE.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','--filter=blob:none','https://github.com/DepthAnything/Video-Depth-Anything.git',str(SOURCE)],check=True)
    subprocess.run(['git','-C',str(SOURCE),'checkout','--detach',REVISION],check=True)
    result=storage.download('https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/'+MODEL_REVISION+'/video_depth_anything_vits.pth',sha256=SHA256,size=SIZE)
    print(result,flush=True)
    source=Path(result['path'])
    import shutil
    WEIGHT.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,WEIGHT)
    with WEIGHT.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA256:raise ValueError('Model checksum mismatch')

def install_inpaint():
    import truststore; truststore.inject_into_ssl()
    from huggingface_hub import snapshot_download
    snapshot_download(INPAINT_REPO,revision=INPAINT_REV,local_dir=INPAINT,
        allow_patterns=['model_index.json','*/config.json','scheduler/*.json','tokenizer/*','feature_extractor/*.json','*/*.fp16.safetensors'])
    data=json.load(urllib.request.urlopen('https://huggingface.co/api/models/'+INPAINT_REPO+'/revision/'+INPAINT_REV+'?blobs=true'))
    verified=[]
    for entry in data['siblings']:
        path=INPAINT/entry['rfilename']; lfs=entry.get('lfs')
        if path.is_file() and lfs:
            with path.open('rb') as stream:
                actual=hashlib.file_digest(stream,'sha256').hexdigest()
            if actual!=lfs['sha256']: raise ValueError('Model checksum mismatch: '+entry['rfilename'])
            verified.append({'file':entry['rfilename'],'sha256':actual,'size':path.stat().st_size})
    (INPAINT/'verified.json').write_text(json.dumps({'repository':INPAINT_REPO,'revision':INPAINT_REV,'files':verified},indent=2),encoding='utf-8')

if __name__=='__main__':
    from installation_ui import configure
    configure()
    {'depth':install_depth,'inpaint':install_inpaint}[sys.argv[1]]()

