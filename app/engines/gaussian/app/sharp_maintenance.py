"""Explicit SHARP installation and diagnostics; private Python, pinned source."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys
from sharp_backend import ROOT,MODEL,PYTHON,status
COMMIT='aed6527499ef91cba3b54c18d49a870f25947190'
SHA='94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d'
SIZE=2809738232
URL='https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt'
def verify():
    with MODEL.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('SHARP weight checksum mismatch.')
    return True
def run(*args):subprocess.run([str(x) for x in args],check=True)
def main():
    from cytools_core.shared_installation import InstallationStorage
    storage=InstallationStorage(ROOT);storage.apply_environment()
    action=sys.argv[1]
    if action=='model':
        if '--accept-license' not in sys.argv:raise ValueError('Read and accept the Apple model license in Installation first.')
        if MODEL.is_file():
            try:verify();print('SHARP checkpoint verified');return
            except ValueError:pass
        result=storage.download(URL,sha256=SHA,size=SIZE,license_accepted=True);print(result,flush=True)
        if result.get('state') in ('AccessRequired','LicenseAcceptanceRequired') or not result.get('path'):raise RuntimeError(str(result))
        MODEL.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(result['path'],MODEL.with_suffix('.installing'));MODEL.with_suffix('.installing').replace(MODEL);verify()
    elif action=='runtime':
        source=ROOT/'runtime/sources/ml-sharp'
        if not source.exists():
            source.parent.mkdir(parents=True,exist_ok=True)
            run('git','clone','--filter=blob:none','https://github.com/apple/ml-sharp.git',source)
            run('git','-C',source,'checkout','--detach',COMMIT)
        current=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
        if current!=COMMIT:raise RuntimeError('Existing SHARP source differs from the validated revision; it was not overwritten.')
        uv=os.environ.get('VIDEOSTUDIO_UV') or shutil.which('uv') or ''
        if not Path(uv).is_file():raise RuntimeError('uv is missing. Install uv before repairing the private SHARP runtime.')
        if not PYTHON.is_file():
            os.environ['UV_PYTHON_INSTALL_DIR']=str(ROOT/'runtime/interpreters')
            os.environ['UV_CACHE_DIR']=str(ROOT/'runtime/uv-cache')
            run(uv,'venv','--managed-python','--python','3.12',PYTHON.parent.parent)
        run(uv,'pip','install','--python',PYTHON,'torch==2.8.0','torchvision==0.23.0','--index-url','https://download.pytorch.org/whl/cu128')
        run(uv,'pip','install','--python',PYTHON,'-r',ROOT/'app/requirements-sharp-lock.txt','-e',source)
    elif action=='status':
        print(json.dumps(status(),indent=2),flush=True)
        if MODEL.is_file():verify();print('Official checkpoint SHA256 verified',flush=True)
        if PYTHON.is_file():run(PYTHON,'-c','import torch,cv2; from sharp.models import create_predictor; print("torch",torch.__version__,"CUDA",torch.cuda.is_available())')
    else:raise ValueError('Unknown maintenance action')
if __name__=='__main__':main()
