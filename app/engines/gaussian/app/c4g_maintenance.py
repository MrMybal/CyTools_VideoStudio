"""Explicit pinned C4G installation, using the Tool's private Python."""
import json,shutil,subprocess,sys
from c4g_backend import ROOT,MODEL,SOURCE,COMMIT,REVISION,SHA,SIZE,status,verify
def run(*args):subprocess.run([str(a) for a in args],check=True)
def main():
    from cytools_core.shared_installation import InstallationStorage
    storage=InstallationStorage(ROOT);storage.apply_environment()
    action=sys.argv[1]
    if action=='model':
        if '--accept-license' not in sys.argv:raise ValueError('Read the C4G CC-BY-NC-4.0 model license first.')
        if MODEL.is_file():verify();print('C4G verified');return
        result=storage.download(f'https://huggingface.co/mungyeom011/T4GS/resolve/{REVISION}/t4gs.ckpt',sha256=SHA,size=SIZE,license_accepted=True)
        if not result.get('path'):raise RuntimeError(str(result))
        MODEL.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(result['path'],MODEL.with_suffix('.installing'))
        MODEL.with_suffix('.installing').replace(MODEL);verify()
    elif action=='runtime':
        if not SOURCE.exists():
            run('git','clone','https://github.com/cvlab-kaist/C4G.git',SOURCE)
            run('git','-C',SOURCE,'checkout','--detach',COMMIT)
        actual=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
        if actual!=COMMIT:raise RuntimeError('Existing C4G source revision differs; preserved without overwrite.')
        run(sys.executable,'-m','pip','install','--no-deps','-r',ROOT/'app/requirements-c4g-lock.txt')
        run(sys.executable,'-c',f'import sys; sys.path.insert(0,{str(SOURCE)!r}); from src.model.encoder import get_encoder; print("C4G imports OK")')
    elif action=='status':
        print(json.dumps(status(),indent=2))
        if MODEL.is_file():verify();print('C4G official SHA256 verified')
    else:raise ValueError('Unknown C4G maintenance action')
if __name__=='__main__':main()
