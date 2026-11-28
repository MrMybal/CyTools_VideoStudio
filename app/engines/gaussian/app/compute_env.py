from pathlib import Path
import os, subprocess
ROOT=Path(__file__).resolve().parents[1]
def configure():
    from installation_ui import configure as storage
    storage()
    os.environ.setdefault('TORCH_EXTENSIONS_DIR',str(ROOT/'runtime/extensions'))
    os.environ.setdefault('MAX_JOBS','4')
    if os.name=='nt' and not os.environ.get('DISTUTILS_USE_SDK'):
        vs=Path(os.environ.get('ProgramFiles(x86)',r'C:\Program Files (x86)'))/'Microsoft Visual Studio/Installer/vswhere.exe'
        if vs.is_file():
            location=subprocess.check_output([str(vs),'-latest','-products','*','-requires','Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],text=True).strip()
            batch=Path(location)/'VC/Auxiliary/Build/vcvars64.bat'
            if batch.is_file():
                output=subprocess.check_output('cmd.exe /d /s /c ""'+str(batch)+'" -vcvars_ver=14.38 >nul && set"',text=True)
                for line in output.splitlines():
                    if '=' in line:
                        key,value=line.split('=',1)
                        if key: os.environ[key]=value
                os.environ['DISTUTILS_USE_SDK']='1'
                os.environ['MSSdk']='1'
