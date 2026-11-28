"""Run 4DAnyone maintenance with its own Python; never alter the Tool UI runtime."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    python=ROOT/'runtime/4danyone-python/Scripts/python.exe'
    if not python.is_file():raise SystemExit('Install runtime/4danyone-python first; see Docs/4DAnyone.md.')
    raise SystemExit(subprocess.call([str(python),str(ROOT/'app/four_d_anyone.py'),*sys.argv[1:]],cwd=ROOT))
