"""Desktop side of CyTools_MiniMaxH3: connection, bridge client, media, workflows, Unreal scenes."""
import os
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
# Tests (and portable setups) point the data folder elsewhere so the user's settings,
# connections and licence confirmation are never touched.
DATA = Path(os.environ.get('CYTOOLS_H3_DATA') or ROOT / 'data')
RUNTIME = ROOT / 'runtime'
SETTINGS = DATA / 'settings'
COLAB = APP / 'colab'

# The bridge package is shared with the GPU side: one copy, imported from app/colab.
if str(COLAB) not in sys.path:
    sys.path.insert(0, str(COLAB))
