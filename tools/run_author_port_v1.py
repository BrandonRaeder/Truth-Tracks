"""MIT. Run the port v1 mesh import (tools/author_port_v1.py) headless (one UE job) and check its marker.

    .venv/Scripts/python.exe tools/ue_lock.py --label port_assets -- .venv/Scripts/python.exe tools/run_author_port_v1.py
"""
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = ROOT / 'Saved/Logs/author_port_v1.log'
cmd = [str(UE_EDITOR_CMD), str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript',
       '-script=' + (ROOT / 'tools/author_port_v1.py').as_posix(), '-unattended', '-nosound', '-noxgeshadercompile', '-d3d12',
       '-AllowCommandletRendering', '-RenderOffscreen', '-abslog=' + log.as_posix()]
code = subprocess.run(cmd, cwd=ROOT, timeout=3600, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
text = log.read_text(errors='replace')
bad = [l for l in text.splitlines() if '.uasset:' not in l and any(s in l for s in ('TRUTHTRACKS_PORT_V1_FAILED', 'TRUTHTRACKS_PORT_UNBOUND_SLOT', 'Traceback'))]
print('exit', code, 'authored', 'TRUTHTRACKS_PORT_V1_AUTHORED' in text)
print('\n'.join(l for l in text.splitlines() if 'TRUTHTRACKS_PORT_MESH' in l))
print('\n'.join(bad[:40]))
raise SystemExit(0 if code == 0 and 'TRUTHTRACKS_PORT_V1_AUTHORED' in text and not bad else 1)
