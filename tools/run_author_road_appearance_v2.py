"""MIT. Run the traffic v2 road appearance + signal mesh author script headless (one UE job) and check its marker.

    .venv/Scripts/python.exe tools/ue_lock.py --label traffic2 -- .venv/Scripts/python.exe tools/run_author_road_appearance_v2.py
"""
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
log = ROOT / 'Saved/Logs/author_road_appearance_v2.log'
cmd = [str(UE_EDITOR_CMD), str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript',
       '-script=' + (ROOT / 'tools/author_road_appearance_v2.py').as_posix(), '-unattended', '-nosound', '-noxgeshadercompile', '-d3d12',
       '-AllowCommandletRendering', '-RenderOffscreen', '-abslog=' + log.as_posix()]
code = subprocess.run(cmd, cwd=ROOT, timeout=5400, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
text = log.read_text(errors='replace')
bad = [l for l in text.splitlines() if '.uasset:' not in l and any(s in l for s in ('TRUTHTRACKS_ROAD_APPEARANCE_V2_FAILED', 'Failed to compile Material', '[SM6] ', 'error X', 'Traceback', 'error:'))]
print('exit', code, 'authored', 'TRUTHTRACKS_ROAD_APPEARANCE_V2_AUTHORED' in text)
print('\n'.join(l for l in text.splitlines() if 'TRUTHTRACKS_SIGNAL_MESH' in l))
print('\n'.join(bad[:60]))
raise SystemExit(0 if code == 0 and 'TRUTHTRACKS_ROAD_APPEARANCE_V2_AUTHORED' in text and not bad else 1)
