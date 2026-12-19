"""MIT. Export the infrastructure v1 kit (Blender) and run the UE import + material author script headless; check its marker.

    .venv/Scripts/python.exe tools/ue_lock.py --label infra -- .venv/Scripts/python.exe tools/run_author_infrastructure_v1.py
"""
from tt_paths import BLENDER, UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLENDER = str(BLENDER)
log = ROOT / 'Saved/Logs/author_infrastructure_v1.log'
b = subprocess.run([BLENDER, '-b', '--factory-startup', '--disable-autoexec', '--python', str(ROOT / 'tools/infrastructure_kit_v1_blender.py'), '--',
                    str(ROOT / 'Saved/AssetStaging/infrastructure_v1')], cwd=ROOT, capture_output=True, text=True, timeout=1200)
print('blender', b.returncode, 'INF_KIT_DONE' in b.stdout)
if b.returncode or 'INF_KIT_DONE' not in b.stdout:
    print(b.stdout[-3000:], b.stderr[-3000:]); raise SystemExit(1)
cmd = [str(UE_EDITOR_CMD), str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript',
       '-script=' + (ROOT / 'tools/author_infrastructure_v1.py').as_posix(), '-unattended', '-nosound', '-noxgeshadercompile', '-d3d12',
       '-AllowCommandletRendering', '-RenderOffscreen', '-abslog=' + log.as_posix()]
code = subprocess.run(cmd, cwd=ROOT, timeout=5400, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
text = log.read_text(errors='replace')
bad = [l for l in text.splitlines() if '.uasset:' not in l and any(s in l for s in ('TRUTHTRACKS_INFRASTRUCTURE_V1_FAILED', 'Failed to compile Material', '[SM6] ', 'error X', 'Traceback', 'error:'))]
print('exit', code, 'authored', 'TRUTHTRACKS_INFRASTRUCTURE_V1_AUTHORED' in text)
print('\n'.join(l for l in text.splitlines() if 'TRUTHTRACKS_INF_MESH' in l or 'TRUTHTRACKS_INF_SCAN' in l))
print('\n'.join(bad[:60]))
raise SystemExit(0 if code == 0 and 'TRUTHTRACKS_INFRASTRUCTURE_V1_AUTHORED' in text and not bad else 1)
