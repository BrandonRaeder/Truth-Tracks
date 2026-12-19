"""MIT. Generate the facades v1 meshes (Blender, headless) and run the UE import + material author script (one UE job);
checks the authoring marker and material compile errors.

    .venv/Scripts/python.exe tools/ue_lock.py --label facades -- .venv/Scripts/python.exe tools/run_author_facades_v1.py [--skip-blender]
"""
from tt_paths import BLENDER, UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLENDER = str(BLENDER)
if '--skip-blender' not in sys.argv:
    p = subprocess.run([BLENDER, '-b', '--factory-startup', '--python', str(ROOT / 'tools/facades_v1_blender.py'), '--',
                        str(ROOT / 'Saved/AssetStaging/facades_v1')], cwd=ROOT, capture_output=True, text=True, timeout=900)
    print('\n'.join(l for l in p.stdout.splitlines() if l.startswith('FAC_')))
    if p.returncode or 'FAC_DONE' not in p.stdout:
        print(p.stdout[-3000:], p.stderr[-3000:]); raise SystemExit(1)
log = ROOT / 'Saved/Logs/author_facades_v1.log'
cmd = [str(UE_EDITOR_CMD), str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript',
       '-script=' + (ROOT / 'tools/author_facades_v1.py').as_posix(), '-unattended', '-nosound', '-noxgeshadercompile', '-d3d12',
       '-AllowCommandletRendering', '-RenderOffscreen', '-abslog=' + log.as_posix()]
code = subprocess.run(cmd, cwd=ROOT, timeout=5400, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
text = log.read_text(errors='replace')
bad = [l for l in text.splitlines() if '.uasset:' not in l and any(s in l for s in ('TRUTHTRACKS_FACADES_V1_FAILED', 'Failed to compile Material', '[SM6] ', 'error X', 'Traceback', 'error:', 'UNBOUND_SLOT'))]
print('exit', code, 'authored', 'TRUTHTRACKS_FACADES_V1_AUTHORED' in text)
print('\n'.join(l for l in text.splitlines() if 'TRUTHTRACKS_FAC_MESH' in l))
print('\n'.join(bad[:60]))
raise SystemExit(0 if code == 0 and 'TRUTHTRACKS_FACADES_V1_AUTHORED' in text and not bad else 1)
