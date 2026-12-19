"""MIT. Run the building typology v1 author script headless (one UE job) and check its marker."""
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'tools'))
from run_coastal_optical_checks import processes
assert not processes(), 'Unreal already running'
log = ROOT / 'Saved/Logs/author_building_typology_v1.log'
cmd = [str(UE_EDITOR_CMD), str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript',
       '-script=' + (ROOT / 'tools/author_building_typology_v1.py').as_posix(), '-unattended', '-nosound', '-noxgeshadercompile', '-d3d12', '-AllowCommandletRendering', '-RenderOffscreen', '-abslog=' + log.as_posix()]
code = subprocess.run(cmd, cwd=ROOT, timeout=5400, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
text = log.read_text(errors='replace')
bad = [l for l in text.splitlines() if '.uasset:' not in l and any(s in l for s in ('TRUTHTRACKS_BUILDING_TYPOLOGY_V1_FAILED', 'Failed to compile Material', '[SM6] ', 'error X', 'Traceback'))]
print('exit', code, 'authored', 'TRUTHTRACKS_BUILDING_TYPOLOGY_V1_AUTHORED' in text); print('\n'.join(bad[:40]))
raise SystemExit(0 if code == 0 and 'TRUTHTRACKS_BUILDING_TYPOLOGY_V1_AUTHORED' in text and not bad else 1)
