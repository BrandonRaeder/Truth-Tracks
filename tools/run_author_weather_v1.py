"""MIT. Run tools/author_weather_v1.py headless (one UE job; wrap with tools/ue_lock.py) and check its marker."""
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = ROOT / 'Saved/Logs/author_weather_v1.log'
cmd = [str(UE_EDITOR_CMD), str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript',
       '-script=' + (ROOT / 'tools/author_weather_v1.py').as_posix(), '-unattended', '-nosound', '-noxgeshadercompile', '-d3d12',
       '-AllowCommandletRendering', '-RenderOffscreen', '-abslog=' + log.as_posix()]
code = subprocess.run(cmd, cwd=ROOT, timeout=3600, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
text = log.read_text(errors='replace')
bad = [l for l in text.splitlines() if 'Traceback' in l or (('Weather' in l or 'LogPython: Error' in l) and any(s in l for s in ('Failed to compile', '[SM6] ', 'error X', 'Error')))]
ok = code == 0 and 'TRUTHTRACKS_WEATHER_V1_AUTHORED' in text and not bad
print('exit', code, 'authored', 'TRUTHTRACKS_WEATHER_V1_AUTHORED' in text); print('\n'.join(bad[:40]))
raise SystemExit(0 if ok else 1)
