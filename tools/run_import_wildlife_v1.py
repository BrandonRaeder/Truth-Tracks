"""MIT. Run the wildlife v1 import headless (procedural CC0 animals, VAT) (one UE job; wrap with tools/ue_lock.py) and check its markers."""
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = ROOT / 'Saved/Logs/import_wildlife_v1.log'
cmd = [str(UE_EDITOR_CMD), str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript',
       '-script=' + (ROOT / 'tools/import_wildlife_v1.py').as_posix(), '-unattended', '-nosound', '-NullRHI', '-abslog=' + log.as_posix()]
code = subprocess.run(cmd, cwd=ROOT, timeout=14400, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
text = log.read_text(errors='replace')
print('exit', code, 'progress', text.count('TRUTHTRACKS_WILDLIFE_MESH'), 'done', 'TRUTHTRACKS_WILDLIFE_IMPORT_DONE' in text)
print('\n'.join(l[:400] for l in text.splitlines() if 'TRUTHTRACKS_WILDLIFE_IMPORT_FAILED' in l or 'Traceback' in l or 'Error:' in l)[:4000])
for l in text.splitlines():
    if 'TRUTHTRACKS_WILDLIFE_IMPORT_DONE' in l: print(l[l.index('TRUTHTRACKS'):])
raise SystemExit(0 if code == 0 and 'TRUTHTRACKS_WILDLIFE_IMPORT_DONE' in text else 1)
