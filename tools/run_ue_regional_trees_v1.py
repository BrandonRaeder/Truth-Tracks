"""MIT. Run the regional trees v1 UE steps headless in sequence: import -> CanopyV1 author -> verify.

Always inside ONE lock call:
  .venv/Scripts/python.exe tools/ue_lock.py --label regional_trees -- .venv/Scripts/python.exe tools/run_ue_regional_trees_v1.py [--skip-import]
"""
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UE = str(UE_EDITOR_CMD)
STEPS = [('import_regional_trees_v1', 'TRUTHTRACKS_REGIONAL_IMPORT_DONE'), ('author_regional_trees_v1', 'TRUTHTRACKS_REGIONAL_CV1_DONE'),
         ('verify_regional_trees_v1', 'TRUTHTRACKS_REGIONAL_VERIFY_DONE')]


def main():
    steps = STEPS[1:] if '--skip-import' in sys.argv else STEPS
    for script, marker in steps:
        log = ROOT / f'Saved/Logs/{script}.log'
        cmd = [UE, str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript', '-script=' + (ROOT / f'tools/{script}.py').as_posix(),
               '-unattended', '-nosound', '-NullRHI', '-abslog=' + log.as_posix()]
        code = subprocess.run(cmd, cwd=ROOT, timeout=7200, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
        text = log.read_text(errors='replace')
        lines = [l[:400] for l in text.splitlines() if 'TRUTHTRACKS_REGIONAL' in l or 'Traceback' in l]
        print(f'== {script}: exit {code}, marker {marker in text}')
        print('\n'.join(lines[-40:]))
        if marker not in text:
            raise SystemExit(f'{script} failed; see {log}')


if __name__ == '__main__':
    main()
