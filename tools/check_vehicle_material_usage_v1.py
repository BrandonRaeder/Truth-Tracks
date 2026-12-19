"""MIT. Assert (or --fix) the usage flags of every runtime vehicle catalog material (one headless UE job; wrap in ue_lock):

    .venv/Scripts/python.exe tools/ue_lock.py --label loadfix -- .venv/Scripts/python.exe tools/check_vehicle_material_usage_v1.py [--fix]

--fix backs up Content/Vehicles/**/Materials/*.uasset (+ the paint templates) to Saved/Backups/vehicle_usage_<stamp> first.
Report: reports/traffic/vehicle_material_usage_v1.json (exit 0 only when every material passes).
"""
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import argparse
import datetime
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITOR = str(UE_EDITOR_CMD)
REPORT = ROOT / 'reports/traffic/vehicle_material_usage_v1.json'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fix', action='store_true'); a = ap.parse_args()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
    if a.fix:
        backup = ROOT / 'Saved/Backups' / f'vehicle_usage_{stamp}'
        for f in (ROOT / 'Content/Vehicles').rglob('*.uasset'):
            if 'Materials' in f.parts or f.parent.name == 'Paint':
                d = backup / f.relative_to(ROOT); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, d)
        print('backup', backup)
    log = ROOT / 'Saved/Logs' / f'vehicle_material_usage_{stamp}.log'
    env = os.environ.copy(); env['TT_VEHICLE_USAGE_MODE'] = 'fix' if a.fix else 'check'; env['TT_VEHICLE_USAGE_REPORT'] = str(REPORT)
    REPORT.unlink(missing_ok=True)
    cmd = [EDITOR, str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript', '-script=' + (ROOT / 'tools/vehicle_material_usage_v1_unreal.py').as_posix(),
           '-unattended', '-nosound', '-nosplash', '-noxgeshadercompile', '-AllowCommandletRendering', '-RenderOffscreen', '-abslog=' + log.as_posix()]
    code = subprocess.run(cmd, cwd=ROOT, env=env, timeout=5400, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors='replace') if log.exists() else ''
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {'passed': False}
    passed = code == 0 and 'TT_VEHICLE_USAGE_DONE passed=True' in text and report.get('passed') and 'TT_VEHICLE_USAGE_FAILED' not in text
    print(json.dumps(dict(passed=bool(passed), exit_code=code, log=log.relative_to(ROOT).as_posix(), materials_checked=report.get('materials_checked'),
                          fixed=len(report.get('fixed_base_materials') or []), failures=(report.get('failures') or [])[:10])))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
