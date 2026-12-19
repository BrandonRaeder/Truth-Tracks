"""MIT. Run the traffic v2 vehicle Unreal import (always wrap in ue_lock):

    .venv/Scripts/python.exe tools/ue_lock.py --label traffic2veh -- .venv/Scripts/python.exe tools/run_import_vehicles_v2.py [--only Id,Id]
"""
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import argparse
import datetime
import json
import os
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'Saved/AssetStaging/vehicles_v2'
EDITOR = str(UE_EDITOR_CMD)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only'); a = ap.parse_args()
    ids = a.only.split(',') if a.only else sorted(p.parent.name for p in STAGE.glob('V2_*/manifest.json'))
    shared = STAGE / '_shared'; shared.mkdir(parents=True, exist_ok=True)
    Image.new('RGBA', (4, 4), (255, 255, 255, 255)).save(shared / 'white.png')
    Image.new('RGB', (4, 4), (128, 128, 255)).save(shared / 'flat_normal.png')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
    log = ROOT / 'Saved/Logs' / f'vehicles_v2_import_{stamp}.log'
    env = os.environ.copy(); env['TT_VEHICLES_V2_IDS'] = ','.join(ids)
    cmd = [EDITOR, str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript', '-script=' + (ROOT / 'tools/import_vehicles_v2_unreal.py').as_posix(),
           '-AllowCommandletRendering', '-RenderOffscreen', '-unattended', '-nosound', '-nosplash', '-noxgeshadercompile', '-abslog=' + log.as_posix()]
    code = subprocess.run(cmd, cwd=ROOT, env=env, timeout=5400).returncode
    text = log.read_text(errors='replace') if log.exists() else ''
    results = {}
    for i in ids:
        f = STAGE / i / 'unreal_import.json'
        results[i] = json.loads(f.read_text())['passed'] if f.exists() and f'TT_VEHICLE_V2_IMPORTED {i} ' in text else False
    passed = code == 0 and 'TT_VEHICLE_V2_IMPORT_DONE ok=True' in text and all(results.values())
    report = dict(passed=passed, exit_code=code, log=log.relative_to(ROOT).as_posix(), results=results)
    (ROOT / 'reports/traffic').mkdir(parents=True, exist_ok=True)
    (ROOT / 'reports/traffic/vehicles_v2_import.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
