"""MIT. Run the V3 scenery chain (docs/SCENERY_OVERHAUL_V3.md) on a prepare_open_imagery.py derived scene.

  python tools/run_open_imagery_chain.py data/scenes/<parent>_img1.json [--report reports/imagery_v1/<name>_chain.json]

Order: 1 prepare_surface_classes (binds in-process) -> 2 bind_surface_classes_v3 -> 3 prepare_crop_scatter_v1 ->
canopy_trees_v1 -> 3a prepare_relation_buildings_v5 -> 3c prepare_buildings_v4_heights -> 4 prepare_building_materials_v2 -> 5 prepare_building_typology_v1 ->
6 prepare_building_massing_v1 -> 6b prepare_buildings_v4_facades -> 7 prepare_roof_imagery_v1 -> 7b prepare_buildings_v5_placement. Every step runs on the derived <name>_classes_v3.json; the parent scenes are never written.
Steps 1-7 always run (doc chain). canopy_trees_v1 is mirrored: it runs only when the parent's own
<parent>_classes_v3.json carries canopy_trees_v1 (or with --all), so tree layers are not added to scenes that never had them.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
OUTPUT_KEY = {'canopy_trees_v1.py': 'canopy_trees_v1'}
STEPS = ['bind_surface_classes_v3.py', 'prepare_crop_scatter_v1.py', 'canopy_trees_v1.py', 'prepare_relation_buildings_v5.py', 'prepare_buildings_v4_heights.py',
         'prepare_building_materials_v2.py', 'prepare_building_typology_v1.py', 'prepare_building_massing_v1.py',
         'prepare_buildings_v4_facades.py', 'prepare_roof_imagery_v1.py', 'prepare_buildings_v5_placement.py']


def run(cmd, log):
    t = time.time(); p = subprocess.run([PY, *cmd], cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    log.append({'cmd': cmd, 'exit': p.returncode, 'seconds': round(time.time() - t, 1), 'tail': (p.stdout + p.stderr)[-1500:]})
    print(json.dumps({k: log[-1][k] for k in ('cmd', 'exit', 'seconds')}), flush=True)
    return p.returncode


def main():
    a = argparse.ArgumentParser(); a.add_argument('scene', type=Path); a.add_argument('--report', type=Path); a.add_argument('--all', action='store_true'); args = a.parse_args()
    scene = args.scene.resolve(); derived = scene.with_name(scene.stem + '_classes_v3.json'); log = []
    if not json.loads(scene.read_text(encoding='utf-8')).get('imagery_upgrade_v1'):
        raise SystemExit('not a prepare_open_imagery.py derived scene')
    ok = run(['tools/prepare_surface_classes.py', str(scene), '--report', str(ROOT / 'reports/imagery_v1' / (scene.stem + '_surface_classes.json')),
              '--sheet', str(ROOT / 'reports/imagery_v1' / (scene.stem + '_surface_classes.png'))], log) == 0
    meta = json.loads(scene.read_text(encoding='utf-8'))['imagery_upgrade_v1']
    sibling = ROOT / Path(meta['parent_scene']).with_name(Path(meta['parent_scene']).stem + '_classes_v3.json')
    keys = set(json.loads(sibling.read_text(encoding='utf-8')).keys()) if sibling.exists() and not args.all else None
    for step in STEPS if ok else []:
        if keys is not None and step in OUTPUT_KEY and OUTPUT_KEY[step] not in keys:
            log.append({'cmd': [step], 'skipped': 'not present in ' + sibling.name + ' (mirror)'}); continue
        run(['tools/' + step, str(derived)], log)
    report = args.report or ROOT / 'reports/imagery_v1' / (scene.stem + '_chain.json')
    report.write_text(json.dumps({'scene': str(scene.relative_to(ROOT)), 'derived': str(derived.relative_to(ROOT)),
                                  'mirrored_from': sibling.name if keys is not None else None, 'steps': log}, indent=1), encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
