"""MIT. Prepare industrial v1 (scene key `industrial_v1`) for prepared scenes (tools/industrial_v1.py, docs/INDUSTRIAL_V1.md).

    .venv/Scripts/python.exe tools/prepare_industrial_v1.py data/scenes/newloc_alice_classes_v3_lanes_v1.json [...] [--dry-run]
        [--only tanks,parking,...] [--report reports/industrial/prepare_<name>.json]

Reads the scene's own OSM extract (scene.source), buildings, roads, terrain and imagery; writes only the industrial_v1 key
through tools/scene_io_v1.update_scene_keys (atomic, stale-input checked: buildings / roads / terrain / source must be
unchanged since they were read). Deterministic per OSM element id; generative for any location.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import industrial_v1 as ind  # noqa: E402
from scene_io_v1 import key_hashes, update_scene_keys  # noqa: E402

INPUTS = ('buildings', 'roads', 'terrain', 'source', 'origin', 'radius_m')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('--report', default='')
    a = ap.parse_args()
    only = set(x for x in a.only.split(',') if x) or None
    summary = []
    for sp in a.scenes:
        p = Path(sp)
        t0 = time.time()
        scene = json.loads(p.read_text(encoding='utf-8'))
        before = key_hashes(scene, [k for k in INPUTS if k in scene])
        out, why = ind.generate(scene, only)
        row = dict(scene=str(p).replace('\\', '/'), seconds=round(time.time() - t0, 1))
        if out is None:
            row['skipped'] = why
            print(json.dumps(row)); summary.append(row); continue
        row.update(out['counts']); row['notes'] = out['notes']; row['replaced_buildings'] = len(out['replaced_buildings'])
        row['roof_overrides'] = len(out['roof_overrides']); row['timings_s'] = out['timings_s']
        if not a.dry_run:
            current = json.loads(p.read_text(encoding='utf-8'))
            now = key_hashes(current, [k for k in INPUTS if k in current])
            if now != before:
                raise SystemExit(f'{p.name}: inputs changed while generating; re-run')
            update_scene_keys(p, {'industrial_v1': out})
            row['written'] = True
        print(json.dumps({k: v for k, v in row.items() if k != 'notes'}))
        summary.append(row)
    if a.report:
        r = ROOT / a.report; r.parent.mkdir(parents=True, exist_ok=True)
        r.write_text(json.dumps(summary, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
