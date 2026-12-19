"""MIT. Prepare port v1 (scene key `port_v1`) for prepared scenes (tools/port_v1.py, docs/PORT_V1.md).

    .venv/Scripts/python.exe tools/prepare_port_v1.py data/scenes/<scene>.json [...] [--seed N] [--dry-run]
        [--report reports/port_v1/prepare_<name>.json] [--no-ports]

Reads the scene's own OSM extract, water polygons / levels, terrain (bathymetry), buildings, roads, imagery and nDSM;
writes only the port_v1 key through tools/scene_io_v1.update_scene_keys (atomic, stale-input checked). Deterministic per
(seed, OSM element); generative for any location. --seed (or env TT_PORT_SEED) changes berth occupancy, vessel sizes,
crane poses, stack heights and colours. --no-ports (or env TT_PORTS=0) removes the key instead (runtime switch:
-TTNoPorts / TT_PORTS=0).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import port_v1 as port  # noqa: E402
from scene_io_v1 import key_hashes, update_scene_keys  # noqa: E402

INPUTS = ('buildings', 'roads', 'terrain', 'source', 'origin', 'radius_m', 'coast', 'water_surfaces')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--seed', type=int, default=int(os.environ.get('TT_PORT_SEED', '0') or 0))
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-ports', action='store_true', default=os.environ.get('TT_PORTS') == '0')
    ap.add_argument('--report', default='')
    a = ap.parse_args()
    summary = []
    for sp in a.scenes:
        p = Path(sp); t0 = time.time()
        scene = json.loads(p.read_text(encoding='utf-8'))
        row = dict(scene=str(p).replace('\\', '/'), seed=a.seed)
        if a.no_ports:
            if 'port_v1' in scene and not a.dry_run:
                update_scene_keys(p, {}, remove=('port_v1',)); row['removed'] = True
            print(json.dumps(row)); summary.append(row); continue
        before = key_hashes(scene, [k for k in INPUTS if k in scene])
        out, why = port.generate(scene, a.seed)
        row['seconds'] = round(time.time() - t0, 1)
        if out is None:
            row['skipped'] = why; print(json.dumps(row)); summary.append(row); continue
        row.update(out['counts'])
        row['terminals'] = [{k: t[k] for k in ('key', 'kind', 'area_m2', 'ships', 'sts_cranes')} | {'yard': t['yard'], 'info': t['info'],
                            'quay_runs': [{k: q[k] for k in ('length_m', 'depth_m')} for q in t['quay_runs']]} for t in out['terminals']]
        if not a.dry_run:
            current = json.loads(p.read_text(encoding='utf-8'))
            if key_hashes(current, [k for k in INPUTS if k in current]) != before:
                raise SystemExit(f'{p.name}: inputs changed while generating; re-run')
            update_scene_keys(p, {'port_v1': out}); row['written'] = True
        print(json.dumps({k: v for k, v in row.items() if k != 'terminals'}))
        for t in row['terminals']:
            print('  ', json.dumps({k: t[k] for k in ('key', 'kind', 'area_m2', 'ships', 'sts_cranes')}), json.dumps(t['yard'])[:200])
        summary.append(row)
    if a.report:
        r = ROOT / a.report; r.parent.mkdir(parents=True, exist_ok=True)
        r.write_text(json.dumps(summary, indent=1, default=str), encoding='utf-8')


if __name__ == '__main__':
    main()
