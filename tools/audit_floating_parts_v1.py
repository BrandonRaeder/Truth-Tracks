"""MIT. Count OSM building:part volumes that start above the ground with nothing beneath them ("floating parts"), in the
core buildings (massing_v1 parts; the outline counts as support unless massing_v1.replaces_outline) and in the context
features ring (data/context_features/*.json records; parents replaced by parts are absent there).

A part with min_height_m > 0.5 is supported when the union of the footprints of the volumes that reach up to its base
(top >= min - 1 m, base < min) covers >= 50 % of its footprint. Same rule as the native grounding in
TruthSimulation.cpp / TruthContextFeatures.cpp (floating parts are extended down to the ground there).

    .venv/Scripts/python.exe tools/audit_floating_parts_v1.py [scenes ...] [--report reports/buildings/floating_parts_v1.json]
"""
import argparse
import json
import sys
from pathlib import Path

import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]


def poly(ring):
    try:
        p = Polygon([q[:2] for q in ring]).buffer(0)
        return p if not p.is_empty else None
    except Exception:
        return None


def floating(vols):
    """vols: list of (id, polygon, base_m, top_m) -> ids of floating volumes."""
    out = []
    geoms = [v[1] for v in vols]
    tree = shapely.STRtree(geoms) if geoms else None
    for i, (vid, p, lo, hi) in enumerate(vols):
        if lo <= .5 or p is None:
            continue
        sup = [geoms[k] for k in tree.query(p) if k != i and vols[k][2] < lo and vols[k][3] >= lo - 1.0]
        cov = unary_union(sup).intersection(p).area / max(p.area, 1e-6) if sup else 0.0
        if cov < .5:
            out.append(vid)
    return out


LIGHT = {'roof', 'canopy', 'carport', 'bridge', 'balcony', 'gallery', 'veranda', 'porch', 'awning', 'corridor', 'passageway'}


def core(scene):
    n = 0; ids = []; left = []
    for b in scene.get('buildings') or []:
        m = b.get('massing_v1') or {}
        parts = m.get('parts') or []
        if not parts:
            continue
        vols = []
        if not m.get('replaces_outline'):
            vols.append((b['id'], poly(b['footprint']), 0.0, float(b.get('height_m') or 0)))
        for p in parts:
            mn = float((p.get('massing_part_v1') or {}).get('min_height_m') or 0)
            vols.append((p['id'], poly(p['footprint']), mn, mn + float(p.get('height_m') or 0)))
        f = floating(vols); n += len(f); ids += f
        for p in parts:   # native grounding (TruthFloatingParts.h AddCoreParts): base >= 3 m and not a light part
            mn = float((p.get('massing_part_v1') or {}).get('min_height_m') or 0)
            if p['id'] in f and not (mn >= 3 and str((p.get('tags') or {}).get('building:part', '')).lower() not in LIGHT):
                left.append(p['id'])
    return n, ids, left


def context(scene):
    feat = ((scene.get('surroundings') or {}).get('features') or {}).get('file')
    if not feat or not (ROOT / feat).exists():
        return None, [], []
    d = json.loads((ROOT / feat).read_text(encoding='utf-8'))
    vols = []; elig = {}
    for r in d.get('buildings') or []:
        elig[r['id']] = bool(r.get('parent_id')) and float(r.get('min_height_m') or 0) >= 5
        rings = r.get('wall_rings') or []
        if not rings:
            continue
        vols.append((r['id'], poly(rings[0]), float(r.get('min_height_m') or 0), float(r.get('height_m') or 0)))
    f = floating(vols)
    return len(f), f, [i for i in f if not elig.get(i)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('scenes', nargs='*'); ap.add_argument('--report', type=Path)
    a = ap.parse_args()
    paths = [Path(s) for s in a.scenes] or sorted((ROOT / 'data/scenes').glob('*_classes_v3*.json'))
    rows = []
    for p in paths:
        if p.suffix != '.json' or p.name.endswith('.roads.json'):
            continue
        s = json.loads(p.read_text(encoding='utf-8'))
        nc, ic, lc = core(s); nx, ix, lx = context(s)
        rows.append(dict(scene=p.stem, core_floating=nc, core_floating_after=len(lc), core_ids=ic[:20], core_left=lc[:20],
                         context_floating=nx, context_floating_after=None if nx is None else len(lx), context_ids=ix[:20], context_left=lx[:20]))
        print(json.dumps(rows[-1])[:300], flush=True)
    tot = dict(scenes=len(rows), scenes_with_floating=sum(1 for r in rows if r['core_floating'] or r['context_floating']),
               core_floating=sum(r['core_floating'] for r in rows), context_floating=sum(r['context_floating'] or 0 for r in rows),
               scenes_with_floating_after=sum(1 for r in rows if r['core_floating_after'] or r['context_floating_after']),
               core_floating_after=sum(r['core_floating_after'] for r in rows), context_floating_after=sum(r['context_floating_after'] or 0 for r in rows))
    print(json.dumps(tot))
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text(json.dumps(dict(totals=tot, scenes=rows), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
