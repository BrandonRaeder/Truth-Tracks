"""MIT. Street surfaces v2.1: slab-joint orientation field for GroundClassV3 paved ground (unmapped plazas, forecourts, lots).

    ground_paving_v1.py data/scenes/<scene>.json [...]

Cast-in-place concrete and slab paving are laid square to the nearest kerb or building line. For every 4 m cell of the
scene's GroundClassV3 class extent this finds the nearest OSM road centreline or building-footprint edge (segments >= 3 m)
within 60 m and stores its direction modulo 90 deg (slab grids are 90-deg symmetric), quantised so parallel / perpendicular
edges give identical values (no seam between them): R = angle / 90 deg x 255, G = 255 where an edge was found (no edge ->
no joints). Row 0 = north, like the class weights. Slab size and joint width are the regional cast-concrete priors of
tools/street_ground_v1.py (country / UN-subregion profile of the scene's street_ground_v1 key; 1.5 m x 1.5 m otherwise).
Scene files stay untouched: data/ground_paving_v1/<scene>_<sha12>.png, indexed in data/ground_paving_v1/index.json by the
sha256 of the scene's surface_classes_v3 tint (TruthGroundClass.cpp binds it only for that exact ground spec).
Nothing is location-specific.
"""
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import street_ground_v1 as SG  # noqa: E402

OUT = ROOT / 'data/ground_paving_v1'
CELL_M = 4.0
MAX_D = 60.0


def segments(scene):
    segs = []
    for r in scene.get('roads') or []:
        p = np.asarray([q[:2] for q in r.get('points') or []], float)
        segs += [(a, b) for a, b in zip(p[:-1], p[1:])]
    for b in scene.get('buildings') or []:
        p = np.asarray([q[:2] for q in b.get('footprint') or []], float)
        if len(p) > 2:
            p = np.vstack([p, p[:1]])
            segs += [(a, c) for a, c in zip(p[:-1], p[1:])]
    return [(a, b) for a, b in segs if np.hypot(*(b - a)) >= 3.0]


def slab(scene):
    prof = ((scene.get(SG.VERSION) or {}).get('region') or {})
    cls = SG.CLASSES.get(prof.get('sidewalk_concrete') or 'concrete_slab', SG.CLASSES['concrete_slab'])
    return float(cls.get('ju', 1.5)), float(cls.get('jv', 1.5)), float(cls.get('jw', .012)), prof.get('region', 'default')


def build(scene):
    spec = scene['ground_materials']['surface_classes_v3']; e = spec['extent_m']
    W = int(math.ceil((e['east_m'] - e['west_m']) / CELL_M)); H = int(math.ceil((e['north_m'] - e['south_m']) / CELL_M))
    segs = segments(scene)
    img = np.zeros((H, W, 4), np.uint8); img[..., 3] = 255
    if segs:
        lines = shapely.linestrings([[a, b] for a, b in segs])
        ang = np.array([math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 90.0 for a, b in segs])
        xs = e['west_m'] + (np.arange(W) + .5) * (e['east_m'] - e['west_m']) / W
        ys = e['north_m'] - (np.arange(H) + .5) * (e['north_m'] - e['south_m']) / H
        X, Y = np.meshgrid(xs, ys)
        pts = shapely.points(X.ravel(), Y.ravel())
        tree = shapely.STRtree(lines)
        pi, si = tree.query_nearest(pts, max_distance=MAX_D, all_matches=False, return_distance=False)
        code = np.rint(ang[si] / 90.0 * 255).astype(int) % 255   # 0 and 90 deg -> the same code
        r = np.zeros(H * W, np.uint8); g = np.zeros(H * W, np.uint8)
        r[pi] = code; g[pi] = 255
        img[..., 0] = r.reshape(H, W); img[..., 1] = g.reshape(H, W)
    buf = io.BytesIO(); Image.fromarray(img, 'RGBA').save(buf, 'PNG', optimize=True)
    return buf.getvalue(), dict(width=W, height=H, edges=len(segs), covered=float((img[..., 1] > 0).mean()))


def main(paths):
    OUT.mkdir(parents=True, exist_ok=True)
    ip = OUT / 'index.json'
    index = json.loads(ip.read_text()) if ip.exists() else {'version': 1, 'by_tint_sha256': {}}
    for p in map(Path, paths):
        scene = json.loads(p.read_text(encoding='utf-8'))
        spec = (scene.get('ground_materials') or {}).get('surface_classes_v3')
        if not spec or not (spec.get('tint') or {}).get('sha256'):
            print(p.stem, 'skipped (no surface_classes_v3)'); continue
        data, info = build(scene)
        sha = hashlib.sha256(data).hexdigest(); rel = f'data/ground_paving_v1/{p.stem}_{sha[:12]}.png'
        (ROOT / rel).write_bytes(data)
        u, v, jw, region = slab(scene)
        key = spec['tint']['sha256']
        old = index['by_tint_sha256'].get(key, {}).get('file')
        if old and old != rel and (ROOT / old).exists():
            (ROOT / old).unlink()
        index['by_tint_sha256'][key] = dict(scene=p.stem, file=rel, sha256=sha, slab_u_m=u, slab_v_m=v, joint_w_m=jw, region=region, cell_m=CELL_M)
        print(p.stem, json.dumps(dict(info, slab=[u, v, jw], region=region)))
    ip.write_text(json.dumps(index, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main(sys.argv[1:])
