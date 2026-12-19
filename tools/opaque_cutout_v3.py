"""MIT. Opaque vegetation v3: alpha-masked foliage cards -> opaque cut geometry for Nanite Foliage (Voxelize).

Why: the UE 5.8 Nanite voxel builder traces rays against triangles only (material opacity is never seen), so masked
cards voxelise as solid slabs (see docs/SCENERY_OVERHAUL_V3.md, opaque vegetation v2). v2 rebuilt procedural plants
from their plans; scanned/third-party assets (Poly Haven shrubs, ferns, tree leaf cards) have no plan, so here every
masked card is cut along its own alpha: the alpha map is contoured (marching squares at 0.5, contourpy) into UV-space
polygons, simplified to TOL_PX texels, each card triangle is intersected with them (shapely) and the pieces are
constrained-Delaunay triangulated and mapped back to 3D by the card triangle's barycentrics (position, UV and the
source split normals interpolated). Opaque slots are kept unchanged. The result renders the same texels as the masked
source (the colour is the asset's own opaque texels; no alpha test) and its voxel aggregate keeps the true coverage.

Usage: opaque_cutout_v3.py [--only name,...] [--no-blender]   (CPU only; Blender for FBX I/O)
Writes data/assets/vegetation_opaque_v3/<name>.fbx and catalog_v3.json (source + cut statistics, coverage check).
"""
from tt_paths import BLENDER  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import shapely
from contourpy import FillType, contour_generator
from PIL import Image
from shapely.geometry import Polygon
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
OUT = ROOT / 'data/assets/vegetation_opaque_v3'
BLENDER = Path(str(BLENDER))
TOL_PX = 1.0          # contour simplification (texels of the 2k alpha map)
MIN_PIECE_PX2 = 3.0   # drop alpha islands smaller than this (texels^2)
PH = 'data/assets/polyhaven'
PREP = 'data/assets/prepared'

# Masked assets used by TruthShrubs / TruthUnderstory (data/assets/shrub_catalog.json, understory_catalog.json).
# slots: material slot name -> alpha map (white = opaque). Slots not listed stay as they are.
ASSETS = {}
for _a in ('shrub_02', 'shrub_04'):
    for _v in 'abcd':
        ASSETS[f'{_a}_{_v}'] = dict(source=f'{PREP}/{_a}/{_a}_{_v}_LOD0.fbx', legacy=f'/Game/Vegetation/Meshes/SM_{_a}_{_v}.SM_{_a}_{_v}',
                                    alpha={'*': f'{PH}/{_a}/textures/{_a}_alpha_2k.png'}, family=_a)
for _v in 'abcd':
    ASSETS[f'fern_02_{_v}'] = dict(source=f'{PREP}/fern_02/fern_02_{_v}.fbx', legacy=f'/Game/Vegetation/Meshes/SM_fern_02_{_v}.SM_fern_02_{_v}',
                                   alpha={'*': f'{PH}/fern_02/textures/fern_02_alpha_2k.png'}, family='fern_02')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def alpha_polygons(path):
    """Alpha map -> list of shapely polygons in UV space (u right, v up; Blender/FBX convention)."""
    a = np.asarray(Image.open(ROOT / path).convert('L'), np.float32) / 255
    h, w = a.shape
    a = np.pad(a, 1)  # closed contours at the atlas border
    gen = contour_generator(z=a, fill_type=FillType.OuterOffset)
    polys, offs = gen.filled(.5, 2.)
    out = []
    for pts, off in zip(polys, offs):
        rings = [pts[off[i]:off[i + 1]] for i in range(len(off) - 1)]
        uv = [np.stack([(r[:, 0] - .5) / w, 1 - (r[:, 1] - .5) / h], 1) for r in rings]  # cell centres: pixel k at k + .5
        p = Polygon(uv[0], uv[1:]).buffer(0)
        p = p.simplify(TOL_PX / w, preserve_topology=True)
        if p.area * w * h >= MIN_PIECE_PX2:
            out.extend(list(getattr(p, 'geoms', [p])))
    return out, (w, h), float(a[1:-1, 1:-1].mean())


def bary(tri, pts):
    """Barycentric coordinates of pts (k, 2) in triangle tri (3, 2)."""
    a, b, c = tri
    m = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
    l12 = np.linalg.solve(m, (pts - a).T).T
    return np.column_stack([1 - l12.sum(1), l12])


def cut(d, alpha_for_slot):
    V, T, UV, N, M = d['V'], d['T'], d['UV'], d['N'], d['M']
    slots = [str(s) for s in d['slots']]
    trees = {}
    for s, p in alpha_for_slot.items():
        polys, wh, mean = alpha_polygons(p)
        trees[s] = (STRtree(polys), polys, wh)
    oV, oUV, oN, oM = [], [], [], []
    stats = dict(source_tris=int(len(T)), kept_opaque=0, cut_cards=0, dropped=0, alpha_area_uv=0., card_area_uv=0.)
    for i in range(len(T)):
        slot = slots[M[i]] if M[i] < len(slots) else ''
        key = slot if slot in trees else ('*' if '*' in trees else None)
        P3, uv, nn = V[T[i]].astype(np.float64), UV[i].astype(np.float64), N[i].astype(np.float64)
        if key is None:
            oV.append(P3); oUV.append(uv); oN.append(nn); oM.append(M[i]); stats['kept_opaque'] += 1
            continue
        tree, polys, (w, h) = trees[key]
        area = .5 * abs((uv[1, 0] - uv[0, 0]) * (uv[2, 1] - uv[0, 1]) - (uv[2, 0] - uv[0, 0]) * (uv[1, 1] - uv[0, 1]))
        if area * w * h < .25:  # degenerate in UV (stem strips): keep if the texel under it is opaque
            c = uv.mean(0); inside = any(polys[j].contains(shapely.Point(c)) for j in tree.query(shapely.Point(c)))
            if inside:
                oV.append(P3); oUV.append(uv); oN.append(nn); oM.append(M[i]); stats['kept_opaque'] += 1
            else:
                stats['dropped'] += 1
            continue
        tp = Polygon(uv)
        if not tp.is_valid:
            tp = tp.buffer(0)
        stats['card_area_uv'] += area
        hits = [polys[j] for j in tree.query(tp)]
        if not hits:
            stats['dropped'] += 1
            continue
        piece = shapely.intersection(tp, shapely.union_all(hits) if len(hits) > 1 else hits[0])
        if piece.is_empty or piece.area * w * h < MIN_PIECE_PX2 * .5:
            stats['dropped'] += 1
            continue
        if abs(piece.area - area) < 1e-9 * max(area, 1e-12) or piece.area >= area * .999:
            oV.append(P3); oUV.append(uv); oN.append(nn); oM.append(M[i]); stats['kept_opaque'] += 1; stats['alpha_area_uv'] += area
            continue
        stats['alpha_area_uv'] += piece.area; stats['cut_cards'] += 1
        tris = shapely.constrained_delaunay_triangles(piece)
        for t in getattr(tris, 'geoms', [tris]):
            q = np.asarray(t.exterior.coords)[:3]
            if len(q) < 3:
                continue
            b = bary(uv, q)
            oV.append(b @ P3); oUV.append(q); nq = b @ nn
            oN.append(nq / np.maximum(np.linalg.norm(nq, axis=1, keepdims=True), 1e-9)); oM.append(M[i])
    oV = np.asarray(oV); oUV = np.asarray(oUV); oN = np.asarray(oN)
    # weld corners sharing position + uv (keeps per-corner normals as split normals)
    key = np.round(np.concatenate([oV.reshape(-1, 3) * 1e4, oUV.reshape(-1, 2) * 1e6], 1)).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    verts = np.zeros((len(uniq), 3)); verts[inv.ravel()] = oV.reshape(-1, 3)
    tri = inv.reshape(-1, 3)
    good = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    stats['out_tris'] = int(good.sum()); stats['out_verts'] = int(len(verts))
    stats['coverage_kept'] = round(stats['alpha_area_uv'] / max(stats['card_area_uv'], 1e-12), 4)
    return dict(V=verts.astype(np.float32), T=tri[good].astype(np.int32), UV=oUV[good].astype(np.float32), N=oN[good].astype(np.float32),
                M=np.asarray(oM)[good].astype(np.int32)), stats


def blender(*args):
    log = OUT / '_build' / 'blender.log'
    with open(log, 'a', encoding='utf-8') as fh:
        r = subprocess.run([str(BLENDER), '--factory-startup', '--background', '--disable-autoexec', '--python-exit-code', '1',
                            '--python', str(ROOT / 'tools/opaque_cutout_v3_blender.py'), '--', *map(str, args)], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f'Blender failed {args}; see {log}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default=''); a = ap.parse_args()
    only = set(a.only.split(',')) - {''}
    (OUT / '_build').mkdir(parents=True, exist_ok=True)
    catp = OUT / 'catalog_v3.json'
    cat = json.loads(catp.read_text()) if catp.exists() else dict(assets={})
    for name, spec in ASSETS.items():
        if only and name not in only and spec['family'] not in only:
            continue
        t0 = time.time()
        src = ROOT / spec['source']; dumpf = OUT / '_build' / f'{name}_src.npz'; cutf = OUT / '_build' / f'{name}_cut.npz'
        fbx = OUT / spec['family'] / f'{name}.fbx'; fbx.parent.mkdir(parents=True, exist_ok=True)
        blender('dump', src, dumpf)
        d = np.load(dumpf)
        geo, stats = cut(d, spec['alpha'])
        np.savez_compressed(cutf, **geo)
        blender('build', src, cutf, fbx)
        lo, hi = d['V'].min(0), d['V'].max(0); clo, chi = geo['V'].min(0), geo['V'].max(0)
        cat['assets'][name] = dict(name=name, family=spec['family'], legacy_mesh=spec['legacy'], source=spec['source'], source_sha256=sha(src),
                                   alpha={k: dict(file=v, sha256=sha(ROOT / v)) for k, v in spec['alpha'].items()},
                                   file=dict(path=fbx.relative_to(ROOT).as_posix(), sha256=sha(fbx), bytes=fbx.stat().st_size),
                                   source_bounds_local=[lo.tolist(), hi.tolist()], cut_bounds_local=[clo.tolist(), chi.tolist()],
                                   seconds=round(time.time() - t0, 1), **stats)
        print('TT_CUT', name, json.dumps({k: stats[k] for k in ('source_tris', 'out_tris', 'cut_cards', 'kept_opaque', 'dropped', 'coverage_kept')}), flush=True)
    cat.update(schema='truthtracks.vegetation_opaque_catalog.v3', generated_utc=datetime.now(timezone.utc).isoformat(),
               method=dict(tool='tools/opaque_cutout_v3.py', blender='tools/opaque_cutout_v3_blender.py', contour='marching squares at alpha 0.5',
                           simplify_texels=TOL_PX, min_piece_texels2=MIN_PIECE_PX2),
               license='Derived from CC0-1.0 Poly Haven assets (shrub_02, shrub_04, fern_02): same geometry, cut along their own alpha.')
    catp.write_text(json.dumps(cat, indent=1) + '\n')


if __name__ == '__main__':
    main()
