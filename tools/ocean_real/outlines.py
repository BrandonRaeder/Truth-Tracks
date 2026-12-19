"""MIT. Hull plan outlines taken from the Unreal mesh, so clips that are NOT rendered still get mesh-outline labels.

build:    for every Unreal-rendered clip (labels = Unreal ortho mesh outline), bring each ship's outline into the ship's body frame
          (about the v2 pose reference point, heading from the pose) and keep, per hull model, the outline of the frame that agrees
          best with the average of all frames (a real Unreal outline, not a smoothed one). -> hull_outlines_v1.json
validate: gate G4. Leave-one-clip-out: the template built WITHOUT a clip, posed with that clip's v2 poses, against the clip's own
          Unreal outlines: IoU on a 0.25 m raster and centroid offset, per hull.
label hook: labels_from_templates() replaces the parametric outline by the posed template in real_clip.sar_clip.

    python outlines.py build    --src $TT_WORK_ROOT/Dataset/ocean_easy_v1:unreal_val,unreal_test $TT_WORK_ROOT/Dataset/ocean_real_v1:unreal_cal
    python outlines.py validate --src ...
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ocean_easy'))
import easy_geom as G  # noqa: E402

OUT = HERE / 'hull_outlines_v1.json'
CELL = 0.25


def to_body(poly, ref, heading_deg):
    h = np.array([math.sin(math.radians(heading_deg)), math.cos(math.radians(heading_deg))])
    port = np.array([-h[1], h[0]])
    d = np.asarray(poly, float)[:, :2] - np.asarray(ref, float)[None, :2]
    return np.stack([d @ h, d @ port], 1)


def collect(srcs):
    """{model: [(clip key, [body polygons per frame])]}"""
    data = {}
    for src in srcs:
        root, splits = src.rsplit(':', 1)
        for sp in splits.split(','):
            for c in sorted((Path(root) / sp / 'clips').glob('c*')):
                if not ((c / 'labels/labels.json').is_file() and (c / 'truth/truth.json').is_file()):
                    continue
                lab = json.loads((c / 'labels/labels.json').read_text())
                tru = json.loads((c / 'truth/truth.json').read_text())
                for L_, T_ in zip(lab['ships'], tru['ships']):
                    polys = []
                    for lf, tf in zip(L_['frames'], T_['frames']):
                        if 'unreal ortho' not in lf.get('footprint_source', '') or 'pose_reference_enu_m' not in tf:
                            continue
                        polys.append(to_body(lf['footprint_enu_m'], tf['pose_reference_enu_m'], lf['heading_deg']))
                    if polys:
                        data.setdefault(L_['model'], []).append(('%s/%s/%s' % (sp, c.name, L_['id']), polys))
    return data


def raster(polys):
    allp = np.concatenate(polys)
    lo, hi = allp.min(0) - 1.0, allp.max(0) + 1.0
    xs = np.arange(lo[0], hi[0], CELL)
    ys = np.arange(lo[1], hi[1], CELL)
    X, Y = np.meshgrid(xs, ys)
    return X, Y


def medoid(polys):
    X, Y = raster(polys)
    step = max(1, len(polys) // 40)
    masks = [G.poly_mask(p, X, Y) for p in polys[::step]]
    mean = np.mean(masks, 0) >= 0.5
    ious = [float((m & mean).sum() / max((m | mean).sum(), 1)) for m in masks]
    j = int(np.argmax(ious))
    return polys[::step][j], ious[j]


def centroid(poly):
    x, y = poly[:, 0], poly[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = cr.sum() / 2
    return np.array([((x + np.roll(x, -1)) * cr).sum(), ((y + np.roll(y, -1)) * cr).sum()]) / (6 * A), abs(A)


def build(srcs):
    data = collect(srcs)
    out = {}
    for m, items in sorted(data.items()):
        polys = [p for _, ps in items for p in ps]
        tpl, iou = medoid(polys)
        cen, area = centroid(tpl)
        out[m] = dict(outline_body_m=np.round(tpl, 3).tolist(), frame='body: x forward, y port, origin = v2 pose reference point', n_clip_ships=len(items),
                      n_frames=len(polys), iou_with_frame_average=iou, centroid_body_m=cen.tolist(), area_m2=float(area))
        print('%-26s ships %3d frames %4d | template IoU with the frame average %.3f | centroid in body frame (%.2f, %.2f) m | area %.0f m2 | extent x %.1f..%.1f y %.1f..%.1f' % (
            m, len(items), len(polys), iou, cen[0], cen[1], area, tpl[:, 0].min(), tpl[:, 0].max(), tpl[:, 1].min(), tpl[:, 1].max()))
    OUT.write_text(json.dumps(dict(schema='truthtracks_hull_outlines_v1', source='Unreal ortho label pass (mesh outline), medoid frame per hull', sources=srcs, hulls=out), indent=1))
    print('written', OUT, len(out), 'hulls')


def validate(srcs):
    data = collect(srcs)
    print('G4 leave-one-clip-out: template (built without the clip) posed by the v2 pose, against the clip\'s own Unreal outline')
    tot_i, tot_c = [], []
    for m, items in sorted(data.items()):
        if len(items) < 2:
            print('%-26s only %d rendered ship: cannot be validated leave-one-out' % (m, len(items)))
            continue
        ious, cens = [], []
        for k in range(min(len(items), 12)):
            rest = [p for j, (_, ps) in enumerate(items) if j != k for p in ps]
            tpl, _ = medoid(rest)
            ct, _ = centroid(tpl)
            ps = items[k][1]
            X, Y = raster(ps + [tpl])
            mt = G.poly_mask(tpl, X, Y)
            for p in ps[::3]:
                mp = G.poly_mask(p, X, Y)
                ious.append(float((mt & mp).sum() / max((mt | mp).sum(), 1)))
                cens.append(float(np.linalg.norm(centroid(p)[0] - ct)))
        tot_i += ious
        tot_c += cens
        print('%-26s ships %3d | IoU median %.3f p10 %.3f min %.3f | centroid offset median %.2f m p90 %.2f m max %.2f m' % (
            m, len(items), np.median(ious), np.quantile(ious, 0.1), min(ious), np.median(cens), np.quantile(cens, 0.9), max(cens)))
    if tot_i:
        print('ALL                        IoU median %.3f p10 %.3f min %.3f | centroid offset median %.2f m p90 %.2f m max %.2f m' % (
            np.median(tot_i), np.quantile(tot_i, 0.1), min(tot_i), np.median(tot_c), np.quantile(tot_c, 0.9), max(tot_c)))


_TPL = {}


def labels_from_templates(labels_ships, truth_ships, ships):
    """real_clip labels hook: footprint = Unreal mesh outline template posed by the ship's v2 pose; centre = its centroid"""
    if not _TPL:
        _TPL.update(json.loads(OUT.read_text())['hulls'])
    for L_, T_ in zip(labels_ships, truth_ships):
        t = _TPL.get(L_['model'])
        for lf, tf in zip(L_['frames'], T_['frames']):
            tf['footprint_parametric_enu_m'] = lf['footprint_enu_m']
            tf['pose_reference_enu_m'] = lf['centre_enu_m']
            if t is None:
                lf['footprint_source'] = 'parametric plan outline (no Unreal outline template for this hull)'
                continue
            hd = np.array([math.sin(math.radians(lf['heading_deg'])), math.cos(math.radians(lf['heading_deg']))])
            poly = G.body_to_enu(np.array(t['outline_body_m']), lf['centre_enu_m'][:2], hd)
            cen = G.body_to_enu(np.array([t['centroid_body_m']]), lf['centre_enu_m'][:2], hd)[0]
            lf['footprint_enu_m'] = poly.tolist()
            lf['centre_enu_m'] = [float(cen[0]), float(cen[1]), float(lf['centre_enu_m'][2])]
            lf['footprint_source'] = 'unreal mesh outline template (hull_outlines_v1.json) posed by the v2 pose'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['build', 'validate'])
    ap.add_argument('--src', nargs='+', required=True)
    a = ap.parse_args()
    (build if a.mode == 'build' else validate)(a.src)
