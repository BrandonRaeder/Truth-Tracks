"""MIT. Ocean fast path of tools/labels_v1.py (ocean dataset v2): same output files and formats for open-ocean runs.

    labels_ocean_v2.py <run> [--keep-every 20] [--max-frames N] [--workers 6]

labels_v1 is the generic city-scene labeller: per frame and full resolution it builds float64 point clouds, normals and
flow for every pixel, classifies terrain / trails / buildings / glass / weather layers, assigns pixels of every piece
class, and zip-compresses all float layers. An ocean run has water, sky and a few fleet ships, so this module:
  * reads the label_data layer (stencil, scene depth, custom depth; tools/exr_fast.py, bit-identical to labels_v1's
    reader) and derives semantic classes with labels_v1's rules (sky by depth, custom-depth mismatch -> unlabeled,
    sky dome -> sky; glass panes as in v1.1);
  * assigns piece-class pixels (boats) to fleet ships with labels_v1's own oriented-box test, evaluated only inside
    each ship's projected box (world points computed for those pixels only; the 3 cm inward normal step of labels_v1
    is skipped, normals are not read for unkept frames);
  * writes boxes / instance / semantic per frame and instances.json / frames.json in labels_v1's format (modal / amodal
    boxes, truncation, box3d_enu, track ids via labels_v1.describe); instance ids are the sorted instance keys (fleet
    ship ids), stable across frames;
  * writes frames/<frame>.npz (depth_m, normal_enu, stencil, snow) only for frames the dataset keeps
    (frame % keep_every == 0); no per-pixel optical flow;
  * runs whole frames in parallel worker processes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels_v1 as L1   # noqa: E402
from exr_fast import read_exr as fast_exr   # noqa: E402  (bit-identical to L1.read_exr, ~10x faster)

FORMAT = 'truthtracks_labels_ocean_v2'
_CTX = {}


def _layer_paths(raw):
    return {p.name.lower(): p for p in raw.iterdir() if p.is_dir()} if raw.is_dir() else {}


def _find(layer_dir, name, f):
    for k, p in layer_dir.items():
        if name in k:
            c = sorted(p.glob(f'*{f:06d}*.exr'))
            if c:
                return c[0]
    return None


def _init(run, keep_every):
    """Per-process context (read once per worker)."""
    run = Path(run)
    L = run / 'labels'
    tax, classes, by_name = L1.load_taxonomy()
    lm = json.loads((L / 'labels_manifest.json').read_text(encoding='utf-8'))
    comps = json.loads((L / 'components.json').read_text(encoding='utf-8'))['components']
    static = L1.load_pieces(L / 'pieces_static.csv').get(-1, {})
    dynamic = L1.load_pieces(L / 'pieces_dynamic.csv')
    keys = set()
    for d in [static] + list(dynamic.values()):
        if d:
            for i in range(len(d['cls'])):
                keys.add(d['group'][i] or f"d{d['comp'][i]}_{d['inst'][i]}")
    _CTX.update(run=run, L=L, tax=tax, classes=classes, by_name=by_name, lm=lm, comp_attr={c['index']: c for c in comps},
                static=static, dynamic=dynamic, W=int(lm['image_width']), H=int(lm['image_height']),
                v11=lm.get('format') == L1.FORMAT_V11, keep_every=keep_every, lay=_layer_paths(L / 'raw'),
                piece_classes={c['id'] for c in tax['classes'] if c['instance'] == 'pieces'},
                key_ids={k: i + 1 for i, k in enumerate(sorted(keys))})


def frame_job(s):
    """Everything for one label frame, written to disk; returns boxes (registry), frame meta and timings."""
    C = _CTX
    by_name, classes, W, H, L, v11 = C['by_name'], C['classes'], C['W'], C['H'], C['L'], C['v11']
    tm = defaultdict(float)
    t0 = time.perf_counter()
    f = int(s['frame'])
    K, R, t = L1.camera(s)
    ld = fast_exr(_find(C['lay'], 'label_data', f), channels=('R', 'G', 'B'))
    tm['read_exr'] += time.perf_counter() - t0
    t1 = time.perf_counter()
    stencil = np.rint(ld['R']).astype(np.int32)
    depth_cm = ld['G'].astype(np.float32)
    cdepth_cm = ld['B'].astype(np.float32)
    snow = stencil >= 128
    cls = (stencil & 127).astype(np.uint8)
    glass = ((stencil > 0) & (cls != by_name['sky_dome']) & (cdepth_cm < L1.SKY_DEPTH_CM) &
             (cdepth_cm < depth_cm - np.maximum(2.0, L1.DEPTH_MATCH_REL * cdepth_cm))) if v11 else np.zeros_like(snow)
    sky = (depth_cm > L1.SKY_DEPTH_CM) & ~glass
    mismatch = ~sky & ~glass & (stencil > 0) & (np.abs(cdepth_cm - depth_cm) > np.maximum(2.0, L1.DEPTH_MATCH_REL * depth_cm))
    cls[sky] = by_name['sky']
    cls[mismatch] = 0
    cls[cls == by_name['sky_dome']] = by_name['sky']
    depth = np.where(sky, np.inf, np.where(glass, cdepth_cm, depth_cm) / 100.0).astype(np.float32)
    tm['classes'] += time.perf_counter() - t1
    t1 = time.perf_counter()
    pieces = L1.concat(C['static'], C['dynamic'].get(f, {}))
    piece_key = [(pieces['group'][i] or f"d{pieces['comp'][i]}_{pieces['inst'][i]}") for i in range(len(pieces['cls']))] if pieces else []
    inst = np.zeros((H, W), np.uint16)
    if pieces:
        best = np.full((H, W), np.inf, np.float32)
        for c in np.unique(cls):
            if c not in C['piece_classes']:
                continue
            sel = np.nonzero(pieces['cls'] == c)[0]
            if not len(sel):
                continue
            mask = cls == c
            corners = np.einsum('nk,mk,mkj->mnj', L1.CORNERS, pieces['h'][sel] + 0.25, pieces['ax'][sel]) + pieces['c'][sel][:, None, :]
            uu, vv, zz = L1.project(corners, K, R, t)
            for kk, i in enumerate(sel):
                if (zz[kk] <= 0.05).all():
                    continue
                if (zz[kk] > 0.05).all():
                    x0, x1 = int(max(0, np.floor(uu[kk].min()))), int(min(W - 1, np.ceil(uu[kk].max())))
                    y0, y1 = int(max(0, np.floor(vv[kk].min()))), int(min(H - 1, np.ceil(vv[kk].max())))
                else:
                    x0, x1, y0, y1 = 0, W - 1, 0, H - 1
                if x0 > x1 or y0 > y1:
                    continue
                sub = mask[y0:y1 + 1, x0:x1 + 1]
                if not sub.any():
                    continue
                ys, xs = np.nonzero(sub)
                ys += y0
                xs += x0
                z = depth[ys, xs].astype(np.float64)
                z = np.where(np.isfinite(z), z, 0)
                P = (np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], -1) - t) @ R
                loc = np.einsum('pj,kj->pk', P - pieces['c'][i], pieces['ax'][i])
                h = pieces['h'][i]
                score = np.max(np.abs(loc) / (h + 0.08 + 0.04 * h), axis=1)
                far = np.max(np.abs(loc) - h, axis=1)
                score = np.where(score <= 1.0, score, 1.0 + far)
                ok = (score < best[ys, xs]) & ((score <= 1.0) | (far < 0.6))
                if ok.any():
                    best[ys[ok], xs[ok]] = score[ok]
                    inst[ys[ok], xs[ok]] = C['key_ids'][piece_key[i]]
    tm['instances'] += time.perf_counter() - t1
    t1 = time.perf_counter()
    piece_by_key = defaultdict(list)
    for i, k in enumerate(piece_key):
        piece_by_key[k].append(i)
    id_key = {v: k for k, v in C['key_ids'].items()}
    boxes = []
    for iid in np.unique(inst[inst > 0]):
        key = id_key[int(iid)]
        ys, xs = np.nonzero(inst == iid)
        vals, counts = np.unique(cls[ys, xs], return_counts=True)
        c = int(vals[np.argmax(counts)])
        rec = dict(id=int(iid), key=key, class_id=c, class_name=classes[c]['name'], track_id=None, parent=None, pixels=int(len(ys)),
                   modal_box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
        if v11:
            rec['glass_pixels'] = int(glass[ys, xs].sum())
        idx = piece_by_key.get(key, [])
        if idx:
            d = L1.describe(key, C['comp_attr'], pieces, idx, {}, [], by_name, classes, piece_key, {})
            rec['track_id'] = d.get('track_id')
            rec['parent'] = d.get('parent')
            box3 = L1.union_box(pieces, idx)
            corners = np.einsum('nk,k,kj->nj', L1.CORNERS, box3['half'], np.array(box3['axes'])) + np.array(box3['center'])
            uu, vv, zz = L1.project(corners, K, R, t)
            if (zz > 0.05).all():
                a = [float(uu.min()), float(vv.min()), float(uu.max()), float(vv.max())]
                rec['amodal_box'] = [round(x, 2) for x in a]
                area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
                ia = max(0, min(a[2], W) - max(a[0], 0)) * max(0, min(a[3], H) - max(a[1], 0))
                rec['truncation'] = round(1 - ia / area, 4)
            rec['box3d_enu'] = box3
            if d.get('attributes'):
                rec['attributes'] = d['attributes']
        boxes.append(rec)
    tm['boxes'] += time.perf_counter() - t1
    t1 = time.perf_counter()
    name = '%06d' % f
    Image.fromarray(cls, 'L').save(L / 'semantic' / (name + '.png'))
    Image.fromarray(inst).save(L / 'instance' / (name + '.png'))
    (L / 'boxes' / (name + '.json')).write_text(json.dumps(dict(frame=f, time_s=float(s['time_s']), instances=boxes), separators=(',', ':')), encoding='utf-8')
    keep = f % C['keep_every'] == 0
    if keep:
        nr = fast_exr(_find(C['lay'], 'normal', f), channels=('R', 'G', 'B'))
        n_enu = (np.stack([nr['R'], nr['G'], nr['B']], -1).astype(np.float32) - L1.NORMAL_OFFSET) * np.array([1, -1, 1], np.float32)
        n_enu /= np.maximum(np.linalg.norm(n_enu, axis=-1, keepdims=True), 1e-6)
        np.savez_compressed(L / 'frames' / (name + '.npz'), depth_m=depth, normal_enu=n_enu.astype(np.float16), snow=snow, stencil=stencil.astype(np.uint8))
    tm['write'] += time.perf_counter() - t1
    meta = dict(frame=f, time_s=float(s['time_s']), intrinsics=K.tolist(), world_to_camera=np.concatenate([R, t[:, None]], 1).tolist(),
                sun_altitude_deg=float(s['sun_altitude_deg']), exposure_s=float(s['exposure_s']), iso=float(s['iso']), f_number=float(s['f_number']),
                signals=[], stats=dict(sky=int(sky.sum()), unlabeled=int((cls == 0).sum()), custom_depth_mismatch=int(mismatch.sum()),
                                       unclassified=int((cls == by_name['unclassified']).sum()), snow=int(snow.sum()), glass=int(glass.sum()),
                                       float_layers=bool(keep)))
    return boxes, meta, dict(tm)


def process(run, keep_every=20, max_frames=None, workers=6, log=print):
    t_all = time.perf_counter()
    run = Path(run)
    L = run / 'labels'
    for k in ('semantic', 'instance', 'frames', 'boxes'):
        (L / k).mkdir(parents=True, exist_ok=True)
    lm = json.loads((L / 'labels_manifest.json').read_text(encoding='utf-8'))
    samples = L1.read_csv(L / 'label_samples.csv')
    if max_frames:
        samples = samples[:max_frames]
    registry, frames_meta, timing = {}, [], defaultdict(float)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(run), keep_every)) as ex:
        for boxes, meta, tm in ex.map(frame_job, samples, chunksize=2):
            for k, v in tm.items():
                timing[k] += v
            for b in boxes:
                e = registry.setdefault(b['key'], dict(id=b['id'], key=b['key'], class_id=b['class_id'], class_name=b['class_name'],
                                                       track_id=b.get('track_id'), parent=b.get('parent'), attributes=b.get('attributes', {}), frames=0))
                e['frames'] += 1
            frames_meta.append(meta)
            log('frame %d: instances=%d' % (meta['frame'], len(boxes)))
    fmt = L1.FORMAT_V11 if lm.get('format') == L1.FORMAT_V11 else 'truthtracks_labels_v1'
    (L / 'instances.json').write_text(json.dumps(dict(format=fmt, generator=FORMAT, instances=sorted(registry.values(), key=lambda e: e['id'])),
                                                 indent=1), encoding='utf-8')
    (L / 'frames.json').write_text(json.dumps(dict(format=fmt, generator=FORMAT, compatible_with='truthtracks_labels_v1',
                                                   float_layers=dict(keep_every=keep_every, keys=['depth_m', 'normal_enu', 'snow', 'stencil'],
                                                                     omitted=['flow_px', 'gpu_flow_px', 'depth_behind_glass_m', 'weather / precipitation']),
                                                   instance_ids='sorted instance keys (fleet ship ids), stable across frames and workers',
                                                   frames=frames_meta), indent=1), encoding='utf-8')
    return dict(frames=len(frames_meta), instances=len(registry), seconds=time.perf_counter() - t_all,
                timing_cpu_s={k: round(v, 2) for k, v in timing.items()}, workers=workers)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--keep-every', type=int, default=20)
    ap.add_argument('--max-frames', type=int)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    print(json.dumps(process(a.run, a.keep_every, a.max_frames, a.workers), indent=1))


if __name__ == '__main__':
    main()
