"""Fast single-pass val decode tuner strictly on evalv3 (never touches test!).

Extracts connected components ONCE per clip/frame at base_thr=0.25 from pred_cache/<split>/<clip>.npz,
then sweeps (peak_thr, rel_thr, min_px, heat_min, min_hits) in seconds to find the best val decode rule
with empty_false_tracks == 0.
"""
from __future__ import annotations
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
REPO_TOOLS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_TOOLS / 'tracker_v2'))

import inputs_v3 as I3  # noqa: E402
import evalv3 as E3  # noqa: E402
import decode_tune as DT  # noqa: E402


def extract_base_blobs(mask_p: np.ndarray, heat_p: np.ndarray, ec, base_thr: float = 0.25) -> list[dict]:
    mb = mask_p >= base_thr
    if not mb.any():
        return []
    lbl, nl = ndi.label(mb)
    if nl == 0:
        return []
    blobs = []
    for b, sl in enumerate(ndi.find_objects(lbl), 1):
        rm = (lbl[sl] == b)
        mp_sub = mask_p[sl]
        vals = mp_sub[rm]
        peak_m = float(vals.max())
        h_max = float(heat_p[sl][rm].max())
        blobs.append(dict(
            r0=sl[0].start,
            c0=sl[1].start,
            rm=rm,
            mp=mp_sub.copy(),
            peak=peak_m,
            heat=h_max,
        ))
    return blobs


def materialize_dets(blobs: list[dict], ec, mask_thr: float, peak_thr: float, rel_thr: float,
                     min_px: int, heat_min: float, pos_sd: float = 10.0) -> list[dict]:
    dets = []
    for b in blobs:
        if b['peak'] < max(peak_thr, mask_thr):
            continue
        if b['heat'] < heat_min:
            continue
        thr = max(rel_thr * b['peak'], mask_thr) if rel_thr > 0.0 else mask_thr
        m = b['rm'] & (b['mp'] >= thr)
        npx = int(m.sum())
        if npx < min_px:
            continue
        w = b['mp'][m].astype(np.float64)
        wsum = w.sum()
        rr, cc = np.nonzero(m)
        e_cen = float(((ec.x0 + (cc + b['c0']) * ec.pix) * w).sum() / wsum)
        n_cen = float(((ec.y0 - (rr + b['r0']) * ec.pix) * w).sum() / wsum)
        dets.append(dict(
            e=e_cen, n=n_cen, score=float(w.mean()),
            ve=0.0, vn=0.0, pos_sd=pos_sd, vel_var=(1000.0, 1000.0),
            mask=(b['r0'], b['c0'], m), npx=npx, heat=b['heat'],
        ))
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True, help='Path to pred_cache/val')
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_mesh_v1'))
    ap.add_argument('--split', default='val')
    ap.add_argument('--out', default=None, help='Optional path to write best_rules.json')
    a = ap.parse_args()

    cache_dir = Path(a.cache)
    clips_dir = Path(a.root) / a.split / 'clips'
    clips = sorted([c for c in clips_dir.glob('c*') if (cache_dir / f'{c.name}.npz').is_file()])
    t0 = time.time()
    print(f"Extracting base blobs (thr=0.25) for {len(clips)} clips from {cache_dir}...", flush=True)
    clip_data = []
    for c in clips:
        z = np.load(cache_dir / f'{c.name}.npz')
        m = z['mask'].astype(np.float32) / 255.0
        h = z['heat'].astype(np.float32) / 255.0
        ec = I3.SarClip(c)
        fr_blobs = [extract_base_blobs(m[k], h[k], ec, base_thr=0.25) for k in range(ec.nf)]
        clip_data.append((c, ec, fr_blobs))
    print(f"Extraction done in {time.time()-t0:.1f}s. Running decode grid...", flush=True)

    grid_cfgs = [
        ("m25_p35_r55_h05_mh5", dict(mask_thr=0.25, peak_thr=0.35, rel_thr=0.55, min_px=8, heat_min=0.05, min_hits=5)),
        ("m25_p40_r55_h08_mh5", dict(mask_thr=0.25, peak_thr=0.40, rel_thr=0.55, min_px=10, heat_min=0.08, min_hits=5)),
        ("m25_p40_r55_h10_mh6", dict(mask_thr=0.25, peak_thr=0.40, rel_thr=0.55, min_px=10, heat_min=0.10, min_hits=6)),
        ("m25_p45_r55_h10_mh6", dict(mask_thr=0.25, peak_thr=0.45, rel_thr=0.55, min_px=10, heat_min=0.10, min_hits=6)),
        ("m25_p45_r55_h15_mh6", dict(mask_thr=0.25, peak_thr=0.45, rel_thr=0.55, min_px=10, heat_min=0.15, min_hits=6)),
        ("m25_p50_r55_h15_mh6", dict(mask_thr=0.25, peak_thr=0.50, rel_thr=0.55, min_px=10, heat_min=0.15, min_hits=6)),
        ("m30_p45_r55_h12_mh6", dict(mask_thr=0.30, peak_thr=0.45, rel_thr=0.55, min_px=10, heat_min=0.12, min_hits=6)),
        ("m30_p45_r55_h15_mh7", dict(mask_thr=0.30, peak_thr=0.45, rel_thr=0.55, min_px=10, heat_min=0.15, min_hits=7)),
        ("m30_p50_r55_h20_mh6", dict(mask_thr=0.30, peak_thr=0.50, rel_thr=0.55, min_px=10, heat_min=0.20, min_hits=6)),
        ("m35_p50_r50_h15_mh6", dict(mask_thr=0.35, peak_thr=0.50, rel_thr=0.50, min_px=10, heat_min=0.15, min_hits=6)),
        ("m40_p55_r50_h15_mh6", dict(mask_thr=0.40, peak_thr=0.55, rel_thr=0.50, min_px=10, heat_min=0.15, min_hits=6)),
        ("m50_p50_r00_h10_mh5", dict(mask_thr=0.50, peak_thr=0.50, rel_thr=0.00, min_px=10, heat_min=0.10, min_hits=5)),
        ("m50_p50_r00_h15_mh6", dict(mask_thr=0.50, peak_thr=0.50, rel_thr=0.00, min_px=10, heat_min=0.15, min_hits=6)),
    ]

    best = None
    rows_out = []
    for nm, cfg in grid_cfgs:
        res = {}
        DT._min_hits[0] = cfg['min_hits']
        for c, ec, fr_blobs in clip_data:
            grid = (ec.x0, ec.y0, ec.pix, ec.n, ec.n)
            dets = [materialize_dets(fb, ec, cfg['mask_thr'], cfg['peak_thr'], cfg['rel_thr'],
                                     cfg['min_px'], cfg['heat_min']) for fb in fr_blobs]
            res[c.name] = E3.evaluate_clip(c, dets, score_thr=0.3, track=True, grid=grid, min_hits=cfg['min_hits'])
        s, _ = E3.summarise(res)
        al = s['all']
        tr = s['tracking']
        sb = s['by_size'].get('boat_15_40m') or {}
        em = s.get('empty_clips') or {'false_tracks': 0}
        print(f"  {nm:22s}: found={al['ships_found']:2d}/{al['ships']} sb={sb.get('ships_found',0):2d}/{sb.get('ships',0)} "
              f"(iou={sb.get('mask_iou',0) or 0:.2f}) place={al['place_med_m']:.1f}m IoU={al['mask_iou']:.3f} | "
              f"HOTA={tr['hota']:.3f} (DetA={tr['deta']:.3f} AssA={tr['assa']:.3f}) "
              f"FT={tr['false_tracks']:2d} empFT={em['false_tracks']}", flush=True)
        entry = dict(name=nm, rules=dict(cfg, close_px=0, use_offset=True, use_vel=False, pos_sd=8.0), summary=s)
        rows_out.append(entry)
        if em['false_tracks'] == 0 and (best is None or tr['hota'] > best['summary']['tracking']['hota']):
            best = entry

    if best is not None:
        print(f"\nBEST (empty_FT==0): {best['name']} -> HOTA={best['summary']['tracking']['hota']:.3f}")
        E3.print_summary(best['summary'], f"BEST VAL DECODE: {best['name']}")
        if a.out:
            Path(a.out).write_text(json.dumps(dict(best=best, all=rows_out), indent=1, default=float))
            print("saved", a.out)


if __name__ == '__main__':
    main()
