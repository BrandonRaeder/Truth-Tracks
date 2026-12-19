"""MIT. Decode / tracker rules on cached network outputs (cache_preds.py). No training, CPU only.

Rules (all applied to the mask-blob decoder):
    min_px        minimum blob area in pixels (0.75 m pixels)
    close_px      blobs closer than about 2 x close_px pixels are merged (binary closing before labelling)
    heat_min      the centre head must reach this value somewhere inside the blob (0 = not required)
    min_hits      minimum number of matched frames for a track to be reported
The raw decoder is min_px 8, close_px 0, heat_min 0, min_hits 2 (what eval_model.py --decoder mask does).

    python decode_tune.py tune  --cache <pred_cache>/<run>_<ckpt> --split val --out <dir>      grid, on the kinematic val split ONLY
    python decode_tune.py apply --cache <pred_cache>/<run>_<ckpt> --split <split> --rules <rules.json> --out <dir>   raw + frozen rules
"""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs as I  # noqa: E402
import evalv2 as EV  # noqa: E402

RAW = dict(min_px=8, close_px=0, heat_min=0.0, min_hits=2)
GRID = dict(min_px=[8, 50, 100, 200, 300], close_px=[0, 3, 6], heat_min=[0.0, 0.1, 0.3], min_hits=[2, 4, 6, 8])
SCORE = 0.3
MASK_THR = 128      # 0.5 on the uint8 cache
_orig_run = EV.TRK.run
_min_hits = [2]
EV.TRK.run = lambda fd, high=0.5, low=0.1: _orig_run(fd, high=high, low=low, min_hits=_min_hits[0])


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def blobs(mask8, heat8, ec, close_px):
    """all blobs of one frame with the properties the rules need"""
    mb = mask8 >= MASK_THR
    if not mb.any():
        return []
    reg = ndi.binary_closing(mb, _disk(close_px)) if close_px else mb
    if close_px:
        reg |= mb
    lbl, nl = ndi.label(reg)
    out = []
    for b, s_ in enumerate(ndi.find_objects(lbl), 1):
        m = (lbl[s_] == b) & mb[s_]
        npx = int(m.sum())
        if npx < 8:
            continue
        w = mask8[s_].astype(np.float32) / 255 * m
        rr, cc = np.nonzero(m)
        ws = w[m]
        r = (rr * ws).sum() / ws.sum() + s_[0].start
        c = (cc * ws).sum() / ws.sum() + s_[1].start
        out.append(dict(e=float(ec.x0 + c * ec.pix), n=float(ec.y0 - r * ec.pix), score=float(ws.mean()), ve=0.0, vn=0.0, pos_sd=10.0, vel_var=(16.0, 16.0),
                        mask=(s_[0].start, s_[1].start, m), npx=npx, heat=float(heat8[s_][lbl[s_] == b].max()) / 255))
    return out


def clip_job(job):
    cdir, npz, combos = job
    try:
        os.nice(10)
    except Exception:  # noqa: BLE001
        try:
            import psutil
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:  # noqa: BLE001
            pass
    ec = I.EasyClip(cdir)
    z = np.load(npz)
    mask, heat = z['mask'], z['heat']
    grid = (ec.x0, ec.y0, ec.pix, ec.n, ec.n)
    per_close = {}
    res = {}
    for cb in combos:
        if cb['close_px'] not in per_close:
            per_close[cb['close_px']] = [blobs(mask[k], heat[k], ec, cb['close_px']) for k in range(mask.shape[0])]
        dets = [[d for d in fr if d['npx'] >= cb['min_px'] and d['heat'] >= cb['heat_min']] for fr in per_close[cb['close_px']]]
        _min_hits[0] = cb['min_hits']
        res[key(cb)] = EV.evaluate_clip(cdir, dets, score_thr=SCORE, track=True, grid=grid)
    return Path(cdir).name, res


def key(cb):
    return 'px%d_close%d_heat%.2f_hits%d' % (cb['min_px'], cb['close_px'], cb['heat_min'], cb['min_hits'])


def flat(s):
    a, t, e = s['all'] or {}, s.get('tracking', {}), s.get('empty_clips', {})
    return dict(ships_found=s['ships']['found_half_frames'], ships=s['ships']['total'], matched=a.get('matched'), place_med=a.get('place_med_m'), place_p90=a.get('place_p90_m'),
                centre_hit=a.get('centre_hit'), iou=a.get('mask_iou'), hota=t.get('hota'), deta=t.get('deta'), assa=t.get('assa'), tracked=t.get('ships_tracked'),
                false_tracks=t.get('false_tracks'), false_pf=t.get('false_dets_per_frame'), empty_false_pf=e.get('false_dets_per_frame'), empty_false_tracks=e.get('false_tracks'))


def run(cache, root, split, combos, workers):
    cache = Path(cache) / split
    jobs = []
    for npz in sorted(cache.glob('c*.npz')):
        if npz.name.endswith('.tmp.npz'):
            continue
        jobs.append((str(Path(root) / split / 'clips' / npz.stem), str(npz), combos))
    out = {key(cb): {} for cb in combos}
    t0 = time.time()
    with Pool(workers) as pool:
        for i, (name, res) in enumerate(pool.imap_unordered(clip_job, jobs)):
            for k, v in res.items():
                out[k][name] = v
            if i % 10 == 0:
                print('  %d / %d clips, %.0f s' % (i + 1, len(jobs), time.time() - t0), flush=True)
    return out, len(jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['tune', 'apply'])
    ap.add_argument('--cache', required=True)
    ap.add_argument('--root', default=str(WORK_ROOT / 'Dataset/ocean_easy_v1'))
    ap.add_argument('--split', default='val')
    ap.add_argument('--rules', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    tag = Path(a.cache).name
    if a.mode == 'tune':
        if a.split != 'val':
            raise SystemExit('rules are tuned on the kinematic val split only')
        combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    else:
        rules = json.loads(Path(a.rules).read_text())['rules']
        combos = [RAW] + ([rules] if key(rules) != key(RAW) else [])
    res, n = run(a.cache, a.root, a.split, combos, a.workers)
    table = {}
    for cb in combos:
        s = EV.summarise(res[key(cb)])
        table[key(cb)] = dict(rules=cb, summary=s, flat=flat(s))
    name = '%s_%s_%s' % (a.mode, tag, a.split)
    (outd / (name + '.json')).write_text(json.dumps(dict(cache=str(a.cache), split=a.split, clips=n, table=table,
                                                         rows={k: [dict(r, clip=c) for c, v in res[k].items() for r in v['rows']] for k in ([key(c) for c in combos] if a.mode == 'apply' else [])}), default=float))
    if a.mode == 'apply':
        for cb, nm in zip(combos, ('raw mask decoder', 'frozen rules ' + key(combos[-1]))):
            EV.print_summary(table[key(cb)]['summary'], '%s, %s on %s: %d clips, score >= %.2f' % (tag, nm, a.split, n, SCORE))
    else:
        rows = sorted(table.items(), key=lambda kv: (-(kv[1]['flat']['ships_found'] or 0), kv[1]['flat']['false_tracks'] if kv[1]['flat']['false_tracks'] is not None else 1e9))
        print('%-32s found  hit    med   p90   IoU   HOTA  DetA  AssA  trk  falseT false/f  emptyT' % 'rules')
        for k, v in rows:
            f = v['flat']
            print('%-32s %3d  %.3f %5.1f %5.1f  %.2f  %.3f %.3f %.3f  %3d  %4d   %.2f   %3d' % (k, f['ships_found'], f['centre_hit'], f['place_med'], f['place_p90'], f['iou'], f['hota'], f['deta'], f['assa'],
                                                                                            f['tracked'], f['false_tracks'], f['false_pf'], f['empty_false_tracks'] or 0))
    print('written', outd / (name + '.json'))


if __name__ == '__main__':
    main()
