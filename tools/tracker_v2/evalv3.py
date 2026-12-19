"""MIT. tracker_v2 evaluation for the realistic set (ocean_real_v1). Same three steps and fixed thresholds as evalv2, plus:
 * "ignore" ships (labels.json ship field ignore = true: in the data but failed the detectability audit) are neither positives
   nor negatives: they are not scored, and detections / tracks on them are not counted as false;
 * every ship-frame row carries size class (5 classes), speed over ground, |line-of-sight speed| and the clip's noise level, so
   results can be grouped by size class, speed band and noise band.
Nothing is tuned inside this module.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalv2 as EV2  # noqa: E402
from evalv2 import TRK, GATE_M  # noqa: E402
from targets import Labels, instance_mask  # noqa: E402

SIZE5 = ['small_under_15m', 'boat_15_40m', 'medium_40_100m', 'large_100_200m', 'very_large_200m_plus']
SPEED_BANDS = [('anchored_lt1', 0.0, 1.0), ('slow_1_6', 1.0, 6.0), ('medium_6_9', 6.0, 9.0), ('fast_gt9', 9.0, 99.0)]


def size5(L):
    return SIZE5[int(np.searchsorted([15, 40, 100, 200], L, side='right'))]


def speed_band(v):
    return next(n for n, a, b in SPEED_BANDS if a <= v < b)


def hit_radius(L):
    return max(10.0, 0.25 * L)


def evaluate_clip(clip_dir, dets, score_thr=0.3, track=True, grid=None, min_hits=2):
    lab = Labels(clip_dir, with_truth=True)
    nf = lab.nf
    ign = [bool(s.get('ignore')) for s in lab.ships]
    meta_noise = None
    try:
        meta_noise = json.loads((Path(clip_dir) / 'sar/sar_meta.json').read_text())['radar'].get('nesz_db')
    except Exception:  # noqa: BLE001
        pass
    dets = (list(dets) + [[] for _ in range(nf)])[:nf]
    rows, fps = [], []
    kept_dets = []
    for k in range(nf):
        ships_all = lab.frame(k)
        # detections on an ignored ship are removed before anything is counted
        D = []
        for d in dets[k]:
            if d['score'] < score_thr:
                continue
            if any(ign[s['idx']] and np.hypot(d['e'] - s['centre'][0], d['n'] - s['centre'][1]) <= max(15.0, 0.5 * s['length']) for s in ships_all):
                continue
            D.append(d)
        kept_dets.append(D)
        ships = [s for s in ships_all if not ign[s['idx']]]
        used = set()
        if ships and D:
            Cm = np.array([[np.hypot(d['e'] - s['centre'][0], d['n'] - s['centre'][1]) for d in D] for s in ships])
            r, c = linear_sum_assignment(Cm)
            match = {a: b for a, b in zip(r, c) if Cm[a, b] <= GATE_M}
        else:
            match = {}
        for a, s in enumerate(ships):
            tf = lab.truth[s['idx']]['frames'][k]
            row = dict(frame=k, ship=s['id'], model=lab.ships[s['idx']].get('model'), length=s['length'], size=size5(s['length']),
                       speed=float(np.hypot(*s['vel'])), v_los=float(tf['v_los_mps']), speed_band=speed_band(float(np.hypot(*s['vel']))),
                       nesz_db=meta_noise, matched=a in match)
            if a in match:
                d = D[match[a]]
                used.add(match[a])
                err = float(np.hypot(d['e'] - s['centre'][0], d['n'] - s['centre'][1]))
                row.update(err_m=err, hit=bool(err <= hit_radius(s['length'])), score=float(d['score']))
                if d.get('mask') is not None and grid is not None:
                    x0, y0, pix, H, W = grid
                    r0, c0, pm = d['mask']
                    gm = instance_mask([s], x0, y0, pix, H, W) == s['idx'] + 1
                    pmf = np.zeros((H, W), bool)
                    pmf[r0:r0 + pm.shape[0], c0:c0 + pm.shape[1]] = pm
                    row['iou'] = float((gm & pmf).sum() / max((gm | pmf).sum(), 1))
            else:
                row.update(hit=False)
            rows.append(row)
        fps.append(len(D) - len(used))
    n_scored = int(sum(1 for x in ign if not x))
    out = dict(rows=rows, false_dets=fps, n_ships=n_scored, n_ignore=int(sum(ign)), n_frames=nf, nesz_db=meta_noise)
    if track:
        fd = [[dict(e=d['e'], n=d['n'], ve=d.get('ve', 0.0), vn=d.get('vn', 0.0), pos_sd=d.get('pos_sd', 15.0), vel_var=d.get('vel_var', (9.0, 9.0)),
                    score=float(d['score'])) for d in dets[k] if d['score'] >= min(0.1, score_thr)] for k in range(nf)]
        run = getattr(TRK, '_orig_run_v3', None) or TRK.run
        try:
            tr = run(fd, high=score_thr, low=min(0.1, score_thr), min_hits=min_hits)
        except TypeError:                       # decode_tune replaces TRK.run by a 3-argument wrapper
            tr = run(fd, high=score_thr, low=min(0.1, score_thr))
        scored = [s for s, g in zip(lab.ships, ign) if not g]
        ignored = [s for s, g in zip(lab.ships, ign) if g]

        def med_dist(hh, s):
            return float(np.median([np.hypot(hh[k][0] - s['frames'][k]['centre_enu_m'][0], hh[k][1] - s['frames'][k]['centre_enu_m'][1]) for k in hh]))
        true_tr, ign_tr, tracked = 0, 0, set()
        keep = {}
        for tid, hh in tr.items():
            if any(med_dist(hh, s) <= max(15.0, 0.5 * s['length_m']) for s in ignored):
                ign_tr += 1
                continue
            keep[tid] = hh
            best = None
            for s in scored:
                dm = med_dist(hh, s)
                if dm <= hit_radius(s['length_m']) and (best is None or dm < best[0]):
                    best = (dm, s['id'])
            if best:
                true_tr += 1
                tracked.add(best[1])
        gt = [{s['id']: (s['frames'][k]['centre_enu_m'][0], s['frames'][k]['centre_enu_m'][1], s['length_m']) for s in scored} for k in range(nf)]
        pr = [{tid: (h[k][0], h[k][1]) for tid, h in keep.items() if k in h} for k in range(nf)]
        h = TRK.hota(gt, pr) if (scored or keep) else dict(HOTA=float('nan'), DetA=float('nan'), AssA=float('nan'))
        out.update(hota=h['HOTA'], deta=h['DetA'], assa=h['AssA'], n_tracks=len(keep), false_tracks=len(keep) - true_tr, tracks_on_ignored=ign_tr,
                   ships_tracked=len(tracked), tracked_ids=sorted(tracked))
    return out


def table(q):
    if not q:
        return None
    m = [r for r in q if r['matched']]
    e = np.array([r['err_m'] for r in m]) if m else np.zeros(0)
    iou = np.array([r['iou'] for r in m if 'iou' in r])
    ships = {}
    for r in q:
        ships.setdefault((r['clip'], r['ship']), []).append(r['hit'])
    return dict(ships=len(ships), ships_found=int(sum(np.mean(v) >= 0.5 for v in ships.values())), ship_frames=len(q), matched=float(len(m) / len(q)),
                place_med_m=float(np.median(e)) if len(e) else None, place_p90_m=float(np.quantile(e, 0.9)) if len(e) else None,
                centre_hit=float(np.mean([r['hit'] for r in q])), mask_iou=float(iou.mean()) if len(iou) else None)


def summarise(results):
    rows = [dict(r, clip=c) for c, v in results.items() for r in v['rows']]
    out = dict(all=table(rows), by_size={n: table([r for r in rows if r['size'] == n]) for n in SIZE5},
               by_speed={n: table([r for r in rows if r['speed_band'] == n]) for n, _, _ in SPEED_BANDS})
    nz = sorted({v['nesz_db'] for v in results.values() if v.get('nesz_db') is not None})
    if nz:
        mid = float(np.median(nz))
        out['by_noise'] = {'nesz_low_le_%.1f' % mid: table([r for r in rows if r['nesz_db'] is not None and r['nesz_db'] <= mid]),
                           'nesz_high_gt_%.1f' % mid: table([r for r in rows if r['nesz_db'] is not None and r['nesz_db'] > mid])}
    sc = {c: v for c, v in results.items() if v['n_ships'] > 0}
    em = {c: v for c, v in results.items() if v['n_ships'] == 0}
    if sc:
        out['tracking'] = dict(clips=len(sc), hota=float(np.nanmean([v.get('hota', np.nan) for v in sc.values()])), deta=float(np.nanmean([v.get('deta', np.nan) for v in sc.values()])),
                               assa=float(np.nanmean([v.get('assa', np.nan) for v in sc.values()])), ships_tracked=int(sum(v.get('ships_tracked', 0) for v in sc.values())),
                               ships=int(sum(v['n_ships'] for v in sc.values())), false_tracks=int(sum(v.get('false_tracks', 0) for v in sc.values())),
                               false_dets_per_frame=float(np.mean([np.mean(v['false_dets']) for v in sc.values()])))
    if em:
        out['empty_clips'] = dict(clips=len(em), false_dets_per_frame=float(np.mean([np.mean(v['false_dets']) for v in em.values()])),
                                  false_tracks=int(sum(v.get('false_tracks', 0) for v in em.values())))
    out['ignored_ships'] = int(sum(v.get('n_ignore', 0) for v in results.values()))
    return out, rows


def print_summary(s, title=''):
    print('== ' + title)
    f = lambda v, fmt: ('  n/a' if v is None else fmt % v)

    def line(name, t):
        if t:
            print('  %-26s ships %3d found %3d | ship-frames %5d matched %.2f | placement median %s m, p90 %s m | centre hit %.2f | mask IoU %s' % (
                name, t['ships'], t['ships_found'], t['ship_frames'], t['matched'], f(t['place_med_m'], '%5.1f'), f(t['place_p90_m'], '%5.1f'), t['centre_hit'], f(t['mask_iou'], '%.2f')))
    line('all scored ships', s['all'])
    for key in ('by_size', 'by_speed', 'by_noise'):
        for n, t in (s.get(key) or {}).items():
            line(n, t)
    if 'tracking' in s:
        t = s['tracking']
        print('  tracking: HOTA %.3f DetA %.3f AssA %.3f | ships tracked %d of %d | false tracks %d | false detections per frame %.2f' % (
            t['hota'], t['deta'], t['assa'], t['ships_tracked'], t['ships'], t['false_tracks'], t['false_dets_per_frame']))
    if 'empty_clips' in s:
        t = s['empty_clips']
        print('  empty clips (%d): false detections per frame %.2f, false tracks %d' % (t['clips'], t['false_dets_per_frame'], t['false_tracks']))
    print('  ships marked ignore (not scored): %d' % s['ignored_ships'])
