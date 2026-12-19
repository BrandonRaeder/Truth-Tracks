"""MIT. tracker_v2 evaluation (fixed: no threshold fallback, no minimum-pixel rule that hides small objects).

Detections per clip: list over the 19 frames of lists of dicts
    e, n            estimated TRUE-position centre (scene ENU m)
    score           0..1
    ve, vn, pos_sd, vel_var   for the tracker (defaults filled in)
    sig_e, sig_n    optional: where the signature was found (for step 1)
    mask            optional: (r0, c0, bool array) predicted true-position mask patch on the frame grid

Reported in three steps, by size class:
 1 signature found      a detection's signature position lies inside the ship's truth signature window (needs sig_e / sig_n)
 2 placement            distance from the matched detection's centre to the true footprint centre (median, p90), matches within GATE_M
 3 true position        centre hit within max(10 m, 0.25 x length); mask IoU with the true footprint (if masks are given);
                        tracks: HOTA, DetA, AssA, false tracks (ByteTrack / IMM / RTS tracker of tracker_v1); empty clips: false
                        detections per frame and false tracks.
All thresholds are fixed arguments; nothing is tuned on the evaluated split inside this module.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tracker_v1'))
import tracker as TRK  # noqa: E402  (tracker_v1: ByteTrack-style association + IMM + RTS, and HOTA)
from targets import Labels, SIZE_NAMES, instance_mask  # noqa: E402

GATE_M = 150.0


def _poly_contains(poly, e, n):
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        if ((poly[i, 1] > n) != (poly[j, 1] > n)) and (e < (poly[j, 0] - poly[i, 0]) * (n - poly[i, 1]) / (poly[j, 1] - poly[i, 1] + 1e-30) + poly[i, 0]):
            inside = not inside
        j = i
    return inside


def evaluate_clip(clip_dir, dets, score_thr=0.5, track=True, grid=None):
    """returns dict(rows = per ship-frame records, fp = false detections per frame, tracks...)"""
    lab = Labels(clip_dir, with_truth=True)
    nf = lab.nf
    dets = (list(dets) + [[] for _ in range(nf)])[:nf]
    rows, fps = [], []
    for k in range(nf):
        ships = lab.frame(k)
        D = [d for d in dets[k] if d['score'] >= score_thr]
        used = set()
        if ships and D:
            C = np.array([[np.hypot(d['e'] - s['centre'][0], d['n'] - s['centre'][1]) for d in D] for s in ships])
            r, c = linear_sum_assignment(C)
            match = {a: b for a, b in zip(r, c) if C[a, b] <= GATE_M}
        else:
            match = {}
        for a, s in enumerate(ships):
            tw = np.array(lab.truth[s['idx']]['frames'][k]['signature_window']['corners_enu_m'])
            sig_found = any(('sig_e' in d) and _poly_contains(tw, d['sig_e'], d['sig_n']) for d in dets[k] if d['score'] >= score_thr)
            has_sig = any('sig_e' in d for d in dets[k])
            row = dict(frame=k, ship=s['id'], length=s['length'], size=s['size'], v_los=lab.truth[s['idx']]['frames'][k]['v_los_mps'],
                       signature_found=(bool(sig_found) if has_sig or not dets[k] else None), matched=a in match)
            if a in match:
                d = D[match[a]]
                used.add(match[a])
                err = float(np.hypot(d['e'] - s['centre'][0], d['n'] - s['centre'][1]))
                row.update(err_m=err, hit=bool(err <= max(10.0, 0.25 * s['length'])), score=float(d['score']))
                if d.get('mask') is not None and grid is not None:
                    x0, y0, pix, H, W = grid
                    r0, c0, pm = d['mask']
                    gm = instance_mask([s], x0, y0, pix, H, W) == s['idx'] + 1
                    pmf = np.zeros((H, W), bool)
                    pmf[r0:r0 + pm.shape[0], c0:c0 + pm.shape[1]] = pm
                    inter = (gm & pmf).sum()
                    row['iou'] = float(inter / max((gm | pmf).sum(), 1))
            else:
                row.update(hit=False)
            rows.append(row)
        fps.append(len(D) - len(used))
    out = dict(rows=rows, false_dets=fps, n_ships=len(lab.ships), n_frames=nf)
    if track:
        fd = [[dict(e=d['e'], n=d['n'], ve=d.get('ve', 0.0), vn=d.get('vn', 0.0), pos_sd=d.get('pos_sd', 15.0),
                    vel_var=d.get('vel_var', (9.0, 9.0)), score=float(d['score'])) for d in dets[k]] for k in range(nf)]
        tr = TRK.run(fd, high=score_thr, low=min(0.1, score_thr))
        gt = [{s['id']: (s['centre'][0], s['centre'][1], s['length']) for s in lab.frame(k)} for k in range(nf)]
        pr = [{tid: (h[k][0], h[k][1]) for tid, h in tr.items() if k in h} for k in range(nf)]
        h = TRK.hota(gt, pr) if (lab.ships or tr) else dict(HOTA=float('nan'), DetA=float('nan'), AssA=float('nan'))
        # a track is true if, over the frames it exists, its median distance to some ship is within that ship's hit radius
        true_tr = 0
        tracked = set()
        for tid, hh in tr.items():
            best = None
            for s in lab.ships:
                dd = [np.hypot(hh[k][0] - s['frames'][k]['centre_enu_m'][0], hh[k][1] - s['frames'][k]['centre_enu_m'][1]) for k in hh]
                if np.median(dd) <= max(10.0, 0.25 * s['length_m']) and (best is None or np.median(dd) < best[0]):
                    best = (float(np.median(dd)), s['id'])
            if best:
                true_tr += 1
                tracked.add(best[1])
        out.update(hota=h['HOTA'], deta=h['DetA'], assa=h['AssA'], n_tracks=len(tr), false_tracks=len(tr) - true_tr,
                   ships_tracked=len(tracked), tracked_ids=sorted(tracked))
    return out


def summarise(results):
    """results: {clip_name: evaluate_clip output}. Returns a dict of tables (overall and by size class)."""
    rows = [dict(r, clip=c) for c, v in results.items() for r in v['rows']]
    ship_clips = {c: v for c, v in results.items() if v['n_ships'] > 0}
    empty = {c: v for c, v in results.items() if v['n_ships'] == 0}

    def tab(q):
        if not q:
            return None
        m = [r for r in q if r['matched']]
        sf = [r['signature_found'] for r in q if r.get('signature_found') is not None]
        e = np.array([r['err_m'] for r in m]) if m else np.zeros(0)
        iou = np.array([r['iou'] for r in m if 'iou' in r])
        return dict(ship_frames=len(q), signature_found=float(np.mean(sf)) if sf else None, matched=float(len(m) / len(q)),
                    place_med_m=float(np.median(e)) if len(e) else None, place_p90_m=float(np.quantile(e, 0.9)) if len(e) else None,
                    centre_hit=float(np.mean([r['hit'] for r in q])), mask_iou=float(iou.mean()) if len(iou) else None)
    out = dict(all=tab(rows))
    for i, nm in enumerate(SIZE_NAMES):
        out[nm] = tab([r for r in rows if r['size'] == i])
    # ships found = centre hit in at least half of their frames
    ships = {}
    for r in rows:
        ships.setdefault((r['clip'], r['ship']), []).append(r)
    found = {k: np.mean([x['hit'] for x in v]) >= 0.5 for k, v in ships.items()}
    out['ships'] = dict(total=len(ships), found_half_frames=int(sum(found.values())),
                        by_size={nm: [int(sum(f for k, f in found.items() if ships[k][0]['size'] == i)), int(sum(1 for k in ships if ships[k][0]['size'] == i))] for i, nm in enumerate(SIZE_NAMES)})
    if ship_clips:
        out['tracking'] = dict(clips=len(ship_clips), hota=float(np.nanmean([v.get('hota', np.nan) for v in ship_clips.values()])),
                               deta=float(np.nanmean([v.get('deta', np.nan) for v in ship_clips.values()])),
                               assa=float(np.nanmean([v.get('assa', np.nan) for v in ship_clips.values()])),
                               ships_tracked=int(sum(v.get('ships_tracked', 0) for v in ship_clips.values())),
                               false_tracks=int(sum(v.get('false_tracks', 0) for v in ship_clips.values())),
                               false_dets_per_frame=float(np.mean([np.mean(v['false_dets']) for v in ship_clips.values()])))
    if empty:
        out['empty_clips'] = dict(clips=len(empty), false_dets_per_frame=float(np.mean([np.mean(v['false_dets']) for v in empty.values()])),
                                  false_tracks=int(sum(v.get('n_tracks', 0) for v in empty.values())))
    return out


def print_summary(s, title=''):
    print('== ' + title)
    for k in ['all'] + SIZE_NAMES:
        t = s.get(k)
        if not t:
            continue
        f = lambda v, fmt: ('n/a' if v is None else fmt % v)
        print('  %-16s ship-frames %4d | 1 signature found %s | 2 matched %.2f, placement median %s m, p90 %s m | 3 centre hit %.2f, mask IoU %s'
              % (k, t['ship_frames'], f(t['signature_found'], '%.2f'), t['matched'], f(t['place_med_m'], '%.1f'), f(t['place_p90_m'], '%.1f'), t['centre_hit'], f(t['mask_iou'], '%.2f')))
    sh = s['ships']
    print('  ships found (centre hit in >= half the frames): %d / %d  %s' % (sh['found_half_frames'], sh['total'], sh['by_size']))
    if 'tracking' in s:
        t = s['tracking']
        print('  tracking: HOTA %.3f DetA %.3f AssA %.3f | ships tracked %d | false tracks %d | false detections per frame %.2f' % (t['hota'], t['deta'], t['assa'], t['ships_tracked'], t['false_tracks'], t['false_dets_per_frame']))
    if 'empty_clips' in s:
        t = s['empty_clips']
        print('  empty clips (%d): false detections per frame %.2f, false tracks %d' % (t['clips'], t['false_dets_per_frame'], t['false_tracks']))
