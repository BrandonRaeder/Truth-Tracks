"""SIMULATED sensor/tracker output for TruthTracks track products (not ground truth).

Turns the per-frame ground truth of a recorded clip into what an automatic EO video tracker would report:
  * detection per frame and target with probability p_max * logistic((size_px - size50) / slope) * visibility ramp,
    where size_px = sqrt(area of the amodal box) and visibility comes from the label pass (rendered pixels of the
    instance vs the class's unoccluded fill), so occlusion and range drive missed detections;
  * geolocation error: per-clip bias (bias_mrad x slant range, floor bias_floor_m) + per-detection noise
    pixel_sigma_px x slant range / focal length; image boxes jittered by pixel_sigma_px;
  * alpha-beta (constant-velocity) tracker per hypothesis with M-of-N confirmation, coasting (AUTOMATIC_PREDICTED
    points) up to coast_s, then drop -> a later re-detection starts a new track number (track break);
  * identity swaps: when two same-family targets come within swap_distance_m and one is partly occluded, their
    tracker assignments are exchanged with probability swap_probability (once per encounter);
  * persistent clutter sources (Poisson, clutter_per_s, mean life clutter_life_s = 0.4 s) that can become false tracks;
  * report latency latency_s (state time vs report time; both recorded).
Every row keeps the ground-truth target it follows (gt_target) so the output can be scored. Parameters per point of
view live in data/tracks/track_profiles_v1.json. Deterministic for a given seed.
"""
from __future__ import annotations

import hashlib
import math
import uuid as uuidlib

import numpy as np

import misb_klv_v1 as klv


class SimTrack:
    def __init__(self, number, cls, uid):
        self.target_id = 'sim_%05d' % number
        self.cls, self.int_id, self.uuid, self.attrs = cls, number, uid, {}
        self.times = None


def _steady_cov(alpha, beta, sigma, dt):
    den = alpha * (4 - 2 * alpha - beta)
    if den <= 0 or dt <= 0:
        return sigma, sigma, 0.0
    var_x = sigma ** 2 * (2 * alpha ** 2 + beta * (2 - 3 * alpha)) / den
    var_v = sigma ** 2 / dt ** 2 * 2 * beta ** 2 / den
    cov_xv = sigma ** 2 / dt * beta * (2 * alpha - beta) / den
    return math.sqrt(max(var_x, 1e-8)), math.sqrt(max(var_v, 1e-8)), cov_xv


def simulate(run, boxes, fp, seed=0):
    from track_export_v1 import class_info, utc_at, iso, utc_us, clip_box, project
    P = run['pov']['sensor']
    h = int(hashlib.sha256(('%s:%d' % (run['clip'], seed)).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    frames = sorted(run['frames'], key=lambda f: f['time_s'])
    W, H = run['width'], run['height']
    geo = run['geo']
    sat = run.get('satellite')
    # slant range per frame: satellite range when spaceborne, else camera distance
    def slant(k, f, pos):
        if sat is not None and k < len(sat.get('frames', [])):
            return sat['frames'][k]['slant_range_m']
        return float(np.linalg.norm(pos - f['cam']))
    ranges = []
    for k, f in enumerate(frames):
        c = fp.get(f['frame'], {}).get('center')
        if c is not None:
            ranges.append(slant(k, f, c))
    med_range = float(np.median(ranges)) if ranges else 100.0
    sigma_b = max(P['bias_floor_m'], P['bias_mrad'] * 1e-3 * med_range)
    bias = np.array([*rng.normal(0, sigma_b / math.sqrt(2), 2), 0.0])
    hz = run.get('report_hz', 10.0)
    step = max(1, int(round(run['fps'] / hz))) if run['fps'] > hz else 1
    trackers, gt_to_trk, next_number = {}, {}, [1001]
    stats = {'detections': 0, 'missed': 0, 'id_swaps': 0, 'track_breaks': 0, 'false_tracks': 0, 'clutter_detections': 0}
    checked_pairs, rows, mot, vmti = set(), [], [], []
    clutter = []  # [ground point, frames left, id]
    gt_seen_tracker = {}
    prev_t = None

    def new_tracker(gt, cls, z, t, sig):
        key = len(trackers) + 1
        trackers[key] = {'gt': gt, 'cls': cls, 'x': z.copy(), 'v': np.zeros(3), 'last': t, 'hits': [t], 'confirmed': False,
                         'number': None, 'sig': sig, 'alive': True, 'track': None, 'first': t, 'box': None, 'n_pts': 0}
        return key

    for k, f in enumerate(frames):
        t = f['time_s']
        dtf = (t - prev_t) if prev_t is not None else (1.0 / max(1.0, run['fps']))
        prev_t = t
        fc = fp.get(f['frame'], {}).get('center')
        dets = []
        frame_boxes = boxes.get(f['frame'], {})
        cand = []
        if frame_boxes:
            for tid, inst in frame_boxes.items():
                cand.append((tid, clip_box(inst['amodal_box'], W, H), inst['visibility']))
        elif not run['labels']:  # no label pass: project ground truth with nominal class dimensions, no occlusion
            for tid, tr in run['tracks'].items():
                s = tr.at(t)
                if s is None:
                    continue
                dims = class_info(run, tr.cls)['dims_m']
                p = project(f, np.array([s[0], s[1], s[2] + dims[2] / 2]))
                if p is None or not (0 <= p[0] < W and 0 <= p[1] < H):
                    continue
                half = 0.5 * max(dims[0], dims[1]) * f['fx'] / p[2]
                cand.append((tid, [p[0] - half, p[1] - half, p[0] + half, p[1] + half], 1.0))
        for tid, box, vis in cand:
            tr = run['tracks'][tid]
            s = tr.at(t)
            if s is None:
                continue
            size = math.sqrt(max(0.0, (box[2] - box[0] + 1) * (box[3] - box[1] + 1)))
            vis_f = min(1.0, max(0.0, (vis - P['min_visibility']) / max(1e-6, P['full_visibility'] - P['min_visibility'])))
            pd = P['p_max'] / (1 + math.exp(-(size - P['size50_px']) / P['size_slope_px'])) * vis_f
            if rng.random() >= pd:
                stats['missed'] += 1
                continue
            pos = np.array(s[:3])
            sig = max(0.05, P['pixel_sigma_px'] * slant(k, f, pos) / f['fx'])
            z = pos + bias + np.array([rng.normal(0, sig), rng.normal(0, sig), rng.normal(0, 0.3 * sig)])
            nb = [box[0] + rng.normal(0, P['pixel_sigma_px']), box[1] + rng.normal(0, P['pixel_sigma_px']),
                  box[2] + rng.normal(0, P['pixel_sigma_px']), box[3] + rng.normal(0, P['pixel_sigma_px'])]
            dets.append({'gt': tid, 'cls': tr.cls, 'z': z, 'sig': sig, 'box': clip_box(nb, W, H), 'vis': vis, 'pos': pos})
            stats['detections'] += 1
        # clutter sources
        if fc is not None:
            for _ in range(rng.poisson(P['clutter_per_s'] / max(1.0, run['fps']))):
                u, v = rng.uniform(0, W), rng.uniform(0, H)
                from track_export_v1 import ground_point
                g, _ = ground_point(run, f, u, v, fc[2])
                f.pop('depth_cache', None)
                if g is not None:
                    stats['clutter_sources'] = stats.get('clutter_sources', 0) + 1
                    clutter.append([g, int(rng.geometric(1.0 / max(1.0, P.get('clutter_life_s', 0.4) * run['fps']))), u, v,
                                    stats['clutter_sources']])
        for c in clutter:
            if c[1] > 0 and rng.random() < 0.7:
                sig = max(0.05, P['pixel_sigma_px'] * slant(k, f, c[0]) / f['fx'])
                z = c[0] + bias + np.array([rng.normal(0, sig), rng.normal(0, sig), 0])
                half = 2 + rng.uniform(0, 3)
                dets.append({'gt': None, 'cls': 'unknown', 'z': z, 'sig': sig, 'vis': 1.0, 'pos': c[0], 'clutter': c[4],
                             'box': clip_box([c[2] - half, c[3] - half, c[2] + half, c[3] + half], W, H)})
                stats['clutter_detections'] += 1
            c[1] -= 1
        clutter = [c for c in clutter if c[1] > 0]
        # identity swaps between nearby, partly occluded targets of the same family
        real = [d for d in dets if d['gt'] is not None]
        for i in range(len(real)):
            for j in range(i + 1, len(real)):
                a, b = real[i], real[j]
                fa, fb = class_info(run, a['cls'])['family'], class_info(run, b['cls'])['family']
                if fa != fb or np.linalg.norm(a['pos'][:2] - b['pos'][:2]) > P['swap_distance_m']:
                    continue
                if min(a['vis'], b['vis']) > 0.6:
                    continue
                pair = tuple(sorted((a['gt'], b['gt'])))
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                ta, tb = gt_to_trk.get(a['gt']), gt_to_trk.get(b['gt'])
                if ta and tb and rng.random() < P['swap_probability']:
                    gt_to_trk[a['gt']], gt_to_trk[b['gt']] = tb, ta
                    stats['id_swaps'] += 1
        # association + update
        updated = set()
        for d in dets:
            gkey = d['gt'] if d['gt'] is not None else ('clutter', d['clutter'])
            key = gt_to_trk.get(gkey)
            if key is None or not trackers[key]['alive']:
                if key is not None and d['gt'] is not None:
                    stats['track_breaks'] += 1
                key = new_tracker(d['gt'], d['cls'], d['z'], t, d['sig'])
                gt_to_trk[gkey] = key
            else:
                tk = trackers[key]
                dtk = max(1e-3, t - tk['last'])
                xp = tk['x'] + tk['v'] * dtk
                r = d['z'] - xp
                tk['x'] = xp + P['alpha'] * r
                tk['v'] = tk['v'] + P['beta'] * r / dtk
                tk['last'] = t
                tk['hits'].append(t)
                tk['sig'] = d['sig']
                tk['gt_now'] = d['gt']
            trackers[key]['box'] = d['box']
            trackers[key]['detected_at'] = t
            updated.add(key)
        sframe_targets = []
        for key, tk in trackers.items():
            if not tk['alive']:
                continue
            detected = key in updated
            if not detected and t - tk['last'] > P['coast_s']:
                tk['alive'] = False
                if tk['confirmed'] and tk['track_rows']:
                    tk['track_rows'][-1]['terminated'] = True
                continue
            if not tk['confirmed']:
                win = [x for x in tk['hits'] if x > t - P['confirm_window'] * dtf - 1e-6]
                if len(win) >= P['confirm_hits']:
                    tk['confirmed'] = True
                    tk['number'] = next_number[0]
                    next_number[0] += 1
                    tk['uuid'] = str(uuidlib.uuid5(uuidlib.UUID('5b1f0c0e-7d6a-4c55-9a39-1c1b5e7a7d31'),
                                                   'truthtracks:%s:sensor:%d:%d' % (run['clip'], seed, tk['number'])))
                    tk['track'] = SimTrack(tk['number'], tk['cls'], tk['uuid'])
                    tk['track_rows'] = []
                    if tk['gt'] is None:
                        stats['false_tracks'] += 1
                else:
                    continue
            # state at t (predict when coasting)
            x = tk['x'] if detected else tk['x'] + tk['v'] * (t - tk['last'])
            v = tk['v']
            sx, sv, cxv = _steady_cov(P['alpha'], P['beta'], tk['sig'], dtf)
            if not detected:
                sx = math.hypot(sx, sv * (t - tk['last']))
            tk['n_pts'] += 1
            gt_follow = tk.get('gt_now', tk['gt'])
            if k % step == 0:
                lat, lon, msl, hae = geo.to_lla(x[0], x[1], x[2])
                sp = math.hypot(v[0], v[1])
                row = dict(track=tk['track'], t=t, lat=float(lat), lon=float(lon), msl=float(msl), hae=float(hae),
                           e=x[0], n=x[1], u=x[2], ve=v[0], vn=v[1], vu=v[2], speed=sp,
                           course=(math.degrees(math.atan2(v[0], v[1])) % 360.0) if sp > 0.3 else None,
                           number=tk['number'], uuid=tk['uuid'], type='AUTOMATIC_ESTIMATED' if detected else 'AUTOMATIC_PREDICTED',
                           sigma=sx, sigma_v=sv, sigma_z=max(0.3, 0.3 * sx), cov_xv=cxv, gt_target=gt_follow or '',
                           report_utc=iso(utc_at(run, t + P['latency_s']), 6), detected=int(detected), ce=2.146 * sx,
                           le=1.645 * max(0.3, 0.3 * sx), quality=max(1, min(15, int(15 - 2 * math.log2(1 + sx)))),
                           class_conf=90 if tk['gt'] is not None else 30, in_view=None)
                rows.append(row)
                tk['track_rows'].append(row)
            if detected and tk['box'] is not None:
                x0, y0, x1, y1 = tk['box']
                mot.append([f['frame'] + 1, tk['number'], '%.2f' % x0, '%.2f' % y0, '%.2f' % (x1 - x0 + 1), '%.2f' % (y1 - y0 + 1),
                            '%.3f' % (0.9 if tk['gt'] is not None else 0.3), -1, -1, -1])
                la, lo, _, ha = geo.to_lla(x[0], x[1], x[2])
                sframe_targets.append({'target_id': tk['number'], 'box': (int(x0), int(y0), int(round(x1)), int(round(y1))),
                                       'centroid': (int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2))), 'priority': 1,
                                       'confidence': 90 if tk['gt'] is not None else 30, 'history': tk['n_pts'],
                                       'location': {'lat': float(la), 'lon': float(lo), 'hae': float(ha), 'sig': [min(650, sx)] * 3},
                                       'tracker': {'uuid': tk['uuid'], 'status': 1, 'start_us': utc_us(utc_at(run, tk['first'])),
                                                   'end_us': utc_us(utc_at(run, t)), 'confidence': 90, 'num_points': tk['n_pts'],
                                                   'velocity': {'enu': [float(v[0]), float(v[1]), float(v[2])], 'sig': [min(650, sv)] * 3}}})
        hfov = math.degrees(2 * math.atan(W / 2 / f['fx']))
        vfov = math.degrees(2 * math.atan(H / 2 / f['fy']))
        vmti.append(klv.encode_vmti_packet({'time_us': utc_us(utc_at(run, t + P['latency_s'])),
                                            'system_name': 'TruthTracks SIMULATED tracker', 'frame_number': f['frame'] + 1,
                                            'width': W, 'height': H, 'sensor': 'EO', 'hfov': hfov, 'vfov': vfov,
                                            'targets': sframe_targets, 'total': len(sframe_targets)}))
    summary = {'label': 'SIMULATED SENSOR OUTPUT - synthetic tracker model, not ground truth',
               'pov': run['pov_name'], 'parameters': P, 'seed': seed, 'bias_m': bias.tolist(), 'bias_sigma_m': sigma_b,
               'median_slant_range_m': med_range, 'tracks_reported': len({r['number'] for r in rows}), **stats,
               'summary': 'pov=%s seed=%d' % (run['pov_name'], seed),
               'model': __doc__.strip().splitlines()[0]}
    return rows, summary, {'mot': mot, 'vmti': vmti}
