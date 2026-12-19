"""MIT. ocean_easy_v1: one clip end to end (scenario -> tracks -> placement -> motion -> two-channel synthesis -> frames ->
labels / truth -> detectability gate) and the split driver. See easy_gen.py for the model description.

    <radar venv python> tools/ocean_easy/easy_clip.py --out $TT_WORK_ROOT/Dataset/ocean_easy_v1 --split train --start 0 --count 500
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import easy_gen as EG  # noqa: E402
import easy_geom as G  # noqa: E402
import easy_gate as GATE  # noqa: E402
from easy_gen import S2, cio, orbit, vs, C, DURATION, PIX  # noqa: E402

DEFAULT_CFG = dict(half=750.0, speed=(1.0, 6.0), graze=(40.0, 60.0), squint=(-15.0, 15.0), wind=(3.0, 12.0), manoeuvre_frac=1 / 3,
                   clutter_spacing_m=1.0, wave_grid_m=3.0, chunk_s=0.1, nesz_db=None, wake=True, clutter=True, n_ships=None,
                   texture_nu_min=5.0, hull_variation=True, gate_margin_db=10.0, gate_frac=0.9)


def build_ships(sc):
    ships = []
    vmin = max(min([r['speed_mps'] for r in sc['ships_request']] + [1.0]), 0.8)
    kt = np.arange(-(EG.WAKE_LEN + 60.0) / vmin - 5.0, DURATION + 0.5, 0.1)
    for r in sc['ships_request']:
        base = EG.HULLS[r['model']]
        ls, bs = float(r.get('length_scale', 1.0)), float(r.get('beam_scale', 1.0))
        sc3 = np.array([ls, bs, ls])
        hull = dict(base, length_m=base['length_m'] * ls, beam_m=base['beam_m'] * bs, draft_m=base['draft_m'] * ls, height_m=base['height_m'] * ls,
                    bounds_flu_m=(np.array(base['bounds_flu_m']) * sc3[None]).tolist())
        v, psi = EG.kin_track(r, hull, kt)
        ships.append(dict(id=r['id'], model=r['model'], display_name=hull.get('display_name'), class_name='ship',
                          base_length_m=base['length_m'], length_scale=ls, beam_scale=bs, house=r.get('house'),
                          length_m=hull['length_m'], beam_m=hull['beam_m'], draft_m=hull['draft_m'], height_m=hull['height_m'],
                          bounds_flu_m=hull['bounds_flu_m'], size_class=G.size_class(hull['length_m']), manoeuvre=r['manoeuvre'],
                          speed_command_mps=r['speed_mps'], heading_command_deg=r['heading_deg'], wake=True,
                          kt=kt, kv=v, kpsi=psi, kpos=EG.integrate_track(v, psi, kt)))
    return ships


def fleet_motion(sc, ships, work_dir, route_seed=1):
    """Replace the kinematic + wave-following motion by the v2 model (tools/prepare_fleet_v2.py: Clarke83 manoeuvring and
    spectral-pressure heave / roll / pitch on the real hull meshes) at the positions and headings already placed."""
    import easy_fleet_v2 as FV
    mans = []
    for s in ships:
        m = s['manoeuvre']
        v0 = float(s['speed_command_mps'])
        psi0 = float(np.interp(0.0, s['kt'], s['kpsi']))
        v2m = dict(motion_model='clarke83_spectral_pressure', t_on=float(m.get('t_on', 0.0)), v0=v0, type='straight')
        if m['type'] == 'arc':
            v2m.update(type='arc', rate_deg_s=-math.degrees(m['rate_rad_s']))            # v2: CCW positive; easy: compass (clockwise) positive
        elif m['type'] == 's_turn':
            per = max(2.0 * (DURATION - m['t_on']), 6.0)
            v2m.update(type='s_turn', period_s=per, amplitude_deg=-math.degrees(m['rate_rad_s']) * per / (2 * math.pi))
        elif m['type'] == 'speed_change':
            v1 = float(np.clip(v0 + m['accel_mps2'] * (DURATION - m['t_on']), 0.8, 6.5))
            v2m.update(type='speed_change', v1=v1, accel_mps2=abs(m['accel_mps2']), rate_deg_s=0.0)
        if v2m['type'] == 'straight':
            v2m['t_on'] = 0.0
        v2m['easy_rec0'] = [float(np.interp(0.0, s['kt'], s['kpos'][:, 0])), float(np.interp(0.0, s['kt'], s['kpos'][:, 1]))]
        v2m['easy_yaw'] = math.pi / 2 - psi0
        mans.append(v2m)
    secs = FV.run_fleet(Path(work_dir) / 'fleet', sc, [s['model'] for s in ships], [s['speed_command_mps'] for s in ships], mans, route_seed=route_seed)
    fl, man = FV.read_fleet(Path(work_dir) / 'fleet')
    assert len(fl) == len(ships), (len(fl), len(ships))
    used = set()
    for s, m in zip(ships, mans):
        # match by model and nearest start position
        best = min((j for j in range(len(fl)) if j not in used and fl[j]['model'] == s['model']),
                   key=lambda j: np.hypot(fl[j]['pose_pos'][0][0] - m['easy_rec0'][0], fl[j]['pose_pos'][0][1] - m['easy_rec0'][1]))
        used.add(best)
        f = fl[best]
        s['fleet_id'] = f['id']
        s['pose_t'], s['pose_pos'], s['pose_quat'] = f['pose_t'], f['pose_pos'], f['pose_quat']
        P = kin_from_poses(s)
        s['seakeeping'] = dict(model='v2 prepare_fleet_v2: ' + str(f.get('motion_model')), v2_manoeuvre={k: v for k, v in m.items()},
                               manoeuvre_tracking=f.get('manoeuvre_tracking'), maximum_absolute_response=f.get('maximum_absolute_response'),
                               heave_rms_m=float(P[:, 2].std()), fleet_seconds=secs)
    return secs


def kin_from_poses(s, kt=None):
    """kinematic arrays (kt, kpos, kpsi, kv) used for the wake / past track, from a ship's 6-DOF poses: actual poses inside the
    recorded window, straight extrapolation at the first / last velocity outside it (the seakeeping pre-roll is straight)."""
    P, T, Q = np.array(s['pose_pos'], float), np.array(s['pose_t'], float), np.array(s['pose_quat'], float)
    yaw = np.unwrap(np.arctan2(2 * (Q[:, 3] * Q[:, 2] + Q[:, 0] * Q[:, 1]), 1 - 2 * (Q[:, 1] ** 2 + Q[:, 2] ** 2)))   # ENU, CCW from east
    psi = math.pi / 2 - yaw
    if kt is None:
        kt = s.get('kt')
    if kt is None:
        v0 = max(float(np.linalg.norm(P[4, :2] - P[0, :2]) / (T[4] - T[0])), 0.8)
        kt = np.arange(-(EG.WAKE_LEN + 60.0) / v0 - 5.0, DURATION + 0.5, 0.1)
    v_start = (P[4, :2] - P[0, :2]) / (T[4] - T[0])
    v_end = (P[-1, :2] - P[-5, :2]) / (T[-1] - T[-5])
    ke = np.where(kt < T[0], P[0, 0] + v_start[0] * (kt - T[0]), np.where(kt > T[-1], P[-1, 0] + v_end[0] * (kt - T[-1]), np.interp(kt, T, P[:, 0])))
    kn = np.where(kt < T[0], P[0, 1] + v_start[1] * (kt - T[0]), np.where(kt > T[-1], P[-1, 1] + v_end[1] * (kt - T[-1]), np.interp(kt, T, P[:, 1])))
    s['kt'] = kt
    s['kpos'] = np.stack([ke, kn], 1)
    s['kpsi'] = np.interp(kt, T, psi)
    s['kv'] = np.interp(kt, T[:-1], np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) / np.diff(T))
    return P


def ship_state(s, t):
    pos, R = S2.interp_pose(s, t)
    v, om = S2.pose_rates(s, t, h=0.2)
    hd = R[:2, 0] / (np.linalg.norm(R[:2, 0]) + 1e-12)
    return pos, R, v, om, hd


def signature_window(s, t, sat, satv, margin=10.0):
    """centre apparent position and rigid-body smear rectangle of the hull box (same construction as audit_v1 A2)"""
    pos, R, v, om, hd = ship_state(s, t)
    u, a, gr, r, los = G.look(sat, pos)
    q = G.apparent(sat, satv, pos, v)
    Kv = G.shift_per_mps(sat, satv, pos)
    lo, hi = np.array(s['bounds_flu_m'][0], float), np.array(s['bounds_flu_m'][1], float)
    lo[2], hi[2] = max(lo[2], 0.0), max(hi[2], 0.5)
    cb = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    rw = cb @ R.T
    dvl = np.cross(om, rw) @ los
    off = rw[:, :2] - np.outer(rw[:, 2] * math.tan(gr), u) + np.outer(dvl, Kv)
    ou, oa = off @ u, off @ a
    return dict(q=q, cu=float((ou.max() + ou.min()) / 2), ca=float((oa.max() + oa.min()) / 2), hu=float((ou.max() - ou.min()) / 2 + margin),
                ha=float((oa.max() - oa.min()) / 2 + margin), v_los=float(v @ los), shift=(q - pos[:2]), k=float(np.linalg.norm(Kv)),
                Kv=Kv, pos=pos, v=v, hd=hd, graze=gr, layover=float(np.mean(rw[:, 2]) * math.tan(gr)), om=om)


def frame_geometry(col, rx2, origin, B, aim):
    """frame plan (same rule as easy_gen.form_frames) and the scene-level geometry of every frame"""
    t = np.asarray(col.pvp['TxTime'], np.float64)
    t = t - t[0]
    nb = int(round(EG.CPI_S / EG.BLOCK_S))
    stride = int(round(EG.STEP_S / EG.BLOCK_S))
    block = len(t) // int(round(DURATION / EG.BLOCK_S))
    starts = np.arange(0, len(t) // block - nb + 1, stride)[:EG.N_FRAMES]
    aim3 = np.array([aim[0], aim[1], 0.0])
    fr, sats, satvs, tc = [], [], [], []
    for k, s_ in enumerate(starts):
        p0, p1 = s_ * block, (s_ + nb) * block - 1
        pc = (p0 + p1) // 2
        tck = 0.5 * (t[p0] + t[p1])
        pc1 = (0.5 * (col.pvp['TxPos'][pc] + col.pvp['RcvPos'][pc]) - origin) @ B.T
        pc2 = (0.5 * (col.pvp['TxPos'][pc] + rx2[pc]) - origin) @ B.T
        sv = np.asarray(col.pvp['TxVel'][pc]) @ B.T
        u, a, gr, r, los = G.look(pc1, aim3)
        Kv = G.shift_per_mps(pc1, sv, aim3)
        sats.append(pc1)
        satvs.append(sv)
        tc.append(tck)
        fr.append(dict(frame=k, t_center_s=float(tck), cpi_start_s=float(t[p0]), cpi_end_s=float(t[p1]), pulses=[int(p0), int(p1)],
                       phase_centre_1_enu_m=pc1.tolist(), phase_centre_2_enu_m=pc2.tolist(), platform_velocity_enu_mps=sv.tolist(),
                       graze_deg=float(math.degrees(gr)), look_enu=los.tolist(), ground_look_en=u.tolist(), iso_range_en=a.tolist(),
                       slant_range_m=float(r), shift_en_m_per_mps_los=Kv.tolist()))
    return fr, sats, satvs, np.array(tc)


def ship_truth(ships, fr, sats, satvs, tc, half, aim, prf, lam):
    """truth-only records (signature windows, shadow / wake polygons, flags), labels (true footprints) and gate windows"""
    truth_ships, labels_ships, wins = [], [], []
    nf = len(fr)

    def inside(P, m=0.0):
        return bool((np.abs(P[:, 0] - aim[0]) <= half - m).all() and (np.abs(P[:, 1] - aim[1]) <= half - m).all())
    for s in ships:
        sol = G.hull_solid(s['length_m'], s['beam_m'], s['height_m'], s.get('house'))
        outline = G.outline_body(s['length_m'], s['beam_m'])
        tfr, lfr, w_ = [], [], []
        for k in range(nf):
            sw = signature_window(s, tc[k], sats[k], satvs[k])
            q2 = G.apparent(np.asarray(fr[k]['phase_centre_2_enu_m']), satvs[k], sw['pos'], sw['v'])
            u, a, gr, r, los = G.look(sats[k], sw['pos'])
            fp = G.body_to_enu(outline, sw['pos'], sw['hd'])
            cot = 1.0 / math.tan(gr)
            shp = [fp, fp + sol['freeboard'] * cot * u]
            if sol['house']:
                hs = sol['house']
                rect = np.array([[hs['x0'], hs['hy']], [hs['x1'], hs['hy']], [hs['x1'], -hs['hy']], [hs['x0'], -hs['hy']]])
                shp.append(G.body_to_enu(rect, sw['pos'], sw['hd']) + hs['h'] * cot * u)
            shadow = G.convex_hull(np.concatenate(shp))
            wake = EG.wake_polygon(s, tc[k])
            sigc = np.array([sw['q'] + (sw['cu'] + du) * u + (sw['ca'] + da) * a for du, da in
                             ((-sw['hu'], -sw['ha']), (sw['hu'], -sw['ha']), (sw['hu'], sw['ha']), (-sw['hu'], sw['ha']))])
            tfr.append(dict(frame=k, t_s=float(tc[k]), signature_enu_m=dict(ch1=sw['q'].tolist(), ch2=q2.tolist()), v_los_mps=sw['v_los'],
                            shift_en_m=sw['shift'].tolist(), k_m_per_mps=sw['k'], shift_per_mps_en=sw['Kv'].tolist(),
                            signature_window=dict(centre_offset_range_m=sw['cu'], centre_offset_iso_m=sw['ca'], half_range_m=sw['hu'],
                                                  half_iso_m=sw['ha'], corners_enu_m=sigc.tolist()),
                            layover_offset_m=sw['layover'], shadow_polygon_enu_m=shadow.tolist(), wake_polygon_enu_m=wake.tolist(),
                            in_image=dict(footprint=inside(fp), footprint_margin30=inside(fp, EG.MARGIN), signature=inside(sigc),
                                          signature_margin30=inside(sigc, EG.MARGIN), shadow=inside(shadow, EG.MARGIN), wake=inside(wake, EG.MARGIN)),
                            wrap=bool(abs(sw['v_los']) > prf * lam / 4), roll_pitch_yaw_rate_rad_s=sw['om'].tolist()))
            lfr.append(dict(frame=k, t_s=float(tc[k]), centre_enu_m=sw['pos'].tolist(), velocity_enu_mps=sw['v'].tolist(),
                            heading_deg=float(math.degrees(math.atan2(sw['hd'][0], sw['hd'][1])) % 360), footprint_enu_m=fp.tolist()))
            w_.append((float(sw['q'][0]), float(sw['q'][1]), sw['cu'], sw['ca'], sw['hu'], sw['ha']))
        wins.append(w_)
        flags = [f['in_image'] for f in tfr]
        lay = all(f['footprint_margin30'] and f['signature_margin30'] and f['shadow'] and f['wake'] for f in flags)
        truth_ships.append(dict(id=s['id'], model=s['model'], layout_ok=bool(lay), frames=tfr))
        labels_ships.append(dict(id=s['id'], model=s['model'], class_name='ship', size_class=s['size_class'], length_m=s['length_m'],
                                 beam_m=s['beam_m'], frames=lfr))
    why = ['%s layout' % t_['id'] for t_ in truth_ships if not t_['layout_ok']]
    gs = 5.0
    ax = np.arange(-half + gs / 2, half, gs)
    Eg_, Ng_ = np.meshgrid(ax + aim[0], ax + aim[1])

    def um(T, L):
        m = G.poly_mask(np.array(L['footprint_enu_m']), Eg_, Ng_) | G.poly_mask(np.array(T['signature_window']['corners_enu_m']), Eg_, Ng_)
        for key in ('shadow_polygon_enu_m', 'wake_polygon_enu_m'):
            m |= G.poly_mask(np.array(T[key]), Eg_, Ng_)
        return m
    for i in range(len(ships)):
        for j in range(i + 1, len(ships)):
            for k in (0, nf // 2, nf - 1):
                if (um(truth_ships[i]['frames'][k], labels_ships[i]['frames'][k]) & um(truth_ships[j]['frames'][k], labels_ships[j]['frames'][k])).any():
                    why.append('%s/%s overlap' % (ships[i]['id'], ships[j]['id']))
                    break
    return truth_ships, labels_ships, wins, why


def run_clip(root, split, idx, cfg, extra_points=None, keep=True, log=print, hooks=None):
    """hooks (optional, used by the Unreal-driven runner): sample(attempt) -> scenario; ships(sc, ctx) -> ship list with poses
    (v2 ships.json schema) and the kinematic arrays; labels(labels_ships, truth_ships, ships, ctx) edits the labels before
    writing; cdir = clip folder; keep_dir = True writes into an existing folder; state_name = state file name."""
    hooks = hooks or {}
    cdir = Path(hooks['cdir']) if hooks.get('cdir') else Path(root) / split / 'clips' / ('c%06d' % idx)
    state_name = hooks.get('state_name', 'state.json')
    if (cdir / state_name).is_file() and json.loads((cdir / state_name).read_text()).get('done'):
        return json.loads((cdir / state_name).read_text())
    t_all = time.perf_counter()
    rejects = []
    for attempt in range(8):
        tm = {}
        t0 = time.perf_counter()
        sc = hooks['sample'](attempt) if hooks.get('sample') else EG.sample_scenario(split, idx, cfg, attempt)
        ps, origin, B, aim = EG.design(sc)
        sar = sc['sar']
        half = sar['scene_half_m']
        graze = math.radians(sc['geometry']['graze_deg'])
        lam = C / sar['fc_hz']
        sc['geometry']['az_res_cpi_m'] = lam * sc['geometry']['slant_range_m'] / (2 * sc['geometry']['v_perp_mps'] * EG.CPI_S)
        window = 2 * (2 * half * math.sqrt(2)) * math.cos(graze) / C * 1.25 + 0.4e-6
        col, info = orbit.build_collect(ps, duration_s=DURATION, prf=sar['prf_hz'], fc_hz=sar['fc_hz'], bandwidth_hz=sar['bandwidth_hz'],
                                        window_s=window, image_half_m=half, name='TRUTHTRACKS-OCEAN-EASY-V1')
        n_p, ns = col.num_vectors, col.num_samples
        vhat = col.pvp['TxVel'] / np.linalg.norm(col.pvp['TxVel'], axis=1)[:, None]
        rx2 = np.asarray(col.pvp['RcvPos'], np.float64) + sar['baseline_m'] * vhat       # second receive phase centre, ahead along track
        col2 = copy.copy(col)
        col2.pvp = dict(col.pvp)
        col2.pvp['RcvPos'] = rx2
        pm = n_p // 2
        sat_mid = (0.5 * (col.pvp['TxPos'][pm] + col.pvp['RcvPos'][pm]) - origin) @ B.T
        satv_mid = np.asarray(col.pvp['TxVel'][pm]) @ B.T
        fr, sats, satvs, tc = frame_geometry(col, rx2, origin, B, aim)
        nf = len(fr)
        assert nf == EG.N_FRAMES, nf
        tm['design_s'] = time.perf_counter() - t0
        # ---- ships: tracks, placement (redrawn on POSITION only), wave-following motion, exact layout check before any synthesis
        t0 = time.perf_counter()
        ok_layout = False
        ships, truth_ships, labels_ships, wins = [], [], [], []
        for ptry in range(6):
            if hooks.get('ships'):
                ctx = dict(sat_mid=sat_mid, satv_mid=satv_mid, fr=fr, sats=sats, satvs=satvs, tc=tc, half=half, aim=aim, lam=lam, attempt=attempt, tm=tm)
                ships = hooks['ships'](sc, ctx)
                truth_ships, labels_ships, wins, why = ship_truth(ships, fr, sats, satvs, tc, half, aim, sar['prf_hz'], lam)
                ok_layout = not why
                if why:
                    rejects.append(dict(attempt=attempt, reason='exact layout (external ships): ' + '; '.join(why)))
                break
            ships = build_ships(sc)
            rng = np.random.default_rng([sc['seed'], EG.h32(sc['split'] + sc['clip']), attempt, 5, ptry])
            Kvec, why = EG.place_ships(sc, ships, sat_mid, satv_mid, rng)
            if why:
                rejects.append(dict(attempt=attempt, position_try=ptry, reason='placement: ' + why))
                break
            if cfg.get('motion') == 'fleet_v2' and ships:
                tm['fleet_s'] = tm.get('fleet_s', 0.0) + fleet_motion(sc, ships, Path(root) / split / 'work' / sc['clip'], route_seed=1 + attempt * 10 + ptry)
            else:
                EG.seakeeping(ships, sc['sea'])
            truth_ships, labels_ships, wins, why = ship_truth(ships, fr, sats, satvs, tc, half, aim, sar['prf_hz'], lam)
            if not why:
                ok_layout = True
                break
            rejects.append(dict(attempt=attempt, position_try=ptry, reason='exact layout: ' + '; '.join(why)))
        tm['ships_s'] = time.perf_counter() - t0
        if not ok_layout:
            log('  %s/%s attempt %d: %s' % (split, sc['clip'], attempt, rejects[-1]['reason']))
            continue
        # ---- echo synthesis, both channels from the same scatterers
        t0 = time.perf_counter()
        sig1, sig2, synth, stats = EG.synthesize(sc, ships, col, rx2, origin, B, aim, cfg, extra_points=extra_points, log=log)
        tm['synth_total_s'] = time.perf_counter() - t0
        # ---- frames
        t0 = time.perf_counter()
        rho_g = C / (2 * sar['bandwidth_hz']) / math.cos(graze)
        cell = rho_g * sc['geometry']['az_res_cpi_m']
        cg_r = float(np.mean(vs._taylor(ns)))
        cal = 1.0 / (ns * cg_r * math.sqrt(cell))
        z1, tc2, plan, (xs, ys) = EG.form_frames(sig1, col, origin, B, aim, half, cal)
        z2, _, _, _ = EG.form_frames(sig2, col2, origin, B, aim, half, cal)
        del sig1, sig2
        assert len(tc2) == nf and np.allclose(tc2, tc, atol=1e-6)
        tm['frames_s'] = time.perf_counter() - t0
        n = z1.shape[1]
        t0 = time.perf_counter()
        V = sc['geometry']['platform_speed_mps']
        tau = sar['baseline_m'] / (2 * V)
        meta = dict(schema='truthtracks_ocean_easy_sar_v1', generator=EG.GEN_VERSION,
                    grid=dict(pixel_m=PIX, shape=[n, n], x_east_m=[float(xs[0]), float(xs[-1])], y_north_m=[float(ys[0]), float(ys[-1])],
                              frame='north-up scene ENU ground plane z=0, row 0 = north; pixel (col,row) centre: east = x_east_m[0] + col*pixel_m, north = y_north_m[0] - row*pixel_m'),
                    cpi_s=EG.CPI_S, step_s=EG.STEP_S, n_frames=nf, blocks_per_cpi=plan.n_blocks,
                    azimuth_taper='Hamming over %d blocks of %.3f s' % (plan.n_blocks, EG.BLOCK_S), range_window='Taylor -35 dB',
                    radar=dict(fc_hz=sar['fc_hz'], wavelength_m=lam, bandwidth_hz=sar['bandwidth_hz'], pol=sar['pol'], native_prf_hz=sar['native_prf_hz'],
                               effective_prf_hz=sar['prf_hz'], pulses=int(n_p), samples=int(ns),
                               thermal_noise='off' if sar.get('nesz_db') is None else 'NESZ %.1f dB' % sar['nesz_db']),
                    channels=dict(n=2, transmit='one, at phase centre 1', baseline_m=sar['baseline_m'], effective_baseline_m=sar['baseline_m'] / 2,
                                  platform_speed_mps=V, tau_s=tau, ati_phase_rad_per_mps_los=4 * math.pi * tau / lam,
                                  unambiguous_los_speed_mps=lam / (4 * tau), dpca_condition_baseline_m=2 * V / sar['native_prf_hz'],
                                  dpca_mismatch_frac=sar['baseline_m'] / (2 * V / sar['native_prf_hz']) - 1,
                                  convention='receive phase centre 2 is baseline_m AHEAD of phase centre 1 along the velocity; files ch1.npy (monostatic) and ch2.npy'),
                    resolution=dict(slant_range_m=C / (2 * sar['bandwidth_hz']), ground_range_m=rho_g, azimuth_cpi_m=sc['geometry']['az_res_cpi_m']),
                    geometry=dict(graze_deg=sc['geometry']['graze_deg'], squint_deg=sc['geometry']['squint_deg'], side=sc['geometry']['side'],
                                  scene_to_radar_azimuth_deg=sc['geometry']['azimuth_deg'], slant_range_m=sc['geometry']['slant_range_m'],
                                  scene_origin_llh=[sc['scene']['latitude'], sc['scene']['longitude'], 0.0], aimpoint_enu_m=sc['geometry']['aimpoint_enu_m']),
                    encoding=dict(files=dict(ch1='ch1.npy', ch2='ch2.npy'), dtype='float16', shape='[frame, row, col, 2] (real, imag)',
                                  value='complex amplitude; |z|^2 = RCS / (rho_ground_range * rho_azimuth_cpi) for a point target, about sigma0 + 2 dB for clutter (window noise bandwidths); no clipping'),
                    frames=fr)
        # ---- detectability gate (channel 1 magnitude)
        u_m, a_m = G.look(sat_mid, np.array([aim[0], aim[1], 0.0]))[:2]
        det = []
        if ships:
            db = (20 * np.log10(np.abs(z1) + 1e-12)).astype(np.float32)
            det = GATE.detect(db, float(xs[0]), float(ys[0]), PIX, wins, u_m, a_m, seed=EG.h32(sc['clip']) % 2 ** 31)
            # truth only: where the signature's power centroid lands after relocation with the TRUE velocity, relative to the
            # footprint centre, split along the radar look direction (layover) and along the hull
            for s, d, t_, l_, w_ in zip(ships, det, truth_ships, labels_ships, wins):
                for k in range(nf):
                    f, lf = t_['frames'][k], l_['frames'][k]
                    u, a = np.array(fr[k]['ground_look_en']), np.array(fr[k]['iso_range_en'])
                    qe, qn, cu, ca, hu, ha = w_[k]
                    R_ = math.hypot(hu, ha) + 2.0
                    c0, r0 = (qe - xs[0]) / PIX, (ys[0] - qn) / PIX
                    h_ = int(R_ / PIX) + 2
                    ra, rb = max(int(r0) - h_, 0), min(int(r0) + h_ + 1, n)
                    ca_, cb = max(int(c0) - h_, 0), min(int(c0) + h_ + 1, n)
                    res = None
                    if rb - ra > 2 and cb - ca_ > 2 and np.isfinite(d['clut'][k]):
                        im = db[k, ra:rb, ca_:cb]
                        EE, NN = np.meshgrid(xs[ca_:cb], ys[ra:rb])
                        de, dn = EE - qe, NN - qn
                        du, da = de * u[0] + dn * u[1], de * a[0] + dn * a[1]
                        mk = (np.abs(du - cu) <= hu) & (np.abs(da - ca) <= ha)
                        if mk.sum() >= 4:
                            vals = im[mk]
                            pk = float(vals.max())
                            sel = vals >= d['clut'][k] + max(12.0, 0.5 * (pk - d['clut'][k]))
                            if sel.sum() >= 1:
                                wgt = 10 ** ((vals[sel] - d['clut'][k]) / 10)
                                cen = np.array([(EE[mk][sel] * wgt).sum() / wgt.sum(), (NN[mk][sel] * wgt).sum() / wgt.sum()])
                                rel = cen - np.array(f['shift_en_m'])
                                off = rel - np.array(lf['centre_enu_m'][:2])
                                hd = np.array([math.sin(math.radians(lf['heading_deg'])), math.cos(math.radians(lf['heading_deg']))])
                                res = dict(signature_centroid_enu_m=cen.tolist(), relocated_centroid_enu_m=rel.tolist(), offset_en_m=off.tolist(),
                                           offset_m=float(np.linalg.norm(off)), along_look_m=float(off @ u), across_look_m=float(off @ a),
                                           along_hull_m=float(off @ hd), across_hull_m=float(off @ np.array([-hd[1], hd[0]])),
                                           pixels_used=int(sel.sum()), peak_db=pk)
                    f['relocated_centroid'] = res
            del db
        ok = True
        why = []
        for s, d, t_ in zip(ships, det, truth_ships):
            frac = float(np.mean(d['margin'] >= cfg['gate_margin_db']))
            t_['detectability'] = dict(scr_db=[float(x) for x in d['scr']], clutter_median_db=[float(x) for x in d['clut']],
                                       threshold_pfa1e3_db=d['thr'], threshold_empirical=d['thr_empirical'], n_false_alarm_windows=d['n_fa'],
                                       margin_db=[float(x) for x in d['margin']], gate_margin_db=cfg['gate_margin_db'],
                                       frac_frames_over_gate_margin=frac, passed=bool(frac >= cfg['gate_frac']))
            if frac < cfg['gate_frac']:
                ok = False
                why.append('%s detectability %.2f' % (s['id'], frac))
        tm['gate_s'] = time.perf_counter() - t0
        if not ok and not cfg.get('no_gate'):
            rejects.append(dict(attempt=attempt, reason='; '.join(sorted(set(why))),
                                ships=[(s['model'], s['speed_command_mps'], s['heading_command_deg']) for s in ships]))
            log('  %s/%s attempt %d rejected after synthesis: %s' % (split, sc['clip'], attempt, rejects[-1]['reason']))
            continue
        # ---- write
        t0 = time.perf_counter()
        if cdir.exists() and not hooks.get('keep_dir'):
            shutil.rmtree(cdir)
        for d_ in ('sar', 'labels', 'truth'):
            (cdir / d_).mkdir(parents=True, exist_ok=True)
        if hooks.get('labels'):
            hooks['labels'](labels_ships, truth_ships, ships, dict(fr=fr, tc=tc, aim=aim, half=half))
        for nm, z in (('ch1', z1), ('ch2', z2)):
            arr = np.empty(z.shape + (2,), np.float16)
            arr[..., 0] = z.real
            arr[..., 1] = z.imag
            np.save(cdir / 'sar' / (nm + '.npy'), arr)
        nonfinite = int((~np.isfinite(z1)).sum() + (~np.isfinite(z2)).sum())
        peak = float(max(np.abs(z1).max(), np.abs(z2).max()))
        (cdir / 'sar/sar_meta.json').write_text(json.dumps(meta, indent=1))
        (cdir / 'labels/labels.json').write_text(json.dumps(dict(
            schema='truthtracks_ocean_easy_labels_v1', clip=sc['clip'], split=split,
            note='footprint = plan-view outline of the hull at its TRUE ground position at the frame time (CPI centre); scene ENU metres',
            n_frames=nf, ships=labels_ships), indent=1))
        with open(cdir / 'labels/tracks.csv', 'w') as f:
            f.write('frame,time_s,target_id,class,east_m,north_m,up_m,velocity_east_mps,velocity_north_mps,velocity_up_mps,heading_deg,length_m,beam_m\n')
            for L_ in labels_ships:
                for x in L_['frames']:
                    f.write('%d,%.6f,%s,ship,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.2f,%.2f\n' % (
                        x['frame'], x['t_s'], L_['id'], *x['centre_enu_m'], *x['velocity_enu_mps'], x['heading_deg'], L_['length_m'], L_['beam_m']))
        (cdir / 'truth/truth.json').write_text(json.dumps(dict(schema='truthtracks_ocean_easy_truth_v1',
                                                               note='TRUTH ONLY: never read by input code', ships=truth_ships), indent=1))
        ships_out = []
        for s in ships:
            ships_out.append({k: v for k, v in s.items() if not k.startswith('_') and k not in ('kt', 'kv', 'kpsi', 'kpos')})
            ships_out[-1]['past_track'] = dict(t_s=s['kt'][::10].tolist(), pos_enu_m=s['kpos'][::10].tolist())
        (cdir / 'truth/ships.json').write_text(json.dumps(dict(
            schema='truthtracks_ocean_easy_ships_v1',
            frame='scene ENU (m); body FLU; quaternion xyzw body->ENU; poses at 30 Hz, t=0 first pulse', ships=ships_out)))
        sc['rejected_attempts'] = rejects
        sc['synthesis'] = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in stats.items()}
        sc['ships'] = [dict(id=s['id'], model=s['model'], length_m=s['length_m'], speed_command_mps=s['speed_command_mps'],
                            heading_command_deg=s['heading_command_deg'], manoeuvre=s['manoeuvre'], position_tries=s.get('position_tries'),
                            seakeeping=s.get('seakeeping'), rcs_model=s.get('rcs_model')) for s in ships]
        tm['write_s'] = time.perf_counter() - t0
        sc['timing'] = dict(tm, total_s=time.perf_counter() - t_all)
        (cdir / 'truth/scenario.json').write_text(json.dumps(sc, indent=1, default=float))
        size = sum(p.stat().st_size for p in cdir.rglob('*') if p.is_file())
        state = dict(done=True, clip=sc['clip'], split=split, n_ships=len(ships), attempts=attempt + 1, rejected=rejects, gate_ok=bool(ok),
                     seconds=time.perf_counter() - t_all, timing=tm, bytes=int(size), nonfinite=nonfinite, peak_amplitude=peak,
                     mean_sigma0_db=stats['mean_sigma0_db'], pulses=int(n_p), samples=int(ns), prf_hz=sar['prf_hz'],
                     detect_min_margin_db=[float(np.nanmin(d['margin'])) for d in det], models=[s['model'] for s in ships])
        (cdir / state_name).write_text(json.dumps(state, indent=1, default=float))
        if not keep:
            return state, z1, z2, meta, sc, ships, truth_ships, labels_ships
        return state
    raise RuntimeError('clip %s/%06d: no accepted attempt: %s' % (split, idx, rejects[-3:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='pilot')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--stride', type=int, default=1, help='with --offset: process clips start + offset + i * stride (parallel workers)')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--half', type=float, default=DEFAULT_CFG['half'])
    ap.add_argument('--speed', default='1,6')
    ap.add_argument('--spacing', type=float, default=DEFAULT_CFG['clutter_spacing_m'])
    ap.add_argument('--n-ships', type=int, default=None)
    ap.add_argument('--motion', default='easy', choices=['easy', 'fleet_v2'], help='fleet_v2: v2 ship-motion model on the real hull meshes (no hull variation)')
    a = ap.parse_args()
    cfg = dict(DEFAULT_CFG, half=a.half, speed=tuple(float(x) for x in a.speed.split(',')), clutter_spacing_m=a.spacing, n_ships=a.n_ships)
    if a.motion == 'fleet_v2':
        cfg.update(motion='fleet_v2', hull_variation=False)
    root = Path(a.out)
    (root / a.split).mkdir(parents=True, exist_ok=True)
    logf = root / a.split / ('progress_%d.log' % a.offset)
    for i in range(a.start + a.offset, a.start + a.count, a.stride):
        try:
            st = run_clip(root, a.split, i, cfg)
            line = '%s %s/c%06d ships %d attempts %d %.0f s %.0f MB margin %s' % (
                time.strftime('%H:%M:%S'), a.split, i, st['n_ships'], st['attempts'], st['seconds'], st['bytes'] / 1e6,
                ['%.0f' % m for m in st.get('detect_min_margin_db', [])])
        except Exception:  # noqa: BLE001
            line = '%s %s/c%06d FAILED\n%s' % (time.strftime('%H:%M:%S'), a.split, i, traceback.format_exc())
        print(line, flush=True)
        with open(logf, 'a') as f:
            f.write(line + '\n')


if __name__ == '__main__':
    main()
