"""MIT. ocean_real_v1 clip pipeline, in two stages so the CPU ship-motion work runs in parallel with the GPU radar work.

 plan stage (CPU; any python with numpy; starts the repo .venv for the v2 motion model):
     scenario -> radar geometry -> ship placement (footprint, displaced signature, shadow and wake of every ship inside the
     scene with a margin, at every frame, no overlap) -> v2 ship motion (prepare_fleet_v2) -> exact layout check -> plan.pkl
 sar stage (radar venv, GPU): per ocean scene, base synthesis once; per clip delta synthesis + thermal noise + 19 frames x 2
     channels + truth + detectability audit + write.

Detectability policy: a ship of the two small classes (< 40 m) that fails the audit is NOT placed (removed, clip re-synthesised
from the cached base); a larger ship that fails stays in the data and is marked ignore = true in labels / truth.

    python real_clip.py plan --out $TT_WORK_ROOT/Dataset/ocean_real_v1 --split pilot --start 0 --count 16 --offset 0 --stride 4
    python real_clip.py sar  --out $TT_WORK_ROOT/Dataset/ocean_real_v1 --split pilot --start 0 --count 16 [--wait]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_gen as RG  # noqa: E402
from real_gen import EG, G, S2, C, DURATION  # noqa: E402
import easy_clip as EC  # noqa: E402
import easy_gate as GATE  # noqa: E402
from easy_gen import cio, orbit, vs, PIX  # noqa: E402,F401


def geometry(sc):
    """radar pass, collect, second phase centre and frame geometry of a scenario (same construction as easy_clip.run_clip)"""
    ps, origin, B, aim = EG.design(sc)
    sar = sc['sar']
    half = sar['scene_half_m']
    graze = math.radians(sc['geometry']['graze_deg'])
    lam = C / sar['fc_hz']
    sc['geometry']['az_res_cpi_m'] = lam * sc['geometry']['slant_range_m'] / (2 * sc['geometry']['v_perp_mps'] * EG.CPI_S)
    window = 2 * (2 * half * math.sqrt(2)) * math.cos(graze) / C * 1.25 + 0.4e-6
    col, info = orbit.build_collect(ps, duration_s=DURATION, prf=sar['prf_hz'], fc_hz=sar['fc_hz'], bandwidth_hz=sar['bandwidth_hz'],
                                    window_s=window, image_half_m=half, name='TRUTHTRACKS-OCEAN-REAL-V1')
    vhat = col.pvp['TxVel'] / np.linalg.norm(col.pvp['TxVel'], axis=1)[:, None]
    rx2 = np.asarray(col.pvp['RcvPos'], np.float64) + sar['baseline_m'] * vhat
    col2 = copy.copy(col)
    col2.pvp = dict(col.pvp)
    col2.pvp['RcvPos'] = rx2
    pm = col.num_vectors // 2
    sat_mid = (0.5 * (col.pvp['TxPos'][pm] + col.pvp['RcvPos'][pm]) - origin) @ B.T
    satv_mid = np.asarray(col.pvp['TxVel'][pm]) @ B.T
    fr, sats, satvs, tc = EC.frame_geometry(col, rx2, origin, B, aim)
    assert len(fr) == EG.N_FRAMES, len(fr)
    return dict(origin=origin, B=B, aim=aim, col=col, col2=col2, rx2=rx2, sat_mid=sat_mid, satv_mid=satv_mid, fr=fr, sats=sats, satvs=satvs,
                tc=tc, half=half, lam=lam, graze=graze)


def kin_track(req, hull, t):
    v = np.full(len(t), req['speed_mps'], float)
    psi = np.full(len(t), math.radians(req['heading_deg']), float)
    m = req['manoeuvre']
    dt = np.diff(t, prepend=t[0])
    if m['type'] in ('arc', 's_turn'):
        ramp = np.clip((t - m['t_on']) / 1.5, 0, 1)
        r = m['rate_rad_s'] * ramp
        if m['type'] == 's_turn':
            tm = m['t_on'] + 0.5 * (DURATION - m['t_on'])
            r = r * np.clip((tm - t) / 1.5, -1, 1)
        psi = psi + np.cumsum(r * dt)
    elif m['type'] == 'speed_change':
        lo, hi = hull['speed_range_mps']
        v = np.clip(v + np.clip(t - m['t_on'], 0, None) * m['accel_mps2'], max(min(lo, req['speed_mps']), 0.5), max(hi, req['speed_mps']))
    return v, psi


def build_ships(sc):
    ships = []
    vmin = max(min([r['speed_mps'] for r in sc['ships_request']] + [1.0]), 0.8)
    kt = np.arange(-(EG.WAKE_LEN + 60.0) / vmin - 5.0, DURATION + 0.5, 0.1)
    for r in sc['ships_request']:
        hull = RG.HULLS[r['model']]
        v, psi = kin_track(r, hull, kt)
        ships.append(dict(id=r['id'], model=r['model'], display_name=hull.get('display_name'), class_name='ship', base_length_m=hull['length_m'],
                          length_scale=1.0, beam_scale=1.0, house=None, length_m=hull['length_m'], beam_m=hull['beam_m'], draft_m=hull['draft_m'],
                          height_m=hull['height_m'], bounds_flu_m=hull['bounds_flu_m'], size_class=hull['size_class'], manoeuvre=r['manoeuvre'],
                          speed_command_mps=r['speed_mps'], speed_state=r['speed_state'], planing=r['planing'], heading_command_deg=r['heading_deg'],
                          wake=bool(r['speed_mps'] >= 1.0), kt=kt, kv=v, kpsi=psi, kpos=EG.integrate_track(v, psi, kt)))
    return ships


def fleet_motion(sc, ships, work_dir, route_seed=1, workers=3):
    """v2 motion model at the placed positions / headings (Clarke83 manoeuvring + spectral-pressure seakeeping; planing craft
    above their displacement cap use v2 kinematic_planing_v1)"""
    import real_fleet as RF
    mans = []
    for s in ships:
        m = s['manoeuvre']
        v0 = float(s['speed_command_mps'])
        psi0 = float(np.interp(0.0, s['kt'], s['kpsi']))
        v2m = dict(motion_model='kinematic_planing_v1' if s['planing'] else 'clarke83_spectral_pressure', t_on=float(m.get('t_on', 0.0)), v0=v0, type='straight')
        if m['type'] == 'arc':
            v2m.update(type='arc', rate_deg_s=-math.degrees(m['rate_rad_s']))
        elif m['type'] == 's_turn':
            per = max(2.0 * (DURATION - m['t_on']), 6.0)
            v2m.update(type='s_turn', period_s=per, amplitude_deg=-math.degrees(m['rate_rad_s']) * per / (2 * math.pi))
        elif m['type'] == 'speed_change':
            v1 = float(np.interp(DURATION, s['kt'], s['kv']))
            v2m.update(type='speed_change', v1=v1, accel_mps2=abs(m['accel_mps2']), rate_deg_s=0.0)
        if v2m['type'] == 'straight':
            v2m['t_on'] = 0.0
        v2m['easy_rec0'] = [float(np.interp(0.0, s['kt'], s['kpos'][:, 0])), float(np.interp(0.0, s['kt'], s['kpos'][:, 1]))]
        v2m['easy_yaw'] = math.pi / 2 - psi0
        mans.append(v2m)
    secs = RF.run_fleet(Path(work_dir) / 'fleet', sc, [s['model'] for s in ships], [s['speed_command_mps'] for s in ships], mans,
                        route_seed=route_seed, workers=workers)
    fl, man = RF.read_fleet(Path(work_dir) / 'fleet')
    assert len(fl) == len(ships), (len(fl), len(ships))
    used = set()
    for s, m in zip(ships, mans):
        best = min((j for j in range(len(fl)) if j not in used and fl[j]['model'] == s['model']),
                   key=lambda j: np.hypot(fl[j]['pose_pos'][0][0] - m['easy_rec0'][0], fl[j]['pose_pos'][0][1] - m['easy_rec0'][1]))
        used.add(best)
        f = fl[best]
        s['fleet_id'] = f['id']
        s['pose_t'], s['pose_pos'], s['pose_quat'] = f['pose_t'], f['pose_pos'], f['pose_quat']
        P = EC.kin_from_poses(s)
        s['seakeeping'] = dict(model='v2 prepare_fleet_v2: ' + str(f.get('motion_model')), v2_manoeuvre={k: v for k, v in m.items()},
                               manoeuvre_tracking=f.get('manoeuvre_tracking'), maximum_absolute_response=f.get('maximum_absolute_response'),
                               heave_rms_m=float(P[:, 2].std()), fleet_seconds=secs)
    return secs


def place_wide(sc, ships, sat_mid, satv_mid, rng, place_half):
    """Placement for the wide-scene control split: the ship's position (at t = 5 s) is uniform over the central square of half-width
    place_half whatever its speed or signature shift (the scene is large enough that the displaced signature stays inside), so
    position carries no information about the shift. Only overlap between ships is rejected."""
    half = sc['sar']['scene_half_m']
    aim = np.asarray(sc['geometry']['aimpoint_enu_m'][:2], float)
    Kvec = G.shift_per_mps(sat_mid, satv_mid)
    lim = half - EG.MARGIN
    gs = 5.0
    ax = np.arange(-half + gs / 2, half, gs)
    E, N = np.meshgrid(ax + aim[0], ax + aim[1])
    occupied = np.zeros(E.shape, bool)
    tl = [0.0, 2.5, 5.0, 7.5, 10.0]
    for s in sorted(ships, key=lambda x: -x['length_m']):
        rel = EG.ship_shapes(s, tl, sat_mid, satv_mid, Kvec)
        allp = np.concatenate([p for k, p in rel if k != 'side'])
        ok = False
        for _ in range(400):
            c = aim + rng.uniform(-place_half, place_half, 2)
            if (np.abs(allp + c - aim) > lim).any():
                return None, 'signature leaves the wide scene (would bias the position): redraw the ship set'
            mask = np.zeros(E.shape, bool)
            for k, p in rel:
                mask |= G.poly_mask(p + c, E, N)
            if not (mask & occupied).any():
                ok = True
                break
        if not ok:
            return None, 'no free position'
        s['kpos'] = s['kpos'] + c
        s['position_tries'] = _ + 1
        occupied |= mask
    return Kvec, None


def clip_dir(root, split, idx):
    return Path(root) / split / 'clips' / ('c%06d' % idx)


def work_dir(root, split, idx):
    return Path(root) / split / 'work' / ('c%06d' % idx)


def plan_clip(root, split, idx, cfg, log=print):
    wd = work_dir(root, split, idx)
    pf = wd / 'plan.pkl'
    if pf.is_file():
        return 'plan exists'
    wd.mkdir(parents=True, exist_ok=True)
    rejects = []
    t_all = time.perf_counter()
    for attempt in range(6):
        sc = RG.scenario(split, idx, cfg, attempt)
        g = geometry(sc)
        ships = build_ships(sc)
        tm = dict(fleet_s=0.0)
        ok = False
        if not ships:
            ok = True
        for ptry in range(4 if ships else 0):
            for s in ships:                       # placement moves kpos: start every try from the origin-centred track
                s['kpos'] = s['kpos'] - np.array([np.interp(DURATION / 2, s['kt'], s['kpos'][:, 0]), np.interp(DURATION / 2, s['kt'], s['kpos'][:, 1])])
            rng = np.random.default_rng([sc['seed'], sc['scene_index'], sc['scene_slot'], attempt, 5, ptry])
            if cfg.get('place_half'):
                Kvec, why = place_wide(sc, ships, g['sat_mid'], g['satv_mid'], rng, cfg['place_half'])
            else:
                Kvec, why = EG.place_ships(sc, ships, g['sat_mid'], g['satv_mid'], rng)
            if why:
                rejects.append(dict(attempt=attempt, position_try=ptry, reason='placement: ' + why))
                break
            if cfg.get('motion') == 'fleet_v2':
                try:
                    tm['fleet_s'] += fleet_motion(sc, ships, wd, route_seed=1 + attempt * 10 + ptry, workers=cfg.get('ship_workers', 3))
                except RuntimeError as e:
                    lg = wd / 'fleet.log'
                    tail = lg.read_text(errors='replace')[-300:].replace('\n', ' | ') if lg.is_file() else ''
                    rejects.append(dict(attempt=attempt, position_try=ptry, reason='v2 fleet preparation refused: %s %s' % (e, tail)))
                    continue
            else:
                EG.seakeeping(ships, sc['sea'])
            truth_ships, labels_ships, wins, why = EC.ship_truth(ships, g['fr'], g['sats'], g['satvs'], g['tc'], g['half'], g['aim'], sc['sar']['prf_hz'], g['lam'])
            if not why:
                ok = True
                break
            rejects.append(dict(attempt=attempt, position_try=ptry, reason='exact layout: ' + '; '.join(why)))
        if ok:
            sc['plan_rejects'] = rejects
            sc['plan_timing'] = dict(tm, total_s=time.perf_counter() - t_all)
            tmp = wd / 'plan.tmp'
            with open(tmp, 'wb') as f:
                pickle.dump(dict(sc=sc, ships=ships), f)
            tmp.replace(pf)
            return 'planned: %d ships %s, attempt %d, fleet %.0f s, %d rejects' % (len(ships), [s['model'] for s in ships], attempt, tm['fleet_s'], len(rejects))
        log('  %s/c%06d attempt %d: %s' % (split, idx, attempt, rejects[-1]['reason'][:200] if rejects else '?'))
    (wd / 'plan_failed.txt').write_text(json.dumps(rejects, indent=1, default=str))
    raise RuntimeError('no accepted plan: %s' % [r['reason'][:120] for r in rejects[-3:]])


_SCENE = {}


def scene_synth(sc, g, cfg):
    """one SceneSynth is kept (the current ocean scene)"""
    if _SCENE.get('key') != sc['scene_key']:
        _SCENE.clear()
        _SCENE.update(key=sc['scene_key'], synth=RG.SceneSynth(sc, g['col'], g['rx2'], g['origin'], g['B'], g['aim'], cfg))
    return _SCENE['synth']


def detect_audit(z1, xs, ys, g, ships, truth_ships, labels_ships, wins, sc, cfg):
    fr, nf = g['fr'], len(g['fr'])
    n = z1.shape[1]
    u_m, a_m = G.look(g['sat_mid'], np.array([g['aim'][0], g['aim'][1], 0.0]))[:2]
    db = (20 * np.log10(np.abs(z1) + 1e-12)).astype(np.float32)
    det = GATE.detect(db, float(xs[0]), float(ys[0]), PIX, wins, u_m, a_m, seed=EG.h32(sc['clip']) % 2 ** 31)
    fails = []
    for s, d, t_, l_ in zip(ships, det, truth_ships, labels_ships):
        # boats under 40 m: above the Pfa 1e-3 window threshold by the small-boat margin (3 dB); larger ships: by 10 dB
        need = cfg.get('gate_margin_small_db', cfg['gate_margin_db']) if s['size_class'] in RG.SMALL_CLASSES else cfg['gate_margin_db']
        frac = float(np.mean(d['margin'] >= need))
        passed = bool(frac >= cfg['gate_frac'])
        t_['detectability'] = dict(scr_db=[float(x) for x in d['scr']], clutter_median_db=[float(x) for x in d['clut']], threshold_pfa1e3_db=d['thr'],
                                   threshold_empirical=d['thr_empirical'], n_false_alarm_windows=d['n_fa'], margin_db=[float(x) for x in d['margin']],
                                   gate_margin_db=need, frac_frames_over_gate_margin=frac,
                                   frac_frames_over_10db=float(np.mean(d['margin'] >= 10.0)), passed=passed)
        l_['ignore'] = not passed
        if not passed:
            fails.append(s['id'])
    del db
    return det, fails


def sar_clip(root, split, idx, cfg, log=print, mode='reuse', out_dir=None, keep=False):
    cdir = Path(out_dir) if out_dir else clip_dir(root, split, idx)
    state_name = cfg.get('state_name', 'state.json')
    if (cdir / state_name).is_file() and json.loads((cdir / state_name).read_text()).get('done'):
        return 'done already'
    pf = work_dir(root, split, idx) / 'plan.pkl'
    if not pf.is_file():
        return 'not planned yet'
    t_all = time.perf_counter()
    with open(pf, 'rb') as f:
        plan = pickle.load(f)
    sc, ships = plan['sc'], plan['ships']
    tm = {}
    t0 = time.perf_counter()
    g = geometry(sc)
    sar = sc['sar']
    half, lam, graze, fr, tc = g['half'], g['lam'], g['graze'], g['fr'], g['tc']
    nf = len(fr)
    col = g['col']
    n_p, ns = col.num_vectors, col.num_samples
    rho_g = C / (2 * sar['bandwidth_hz']) / math.cos(graze)
    cell = rho_g * sc['geometry']['az_res_cpi_m']
    cal = 1.0 / (ns * float(np.mean(vs._taylor(ns))) * math.sqrt(cell))
    tm['design_s'] = time.perf_counter() - t0
    dropped = []
    for rnd in range(3):
        t0 = time.perf_counter()
        ss = scene_synth(sc, g, cfg)
        if mode == 'full':
            sig1, sig2, stats = ss.full(ships)
        else:
            sig1, sig2, stats = ss.clip(ships)
        noise_var = RG.add_noise(sig1, sig2, sc, cell, ns)
        tm['synth_total_s'] = tm.get('synth_total_s', 0.0) + time.perf_counter() - t0
        t0 = time.perf_counter()
        z1, tc2, vplan, (xs, ys) = EG.form_frames(sig1, col, g['origin'], g['B'], g['aim'], half, cal)
        z2, _, _, _ = EG.form_frames(sig2, g['col2'], g['origin'], g['B'], g['aim'], half, cal)
        del sig1, sig2
        assert len(tc2) == nf and np.allclose(tc2, tc, atol=1e-6)
        tm['frames_s'] = tm.get('frames_s', 0.0) + time.perf_counter() - t0
        t0 = time.perf_counter()
        truth_ships, labels_ships, wins, why = EC.ship_truth(ships, fr, g['sats'], g['satvs'], tc, half, g['aim'], sar['prf_hz'], lam)
        det, fails = detect_audit(z1, xs, ys, g, ships, truth_ships, labels_ships, wins, sc, cfg) if ships else ([], [])
        tm['gate_s'] = tm.get('gate_s', 0.0) + time.perf_counter() - t0
        small_fail = [s for s in ships if s['id'] in fails and s['size_class'] in RG.SMALL_CLASSES]
        if not small_fail or cfg.get('keep_small_fail') or rnd == 2:
            break
        for s, d, t_ in zip(ships, det, truth_ships):
            if s in small_fail:
                dropped.append(dict(id=s['id'], model=s['model'], length_m=s['length_m'], speed_mps=s['speed_command_mps'], speed_state=s['speed_state'],
                                    frac_frames_over_gate_margin=t_['detectability']['frac_frames_over_gate_margin'],
                                    min_margin_db=float(np.nanmin(d['margin'])), median_margin_db=float(np.nanmedian(d['margin']))))
        ships = [s for s in ships if s not in small_fail]
        log('  %s/%s: %d small boat(s) not detectable, removed; re-synthesising' % (split, sc['clip'], len(small_fail)))
    n = z1.shape[1]
    V = sc['geometry']['platform_speed_mps']
    tau = sar['baseline_m'] / (2 * V)
    meta = dict(schema='truthtracks_ocean_real_sar_v1', generator=RG.GEN_VERSION,
                grid=dict(pixel_m=PIX, shape=[n, n], x_east_m=[float(xs[0]), float(xs[-1])], y_north_m=[float(ys[0]), float(ys[-1])],
                          frame='north-up scene ENU ground plane z=0, row 0 = north; pixel (col,row) centre: east = x_east_m[0] + col*pixel_m, north = y_north_m[0] - row*pixel_m'),
                cpi_s=EG.CPI_S, step_s=EG.STEP_S, n_frames=nf, blocks_per_cpi=vplan.n_blocks,
                azimuth_taper='Hamming over %d blocks of %.3f s' % (vplan.n_blocks, EG.BLOCK_S), range_window='Taylor -35 dB',
                radar=dict(fc_hz=sar['fc_hz'], wavelength_m=lam, bandwidth_hz=sar['bandwidth_hz'], pol=sar['pol'], native_prf_hz=sar['native_prf_hz'],
                           effective_prf_hz=sar['prf_hz'], pulses=int(n_p), samples=int(ns),
                           thermal_noise='off' if sar.get('nesz_db') is None else 'on', nesz_db=sar.get('nesz_db')),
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
    if keep:
        return dict(z1=z1, z2=z2, meta=meta, sc=sc, ships=ships, truth=truth_ships, labels=labels_ships, det=det, stats=stats, xs=xs, ys=ys, tm=tm)
    t0 = time.perf_counter()
    for d_ in ('sar', 'labels', 'truth'):
        (cdir / d_).mkdir(parents=True, exist_ok=True)
    for L_ in labels_ships:
        for lf in L_['frames']:
            lf['footprint_source'] = 'parametric plan outline'
    if cfg.get('labels_hook'):
        cfg['labels_hook'](labels_ships, truth_ships, ships)
    for nm, z in (('ch1', z1), ('ch2', z2)):
        arr = np.empty(z.shape + (2,), np.float16)
        arr[..., 0] = z.real
        arr[..., 1] = z.imag
        np.save(cdir / 'sar' / (nm + '.npy'), arr)
    nonfinite = int((~np.isfinite(z1)).sum() + (~np.isfinite(z2)).sum())
    peak = float(max(np.abs(z1).max(), np.abs(z2).max()))
    (cdir / 'sar/sar_meta.json').write_text(json.dumps(meta, indent=1))
    (cdir / 'labels/labels.json').write_text(json.dumps(dict(
        schema='truthtracks_ocean_real_labels_v1', clip=sc['clip'], split=split,
        note='footprint = plan-view outline of the hull at its TRUE ground position at the frame time (CPI centre); scene ENU metres. '
             'ignore = true: the ship is in the data but failed the detectability audit; it is neither a positive nor a negative',
        n_frames=nf, ships=labels_ships), indent=1))
    with open(cdir / 'labels/tracks.csv', 'w') as f:
        f.write('frame,time_s,target_id,class,east_m,north_m,up_m,velocity_east_mps,velocity_north_mps,velocity_up_mps,heading_deg,length_m,beam_m,ignore\n')
        for L_ in labels_ships:
            for x in L_['frames']:
                f.write('%d,%.6f,%s,ship,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.2f,%.2f,%d\n' % (
                    x['frame'], x['t_s'], L_['id'], *x['centre_enu_m'], *x['velocity_enu_mps'], x['heading_deg'], L_['length_m'], L_['beam_m'], int(L_['ignore'])))
    (cdir / 'truth/truth.json').write_text(json.dumps(dict(schema='truthtracks_ocean_real_truth_v1', note='TRUTH ONLY: never read by input code',
                                                           scene_key=sc['scene_key'], nesz_db=sar.get('nesz_db'), dropped_undetectable_small_boats=dropped,
                                                           ships=truth_ships), indent=1))
    ships_out = []
    for s in ships:
        ships_out.append({k: v for k, v in s.items() if not k.startswith('_') and k not in ('kt', 'kv', 'kpsi', 'kpos')})
        ships_out[-1]['past_track'] = dict(t_s=s['kt'][::10].tolist(), pos_enu_m=s['kpos'][::10].tolist())
    (cdir / 'truth/ships.json').write_text(json.dumps(dict(schema='truthtracks_ocean_real_ships_v1',
                                                           frame='scene ENU (m); body FLU; quaternion xyzw body->ENU; poses at 30 Hz, t=0 first pulse', ships=ships_out)))
    sc['synthesis'] = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in stats.items()}
    sc['noise_variance_raw'] = noise_var
    sc['ships'] = [dict(id=s['id'], model=s['model'], length_m=s['length_m'], size_class=s['size_class'], speed_command_mps=s['speed_command_mps'],
                        speed_state=s['speed_state'], planing=s['planing'], heading_command_deg=s['heading_command_deg'], manoeuvre=s['manoeuvre'],
                        position_tries=s.get('position_tries'), seakeeping=s.get('seakeeping'), rcs_model=s.get('rcs_model')) for s in ships]
    sc['dropped_undetectable_small_boats'] = dropped
    tm['write_s'] = time.perf_counter() - t0
    sc['timing'] = dict(tm, total_s=time.perf_counter() - t_all)
    (cdir / 'truth/scenario.json').write_text(json.dumps(sc, indent=1, default=float))
    size = sum(p.stat().st_size for p in cdir.rglob('*') if p.is_file())
    state = dict(done=True, clip=sc['clip'], split=split, scene_key=sc['scene_key'], n_ships=len(ships), n_ignore=int(sum(l['ignore'] for l in labels_ships)),
                 n_dropped_small=len(dropped), seconds=time.perf_counter() - t_all, timing=tm, plan_timing=sc.get('plan_timing'), bytes=int(size),
                 nonfinite=nonfinite, peak_amplitude=peak, mean_sigma0_db=stats['mean_sigma0_db'], nesz_db=sar.get('nesz_db'), pulses=int(n_p),
                 samples=int(ns), prf_hz=sar['prf_hz'], synth_mode=stats.get('mode'), delta_points=stats.get('delta_points'),
                 detect_min_margin_db=[float(np.nanmin(d['margin'])) for d in det], models=[s['model'] for s in ships],
                 speeds_mps=[s['speed_command_mps'] for s in ships])
    (cdir / state_name).write_text(json.dumps(state, indent=1, default=float))
    return 'sar done: ships %d %s, ignore %d, dropped small %d, %.0f s (synth %.0f, frames %.0f), sigma0 %.1f dB, NESZ %s dB, margins %s' % (
        len(ships), state['models'], state['n_ignore'], len(dropped), state['seconds'], tm['synth_total_s'], tm['frames_s'], stats['mean_sigma0_db'],
        sar.get('nesz_db'), ['%.0f' % m for m in state['detect_min_margin_db']])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['plan', 'sar'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='pilot')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--ids', default='')
    ap.add_argument('--reuse', type=int, default=RG.DEFAULT_CFG['reuse'])
    ap.add_argument('--motion', default='fleet_v2', choices=['fleet_v2', 'easy'])
    ap.add_argument('--wait', action='store_true', help='sar: wait for clips that are not planned yet')
    ap.add_argument('--audit-small', action='store_true', help='small-boat detectability audit: 4 boats under 40 m per clip, failing boats are kept and recorded')
    ap.add_argument('--control3km', action='store_true', help='wide-scene control: 3 km scene, positions uniform in the central 900 m whatever the shift, more fast ships')
    ap.add_argument('--outlines', action='store_true', help='labels from the Unreal mesh outline templates (hull_outlines_v1.json)')
    a = ap.parse_args()
    cfg = dict(RG.DEFAULT_CFG, reuse=a.reuse, motion=a.motion)
    if a.audit_small:
        cfg.update(n_ships=4, class_p={'small_under_15m': 0.5, 'boat_15_40m': 0.5}, p_carrier=0.0, keep_small_fail=True)
    if a.control3km:
        cfg.update(half=1500.0, place_half=450.0, p_anchored=0.0, p_harbour=0.15, n_ships=2)
    if a.outlines:
        import outlines as OL
        cfg['labels_hook'] = OL.labels_from_templates
    ids = [int(x) for x in a.ids.split(',')] if a.ids else list(range(a.start + a.offset, a.start + a.count, a.stride))
    (Path(a.out) / a.split).mkdir(parents=True, exist_ok=True)
    logf = Path(a.out) / a.split / ('progress_%s_%d.log' % (a.stage, a.offset))
    for i in ids:
        t0 = time.time()
        while True:
            try:
                msg = plan_clip(a.out, a.split, i, cfg) if a.stage == 'plan' else sar_clip(a.out, a.split, i, cfg)
            except Exception:  # noqa: BLE001
                msg = 'FAILED\n' + traceback.format_exc()
            if a.stage == 'sar' and a.wait and msg == 'not planned yet' and not (work_dir(a.out, a.split, i) / 'plan_failed.txt').is_file():
                time.sleep(20)
                continue
            break
        line = '%s %s %s/c%06d %s (%.0f s)' % (time.strftime('%Y-%m-%d %H:%M:%S'), a.stage, a.split, i, msg, time.time() - t0)
        print(line, flush=True)
        with open(logf, 'a') as f:
            f.write(line + '\n')


if __name__ == '__main__':
    main()
