"""MIT. Easy dual-channel open-ocean VideoSAR set (ocean_easy_v1). New generator; the v2 generator is not modified
(its sea sigma0 model, synthesis kernel and ship scatterer model are imported and reused unchanged).

Run with the radar venv (cupy + cufinufft):
    $TT_WORK_ROOT/Saved/Runs/radar/venv/Scripts/python.exe tools/ocean_easy/easy_gen.py --out <root> --split train --count 10

What is different from ocean_v2 (see docs/OCEAN_EASY_V1.md):
* two receive phase centres along the track (one transmit), fixed physical separation, both channels synthesised from the SAME
  scatterer positions, velocities and complex amplitudes at every pulse (seeded speckle);
* no thermal noise (flag), sea clutter and speckle kept; no mBP bank; complex frames kept for both channels (float16 re / im);
* azimuth taper acts (8 blocks per 1 s CPI);
* ships 60-200 m only, 0-3 per clip, slow, placed so that footprint, signature, cast shadow and wake are inside the scene and
  do not overlap another ship's; cast shadow of a parametric 3-D hull and a turbulent wake along the past track are made in the
  scatterer domain; ship motion = kinematic track + hull-averaged wave following (no Unreal run, no optical products);
* inputs (sar/), labels (labels/) and truth-only data (truth/) are in separate folders; sar_meta.json has no per-ship data.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocean_sar_v2 as S2  # noqa: E402  (also puts rfecho on sys.path)
from rfecho import cphd_io as cio, orbit, videosar as vs  # noqa: E402
import easy_geom as G  # noqa: E402

VERSION = 'truthtracks_ocean_easy_v1'
GEN_VERSION = 'tools/ocean_easy/easy_gen.py v1.1'
C = 299_792_458.0
DURATION = 10.0
PIX = 0.75
CPI_S, STEP_S, BLOCK_S = 1.0, 0.5, 0.0625
N_FRAMES = 19
NATIVE_PRF = 6600.0
FC = 9.8e9
BW = 300e6
BASELINE_M = 2.326         # physical along-track separation of the two receive phase centres = 2 x mean(V_platform) / native PRF (DPCA condition on average, m = 1)
MARGIN = 30.0
WAKE_LEN = 300.0
SCENES = [(-55, -60), (-35, 10), (-12, -110), (4, 150), (20, -150), (35, -40), (48, -20), (60, -170)]
SPLIT_SEEDS = dict(train=11001, val=12002, test=13003, pilot=14004, phys=15005, pilot2=16006, fleetpilot=17007, unreal_val=18008, unreal_test=19009, train_fleet=20010, unreal_pilot=21011)
HULLS = json.loads((Path(__file__).resolve().parent / 'hulls_v2_catalogue.json').read_text())
POOL_TRAIN = ['Ship_Roussen', 'CommercialBarge', 'CommercialSupplyVessel', 'CargoShip', 'CommercialBulkCarrier']
POOL_HELDOUT = ['CommercialCoaster', 'Ship_CargoLoopo']       # test split only
N_SHIPS_P = {0: 0.10, 1: 0.35, 2: 0.35, 3: 0.20}


def h32(s):
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:8], 16)


def jonswap_stats(u10, fetch_m):
    g = 9.81
    x = g * fetch_m / u10 ** 2
    hs = 0.0016 * math.sqrt(x) * u10 ** 2 / g
    tp = 0.286 * x ** (1 / 3) * u10 / g
    hs_pm = 0.21 * u10 ** 2 / g
    tp_pm = 7.69 * u10 / g
    return (hs, tp) if hs < hs_pm else (hs_pm, tp_pm)


# ------------------------------------------------------------------------------------------------ scenario
def sample_scenario(split, idx, cfg, attempt=0):
    seed = SPLIT_SEEDS[split]
    clip = 'c%06d' % idx
    rng = np.random.default_rng([seed, h32(clip), attempt, 1])
    u10 = float(rng.uniform(*cfg['wind']))
    fetch = float(rng.uniform(50, 500) * 1000)
    hs, tp = jonswap_stats(u10, fetch)
    sea = dict(wind_u10_mps=round(u10, 3), fetch_m=round(fetch, 1), wind_from_deg=round(float(rng.uniform(0, 360)), 2),
               ocean_seed=int(rng.integers(1, 2 ** 31 - 1)), ocean_grid=128, hs_m_jonswap=round(hs, 3), tp_s_jonswap=round(tp, 3))
    lat, lon = SCENES[int(rng.integers(len(SCENES)))]
    utc = '2026-%02d-%02dT%02d:%02d:%02dZ' % (int(rng.integers(1, 13)), int(rng.integers(1, 28)), int(rng.integers(0, 24)),
                                              int(rng.integers(0, 60)), int(rng.integers(0, 60)))
    geo_req = dict(graze_deg=float(rng.uniform(*cfg['graze'])), squint_deg=float(rng.uniform(*cfg['squint'])),
                   side=str(rng.choice(['L', 'R'])), node=str(rng.choice(['asc', 'desc'])), alt_km=float(rng.uniform(500, 560)),
                   aimpoint_enu_m=[float(rng.uniform(-20, 20)), float(rng.uniform(-20, 20)), 0.0])
    sar = dict(fc_hz=FC, bandwidth_hz=BW, pol=str(rng.choice(['VV', 'HH'], p=[.6, .4])), native_prf_hz=NATIVE_PRF,
               scene_half_m=cfg['half'], baseline_m=BASELINE_M, nesz_db=cfg.get('nesz_db'))
    # ships
    if cfg.get('n_ships') is not None:
        n = int(cfg['n_ships'])
    else:
        # exactly every 10th clip (index ending in 9) is empty; the others hold 1-3 ships
        ks = [k for k in sorted(N_SHIPS_P) if k > 0]
        pw = np.array([N_SHIPS_P[k] for k in ks])
        n = 0 if idx % 10 == 9 else int(rng.choice(ks, p=pw / pw.sum()))
    is_test = split in ('test', 'unreal_test')
    pool = POOL_TRAIN + POOL_HELDOUT if is_test else POOL_TRAIN
    ships = []
    for i in range(n):
        if is_test and i == 0:
            m = str(rng.choice(POOL_HELDOUT))
        else:
            cls = str(rng.choice(['medium_40_100m', 'large_100_200m']))            # classes drawn evenly, hull uniform within class
            m = str(rng.choice([k for k in pool if G.size_class(HULLS[k]['length_m']) == cls]))
        L = HULLS[m]['length_m']
        v0 = float(rng.uniform(*cfg['speed']))
        man = dict(type='straight')
        if rng.uniform() < cfg['manoeuvre_frac']:
            kind = str(rng.choice(['arc', 's_turn', 'speed_change']))
            t_on = float(rng.uniform(0.0, 4.0))
            if kind in ('arc', 's_turn'):
                rmax = min(math.radians(1.0), 0.3 * v0 / L)
                man = dict(type=kind, t_on=t_on, rate_rad_s=float(rng.choice([-1, 1]) * rng.uniform(0.4, 1.0) * rmax))
            else:
                a = float(np.clip(8.0 / L, 0.02, 0.15)) * float(rng.choice([-1, 1]))
                man = dict(type=kind, t_on=t_on, accel_mps2=a)
        # per-instance hull variation (five train hull models are thin): length +-15 %, beam +-10 %, kept inside 60-200 m;
        # deckhouse position / length / height varied modestly. Footprint label, clutter hole, shadow and scatterers all use it.
        ls = float(np.clip(rng.uniform(0.85, 1.15) * L, 60.0, 200.0) / L) if cfg.get('hull_variation', True) else 1.0
        bs = float(rng.uniform(0.90, 1.10)) if cfg.get('hull_variation', True) else 1.0
        house = dict(x0_frac=float(rng.uniform(-0.45, -0.30)), len_frac=float(rng.uniform(0.14, 0.26)),
                     h_frac=float(rng.uniform(0.75, 1.0)), hy_frac=float(rng.uniform(0.28, 0.42))) if cfg.get('hull_variation', True) else None
        ships.append(dict(id='ship_%04d' % i, model=m, speed_mps=round(v0, 3), heading_deg=round(float(rng.uniform(0, 360)), 2),
                          manoeuvre=man, length_scale=round(ls, 4), beam_scale=round(bs, 4), house=house))
    return dict(schema=VERSION, generator=GEN_VERSION, split=split, clip=clip, seed=seed, attempt=attempt, duration_s=DURATION,
                sea=sea, scene=dict(latitude=lat, longitude=lon), utc_coa=utc, geometry_request=geo_req, sar=sar,
                ships_request=ships, config={k: v for k, v in cfg.items()})


def design(sc):
    gr = sc['geometry_request']
    lat0, lon0 = sc['scene']['latitude'], sc['scene']['longitude']
    o = cio.llh_to_ecef(lat0, lon0, 0.0)
    B = S2.enu_basis(lat0, lon0)
    aim = np.asarray(gr['aimpoint_enu_m'], float)
    alat, alon, ahae = cio.ecef_to_llh(o + aim @ B)
    ps = orbit.design_pass((float(alat), float(alon), float(ahae)), gr['graze_deg'], gr['squint_deg'], gr['side'], gr['node'],
                           gr['alt_km'], epoch=sc['utc_coa'])
    g = dict(ps.geometry)
    P, V = ps.states_ecef(np.array([0.0]))
    aim_ecef = o + aim @ B
    R = float(np.linalg.norm(P[0] - aim_ecef))
    lam = C / sc['sar']['fc_hz']
    los = (P[0] - aim_ecef) / R
    vperp = float(np.linalg.norm(V[0] - (V[0] @ los) * los))
    half = sc['sar']['scene_half_m']
    az = math.radians(float(g['azimuth_deg']))
    ext = 2 * half * (abs(math.cos(az)) + abs(math.sin(az)))          # extent of the north-up square along iso-range
    v_orb = math.pi * sc['sea']['hs_m_jonswap'] / max(sc['sea']['tp_s_jonswap'], 1.0) + 0.5
    v_tgt = sc['config']['speed'][1] * math.cos(math.radians(g['graze_deg']))
    prf = 1.15 * (2 * vperp * ext / (lam * R) + 4 * (v_tgt + max(v_orb, 1.5)) / lam)
    sc['sar']['prf_hz'] = float(math.ceil(prf / 10) * 10)
    sc['sar']['prf_rule'] = ('effective (presummed) PRF = 1.15 x (Doppler band of the scene extent along iso-range + 2 x 2 (v_target_los_max + '
                             'max(sea orbital, 1.5 m/s)) / lambda); native PRF %.0f Hz is the radar PRF used for the DPCA baseline' % NATIVE_PRF)
    sc['geometry'] = dict(graze_deg=float(g['graze_deg']), squint_deg=float(g['squint_deg']), side=str(g['side']), node=ps.node,
                          alt_km=ps.alt_km, azimuth_deg=float(g['azimuth_deg']), slant_range_m=float(g['slant_range_m']),
                          ground_range_m=float(g['ground_range_m']), platform_speed_mps=float(np.linalg.norm(V[0])),
                          v_perp_mps=vperp, epoch_coa_utc=sc['utc_coa'], aimpoint_enu_m=aim.tolist(),
                          aimpoint_llh=[float(alat), float(alon), float(ahae)])
    return ps, o, B, aim


# ------------------------------------------------------------------------------------------------ ship tracks and motion
def kin_track(req, hull, t):
    """speed (m/s) and compass heading (rad) on the time grid t; straight at v0 before a manoeuvre starts"""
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
        v = v + np.clip(t - m['t_on'], 0, None) * m['accel_mps2']
        v = np.clip(v, 0.8, 6.5)
    return v, psi


def integrate_track(v, psi, t, t_ref=DURATION / 2):
    de = np.cumsum(v * np.sin(psi) * np.diff(t, prepend=t[0]))
    dn = np.cumsum(v * np.cos(psi) * np.diff(t, prepend=t[0]))
    return np.stack([de - np.interp(t_ref, t, de), dn - np.interp(t_ref, t, dn)], 1)       # relative to the position at t_ref


def R_body(psi, pitch, roll):
    s, c = math.sin(psi), math.cos(psi)
    Rz = np.array([[s, -c, 0], [c, s, 0], [0, 0, 1.0]])
    sp, cp_ = math.sin(pitch), math.cos(pitch)
    Ry = np.array([[cp_, 0, -sp], [0, 1, 0], [sp, 0, cp_]])
    sr, cr = math.sin(roll), math.cos(roll)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def quat_xyzw(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def seakeeping(ships, sea):
    """Heave / pitch / roll from the same wave field as the clutter: least-squares plane of the surface over the waterplane
    drives three damped second-order responses (hull-averaged wave following; not a strip-theory model)."""
    from ocean_fluid import OceanFluid
    if not ships:
        return
    fl = OceanFluid(grid=int(sea['ocean_grid']), wind_u10_mps=float(sea['wind_u10_mps']), fetch_m=float(sea['fetch_m']),
                    wind_from_deg=float(sea['wind_from_deg']), seed=int(sea['ocean_seed']), depths=np.array([0.0, -0.5]))
    tw = np.concatenate([np.arange(-10.0, -0.4, 0.25), np.arange(-0.4, DURATION + 0.4001, 0.1)])
    targ = {s['id']: [] for s in ships}
    for t in tw:
        fl.advance(float(t))
        for s in ships:
            L, B = s['length_m'], s['beam_m']
            xb, yb = np.meshgrid(np.linspace(-0.45 * L, 0.45 * L, 15), np.linspace(-0.4 * B, 0.4 * B, 5))
            pe = np.interp(t, s['kt'], s['kpos'][:, 0])
            pn = np.interp(t, s['kt'], s['kpos'][:, 1])
            psi = np.interp(t, s['kt'], s['kpsi'])
            h = np.array([math.sin(psi), math.cos(psi)])
            pts = G.body_to_enu(np.stack([xb.ravel(), yb.ravel()], 1), (pe, pn), h)
            z = fl.sample(np.c_[pts, np.zeros(len(pts))])[:, 0]
            A = np.c_[np.ones(xb.size), xb.ravel(), yb.ravel()]
            c0, a, b = np.linalg.lstsq(A, z, rcond=None)[0]
            targ[s['id']].append((c0, math.atan(a), math.atan(b)))
    fl.close()
    tp = np.arange(-0.3, DURATION + 0.3001, 1 / 30)
    for s in ships:
        L, B, T = s['length_m'], s['beam_m'], max(s['draft_m'], 1.0)
        tg = np.array(targ[s['id']])
        Th = 2 * math.pi * math.sqrt(1.9 * T / 9.81)
        per = (Th, 0.9 * Th, 2.83 * math.sqrt(B))
        zeta = (0.35, 0.35, 0.12)
        fine = np.arange(tw[0], tp[-1] + 1e-9, 1 / 60)
        out = []
        for j in range(3):
            x_w = np.interp(fine, tw, tg[:, j])
            w0 = 2 * math.pi / per[j]
            x, xd = x_w[0], 0.0
            xs = np.empty(len(fine))
            for i in range(len(fine)):
                xdd = w0 * w0 * (x_w[i] - x) - 2 * zeta[j] * w0 * xd
                xd += xdd / 60
                x += xd / 60
                xs[i] = x
            out.append(np.interp(tp, fine, xs))
        heave, pitch, roll = out
        pos, quat = [], []
        for i, t in enumerate(tp):
            psi = np.interp(t, s['kt'], s['kpsi'])
            pos.append([np.interp(t, s['kt'], s['kpos'][:, 0]), np.interp(t, s['kt'], s['kpos'][:, 1]), heave[i]])
            quat.append(quat_xyzw(R_body(psi, pitch[i], roll[i])))
        s['pose_t'], s['pose_pos'], s['pose_quat'] = tp.tolist(), np.array(pos).tolist(), np.array(quat).tolist()
        s['seakeeping'] = dict(model='hull_averaged_wave_following_v1', periods_s=[round(p, 2) for p in per], damping=list(zeta),
                               heave_rms_m=float(heave.std()), pitch_rms_deg=float(np.degrees(pitch.std())),
                               roll_rms_deg=float(np.degrees(roll.std())))


# ------------------------------------------------------------------------------------------------ layout
def ship_shapes(s, t_list, sat_mid, satv_mid, Kvec, sidelobe=True):
    """Coarse shapes used for placement: list of (kind, polygon ENU) relative to the ship's position at t = 5 s (kpos is
    relative when called before placement). Kinds: foot, shadow, wake, sig (signature window), side (sidelobe window)."""
    L, B = s['length_m'], s['beam_m']
    u, a, gr, r, los = G.look(sat_mid)
    sol = G.hull_solid(L, B, s['height_m'], s.get('house'))
    out = []
    for t in t_list:
        p = np.array([np.interp(t, s['kt'], s['kpos'][:, 0]), np.interp(t, s['kt'], s['kpos'][:, 1])])
        psi = np.interp(t, s['kt'], s['kpsi'])
        h = np.array([math.sin(psi), math.cos(psi)])
        v = np.interp(t, s['kt'], s['kv']) * h
        rect = np.array([[L / 2, B / 2], [L / 2, -B / 2], [-L / 2, -B / 2], [-L / 2, B / 2]])
        fp = G.body_to_enu(rect, p, h)
        out.append(('foot', fp))
        sh = sol['hmax'] / math.tan(gr) * u
        out.append(('shadow', G.convex_hull(np.concatenate([fp, fp + sh]))))
        vlos = float(np.array([v[0], v[1], 0.0]) @ los)
        q = p + Kvec * vlos
        ca, sa = abs(h @ a), abs(h @ u)
        hu = (L * sa + B * ca) / 2 + 25.0
        ha = (L * ca + B * sa) / 2 + 55.0
        lay = s['height_m'] * math.tan(gr)
        for kind, eu, ea in (('sig', 0.0, 0.0), ('side', 40.0, 150.0)):
            if kind == 'side' and not sidelobe:
                continue
            cs = [(-(hu + eu) - lay, -(ha + ea)), (hu + eu, -(ha + ea)), (hu + eu, ha + ea), (-(hu + eu) - lay, ha + ea)]
            out.append((kind, np.array([q + cu * u + ca_ * a for cu, ca_ in cs])))
    # wake at the end of the clip (longest reach behind the ship) and at the start
    for t in (t_list[0], t_list[-1]):
        out.append(('wake', wake_polygon(s, t)))
    return out


def wake_centreline(s, t, n=31):
    """points along the past track behind the stern at time t: (n, 2) ENU, arc distance d (n,)"""
    kt, kp, kpsi, kv = s['kt'], s['kpos'], s['kpsi'], s['kv']
    sel = kt <= t + 1e-9
    tt = kt[sel]
    psi = kpsi[sel]
    stern = kp[sel] - 0.5 * s['length_m'] * np.stack([np.sin(psi), np.cos(psi)], 1)
    d_back = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(stern[::-1], axis=0), axis=1))])   # from now backwards
    dq = np.linspace(0.0, WAKE_LEN, n)
    return np.stack([np.interp(dq, d_back, stern[::-1, 0]), np.interp(dq, d_back, stern[::-1, 1])], 1), dq


def wake_halfwidth(s, d):
    return 0.6 * s['beam_m'] + 0.05 * d


def wake_polygon(s, t):
    c, d = wake_centreline(s, t)
    tang = np.gradient(c, axis=0)
    tang /= np.linalg.norm(tang, axis=1)[:, None] + 1e-12
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    w = wake_halfwidth(s, d)[:, None]
    return np.concatenate([c + nrm * w, (c - nrm * w)[::-1]])


def place_ships(sc, ships, sat_mid, satv_mid, rng):
    """Positions (at t = 5 s) drawn uniformly over the scene, rejected only on POSITION (never on speed or heading): every
    shape of a ship must be inside the scene with the margin and must not overlap another ship's shapes."""
    half = sc['sar']['scene_half_m']
    aim = np.asarray(sc['geometry']['aimpoint_enu_m'][:2], float)
    Kvec = G.shift_per_mps(sat_mid, satv_mid)
    lim = half - MARGIN
    gs = 5.0
    ax = np.arange(-half + gs / 2, half, gs)
    E, N = np.meshgrid(ax + aim[0], ax + aim[1])
    occupied = np.zeros(E.shape, bool)
    tl = [0.0, 2.5, 5.0, 7.5, 10.0]
    placed = []
    for s in sorted(ships, key=lambda x: -x['length_m']):
        rel = ship_shapes(s, tl, sat_mid, satv_mid, Kvec)
        allp = np.concatenate([p for k, p in rel if k != 'side'])
        lo, hi = allp.min(0), allp.max(0)
        if (hi - lo).max() > 2 * lim:
            return None, 'ship shapes larger than the scene'
        ok = False
        for _ in range(400):
            c = aim + np.array([rng.uniform(-lim - lo[0], lim - hi[0]), rng.uniform(-lim - lo[1], lim - hi[1])])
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
        placed.append(s)
    return Kvec, None


# ------------------------------------------------------------------------------------------------ synthesis
class Synth2:
    """Per-pulse NUFFT synthesis for one transmit and two receive phase centres from the same scatterers (same kernel as v2)."""

    def __init__(self, col, rx2, origin, eps=1e-4):
        import cupy as cp
        import cufinufft
        self.cp = cp
        pvp = col.pvp
        self.o = np.asarray(origin, np.float64)
        self.tx = np.asarray(pvp['TxPos'], np.float64) - self.o
        self.rx = [np.asarray(pvp['RcvPos'], np.float64) - self.o, np.asarray(rx2, np.float64) - self.o]
        srp = np.asarray(pvp['SRPPos'], np.float64) - self.o
        self.r0 = [np.linalg.norm(srp - self.tx, axis=1) + np.linalg.norm(srp - r, axis=1) for r in self.rx]
        self.sc0 = np.asarray(pvp['SC0'], np.float64)
        self.scss = np.asarray(pvp['SCSS'], np.float64)
        t = np.asarray(pvp['TxTime'], np.float64)
        self.t = t - t[0] + 0.5 * self.r0[0] / C
        self.ns = int(col.num_samples)
        self.sgn = int(col.sgn)
        self.plan = cufinufft.Plan(1, (self.ns,), n_trans=1, eps=eps, isign=self.sgn, dtype='complex64')
        self.out = [np.zeros((col.num_vectors, self.ns), np.complex64) for _ in range(2)]
        self.contrib = 0
        self.seconds = 0.0

    def add(self, p0, p1, t_c, pts, vel, amp):
        cp = self.cp
        t0 = time.perf_counter()
        px, py, pz = (cp.ascontiguousarray(cp.asarray(pts[:, i], cp.float64)) for i in range(3))
        vx, vy, vz = (cp.ascontiguousarray(cp.asarray(vel[:, i], cp.float32)) for i in range(3))
        a = cp.asarray(amp, cp.complex64)
        ar, ai = cp.ascontiguousarray(a.real), cp.ascontiguousarray(a.imag)
        xb = cp.empty(len(px), cp.float32)
        cb = cp.empty(len(px), cp.complex64)
        k = S2._kernel()
        half = float(self.ns // 2)
        for ch in range(2):
            acc = cp.empty((p1 - p0, self.ns), cp.complex64)
            rx, r0 = self.rx[ch], self.r0[ch]
            for i, p in enumerate(range(p0, p1)):
                t, r = self.tx[p], rx[p]
                k(px, py, pz, vx, vy, vz, ar, ai, float(self.t[p] - t_c), float(t[0]), float(t[1]), float(t[2]),
                  float(r[0]), float(r[1]), float(r[2]), float(r0[p]), float(self.sc0[p]), float(self.scss[p]),
                  half, np.float32(self.sgn), xb, cb)
                self.plan.setpts(xb)
                acc[i] = self.plan.execute(cb)
            self.out[ch][p0:p1] += acc.get()
        self.contrib += 2 * len(px) * (p1 - p0)
        self.seconds += time.perf_counter() - t0


def synthesize(sc, ships, col, rx2, origin, B, aim, cfg, extra_points=None, log=print):
    """Phase history of both channels. Returns (sig1, sig2, synth, stats)."""
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates as cmap
    from ocean_fluid import OceanFluid
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.stats import gamma as gamma_dist, norm

    sar, sea = sc['sar'], sc['sea']
    half = sar['scene_half_m']
    CLIPH = h32(sc['split'] + sc['clip'])
    rng = np.random.default_rng([sc['seed'], CLIPH, sc['attempt'], 17])
    cp.random.seed(int(rng.integers(1, 2 ** 31 - 1)))          # clutter speckle and velocity spread are reproducible
    graze = math.radians(sc['geometry']['graze_deg'])
    lam = C / sar['fc_hz']
    srp = col.srp
    n_p = col.num_vectors
    spacing = float(cfg['clutter_spacing_m'])
    nx = int(round(2 * half / spacing))
    gx = (np.arange(nx) + 0.5) * spacing - half
    E, N = np.meshgrid(gx, gx)
    E = E.ravel() + aim[0] + rng.uniform(-0.5, 0.5, E.size) * spacing
    N = N.ravel() + aim[1] + rng.uniform(-0.5, 0.5, N.size) * spacing
    M = E.size
    pol = sar['pol']
    look_az = math.radians(sc['geometry']['azimuth_deg'])
    phi_wind = look_az - math.radians(sea['wind_from_deg'])
    rho_g = C / (2 * sar['bandwidth_hz']) / math.cos(graze)
    cell = rho_g * sc['geometry']['az_res_cpi_m']
    nu, nu_raw = S2.ward_nu(sc['geometry']['graze_deg'], cell, pol, phi_wind)
    nu = max(nu, float(cfg.get('texture_nu_min', 5.0)))   # v2 floored nu at 0.5 (very spiky); at 40-60 deg grazing sea clutter is near-Rayleigh
    tg = max(int(2 * half / 3.0), 8)
    gfield = gaussian_filter(rng.standard_normal((tg, tg)), 2.0)
    gfield = (gfield - gfield.mean()) / gfield.std()
    tex_grid = gamma_dist.ppf(norm.cdf(gfield), nu, scale=1 / nu).astype(np.float32)
    ti = ((N - aim[1] + half) / (2 * half) * (tg - 1)).clip(0, tg - 1)
    tj = ((E - aim[0] + half) / (2 * half) * (tg - 1)).clip(0, tg - 1)
    tex = map_coordinates(tex_grid, [ti, tj], order=1).astype(np.float32)
    clutter_on = cfg.get('clutter', True)
    fl = OceanFluid(grid=int(sea['ocean_grid']), wind_u10_mps=float(sea['wind_u10_mps']), fetch_m=float(sea['fetch_m']),
                    wind_from_deg=float(sea['wind_from_deg']), seed=int(sea['ocean_seed']), depths=np.array([0.0, -0.5]))
    wg = float(cfg['wave_grid_m'])
    nwg = int(2 * (half + 20) / wg) + 1
    wx = aim[0] - half - 20 + np.arange(nwg) * wg
    wy = aim[1] - half - 20 + np.arange(nwg) * wg
    WX, WY = np.meshgrid(wx, wy)
    wpts = np.stack([WX.ravel(), WY.ravel(), np.zeros(WX.size)], 1)
    fi = cp.asarray((N - wy[0]) / wg, cp.float32)
    fj = cp.asarray((E - wx[0]) / wg, cp.float32)
    Eg, Ng = cp.asarray(E), cp.asarray(N)
    tex_g = cp.asarray(tex)
    synth = Synth2(col, rx2, srp)
    Bg = cp.asarray(B)
    o_loc = cp.asarray(origin - srp)
    u10 = float(sea['wind_u10_mps'])
    sigma_v = 0.12 + 0.025 * u10
    ship_sc = []
    for s in ships:
        srng = np.random.default_rng([sc['seed'], CLIPH, sc['attempt'], h32(s['id'])])
        ship_sc.append(S2.ship_scatterers(s, sar['fc_hz'], srng))
        s['rcs_model'] = dict(total_rcs_m2=ship_sc[-1]['total_rcs_m2'], freeboard_m=ship_sc[-1]['freeboard_m'],
                              scatterers=int(len(ship_sc[-1]['pos'])), model='skolnik_median_rcs_distributed_v1 (ocean_sar_v2)')
        s['_solid'] = G.hull_solid(s['length_m'], s['beam_m'], s['height_m'], s.get('house'))
    chunk = max(1, int(round(cfg['chunk_s'] * sar['prf_hz'])))
    n_chunks = (n_p + chunk - 1) // chunk
    stats = dict(spikes=0, chunks=n_chunks, clutter_points=int(M), shadowed=0, hull_removed=0, wake_points=0, wave_s=0.0)
    clutter_power = 0.0
    sum_s0 = 0.0
    xp_extra = None
    if extra_points:
        xp_extra = (np.array([p['pos'] for p in extra_points], float), np.array([p['vel'] for p in extra_points], float),
                    np.array([math.sqrt(p['rcs_m2']) for p in extra_points], np.complex64))
    for c in range(n_chunks):
        p0, p1 = c * chunk, min(n_p, (c + 1) * chunk)
        pm = (p0 + p1) // 2
        t_c = float(synth.t[pm])
        arp = 0.5 * (col.pvp['TxPos'][pm] + col.pvp['RcvPos'][pm])
        arp_enu = (arp - origin) @ B.T
        t1 = time.perf_counter()
        fl.advance(t_c)
        w = np.concatenate([fl.sample(wpts[i:i + 150000]) for i in range(0, len(wpts), 150000)])
        stats['wave_s'] += time.perf_counter() - t1
        Hh = w[:, 0].reshape(nwg, nwg)
        sy, sx = np.gradient(Hh, wg)
        fields = cp.asarray(np.stack([Hh, sx, sy, w[:, 2].reshape(nwg, nwg), w[:, 3].reshape(nwg, nwg),
                                      w[:, 4].reshape(nwg, nwg)]).astype(np.float32))
        z, ssx, ssy, ve, vn, vu = (cmap(fields[i], cp.stack([fi, fj]), order=1) for i in range(6))
        lx = float(arp_enu[0]) - Eg
        ly = float(arp_enu[1]) - Ng
        lz = float(arp_enu[2]) - z
        ln = cp.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / ln, ly / ln, lz / ln
        nn = cp.sqrt(ssx * ssx + ssy * ssy + 1)
        cosl = (-ssx * lx - ssy * ly + lz) / nn
        theta = cp.arccos(cp.clip(cosl, -1, 1))
        s0 = S2.sigma0_sea(theta, u10, cp.full(theta.shape, phi_wind, cp.float32), pol, lam, xp=cp)
        s0 = cp.where(cosl > 0.02, s0, 0.0)
        slope = cp.sqrt(ssx * ssx + ssy * ssy)
        spike = slope > (0.33 - 0.004 * u10)
        s0 = s0 + spike * (0.2 + 0.01 * u10)
        stats['spikes'] += int(spike.sum())
        s0 = s0 * tex_g
        if not clutter_on:
            s0 = s0 * 0.0
        sh_pts, sh_vel, sh_amp = [], [], []
        for s, scs in zip(ships, ship_sc):
            pos, R = S2.interp_pose(s, t_c)
            v, wv = S2.pose_rates(s, t_c)
            hx, hy = R[0, 0], R[1, 0]
            hn = math.hypot(hx, hy) or 1.0
            hx, hy = hx / hn, hy / hn
            L_, B_ = s['length_m'], s['beam_m']
            sol = s['_solid']
            los_s = arp_enu - pos
            los_s /= np.linalg.norm(los_s)                                    # ship -> radar
            cotg = math.hypot(los_s[0], los_s[1]) / los_s[2]
            th = np.array([los_s[0], los_s[1]]) / math.hypot(los_s[0], los_s[1])    # horizontal unit vector toward the radar
            # ---- hull footprint (real outline) and cast shadow of the 3-D hull, scatterer domain
            reach = L_ / 2 + sol['hmax'] * cotg + 3.0
            idx = cp.nonzero((cp.abs(Eg - pos[0]) < reach) & (cp.abs(Ng - pos[1]) < reach))[0]
            if len(idx):
                e0, n0 = Eg[idx] - pos[0], Ng[idx] - pos[1]
                occ = cp.zeros(len(idx), bool)
                hull = cp.zeros(len(idx), bool)
                K = 16
                for j in range(K + 1):
                    hgt = sol['hmax'] * j / K
                    ee, nn_ = e0 + hgt * cotg * th[0], n0 + hgt * cotg * th[1]
                    xb_ = ee * hx + nn_ * hy
                    yb_ = -ee * hy + nn_ * hx
                    u_ = (xb_ + L_ / 2) / L_
                    wdt = cp.where(u_ > 0.7, cp.sqrt(cp.clip(1 - ((u_ - 0.7) / 0.3) ** 2, 0, 1)), 1.0)
                    wdt = cp.where(u_ < 0.08, 0.7 + 0.3 * u_ / 0.08, wdt)
                    inside = (u_ >= 0) & (u_ <= 1) & (cp.abs(yb_) <= 0.5 * B_ * wdt)
                    if j == 0:
                        hull = inside
                    hmap = cp.where(inside, sol['freeboard'], 0.0)
                    if sol['house']:
                        hs_ = sol['house']
                        hmap = cp.where((xb_ >= hs_['x0']) & (xb_ <= hs_['x1']) & (cp.abs(yb_) <= hs_['hy']) & inside, hs_['h'], hmap)
                    occ |= (hmap >= hgt) & (hmap > 0)
                s0[idx] = cp.where(occ | hull, 0.0, s0[idx])
                if c == n_chunks // 2:
                    stats['hull_removed'] += int(hull.sum())
                    stats['shadowed'] += int((occ & ~hull).sum())
            # ---- turbulent wake along the past track (darkening x0.35 at the stern, recovering linearly over WAKE_LEN)
            if cfg.get('wake', True):
                cl, dq = wake_centreline(s, t_c, n=61)
                lo_, hi_ = cl.min(0) - 25.0, cl.max(0) + 25.0
                idx = cp.nonzero((Eg > lo_[0]) & (Eg < hi_[0]) & (Ng > lo_[1]) & (Ng < hi_[1]))[0]
                if len(idx):
                    e0, n0 = Eg[idx], Ng[idx]
                    fac = cp.ones(len(idx), cp.float32)
                    for j in range(len(cl)):
                        inw = (e0 - cl[j, 0]) ** 2 + (n0 - cl[j, 1]) ** 2 < (wake_halfwidth(s, dq[j]) + 2.5) ** 2
                        fac = cp.where(inw, cp.minimum(fac, 0.35 + 0.65 * dq[j] / WAKE_LEN), fac)
                    s0[idx] = s0[idx] * fac
                    if c == n_chunks // 2:
                        stats['wake_points'] += int((fac < 1).sum())
            body = scs['pos']
            wp = pos[None, :] + body @ R.T
            wv_pts = v[None, :] + np.cross(wv[None, :], body @ R.T)
            a_ = S2.ship_amplitudes(scs, R, los_s)
            sh_pts.append(wp); sh_vel.append(wv_pts); sh_amp.append(a_)
        amp = cp.sqrt(s0 * (spacing * spacing)) * (cp.random.standard_normal(M, cp.float32) +
                                                     1j * cp.random.standard_normal(M, cp.float32)) / math.sqrt(2)
        clutter_power += float((cp.abs(amp) ** 2).sum()) * (p1 - p0)
        sum_s0 += float(s0.mean()) * (p1 - p0)
        dv = cp.random.standard_normal(M, cp.float32) * sigma_v
        ve2, vn2, vu2 = ve + dv * lx, vn + dv * ly, vu + dv * lz
        enu = cp.stack([Eg, Ng, z.astype(cp.float64)], 1)
        loc = o_loc[None, :] + enu @ Bg
        vel = cp.stack([ve2, vn2, vu2], 1).astype(cp.float64) @ Bg
        amp = amp.astype(cp.complex64)
        addP, addV, addA = list(sh_pts), list(sh_vel), list(sh_amp)
        if xp_extra is not None:
            P0, V0, A0 = xp_extra
            addP.append(P0 + V0 * (t_c - DURATION / 2)); addV.append(V0); addA.append(A0)
        if addP:
            P = np.concatenate(addP); V = np.concatenate(addV); A = np.concatenate(addA)
            loc = cp.concatenate([loc, cp.asarray((origin - srp)[None, :] + P @ B)])
            vel = cp.concatenate([vel, cp.asarray(V @ B)])
            amp = cp.concatenate([amp, cp.asarray(A.astype(np.complex64))])
        synth.add(p0, p1, t_c, loc, vel, amp)
    fl.close()
    stats.update(mean_sigma0_db=float(10 * np.log10(sum_s0 / n_p + 1e-30)), ward_nu=nu, ward_nu_raw=nu_raw, sigma_v_mps=sigma_v,
                 contributions=int(synth.contrib), synth_s=synth.seconds)
    sig1, sig2 = synth.out
    if sar.get('nesz_db') is not None:                # thermal noise is OFF in ocean_easy_v1 (nesz_db = null); kept as a flag
        nesz = 10 ** (sar['nesz_db'] / 10)
        sigma2 = nesz * cell * (CPI_S * sar['prf_hz']) * col.num_samples
        nr = np.random.default_rng([sc['seed'], CLIPH, sc['attempt'], 99])
        for s_ in (sig1, sig2):
            for q0 in range(0, n_p, 512):
                q1 = min(n_p, q0 + 512)
                s_[q0:q1] += (np.sqrt(sigma2 / 2) * (nr.standard_normal((q1 - q0, s_.shape[1])) + 1j * nr.standard_normal((q1 - q0, s_.shape[1])))).astype(np.complex64)
    return sig1, sig2, synth, stats


# ------------------------------------------------------------------------------------------------ image formation
def form_frames(sig, col, origin, B, aim, half, cal):
    """19 complex frames (1 s CPI, 0.5 s step, 8 tapered blocks per CPI) on the north-up 0.75 m grid. Returns z [19, n, n]
    complex64, frame times, plan."""
    geo = vs.Geometry.from_collect(col)
    n = int(round(2 * half / PIX))
    xs = aim[0] + (np.arange(n) - (n - 1) / 2) * PIX
    ys = aim[1] - (np.arange(n) - (n - 1) / 2) * PIX
    X, Y = np.meshgrid(xs, ys)
    g = (origin - geo.origin)[None, :] + np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1) @ B
    nb = int(round(CPI_S / BLOCK_S))
    stride = int(round(STEP_S / BLOCK_S))
    block = len(geo.t) // int(round(DURATION / BLOCK_S))       # exactly 160 blocks fit in the collect -> always 19 frames
    total = len(geo.t) // block
    starts = np.arange(0, total - nb + 1, stride)[:N_FRAMES]
    tc = np.array([0.5 * (geo.t[s * block] + geo.t[(s + nb) * block - 1]) for s in starts])
    plan = vs.VideoPlan(block, nb, starts, tc)
    out = np.zeros((len(starts), n, n), np.complex64)
    scale = cal / (nb * block)

    def on_frame(name, k, tcen, im):
        out[k] = im.reshape(n, n) * scale
    vs.videosar_multi(sig, geo, plan, [('f', g, None)], on_frame, upsample=4, device='gpu', progress=False)
    return out, tc, plan, (xs, ys)


def dpca_baseline(n=400, seed=0):
    """Fixed physical baseline at the DPCA condition on average: d / 2 = m * mean(V / native PRF), m = 1 if 2 <= d <= 5 m."""
    rng = np.random.default_rng(seed)
    alt = rng.uniform(500, 560, n) * 1e3
    v = np.sqrt(3.986004418e14 / (6378137.0 + alt))
    d = 2 * float(np.mean(v)) / NATIVE_PRF
    return d
