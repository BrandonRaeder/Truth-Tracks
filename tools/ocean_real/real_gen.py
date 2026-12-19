"""MIT. ocean_real_v1 generator core: realistic two-channel ocean VideoSAR set built on the ocean_easy generator.

What changes against ocean_easy_v1 (tools/ocean_easy, not modified):
 * all 26 ship hulls of the fleet catalogue (4.5 m row boat ... 335 m carrier), per-hull transit speeds from
   data/dataset/ocean_ship_speeds_v2.json capped at 13 m/s (25 kn), anchored / drifting ships, harbour speeds;
 * thermal noise ON: complex white noise added to the raw phase history of each channel independently, level = noise-equivalent
   sigma-zero drawn per ocean scene;
 * OCEAN SCENE REUSE: one ocean scene (sea state, wave-field realisation, clutter speckle, radar pass) is synthesised once
   ("base": sea only) and reused for several clips. A clip adds a "delta": its ships plus (modified - base) amplitudes of only
   the sea scatterers under its hulls, cast shadows and wakes, with the same speckle and velocity draws. The raw signal is
   linear in the scatterers, so base + delta equals the from-scratch signal up to the NUFFT tolerance (gate G3 proves it);
 * ship motion is the v2 model for every ship (tools/prepare_fleet_v2.py through tools/ocean_real/real_fleet.py).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'ocean_easy'))
import easy_gen as EG  # noqa: E402
import easy_geom as G  # noqa: E402
from easy_gen import S2, C, DURATION  # noqa: E402

VERSION = 'truthtracks_ocean_real_v1'
GEN_VERSION = 'tools/ocean_real/real_gen.py v1.0'
V_MAX = 13.0                       # m/s (25 kn): top speed in the set
NESZ_RANGE_DB = (-24.0, -17.0)     # noise-equivalent sigma-zero per ocean scene (spaceborne X-band range)
SCENE_SEEDS = dict(train=31001, val=32002, test=33003, pilot=34004, audit=35005, control=36006)
# split -> (scene split, first clip slot inside a scene). val_seen = NEW ship sets on TRAINING ocean scenes.
SPLITS = dict(train=('train', 0), val=('val', 0), test=('test', 0), pilot=('pilot', 0), val_seen=('train', 1000), pilot_seen=('pilot', 1000), audit=('audit', 0), control3km=('control', 0))
POOL_HELDOUT = ['CommercialCoaster', 'Ship_CargoLoopo']       # test split only (as in ocean_easy_v1)
CARRIERS = ['Ship_NimitzAlexdark', 'Ship_NimitzKarlabs']
P_CARRIER_CLIP = 0.025
N_SHIPS_P = {0: 0.10, 1: 0.30, 2: 0.30, 3: 0.20, 4: 0.10}
CLASS_P = {'boat_15_40m': 0.27, 'medium_40_100m': 0.30, 'large_100_200m': 0.27, 'very_large_200m_plus': 0.16}
# Hulls that never passed the detectability audit even at the relaxed small-boat margin (0 of 15-27 draws each, 8 sea / noise
# conditions, small-boat audit of 2026-11-11): not drawn at all, so no ship-motion time is spent on boats that would be removed.
NEVER_DETECTABLE = ['Ship_RowBoat', 'CommercialRHIB', 'Ship_ChrisCraft1969', 'Ship_Yacht', 'Ship_Tartane']
P_ANCHORED, P_HARBOUR = 0.12, 0.35
SMALL_CLASSES = ('small_under_15m', 'boat_15_40m')   # dropped (not placed) when not detectable; larger classes are kept and marked ignore

DEFAULT_CFG = dict(half=750.0, speed=(0.0, V_MAX), graze=(40.0, 60.0), squint=(-15.0, 15.0), wind=(2.0, 14.0), manoeuvre_frac=1 / 3,
                   clutter_spacing_m=1.0, wave_grid_m=3.0, chunk_s=0.1, wake=True, clutter=True, texture_nu_min=5.0, hull_variation=False,
                   gate_margin_db=10.0, gate_margin_small_db=3.0, gate_frac=0.9, motion='fleet_v2', reuse=8)


def _catalogue():
    cat = json.loads((ROOT / 'data/assets/vehicles/fleet_catalog.json').read_text())['models']
    cat = cat if isinstance(cat, list) else [dict(v, id=k) for k, v in cat.items()]
    spd = json.loads((ROOT / 'data/dataset/ocean_ship_speeds_v2.json').read_text())['models']
    out = {}
    for r in cat:
        if r.get('class_name') != 'ship' or r['id'] not in spd:
            continue
        k = r['id']
        if k in EG.HULLS:
            h = dict(EG.HULLS[k])
        else:
            dr = float(r.get('draft_m') or 0.06 * r['length_m'])
            hgt = max(float(r['height_m']) - dr, 0.3)
            L, B = float(r['length_m']), float(r['beam_m'])
            h = dict(length_m=L, beam_m=B, draft_m=dr, height_m=hgt, bounds_flu_m=[[-L / 2, -B / 2, -dr], [L / 2, B / 2, hgt]],
                     display_name=r.get('display_name'), fleet_role=r.get('fleet_role'))
        s = spd[k]
        h.update(speed_range_mps=[float(s['speed_range_mps'][0]), float(min(s['speed_range_mps'][1], V_MAX))], planing_capable=bool(s['planing_capable']),
                 displacement_cap_mps=float(s['displacement_cap_mps']), size_class=G.size_class(h['length_m']))
        out[k] = h
    return out


HULLS = _catalogue()
EG.HULLS.update(HULLS)             # in this process only: easy_clip.build_ships looks hulls up here


def h32(s):
    return EG.h32(s)


def split_scene(split, idx, reuse):
    """clip index of a split -> (scene split, scene index, slot inside the scene)"""
    ss, k0 = SPLITS[split]
    return ss, idx // reuse, k0 + idx % reuse


def sample_scene(scene_split, j, cfg):
    """everything that is fixed for an ocean scene: sea, wave-field seed, radar pass, polarisation, noise level"""
    seed = SCENE_SEEDS[scene_split]
    rng = np.random.default_rng([seed, j, 1])
    u10 = float(rng.uniform(*cfg['wind']))
    fetch = float(rng.uniform(50, 500) * 1000)
    hs, tp = EG.jonswap_stats(u10, fetch)
    sea = dict(wind_u10_mps=round(u10, 3), fetch_m=round(fetch, 1), wind_from_deg=round(float(rng.uniform(0, 360)), 2),
               ocean_seed=int(rng.integers(1, 2 ** 31 - 1)), ocean_grid=128, hs_m_jonswap=round(hs, 3), tp_s_jonswap=round(tp, 3))
    lat, lon = EG.SCENES[int(rng.integers(len(EG.SCENES)))]
    utc = '2026-%02d-%02dT%02d:%02d:%02dZ' % (int(rng.integers(1, 13)), int(rng.integers(1, 28)), int(rng.integers(0, 24)),
                                              int(rng.integers(0, 60)), int(rng.integers(0, 60)))
    geo_req = dict(graze_deg=float(rng.uniform(*cfg['graze'])), squint_deg=float(rng.uniform(*cfg['squint'])),
                   side=str(rng.choice(['L', 'R'])), node=str(rng.choice(['asc', 'desc'])), alt_km=float(rng.uniform(500, 560)),
                   aimpoint_enu_m=[float(rng.uniform(-20, 20)), float(rng.uniform(-20, 20)), 0.0])
    nesz = cfg['nesz_db'] if 'nesz_db' in cfg else round(float(rng.uniform(*NESZ_RANGE_DB)), 2)
    sar = dict(fc_hz=EG.FC, bandwidth_hz=EG.BW, pol=str(rng.choice(['VV', 'HH'], p=[.6, .4])), native_prf_hz=EG.NATIVE_PRF,
               scene_half_m=cfg['half'], baseline_m=EG.BASELINE_M, nesz_db=nesz)
    return dict(scene_key='%s_s%05d' % (scene_split, j), scene_split=scene_split, scene_index=int(j), scene_seed=seed, sea=sea,
                scene=dict(latitude=lat, longitude=lon), utc_coa=utc, geometry_request=geo_req, sar=sar)


def draw_speed(rng, hull, p_anchored=P_ANCHORED, p_harbour=P_HARBOUR):
    lo, hi = hull['speed_range_mps']
    u = rng.uniform()
    if u < p_anchored:
        return float(rng.uniform(0.15, 0.5)), 'anchored_or_drifting'
    if u < p_anchored + p_harbour:
        a, b = min(1.5, lo), min(6.0, hi)
        return float(rng.uniform(a, max(b, a + 0.1))), 'harbour'
    return float(rng.uniform(lo, hi)), 'transit'


def sample_ships(scene, split, slot, attempt, cfg, drop=()):
    """the ship set of one clip (hull, speed, heading, manoeuvre). drop: ship ids removed after the detectability audit."""
    rng = np.random.default_rng([scene['scene_seed'], scene['scene_index'], slot, attempt, 2])
    ks = sorted(N_SHIPS_P)
    n = int(rng.choice(ks, p=[N_SHIPS_P[k] for k in ks])) if cfg.get('n_ships') is None else int(cfg['n_ships'])
    is_test = scene['scene_split'] == 'test'
    names = [k for k in HULLS if k not in CARRIERS and (is_test or k not in POOL_HELDOUT) and (cfg.get('class_p') or k not in NEVER_DETECTABLE)]
    carrier = n > 0 and rng.uniform() < cfg.get('p_carrier', P_CARRIER_CLIP)
    class_p = cfg.get('class_p') or CLASS_P
    ships = []
    for i in range(n):
        if carrier and i == 0:
            m = str(rng.choice(CARRIERS))
        elif is_test and i == 0:
            m = str(rng.choice(POOL_HELDOUT))
        else:
            cls = str(rng.choice(list(class_p), p=list(class_p.values())))
            m = str(rng.choice([k for k in names if HULLS[k]['size_class'] == cls]))
        hull = HULLS[m]
        L = hull['length_m']
        v0, state = draw_speed(rng, hull, cfg.get('p_anchored', P_ANCHORED), cfg.get('p_harbour', P_HARBOUR))
        planing = bool(hull['planing_capable'] and v0 > hull['displacement_cap_mps'])
        man = dict(type='straight')
        if state != 'anchored_or_drifting' and rng.uniform() < cfg['manoeuvre_frac']:
            kind = str(rng.choice(['arc', 's_turn', 'speed_change']))
            t_on = float(rng.uniform(0.0, 4.0))
            if kind in ('arc', 's_turn'):
                rmax = min(math.radians(12.0), 0.5 * 9.81 / max(v0, 1.0)) if planing else min(math.radians(1.0), 0.3 * v0 / L)
                man = dict(type=kind, t_on=t_on, rate_rad_s=float(rng.choice([-1, 1]) * rng.uniform(0.4, 1.0) * rmax))
            else:
                a = float(np.clip(8.0 / L, 0.02, 0.15)) * float(rng.choice([-1, 1]))
                man = dict(type=kind, t_on=t_on, accel_mps2=a)
        ships.append(dict(id='ship_%04d' % i, model=m, speed_mps=round(v0, 3), speed_state=state, planing=planing,
                          heading_deg=round(float(rng.uniform(0, 360)), 2), manoeuvre=man, length_scale=1.0, beam_scale=1.0, house=None))
    return [s for s in ships if s['id'] not in set(drop)]


def scenario(split, idx, cfg, attempt=0, drop=()):
    """scenario dict in the ocean_easy schema (so easy_gen.design / easy_clip helpers work) plus the scene keys"""
    ss, j, slot = split_scene(split, idx, cfg['reuse'])
    scn = sample_scene(ss, j, cfg)
    ships = sample_ships(scn, split, slot, attempt, cfg, drop)
    sc = dict(schema=VERSION, generator=GEN_VERSION, split=split, clip='c%06d' % idx, seed=scn['scene_seed'], attempt=attempt, duration_s=DURATION,
              scene_key=scn['scene_key'], scene_split=ss, scene_index=j, scene_slot=slot, sea=scn['sea'], scene=scn['scene'], utc_coa=scn['utc_coa'],
              geometry_request=scn['geometry_request'], sar=dict(scn['sar']), ships_request=ships,
              config={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()})
    return sc


# ------------------------------------------------------------------------------------------------ synthesis with scene reuse
class SceneSynth:
    """Raw-signal synthesis for one ocean scene. base(): sea only, once. delta(ships): ships + (modified - base) sea scatterers.
    full(ships): from scratch in one pass (reference for the equality gate). All three use the same random draws."""

    def __init__(self, sc, col, rx2, origin, B, aim, cfg, log=print):
        self.sc, self.col, self.rx2, self.origin, self.B, self.aim, self.cfg, self.log = sc, col, rx2, origin, B, aim, cfg, log
        self.fields = {}            # per-chunk wave fields (GPU arrays are rebuilt from these numpy arrays)
        self.base_sig = None
        self.base_stats = None

    def _run(self, mode, ships):
        import cupy as cp
        from cupyx.scipy.ndimage import map_coordinates as cmap
        from ocean_fluid import OceanFluid
        from scipy.ndimage import gaussian_filter, map_coordinates
        from scipy.stats import gamma as gamma_dist, norm
        sc, col, rx2, origin, B, aim, cfg = self.sc, self.col, self.rx2, self.origin, self.B, self.aim, self.cfg
        sar, sea = sc['sar'], sc['sea']
        half = sar['scene_half_m']
        SCH = h32(sc['scene_key'])
        rng = np.random.default_rng([sc['seed'], SCH, 17])                 # scene-level: identical for every clip of the scene
        cp.random.seed(int(rng.integers(1, 2 ** 31 - 1)))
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
        nu = max(nu, float(cfg.get('texture_nu_min', 5.0)))
        tg = max(int(2 * half / 3.0), 8)
        gfield = gaussian_filter(rng.standard_normal((tg, tg)), 2.0)
        gfield = (gfield - gfield.mean()) / gfield.std()
        tex_grid = gamma_dist.ppf(norm.cdf(gfield), nu, scale=1 / nu).astype(np.float32)
        ti = ((N - aim[1] + half) / (2 * half) * (tg - 1)).clip(0, tg - 1)
        tj = ((E - aim[0] + half) / (2 * half) * (tg - 1)).clip(0, tg - 1)
        tex = map_coordinates(tex_grid, [ti, tj], order=1).astype(np.float32)
        wg = float(cfg['wave_grid_m'])
        nwg = int(2 * (half + 20) / wg) + 1
        wx = aim[0] - half - 20 + np.arange(nwg) * wg
        wy = aim[1] - half - 20 + np.arange(nwg) * wg
        fi = cp.asarray((N - wy[0]) / wg, cp.float32)
        fj = cp.asarray((E - wx[0]) / wg, cp.float32)
        Eg, Ng = cp.asarray(E), cp.asarray(N)
        tex_g = cp.asarray(tex)
        synth = EG.Synth2(col, rx2, srp)
        Bg = cp.asarray(B)
        o_loc = cp.asarray(origin - srp)
        u10 = float(sea['wind_u10_mps'])
        sigma_v = 0.12 + 0.025 * u10
        ship_sc = []
        for s in ships:
            srng = np.random.default_rng([sc['seed'], SCH, h32(sc['clip'] + s['id']), 23])
            ship_sc.append(S2.ship_scatterers(s, sar['fc_hz'], srng))
            s['rcs_model'] = dict(total_rcs_m2=ship_sc[-1]['total_rcs_m2'], freeboard_m=ship_sc[-1]['freeboard_m'],
                                  scatterers=int(len(ship_sc[-1]['pos'])), model='skolnik_median_rcs_distributed_v1 (ocean_sar_v2)')
            s['_solid'] = G.hull_solid(s['length_m'], s['beam_m'], s['height_m'], s.get('house'))
        chunk = max(1, int(round(cfg['chunk_s'] * sar['prf_hz'])))
        n_chunks = (n_p + chunk - 1) // chunk
        stats = dict(mode=mode, spikes=0, chunks=n_chunks, clutter_points=int(M), shadowed=0, hull_removed=0, wake_points=0, wave_s=0.0,
                     delta_points=0, ward_nu=nu, ward_nu_raw=nu_raw, sigma_v_mps=sigma_v)
        sum_s0 = 0.0
        fl = None
        wpts = None
        for c in range(n_chunks):
            p0, p1 = c * chunk, min(n_p, (c + 1) * chunk)
            pm = (p0 + p1) // 2
            t_c = float(synth.t[pm])
            arp = 0.5 * (col.pvp['TxPos'][pm] + col.pvp['RcvPos'][pm])
            arp_enu = (arp - origin) @ B.T
            if c not in self.fields:
                t1 = time.perf_counter()
                if fl is None:
                    if self.fields:
                        raise RuntimeError('wave-field cache is incomplete')
                    fl = OceanFluid(grid=int(sea['ocean_grid']), wind_u10_mps=float(sea['wind_u10_mps']), fetch_m=float(sea['fetch_m']),
                                    wind_from_deg=float(sea['wind_from_deg']), seed=int(sea['ocean_seed']), depths=np.array([0.0, -0.5]))
                    WX, WY = np.meshgrid(wx, wy)
                    wpts = np.stack([WX.ravel(), WY.ravel(), np.zeros(WX.size)], 1)
                fl.advance(t_c)
                w = np.concatenate([fl.sample(wpts[i:i + 150000]) for i in range(0, len(wpts), 150000)])
                Hh = w[:, 0].reshape(nwg, nwg)
                sy, sx = np.gradient(Hh, wg)
                self.fields[c] = np.stack([Hh, sx, sy, w[:, 2].reshape(nwg, nwg), w[:, 3].reshape(nwg, nwg), w[:, 4].reshape(nwg, nwg)]).astype(np.float32)
                stats['wave_s'] += time.perf_counter() - t1
            fields = cp.asarray(self.fields[c])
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
            if not cfg.get('clutter', True):
                s0 = s0 * 0.0
            s0_base = s0
            s0 = s0_base.copy()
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
                los_s /= np.linalg.norm(los_s)
                cotg = math.hypot(los_s[0], los_s[1]) / los_s[2]
                th = np.array([los_s[0], los_s[1]]) / math.hypot(los_s[0], los_s[1])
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
                        if scs.get('hmap') is not None:
                            # opt-in mesh hull (tools/ocean_real/mesh_scat): clutter hole = plan silhouette of the mesh, cast shadow from
                            # the mesh height map (body frame), so label, return, hole and shadow share one shape
                            if '_hmap_g' not in scs:
                                scs['_hmap_g'] = cp.asarray(scs['hmap'])
                            hg = scs['_hmap_g']
                            ix = cp.floor((xb_ - float(scs['hmap_lo'][0])) / scs['hmap_cell']).astype(cp.int64)
                            iy = cp.floor((yb_ - float(scs['hmap_lo'][1])) / scs['hmap_cell']).astype(cp.int64)
                            okm = (ix >= 0) & (ix < hg.shape[0]) & (iy >= 0) & (iy < hg.shape[1])
                            hmap = cp.where(okm, hg[cp.clip(ix, 0, hg.shape[0] - 1), cp.clip(iy, 0, hg.shape[1] - 1)], 0.0)
                            if j == 0:
                                hull = hmap > 0
                            occ |= (hmap >= hgt) & (hmap > 0)
                            continue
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
                # turbulent wake: only for ships that are under way (no wake for anchored / drifting ships)
                if cfg.get('wake', True) and s.get('wake', True):
                    cl, dq = EG.wake_centreline(s, t_c, n=61)
                    lo_, hi_ = cl.min(0) - 25.0, cl.max(0) + 25.0
                    idx = cp.nonzero((Eg > lo_[0]) & (Eg < hi_[0]) & (Ng > lo_[1]) & (Ng < hi_[1]))[0]
                    if len(idx):
                        e0, n0 = Eg[idx], Ng[idx]
                        fac = cp.ones(len(idx), cp.float32)
                        for j in range(len(cl)):
                            inw = (e0 - cl[j, 0]) ** 2 + (n0 - cl[j, 1]) ** 2 < (EG.wake_halfwidth(s, dq[j]) + 2.5) ** 2
                            fac = cp.where(inw, cp.minimum(fac, 0.35 + 0.65 * dq[j] / EG.WAKE_LEN), fac)
                        s0[idx] = s0[idx] * fac
                        if c == n_chunks // 2:
                            stats['wake_points'] += int((fac < 1).sum())
                body = scs['pos']
                wp = pos[None, :] + body @ R.T
                wv_pts = v[None, :] + np.cross(wv[None, :], body @ R.T)
                a_ = S2.ship_amplitudes(scs, R, los_s)
                sh_pts.append(wp); sh_vel.append(wv_pts); sh_amp.append(a_)
            # the same three random vectors in every mode (speckle real, speckle imaginary, velocity spread)
            g1 = cp.random.standard_normal(M, cp.float32)
            g2 = cp.random.standard_normal(M, cp.float32)
            dv = cp.random.standard_normal(M, cp.float32) * sigma_v
            sum_s0 += float(s0_base.mean()) * (p1 - p0)
            if mode == 'base':
                sel = None
                a_sea = cp.sqrt(s0_base * (spacing * spacing))
            elif mode == 'full':
                sel = None
                a_sea = cp.sqrt(s0 * (spacing * spacing))
            else:
                sel = cp.nonzero(s0 != s0_base)[0]
                a_sea = (cp.sqrt(s0[sel]) - cp.sqrt(s0_base[sel])) * spacing
                stats['delta_points'] = max(stats['delta_points'], int(len(sel)))
            pick = (lambda x: x) if sel is None else (lambda x: x[sel])
            amp = (a_sea * (pick(g1) + 1j * pick(g2)) / math.sqrt(2)).astype(cp.complex64)
            dvs = pick(dv)
            ve2, vn2, vu2 = pick(ve) + dvs * pick(lx), pick(vn) + dvs * pick(ly), pick(vu) + dvs * pick(lz)
            enu = cp.stack([pick(Eg), pick(Ng), pick(z).astype(cp.float64)], 1)
            loc = o_loc[None, :] + enu @ Bg
            vel = cp.stack([ve2, vn2, vu2], 1).astype(cp.float64) @ Bg
            if sh_pts and mode != 'base':
                P = np.concatenate(sh_pts); V = np.concatenate(sh_vel); A = np.concatenate(sh_amp)
                loc = cp.concatenate([loc, cp.asarray((origin - srp)[None, :] + P @ B)])
                vel = cp.concatenate([vel, cp.asarray(V @ B)])
                amp = cp.concatenate([amp, cp.asarray(A.astype(np.complex64))])
            if len(amp):
                synth.add(p0, p1, t_c, loc, vel, amp)
        if fl is not None:
            fl.close()
        stats.update(mean_sigma0_db=float(10 * np.log10(sum_s0 / n_p + 1e-30)), contributions=int(synth.contrib), synth_s=synth.seconds)
        return synth.out[0], synth.out[1], stats

    def base(self):
        if self.base_sig is None:
            s1, s2, st = self._run('base', [])
            self.base_sig, self.base_stats = (s1, s2), st
        return self.base_sig, self.base_stats

    def clip(self, ships):
        """base + delta for one ship set (the base is computed on first use)"""
        (b1, b2), bst = self.base()
        if not ships:
            return b1.copy(), b2.copy(), dict(bst, mode='base only (empty clip)', base_synth_s=bst['synth_s'], synth_s=0.0)
        d1, d2, st = self._run('delta', ships)
        d1 += b1
        d2 += b2
        st.update(base_synth_s=bst['synth_s'], mean_sigma0_db=bst['mean_sigma0_db'])
        return d1, d2, st

    def full(self, ships):
        return self._run('full', ships)


def add_noise(sig1, sig2, sc, cell, n_samples):
    """thermal noise in the raw domain, independent in the two receive channels; variance from the noise-equivalent sigma-zero
    (same scaling as easy_gen: a focused pixel of the 1 s CPI then carries noise power NESZ x cell in the stored calibration)"""
    sar = sc['sar']
    if sar.get('nesz_db') is None:
        return 0.0
    nesz = 10 ** (sar['nesz_db'] / 10)
    sigma2 = nesz * cell * (EG.CPI_S * sar['prf_hz']) * n_samples
    for ch, s_ in enumerate((sig1, sig2)):
        nr = np.random.default_rng([sc['seed'], h32(sc['split'] + sc['clip']), 99, ch])
        for q0 in range(0, s_.shape[0], 512):
            q1 = min(s_.shape[0], q0 + 512)
            s_[q0:q1] += (math.sqrt(sigma2 / 2) * (nr.standard_normal((q1 - q0, s_.shape[1]), np.float32) +
                                                   1j * nr.standard_normal((q1 - q0, s_.shape[1]), np.float32))).astype(np.complex64)
    return float(sigma2)
