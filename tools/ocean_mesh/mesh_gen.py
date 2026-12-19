"""MIT. ocean_mesh_v1 clip generator: the realistic two-channel open-ocean ship set rebuilt so that every ship return, clutter
hole, shadow and label comes from the same posed Unreal mesh, and the sea from the Unreal ocean field.

Reused unchanged from tools/ocean_real (plan stage): scenario sampling, v2 ship motion (the motion Unreal replays), placement
with signatures inside the scene, split / scene-reuse bookkeeping, detectability audit, thermal noise, image formation.
New here (sar stage):
 * sea surface heights and slopes = Unreal GPU ocean dumps (UTruthOceanField, Saved/RadarOcean/<scene>/t*.bin) at 0.1 s
   snapshots, sampled at every sea scatterer (no 2-3 m wave grid); orbital velocity from the same spectrum (tools/ocean_fluid.py,
   verified equal to the Unreal field) on a 4 m grid; horizontal particle motion integrated from it so positions and velocities
   agree;
 * fixed speckle per scatterer; position and amplitude cross-faded per pulse between snapshots (fade_synth.py): no 0.1 s steps;
 * ships: GPU ray tracing of the Unreal LOD0 hull mesh on the local wave surface (rtsar_gpu.py) every 0.1 s, plate unevenness
   per IACS Rec. 47 (3 mm rms, 0.8 m); one fixed brightness scale per hull (data/radar/ship_rcs_calibration_v1.json, the project owner 12 Nov)
   and unresolved deck fittings on the 11 simplified merchant hulls; clutter hole + shadow = each sea scatterer's line of sight
   to the radar tested against the posed meshes; ship waves from wake_field.py (the field the Unreal water also reads) plus the
   turbulent wake strip of EG.wake_centreline;
 * sea brightness: sea_model.py (two-scale model with the Elfouhaily 1997 short-wave spectrum; wind dependent);
 * labels: per frame, the plan-view footprint of the posed mesh (mask on the image grid + outline polygon);
 * Umbra-07 waveform at half bandwidth (318 MHz), 0.75 m grid, 1.5 km scene; noise floor drawn per sea from -17 to -14 dB
   (the project owner's choice; the real Umbra-07 image measures -12.8 dB, see NESZ_MEASURED_UMBRA07).
 * ambiguities and sidelobe clutter of the sea around the scene: far_sea.py (rfecho.farclutter with the real Umbra-07 antenna
   pattern and native PRF), once per sea. Measured on a pilot sea: about 30 dB below the scene's own sea (no visible effect).
   Ghosts of the scene's own ships fall about 9 km (azimuth) and 23 km (range) away, outside the 1.5 km scene.
 * NOT modelled: radio interference.

    radar venv: python tools/ocean_mesh/mesh_gen.py sar --out $TT_WORK_ROOT/Dataset/ocean_mesh_v1 --split pilot --start 0 --count 16
    project venv (v2 motion): python tools/ocean_mesh/mesh_gen.py plan ... (same arguments)
"""
from __future__ import annotations
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)

import argparse
import json
import math
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools/ocean_real'))
sys.path.insert(0, str(ROOT / 'tools/ocean_easy'))
import easy_gen as EG  # noqa: E402
EG.BW = 318e6                                      # Umbra-07 (636 MHz) processed at half bandwidth (the project owner, 12 Nov: option C)
import real_gen as RG  # noqa: E402
# Noise floor: drawn per sea from -17 to -14 dB (the project owner, 12 Nov 23:29Z: keep it, "ok being a little optimistic").
# For the record, the review measured the real Umbra-07 Port of LA image (2025-01-09, 636 MHz, VV, 737 km, graze 47.7 deg): its
# calibrated sigma0 map has a hard floor at -12.8 dB over the whole interior, land and water alike (local means of 5,184 looks
# never below -13.1 dB; open water is pure speckle at that level; tools/ocean_mesh/g4_noise_floor.py). The SICD metadata value
# (-38.3 dB) does not describe the image. So the draw is 1 to 4 dB more favourable than that collect.
RG.NESZ_RANGE_DB = (-17.0, -14.0)
NESZ_MEASURED_UMBRA07 = dict(nesz_db=-12.8, slant_range_m=736816.4, graze_deg=47.664)
RG.VERSION = 'truthtracks_ocean_mesh_v1'
RG.GEN_VERSION = 'tools/ocean_mesh/mesh_gen.py v0.1'
RG.NEVER_DETECTABLE = []                           # the old list came from the formula-hull brightness; the audit on mesh returns decides now
import real_clip as RC  # noqa: E402
import ocean_sar_v2 as S2  # noqa: E402
import sea_model as SEA  # noqa: E402


C = 299_792_458.0
DT_SNAP = 0.1                                               # snapshot step (s); a setting: ships / sea 0.1 s, aircraft may need 5-10 ms
SNAP_T = np.round(np.arange(-1, int(round(10.2 / DT_SNAP)) + 1) * DT_SNAP, 4)          # -0.1 .. 10.2 s
OCEAN_DIR = ROOT / 'Saved/RadarOcean'
UE = str(UE_EDITOR_CMD)
RCS_CAL = {h['hull']: h['scale_db'] for h in json.loads((ROOT / 'data/radar/ship_rcs_calibration_v1.json').read_text())['hulls']}
# the project-made low-poly merchant hulls (about 1,700 to 3,800 triangles, flat boxes): deck-fittings model applied to these only (the project owner, 12 Nov)
SIMPLIFIED_HULLS = {'CommercialTanker', 'CommercialContainerShip', 'CommercialBulkCarrier', 'CommercialCoaster', 'CommercialBarge', 'CommercialTrawler',
                    'CommercialSupplyVessel', 'CommercialTug', 'CommercialRHIB', 'Workboat', 'CargoShip'}
CFG = dict(RG.DEFAULT_CFG, clutter_spacing_m=0.6, ray_ds_m=0.2, unfair_mm=3.0, unfair_corr_m=0.8, prune_energy=0.999, max_bounces=3, fittings_share=0.25,
           gate_margin_db=3.0)        # the project owner, 13 Nov: the small-boat margin (3 dB) for every size


# ------------------------------------------------------------------------------------------------ Unreal ocean dumps
def dump_dir(sc):
    return OCEAN_DIR / sc['scene_key']


def ensure_ocean(scenes, log=print, timeout_s=900):
    """write the Unreal GPU ocean field of every scene at the snapshot times (one editor run for all missing scenes)"""
    jobs = []
    for sc in scenes:
        d = dump_dir(sc)
        missing = [t for t in SNAP_T if not (d / ('t%010.4f.bin' % t)).is_file()]
        if missing:
            s = sc['sea']
            jobs.append(dict(name=sc['scene_key'], u10=s['wind_u10_mps'], fetch_m=s['fetch_m'], wind_from_deg=s['wind_from_deg'],
                             seed=s['ocean_seed'], grid=int(s['ocean_grid']), times=[float(t) for t in missing]))
    if not jobs:
        return 0
    import os
    env = dict(os.environ, TT_OCEAN_JOBS=json.dumps(jobs))
    proj = str(ROOT / 'TruthTracks.uproject').replace('\\', '/')
    script = str(HERE / 'ue_dump_ocean.py').replace('\\', '/')
    t0 = time.time()
    idx = OCEAN_DIR / 'dump_index.json'
    p = subprocess.Popen([UE, proj, '-run=pythonscript', '-script=' + script, '-unattended', '-nosplash', '-nop4', '-AllowCommandletRendering',
                          '-RenderOffscreen'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    done = False
    while time.time() - t0 < timeout_s:         # the index is written after the last dump; the editor can hang on shutdown afterwards
        time.sleep(2.0)
        if idx.is_file() and idx.stat().st_mtime > t0:
            done = True
            break
        if p.poll() is not None:
            done = idx.is_file() and idx.stat().st_mtime > t0
            break
    time.sleep(1.0)
    p.kill()
    if not done:
        raise RuntimeError('Unreal ocean dump did not finish')
    for j in jobs:
        for t in j['times']:
            if not (OCEAN_DIR / j['name'] / ('t%010.4f.bin' % t)).is_file():
                raise RuntimeError('missing dump %s t=%s' % (j['name'], t))
    log('ocean dumps: %d scenes, %.0f s' % (len(jobs), time.time() - t0))
    return len(jobs)


class Ocean:
    """GPU sampler of the Unreal ocean dumps of one scene (height and slope: 4 wrapped bilinear cascades, as the water material)"""

    def __init__(self, sc):
        import cupy as cp
        import ue_ocean
        self.cp = cp
        self.d = dump_dir(sc)
        self.cache = {}
        d0 = ue_ocean.Dump(self.d / ('t%010.4f.bin' % SNAP_T[0]))
        self.lengths, self.n = d0.lengths, d0.n
        self._load = ue_ocean.Dump

    def field(self, t):
        if t not in self.cache:
            if len(self.cache) > 4:
                self.cache.pop(next(iter(self.cache)))
            self.cache[t] = self.cp.asarray(self._load(self.d / ('t%010.4f.bin' % t)).f)
        return self.cache[t]

    def sample(self, t, e, n_):
        cp = self.cp
        f = self.field(t)
        out = cp.zeros((3,) + e.shape)
        for c in range(4):
            L = float(self.lengths[c])
            x = e / L * self.n
            y = n_ / L * self.n
            x0, y0 = cp.floor(x), cp.floor(y)
            fx, fy = x - x0, y - y0
            x0 = x0.astype(cp.int64) % self.n
            y0 = y0.astype(cp.int64) % self.n
            x1, y1 = (x0 + 1) % self.n, (y0 + 1) % self.n
            for ch in range(3):
                g = f[c, :, :, ch]
                out[ch] += (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x1] * fx * (1 - fy) + g[y1, x0] * (1 - fx) * fy + g[y1, x1] * fx * fy)
        return out[0], out[1], out[2]


# ------------------------------------------------------------------------------------------------ meshes
_MESH = {}


def hull_mesh(model):
    if model not in _MESH:
        import hullmesh as HM
        v, t, m, meta = HM.load(model)
        _MESH[model] = (v, t, meta)
    return _MESH[model]


def posed(s, t):
    pos, R = S2.interp_pose(s, t)
    v, tri, meta = hull_mesh(s['model'])
    return v @ R.T + pos, tri, pos, R


# ------------------------------------------------------------------------------------------------ scene synthesis
class MeshSceneSynth:
    """base(): sea of one ocean scene, once. clip(ships): base + delta (ships by ray tracing, sea changed by hull / shadow / wake)."""

    def __init__(self, sc, g, cfg, log=print):
        self.sc, self.g, self.cfg, self.log = sc, g, cfg, log
        self.base_sig = None
        self.base_stats = None
        self._sea = None

    # sea state at every snapshot (positions, velocities, base amplitudes), computed once per scene, kept on the GPU per snapshot
    def _sea_setup(self):
        if self._sea is not None:
            return self._sea
        import cupy as cp
        from ocean_fluid import OceanFluid
        from scipy.ndimage import gaussian_filter, map_coordinates
        from scipy.stats import gamma as gamma_dist, norm
        sc, g, cfg = self.sc, self.g, self.cfg
        sar, sea = sc['sar'], sc['sea']
        half, aim = g['half'], g['aim']
        rng = np.random.default_rng([sc['seed'], RG.h32(sc['scene_key']), 17])
        sp = float(cfg['clutter_spacing_m'])
        nx = int(round(2 * half / sp))
        gx = (np.arange(nx) + 0.5) * sp - half
        E, N = np.meshgrid(gx, gx)
        E = E.ravel() + aim[0] + rng.uniform(-0.5, 0.5, E.size) * sp
        N = N.ravel() + aim[1] + rng.uniform(-0.5, 0.5, N.size) * sp
        M = E.size
        graze = g['graze']
        rho_g = C / (2 * sar['bandwidth_hz']) / math.cos(graze)
        cell = rho_g * sc['geometry']['az_res_cpi_m']
        look_az = math.radians(sc['geometry']['azimuth_deg'])
        phi_wind = look_az - math.radians(sea['wind_from_deg'])
        nu, nu_raw = S2.ward_nu(sc['geometry']['graze_deg'], cell, sar['pol'], phi_wind)
        nu = max(nu, float(cfg.get('texture_nu_min', 5.0)))
        tg = max(int(2 * half / 3.0), 8)
        gfield = gaussian_filter(rng.standard_normal((tg, tg)), 2.0)
        gfield = (gfield - gfield.mean()) / gfield.std()
        tex_grid = gamma_dist.ppf(norm.cdf(gfield), nu, scale=1 / nu).astype(np.float32)
        ti = ((N - aim[1] + half) / (2 * half) * (tg - 1)).clip(0, tg - 1)
        tj = ((E - aim[0] + half) / (2 * half) * (tg - 1)).clip(0, tg - 1)
        tex = map_coordinates(tex_grid, [ti, tj], order=1).astype(np.float32)
        u10 = float(sea['wind_u10_mps'])
        sigma_v = 0.12 + 0.025 * u10
        speck = ((rng.standard_normal(M) + 1j * rng.standard_normal(M)) / math.sqrt(2)).astype(np.complex64)
        dv = (rng.standard_normal(M) * sigma_v).astype(np.float32)
        oc = Ocean(sc)
        # orbital velocity on a 4 m grid from the same spectrum
        wg = 4.0
        nwg = int(2 * (half + 30) / wg) + 1
        wx = aim[0] - half - 30 + np.arange(nwg) * wg
        wy = aim[1] - half - 30 + np.arange(nwg) * wg
        WX, WY = np.meshgrid(wx, wy)
        wpts = np.stack([WX.ravel(), WY.ravel(), np.zeros(WX.size)], 1)
        fl = OceanFluid(grid=int(sea['ocean_grid']), wind_u10_mps=u10, fetch_m=float(sea['fetch_m']), wind_from_deg=float(sea['wind_from_deg']),
                        seed=int(sea['ocean_seed']), depths=np.array([0.0, -0.5]))
        vgrids = []
        t_s = time.perf_counter()
        for k, t in enumerate(SNAP_T):
            fl.advance(float(t))
            w = np.concatenate([fl.sample(wpts[i:i + 150000]) for i in range(0, len(wpts), 150000)])
            vgrids.append(np.stack([w[:, j].reshape(nwg, nwg) for j in (2, 3, 4)]).astype(np.float32))
        fl.close()
        self.log('    sea setup: %d scatterers, %d snapshots (velocity grids %.0f s)' % (M, len(vgrids), time.perf_counter() - t_s))
        self._sea = dict(M=M, sp=sp, tex=cp.asarray(tex), speck=cp.asarray(speck), dv=cp.asarray(dv), vgrids=vgrids, u10=u10, phi=phi_wind,
                         nu=nu, nu_raw=nu_raw, sigma_v=sigma_v, cell=cell, E=cp.asarray(E), N=cp.asarray(N),
                         fi=cp.asarray((N - wy[0]) / wg, cp.float32), fj=cp.asarray((E - wx[0]) / wg, cp.float32), oc=oc)
        return self._sea

    def _arp_enu(self, t):
        g = self.g
        col = g['col']
        tt = self._tt()
        p = int(np.clip(np.searchsorted(tt, t), 0, col.num_vectors - 1))
        arp = 0.5 * (col.pvp['TxPos'][p] + col.pvp['RcvPos'][p])
        return (arp - g['origin']) @ g['B'].T

    def _tt(self):
        if not hasattr(self, '_ttc'):
            from fade_synth import FadeSynth2
            fs = FadeSynth2.__new__(FadeSynth2)
            pvp = self.g['col'].pvp
            o = np.asarray(self.g['col'].srp, np.float64)
            tx = np.asarray(pvp['TxPos'], np.float64) - o
            rx = np.asarray(pvp['RcvPos'], np.float64) - o
            srp = np.asarray(pvp['SRPPos'], np.float64) - o
            r0 = np.linalg.norm(srp - tx, axis=1) + np.linalg.norm(srp - rx, axis=1)
            t = np.asarray(pvp['TxTime'], np.float64)
            self._ttc = t - t[0] + 0.5 * r0 / C
        return self._ttc

    def _walk(self):
        """sea geometry snapshot by snapshot, in time order: horizontal particle displacement integrated from the orbital velocity
        (trapezoid), height and slope from the Unreal dump at the displaced position"""
        import cupy as cp
        from cupyx.scipy.ndimage import map_coordinates as cmap
        S = self._sea_setup()
        xi = cp.zeros((S['M'], 2))
        prev_v = None
        for k, t in enumerate(SNAP_T):
            vg = cp.asarray(S['vgrids'][k])
            vel = cp.stack([cmap(vg[j], cp.stack([S['fi'], S['fj']]), order=1) for j in range(3)], 1)
            if prev_v is not None:
                xi += 0.5 * (prev_v[:, :2] + vel[:, :2]) * DT_SNAP
            prev_v = vel
            ex, nx_ = S['E'] + xi[:, 0], S['N'] + xi[:, 1]
            h, sx, sy = S['oc'].sample(float(t), ex, nx_)
            yield k, dict(t=float(t), e=ex, n=nx_, z=h, sx=sx, sy=sy, v=vel)

    def _sea_state(self, k, sn, idx=None, wake=None):
        """(p local ECEF-offset, v ECEF, sigma0) of the sea at snapshot k from the walker's geometry sn; idx: subset of scatterers;
        wake: (dh, dsx, dsy) added to height and slopes of that subset (ship waves)"""
        import cupy as cp
        S = self._sea
        sc, g = self.sc, self.g
        pick = (lambda a: a) if idx is None else (lambda a: a[idx])
        e_, n_, z_, sx_, sy_, v_ = (pick(sn[q]) for q in ('e', 'n', 'z', 'sx', 'sy', 'v'))
        if wake is not None:
            z_, sx_, sy_ = z_ + wake[0], sx_ + wake[1], sy_ + wake[2]
            if len(wake) > 3:
                v_ = v_ + wake[3].astype(v_.dtype)
        arp = self._arp_enu(sn['t'])
        lx = float(arp[0]) - e_
        ly = float(arp[1]) - n_
        lz = float(arp[2]) - z_
        ln = cp.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / ln, ly / ln, lz / ln
        nn = cp.sqrt(sx_ ** 2 + sy_ ** 2 + 1)
        cosl = (-sx_ * lx - sy_ * ly + lz) / nn
        theta = cp.arccos(cp.clip(cosl, -1, 1))
        lam = C / sc['sar']['fc_hz']
        s0 = SEA.sigma0_sea(theta, S['u10'], cp.full(theta.shape, S['phi'], cp.float32), sc['sar']['pol'], lam, xp=cp)
        s0 = cp.where(cosl > 0.02, s0, 0.0)
        slope = cp.sqrt(sx_ ** 2 + sy_ ** 2)
        s0 = s0 + (slope > (0.33 - 0.004 * S['u10'])) * (0.2 + 0.01 * S['u10'])
        s0 = s0 * pick(S['tex'])
        if not self.cfg.get('clutter', True):
            s0 = s0 * 0.0
        drift = pick(S['dv'])[:, None] * cp.stack([lx, ly, lz], 1)
        enu = cp.stack([e_, n_, z_], 1).astype(cp.float64) + drift * sn['t']
        vel = v_.astype(cp.float64) + drift
        Bg = cp.asarray(g['B'])
        o_loc = cp.asarray(g['origin'] - g['col'].srp)
        p = o_loc[None, :] + enu @ Bg
        v = vel @ Bg
        return dict(p=p, v=v, s0=s0, enu=enu, los=cp.stack([lx, ly, lz], 1), t=sn['t'], geo=sn if idx is None else None)

    def _amp(self, s0, idx=None):
        import cupy as cp
        S = self._sea
        sp = S['sp']
        sk = S['speck'] if idx is None else S['speck'][idx]
        return (cp.sqrt(s0) * sp * sk).astype(cp.complex64)

    def _stream(self):
        """get(k): sea state at snapshot k for k non-decreasing (keeps the last two; the walker only goes forward)"""
        walker = self._walk()
        held = {}

        def get(k):
            while k not in held:
                kk, geo = next(walker)
                held[kk] = self._sea_state(kk, geo)
                for x in [x for x in held if x < kk - 1]:
                    held.pop(x)
            return held[k]
        return get

    def _chunks(self):
        tt = self._tt()
        for k in range(len(SNAP_T) - 1):
            a, b = int(np.searchsorted(tt, SNAP_T[k])), int(np.searchsorted(tt, SNAP_T[k + 1]))
            if b > a:
                yield k, a, b

    def base(self):
        if self.base_sig is not None:
            return self.base_sig, self.base_stats
        from fade_synth import FadeSynth2
        S = self._sea_setup()
        g = self.g
        fs = FadeSynth2(g['col'], g['rx2'], g['col'].srp)
        t0 = time.perf_counter()
        sum_s0, n_s = 0.0, 0
        get = self._stream()
        for k, a, b in self._chunks():
            st0, st1 = get(k), get(k + 1)
            fs.add(a, b, dict(p=st0['p'], v=st0['v'], a=self._amp(st0['s0']), t_ref=st0['t']),
                   dict(p=st1['p'], v=st1['v'], a=self._amp(st1['s0']), t_ref=st1['t']), float(SNAP_T[k]), float(SNAP_T[k + 1]))
            sum_s0 += float(st0['s0'].mean()) * (b - a)
            n_s += b - a
        far = None
        if self.cfg.get('far_clutter', True):
            # sea outside the scene seen through antenna sidelobes, range and azimuth ambiguities (far_sea.py, rfecho.farclutter);
            # the same for every clip of this sea, so it is part of the base
            import far_sea
            f1, f2, far = far_sea.synth(self.sc, g, self.cfg, self.log)
            fs.out[0] += f1
            fs.out[1] += f2
            del f1, f2
            self.log('    far clutter (sidelobes + ambiguities of the surrounding sea): %d points, %.0f s' % (far['points'], far['seconds']))
        self.base_sig = (fs.out[0], fs.out[1])
        self.base_stats = dict(mode='base', clutter_points=int(S['M']), base_synth_s=fs.seconds, base_total_s=time.perf_counter() - t0, far_clutter=far,
                               mean_sigma0_db=float(10 * np.log10(sum_s0 / max(n_s, 1) + 1e-30)), ward_nu=S['nu'], ward_nu_raw=S['nu_raw'],
                               sigma_v_mps=S['sigma_v'], clutter_spacing_m=S['sp'])
        return self.base_sig, self.base_stats

    # ---- per clip
    def _ship_sets(self, ships, k):
        """ray-traced scatterers of every ship at snapshot k: dict(p, v, a) in local ECEF offsets (cupy)"""
        import cupy as cp
        import rtsar_gpu
        sc, g, cfg = self.sc, self.g, self.cfg
        t = float(SNAP_T[k])
        arp = self._arp_enu(t)
        oc = self._ocean()
        P, V, A = [], [], []
        info = []
        Bg = cp.asarray(g['B'])
        o_loc = cp.asarray(g['origin'] - g['col'].srp)
        mss_tot = 0.003 + 0.00512 * float(sc['sea']['wind_u10_mps'])
        for s in ships:
            vw, tri, pos, R = posed(s, t)
            vlin, wv = S2.pose_rates(s, t)
            los = arp - pos
            los /= np.linalg.norm(los)
            graze = math.asin(max(los[2], 0.05))
            L = max(s['length_m'], s['beam_m'])
            reach = 0.5 * L + float(vw[:, 2].max() - pos[2]) / math.tan(graze) + 15.0
            xs = cp.arange(pos[0] - reach, pos[0] + reach + 0.5, 0.5)
            ys = cp.arange(pos[1] - reach, pos[1] + reach + 0.5, 0.5)
            X, Y = cp.meshgrid(xs, ys)
            h, sx_, sy_ = oc.sample(t, X.ravel(), Y.ravel())
            nxg = len(xs)
            sv = cp.asnumpy(cp.stack([X.ravel(), Y.ravel(), h], 1))
            ii, jj = np.meshgrid(np.arange(len(ys) - 1), np.arange(nxg - 1), indexing='ij')
            q = (ii * nxg + jj).ravel()
            st = np.r_[np.c_[q, q + 1, q + nxg + 1], np.c_[q, q + nxg + 1, q + nxg]]
            res_mss = float(cp.mean(sx_ ** 2 + sy_ ** 2))
            if s['model'] in S2.GRP_MODELS:     # wood / fibreglass hulls: dielectric surface (inner metal parts are not in the meshes)
                mat = ('dielectric', complex(cfg.get('grp_eps', 4.0 - 0.2j)))
            elif cfg['unfair_mm'] > 0:
                mat = ('pec_rough', cfg['unfair_mm'] * 1e-3, cfg['unfair_corr_m'], R, pos, RG.h32(self.clip_name() + s['id']) % 2 ** 31)
            else:
                mat = 'pec'
            tr = rtsar_gpu.TracerGPU([(vw, tri, mat), (sv, st, 'sea')], sc['sar']['fc_hz'])
            out = tr.scatterers(-los, ds=cfg['ray_ds_m'], max_bounces=cfg['max_bounces'], pol=sc['sar']['pol'], sea_mss=max(mss_tot - res_mss, 0.002),
                                seed=RG.h32(self.clip_name() + s['id']) % 2 ** 31 + k, mirror_z=float(pos[2]))
            a = out['a']
            if len(a):
                pw = cp.abs(a) ** 2
                o = cp.argsort(-pw)
                c = cp.cumsum(pw[o]) / pw.sum()
                nkeep = int(cp.searchsorted(c, cfg['prune_energy'])) + 1
                keep = o[:nkeep]
                p_enu = out['p'][keep]
                rel = p_enu - cp.asarray(pos)
                v_enu = cp.asarray(vlin)[None, :] + cp.cross(cp.asarray(wv)[None, :], rel)
                P.append(o_loc[None, :] + p_enu @ Bg)
                V.append(v_enu @ Bg)
                # one fixed brightness scale per hull (ship_rcs_calibration_v1); the coherent part carries (1 - fittings share) of the target
                fit_on = cfg['fittings_share'] > 0 and s['model'] in SIMPLIFIED_HULLS
                cscale = RCS_CAL.get(s['model'], 0.0) + (10 * math.log10(1 - cfg['fittings_share']) if fit_on else 0.0)
                # rtsar amplitudes follow RCS = 4 pi |a|^2; the synthesis (as the sea: |a|^2 = sigma0 x area) uses RCS = |a|^2
                A.append((a[keep] * math.sqrt(4 * math.pi) * 10 ** (cscale / 20)).astype(cp.complex64))
                info.append(dict(id=s['id'], n_rays=int(out['n_rays']), n_scat=int(len(a)), n_keep=nkeep, rcs_dbsm=10 * math.log10(max(tr.rcs(out), 1e-12)) + cscale,
                                 bounce_share=[float((pw[out['nb'] == b_]).sum() / pw.sum()) for b_ in (1, 2, 3)]))
            # unresolved deck fittings (railings, pipes, vents, cleats ... absent from the meshes): fixed body-frame points on the
            # above-water surfaces, random complex amplitudes, total RCS = fittings_share x the reference curve; only points with a
            # clear line of sight to the radar return (same mesh shadowing as everything else)
            if cfg['fittings_share'] > 0 and s['model'] in SIMPLIFIED_HULLS:
                fp_b, fa = self._fittings(s)
                fw = cp.asarray(fp_b @ R.T + pos)
                hull_tr = rtsar_gpu.TracerGPU([(vw, tri, 'pec')], sc['sar']['fc_hz'])
                losg = cp.asarray(los)
                vis = ~hull_tr._occluded_g(fw + 0.05 * losg, cp.tile(losg, (len(fw), 1)))
                vis &= fw[:, 2] > 0.2
                fwv = fw[vis]
                rel = fwv - cp.asarray(pos)
                P.append(o_loc[None, :] + fwv @ Bg)
                V.append((cp.asarray(vlin)[None, :] + cp.cross(cp.asarray(wv)[None, :], rel)) @ Bg)
                A.append(fa[vis])
        if not P:
            return dict(p=cp.zeros((0, 3)), v=cp.zeros((0, 3)), a=cp.zeros(0, cp.complex64), t_ref=t), info
        return dict(p=cp.concatenate(P), v=cp.concatenate(V), a=cp.concatenate(A), t_ref=t), info

    def _fittings(self, s):
        """body-frame fitting points of one ship (area-weighted on above-water facets, about one per 2 m2, at most 40k) and their fixed
        complex amplitudes (Rayleigh, seeded by clip and ship); sum of |a|^2 = fittings_share x curve(L) when all are visible"""
        import cupy as cp
        key = (self.clip_name(), s['id'], s['model'])     # per clip: ship ids repeat across the clips of a scene
        if not hasattr(self, '_fit_cache'):
            self._fit_cache = {}
        if key not in self._fit_cache:
            v, tri, meta = hull_mesh(s['model'])
            a_, b_, c_ = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
            area = 0.5 * np.linalg.norm(np.cross(b_ - a_, c_ - a_), axis=1)
            above = np.maximum.reduce([a_[:, 2], b_[:, 2], c_[:, 2]]) > 0.2
            w = np.where(above, area, 0.0)
            n = int(np.clip(w.sum() / 2.0, 50, 40000))
            rng = np.random.default_rng(RG.h32(self.clip_name() + s['id'] + 'fittings'))
            j = rng.choice(len(w), n, p=w / w.sum())
            u, vv = rng.uniform(size=n), rng.uniform(size=n)
            fl = u + vv > 1
            u[fl], vv[fl] = 1 - u[fl], 1 - vv[fl]
            pts = a_[j] + u[:, None] * (b_[j] - a_[j]) + vv[:, None] * (c_[j] - a_[j])
            cal = json.loads((ROOT / 'data/radar/ship_rcs_calibration_v1.json').read_text())['curve']
            sig = 10 ** ((cal['a'] + cal['b'] * math.log10(s['length_m'])) / 10) * self.cfg['fittings_share']
            # lognormal power spread (12 dB; 8 dB tried first gave a brightest-cell share of about -24 dB on the 80 m test vessel): a few fittings dominate, as in real ships (the brightest 3 m2 cell of the five real
            # Umbra-07 ships holds -8 to -18 dB of the ship's total, median -12; uniform Rayleigh fittings would give about -20)
            wgt = np.exp(rng.normal(0.0, self.cfg.get('fittings_spread_db', 12.0) / 4.343, n))
            amp = np.sqrt(sig * wgt / wgt.sum()) * np.exp(1j * rng.uniform(0, 2 * math.pi, n))      # synthesis convention: RCS = |a|^2
            self._fit_cache[key] = (pts, cp.asarray(amp.astype(np.complex64)))
        return self._fit_cache[key]

    def clip_name(self):
        """the clip being synthesised (self.sc is the scene's first clip; per-ship random draws must not depend on clip order)"""
        return self.cur_sc['clip']

    def _ocean(self):
        if not hasattr(self, '_oc'):
            self._oc = Ocean(self.sc)
        return self._oc

    def _sea_mod(self, ships, k, st):
        """sigma0 multiplier for the sea at snapshot k: 0 under the hulls and in their shadows (ray to the radar blocked by a posed mesh),
        turbulent wake darkening behind ships under way. Returns (idx, factor) for the changed scatterers only."""
        import cupy as cp
        import rtsar_gpu
        t = float(SNAP_T[k])
        enu = st['enu']
        idx_all, fac_all = [], []
        meshes = []
        for s in ships:
            vw, tri, pos, R = posed(s, t)
            meshes.append((vw, tri, 'pec'))
        tr = rtsar_gpu.TracerGPU(meshes, self.sc['sar']['fc_hz'])
        fac = None
        cand = cp.zeros(len(enu), bool)
        for s in ships:
            vw, tri, pos, R = posed(s, t)
            arp = self._arp_enu(t)
            los = (arp - pos) / np.linalg.norm(arp - pos)
            reach = 0.5 * max(s['length_m'], s['beam_m']) + float(vw[:, 2].max() - pos[2]) * math.hypot(los[0], los[1]) / max(los[2], 0.05) + 5.0
            cand |= (cp.abs(enu[:, 0] - pos[0]) < reach) & (cp.abs(enu[:, 1] - pos[1]) < reach)
        idx = cp.nonzero(cand)[0]
        f = cp.ones(len(idx), cp.float32)
        if len(idx):
            occ = tr._occluded_g(enu[idx] + st['los'][idx] * 0.05, st['los'][idx])
            f = cp.where(occ, 0.0, f)
        idx_all.append(idx)
        fac_all.append(f)
        stats = dict(hole_or_shadow=int((f == 0).sum()))
        if self.cfg.get('wake', True):
            for s in ships:
                if not s.get('wake', True):
                    continue
                cl, dq = EG.wake_centreline(s, t, n=61)
                lo_, hi_ = cl.min(0) - 25.0, cl.max(0) + 25.0
                wi = cp.nonzero((enu[:, 0] > lo_[0]) & (enu[:, 0] < hi_[0]) & (enu[:, 1] > lo_[1]) & (enu[:, 1] < hi_[1]))[0]
                if len(wi):
                    e0, n0 = enu[wi, 0], enu[wi, 1]
                    fw = cp.ones(len(wi), cp.float32)
                    for j in range(len(cl)):
                        inw = (e0 - cl[j, 0]) ** 2 + (n0 - cl[j, 1]) ** 2 < (EG.wake_halfwidth(s, dq[j]) + 2.5) ** 2
                        fw = cp.where(inw, cp.minimum(fw, 0.35 + 0.65 * dq[j] / EG.WAKE_LEN), fw)
                    idx_all.append(wi)
                    fac_all.append(fw)
        idx = cp.concatenate(idx_all)
        fac = cp.concatenate(fac_all)
        # combine duplicates (minimum factor)
        if len(idx):
            order = cp.argsort(idx)
            idx, fac = idx[order], fac[order]
            uniq, start = cp.unique(idx, return_index=True)
            fmin = cp.asarray(np.minimum.reduceat(cp.asnumpy(fac), cp.asnumpy(start)))
            sel = fmin < 1
            idx, fac = uniq[sel], fmin[sel]
        return idx, fac, stats

    def clip(self, ships):
        """base + the sum of one delta per ship. Deltas are cached per clip and ship, so removing an undetectable small boat costs
        nothing (the signal is linear; ships, their shadows and wakes do not overlap by placement)."""
        (b1, b2), bst = self.base()
        if not ships:
            return b1.copy(), b2.copy(), dict(bst, mode='base only (empty clip)', synth_s=0.0)
        if not hasattr(self, '_dcache') or self._dcache.get('clip') != self.cur_clip:
            self._dcache = dict(clip=self.cur_clip)
        d1, d2 = b1.copy(), b2.copy()
        st_all, wakes_all = [], []
        for s in ships:
            if s['id'] not in self._dcache:
                x1, x2, st = self._clip_one([s])
                self._dcache[s['id']] = (x1, x2, st, self.last_wakes[0])
            x1, x2, st, wk = self._dcache[s['id']]
            d1 += x1
            d2 += x2
            st_all.append(st)
            wakes_all.append(wk)
        self.last_wakes = wakes_all
        st = dict(st_all[0])
        for key in ('delta_synth_s', 'delta_total_s', 'ray_s', 'sea_mod_s'):
            st[key] = float(sum(x.get(key, 0.0) for x in st_all))
        st['ships_mid'] = [m for x in st_all for m in (x.get('ships_mid') or [])]
        st['per_ship'] = [dict(delta_total_s=x.get('delta_total_s'), region_points=x.get('region_points')) for x in st_all]
        return d1, d2, st

    def _clip_one(self, ships):
        import cupy as cp
        from fade_synth import FadeSynth2
        (b1, b2), bst = self.base()
        b1 = np.zeros_like(b1)       # delta only (the base is added once in clip())
        b2 = np.zeros_like(b2)
        g = self.g
        fs = FadeSynth2(g['col'], g['rx2'], g['col'].srp)
        t0 = time.perf_counter()
        tm = dict(ray_s=0.0, sea_mod_s=0.0)
        info_mid = None
        cache = {}
        get = self._stream()
        # Kelvin wave field of every ship under way (one steady field per ship and clip, wake_field.py; also written for Unreal)
        import wake_field as WF
        t1 = time.perf_counter()
        recs = []
        for s in ships:
            P_, T_ = np.asarray(s['pose_pos'], float), np.asarray(s['pose_t'], float)
            U_ = float(np.median(np.linalg.norm(np.diff(P_[:, :2], axis=0), axis=1) / np.diff(T_)))
            if s.get('_kelvin_rec') is not None:          # the field Unreal rendered with (rendered clips)
                recs.append(s['_kelvin_rec'])
                continue
            recs.append(WF.ship_field(s['length_m'], s['beam_m'], s.get('draft_m') or 0.06 * s['length_m'], U_) if self.cfg.get('kelvin', True) else None)
        self.last_wakes = recs
        wakes = WF.WakeSampler(ships, recs) if any(r is not None for r in recs) else None
        tm['kelvin_s'] = time.perf_counter() - t1
        # only the sea scatterers a ship can change this clip (hull, shadow, wake) are walked and re-synthesised
        region = self._clip_region(ships, wakes)
        S_full = self._sea
        self._sea = {k: (v[region] if isinstance(v, cp.ndarray) and v.ndim >= 1 and v.shape[0] == S_full['M'] else v) for k, v in S_full.items()}
        self._sea['M'] = int(len(region))
        tm['region_points'] = int(len(region))
        try:
            return self._clip_inner(ships, wakes, fs, t0, tm, b1, b2, bst)
        finally:
            self._sea = S_full

    def _clip_region(self, ships, wakes):
        import cupy as cp
        S = self._sea
        E, N = S['E'], S['N']
        keep = cp.zeros(len(E), bool)
        for s in ships:
            vw, tri, pos, R = posed(s, 5.0)
            hmax = float(vw[:, 2].max() - pos[2])
            reach = 0.5 * max(s['length_m'], s['beam_m']) + 2.0 * hmax + 40.0      # hull, shadow (graze >= 30 deg), turbulent wake start
            for t in SNAP_T[::10]:
                p, _ = S2.interp_pose(s, float(t))
                keep |= (cp.abs(E - p[0]) < reach) & (cp.abs(N - p[1]) < reach)
            if self.cfg.get('wake', True) and s.get('wake', True):                   # turbulent wake along the past track
                cl, dq = EG.wake_centreline(s, 5.0, n=31)
                for j in range(len(cl)):
                    keep |= (E - cl[j, 0]) ** 2 + (N - cl[j, 1]) ** 2 < (EG.wake_halfwidth(s, dq[j]) + 40.0) ** 2
        if wakes is not None:                                                        # Kelvin waves (looser thresholds than per snapshot)
            for t in (0.0, 5.0, 10.0):
                dh, dsx, dsy, (ve, vn, vu) = wakes.sample(t, E, N, lambda s_, t_: S2.interp_pose(s_, t_))
                keep |= (cp.abs(dh) > 0.15) | (cp.sqrt(dsx ** 2 + dsy ** 2) > 0.01) | (cp.sqrt(ve ** 2 + vn ** 2 + vu ** 2) > 0.03)
        return cp.nonzero(keep)[0]

    def _clip_inner(self, ships, wakes, fs, t0, tm, b1, b2, bst):
        import cupy as cp
        info_mid = None
        cache = {}
        get = self._stream()

        def snap(k):
            if k not in cache:
                for kk in list(cache):
                    if kk < k - 1:
                        cache.pop(kk)
                st = get(k)
                t1 = time.perf_counter()
                idx, fac, sstat = self._sea_mod(ships, k, st)
                # ship waves (Kelvin field, wake_field.py): scatterers where the wake changes height by > 2 cm or slope by > 0.005
                wk = None
                if wakes is not None:
                    geo = st['geo']
                    dh, dsx, dsy, (wve, wvn, wvu) = wakes.sample(float(SNAP_T[k]), geo['e'], geo['n'], lambda s_, t_: S2.interp_pose(s_, t_))
                    # radar-relevant changes only: tilt (sigma0), orbital velocity (Doppler, velocity bunching), height above 10 cm
                    # what the radar sees of the wake: velocity along the line of sight (Doppler: 0.05 m/s moves a scatterer about 4 m in
                    # azimuth, several pixels), tilt in the incidence plane (0.02 is about 0.3 dB of sea brightness), and height above 0.3 m
                    los_ = st['los']
                    lh = cp.sqrt(los_[:, 0] ** 2 + los_[:, 1] ** 2) + 1e-9
                    v_los = wve * los_[:, 0] + wvn * los_[:, 1] + wvu * los_[:, 2]
                    s_rng = (dsx * los_[:, 0] + dsy * los_[:, 1]) / lh
                    widx = cp.nonzero((cp.abs(v_los) > 0.05) | (cp.abs(s_rng) > 0.02) | (cp.abs(dh) > 0.30))[0]
                    if len(widx):
                        wk = (widx, self._sea_state(k, geo, idx=widx, wake=(dh[widx], dsx[widx], dsy[widx], cp.stack([wve[widx], wvn[widx], wvu[widx]], 1))))
                    sstat = dict(sstat, wake_points=int(len(widx)))
                tm['sea_mod_s'] += time.perf_counter() - t1
                t1 = time.perf_counter()
                shp, info = self._ship_sets(ships, k)
                tm['ray_s'] += time.perf_counter() - t1
                cache[k] = dict(st=st, idx=idx, fac=fac, ships=shp, info=info, sstat=sstat, wk=wk)
            return cache[k]

        def lookup(sorted_idx, vals, u, default):
            out = cp.full(len(u), default, dtype=vals.dtype) if vals.ndim == 1 else cp.tile(default, (len(u), 1))
            if len(sorted_idx):
                pos = cp.clip(cp.searchsorted(sorted_idx, u), 0, len(sorted_idx) - 1)
                hit = sorted_idx[pos] == u
                out[hit] = vals[pos[hit]]
            return out

        def modified(S_, u):
            """base subset and modified subset (ship waves move and tilt the surface; hull / shadow / turbulent wake scale sigma0)"""
            st = S_['st']
            p_b, v_b, s0_b = st['p'][u], st['v'][u], st['s0'][u]
            f = lookup(S_['idx'], S_['fac'], u, 1.0)
            p_m, v_m, s0_m = p_b.copy(), v_b.copy(), s0_b.copy()
            if S_['wk'] is not None:
                widx, ws = S_['wk']
                pos = cp.clip(cp.searchsorted(widx, u), 0, len(widx) - 1)
                hit = widx[pos] == u
                p_m[hit], v_m[hit], s0_m[hit] = ws['p'][pos[hit]], ws['v'][pos[hit]], ws['s0'][pos[hit]]
            return p_b, v_b, self._amp(s0_b, u), p_m, v_m, self._amp(s0_m * f, u)
        n_ship_pts = []
        for k, a, b in self._chunks():
            A_, B_ = snap(k), snap(k + 1)
            # sea delta over the union of changed scatterers at both ends: remove the base scatterer, add the modified one
            sets = [A_['idx'], B_['idx']] + [S_['wk'][0] for S_ in (A_, B_) if S_['wk'] is not None]
            u = cp.unique(cp.concatenate(sets))
            tk, tk1 = float(SNAP_T[k]), float(SNAP_T[k + 1])
            parts0, parts1 = [], []          # one synthesis call per chunk: every state re-referenced to t_k (state 0) / t_k+1 (state 1)
            if len(u):
                pbA, vbA, abA, pmA, vmA, amA = modified(A_, u)
                pbB, vbB, abB, pmB, vmB, amB = modified(B_, u)
                parts0.append((pbA, vbA, -abA))
                parts1.append((pbB, vbB, -abB))
                parts0.append((pmA, vmA, amA))
                parts1.append((pmB, vmB, amB))
            # ships: set k fades out, set k+1 fades in (a straight trajectory p + v (t - t_ref) seen from either reference time)
            for S_, out in ((A_['ships'], 0), (B_['ships'], 1)):
                if len(S_['a']):
                    z = cp.zeros_like(S_['a'])
                    p_k = S_['p'] + S_['v'] * (tk - S_['t_ref'])
                    p_k1 = S_['p'] + S_['v'] * (tk1 - S_['t_ref'])
                    parts0.append((p_k, S_['v'], S_['a'] if out == 0 else z))
                    parts1.append((p_k1, S_['v'], z if out == 0 else S_['a']))
            if parts0:
                cat = lambda L_, j: cp.concatenate([cp.asarray(x[j]) for x in L_])  # noqa: E731
                fs.add(a, b, dict(p=cat(parts0, 0), v=cat(parts0, 1), a=cat(parts0, 2).astype(cp.complex64), t_ref=tk),
                       dict(p=cat(parts1, 0), v=cat(parts1, 1), a=cat(parts1, 2).astype(cp.complex64), t_ref=tk1), tk, tk1)
            n_ship_pts.append(len(A_['ships']['a']))
            if k == len(SNAP_T) // 2:
                info_mid = A_['info'], A_['sstat']
        d1, d2 = fs.out
        d1 += b1
        d2 += b2
        st = dict(bst, mode='base + delta', delta_synth_s=fs.seconds, delta_total_s=time.perf_counter() - t0, ray_s=tm['ray_s'], sea_mod_s=tm['sea_mod_s'],
                  ship_points_mean=float(np.mean(n_ship_pts)) if n_ship_pts else 0.0, ships_mid=info_mid[0] if info_mid else None,
                  sea_mod_mid=info_mid[1] if info_mid else None)
        return d1, d2, st


# ------------------------------------------------------------------------------------------------ labels from the posed mesh
def mesh_labels(ships, tc, xs, ys):
    """per ship and frame: plan-view footprint mask of the posed mesh on the image grid (row 0 = north) and outline polygons"""
    import matplotlib
    matplotlib.use('Agg')
    import contourpy
    import cupy as cp
    import rtsar_gpu
    X, Y = np.meshgrid(xs, ys)
    out = {}
    for s in ships:
        masks, polys = [], []
        for t in tc:
            vw, tri, pos, R = posed(s, float(t))
            lo, hi = vw.min(0), vw.max(0)
            ci = np.nonzero((xs >= lo[0] - 1) & (xs <= hi[0] + 1))[0]
            ri = np.nonzero((ys >= lo[1] - 1) & (ys <= hi[1] + 1))[0]
            m = np.zeros(X.shape, bool)
            if len(ci) and len(ri):
                sub = np.ix_(ri, ci)
                px, py = X[sub].ravel(), Y[sub].ravel()
                tr = rtsar_gpu.TracerGPU([(vw, tri, 'pec')])
                o = cp.asarray(np.c_[px, py, np.full(len(px), hi[2] + 50.0)])
                hit = cp.asnumpy(tr._occluded_g(o, cp.tile(cp.asarray([0, 0, -1.0]), (len(px), 1))))
                m[sub] = hit.reshape(len(ri), len(ci))
            masks.append(m)
            cg = contourpy.contour_generator(xs, ys, m.astype(float))
            lines = cg.lines(0.5)
            polys.append([np.round(L_, 3).tolist() for L_ in sorted(lines, key=len, reverse=True)])
        out[s['id']] = dict(masks=np.array(masks), polygons=polys)
    return out


# ------------------------------------------------------------------------------------------------ clip
_SCENE = {}


def sar_clip(root, split, idx, cfg, log=print):
    cdir = RC.clip_dir(root, split, idx)
    state_name = cfg.get('state_name', 'state.json')
    if (cdir / state_name).is_file() and json.loads((cdir / state_name).read_text()).get('done'):
        return 'done already'
    pf = RC.work_dir(root, split, idx) / 'plan.pkl'
    if not pf.is_file():
        return 'not planned yet'
    t_all = time.perf_counter()
    plan = pickle.load(open(pf, 'rb'))
    sc, ships = plan['sc'], plan['ships']
    ensure_ocean([sc], log=log)
    g = RC.geometry(sc)
    sar = sc['sar']
    half, lam, graze, fr, tc = g['half'], g['lam'], g['graze'], g['fr'], g['tc']
    col = g['col']
    ns = col.num_samples
    rho_g = C / (2 * sar['bandwidth_hz']) / math.cos(graze)
    cell = rho_g * sc['geometry']['az_res_cpi_m']
    from rfecho import videosar as vs
    cal = 1.0 / (ns * float(np.mean(vs._taylor(ns))) * math.sqrt(cell))
    if _SCENE.get('key') != sc['scene_key']:
        _SCENE.clear()
        _SCENE.update(key=sc['scene_key'], synth=MeshSceneSynth(sc, g, cfg, log))
    ss = _SCENE['synth']
    ss.cur_clip = (split, idx)
    ss.cur_sc = sc
    tm = {}
    dropped = []
    for rnd in range(3):
        t0 = time.perf_counter()
        sig1, sig2, stats = ss.clip(ships)
        noise_var = RG.add_noise(sig1, sig2, sc, cell, ns)
        tm['synth_total_s'] = tm.get('synth_total_s', 0.0) + time.perf_counter() - t0
        t0 = time.perf_counter()
        z1, tc2, vplan, (xs, ys) = EG.form_frames(sig1, col, g['origin'], g['B'], g['aim'], half, cal)
        z2, _, _, _ = EG.form_frames(sig2, g['col2'], g['origin'], g['B'], g['aim'], half, cal)
        del sig1, sig2
        tm['frames_s'] = tm.get('frames_s', 0.0) + time.perf_counter() - t0
        t0 = time.perf_counter()
        truth_ships, labels_ships, wins, why = RC.EC.ship_truth(ships, fr, g['sats'], g['satvs'], tc, half, g['aim'], sar['prf_hz'], lam)
        det, fails = RC.detect_audit(z1, xs, ys, g, ships, truth_ships, labels_ships, wins, sc, cfg) if ships else ([], [])
        tm['gate_s'] = tm.get('gate_s', 0.0) + time.perf_counter() - t0
        small_fail = [s for s in ships if s['id'] in fails and s['size_class'] in RG.SMALL_CLASSES]
        if not small_fail or cfg.get('keep_small_fail') or rnd == 2:      # rendered clips: Unreal drew the boat, so it stays and is marked ignore
            break
        for s, d, t_ in zip(ships, det, truth_ships):
            if s in small_fail:
                dropped.append(dict(id=s['id'], model=s['model'], length_m=s['length_m'], speed_mps=s['speed_command_mps'],
                                    min_margin_db=float(np.nanmin(d['margin'])), median_margin_db=float(np.nanmedian(d['margin']))))
        ships = [s for s in ships if s not in small_fail]
        log('  %s/%s: %d small boat(s) not detectable, removed; re-synthesising' % (split, sc['clip'], len(small_fail)))
    t0 = time.perf_counter()
    ml = mesh_labels(ships, tc, xs, ys)
    for L_ in labels_ships:
        for k, lf in enumerate(L_['frames']):
            lf['footprint_enu_m'] = ml[L_['id']]['polygons'][k][0] if ml[L_['id']]['polygons'][k] else []
            lf['footprint_parts'] = len(ml[L_['id']]['polygons'][k])
            lf['footprint_source'] = 'plan-view footprint of the posed Unreal LOD0 mesh (top-down ray cast on the image grid)'
    tm['labels_s'] = time.perf_counter() - t0
    # ---- write (same layout as ocean_real_v1, plus labels/masks.npz)
    t0 = time.perf_counter()
    for d_ in ('sar', 'labels', 'truth'):
        (cdir / d_).mkdir(parents=True, exist_ok=True)
    n = z1.shape[1]
    V = sc['geometry']['platform_speed_mps']
    tau = sar['baseline_m'] / (2 * V)
    meta = dict(schema='truthtracks_ocean_mesh_sar_v1', generator=RG.GEN_VERSION,
                grid=dict(pixel_m=EG.PIX, shape=[n, n], x_east_m=[float(xs[0]), float(xs[-1])], y_north_m=[float(ys[0]), float(ys[-1])],
                          frame='north-up scene ENU ground plane z=0, row 0 = north'),
                cpi_s=EG.CPI_S, step_s=EG.STEP_S, n_frames=len(fr), blocks_per_cpi=vplan.n_blocks,
                radar=dict(fc_hz=sar['fc_hz'], wavelength_m=lam, bandwidth_hz=sar['bandwidth_hz'], pol=sar['pol'], native_prf_hz=sar['native_prf_hz'],
                           effective_prf_hz=sar['prf_hz'], pulses=int(col.num_vectors), samples=int(ns), thermal_noise='on', nesz_db=sar.get('nesz_db'),
                           nesz_source='drawn per sea from %.0f to %.0f dB (the real Umbra-07 Port of LA image measures %.1f dB)' % (
                               RG.NESZ_RANGE_DB[0], RG.NESZ_RANGE_DB[1], NESZ_MEASURED_UMBRA07['nesz_db']),
                           ambiguities=('sea outside the scene through the Umbra-07 antenna pattern: sidelobes, range ambiguities k = -2..2 at the native PRF, '
                                        'azimuth ambiguities (tools/ocean_mesh/far_sea.py)') if cfg.get('far_clutter', True) else 'off',
                           sea_sigma0_source='tools/ocean_mesh/sea_model.py (Elfouhaily 1997 short-wave spectrum)',
                           reference='Umbra-07 Port of LA collect (9.8 GHz, 636 MHz) processed at half bandwidth'),
                channels=dict(n=2, transmit='one, at phase centre 1', baseline_m=sar['baseline_m'], effective_baseline_m=sar['baseline_m'] / 2,
                              platform_speed_mps=V, tau_s=tau, ati_phase_rad_per_mps_los=4 * math.pi * tau / lam, unambiguous_los_speed_mps=lam / (4 * tau),
                              dpca_condition_baseline_m=2 * V / sar['native_prf_hz'], dpca_mismatch_frac=sar['baseline_m'] / (2 * V / sar['native_prf_hz']) - 1,
                              antenna='full Umbra-07 aperture per channel (the project owner, 12 Nov)',
                              convention='receive phase centre 2 is baseline_m AHEAD of phase centre 1 along the velocity; files ch1.npy, ch2.npy'),
                resolution=dict(slant_range_m=C / (2 * sar['bandwidth_hz']), ground_range_m=rho_g, azimuth_cpi_m=sc['geometry']['az_res_cpi_m']),
                geometry=dict(graze_deg=sc['geometry']['graze_deg'], squint_deg=sc['geometry']['squint_deg'], side=sc['geometry']['side'],
                              scene_to_radar_azimuth_deg=sc['geometry']['azimuth_deg'], slant_range_m=sc['geometry']['slant_range_m'],
                              scene_origin_llh=[sc['scene']['latitude'], sc['scene']['longitude'], 0.0], aimpoint_enu_m=sc['geometry']['aimpoint_enu_m']),
                encoding=dict(files=dict(ch1='ch1.npy', ch2='ch2.npy'), dtype='float16', shape='[frame, row, col, 2] (real, imag)'),
                frames=fr)
    for nm, z in (('ch1', z1), ('ch2', z2)):
        arr = np.empty(z.shape + (2,), np.float16)
        arr[..., 0] = z.real
        arr[..., 1] = z.imag
        np.save(cdir / 'sar' / (nm + '.npy'), arr)
    (cdir / 'sar/sar_meta.json').write_text(json.dumps(meta, indent=1))
    for s, r in zip(ships, getattr(ss, 'last_wakes', []) or []):
        if r is not None:                    # truth only: the ship wave field used here (and by the Unreal water for rendered clips)
            np.savez_compressed(cdir / 'truth' / ('kelvin_%s.npz' % s['id']), **{k: v for k, v in r.items()})
    np.savez_compressed(cdir / 'labels/masks.npz', **{L_['id']: ml[L_['id']]['masks'] for L_ in labels_ships}, xs=xs, ys=ys, frame_t=np.asarray(tc))
    (cdir / 'labels/labels.json').write_text(json.dumps(dict(
        schema='truthtracks_ocean_mesh_labels_v1', clip=sc['clip'], split=split,
        note='footprint = plan-view footprint of the posed Unreal mesh at its TRUE position at the frame time; masks.npz holds the same footprint '
             'as a mask on the image grid. ignore = true: in the data but failed the detectability audit',
        n_frames=len(fr), ships=labels_ships), indent=1))
    with open(cdir / 'labels/tracks.csv', 'w') as f:
        f.write('frame,time_s,target_id,class,east_m,north_m,up_m,velocity_east_mps,velocity_north_mps,velocity_up_mps,heading_deg,length_m,beam_m,ignore\n')
        for L_ in labels_ships:
            for x in L_['frames']:
                f.write('%d,%.6f,%s,ship,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.2f,%.2f,%d\n' % (
                    x['frame'], x['t_s'], L_['id'], *x['centre_enu_m'], *x['velocity_enu_mps'], x['heading_deg'], L_['length_m'], L_['beam_m'], int(L_['ignore'])))
    (cdir / 'truth/truth.json').write_text(json.dumps(dict(schema='truthtracks_ocean_mesh_truth_v1', note='TRUTH ONLY: never read by input code',
                                                           scene_key=sc['scene_key'], nesz_db=sar.get('nesz_db'), dropped_undetectable_small_boats=dropped,
                                                           ships=truth_ships, synthesis=stats), indent=1, default=float))
    ships_out = [{k: v for k, v in s.items() if not k.startswith('_') and k not in ('kt', 'kv', 'kpsi', 'kpos')} for s in ships]
    (cdir / 'truth/ships.json').write_text(json.dumps(dict(schema='truthtracks_ocean_mesh_ships_v1', ships=ships_out), default=float))
    sc['timing'] = dict(tm, total_s=time.perf_counter() - t_all)
    (cdir / 'truth/scenario.json').write_text(json.dumps(sc, indent=1, default=float))
    tm['write_s'] = time.perf_counter() - t0
    size = sum(p.stat().st_size for p in cdir.rglob('*') if p.is_file())
    state = dict(done=True, clip=sc['clip'], split=split, scene_key=sc['scene_key'], n_ships=len(ships), n_ignore=int(sum(l['ignore'] for l in labels_ships)),
                 n_dropped_small=len(dropped), seconds=time.perf_counter() - t_all, timing=tm, bytes=int(size), nesz_db=sar.get('nesz_db'),
                 models=[s['model'] for s in ships], speeds_mps=[s['speed_command_mps'] for s in ships],
                 detect_min_margin_db=[float(np.nanmin(d['margin'])) for d in det], synthesis=stats)
    (cdir / state_name).write_text(json.dumps(state, indent=1, default=float))
    return 'sar done: %d ships %s, ignore %d, dropped %d, %.0f s (synth %.0f [base %.0f, ray %.0f], frames %.0f, labels %.0f)' % (
        len(ships), state['models'], state['n_ignore'], len(dropped), state['seconds'], tm['synth_total_s'], stats.get('base_total_s', 0.0),
        stats.get('ray_s', 0.0), tm['frames_s'], tm['labels_s'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['plan', 'sar', 'ocean'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='pilot')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--ids', default='')
    a = ap.parse_args()
    cfg = dict(CFG)
    import os
    cfg.update(json.loads(os.environ.get('TT_MESH_CFG', '{}')))      # diagnostics: e.g. {"kelvin": false}
    ids = [int(x) for x in a.ids.split(',')] if a.ids else list(range(a.start + a.offset, a.start + a.count, a.stride))
    (Path(a.out) / a.split).mkdir(parents=True, exist_ok=True)
    logf = Path(a.out) / a.split / ('progress_mesh_%s_%d.log' % (a.stage, a.offset))

    def log(m):
        line = '%s %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), m)
        print(line, flush=True)
        with open(logf, 'a') as f:
            f.write(line + '\n')
    if a.stage == 'ocean':
        scenes = {}
        for i in ids:
            sc = RG.scenario(a.split, i, cfg, 0)
            scenes[sc['scene_key']] = sc
        ensure_ocean(list(scenes.values()), log=log)
        return
    for i in ids:
        t0 = time.time()
        try:
            msg = RC.plan_clip(a.out, a.split, i, cfg, log=log) if a.stage == 'plan' else sar_clip(a.out, a.split, i, cfg, log=log)
        except Exception as e:  # noqa: BLE001
            msg = 'FAILED %s\n%s' % (e, traceback.format_exc())
        log('%s %s/c%06d %s (%.0f s)' % (a.stage, a.split, i, msg, time.time() - t0))


if __name__ == '__main__':
    main()
