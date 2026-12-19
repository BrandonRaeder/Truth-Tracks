"""MIT. Open-ocean X-band spotlight SAR for the ocean dataset v1 (tools/ocean_dataset_v1.py).

Run with the radar venv (cupy + cufinufft):
    $TT_WORK_ROOT/Saved/Runs/radar/venv/Scripts/python.exe tools/ocean_sar_v1.py --clip <clip_dir> [--device gpu]

Inputs in the clip directory: scenario.json (written by ocean_dataset_v1: sea state, SAR parameters, pass design) and
ships.json (per ship: model, dimensions, material, pose samples on the simulation clock, from the Unreal run).
Outputs (clip/sar/): collect.cphd (CPHD 1.1, CF8, phase history), image.npy (complex64 focused ground image, north up),
image_db.png, videosar/ (sub-aperture frames + mp4), sar_meta.json (grid, pass, model parameters, stats),
sar_labels.json (per ship: true footprint at COA, Doppler-displaced apparent position, pixel boxes).

Signal model (CPHD FX domain, rfecho.cphd_io convention). For pulse p and sample n
    s[p, n] = sum_k a_k(c) exp(SGN j 2 pi f[p, n] dTOA_p(x_k(t_p))),   x_k(t) = x_k(t_c) + v_k(t_c) (t - t_c)
i.e. every scatterer moves linearly inside a short chunk c (default 0.1 s) of the dwell; positions, velocities and
amplitudes are refreshed per chunk from the wave field (sea) or the replayed ship pose (ships). The sum is a type-1
NUFFT per pulse (cufinufft), the delay is evaluated in float64 by a fused cupy kernel (adapted from rfecho.synth).

Sea clutter (one scatterer per resolution cell, jittered grid):
* geometry: height and water-particle velocity from the same deep-water JONSWAP FFT field as the Unreal spectral ocean
  (tools/ocean_fluid.py, same grid / wind / fetch / direction / seed and simulation clock), sampled on a 2 m grid per
  chunk and interpolated; facet slopes from that grid give the local incidence (tilt modulation);
* sigma0: composite model = Kirchhoff/GO specular term (Cox-Munk slope variance, X-band filtered) + first-order
  small-perturbation Bragg term (g_vv / g_hh, sea-water permittivity) with a curvature spectrum
  B(K) = b0 (u*/c(K))^1.5 (1 + 0.3 cos(phi) + 0.4 cos 2 phi)-spread, b0 calibrated once so that
  VV(35 deg, 10 m/s, upwind) = -11 dB (approximate published X-band level, XMOD-type); plus a breaking term on steep
  crests (sea spikes, pol-independent). Not validated against measured TerraSAR-X / Umbra statistics.
* texture: gamma (K-distribution) texture with shape nu from the Ward & Watts empirical form (grazing, cell area, pol,
  wind aspect), correlated over ~6 m, frozen over the dwell; speckle = complex Gaussian per scatterer and chunk
  (the sea decorrelates within tens of ms at X band, so each chunk is an independent realisation) plus a Gaussian
  sub-resolution velocity spread (Bragg phase speed and unresolved orbital motion) inside each chunk;
* ships remove the clutter under their hull footprint; a turbulent wake behind moving ships lowers sigma0 (x0.35).
Ships: scatterer sets from the hull dimensions (waterline sea-hull dihedral points with an aspect-dependent broadside
flash, deck-edge points, superstructure trihedral / dihedral bright points, mast tops), total median RCS scaled to the
Skolnik empirical ship RCS (52 f_MHz^0.5 D_kt^1.5), x0.1 for GRP/wood hulls; rigid motion (translation + rotation) from
the replayed poses.
Noise: complex Gaussian at the sampled NESZ. Optional far clutter (sidelobes / ambiguities, rfecho.farclutter, 'sea').
"""
from __future__ import annotations
from tt_paths import RADAR_ROOT  # release: configurable roots (tools/tt_paths.py)

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RFECHO = Path(str(RADAR_ROOT))
sys.path.insert(0, str(RFECHO))
sys.path.insert(0, str(ROOT / 'tools'))

from rfecho import cphd_io as cio  # noqa: E402
from rfecho import orbit  # noqa: E402

C = 299_792_458.0
G = 9.81
EPS_SEA_X = complex(55.0, -38.0)   # sea water ~9.6 GHz, 20 C, 35 psu (Klein & Swift / Meissner & Wentz, approx.)
GRP_MODELS = {'Ship_ChrisCraft1969', 'Ship_RowBoat', 'Ship_Yacht', 'Ship_Tartane', 'Ship_Motoryacht', 'Ship_NewPlayerBoat'}


# ------------------------------------------------------------------------------------------------ sigma0 model
def _ustar(u10):
    cd = (0.8 + 0.065 * u10) * 1e-3
    return u10 * np.sqrt(cd)


def _phase_speed(k):
    return np.sqrt(G / k + 7.4e-5 * k)


def _g_coeffs(theta, eps=EPS_SEA_X):
    s2 = np.sin(theta) ** 2
    c = np.cos(theta)
    root = np.sqrt(eps - s2)
    ghh = (eps - 1) / (c + root) ** 2
    gvv = (eps - 1) * (s2 - eps * (1 + s2)) / (eps * c + root) ** 2
    return np.abs(gvv) ** 2, np.abs(ghh) ** 2


def _g_xp(th, pol, xp):
    """|g_pq|^2 on numpy or cupy (complex arithmetic on the device)."""
    s2 = xp.sin(th) ** 2
    c = xp.cos(th)
    eps = EPS_SEA_X
    root = xp.sqrt(eps - s2.astype(xp.complex64))
    if pol.upper() == 'VV':
        g = (eps - 1) * (s2 - eps * (1 + s2)) / (eps * c + root) ** 2
    else:
        g = (eps - 1) / (c + root) ** 2
    return (g.real ** 2 + g.imag ** 2).astype(xp.float32)


def sigma0_sea(theta, u10, phi, pol='VV', lam=0.0312, b0=None, xp=np):
    """Composite sigma0 (linear). theta local incidence [rad], u10 [m/s], phi = radar look azimuth minus wind-from
    direction (0 = looking upwind) [rad]. Works on numpy or cupy arrays."""
    th = xp.clip(theta, 0.0, 1.45)
    k = 2 * np.pi / lam
    u10 = max(float(u10), 0.5)
    # GO specular (Cox-Munk mss, only slopes of waves longer than ~3 lambda: x0.6)
    mss = 0.6 * (0.003 + 5.12e-3 * u10)
    r0 = abs((np.sqrt(EPS_SEA_X) - 1) / (np.sqrt(EPS_SEA_X) + 1)) ** 2
    tan2 = xp.tan(th) ** 2
    spec = r0 / (mss * xp.cos(th) ** 4) * xp.exp(-tan2 / mss)
    # Bragg
    kb = 2 * k * xp.maximum(xp.sin(th), 0.05)
    us = _ustar(u10)
    b = (b0 if b0 is not None else _B0) * (us / _phase_speed(kb)) ** 1.5
    b = xp.minimum(b, 0.02)
    spread = 1 + 0.3 * xp.cos(phi) + 0.4 * xp.cos(2 * phi)
    w = b / (2 * np.pi * kb ** 4) * spread
    g = _g_xp(th, pol, xp)
    bragg = 16 * np.pi * k ** 4 * xp.cos(th) ** 4 * g * w
    return spec + bragg


def _calibrate_b0():
    s = sigma0_sea(np.array([math.radians(35.0)]), 10.0, np.array([0.0]), 'VV', b0=1.0)
    sp = sigma0_sea(np.array([math.radians(35.0)]), 10.0, np.array([0.0]), 'VV', b0=0.0)
    return float((10 ** (-11.0 / 10) - sp[0]) / (s[0] - sp[0]))


_B0 = 1.0
_B0 = _calibrate_b0()


def ward_nu(graze_deg, cell_m2, pol, aspect_rad):
    kpol = 1.39 if pol.upper() == 'VV' else 2.09
    lg = (2 / 3) * math.log10(max(graze_deg, 0.1)) + (5 / 8) * math.log10(max(cell_m2, 1e-3)) - kpol - math.cos(2 * aspect_rad) / 3
    # Ward & Watts was fitted at low grazing; at the spaceborne grazing angles used here sea clutter is much closer to
    # Rayleigh, so the formula's nu is floored (recorded in sar_meta.json)
    return float(np.clip(10 ** lg, 0.5, 30.0)), float(10 ** lg)


# ------------------------------------------------------------------------------------------------ fused kernel
_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        import cupy as cp
        _KERNEL = cp.ElementwiseKernel(
            'float64 px, float64 py, float64 pz, float32 vx, float32 vy, float32 vz, float32 ar, float32 ai, '
            'float64 dt, float64 tx0, float64 tx1, float64 tx2, float64 rx0, float64 rx1, float64 rx2, '
            'float64 r0, float64 sc0, float64 scss, float64 half, float32 sgn',
            'float32 x, complex64 c',
            '''
            const double TWO_PI = 6.283185307179586;
            const double PI = 3.141592653589793;
            double qx = px + (double)vx * dt, qy = py + (double)vy * dt, qz = pz + (double)vz * dt;
            double ax = qx - tx0, ay = qy - tx1, az = qz - tx2;
            double bx = qx - rx0, by = qy - rx1, bz = qz - rx2;
            double rt = sqrt(ax * ax + ay * ay + az * az);
            double rr = sqrt(bx * bx + by * by + bz * bz);
            double d = (rt + rr - r0) * (1.0 / 299792458.0);
            double car = sc0 * d; car -= floor(car);
            double xx = TWO_PI * scss * d; xx -= TWO_PI * floor((xx + PI) / TWO_PI);
            double ph = TWO_PI * car + half * xx; ph -= TWO_PI * floor(ph / TWO_PI + 0.5);
            float sn, cs; sincosf((float)ph, &sn, &cs); sn *= sgn;
            x = (float)xx;
            c = complex<float>(ar * cs - ai * sn, ar * sn + ai * cs);
            ''', 'ocean_fx_moving')
    return _KERNEL


class FXSynth:
    """Per-pulse NUFFT synthesis of moving point sets (positions relative to `origin`, ECEF metres)."""

    def __init__(self, col, origin, eps=1e-5):
        import cupy as cp
        import cufinufft
        self.cp = cp
        pvp = col.pvp
        self.o = np.asarray(origin, np.float64)
        self.tx = np.asarray(pvp['TxPos'], np.float64) - self.o
        self.rx = np.asarray(pvp['RcvPos'], np.float64) - self.o
        srp = np.asarray(pvp['SRPPos'], np.float64) - self.o
        self.r0 = np.linalg.norm(srp - self.tx, axis=1) + np.linalg.norm(srp - self.rx, axis=1)
        self.sc0 = np.asarray(pvp['SC0'], np.float64)
        self.scss = np.asarray(pvp['SCSS'], np.float64)
        t = np.asarray(pvp['TxTime'], np.float64)
        self.t = t - t[0] + 0.5 * self.r0 / C          # time of reflection on the simulation clock
        self.ns = int(col.num_samples)
        self.sgn = int(col.sgn)
        self.plan = cufinufft.Plan(1, (self.ns,), n_trans=1, eps=eps, isign=self.sgn, dtype='complex64')
        self.out = np.zeros((col.num_vectors, self.ns), np.complex64)
        self.contrib = 0
        self.seconds = 0.0

    def add(self, p0, p1, t_c, pts, vel, amp):
        """Accumulate pulses p0:p1 for points pts (M,3 float64 local), vel (M,3), amp (M,) complex (cupy or numpy)."""
        cp = self.cp
        if len(pts) == 0:
            return
        t0 = time.perf_counter()
        px, py, pz = (cp.ascontiguousarray(cp.asarray(pts[:, i], cp.float64)) for i in range(3))
        vx, vy, vz = (cp.ascontiguousarray(cp.asarray(vel[:, i], cp.float32)) for i in range(3))
        a = cp.asarray(amp, cp.complex64)
        ar, ai = cp.ascontiguousarray(a.real), cp.ascontiguousarray(a.imag)
        xb = cp.empty(len(px), cp.float32)
        cb = cp.empty(len(px), cp.complex64)
        k = _kernel()
        half = float(self.ns // 2)
        acc = cp.empty((p1 - p0, self.ns), cp.complex64)
        for i, p in enumerate(range(p0, p1)):
            t, r = self.tx[p], self.rx[p]
            k(px, py, pz, vx, vy, vz, ar, ai, float(self.t[p] - t_c), float(t[0]), float(t[1]), float(t[2]),
              float(r[0]), float(r[1]), float(r[2]), float(self.r0[p]), float(self.sc0[p]), float(self.scss[p]),
              half, np.float32(self.sgn), xb, cb)
            self.plan.setpts(xb)
            acc[i] = self.plan.execute(cb)
        self.out[p0:p1] += acc.get()
        self.contrib += len(px) * (p1 - p0)
        self.seconds += time.perf_counter() - t0


# ------------------------------------------------------------------------------------------------ helpers
def enu_basis(lat, lon):
    e, n, u = cio._enu_basis(lat, lon)
    return np.stack([e, n, u])        # rows: e, n, u (ENU -> ECEF: x @ B)


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def interp_pose(ship, t):
    ts = np.asarray(ship['pose_t'])
    P = np.asarray(ship['pose_pos'])
    Q = np.asarray(ship['pose_quat'])
    t = float(np.clip(t, ts[0], ts[-1]))
    j = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 2))
    f = (t - ts[j]) / max(ts[j + 1] - ts[j], 1e-9)
    pos = P[j] * (1 - f) + P[j + 1] * f
    q0, q1 = Q[j], Q[j + 1] * (1 if Q[j] @ Q[j + 1] >= 0 else -1)
    q = q0 * (1 - f) + q1 * f
    q /= np.linalg.norm(q)
    return pos, quat_to_mat(q)


def pose_rates(ship, t, h=1 / 30):
    p0, R0 = interp_pose(ship, t - h / 2)
    p1, R1 = interp_pose(ship, t + h / 2)
    v = (p1 - p0) / h
    W = (R1 @ R0.T - R0 @ R1.T) / (2 * h)       # skew(omega)
    w = np.array([W[2, 1], W[0, 2], W[1, 0]])
    return v, w


def ship_rcs_m2(fc_hz, length, beam, draft, model):
    disp_kt = 0.6 * length * beam * max(draft, 0.3) * 1.025 / 1000.0
    s = 52.0 * math.sqrt(fc_hz / 1e6) * disp_kt ** 1.5
    if model in GRP_MODELS:
        s *= 0.1
    return float(max(s, 0.5)), disp_kt


def ship_scatterers(ship, fc_hz, rng):
    """Body-frame (FLU: +X fwd, +Y port, +Z up, z=0 still water) scatterers: pos (K,3), rcs share (K,), kind (K,)
    0 waterline dihedral, 1 deck edge, 2 superstructure trihedral, 3 mast top; normal_yaw (K,) for the hull-side lobe."""
    L, B = ship['length_m'], ship['beam_m']
    zmax = max(ship.get('height_m', 0.25 * L), 1.0)
    fb = float(np.clip(0.08 * L, 0.6, 14.0))                    # freeboard prior
    fb = min(fb, 0.6 * zmax)
    rcs, disp = ship_rcs_m2(fc_hz, L, B, ship.get('draft_m', 0.06 * L), ship['model'])
    xs, kinds, shares, nyaw = [], [], [], []
    step = max(0.25, L / 600)
    # waterline outline: parallel mid-body, fine bow, round stern
    n = int(L / step)
    xx = np.linspace(-L / 2, L / 2, n)
    def halfw(x):
        u = (x + L / 2) / L                                       # 0 stern .. 1 bow
        w = np.where(u > 0.7, np.sqrt(np.clip(1 - ((u - 0.7) / 0.3) ** 2, 0, 1)), 1.0)
        w = np.where(u < 0.08, 0.7 + 0.3 * u / 0.08, w)
        return 0.5 * B * w
    hw = halfw(xx)
    dw = np.gradient(hw, xx)
    for side in (1, -1):
        yaw = np.arctan2(side * 1.0, -side * dw) * 0 + np.arctan2(side, -dw * side)   # outward normal direction (body)
        pts = np.stack([xx, side * hw, np.zeros_like(xx)], 1)
        xs.append(pts); kinds.append(np.zeros(n, int)); nyaw.append(np.arctan2(side * np.ones(n), -side * dw * side))
        shares.append(np.full(n, 0.30 / (2 * n)))
        pts = np.stack([xx, side * hw * 0.98, np.full(n, fb)], 1)
        xs.append(pts[::2]); kinds.append(np.ones(len(pts[::2]), int)); nyaw.append(nyaw[-1][::2])
        shares.append(np.full(len(pts[::2]), 0.15 / n))
    # superstructure bright points
    nt = int(np.clip(L / 4, 4, 80))
    x = rng.uniform(-0.42 * L, 0.30 * L, nt)
    y = rng.uniform(-0.35 * B, 0.35 * B, nt)
    z = rng.uniform(fb, max(fb + 0.5, zmax * 0.9), nt)
    w = rng.lognormal(0.0, 1.0, nt)
    xs.append(np.stack([x, y, z], 1)); kinds.append(np.full(nt, 2)); nyaw.append(rng.uniform(-np.pi, np.pi, nt))
    shares.append(0.47 * w / w.sum())
    nm = 1 if L < 40 else 2
    xm = rng.uniform(-0.2 * L, 0.1 * L, nm)
    xs.append(np.stack([xm, np.zeros(nm), np.full(nm, zmax)], 1)); kinds.append(np.full(nm, 3)); nyaw.append(np.zeros(nm))
    shares.append(np.full(nm, 0.08 / nm))
    pos = np.concatenate(xs)
    share = np.concatenate(shares)
    share = share / share.sum()
    return dict(pos=pos, rcs=share * rcs, kind=np.concatenate(kinds), yaw=np.concatenate(nyaw),
                phase=rng.uniform(0, 2 * np.pi, len(pos)), total_rcs_m2=rcs, displacement_kt=disp, freeboard_m=fb)


def ship_amplitudes(sc, R, los_enu):
    """Aspect-dependent amplitudes for one chunk. los_enu: unit vector target -> radar (ENU)."""
    los_b = R.T @ los_enu                                     # in body frame
    horiz = math.atan2(los_b[1], los_b[0])
    elev = math.asin(np.clip(los_b[2], -1, 1))
    k = sc['kind']
    d = np.angle(np.exp(1j * (horiz - sc['yaw'])))
    gain = np.ones(len(k))
    side = (k == 0) | (k == 1)
    # hull side: broadside flash (narrow, specular dihedral) on top of a diffuse floor; hidden from the far side
    flash = np.exp(-(d / math.radians(3.0)) ** 2) * 25.0 + 0.6 * np.cos(np.clip(d, -np.pi / 2, np.pi / 2)) ** 2
    gain[side] = np.where(np.abs(d[side]) < np.pi / 2, flash[side], 0.02)
    tri = k == 2
    gain[tri] = 0.4 + 0.6 * np.cos(np.clip(d[tri] / 1.5, -np.pi / 2, np.pi / 2)) ** 2
    gain *= max(math.cos(elev - math.radians(40)), 0.2) / 0.9
    return np.sqrt(sc['rcs'] * gain) * np.exp(1j * sc['phase'])


# ------------------------------------------------------------------------------------------------ main
def run(clip: Path, device='gpu', far=False, max_points=12_000_000, chunk_s=0.1, videosar_frames=True, keep_raw=False,
        mbp_speeds=(5.0, 8.0, 12.5, 20.0), mbp_headings=None, mbp_offsets=(0.0, 22.5, 45.0, 67.5)):
    if mbp_headings is None:   # one set of 4 headings 90 deg apart per speed, sets offset so all headings differ
        mbp_headings = tuple(tuple((o + k * 90.0) % 360.0 for k in range(4)) for o in mbp_offsets)
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates as cmap
    from ocean_fluid import OceanFluid
    from rfecho import videosar as vs

    t_all = time.perf_counter()
    sc = json.loads((clip / 'scenario.json').read_text())
    ships = json.loads((clip / 'ships.json').read_text())['ships']
    sar = sc['sar']
    sea = sc['sea']
    out = clip / 'sar'
    out.mkdir(exist_ok=True)
    CLIPH = int(hashlib.sha256(sc['clip'].encode()).hexdigest()[:8], 16)   # v2: per-clip streams (v1 reused one per seed)
    rng = np.random.default_rng([sc['seed'], CLIPH, 17])
    lat0, lon0 = sc['scene']['latitude'], sc['scene']['longitude']
    origin = cio.llh_to_ecef(lat0, lon0, 0.0)
    B = enu_basis(lat0, lon0)
    aim = np.asarray(sc['geometry']['aimpoint_enu_m'], float)
    target_llh = tuple(sc['geometry']['aimpoint_llh'])
    ps = orbit.design_pass(target_llh, sc['geometry']['graze_deg'], sc['geometry']['squint_deg'],
                           sc['geometry']['side'], sc['geometry']['node'], sc['geometry']['alt_km'],
                           epoch=sc['geometry']['epoch_coa_utc'])
    half = sar['scene_half_m']
    graze = math.radians(sc['geometry']['graze_deg'])
    import inspect
    _new_api = 'fx_osr' in inspect.signature(orbit.build_collect).parameters
    # receive window over the scene diagonal; the old API gets the 1.25 FX oversampling margin here
    window = 2 * (2 * half * math.sqrt(2)) * math.cos(graze) / C * (1.05 if _new_api else 1.25) + 0.4e-6
    col, info = orbit.build_collect(ps, duration_s=sc['duration_s'], prf=sar['prf_hz'], fc_hz=sar['fc_hz'],
                                    bandwidth_hz=sar['bandwidth_hz'], window_s=window, image_half_m=half,
                                    name='TRUTHTRACKS-OCEAN-V1')
    import inspect
    if 'fx_osr' not in inspect.signature(orbit.build_collect).parameters:
        # older build_collect: FX oversampling 1.25 by narrowing the valid TOA span, TOA fixed over the collect
        for a_, b_ in (('TOA1', 'TOA2'), ('TOAE1', 'TOAE2')):
            if a_ in col.pvp:
                col.pvp[a_] = np.full(col.num_vectors, -0.4 * window)
                col.pvp[b_] = np.full(col.num_vectors, 0.4 * window)
        col.xml = cio._sync_xml(col, ref_index=col.num_vectors // 2)
        import xml.etree.ElementTree as ET
        _root = ET.fromstring(col.xml)
        ET.register_namespace('', cio._ns(_root))
        for path_ in ('Channel/Parameters/TOAFixed', 'Channel/TOAFixedCPHD'):
            cio._set(_root, path_, 'true')
        col.xml = ET.tostring(_root, encoding='unicode')
    n_p, ns = col.num_vectors, col.num_samples
    try:   # -TTRadarGeometry input for the shape-labels pass (tools/shape_labels_v1.py), scene ENU, simulation clock
        orbit.write_radar_geometry(col, (lat0, lon0, 0.0), str(clip / 'radar_geometry.json'), sim_t0=0.0)
    except Exception as e:  # noqa: BLE001
        print('radar_geometry.json failed:', e)
    srp = col.srp
    lam = C / sar['fc_hz']
    # resolution and scatterer spacing
    rho_r = C / (2 * sar['bandwidth_hz'])
    rho_g = rho_r / math.cos(graze)
    rho_a = info['az_res_m']
    cell = rho_g * rho_a
    spacing = math.sqrt(cell)
    M = int((2 * half / spacing) ** 2)
    if M > max_points:
        spacing = 2 * half / math.sqrt(max_points)
        M = int((2 * half / spacing) ** 2)
    pts_per_cell = cell / spacing ** 2
    nx = int(round(2 * half / spacing))
    gx = (np.arange(nx) + 0.5) * spacing - half
    E, N = np.meshgrid(gx, gx)
    E = E.ravel() + aim[0] + rng.uniform(-0.5, 0.5, E.size) * spacing
    N = N.ravel() + aim[1] + rng.uniform(-0.5, 0.5, N.size) * spacing
    M = E.size
    # texture (gamma) correlated over ~6 m
    pol = sar['pol']
    look_az = math.radians(sc['geometry']['azimuth_deg'])                 # scene -> radar (from north)
    radar_look_from = (look_az + math.pi) % (2 * math.pi)                  # direction the radar looks toward
    wind_from = math.radians(sea['wind_from_deg'])
    phi_wind = (look_az - wind_from)                                        # 0: radar is upwind of the scene
    nu, nu_raw = ward_nu(sc['geometry']['graze_deg'], cell, pol, phi_wind)
    from scipy.ndimage import gaussian_filter
    tg = max(int(2 * half / 3.0), 8)
    gfield = gaussian_filter(rng.standard_normal((tg, tg)), 2.0)
    gfield = (gfield - gfield.mean()) / gfield.std()
    from scipy.stats import gamma as gamma_dist, norm
    tex_grid = gamma_dist.ppf(norm.cdf(gfield), nu, scale=1 / nu).astype(np.float32)
    ti = ((N - aim[1] + half) / (2 * half) * (tg - 1)).clip(0, tg - 1)
    tj = ((E - aim[0] + half) / (2 * half) * (tg - 1)).clip(0, tg - 1)
    from scipy.ndimage import map_coordinates
    tex = map_coordinates(tex_grid, [ti, tj], order=1).astype(np.float32)
    # wave field sampler (same field as the Unreal spectral ocean)
    fl = OceanFluid(grid=int(sea['ocean_grid']), wind_u10_mps=float(sea['wind_u10_mps']), fetch_m=float(sea['fetch_m']),
                    wind_from_deg=float(sea['wind_from_deg']), seed=int(sea['ocean_seed']), depths=np.array([0.0, -0.5]))
    wg = 2.0
    nwg = int(2 * (half + 20) / wg) + 1
    wx = aim[0] - half - 20 + np.arange(nwg) * wg
    wy = aim[1] - half - 20 + np.arange(nwg) * wg
    WX, WY = np.meshgrid(wx, wy)
    wpts = np.stack([WX.ravel(), WY.ravel(), np.zeros(WX.size)], 1)
    fi = cp.asarray((N - wy[0]) / wg, cp.float32)
    fj = cp.asarray((E - wx[0]) / wg, cp.float32)
    Eg, Ng = cp.asarray(E), cp.asarray(N)
    tex_g = cp.asarray(tex)
    synth = FXSynth(col, srp)
    # scatterer static ENU -> local ECEF frame helper
    Bg = cp.asarray(B)
    o_loc = cp.asarray(origin - srp)
    sigma_v = 0.12 + 0.025 * float(sea['wind_u10_mps'])                    # sub-resolution LOS velocity spread [m/s]
    u10 = float(sea['wind_u10_mps'])
    # ships
    ship_sc = []
    for s in ships:
        srng = np.random.default_rng([sc['seed'], CLIPH, int(hashlib.sha256(s['id'].encode()).hexdigest()[:8], 16)])
        ship_sc.append(ship_scatterers(s, sar['fc_hz'], srng))
    chunk = max(1, int(round(chunk_s * sar['prf_hz'])))
    n_chunks = (n_p + chunk - 1) // chunk
    t_rel_coa = np.asarray(col.pvp['TxTime']) - col.pvp['TxTime'][n_p // 2]
    stats = dict(spikes=0, chunks=n_chunks)
    clutter_power = 0.0
    tw = 0.0
    for c in range(n_chunks):
        p0, p1 = c * chunk, min(n_p, (c + 1) * chunk)
        pm = (p0 + p1) // 2
        t_c = float(synth.t[pm])
        # radar position (ENU) at chunk centre
        arp = 0.5 * (col.pvp['TxPos'][pm] + col.pvp['RcvPos'][pm])
        arp_enu = (arp - origin) @ B.T
        t1 = time.perf_counter()
        fl.advance(max(t_c, 0.0))
        # v2: the 1 km wave grid (~521^2 points) exceeds the sampler's 200 000 points per call: sample in chunks
        w = np.concatenate([fl.sample(wpts[i:i + 150000]) for i in range(0, len(wpts), 150000)])
        tw += time.perf_counter() - t1
        Hh = w[:, 0].reshape(nwg, nwg)
        sy, sx = np.gradient(Hh, wg)
        fields = cp.asarray(np.stack([Hh, sx, sy, w[:, 2].reshape(nwg, nwg), w[:, 3].reshape(nwg, nwg),
                                      w[:, 4].reshape(nwg, nwg)]).astype(np.float32))
        z, ssx, ssy, ve, vn, vu = (cmap(fields[i], cp.stack([fi, fj]), order=1) for i in range(6))
        # LOS per point (ENU) and local incidence
        lx = float(arp_enu[0]) - Eg
        ly = float(arp_enu[1]) - Ng
        lz = float(arp_enu[2]) - z
        ln = cp.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / ln, ly / ln, lz / ln
        nn = cp.sqrt(ssx * ssx + ssy * ssy + 1)
        cosl = (-ssx * lx - ssy * ly + lz) / nn
        theta = cp.arccos(cp.clip(cosl, -1, 1))
        s0 = sigma0_sea(theta, u10, cp.full(theta.shape, phi_wind, cp.float32), pol, lam, xp=cp)
        s0 = cp.where(cosl > 0.02, s0, 0.0)                                 # facets facing away: shadowed
        slope = cp.sqrt(ssx * ssx + ssy * ssy)
        spike = slope > (0.33 - 0.004 * u10)                                 # steep crests -> breaking sea spikes
        s0 = s0 + spike * (0.2 + 0.01 * u10)
        stats['spikes'] += int(spike.sum())
        s0 = s0 * tex_g
        # ships: hull footprint removes clutter, turbulent wake darkens
        sh_pts, sh_vel, sh_amp = [], [], []
        for s, scs in zip(ships, ship_sc):
            pos, R = interp_pose(s, t_c)
            v, wv = pose_rates(s, t_c)
            hx, hy = R[0, 0], R[1, 0]
            hn = math.hypot(hx, hy) or 1.0
            hx, hy = hx / hn, hy / hn
            de, dn = Eg - pos[0], Ng - pos[1]
            ax = de * hx + dn * hy
            ay = -de * hy + dn * hx
            inside = (cp.abs(ax) < s['length_m'] / 2) & (cp.abs(ay) < s['beam_m'] / 2)
            s0 = cp.where(inside, 0.0, s0)
            spd = math.hypot(v[0], v[1])
            if s.get('wake', True) and spd > 1.5:
                # turbulent (dark) centreline wake behind the stern: <= 10 L (<= 1.5 km) long, ~3 deg half-angle
                # spreading from 0.6 B, sigma0 x 0.35 at the stern recovering linearly to x 1 at the far end
                wl = min(10.0 * s['length_m'], 1500.0) * min(1.0, spd / 5.0)
                d = -ax - s['length_m'] / 2
                wake = (d > 0) & (d < wl) & (cp.abs(ay) < 0.6 * s['beam_m'] + 0.05 * d)
                s0 = cp.where(wake, s0 * (0.35 + 0.65 * cp.clip(d / max(wl, 1.0), 0, 1)), s0)
            body = scs['pos']
            wp = pos[None, :] + body @ R.T
            wv_pts = v[None, :] + np.cross(wv[None, :], body @ R.T)
            los = arp_enu - pos
            los /= np.linalg.norm(los)
            a = ship_amplitudes(scs, R, los)
            sh_pts.append(wp); sh_vel.append(wv_pts); sh_amp.append(a)
        amp = cp.sqrt(s0 * (spacing * spacing)) * (cp.random.standard_normal(M, cp.float32) +
                                                     1j * cp.random.standard_normal(M, cp.float32)) / math.sqrt(2)
        clutter_power += float((cp.abs(amp) ** 2).sum()) * (p1 - p0)
        # velocities: wave orbital + sub-resolution spread along LOS
        dv = cp.random.standard_normal(M, cp.float32) * sigma_v
        ve2, vn2, vu2 = ve + dv * lx, vn + dv * ly, vu + dv * lz
        enu = cp.stack([Eg, Ng, z.astype(cp.float64)], 1)
        loc = o_loc[None, :] + enu @ Bg
        vel = cp.stack([ve2, vn2, vu2], 1).astype(cp.float64) @ Bg
        if sh_pts:   # ships join the clutter arrays: one NUFFT per pulse
            P = np.concatenate(sh_pts)
            V = np.concatenate(sh_vel)
            A = np.concatenate(sh_amp)
            loc = cp.concatenate([loc, cp.asarray((origin - srp)[None, :] + P @ B)])
            vel = cp.concatenate([vel, cp.asarray(V @ B)])
            amp = cp.concatenate([amp.astype(cp.complex64), cp.asarray(A.astype(np.complex64))])
        synth.add(p0, p1, t_c, loc, vel, amp)
        if c % 10 == 0:
            print(f'  chunk {c + 1}/{n_chunks}  t={t_c:.2f}s  {time.perf_counter() - t_all:.1f}s', flush=True)
    fl.close()
    sig = synth.out
    # far clutter (sidelobes / ambiguities, open sea)
    far_info = None
    if far:
        try:
            from rfecho import farclutter as fcl
            tf = time.perf_counter()
            fc_ = fcl.make_far_clutter(col, native_prf=sar['native_prf_hz'], exclude_half_m=half, landcover='sea',
                                       pol=pol, seed=sc['seed'], bright=False, progress=False, max_points=1_500_000)
            sf, st = fcl.synth_far(col, fc_, device=device, progress=False)
            sig += sf.astype(np.complex64)
            far_info = dict(points=len(fc_), seconds=time.perf_counter() - tf)
        except Exception as e:  # noqa: BLE001
            far_info = dict(error=str(e)[:400])
    # thermal noise at NESZ
    nesz = 10 ** (sar['nesz_db'] / 10)
    sigma2 = nesz * rho_g * rho_a * n_p * ns / (n_p * ns) * 1.0
    # image of a cell: |a|^2 (N Ns)^2 ; noise: sigma^2 N Ns  ->  sigma^2 = NESZ * cell * N * Ns
    sigma2 = nesz * cell * n_p * ns
    nrng = np.random.default_rng([sc['seed'], CLIPH, 99])
    for p0 in range(0, n_p, 512):
        p1 = min(n_p, p0 + 512)
        sig[p0:p1] += (np.sqrt(sigma2 / 2) * (nrng.standard_normal((p1 - p0, ns)) +
                                             1j * nrng.standard_normal((p1 - p0, ns)))).astype(np.complex64)
    ts = time.perf_counter()
    # compact metadata always kept: header-only CPHD (XML + PVP + support, no signal) and the PVP table as npz
    cio.write_cphd(out / 'collect_header.cphd', col, None, tropo='zero')
    np.savez_compressed(out / 'pvp.npz', **{k: np.asarray(v) for k, v in col.pvp.items()})
    if keep_raw:
        cio.write_cphd(out / 'collect.cphd', col, sig, tropo='zero')
    t_write = time.perf_counter() - ts
    # ---------------- focus: full-aperture backprojection on a north-up ENU ground grid (z = 0)
    tb = time.perf_counter()
    geo_ = vs.Geometry.from_collect(col)
    pix = sar['pixel_m']
    nimg = int(round(2 * half / pix))
    xs = aim[0] + (np.arange(nimg) - (nimg - 1) / 2) * pix
    ys = aim[1] - (np.arange(nimg) - (nimg - 1) / 2) * pix
    X, Y = np.meshgrid(xs, ys)
    enu = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    grid = (origin - geo_.origin)[None, :] + enu @ B
    gridg = cp.asarray(grid, cp.float32)
    img = cp.zeros(len(grid), cp.complex64)
    for p0 in range(0, n_p, 256):
        p1 = min(n_p, p0 + 256)
        prof, Lr = vs.range_compress(sig, geo_, p0, p1, 4, xp=cp)
        vs.backproject(prof, Lr, geo_, p0, p1, gridg, out=img, xp=cp)
    img = img.get().reshape(nimg, nimg)
    # calibrate to sigma0: |I|^2 / (N Ns)^2 / cell * window loss
    norm_ = 1.0 / (n_p * ns)
    img *= norm_
    # v2: complex32 (float16 re / im planes, ~sigma0 amplitude units) halves the 1 km image (576 -> 288 MB at 636 MHz)
    if STORE['image'] == 'complex':
        np.save(out / 'image.npy', np.ascontiguousarray(img.astype(np.complex64)))   # v2: uncompressed, mmap-able
    else:   # size preset: float16 dB magnitude only (complex kept for the complex subset)
        np.save(out / 'image_db.npy', np.ascontiguousarray((10 * np.log10(np.abs(img) ** 2 / cell + 1e-12)).astype(np.float16)))
    db = 10 * np.log10(np.abs(img) ** 2 / cell + 1e-12)
    ref = float(np.percentile(db, 99.5))
    from PIL import Image
    Image.fromarray(np.clip((db - (ref - 40)) / 40 * 255, 0, 255).astype(np.uint8)).save(out / 'image_db.jpg', quality=90)
    t_bp = time.perf_counter() - tb
    # ---------------- VideoSAR: static stack + moving-target BP (mBP) hypothesis bank + change product
    vinfo = None
    if videosar_frames:
        vinfo = frame_products(out, col, sig, geo_, sc, aim, origin, B, pix, half, cell, norm_, mbp_speeds, mbp_headings)
    rdinfo = range_doppler(out, sig, geo_, block_s=0.1)
    # ---------------- labels: true footprint at COA and Doppler-displaced apparent position
    t_coa = float(synth.t[n_p // 2])
    arp = 0.5 * (col.pvp['TxPos'][n_p // 2] + col.pvp['RcvPos'][n_p // 2])
    vel_s = col.pvp['TxVel'][n_p // 2]
    labs = []
    for s in ships:
        pos, R = interp_pose(s, t_coa)
        v, _ = pose_rates(s, t_coa)
        X0 = origin + pos @ B
        los = (X0 - arp) / np.linalg.norm(X0 - arp)
        v_ecef = v @ B
        vr = float(v_ecef @ los)                                             # target radial velocity (+ away)
        # stationary point with the same range and range rate at COA: solve on the ground plane
        rr0 = np.linalg.norm(X0 - arp)
        rd0 = float((-vel_s) @ los) + vr
        q = pos[:2].copy()
        for _ in range(20):
            def f(qq):
                Xq = origin + np.array([qq[0], qq[1], 0.0]) @ B
                d = Xq - arp
                r = np.linalg.norm(d)
                return np.array([r - rr0, (-vel_s) @ (d / r) - rd0])
            F = f(q)
            J = np.zeros((2, 2))
            for i in range(2):
                dq = np.zeros(2); dq[i] = 0.5
                J[:, i] = (f(q + dq) - F) / 0.5
            step_ = np.linalg.solve(J, -F)
            q = q + step_
            if np.abs(step_).max() < 1e-4:
                break
        corners = np.array([[sx_ * s['length_m'] / 2, sy_ * s['beam_m'] / 2, 0] for sx_, sy_ in
                            ((1, 1), (1, -1), (-1, -1), (-1, 1))]) @ R.T + pos

        def to_px(e, n_):
            return [(e - xs[0]) / pix, (ys[0] - n_) / pix]
        cp_ = np.array([to_px(e, n_) for e, n_, _ in corners])
        shift = q - pos[:2]
        app = cp_ + np.array([shift[0] / pix, -shift[1] / pix])
        inside = bool((cp_[:, 0] >= 0).all() and (cp_[:, 0] < nimg).all() and (cp_[:, 1] >= 0).all() and (cp_[:, 1] < nimg).all())
        labs.append(dict(id=s['id'], model=s['model'], t_coa_s=t_coa, position_enu_m=pos.tolist(),
                         heading_deg=float(math.degrees(math.atan2(R[0, 0], R[1, 0])) % 360),
                         speed_mps=float(math.hypot(v[0], v[1])), radial_velocity_mps=vr,
                         footprint_enu_m=corners[:, :2].tolist(), footprint_px=cp_.tolist(),
                         box_px=[float(cp_[:, 0].min()), float(cp_[:, 1].min()), float(cp_[:, 0].max()), float(cp_[:, 1].max())],
                         apparent_position_enu_m=[float(q[0]), float(q[1])], azimuth_shift_m=float(np.linalg.norm(shift)),
                         apparent_footprint_px=app.tolist(),
                         apparent_box_px=[float(app[:, 0].min()), float(app[:, 1].min()), float(app[:, 0].max()), float(app[:, 1].max())],
                         in_image=inside, rcs_model=dict(total_rcs_m2=ship_sc[ships.index(s)]['total_rcs_m2'],
                                                         displacement_kt_est=ship_sc[ships.index(s)]['displacement_kt'],
                                                         freeboard_m=ship_sc[ships.index(s)]['freeboard_m'],
                                                         scatterers=int(len(ship_sc[ships.index(s)]['pos'])),
                                                         material='grp_wood' if s['model'] in GRP_MODELS else 'steel',
                                                         model='skolnik_median_rcs_distributed_v1')))
    (out / 'sar_labels.json').write_text(json.dumps(dict(schema='truthtracks_ocean_sar_labels_v1', image_px=[nimg, nimg],
                                                         pixel_m=pix, ships=labs), indent=1))
    meta = dict(schema='truthtracks_ocean_sar_v1', generator='tools/ocean_sar_v1.py',
                cphd=dict(file='collect.cphd' if keep_raw else None, raw_kept=bool(keep_raw),
                          bytes=(out / 'collect.cphd').stat().st_size if keep_raw else 0,
                          header_file='collect_header.cphd', pvp_file='pvp.npz', pulses=n_p, samples=ns,
                          prf_hz=sar['prf_hz'], native_prf_hz=sar['native_prf_hz'], window_s=window,
                          note='effective (presummed) PRF; the native PRF is recorded for ambiguity modelling. The raw '
                               'phase history is dropped unless --keep-raw; collect_header.cphd keeps the full XML, '
                               'every PVP (Tx/Rcv time, position, velocity, antenna ACX/ACY, SRP, SC0/SCSS) and the '
                               'antenna support arrays'),
                range_doppler=rdinfo,
                pass_info={k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in info.items()},
                image=dict(file='image.npy' if STORE['image'] == 'complex' else 'image_db.npy', encoding='complex64 [rows, cols], uncompressed .npy (np.load mmap_mode=r)' if STORE['image'] == 'complex' else 'float16 dB 10 log10(|pixel|^2 / cell) [rows, cols]', db_preview='image_db.jpg', pixel_m=pix, shape=[nimg, nimg],
                           frame='north-up ENU ground plane z=0 (scene frame), row 0 = north',
                           x_east_m=[float(xs[0]), float(xs[-1])], y_north_m=[float(ys[0]), float(ys[-1])],
                           calibration='|pixel|^2 / (rho_ground_range * rho_azimuth) ~ sigma0 (approx.)'),
                resolution=dict(slant_range_m=rho_r, ground_range_m=rho_g, azimuth_m=rho_a),
                clutter=dict(model='composite_go_bragg_v1', b0=_B0, scatterers=M, spacing_m=spacing,
                             scatterers_per_resolution_cell=pts_per_cell, ward_nu=nu, ward_nu_raw=nu_raw,
                             sigma_v_mps=sigma_v, chunk_s=chunk_s, wave_grid_m=wg, spikes=stats['spikes'],
                             mean_sigma0_db=float(10 * np.log10(clutter_power / n_p / (M * spacing ** 2) + 1e-30))),
                nesz_db=sar['nesz_db'], pol=pol, far_clutter=far_info, videosar=vinfo,
                timing=dict(total_s=time.perf_counter() - t_all, synth_s=synth.seconds, wave_sampling_s=tw,
                            contributions=synth.contrib, contributions_per_s=synth.contrib / max(synth.seconds, 1e-9),
                            write_s=t_write, backprojection_s=t_bp))
    (out / 'sar_meta.json').write_text(json.dumps(meta, indent=1, default=float))
    print(json.dumps(meta['timing'], indent=1))
    return meta


# ------------------------------------------------------------------------------------------------ frame products
DB_RANGE = 50.0   # display range of static.mp4
# v2 storage options (set from the CLI; ocean_dataset_v2 size presets)
STORE = dict(mbp='float16', change='all', complex=True, image='complex')
MBP_U8_OFFSET_DB, MBP_U8_STEP_DB = -40.0, 0.25     # uint8 mBP: dB = offset + q * step (-40 .. +23.75 dB)
FRAME_PIXEL_M = 0.75   # frame-stack grid (17 channels: zero velocity + 16 mBP hypotheses), coarser than the formed image


def _quat_from_axes(acx, acy):
    """Antenna frame (ACX, ACY, ACZ = ACX x ACY) in ECEF -> quaternion wxyz (antenna -> ECEF)."""
    from scipy.spatial.transform import Rotation
    x = np.asarray(acx, float) / np.linalg.norm(acx)
    y = np.asarray(acy, float) - x * (x @ np.asarray(acy, float))
    y /= np.linalg.norm(y)
    q = Rotation.from_matrix(np.column_stack([x, y, np.cross(x, y)])).as_quat()
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


def frame_products(out, col, sig, geo_, sc, aim, origin, B, pix, half, cell, norm_, mbp_speeds, mbp_headings,
                   cpi_s=1.0, step_s=0.5):
    """One pass over the pulses (rfecho.videosar.videosar_multi, sub-aperture caching) forms, on one north-up ENU
    grid, the zero-velocity frame stack and the mBP bank (pixels follow a constant ground velocity, heading relative
    to the radar look direction; a target moving like the hypothesis focuses at its COA position), then a change
    product = static frame - temporal median background (dB). Stacks are uint8 dB (frames x rows x cols), one npz per
    channel so channels can be dropped; frames.json holds the per-frame geometry and the hypotheses."""
    from rfecho import videosar as vs
    t0 = time.perf_counter()
    fdir = out / 'frames'
    fdir.mkdir(exist_ok=True)
    vp = max(2 * pix, FRAME_PIXEL_M)
    nv = int(round(2 * half / vp))
    xs2 = aim[0] + (np.arange(nv) - (nv - 1) / 2) * vp
    ys2 = aim[1] - (np.arange(nv) - (nv - 1) / 2) * vp
    X2, Y2 = np.meshgrid(xs2, ys2)
    g2 = (origin - geo_.origin)[None, :] + np.stack([X2.ravel(), Y2.ravel(), np.zeros(X2.size)], 1) @ B
    plan = vs.plan_frames(geo_, cpi_s=cpi_s, step_s=step_s)
    n_p = col.num_vectors
    t_rel = geo_.t - geo_.t[n_p // 2]
    look_dir = math.radians((sc['geometry']['azimuth_deg'] + 180.0) % 360.0)
    hyps = [dict(channel=0, name='static', speed_mps=0.0, heading_rel_look_deg=None, heading_enu_deg=None)]
    targets = [('static', g2, None)]
    for v, group in zip(mbp_speeds, mbp_headings):
        for h in group:
            hd = (math.degrees(look_dir) + h) % 360.0
            ve = np.array([v * math.sin(math.radians(hd)), v * math.cos(math.radians(hd)), 0.0]) @ B
            xf = np.zeros((n_p, 12), np.float32)
            xf[:, 0] = xf[:, 4] = xf[:, 8] = 1.0
            xf[:, 9:12] = (t_rel[:, None] * ve[None, :]).astype(np.float32)
            name = 'mbp_%02d_v%04.1f_h%05.1f' % (len(hyps), v, h)
            hyps.append(dict(channel=len(hyps), name=name, speed_mps=float(v), heading_rel_look_deg=float(h), heading_enu_deg=float(hd)))
            targets.append((name, g2, xf))
    stacks = {n: [] for n, _, _ in targets}
    times = []
    cplx = []   # v2: complex zero-velocity frames (coherent change)

    def on_frame(name, k, tcen, im):
        z = im.reshape(nv, nv) * (norm_ * plan.n_blocks / math.sqrt(cell))
        d = 20 * np.log10(np.abs(z) + 1e-12)
        stacks[name].append(d.astype(np.float32))
        if name == 'static':
            times.append(tcen)
            cplx.append(z.astype(np.complex64))

    vs.videosar_multi(sig, geo_, plan, targets, on_frame, upsample=4, device='gpu', progress=False)
    st = np.stack(stacks['static'])
    ref = float(np.percentile(st, 99.5))

    def q8(a, lo, rng=DB_RANGE):
        return np.clip((a - lo) / rng * 255, 0, 255).astype(np.uint8)
    files = {}
    for n, arr in stacks.items():   # float16 log-magnitude (dB, ~sigma0-calibrated), one loadable file per channel
        a_ = np.stack(arr)
        if n != 'static' and STORE['mbp'] == 'uint8':   # size preset: 0.25 dB steps (static stays float16)
            a_ = np.clip(np.round((a_ - MBP_U8_OFFSET_DB) / MBP_U8_STEP_DB), 0, 255).astype(np.uint8)
        else:
            a_ = a_.astype(np.float16)
        np.save(fdir / (n + '.npy'), np.ascontiguousarray(a_))   # v2: uncompressed [frame, row, col]
        files[n] = n + '.npy'
    bg = np.median(st, axis=0)
    np.save(fdir / 'change_median.npy', np.ascontiguousarray((st - bg[None]).astype(np.float16)))
    np.save(fdir / 'background_db.npy', bg.astype(np.float16))
    files['change'] = 'change_median.npy'
    files['background_db'] = 'background_db.npy'
    # v2 change products (tools/change_products_v2.py): neighbour-frame log-magnitude change of the zero-velocity stack at
    # stride 1 (0.5 s, CPIs overlap 50 %) and stride 2 (1 s, independent CPIs), and coherent change of the complex frames
    import change_products_v2 as CP
    ch = CP.neighbour_change(st, strides=(1, 2), median=False)
    zc = np.stack(cplx)
    coh = CP.coherence_stack(zc, lags=(1, 2), w=5)
    ch.update({'coherent_change_l%d' % k: 1.0 - coh['coh_l%d' % k] for k in (1, 2)})
    ch.update(coh)
    if STORE['change'] == 'coherence':   # size preset: log-magnitude change derives exactly from static.npy (loader)
        ch = {k: v for k, v in ch.items() if k.startswith('coh_l')}
    for name, arr in ch.items():   # one uncompressed float16 .npy per channel [frame, row, col]
        np.save(fdir / ('change_%s.npy' % name), np.ascontiguousarray(arr.astype(np.float16)))
        files['change_' + name] = 'change_%s.npy' % name
    if STORE['complex']:
        np.save(fdir / 'static_complex.npy', np.ascontiguousarray(zc.astype(np.complex64)))
        files['static_complex'] = 'static_complex.npy'
    try:
        vs.write_mp4(list(q8(st, ref - 40.0, 40.0)), str(fdir / 'static.mp4'), fps=4)
    except Exception:  # noqa: BLE001
        pass
    pvp = col.pvp
    tt = np.asarray(pvp['TxTime'], np.float64)
    fr = []
    for k, s_ in enumerate(plan.starts):
        p0, p1 = s_ * plan.block, (s_ + plan.n_blocks) * plan.block - 1
        pc = (p0 + p1) // 2
        arp = 0.5 * (pvp['TxPos'][pc] + pvp['RcvPos'][pc])
        g = orbit.look_geometry(arp, pvp['TxVel'][pc], col.srp)
        fr.append(dict(frame=k, t_center_s=float(times[k]), cpi_start_s=float(tt[p0] - tt[0]), cpi_end_s=float(tt[p1] - tt[0]),
                       pulses=[int(p0), int(p1)], sat_ecef_m=pvp['TxPos'][pc].tolist(), sat_vel_ecef_mps=pvp['TxVel'][pc].tolist(),
                       antenna_q_wxyz_ecef=_quat_from_axes(pvp['TxACX'][pc], pvp['TxACY'][pc]) if 'TxACX' in pvp else None,
                       srp_ecef_m=pvp['SRPPos'][pc].tolist(), graze_deg=float(g['graze_deg']),
                       look_azimuth_deg=float((float(g['azimuth_deg']) + 180) % 360), squint_deg=float(g['squint_deg'])))
    meta = dict(schema='truthtracks_ocean_sar_frames_v2',
                grid=dict(pixel_m=vp, shape=[nv, nv], x_east_m=[float(xs2[0]), float(xs2[-1])],
                          y_north_m=[float(ys2[0]), float(ys2[-1])], frame='north-up ENU ground plane z=0 (scene frame), row 0 = north'),
                cpi_s=cpi_s, step_s=step_s, n_frames=len(fr),
                encoding=dict(dtype='float16', value='10 log10(|pixel|^2 / (rho_ground_range * rho_azimuth)) dB (~sigma0)',
                              change='frames_db = static frame dB minus the temporal median background dB; background_db',
                              change_neighbors='change_<channel>.npy (float16 [frame, row, col]; NaN where the neighbour frame is missing): '
                                               'prev_s1/next_s1/sym_s1 = dB[t]-dB[t-1] / dB[t]-dB[t+1] / sign-agreeing min (0.5 s step, CPIs overlap 50 %); '
                                               'prev_s2/next_s2/sym_s2 likewise at 1 s (independent CPIs); coh_l1/coh_l2 = 5x5 coherence of complex '
                                               'frames t and t+1 / t+2; coherent_change_l* = 1 - coh (sea speckle decorrelates fully between independent CPIs)',
                              static_complex='static_complex.npy complex64 [frame, row, col], amplitude ~ sqrt(sigma0)',
                              storage='every array is an uncompressed C-contiguous .npy (np.load(..., mmap_mode="r")); hypothesis channels '
                                      '<name>.npy float16 dB [frame, row, col]; change_median.npy = frame - temporal median, background_db.npy',
                              change_version='truthtracks_change_v2', store=dict(STORE),
                              mbp_uint8=dict(offset_db=MBP_U8_OFFSET_DB, step_db=MBP_U8_STEP_DB, rule='uint8 channels: dB = offset_db + q * step_db'),
                              display_ref_db=ref, array='frames_db [frame, row, col]'),
                hypotheses=hyps, files=files,
                mbp_note='mBP: pixel x follows x + v (t - t_COA) pulse by pulse; heading relative to the ground-projected '
                         'radar look direction (0 = moving away from the radar, 90 = look direction rotated clockwise)',
                frames=fr, seconds=time.perf_counter() - t0)
    (fdir / 'frames.json').write_text(json.dumps(meta, indent=1, default=float))
    return {k: v for k, v in meta.items() if k != 'frames'}


def range_doppler(out, sig, geo_, block_s=0.1, n_dop=128, n_rng=256):
    """Low-resolution range-Doppler map per block (|slow-time FFT of the range-compressed pulses|; SRP at zero range
    and zero Doppler), uint8 dB (blocks x Doppler x range) in rd.npz."""
    from rfecho import videosar as vs
    import cupy as cp
    t0 = time.perf_counter()
    prf = (len(geo_.t) - 1) / (geo_.t[-1] - geo_.t[0])
    blk = max(8, int(round(block_s * prf)))
    win = cp.asarray(np.hanning(blk).astype(np.float32))[:, None]
    maps = []
    for p0 in range(0, len(geo_.t) - blk + 1, blk):
        q, L = vs.range_compress(sig, geo_, p0, p0 + blk, 1, xp=cp)
        q = cp.fft.fftshift(q, axes=1)
        rd = cp.abs(cp.fft.fftshift(cp.fft.fft(q * win, n=n_dop, axis=0), axes=0))
        f = max(1, L // n_rng)
        rd = rd[:, :f * n_rng].reshape(n_dop, n_rng, f).max(axis=2)
        maps.append(20 * cp.log10(rd + 1e-20))
    a = cp.stack(maps).get()
    ref = float(np.percentile(a, 99.9))
    np.save(out / 'rd.npy', np.ascontiguousarray(a.astype(np.float16)))
    return dict(file='rd.npy', block_s=blk / prf, blocks=int(a.shape[0]), doppler_bins=n_dop, range_bins=n_rng,
                doppler_span_hz=float(prf), encoding='float16 dB (20 log10 |range-Doppler|), uncompressed [block, doppler, range]; display ref %.2f' % ref,
                seconds=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clip', required=True, type=Path)
    ap.add_argument('--device', default='gpu', choices=['gpu'])
    ap.add_argument('--far-clutter', action='store_true', help='add sidelobe / ambiguity sea clutter (rfecho.farclutter; slow: ~100 s)')
    ap.add_argument('--no-videosar', action='store_true')
    ap.add_argument('--max-points', type=int, default=24_000_000)
    ap.add_argument('--keep-raw', action='store_true', help='also write the full phase history collect.cphd')
    ap.add_argument('--mbp-dtype', choices=['float16', 'uint8'], default='float16')
    ap.add_argument('--frame-pixel-m', type=float, default=0.75, help='VideoSAR / mBP / change grid pixel (m)')
    ap.add_argument('--change-store', choices=['all', 'coherence'], default='all')
    ap.add_argument('--no-complex', action='store_true', help='skip static_complex.npy and store the focused image as float16 dB')
    ap.add_argument('--mbp-speeds', default='5,8,12.5,20', help='mBP hypothesis speeds, m/s: one set of 4 headings per speed '
                    '(geometric ladder; ocean default 5,8,12.5,20; vehicle preset 5,10,20,40)')
    ap.add_argument('--mbp-heading-offsets', default='0,22.5,45,67.5',
                    help='heading offset of each set (deg relative to the radar look direction); headings offset + k*90')
    a = ap.parse_args()
    speeds = tuple(float(x) for x in a.mbp_speeds.split(',') if x)
    offs = tuple(float(x) for x in a.mbp_heading_offsets.split(',') if x)
    if len(speeds) != len(offs):
        raise SystemExit('--mbp-speeds needs one offset per speed (--mbp-heading-offsets)')
    global FRAME_PIXEL_M
    FRAME_PIXEL_M = a.frame_pixel_m
    STORE.update(mbp=a.mbp_dtype, change=a.change_store, complex=not a.no_complex, image='magnitude' if a.no_complex else 'complex')
    run(a.clip, a.device, far=a.far_clutter, max_points=a.max_points, videosar_frames=not a.no_videosar,
        keep_raw=a.keep_raw, mbp_speeds=speeds, mbp_offsets=offs)


if __name__ == '__main__':
    main()
