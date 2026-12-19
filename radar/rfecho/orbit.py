"""Realistic LEO orbits and spotlight collects (Umbra-like) on a curved, rotating earth.

    from rfecho import orbit
    ps = orbit.design_pass((lat, lon, hae), graze_deg=45, squint_deg=10, side="R", node="desc",
                           epoch="2026-06-01T18:00:00Z")
    col, info = orbit.build_collect(ps, duration_s=10.0, prf=6600.0, bandwidth_hz=636e6)
    col = cio.decimate(col, pulse_step=8, sample_step=8)     # if wanted; keep info["native_prf_hz"] for ambiguities

Model
- Circular orbit (osculating elements at the centre of aperture, COA) propagated in an inertial frame with two-body +
  J2 gravity (DOP853, rtol 1e-12), rotated to ECEF with GMST at the real epoch (no precession / nutation / polar
  motion: they rotate the whole pass by < 1e-3 deg, irrelevant here). Sun-synchronous inclination by default.
- The pass is found by solving for RAAN and argument of latitude at COA so that the scene sees the satellite at the
  requested graze and ground-plane squint (angle in the scene's ground plane between the line of sight and the
  zero-Doppler direction; + = looking forward, closing range. Umbra's metadata uses another convention: their
  Port of LA collect says 19.7 deg, this definition gives 14.9 deg), on the
  requested side (R/L) and node (asc/desc).
- Separate transmit and receive positions: RcvTime = TxTime + two-way delay to the SRP (no stop-and-hop).
- Spotlight antenna frames (TxACX/TxACY, RcvACX/RcvACY) steer the boresight at the SRP every pulse.
- The CPHD XML comes from an Umbra-07 template (rfecho/data/umbra07_template.xml.gz) with every geometry, timing and
  waveform field rewritten, and the Umbra antenna table as the support block, so FastSAR / sarpy read it like a real
  Umbra product.
"""
from __future__ import annotations

import copy
import datetime as dt
import gzip
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from . import antenna, cphd_io as cio, geo

_DATA = os.path.join(os.path.dirname(__file__), "data")


# ----------------------------------------------------------------------------------------------- orbit dynamics
def sso_inclination_deg(alt_km):
    """Sun-synchronous inclination for a circular orbit at alt_km (J2 nodal precession = 360 deg / year)."""
    a = geo.A_WGS84 + alt_km * 1e3
    n = np.sqrt(geo.GM / a ** 3)
    rate = 2 * np.pi / (365.2422 * 86400)
    cosi = -rate / (1.5 * n * geo.J2 * (geo.A_WGS84 / a) ** 2)
    return float(np.degrees(np.arccos(cosi)))


def _accel(r):
    x, y, z = r
    r2 = x * x + y * y + z * z
    rn = np.sqrt(r2)
    k = 1.5 * geo.J2 * geo.GM * geo.A_WGS84 ** 2 / rn ** 5
    zz = 5 * z * z / r2
    return -geo.GM * r / rn ** 3 + k * np.array([x * (zz - 1), y * (zz - 1), z * (zz - 3)])


def propagate(r0, v0, t, rtol=1e-12):
    """Inertial state (r0, v0) at t=0 -> positions/velocities (len(t), 3) at times t [s] (two-body + J2)."""
    from scipy.integrate import solve_ivp

    t = np.asarray(t, np.float64)
    f = lambda _t, s: np.r_[s[3:], _accel(s[:3])]
    out_r = np.empty((len(t), 3))
    out_v = np.empty((len(t), 3))
    for sgn, m in ((1, t >= 0), (-1, t < 0)):
        if not m.any():
            continue
        tt = t[m]
        span = (0.0, float(tt.max() if sgn > 0 else tt.min()))
        if span[1] == 0.0:
            out_r[m], out_v[m] = r0, v0
            continue
        sol = solve_ivp(f, span, np.r_[r0, v0], method="DOP853", rtol=rtol, atol=1e-6, dense_output=True)
        s = sol.sol(tt)
        out_r[m], out_v[m] = s[:3].T, s[3:].T
    return out_r, out_v


def _circular_state(a, inc, raan, u):
    """Inertial position/velocity of a circular orbit (arrays broadcast)."""
    ci, si = np.cos(inc), np.sin(inc)
    cO, sO = np.cos(raan), np.sin(raan)
    cu, su = np.cos(u), np.sin(u)
    r = a[..., None] * np.stack([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si * np.ones_like(cu)], -1)
    vs = np.sqrt(geo.GM / a)[..., None]
    v = vs * np.stack([-cO * su - sO * cu * ci, -sO * su + cO * cu * ci, cu * si * np.ones_like(cu)], -1)
    return r, v


def eci_to_ecef(r, v, theta):
    """Rotate inertial states by the earth angle theta (scalar or per-sample) -> ECEF position and earth-relative
    velocity."""
    theta = np.asarray(theta, np.float64)
    c, s = np.cos(theta), np.sin(theta)
    x, y = c * r[..., 0] + s * r[..., 1], -s * r[..., 0] + c * r[..., 1]
    vx, vy = c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]
    R = np.stack([x, y, r[..., 2]], -1)
    V = np.stack([vx, vy, v[..., 2]], -1)
    V = V - np.cross(np.array([0.0, 0.0, geo.OMEGA_E]), R)
    return R, V


# ----------------------------------------------------------------------------------------------- geometry metrics
def look_geometry(P, V, T):
    """Collection geometry of ARP position/velocity P, V (ECEF, earth relative) seen from scene point T.
    Returns dict: graze, incidence, ground-plane squint (Umbra convention, + forward), Doppler cone angle, side
    ('L'/'R'), azimuth (scene->ARP, from north clockwise), slant / ground range, plus SICD twist / slope / layover."""
    P, V, T = (np.asarray(x, np.float64) for x in (P, V, T))
    n = geo.ellipsoid_normal(T)
    R = P - T
    r = np.linalg.norm(R, axis=-1)
    los = R / r[..., None]                       # scene -> ARP
    graze = np.degrees(np.arcsin(np.clip((los * n).sum(-1), -1, 1)))
    vhat = V / np.linalg.norm(V, axis=-1, keepdims=True)
    dca = np.degrees(np.arccos(np.clip((-los * vhat).sum(-1), -1, 1)))
    # ground plane projections
    gp = lambda x: x - (x * n).sum(-1, keepdims=True) * n
    g_los = gp(-los)                              # ARP -> scene, ground projected (range direction)
    g_v = gp(V)
    g_los /= np.linalg.norm(g_los, axis=-1, keepdims=True)
    g_v /= np.linalg.norm(g_v, axis=-1, keepdims=True)
    side_s = np.sign((np.cross(V, -R) * n).sum(-1))           # +1 left, -1 right
    side = np.where(side_s > 0, "L", "R")
    zd = np.cross(n, g_v) * side_s[..., None]  # zero-Doppler ground direction pointing away from track (to scene)
    squint = np.degrees(np.arctan2((g_los * g_v).sum(-1), (g_los * zd).sum(-1)))
    lat, lon, _ = geo.ecef_to_llh(T)
    e, nn, u = geo._enu_basis(float(np.ravel(lat)[0]), float(np.ravel(lon)[0])) if np.ndim(lat) == 0 else (None,) * 3
    az = None
    if e is not None:
        az = float(np.degrees(np.arctan2(R @ e, R @ nn)) % 360)
    # SICD (Vol 1, 4.2): slant plane normal, slope, twist, layover
    look = np.where(side == "L", 1.0, -1.0)
    spn = look[..., None] * np.cross(-R, V)        # (SCP - ARP) x V, times LOOK
    spn = spn / np.linalg.norm(spn, axis=-1, keepdims=True)
    slope = np.degrees(np.arccos(np.clip(np.abs((spn * n).sum(-1)), 0, 1)))
    gpx = gp(-R)
    gpx /= np.linalg.norm(gpx, axis=-1, keepdims=True)           # range direction in ground plane
    gpy = np.cross(n, gpx)
    twist = -np.degrees(np.arcsin(np.clip((gpy * spn).sum(-1), -1, 1)))
    lo = gp(spn)
    layover = None
    if e is not None:
        layover = float(np.degrees(np.arctan2(lo @ e, lo @ nn)) % 360)
    rT = np.linalg.norm(T, axis=-1)
    gr = rT * np.arccos(np.clip((P * T).sum(-1) / (np.linalg.norm(P, axis=-1) * rT), -1, 1))
    return dict(graze_deg=graze, incidence_deg=90 - graze, squint_deg=squint, doppler_cone_deg=dca, side=side,
                azimuth_deg=az, slant_range_m=r, ground_range_m=gr, slope_deg=slope, twist_deg=twist,
                layover_deg=layover)


def _scalar(v):
    v = np.asarray(v).item() if isinstance(v, np.ndarray) or np.isscalar(v) else v
    return float(v) if isinstance(v, (int, float, np.floating)) else v


# ----------------------------------------------------------------------------------------------- pass design
def _epoch(e):
    if e is None:
        return dt.datetime(2026, 6, 1, 18, 0, 0)
    if isinstance(e, dt.datetime):
        return e.astimezone(dt.timezone.utc).replace(tzinfo=None) if e.tzinfo else e
    return dt.datetime.fromisoformat(str(e).replace("Z", "+00:00")).astimezone(dt.timezone.utc).replace(tzinfo=None)


@dataclass
class Pass:
    target_llh: tuple
    epoch_coa: dt.datetime           # UTC at the centre of aperture
    r_eci: np.ndarray                # inertial state at COA
    v_eci: np.ndarray
    theta_coa: float                 # earth rotation angle (GMST) at COA
    alt_km: float
    inc_deg: float
    raan_deg: float
    arglat_deg: float
    node: str
    geometry: dict = field(default_factory=dict)

    def states_ecef(self, t_rel):
        """ECEF position / earth-relative velocity at times t_rel [s] relative to COA."""
        t_rel = np.atleast_1d(np.asarray(t_rel, np.float64))
        r, v = propagate(self.r_eci, self.v_eci, t_rel)
        return eci_to_ecef(r, v, self.theta_coa + geo.OMEGA_E * t_rel)

    @property
    def ltan_hours(self):
        """Local time of the ascending node (h) at the epoch."""
        s = geo.sun_direction_eci(self.epoch_coa)
        ra_sun = np.arctan2(s[1], s[0])
        return float(((np.radians(self.raan_deg) - ra_sun) / (2 * np.pi) * 24 + 12) % 24)


def design_pass(target_llh, graze_deg=45.0, squint_deg=0.0, side="R", node="desc", alt_km=525.0, inc_deg=None,
                epoch=None, tol_deg=1e-6):
    """Find the orbit whose satellite, at the centre of aperture (time `epoch`, UTC), sees target_llh at the given
    graze and ground-plane squint from the given side. alt_km is the height above the ellipsoid under the satellite at
    COA. inc_deg defaults to sun-synchronous. Umbra flies ~500-560 km SSO; their open spotlight collects span about
    25-60 deg graze and +-30 deg squint."""
    from scipy.optimize import least_squares

    T = cio.llh_to_ecef(*target_llh)
    ep = _epoch(epoch)
    th = geo.gmst_rad(ep)
    inc = np.radians(sso_inclination_deg(alt_km) if inc_deg is None else inc_deg)

    def state(raan, u):
        r, v = _circular_state(np.array(1.0), inc, raan, u)
        # radius: alt above the ellipsoid under the satellite (iterate once on latitude)
        lat = np.arcsin(np.clip(r[..., 2] / np.linalg.norm(r, axis=-1), -1, 1))
        rc = geo.A_WGS84 * (1 - geo.F_WGS84 * np.sin(lat) ** 2) + alt_km * 1e3
        r, v = _circular_state(np.asarray(rc), inc, raan, u)
        P, V = eci_to_ecef(r, v, th)
        return r, v, P, V

    want_side = side.upper()[0]
    want_asc = node.lower().startswith("a")

    def resid(x):
        _, _, P, V = state(x[0], x[1])
        g = look_geometry(P, V, T)
        return np.array([g["graze_deg"] - graze_deg, g["squint_deg"] - squint_deg])

    # coarse grid over (RAAN, u) restricted to the right node, then refine
    raan = np.radians(np.arange(0, 360, 0.5))
    u = np.radians(np.arange(-90, 90, 0.25) + (0 if want_asc else 180))
    RA, U = np.meshgrid(raan, u, indexing="ij")
    _, _, P, V = state(RA, U)
    g = look_geometry(P, V, np.broadcast_to(T, P.shape))
    ok = (g["side"] == want_side) & (g["graze_deg"] > 5)
    cost = np.where(ok, (g["graze_deg"] - graze_deg) ** 2 + (g["squint_deg"] - squint_deg) ** 2, np.inf)
    k = np.unravel_index(np.argmin(cost), cost.shape)
    if not np.isfinite(cost[k]):
        raise ValueError("no pass found for this geometry")
    x0 = np.array([RA[k], U[k]])
    sol = least_squares(resid, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    r, v, P, V = state(sol.x[0], sol.x[1])
    gg = look_geometry(P, V, T)
    if abs(gg["graze_deg"] - graze_deg) > 1e-3 or abs(gg["squint_deg"] - squint_deg) > 1e-3 or str(gg["side"]) != want_side:
        raise ValueError(f"pass design did not converge: {gg['graze_deg']:.4f}/{gg['squint_deg']:.4f}/{gg['side']}")
    asc = bool(np.cos(sol.x[1]) > 0)
    return Pass(tuple(map(float, target_llh)), ep, r, v, th, alt_km, float(np.degrees(inc)),
                float(np.degrees(sol.x[0]) % 360), float(np.degrees(sol.x[1]) % 360), "asc" if asc else "desc",
                {k_: _scalar(v_) for k_, v_ in gg.items()})


def random_pass(target_llh, rng, graze_range=(30.0, 60.0), squint_range=(-25.0, 25.0), alt_range=(500.0, 560.0),
                epoch=None, side=None, node=None):
    """A randomised Umbra-like pass (graze, squint, altitude, side, node drawn from the given ranges)."""
    side = side or rng.choice(["L", "R"])
    node = node or rng.choice(["asc", "desc"])
    return design_pass(target_llh, float(rng.uniform(*graze_range)), float(rng.uniform(*squint_range)), side, node,
                       float(rng.uniform(*alt_range)), epoch=epoch)


# ----------------------------------------------------------------------------------------------- CPHD collect
def _template():
    xml = gzip.decompress(open(os.path.join(_DATA, "umbra07_template.xml.gz"), "rb").read()).decode()
    d = np.load(os.path.join(_DATA, "umbra07_antenna.npz"))
    g = np.empty(d["gain_db"].shape, [("g", ">f4"), ("p", ">f4")])
    g["g"], g["p"] = d["gain_db"], d["phase_cyc"]
    support = g.tobytes() + g.tobytes() + d["support_tail"].tobytes()
    return xml, support


def _set_xyz(root, path, v):
    e = cio._find(root, path)
    if e is not None:
        for tag, x in zip("XYZ", v):
            cio._set(e, tag, float(x))


def _fmt_time(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def build_collect(ps: Pass, duration_s=10.0, prf=6600.0, fc_hz=9.8e9, bandwidth_hz=636e6, window_s=None,
                  pulse_length_s=56e-6, image_half_m=2500.0, sample_rate_hz=3.0e9, tropo=True, name="SIM-UMBRA"):
    """Spotlight collect over `ps` (COA at the middle). window_s: receive / FX unambiguous window (default the Umbra
    84.5 us); sets SCSS = 1/window and NumSamples = bandwidth / SCSS. Returns (Collect, info dict).

    For smaller scenes pass a shorter window (e.g. 2 * scene_diameter * cos(graze) / c * 1.5) or decimate the result
    with cio.decimate; keep info['native_prf_hz'] for the ambiguity model."""
    xml, support = _template()
    root = ET.fromstring(xml)
    ET.register_namespace("", cio._ns(root))
    T = cio.llh_to_ecef(*ps.target_llh)

    n = int(round(duration_s * prf)) + 1
    t_rel = (np.arange(n) - (n - 1) / 2) / prf           # relative to COA
    ptx, vtx = ps.states_ecef(t_rel)
    # receive time: tx time + two-way delay to the SRP (two fixed-point iterations are plenty)
    dtr = 2 * np.linalg.norm(ptx - T, axis=1) / cio.C
    for _ in range(2):
        prc, vrc = ps.states_ecef(t_rel + dtr)
        dtr = (np.linalg.norm(ptx - T, axis=1) + np.linalg.norm(prc - T, axis=1)) / cio.C
    prc, vrc = ps.states_ecef(t_rel + dtr)

    start = ps.epoch_coa - dt.timedelta(seconds=float(-t_rel[0]) + 1e-3)
    tx_time = t_rel - t_rel[0] + 1e-3                    # s since CollectionStart
    rcv_time = tx_time + dtr

    window = 1.0 / 11837.121212121212 if window_s is None else float(window_s)
    scss = 1.0 / window
    ns = int(np.ceil(bandwidth_hz / scss)) + 1
    ns += ns % 2
    fx1 = fc_hz - 0.5 * (ns - 1) * scss
    fx2 = fx1 + (ns - 1) * scss

    geom = look_geometry(ptx[n // 2], vtx[n // 2], T)
    gz = float(geom["graze_deg"])
    utx = ptx - T
    urc = prc - T
    rdot = (vtx * utx).sum(1) / np.linalg.norm(utx, axis=1) + (vrc * urc).sum(1) / np.linalg.norm(urc, axis=1)
    acx_t, acy_t = antenna.spotlight_frames(ptx, vtx, T)
    acx_r, acy_r = antenna.spotlight_frames(prc, vrc, T)

    pvp = {
        "TxTime": tx_time, "TxPos": ptx, "TxVel": vtx, "RcvTime": rcv_time, "RcvPos": prc, "RcvVel": vrc,
        "SRPPos": np.broadcast_to(T, (n, 3)).copy(),
        "aFDOP": -rdot / cio.C, "aFRR1": np.full(n, -5.75616548e-12 * 9.8e9 / fc_hz),
        "aFRR2": np.full(n, -5.87364002e-22 * (9.8e9 / fc_hz) ** 2),
        "FX1": np.full(n, fx1), "FX2": np.full(n, fx2),
        "TOA1": np.full(n, -0.4995 * window), "TOA2": np.full(n, 0.4995 * window),
        "TOAE1": np.full(n, -0.4995 * window), "TOAE2": np.full(n, 0.4995 * window),
        # template: 10.9 ns at 47.66 deg graze; scales with the slant path through the troposphere
        "TDTropoSRP": np.full(n, 1.0915e-8 * np.sin(np.radians(47.664)) / np.sin(np.radians(gz)) if tropo else 0.0),
        "SC0": np.full(n, fx1), "SCSS": np.full(n, scss), "SIGNAL": np.ones(n, np.int64),
        "TxACX": acx_t, "TxACY": acy_t, "TxEB": np.zeros((n, 2)),
        "RcvACX": acx_r, "RcvACY": acy_r, "RcvEB": np.zeros((n, 2)),
        "PulseNumber": np.arange(n, dtype=np.uint64),
    }

    S = lambda p, v: cio._set(root, p, v)
    S("Global/Timeline/CollectionStart", _fmt_time(start))
    S("Global/Timeline/RcvCollectionStart", _fmt_time(start)) if cio._find(root, "Global/Timeline/RcvCollectionStart") is not None else None
    ci = cio._find(root, "CollectionID/CoreName")
    if ci is not None:
        ci.text = f"{name}_{ps.epoch_coa:%Y%m%dT%H%M%S}"
    cn = cio._find(root, "CollectionID/CollectorName")
    if cn is not None:
        cn.text = name
    S("Channel/Parameters/RefVectorIndex", n // 2)
    S("Channel/Parameters/FxC", float(fc_hz))
    S("Channel/Parameters/FxBW", float(fx2 - fx1))
    # reference geometry
    _set_xyz(root, "ReferenceGeometry/SRP/ECF", T)
    S("ReferenceGeometry/ReferenceTime", float(tx_time[n // 2]))
    S("ReferenceGeometry/SRPCODTime", float(tx_time[n // 2]))
    S("ReferenceGeometry/SRPDwellTime", float(tx_time[-1] - tx_time[0]))
    m = "ReferenceGeometry/Monostatic/"
    _set_xyz(root, m + "ARPPos", 0.5 * (ptx[n // 2] + prc[n // 2]))
    _set_xyz(root, m + "ARPVel", 0.5 * (vtx[n // 2] + vrc[n // 2]))
    cio._find(root, m + "SideOfTrack").text = str(geom["side"])
    for tag, key in (("SlantRange", "slant_range_m"), ("GroundRange", "ground_range_m"),
                     ("DopplerConeAngle", "doppler_cone_deg"), ("GrazeAngle", "graze_deg"),
                     ("IncidenceAngle", "incidence_deg"), ("AzimuthAngle", "azimuth_deg"), ("TwistAngle", "twist_deg"),
                     ("SlopeAngle", "slope_deg"), ("LayoverAngle", "layover_deg")):
        S(m + tag, float(geom[key]))
    # dwell polys (constant)
    for path, val in (("Dwell/CODTime/CODTimePoly/Coef", tx_time[n // 2]),
                      ("Dwell/DwellTime/DwellTimePoly/Coef", tx_time[-1] - tx_time[0])):
        e = cio._find(root, path)
        if e is not None:
            e.text = repr(float(val))
    # scene coordinates: IARP = SRP, uIAX = ground range direction (away from the sensor), uIAY = up x uIAX
    nrm = geo.ellipsoid_normal(T)
    gr = (T - ptx[n // 2]) - ((T - ptx[n // 2]) @ nrm) * nrm
    uiax = gr / np.linalg.norm(gr)
    uiay = np.cross(nrm, uiax)
    _set_xyz(root, "SceneCoordinates/IARP/ECF", T)
    ll = cio._find(root, "SceneCoordinates/IARP/LLH")
    for tag, x in zip(("Lat", "Lon", "HAE"), ps.target_llh):
        cio._set(ll, tag, float(x))
    _set_xyz(root, "SceneCoordinates/ReferenceSurface/Planar/uIAX", uiax)
    _set_xyz(root, "SceneCoordinates/ReferenceSurface/Planar/uIAY", uiay)
    ia = cio._find(root, "SceneCoordinates/ImageArea")
    for tag, (x, y) in (("X1Y1", (-image_half_m, -image_half_m)), ("X2Y2", (image_half_m, image_half_m))):
        e = cio._find(ia, tag)
        cio._set(e, "X", float(x))
        cio._set(e, "Y", float(y))
    poly = cio._find(ia, "Polygon")
    if poly is not None:
        for vtx_el, (x, y) in zip(list(poly), ((-1, -1), (-1, 1), (1, 1), (1, -1))):
            cio._set(vtx_el, "X", float(x * image_half_m))
            cio._set(vtx_el, "Y", float(y * image_half_m))
    corners = cio._find(root, "SceneCoordinates/ImageAreaCornerPoints")
    if corners is not None:
        for el, (x, y) in zip(list(corners), ((1, 1), (-1, 1), (-1, -1), (1, -1))):
            p = T + image_half_m * (x * uiax + y * uiay)
            la, lo, _ = geo.ecef_to_llh(p)
            cio._set(el, "Lat", float(la))
            cio._set(el, "Lon", float(lo))
    # antenna coordinate frame polynomials (the PVPs are authoritative: UseACFPVP = true)
    tt = tx_time - tx_time[n // 2]
    ns_ = cio._ns(root)
    for acf, (ax_, ay_) in zip(root.find(cio._q(ns_, "Antenna")).findall(cio._q(ns_, "AntCoordFrame")),
                               ((acx_t, acy_t), (acx_r, acy_r))):
        for poly_tag, arr in (("XAxisPoly", ax_), ("YAxisPoly", ay_)):
            pe = acf.find(cio._q(ns_, poly_tag))
            for comp, k in zip("XYZ", range(3)):
                ce = pe.find(cio._q(ns_, comp))
                c = np.polynomial.polynomial.polyfit(tt, arr[:, k], 3)
                for coef_el in ce.findall(cio._q(ns_, "Coef")):
                    coef_el.text = repr(float(c[int(coef_el.get("exponent1"))]))
    # waveform / receiver
    w = "TxRcv/TxWFParameters/"
    S(w + "PulseLength", float(pulse_length_s))
    S(w + "RFBandwidth", float(bandwidth_hz))
    S(w + "FreqCenter", float(fc_hz))
    S(w + "LFMRate", float(-bandwidth_hz / pulse_length_s))
    r_ = "TxRcv/RcvParameters/"
    S(r_ + "WindowLength", float(window))
    S(r_ + "SampleRate", float(sample_rate_hz))
    S(r_ + "FreqCenter", float(fc_hz))
    app = cio._find(root, "ProductInfo/CreationInfo/Application")
    if app is not None:
        app.text = "rfecho.orbit.build_collect"
    dtm = cio._find(root, "ProductInfo/CreationInfo/DateTime")
    if dtm is not None:
        dtm.text = _fmt_time(dt.datetime.now(dt.timezone.utc))

    col = cio.Collect(xml=ET.tostring(root, encoding="unicode"), sgn=int(cio._find(root, "Global/SGN").text),
                      num_vectors=n, num_samples=ns, fxc=float(fc_hz), fxbw=float(fx2 - fx1),
                      srp=np.asarray(T, np.float64), pvp=pvp, support=support, source="rfecho.orbit")
    col.xml = cio._sync_xml(col, ref_index=n // 2)
    lat0, lon0, _ = ps.target_llh
    info = dict(
        native_prf_hz=float(prf), duration_s=float(duration_s), pulses=n, samples=ns, window_s=window,
        fc_hz=float(fc_hz), bandwidth_hz=float(bandwidth_hz), epoch_coa_utc=_fmt_time(ps.epoch_coa),
        collection_start_utc=_fmt_time(start), alt_km=ps.alt_km, inc_deg=ps.inc_deg, raan_deg=ps.raan_deg,
        node=ps.node, ltan_h=ps.ltan_hours,
        sun_elevation_deg=geo.sun_elevation_deg(ps.epoch_coa, T),
        range_res_m=cio.C / (2 * bandwidth_hz),
        az_res_m=float(cio.C / fc_hz / (2 * np.arccos(np.clip(
            (utx[0] / np.linalg.norm(utx[0])) @ (utx[-1] / np.linalg.norm(utx[-1])), -1, 1)))),
        range_ambiguity_m=cio.C / (2 * prf),
        **{k: _scalar(v) for k, v in geom.items()},
    )
    return col, info


def write_radar_geometry(col, origin_llh, path, n_samples=41, sim_t0=0.0, side="tx"):
    """Write the -TTRadarGeometry JSON for the Unreal label pass (see shape_labels SHAPE_LABELS_V1.md):
    {"samples": [{"time_s", "radar_enu_m", "radar_velocity_enu_mps"}]} in the scene's local tangent-plane ENU frame
    about origin_llh (lat, lon, hae). time_s = sim_t0 + (TxTime - TxTime[0]). Returns the dict."""
    import json

    P = "Tx" if side == "tx" else "Rcv"
    t = np.asarray(col.pvp["TxTime"], np.float64)
    idx = np.unique(np.linspace(0, len(t) - 1, max(2, n_samples)).round().astype(int))
    o = cio.llh_to_ecef(*origin_llh)
    B = geo.enu_basis(origin_llh[0], origin_llh[1])
    pos = (col.pvp[f"{P}Pos"][idx] - o) @ B.T
    vel = col.pvp[f"{P}Vel"][idx] @ B.T
    d = {"frame": "scene ENU (tangent plane at origin_llh), metres", "origin_llh": [float(x) for x in origin_llh],
         "samples": [{"time_s": float(sim_t0 + t[i] - t[0]), "radar_enu_m": [float(x) for x in p],
                      "radar_velocity_enu_mps": [float(x) for x in v]} for i, p, v in zip(idx, pos, vel)]}
    with open(path, "w") as f:
        json.dump(d, f, indent=1)
    return d
