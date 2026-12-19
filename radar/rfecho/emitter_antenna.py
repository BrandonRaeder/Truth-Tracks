"""Emitter (jammer / EMI) antenna patterns, plus a fallback radar pattern for interference.py.

The project's radar antenna model lives in rfecho.antenna (support-array gain table); `radar_rx_pattern` uses it
when it is importable and falls back to RadarAntenna below otherwise.

Radar (SAR) antenna
-------------------
`RadarAntenna.from_cphd(col, "tx"|"rcv")` reads the CPHD AntPattern (GainZero + 2-D gain polynomial in direction
cosines DCX/DCY of the antenna coordinate frame ACX/ACY, electrical boresight EB). The polynomial is only valid
in the main lobe (it diverges outside), so it is used to fit a physical aperture model that is then valid at
every angle:

    elliptical aperture Dx x Dy with a pedestal-plus-parabolic illumination  E(r) = c + (1-c)(1-r^2)
    F(u) = [c * 2 J1(u)/u + (1-c)/2 * 8 J2(u)/u^2] / [c + (1-c)/2],  u = pi*sqrt((Dx*dcx)^2 + (Dy*dcy)^2)/lambda

plus a far-sidelobe / spillover floor (dBi) and a back hemisphere level. Gains are in dBi.
For the Umbra collects in this project the fit gives Dx ~ 3.0 m, Dy ~ 3.6 m (Y = along track), 48.4 dBi.

Per pulse the antenna frame comes from the PVPs TxACX/TxACY (RcvACX/RcvACY) and TxEB/RcvEB; with no such PVPs the
boresight is pointed at SRPPos and ACY along the velocity (spotlight assumption).

Emitter (jammer / EMI source) antenna
-------------------------------------
`EmitterAntenna(kind, gain_dbi, ...)` with kind in
    "omni"      constant gain (comms whips, EMI leakage)
    "tracking"  main beam kept on the satellite, optional pointing jitter (deg rms)
    "fixed"     fixed az/el pointing (deg, ENU at the emitter)
    "scan"      azimuth scan at rpm with fixed elevation (ground search radars, a classic pulsed-EMI source)
using the ITU-R F.699 reference pattern (main lobe, first-sidelobe plateau, 29-25 log(phi) envelope, -10 dBi back).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

C = 299_792_458.0


# ------------------------------------------------------------------------------------------- CPHD parsing
def _poly2d(xml_block, tag):
    m = re.search(r"<(?:\w+:)?%s\b[^>]*>(.*?)</(?:\w+:)?%s>" % (tag, tag), xml_block, re.S)
    if not m:
        return None
    coefs = {}
    for e1, e2, v in re.findall(r'exponent1="(\d+)"\s+exponent2="(\d+)"\s*>([^<]+)<', m.group(1)):
        coefs[(int(e1), int(e2))] = float(v)
    n1 = max(k[0] for k in coefs) + 1
    n2 = max(k[1] for k in coefs) + 1
    a = np.zeros((n1, n2))
    for (i, j), v in coefs.items():
        a[i, j] = v
    return a


def _polyval2d(a, x, y):
    out = np.zeros(np.broadcast(x, y).shape)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if a[i, j]:
                out = out + a[i, j] * x ** i * y ** j
    return out


def cphd_pattern(xml, ident):
    """(gain_zero_dbi, freq_zero, gain_poly (dB vs dcx,dcy) or None, eb_dcx, eb_dcy) for AntPattern `ident`."""
    for m in re.finditer(r"<(?:\w+:)?AntPattern>(.*?)</(?:\w+:)?AntPattern>", xml, re.S):
        blk = m.group(1)
        idm = re.search(r"<(?:\w+:)?Identifier>([^<]+)<", blk)
        if idm and idm.group(1).strip() == ident:
            g0 = float(re.search(r"<(?:\w+:)?GainZero>([^<]+)<", blk).group(1))
            f0 = float(re.search(r"<(?:\w+:)?FreqZero>([^<]+)<", blk).group(1))
            arr = re.search(r"<(?:\w+:)?Array>(.*?)</(?:\w+:)?Array>", blk, re.S)
            gp = _poly2d(arr.group(1), "GainPoly") if arr else None
            return g0, f0, gp
    return None


# ------------------------------------------------------------------------------------------- aperture model
def _bessel(n, u):
    from scipy.special import jv

    return jv(n, u)


def aperture_field(u, pedestal):
    """Normalised far field of a circular aperture with illumination c + (1-c)(1-r^2)."""
    u = np.asarray(u, float)
    us = np.where(np.abs(u) < 1e-6, 1e-6, u)
    l0 = 2 * _bessel(1, us) / us
    l1 = 8 * _bessel(2, us) / us ** 2
    c = pedestal
    return (c * l0 + 0.5 * (1 - c) * l1) / (c + 0.5 * (1 - c))


@dataclass
class RadarAntenna:
    gain0_dbi: float = 48.35
    dx_m: float = 3.0
    dy_m: float = 3.6
    pedestal: float = 0.32          # ~ -10 dB edge taper
    floor_dbi: float = -5.0         # far sidelobe / spillover level
    back_dbi: float = -15.0         # behind the antenna plane
    freq0: float = 9.6e9
    eb: tuple = (0.0, 0.0)
    fit_rms_db: float = float("nan")
    source: str = "default"
    which: str = "tx"

    # ---- construction
    @classmethod
    def from_cphd(cls, col, which="tx", **kw):
        xml = col.xml
        ids = {}
        for tag in ("TxAPATId", "RcvAPATId"):
            m = re.search(r"<(?:\w+:)?%s>([^<]+)<" % tag, xml)
            if m:
                ids[tag] = m.group(1).strip()
        ident = ids.get("TxAPATId" if which == "tx" else "RcvAPATId", "transmit" if which == "tx" else "receive")
        pat = cphd_pattern(xml, ident)
        if pat is None:
            return cls(which=which, freq0=float(getattr(col, "fxc", 9.6e9)), source="default (no AntPattern)", **kw)
        g0, f0, gp = pat
        ant = cls(gain0_dbi=g0, freq0=f0, which=which, source="cphd", **kw)
        if gp is not None:
            ant._fit(gp)
        return ant

    def _fit(self, gp, fit_pedestal=False):
        """Fit Dx, Dy to the CPHD main-lobe polynomial (region above -8 dB). The main lobe barely constrains the
        illumination taper, so the pedestal (hence the sidelobe level) stays at its assumed value unless
        fit_pedestal=True."""
        from scipy.optimize import least_squares

        lam = C / self.freq0
        g = np.linspace(-0.03, 0.03, 241)
        X, Y = np.meshgrid(g, g, indexing="ij")
        P = _polyval2d(gp, X, Y)
        pk = np.unravel_index(np.argmax(P), P.shape)
        x0, y0 = X[pk], Y[pk]
        m = P - P[pk] > -8.0
        # connected main lobe only (polynomial wings can come back up far out)
        m &= np.hypot(X - x0, Y - y0) < 0.02
        xs, ys, ps = X[m], Y[m], P[m] - P[pk]

        def model(q):
            dx, dy, ped = (q if fit_pedestal else (*q, self.pedestal))
            u = np.pi * np.hypot(dx * (xs - x0), dy * (ys - y0)) / lam
            return 20 * np.log10(np.abs(aperture_field(u, ped)) + 1e-12)

        if fit_pedestal:
            r = least_squares(lambda q: model(q) - ps, x0=[3.0, 3.0, 0.3], bounds=([0.3, 0.3, 0.0], [20, 20, 1.0]))
            self.dx_m, self.dy_m, self.pedestal = map(float, r.x)
        else:
            r = least_squares(lambda q: model(q) - ps, x0=[3.0, 3.0], bounds=([0.3, 0.3], [20, 20]))
            self.dx_m, self.dy_m = map(float, r.x)
        self.fit_rms_db = float(np.sqrt(np.mean(r.fun ** 2)))
        self.eb = (float(x0), float(y0))
        self.gain0_dbi = float(self.gain0_dbi + P[pk])

    # ---- evaluation
    def gain_dbi(self, dcx, dcy, front=True, freq=None):
        """Gain (dBi) at direction cosines (dcx, dcy) in the antenna frame; front=False -> back hemisphere."""
        lam = C / (freq or self.freq0)
        u = np.pi * np.hypot(self.dx_m * (np.asarray(dcx) - self.eb[0]), self.dy_m * (np.asarray(dcy) - self.eb[1])) / lam
        g = self.gain0_dbi + 20 * np.log10(np.abs(aperture_field(u, self.pedestal)) + 1e-15)
        g = np.maximum(g, self.floor_dbi)
        return np.where(front, g, self.back_dbi)

    def gain_towards(self, col, pts_ecef, pulse_idx=None):
        """Gain (dBi) of this antenna towards ECEF points for each pulse: (P,) for one point or (P, K)."""
        ap = "Tx" if self.which == "tx" else "Rcv"
        pv = col.pvp
        idx = np.arange(col.num_vectors) if pulse_idx is None else np.atleast_1d(pulse_idx)
        pos = pv[f"{ap}Pos"][idx]
        acx, acy = antenna_frame(col, ap, idx)
        acz = np.cross(acx, acy)
        pts = np.atleast_2d(np.asarray(pts_ecef, float))
        d = pts[None, :, :] - pos[:, None, :]
        u = d / np.linalg.norm(d, axis=2, keepdims=True)
        dcx = np.einsum("pkj,pj->pk", u, acx)
        dcy = np.einsum("pkj,pj->pk", u, acy)
        front = np.einsum("pkj,pj->pk", u, acz) > 0
        eb = pv.get(f"{ap}EB")
        if eb is not None:
            dcx = dcx - eb[idx, 0:1]
            dcy = dcy - eb[idx, 1:2]
        g = self.gain_dbi(dcx, dcy, front)
        return g[:, 0] if np.ndim(pts_ecef) == 1 else g

    def describe(self):
        return (f"{self.which} antenna ({self.source}): G0 {self.gain0_dbi:.2f} dBi, aperture {self.dx_m:.2f} x "
                f"{self.dy_m:.2f} m, pedestal {self.pedestal:.2f}, fit rms {self.fit_rms_db:.2f} dB, "
                f"floor {self.floor_dbi} dBi")


def antenna_frame(col, ap="Tx", idx=None):
    """(ACX, ACY) unit vectors (P,3) per pulse; spotlight fallback when the PVPs are missing."""
    pv = col.pvp
    idx = np.arange(col.num_vectors) if idx is None else idx
    if f"{ap}ACX" in pv and f"{ap}ACY" in pv:
        return pv[f"{ap}ACX"][idx], pv[f"{ap}ACY"][idx]
    pos = pv[f"{ap}Pos"][idx]
    if f"{ap}Vel" in pv:
        vel = pv[f"{ap}Vel"][idx]
    else:
        vel = np.gradient(pv[f"{ap}Pos"], axis=0)[idx]
    z = pv["SRPPos"][idx] - pos
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    y = vel - (vel * z).sum(1, keepdims=True) * z
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    x = np.cross(y, z)
    return x, y


# ------------------------------------------------------------------------------------------- emitter antenna
def itu_f699_dbi(phi_deg, gmax_dbi):
    """ITU-R F.699 reference radiation pattern (D/lambda from Gmax), phi off-axis angle in degrees."""
    phi = np.abs(np.asarray(phi_deg, float))
    d_lam = 10 ** ((gmax_dbi - 7.7) / 20)
    if gmax_dbi <= 3.0:
        return np.full(phi.shape, gmax_dbi)
    g1 = 2 + 15 * np.log10(d_lam) if d_lam > 100 else -1 + 15 * np.log10(d_lam)
    phim = 20 / d_lam * np.sqrt(max(gmax_dbi - g1, 0.0))
    phir = 15.85 * d_lam ** -0.6 if d_lam > 100 else 100 / d_lam
    main = gmax_dbi - 2.5e-3 * (d_lam * phi) ** 2
    env = 29 - 25 * np.log10(np.maximum(phi, 1e-6)) if d_lam > 100 else 39 - 5 * np.log10(d_lam) - 25 * np.log10(np.maximum(phi, 1e-6))
    back = -10.0
    g = np.where(phi < phim, main, np.where(phi < max(phir, phim), g1, env))
    g = np.where(phi >= 48, back, g)
    return np.minimum(g, gmax_dbi)


@dataclass
class EmitterAntenna:
    kind: str = "omni"               # omni | tracking | fixed | scan
    gain_dbi: float = 0.0
    az_deg: float = 0.0              # fixed/scan: pointing azimuth (deg from north, clockwise) / scan start
    el_deg: float = 10.0             # fixed/scan elevation
    rpm: float = 12.0                # scan rate
    jitter_deg: float = 0.0          # tracking: rms pointing error
    seed: int = 0
    _rng: object = field(default=None, repr=False)

    def gain_to(self, los_enu, t):
        """Gain (dBi) towards unit LOS vectors (P,3, emitter ENU) at times t (P,)."""
        los = np.atleast_2d(los_enu)
        if self.kind == "omni":
            return np.full(len(los), self.gain_dbi)
        if self.kind == "tracking":
            if self.jitter_deg <= 0:
                return np.full(len(los), self.gain_dbi)
            rng = self._rng or np.random.default_rng(self.seed)
            self._rng = rng
            # slowly varying 2-axis jitter (1 s correlation)
            off = self.jitter_deg * np.hypot(*_smooth_noise(rng, np.asarray(t), 2, 1.0))
            return itu_f699_dbi(off, self.gain_dbi)
        if self.kind == "fixed":
            az = np.full(len(los), np.radians(self.az_deg))
        elif self.kind == "scan":
            az = np.radians(self.az_deg) + 2 * np.pi * self.rpm / 60.0 * np.asarray(t)
        else:
            raise ValueError(f"unknown emitter antenna kind {self.kind}")
        el = np.radians(self.el_deg)
        b = np.stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.full(len(az), np.sin(el))], 1)
        phi = np.degrees(np.arccos(np.clip((b * los).sum(1), -1, 1)))
        return itu_f699_dbi(phi, self.gain_dbi)


def _smooth_noise(rng, t, n, tau):
    """n independent unit-variance Gaussian processes with correlation time tau sampled at times t."""
    t = np.asarray(t, float)
    out = []
    for _ in range(n):
        x = np.empty(len(t))
        x[0] = rng.standard_normal()
        for i in range(1, len(t)):
            a = np.exp(-abs(t[i] - t[i - 1]) / tau)
            x[i] = a * x[i - 1] + np.sqrt(1 - a * a) * rng.standard_normal()
        out.append(x)
    return out


def radar_rx_pattern(col, which="rcv"):
    """Object with .gain_towards(col, pt_ecef) -> (P,) dBi, .gain0_dbi and .describe() for the radar antenna.
    Prefers rfecho.antenna (real support-array table), else the GainPoly fit above."""
    try:
        from . import antenna as _ant            # owned by the orbits/sidelobe work
        return _ProjectAntenna(_ant, col, which)
    except Exception:
        return RadarAntenna.from_cphd(col, "tx" if which == "tx" else "rcv")


class _ProjectAntenna:
    """Adapter over rfecho.antenna (orbits/sidelobe work): AntennaPattern.from_collect + direction_cosines."""

    def __init__(self, mod, col, which):
        self.mod, self.which = mod, which
        self.pat = mod.AntennaPattern.from_collect(col, side=which, fallback="umbra")
        self.freq = float(getattr(col, "fxc", 0.0)) or None
        self.gain0_dbi = float(self.pat.gain_db(np.zeros((1, 1)), np.zeros((1, 1)), np.ones((1, 1), bool),
                                                freq=self.freq).max())
        self.source = (getattr(self.pat, "meta", None) or {}).get("source", getattr(self.pat, "name", "?"))

    def gain_towards(self, col, pt_ecef):
        dcx, dcy, front = self.mod.direction_cosines(col, np.atleast_2d(pt_ecef), None, side=self.which)
        g = np.asarray(self.pat.gain_db(dcx, dcy, front, freq=self.freq), float)
        return g.reshape(col.num_vectors, -1)[:, 0]

    def describe(self):
        return f"{self.which} antenna: rfecho.antenna ({self.source}), peak {self.gain0_dbi:.2f} dBi"
