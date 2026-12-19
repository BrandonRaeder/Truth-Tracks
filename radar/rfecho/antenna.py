"""Radar antenna patterns and per-pulse antenna frames.

Gain convention: `AntennaPattern.gain_db` returns ABSOLUTE gain in dBi; `gain_rel_db` returns dB relative to the
boresight peak (0 dB on boresight). Patterns are tabulated in direction-cosine space (DCX, DCY) of the antenna
coordinate frame (ACX, ACY, boresight ACZ = ACX x ACY), as in CPHD 1.x.

Sources, best first (`AntennaPattern.from_collect`):
  1. the collect's own AntGainPhase support array (real Umbra CPHDs carry a 201 x 201 table over +-0.05 DC);
  2. the XML AntPattern GainZero + Array GainPoly (2-D polynomial in DCX, DCY, valid inside the main lobe);
  3. an analytic circular aperture.
`AntennaPattern.umbra()` loads the table shipped in rfecho/data (Umbra-07, Port of LA, 2025-01-09: 46.0 dBi,
first null at DC ~0.0125, first sidelobes -15 to -18 dB, i.e. a ~3 m reflector).

Outside the tabulated region the pattern continues with a fitted sidelobe envelope (mean, not peaks; dB/decade
slope fitted to the outer ring of the table, never flatter than the ITU-R S.465 reference of -25 dB/decade), a
-10 dBi wide-angle floor and a -10 dBi back lobe (ITU-R S.465 beyond 48 deg). Integrated
clutter only sees the mean envelope, so lobe-by-lobe structure beyond the table is not modelled.

Frequency: patterns scale with wavelength, gain(dc, f) = gain(dc * f / f0, f0) + 20 log10(f / f0).
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

from . import cphd_io as cio

_DATA = os.path.join(os.path.dirname(__file__), "data")


@dataclass
class AntennaPattern:
    x0: float                         # DCX of table column 0
    y0: float                         # DCY of table row 0 ... (table indexed [ix, iy])
    xss: float
    yss: float
    gain_tab_db: np.ndarray           # (NX, NY) absolute dBi
    freq0: float
    peak_dbi: float
    env_ref_dc: float = 0.05          # envelope reference radius (DC)
    env_ref_db: float = 10.0          # mean envelope (dBi) at env_ref_dc
    env_slope_db_dec: float = -25.0   # envelope slope beyond the table (ITU-R S.465 reference: -25 dB/decade)
    floor_dbi: float = -10.0          # wide-angle floor (front hemisphere), ITU-R S.465: -10 dBi beyond 48 deg
    back_dbi: float = -10.0           # back hemisphere
    name: str = ""
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ evaluation
    @property
    def extent(self):
        nx, ny = self.gain_tab_db.shape
        return (self.x0, self.x0 + (nx - 1) * self.xss, self.y0, self.y0 + (ny - 1) * self.yss)

    def _table(self, dcx, dcy, xp=np):
        """Bilinear in dB inside the table; NaN outside."""
        tab = self.gain_tab_db if xp is np else xp.asarray(self.gain_tab_db)
        nx, ny = self.gain_tab_db.shape
        fx = (dcx - self.x0) / self.xss
        fy = (dcy - self.y0) / self.yss
        inside = (fx >= 0) & (fx <= nx - 1) & (fy >= 0) & (fy <= ny - 1)
        ix = xp.clip(xp.floor(fx).astype(xp.int32), 0, nx - 2)
        iy = xp.clip(xp.floor(fy).astype(xp.int32), 0, ny - 2)
        wx = xp.clip(fx - ix, 0, 1)
        wy = xp.clip(fy - iy, 0, 1)
        g = ((1 - wx) * (1 - wy) * tab[ix, iy] + wx * (1 - wy) * tab[ix + 1, iy]
             + (1 - wx) * wy * tab[ix, iy + 1] + wx * wy * tab[ix + 1, iy + 1])
        return xp.where(inside, g, xp.nan)

    def _envelope(self, r, xp=np):
        env = self.env_ref_db + self.env_slope_db_dec * xp.log10(xp.maximum(r, 1e-6) / self.env_ref_dc)
        return xp.maximum(env, self.floor_dbi)

    def gain_db(self, dcx, dcy, front=None, freq=None, xp=np):
        """Absolute one-way gain (dBi) at direction cosines (dcx, dcy). front: bool array, False for directions
        behind the aperture plane (back lobe). freq: evaluate at this frequency (Hz) instead of freq0."""
        dcx = xp.asarray(dcx, dtype=xp.float64)
        dcy = xp.asarray(dcy, dtype=xp.float64)
        scale = 1.0 if freq is None else float(freq) / self.freq0
        sx, sy = dcx * scale, dcy * scale
        g = self._table(sx, sy, xp)
        r = xp.sqrt(sx * sx + sy * sy)
        g = xp.where(xp.isnan(g), self._envelope(r, xp), g)
        if freq is not None:
            g = g + 20 * np.log10(scale)
        if front is not None:
            g = xp.where(xp.asarray(front), g, self.back_dbi)
        return g

    def gain_rel_db(self, dcx, dcy, front=None, freq=None, xp=np):
        """Gain relative to the boresight peak (dB, 0 on boresight)."""
        return self.gain_db(dcx, dcy, front, freq, xp) - self.peak_dbi

    def footprint_dc(self, rel_db=-3.0):
        """Mean radius (DC) where the one-way pattern first drops to rel_db below peak (on the table cuts)."""
        nx, ny = self.gain_tab_db.shape
        ix = int(np.argmax(self.gain_tab_db.max(1)))
        iy = int(np.argmax(self.gain_tab_db.max(0)))
        out = []
        for cut, step in ((self.gain_tab_db[ix:, iy], self.xss), (self.gain_tab_db[ix::-1, iy], self.xss),
                          (self.gain_tab_db[ix, iy:], self.yss), (self.gain_tab_db[ix, iy::-1], self.yss)):
            k = np.argmax(cut - self.peak_dbi < rel_db)
            out.append(k * step)
        return float(np.mean(out))

    # ------------------------------------------------------------------ constructors
    def _fit_envelope(self):
        """Fit the beyond-table envelope to the mean (power) gain in rings of the outer half of the table."""
        nx, ny = self.gain_tab_db.shape
        X = self.x0 + np.arange(nx)[:, None] * self.xss
        Y = self.y0 + np.arange(ny)[None, :] * self.yss
        R = np.hypot(X, Y)
        rmax = min(abs(self.x0), abs(self.x0 + (nx - 1) * self.xss), abs(self.y0), abs(self.y0 + (ny - 1) * self.yss))
        edges = np.linspace(0.45 * rmax, rmax, 8)
        rc, gm = [], []
        lin = 10 ** (self.gain_tab_db / 10)
        for a, b in zip(edges[:-1], edges[1:]):
            m = (R >= a) & (R < b)
            if m.sum() > 10:
                rc.append(0.5 * (a + b))
                gm.append(10 * np.log10(lin[m].mean()))
        if len(rc) >= 3:
            s, c = np.polyfit(np.log10(rc), gm, 1)
            self.env_slope_db_dec = float(min(s, -25.0))       # never flatter than the ITU-R S.465 envelope
            self.env_ref_dc = float(rmax)
            self.env_ref_db = float(c + s * np.log10(rmax))
        return self

    @classmethod
    def umbra(cls):
        """Umbra-07 measured table shipped with rfecho (tx = rcv)."""
        d = np.load(os.path.join(_DATA, "umbra07_antenna.npz"))
        p = cls(float(d["x0"]), float(d["y0"]), float(d["xss"]), float(d["yss"]),
                d["gain_db"].astype(np.float64), float(d["freq0"]), float(d["gain_db"].max()),
                name="umbra07", meta={"source": str(d["source"])})
        return p._fit_envelope()

    @classmethod
    def circular(cls, diameter_m, freq_hz, efficiency=0.55, taper=1.0, half_extent_dc=None, n=201, name=None):
        """Circular aperture with a (1 - r^2)^taper amplitude taper (taper=0 uniform: -17.6 dB first sidelobe;
        taper=1: -24.6 dB). Tabulated over +-half_extent_dc (default: 4 null-widths) plus the fitted envelope."""
        from scipy.special import j1, jv

        lam = cio.C / freq_hz
        half = half_extent_dc or 4 * 1.22 * lam / diameter_m * 1.25
        ax = np.linspace(-half, half, n)
        X, Y = np.meshgrid(ax, ax, indexing="ij")
        u = np.pi * diameter_m / lam * np.hypot(X, Y)
        u = np.where(u < 1e-9, 1e-9, u)
        if taper == 0:
            f = 2 * j1(u) / u
        else:   # pedestal-free (1-r^2)^p taper: 2^(p+1) (p+1)! J_{p+1}(u) / u^{p+1}
            from math import factorial

            p = int(round(taper))
            f = (2 ** (p + 1)) * factorial(p + 1) * jv(p + 1, u) / u ** (p + 1)
        peak = 10 * np.log10(efficiency * (np.pi * diameter_m / lam) ** 2)
        g = peak + 20 * np.log10(np.maximum(np.abs(f), 1e-6))
        step = ax[1] - ax[0]
        pat = cls(float(ax[0]), float(ax[0]), float(step), float(step), g, float(freq_hz), float(peak),
                  name=name or f"circular_{diameter_m:g}m", meta={"diameter_m": diameter_m, "taper": taper})
        return pat._fit_envelope()

    @classmethod
    def rectangular(cls, lx_m, ly_m, freq_hz, efficiency=0.6, half_extent_dc=None, n=201, name=None):
        """Uniform rectangular aperture (phased-array panel style), sinc x sinc."""
        lam = cio.C / freq_hz
        hx = half_extent_dc or 4 * lam / lx_m * 1.25
        hy = half_extent_dc or 4 * lam / ly_m * 1.25
        h = max(hx, hy)
        ax = np.linspace(-h, h, n)
        X, Y = np.meshgrid(ax, ax, indexing="ij")
        f = np.sinc(lx_m / lam * X) * np.sinc(ly_m / lam * Y)
        peak = 10 * np.log10(efficiency * 4 * np.pi * lx_m * ly_m / lam ** 2)
        g = peak + 20 * np.log10(np.maximum(np.abs(f), 1e-6))
        step = ax[1] - ax[0]
        pat = cls(float(ax[0]), float(ax[0]), float(step), float(step), g, float(freq_hz), float(peak),
                  name=name or f"rect_{lx_m:g}x{ly_m:g}m", meta={"lx_m": lx_m, "ly_m": ly_m})
        return pat._fit_envelope()

    @classmethod
    def from_collect(cls, col, side="tx", fallback="umbra"):
        """Pattern for a collect: its support-array table, else its GainPoly, else `fallback` ('umbra' or an
        AntennaPattern). side: 'tx' or 'rcv'."""
        root = ET.fromstring(col.xml)
        ns = cio._ns(root)
        q = lambda p: cio._q(ns, p)
        apat_id = None
        par = cio._find(root, "Channel/Parameters/Antenna")
        if par is not None:
            e = par.find(q("TxAPATId" if side == "tx" else "RcvAPATId"))
            apat_id = e.text.strip() if e is not None else None
        ant = root.find(q("Antenna"))
        pat_el = None
        if ant is not None:
            for p in ant.findall(q("AntPattern")):
                if apat_id is None or p.find(q("Identifier")).text.strip() == apat_id:
                    pat_el = p
                    break
        if pat_el is not None:
            f0 = float(pat_el.find(q("FreqZero")).text)
            g0_el = pat_el.find(q("GainZero"))
            g0 = float(g0_el.text) if g0_el is not None else 0.0
            arr = pat_el.find(q("Array"))
            gp_id = arr.find(q("AntGPId")) if arr is not None else None
            # 1. support array
            if gp_id is not None and col.support:
                tab = _support_gain_table(root, col.support, gp_id.text.strip())
                if tab is not None:
                    g, x0, y0, xss, yss = tab
                    if g.max() < 20:            # relative table (CPHD standard): add GainZero
                        g = g + g0
                    pat = cls(x0, y0, xss, yss, g, f0, float(g.max()), name=f"{side}:{gp_id.text.strip()}",
                              meta={"source": "support array"})
                    return pat._fit_envelope()
            # 2. GainPoly on a grid over the main lobe and first sidelobes
            gpoly = arr.find(q("GainPoly")) if arr is not None else None
            if gpoly is not None:
                C2 = _poly2d(gpoly, ns)
                lam = cio.C / f0
                h = 0.03 * (0.0306 / lam)
                ax = np.linspace(-h, h, 121)
                X, Y = np.meshgrid(ax, ax, indexing="ij")
                g = g0 + np.polynomial.polynomial.polyval2d(X, Y, C2)
                g = np.maximum(g, g0 - 40)
                pat = cls(float(ax[0]), float(ax[0]), float(ax[1] - ax[0]), float(ax[1] - ax[0]), g, f0, float(g.max()),
                          name=f"{side}:GainPoly", meta={"source": "GainPoly (main lobe only)"})
                pat._fit_envelope()
                return pat
        if isinstance(fallback, AntennaPattern):
            return fallback
        return cls.umbra()


def _poly2d(el, ns):
    o1, o2 = int(el.get("order1")), int(el.get("order2"))
    C2 = np.zeros((o1 + 1, o2 + 1))
    for c in el.findall(cio._q(ns, "Coef")):
        C2[int(c.get("exponent1")), int(c.get("exponent2"))] = float(c.text)
    return C2


def _support_gain_table(root, support, ident):
    ns = cio._ns(root)
    q = lambda p: cio._q(ns, p)
    meta = None
    sa = root.find(q("SupportArray"))
    for e in (list(sa) if sa is not None else []):
        idn = e.find(q("Identifier"))
        if idn is not None and idn.text.strip() == ident:
            meta = e
    dat = None
    for e in root.find(q("Data")).findall(q("SupportArray")):
        if e.find(q("Identifier")).text.strip() == ident:
            dat = e
    if meta is None or dat is None:
        return None
    nr, nc = int(dat.find(q("NumRows")).text), int(dat.find(q("NumCols")).text)
    off = int(dat.find(q("ArrayByteOffset")).text)
    raw = np.frombuffer(support[off:off + nr * nc * 8], dtype=[("g", ">f4"), ("p", ">f4")]).reshape(nr, nc)
    f = lambda t: float(meta.find(q(t)).text)
    return raw["g"].astype(np.float64), f("X0"), f("Y0"), f("XSS"), f("YSS")


# ----------------------------------------------------------------------------------------------- frames
def spotlight_frames(pos, vel, aim):
    """Antenna frames pointing at `aim` (ECEF, (3,) or (P,3)) from positions pos (P,3) with velocities vel (P,3):
    ACZ = unit(aim - pos) (boresight), ACY = velocity component normal to ACZ (along track, as Umbra), ACX = ACY x ACZ.
    Returns acx, acy (P,3)."""
    z = np.asarray(aim, np.float64) - pos
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    y = vel - (vel * z).sum(-1, keepdims=True) * z
    y /= np.linalg.norm(y, axis=-1, keepdims=True)
    x = np.cross(y, z)
    return x, y


def frames(col, pulse_idx=None, side="tx", force_spotlight=False):
    """(pos, acx, acy, acz) for the given pulses. Uses the PVP antenna frame (TxACX/TxACY or RcvACX/RcvACY) when
    present and consistent with the collect (boresight within 1 deg of the SRP; a collect moved with
    regeom.retarget keeps the original ACX/ACY, which then fail this test); otherwise a spotlight frame steered at
    each pulse's SRPPos."""
    sl = slice(None) if pulse_idx is None else pulse_idx
    pv = col.pvp
    P = "Tx" if side == "tx" else "Rcv"
    pos = np.atleast_2d(pv[f"{P}Pos"][sl]).astype(np.float64)
    srp = np.atleast_2d(pv["SRPPos"][sl]).astype(np.float64)
    ok = False
    if not force_spotlight and f"{P}ACX" in pv and f"{P}ACY" in pv:
        acx = np.atleast_2d(pv[f"{P}ACX"][sl]).astype(np.float64)
        acy = np.atleast_2d(pv[f"{P}ACY"][sl]).astype(np.float64)
        acz = np.cross(acx, acy)
        los = srp - pos
        los /= np.linalg.norm(los, axis=1, keepdims=True)
        ok = np.all((acz * los).sum(1) > np.cos(np.radians(1.0))) and np.all(np.isfinite(acx))
    if not ok:
        vel = np.atleast_2d(pv[f"{P}Vel"][sl]).astype(np.float64)
        acx, acy = spotlight_frames(pos, vel, srp)
        acz = np.cross(acx, acy)
    return pos, acx, acy, acz


def direction_cosines(col, pts_ecef, pulse_idx=None, side="tx", xp=np, force_spotlight=False):
    """Direction cosines of pts (K,3) ECEF in the antenna frame for each pulse: (dcx, dcy, front) each (P, K).
    PVP electrical boresight steering (TxEB/RcvEB) is subtracted, so (0, 0) is the beam peak."""
    pos, acx, acy, acz = frames(col, pulse_idx, side, force_spotlight)
    pts = xp.asarray(np.asarray(pts_ecef, np.float64))
    d = pts[None] - xp.asarray(pos)[:, None]
    d /= xp.sqrt((d * d).sum(-1, keepdims=True))
    dcx = (d * xp.asarray(acx)[:, None]).sum(-1)
    dcy = (d * xp.asarray(acy)[:, None]).sum(-1)
    front = (d * xp.asarray(acz)[:, None]).sum(-1) > 0
    P = "Tx" if side == "tx" else "Rcv"
    eb = col.pvp.get(f"{P}EB")
    if eb is not None and not force_spotlight:
        sl = slice(None) if pulse_idx is None else pulse_idx
        eb = np.atleast_2d(eb[sl])
        dcx = dcx - xp.asarray(eb[:, 0])[:, None]
        dcy = dcy - xp.asarray(eb[:, 1])[:, None]
    return dcx, dcy, front


def two_way_gain_db(col, pts_ecef, pulse_idx=None, pat_tx=None, pat_rx=None, xp=np, relative=True):
    """Two-way gain G_tx * G_rcv (dB) toward pts for each pulse, (P, K). relative=True: 0 dB = both on boresight."""
    pat_tx = pat_tx or AntennaPattern.from_collect(col, "tx")
    pat_rx = pat_rx or pat_tx
    fc = col.fxc
    gx = pat_tx.gain_db(*direction_cosines(col, pts_ecef, pulse_idx, "tx", xp), freq=fc, xp=xp)
    gr = pat_rx.gain_db(*direction_cosines(col, pts_ecef, pulse_idx, "rcv", xp), freq=fc, xp=xp)
    g = gx + gr
    if relative:
        g = g - (pat_tx.peak_dbi + pat_rx.peak_dbi + 2 * 20 * np.log10(fc / pat_tx.freq0))
    return g
