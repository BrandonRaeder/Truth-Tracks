"""Radar shadows of moving bodies on the static scene.

A static scatterer is in a body's shadow on a pulse when its line of sight to the antenna passes through the body.
ShadowedMovers wraps a MoverSet for synth_fx: besides the bodies' own scatterers it returns, on every pulse, the
static scatterers near the bodies' shadow paths with amplitude -a where they are shadowed and 0 elsewhere. Summed
with the static scene's echo (synthesised once, without movers) this removes the shadowed returns pulse by pulse.

Shadow test per pulse: the bodies' surface samples (all of them, front and back facing, of actors in the scene)
and the candidate static points are projected onto the plane normal to the line of sight u (antenna minus scene
centre). A raster on that plane keeps the largest u-coordinate (closest to the antenna) of any body sample per
cell; a static point is shadowed when a body sample in its cell is closer to the antenna than it
is by more than `clear_m`. One u per pulse for the whole scene: over a 1.4 km scene at ~600 km the line of sight
turns by ~2 mrad, which moves a shadow cast from height h by ~2e-3 h (0.3 m from 150 m).

Candidates are chosen once: static points within reach of the shadow rays of each actor over the collect.
"""
from __future__ import annotations

import threading

import numpy as np


def _scatter_max(xp, a, idx, v):
    if xp is np:
        np.maximum.at(a, idx, v)
    else:
        import cupyx

        cupyx.scatter_max(a, idx, v)


def actor_radii(movers):
    """(A,) bounding radius of each actor about its pivot [m] (rotor discs included)."""
    dev = movers.device_arrays(np)
    tm = 0.5 * (movers.times[0] + movers.times[-1])
    p, _ = movers.sample_frames(np, dev, tm, np.eye(3), np.zeros(3), normals=False)
    _, T = movers.actor_pose(tm)
    act = movers._body_actor[movers.body]
    r = np.zeros(movers.pos.shape[0])
    np.maximum.at(r, act, np.linalg.norm(p - T[act], axis=1))
    return r


def select_candidates(movers, static_enu, tx_enu, t_pulse, max_points=None):
    """Indices of static points (ENU (M,3)) that any actor's shadow can reach during the pulses (antenna ENU
    positions tx_enu (N,3) at mover times t_pulse (N,))."""
    from scipy.spatial import cKDTree

    tree = cKDTree(static_enu)
    zlo = float(static_enu[:, 2].min()) - 2.0
    radii = actor_radii(movers)
    keep = np.zeros(len(static_enu), bool)
    for a in range(movers.pos.shape[0]):
        r = radii[a] + 0.5
        v =np.linalg.norm(np.diff(movers.pos[a], axis=0), axis=1).max() / max(np.diff(movers.times).min(), 1e-6)
        n = int(np.clip((t_pulse[-1] - t_pulse[0]) * max(v, 1.0) / (0.5 * r) + 2, 2, 20000))
        tk = np.linspace(t_pulse[0], t_pulse[-1], n)
        P, _ = movers.actor_track(a, tk)
        if movers.active is not None:
            on = np.array([movers.actor_active(t)[a] for t in tk])
            if not on.any():
                continue
            P, tk = P[on], tk[on]
        tx = np.stack([np.interp(tk, t_pulse, tx_enu[:, i]) for i in range(3)], 1)
        u = tx - P
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        s_max = np.maximum((P[:, 2] + r - zlo) / np.maximum(u[:, 2], 0.05), 0.0)
        ds = 0.5 * r
        q = [P[k] - np.outer(np.arange(0.0, s_max[k] + ds, ds), u[k]) for k in range(len(P))]
        for idx in tree.query_ball_point(np.concatenate(q), 1.15 * r + 0.5):
            keep[idx] = True
    sel = np.flatnonzero(keep)
    if max_points is not None and len(sel) > max_points:
        raise ValueError(f"{len(sel):,} shadow candidates exceed max_points={max_points:,}")
    return sel


class ShadowedMovers:
    """MoverSet plus the shadows its bodies cast on the static scatterers, in the interface synth_fx uses for
    movers (len, device_arrays, scatterers).

    movers: MoverSet; static_ecef/static_amps: the static scene's scatterers (the same ones synthesised for the
    static echo); scene: ScenePack of the mover ENU frame; collect: the collect the movers are synthesised on;
    mover_t0: mover time of its first pulse. cell_m: shadow raster cell (default: 1.15 x the mover sample spacing,
    so every cell inside a body's silhouette holds a sample); reach: also look this many cells around (0: own cell);
    clear_m: how much closer to the antenna a body sample must be than a static point to shadow it."""

    def __init__(self, movers, static_ecef, static_amps, scene, collect, mover_t0=0.0, cell_m=None, reach=0,
                 clear_m=0.3, progress=True):
        import time

        t0 = time.perf_counter()
        self.movers = movers
        B = np.asarray(scene.enu_basis, np.float64)
        O = np.asarray(scene.origin_ecef, np.float64)
        static_ecef = np.asarray(static_ecef, np.float64)
        enu = (static_ecef - O) @ B.T
        tx_enu = (np.asarray(collect.pvp["TxPos"], np.float64) - O) @ B.T
        t_p = np.asarray(collect.pvp["TxTime"], np.float64) - float(collect.pvp["TxTime"][0]) + float(mover_t0)
        sel = select_candidates(movers, enu, tx_enu, t_p) if len(movers) and len(enu) else np.zeros(0, np.int64)
        self.sel = sel                                       # indices into the static scatterers
        self.cand_rel = static_ecef[sel] - O                 # ECEF relative to the scene origin
        self.cand_amp = np.asarray(static_amps)[sel].astype(np.complex128)
        self.cell = float(cell_m or max(0.3, 1.15 * np.sqrt(movers.area)))
        self.reach = int(reach)
        self._tls = threading.local()       # CPU synth runs pulses in threads: one raster per thread
        self.clear = float(clear_m)
        # raster size: projected extent of the candidates over the collect (first/middle/last pulse), plus margin
        ext = np.zeros(2)
        for p in (0, len(t_p) // 2, len(t_p) - 1):
            ea, eb, _ = self._basis(tx_enu[p] @ B)
            g = self.cand_rel @ np.stack([ea, eb], 1) if len(sel) else np.zeros((1, 2))
            ext = np.maximum(ext, g.max(0) - g.min(0))
        self.shape = tuple(int(x) for x in np.ceil(ext / self.cell) + 8)
        self.info = dict(shadow_candidates=int(len(sel)), shadow_raster=list(self.shape),
                         shadow_select_s=round(time.perf_counter() - t0, 1))
        if progress:
            print(f"  mover shadows: {len(sel):,} candidate static points, raster {self.shape}, "
                  f"{self.info['shadow_select_s']}s", flush=True)

    @staticmethod
    def _basis(u):
        u = np.asarray(u, np.float64)
        u = u / np.linalg.norm(u)
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        ea = np.cross(ref, u)
        ea /= np.linalg.norm(ea)
        return ea, np.cross(u, ea), u

    def __len__(self):
        return len(self.movers) + len(self.cand_amp)

    def __getattr__(self, k):                  # actor_track, actors, ... of the wrapped set
        return getattr(self.__dict__["movers"], k)

    def device_arrays(self, xp, band="X", pol="VV"):
        return dict(m=self.movers.device_arrays(xp, band, pol), cand=xp.asarray(self.cand_rel),
                    amp=xp.asarray(self.cand_amp), sample_actor=xp.asarray(self.movers._body_actor[self.movers.body]),
                    ras=None if xp is np else xp.full(self.shape[0] * self.shape[1], -np.inf, xp.float64))

    def shadow_mask(self, xp, dev, t, tx_local, enu_to_local, origin_local):
        """(Nc,) bool: candidate static points shadowed at time t."""
        nc = len(self.cand_amp)
        if nc == 0:
            return xp.zeros(0, bool)
        on = xp.asarray(self.movers.actor_active(t))[dev["sample_actor"]]
        p, _ = self.movers.sample_frames(xp, dev["m"], t, enu_to_local, origin_local, normals=False)
        p = p[on]
        if len(p) == 0:
            return xp.zeros(nc, bool)
        o = np.asarray(origin_local, np.float64)
        ea, eb, u = self._basis(np.asarray(tx_local, np.float64) - o)
        W = xp.asarray(np.stack([ea, eb, u], 1))
        g = (dev["cand"] + xp.asarray(o)) @ W
        q = p @ W
        lo = g[:, :2].min(axis=0) - 4 * self.cell
        na, nb = self.shape
        gi = xp.floor((g[:, :2] - lo) / self.cell).astype(xp.int64)
        qi = xp.floor((q[:, :2] - lo) / self.cell).astype(xp.int64)
        inr = (qi[:, 0] >= 0) & (qi[:, 0] < na) & (qi[:, 1] >= 0) & (qi[:, 1] < nb)
        flat = qi[inr, 0] * nb + qi[inr, 1]
        if xp is np:
            ras = getattr(self._tls, "ras", None)
            if ras is None:
                ras = self._tls.ras = np.full(na * nb, -np.inf)
        else:
            ras = dev["ras"]                    # GPU synth runs pulses one after another
        _scatter_max(xp, ras, flat, q[inr, 2])
        top = xp.full(nc, -np.inf)
        rr = range(-self.reach, self.reach + 1)
        for da in rr:
            for db in rr:
                ia = xp.clip(gi[:, 0] + da, 0, na - 1)
                ib = xp.clip(gi[:, 1] + db, 0, nb - 1)
                top = xp.maximum(top, ras[ia * nb + ib])
        ras[flat] = -np.inf                     # reset only the cells written this pulse
        return top > g[:, 2] + self.clear

    def scatterers(self, xp, dev, t, tx_local, enu_to_local, origin_local):
        mp, ma = self.movers.scatterers(xp, dev["m"], t, tx_local, enu_to_local, origin_local)
        if len(self.cand_amp) == 0:
            return mp, ma
        m = self.shadow_mask(xp, dev, t, tx_local, enu_to_local, origin_local)
        gp = dev["cand"] + xp.asarray(np.asarray(origin_local, np.float64))
        return xp.concatenate([mp, gp]), xp.concatenate([ma.astype(xp.complex128), -dev["amp"] * m])
