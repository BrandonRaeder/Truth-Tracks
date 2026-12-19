"""MIT. GPU (cupy) version of rtsar.Tracer.scatterers: same model, same equations, line for line; only the array library
changes (ray casting stays in Mitsuba / OptiX). rtsar.py stays the CPU reference; g1_validate.py --gpu checks both agree."""
from __future__ import annotations

import math

import cupy as cp
import numpy as np

import rtsar


def _sinc(x):
    return cp.sinc(x / math.pi)


def _fresnel(cos_i, eps, pol):
    s2 = 1 - cos_i ** 2
    root = cp.sqrt(eps - s2 + 0j)
    if pol == 'HH':
        return (cos_i - root) / (cos_i + root)
    return (eps * cos_i - root) / (eps * cos_i + root)


def _plate_field(sigma_h, corr_len, R, pos, seed, n_modes=64):
    rng = np.random.default_rng(seed)
    kv = rng.normal(0.0, 1.0 / corr_len, (n_modes, 3)) * math.sqrt(2.0)     # identical draws to rtsar.plate_field
    ph = rng.uniform(0, 2 * math.pi, n_modes)
    amp = sigma_h * math.sqrt(2.0 / n_modes)
    kv, ph = cp.asarray(kv), cp.asarray(ph)
    R, pos = cp.asarray(np.asarray(R, float)), cp.asarray(np.asarray(pos, float))

    def f(x):
        xb = (x - pos) @ R
        arg = xb @ kv.T + ph
        dh = amp * cp.cos(arg).sum(1)
        gb = -amp * cp.sin(arg) @ kv
        return dh, gb @ R.T
    return f


class TracerGPU(rtsar.Tracer):
    def __init__(self, meshes, fc_hz=9.8e9):
        super().__init__(meshes, fc_hz)
        self._rough_g = {j: _plate_field(*mat[1:]) for j, mat in enumerate(self.mats) if isinstance(mat, tuple) and mat[0] == 'pec_rough'}
        self._is_sea = cp.asarray(np.array([isinstance(m, str) and m == 'sea' for m in self.mats], bool))
        self._tri_sid_g = cp.asarray(self.tri_sid)

    def _cast_g(self, o, d):
        mi, dr = self.mi, self.dr
        o32, d32 = o.astype(cp.float32), d.astype(cp.float32)
        oh, dh = cp.asnumpy(o32), cp.asnumpy(d32)
        ray = mi.Ray3f(mi.Point3f(oh[:, 0], oh[:, 1], oh[:, 2]), mi.Vector3f(dh[:, 0], dh[:, 1], dh[:, 2]))
        si = self.scene.ray_intersect(ray)
        ok = cp.asarray(np.array(si.is_valid(), bool))
        t = cp.asarray(np.array(si.t, np.float64))
        n = cp.asarray(np.stack([np.array(si.n[i], np.float64) for i in range(3)], 1))
        prim = cp.asarray(np.array(si.prim_index, np.int64))
        sid = cp.where(ok, self._tri_sid_g[cp.clip(prim, 0, len(self.tri_sid) - 1)], 0).astype(cp.int16)
        return ok, t, n, sid

    def _occluded_g(self, o, d):
        mi = self.mi
        oh, dh = cp.asnumpy(o.astype(cp.float32)), cp.asnumpy(d.astype(cp.float32))
        ray = mi.Ray3f(mi.Point3f(oh[:, 0], oh[:, 1], oh[:, 2]), mi.Vector3f(dh[:, 0], dh[:, 1], dh[:, 2]))
        return cp.asarray(np.array(self.scene.ray_test(ray), bool))

    def _gamma_g(self, sid, cos_i, pol, sea_rough_m):
        g = cp.full(len(sid), -1.0 + 0j)
        for j, mat in enumerate(self.mats):
            if mat == 'pec' or (isinstance(mat, tuple) and mat[0] == 'pec_rough'):
                continue
            sel = sid == j
            if mat == 'sea':
                g = cp.where(sel, _fresnel(cp.abs(cos_i), self.eps_sea, pol) * cp.exp(-2 * (2 * self.k * sea_rough_m * cp.abs(cos_i)) ** 2), g)
            elif isinstance(mat, tuple) and mat[0] == 'dielectric':
                g = cp.where(sel, _fresnel(cp.abs(cos_i), mat[1], pol), g)
        return g

    def scatterers(self, d, ds=0.1, max_bounces=3, pol='VV', sea_rough_m=0.0, extent=None, min_amp=0.0, sea_mss=0.0, seed=0, mirror_z=0.0):
        rs = cp.random.RandomState(seed)
        d, e1, e2 = rtsar.basis(np.asarray(d, np.float64))
        corners = []
        for (lo, hi), mat in zip(self._bounds, self.mats):
            if mat == 'sea':
                continue
            corners += [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        corners = np.array(corners)
        if 'sea' in self.mats:
            corners = np.vstack([corners, corners * np.array([1.0, 1.0, -1.0]) + np.array([0.0, 0.0, 2 * mirror_z])])
        u, v = corners @ e1, corners @ e2
        ext = (u.min() - ds, u.max() + ds, v.min() - ds, v.max() + ds)
        z0 = (corners @ d).min() - 50.0
        uu = cp.arange(ext[0] + ds / 2, ext[1], ds)
        vv = cp.arange(ext[2] + ds / 2, ext[3], ds)
        U, V = cp.meshgrid(uu, vv)
        U, V = U.ravel(), V.ravel()
        dg, e1g, e2g = cp.asarray(d), cp.asarray(e1), cp.asarray(e2)
        o = U[:, None] * e1g + V[:, None] * e2g + z0 * dg
        nr = len(U)
        dirs = cp.tile(dg, (nr, 1))
        E1 = cp.tile(e1g, (nr, 1))
        E2 = cp.tile(e2g, (nr, 1))
        G = cp.ones(nr, cp.complex128)
        seg = cp.zeros(nr)
        x1 = cp.zeros_like(o)
        P, A, NB, SID = [], [], [], []
        alive = cp.arange(nr)
        for b in range(1, max_bounces + 1):
            ok, t, n, sid = self._cast_g(o[alive], dirs[alive])
            alive, t, n, sid = alive[ok], t[ok], n[ok], sid[ok]
            if not len(alive):
                break
            din = dirs[alive]
            x = o[alive] + t[:, None] * din
            cosd = cp.sum(n * din, 1)
            n = cp.where(cosd[:, None] > 0, -n, n)
            is_sea = self._is_sea[sid] if len(self.mats) > 1 else cp.zeros(len(alive), bool)
            if sea_mss > 0 and bool(is_sea.any()):
                sl = rs.normal(0.0, math.sqrt(sea_mss / 2), (len(alive), 2))
                nn_ = n + cp.concatenate([sl, cp.zeros((len(alive), 1))], 1) * cp.sign(n[:, 2:3])
                nn_ = nn_ / cp.linalg.norm(nn_, axis=1)[:, None]
                n = cp.where(is_sea[:, None], nn_, n)
            dh = cp.zeros(len(alive))
            for j_, rf in self._rough_g.items():
                hit = sid == j_
                if bool(hit.any()):
                    idx = cp.nonzero(hit)[0]
                    h_, gw = rf(x[idx])
                    ni_ = n[idx]
                    gt = gw - cp.sum(gw * ni_, 1)[:, None] * ni_
                    nn_ = ni_ - gt
                    n[idx] = nn_ / cp.linalg.norm(nn_, axis=1)[:, None]
                    dh[idx] = h_
            cosd = cp.sum(n * din, 1)
            n = cp.where(cosd[:, None] > 0, -n, n)
            cosd = -cp.abs(cosd)
            if b == 1:
                x1[alive] = x
            else:
                seg[alive] += t
            if b == 1:
                back_ok = cp.ones(len(alive), bool)
            else:
                back_ok = ~self._occluded_g(x + n * 1e-3, cp.tile(-dg, (len(alive), 1)))
            add = back_ok & ~(is_sea & (b == 1))
            i = cp.nonzero(add)[0]
            if len(i):
                dini, ni = din[i], n[i]
                q = self.k * (dini + dg)
                cin = cp.abs(cosd[i])
                ndin = cp.sum(ni * dini, 1)

                def proj(e):
                    return e - (cp.sum(ni * e, 1) / ndin)[:, None] * dini
                e1p, e2p = proj(E1[alive[i]]) * ds, proj(E2[alive[i]]) * ds
                f = cp.abs(cp.sum(ni * (dini + dg), 1)) / 2
                afp = ds * ds / cp.maximum(cin, 1e-6)
                cos_h = cp.abs(cp.sum(ni * (dini + dg), 1)) / cp.maximum(cp.linalg.norm(dini + dg, axis=1), 1e-9)
                g_self = self._gamma_g(sid[i], cos_h, pol, sea_rough_m)
                amp = (1j / self.lam) * f * afp * _sinc(cp.sum(q * e1p, 1) / 2) * _sinc(cp.sum(q * e2p, 1) / 2) * G[alive[i]] * (-g_self)
                amp = amp * cp.exp(1j * self.k * dh[i] * (cin + cp.abs(ni @ dg)))
                xa = x1[alive[i]]
                pt = 0.5 * (xa + x[i])
                along = 0.5 * (xa @ dg + x[i] @ dg + seg[alive[i]])
                pt = pt + (along - pt @ dg)[:, None] * dg
                keep = cp.abs(amp) > min_amp
                P.append(pt[keep])
                A.append(amp[keep])
                NB.append(cp.full(int(keep.sum()), b, cp.int8))
                SID.append(sid[i][keep])
            g = self._gamma_g(sid, cp.abs(cosd), pol, sea_rough_m)
            G[alive] *= g * cp.exp(1j * 2 * self.k * dh * cp.abs(cosd))
            ndn = cp.sum(din * n, 1)[:, None]
            dirs[alive] = din - 2 * ndn * n
            E1a, E2a = E1[alive], E2[alive]
            E1[alive] = E1a - 2 * cp.sum(E1a * n, 1)[:, None] * n
            E2[alive] = E2a - 2 * cp.sum(E2a * n, 1)[:, None] * n
            o[alive] = x + n * 1e-3
        cat = lambda L_, z: cp.concatenate(L_) if L_ else z  # noqa: E731
        return dict(p=cat(P, cp.zeros((0, 3))), a=cat(A, cp.zeros(0, cp.complex128)), nb=cat(NB, cp.zeros(0, cp.int8)),
                    sid=cat(SID, cp.zeros(0, cp.int16)), n_rays=nr, ds=ds, d=d)

    def rcs(self, sc, d=None):
        d = sc['d'] if d is None else d
        s = cp.sum(sc['a'] * cp.exp(1j * 2 * self.k * (sc['p'] @ cp.asarray(d))))
        return float(4 * math.pi * abs(complex(s)) ** 2)

    @staticmethod
    def to_numpy(sc):
        return {k: (cp.asnumpy(v) if isinstance(v, cp.ndarray) else v) for k, v in sc.items()}
