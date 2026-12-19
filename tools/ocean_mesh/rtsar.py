"""MIT. Radar returns of triangle meshes by shooting and bouncing rays (SBR) with physical-optics (PO) ray-tube integration.

Model (X-band, far field, plane-wave incidence per look direction; see docs in tools/ocean_mesh/README.md):
 * Rays are shot on a square grid of spacing ds in the plane perpendicular to the propagation direction d (radar -> scene).
 * At every hit the facet's PO return toward the radar is added, integrated EXACTLY over the ray tube's footprint on the (flat)
   facet: a = (j / lambda) * f * A_fp * sinc(q.e1'/2) * sinc(q.e2'/2) * Gamma_path,  q = k (d_in + d), f = |n.(d_in + d)| / 2,
   A_fp = ds^2 / |n.d_in|, e1', e2' = tube edges projected along d_in onto the facet. For a flat plate the tube sum equals the PO
   plate integral at any ds (single bounce: a = (j/lambda) ds^2 sinc sinc), so specular flashes and their angular width come out of
   the geometry, not from a model. Monostatic RCS = 4 pi |sum_k a_k exp(j 2 k d.p_k)|^2.
 * The ray then continues in the specular direction (up to max_bounces); a later-bounce return counts only if the way back to the
   radar is clear (shadow ray). Gamma: PEC = -1 per bounce; sea = Fresnel (sea water, VV / HH) x coherent roughness loss.
 * Each return becomes a point scatterer at the equivalent position p: across the line of sight the mean of first and last hit,
   along it so that 2 d.p = d.x1 + d.xN + sum of the inter-bounce segments (two-way path). Sea-first-bounce backscatter is NOT
   added here (that is the sea clutter model's job); sea specular legs are (hull-sea double / triple bounce).
Limits stated, not hidden: no edge diffraction (PTD) or creeping waves, scalar PO (polarisation only through Gamma), PEC metal
for all steel parts.
"""
from __future__ import annotations

import math

import numpy as np

C0 = 299_792_458.0


def sinc(x):
    return np.sinc(x / np.pi)    # sin(x) / x


def fresnel(cos_i, eps, pol):
    """reflection coefficient of a smooth dielectric half-space for incidence cosine cos_i (complex eps)"""
    s2 = 1 - cos_i ** 2
    root = np.sqrt(eps - s2 + 0j)
    if pol == 'HH':
        return (cos_i - root) / (cos_i + root)
    return (eps * cos_i - root) / (eps * cos_i + root)


def sea_eps_x(temp_c=15.0, sal=35.0, f_hz=9.8e9):
    """sea water permittivity at X band, Klein-Swift / Meissner-Wentz style Debye fit (single Debye, adequate at 10 GHz)"""
    eps_s = 87.134 - 1.949e-1 * temp_c - 1.276e-2 * temp_c ** 2 + 2.491e-4 * temp_c ** 3
    eps_s *= 1.0 + 1.613e-5 * sal * temp_c - 3.656e-3 * sal + 3.21e-5 * sal ** 2 - 4.232e-7 * sal ** 3
    tau = 1.768e-11 - 6.086e-13 * temp_c + 1.104e-14 * temp_c ** 2 - 8.111e-17 * temp_c ** 3
    sigma = sal * (0.182521 - 1.46192e-3 * sal + 2.09324e-5 * sal ** 2 - 1.28205e-7 * sal ** 3) * math.exp(-0.0207 * (25 - temp_c))
    w = 2 * math.pi * f_hz
    return 4.9 + (eps_s - 4.9) / (1 + 1j * w * tau) - 1j * sigma / (w * 8.854e-12)


def basis(d):
    d = d / np.linalg.norm(d)
    a = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    return d, e1, e2


def plate_field(sigma_h, corr_len, R, pos, seed, n_modes=64):
    """Smooth random height deviation of steel plating (Gaussian random field by random Fourier modes, Gaussian spectrum of
    correlation length corr_len), fixed in the hull's body frame so it moves with the ship. R: body -> ENU (3x3), pos: ENU origin.
    Returns f(x_enu) -> (dh (M,), grad_enu (M,3))."""
    rng = np.random.default_rng(seed)
    kv = rng.normal(0.0, 1.0 / corr_len, (n_modes, 3)) * math.sqrt(2.0)
    ph = rng.uniform(0, 2 * math.pi, n_modes)
    amp = sigma_h * math.sqrt(2.0 / n_modes)
    R = np.asarray(R, float)
    pos = np.asarray(pos, float)

    def f(x):
        xb = (np.asarray(x) - pos) @ R
        arg = xb @ kv.T + ph
        dh = amp * np.cos(arg).sum(1)
        gb = -amp * np.sin(arg) @ kv
        return dh, gb @ R.T
    return f


class Tracer:
    """meshes: list of (verts (N,3) float, tris (M,3) int, material) with material 'pec', 'sea' or ('dielectric', eps)."""

    def __init__(self, meshes, fc_hz=9.8e9):
        import mitsuba as mi
        if mi.variant() is None:
            mi.set_variant('cuda_ad_mono')
        import drjit as dr
        self.mi, self.dr = mi, dr
        self.lam = C0 / fc_hz
        self.k = 2 * math.pi / self.lam
        self.mats = []
        self._bounds = []
        V, T, S, off = [], [], [], 0
        for i, (v, t, mat) in enumerate(meshes):     # one merged mesh; material per triangle via the primitive index
            V.append(np.asarray(v, np.float64))
            T.append(np.asarray(t, np.int64) + off)
            S.append(np.full(len(t), i, np.int16))
            off += len(v)
            self.mats.append(mat)
            self._bounds.append((np.min(v, 0), np.max(v, 0)))
        V, T = np.vstack(V), np.vstack(T)
        self.tri_sid = np.concatenate(S)
        m = mi.Mesh('all', vertex_count=len(V), face_count=len(T), has_vertex_normals=False, has_vertex_texcoords=False)
        p = mi.traverse(m)
        p['vertex_positions'] = mi.Float(np.ascontiguousarray(V, np.float32).ravel())
        p['faces'] = mi.UInt32(np.ascontiguousarray(T, np.uint32).ravel())
        p.update()
        self.scene = mi.load_dict({'type': 'scene', 'all': m})
        self.eps_sea = sea_eps_x(f_hz=fc_hz)
        self._rough = {}
        for j, mat in enumerate(self.mats):
            if isinstance(mat, tuple) and mat[0] == 'pec_rough':
                self._rough[j] = plate_field(*mat[1:])

    def _cast(self, o, d):
        mi, dr = self.mi, self.dr
        o32, d32 = np.ascontiguousarray(o, np.float32), np.ascontiguousarray(d, np.float32)
        ray = mi.Ray3f(mi.Point3f(o32[:, 0], o32[:, 1], o32[:, 2]), mi.Vector3f(d32[:, 0], d32[:, 1], d32[:, 2]))
        si = self.scene.ray_intersect(ray)
        ok = np.array(si.is_valid(), bool)
        t = np.array(si.t, np.float64)
        n = np.stack([np.array(si.n[i], np.float64) for i in range(3)], 1)
        prim = np.array(si.prim_index, np.int64)
        sid = np.where(ok, self.tri_sid[np.clip(prim, 0, len(self.tri_sid) - 1)], 0).astype(np.int16)
        return ok, t, n, sid

    def _occluded(self, o, d):
        mi = self.mi
        o32, d32 = np.ascontiguousarray(o, np.float32), np.ascontiguousarray(d, np.float32)
        ray = mi.Ray3f(mi.Point3f(o32[:, 0], o32[:, 1], o32[:, 2]), mi.Vector3f(d32[:, 0], d32[:, 1], d32[:, 2]))
        return np.array(self.scene.ray_test(ray), bool)

    def gamma(self, sid, cos_i, pol, sea_rough_m):
        g = np.full(len(sid), -1.0 + 0j)
        for j, mat in enumerate(self.mats):
            sel = sid == j
            if not sel.any() or mat == 'pec' or (isinstance(mat, tuple) and mat[0] == 'pec_rough'):
                continue
            if mat == 'sea':
                g[sel] = fresnel(np.abs(cos_i[sel]), self.eps_sea, pol) * np.exp(-2 * (2 * self.k * sea_rough_m * np.abs(cos_i[sel])) ** 2)
            elif isinstance(mat, tuple) and mat[0] == 'dielectric':
                g[sel] = fresnel(np.abs(cos_i[sel]), mat[1], pol)
        return g

    def scatterers(self, d, ds=0.1, max_bounces=3, pol='VV', sea_rough_m=0.0, extent=None, min_amp=0.0, sea_mss=0.0, seed=0, mirror_z=0.0):
        """d: propagation direction (radar -> scene). Returns dict(p (K,3), a (K,) complex [m], nb (K,) bounce count, sid)."""
        rng = np.random.default_rng(seed)
        d, e1, e2 = basis(np.asarray(d, np.float64))
        if extent is None:     # bounds of every non-sea mesh, projected on the tube plane
            corners = []
            for (lo, hi), mat in zip(self._bounds, self.mats):
                if mat == 'sea':
                    continue
                corners += [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            corners = np.array(corners)
            if 'sea' in self.mats:      # rays that hit the sea first and then the hull aim at the hull's mirror image below z = 0
                corners = np.vstack([corners, corners * np.array([1.0, 1.0, -1.0]) + np.array([0.0, 0.0, 2 * mirror_z])])
            u, v = corners @ e1, corners @ e2
            extent = (u.min() - ds, u.max() + ds, v.min() - ds, v.max() + ds)
            back = corners @ d
            z0 = back.min() - 50.0
        else:
            z0 = extent[4]
            extent = extent[:4]
        uu = np.arange(extent[0] + ds / 2, extent[1], ds)
        vv = np.arange(extent[2] + ds / 2, extent[3], ds)
        U, V = np.meshgrid(uu, vv)
        U, V = U.ravel(), V.ravel()
        o = U[:, None] * e1 + V[:, None] * e2 + z0 * d
        dirs = np.broadcast_to(d, o.shape).copy()
        E1 = np.broadcast_to(e1, o.shape).copy()      # tube edge vectors (unit), carried through reflections
        E2 = np.broadcast_to(e2, o.shape).copy()
        G = np.ones(len(o), complex)                  # product of reflection coefficients so far
        seg = np.zeros(len(o))                        # sum of inter-bounce segment lengths
        x1 = None
        first_sea = None
        P, A, NB, SID = [], [], [], []
        alive = np.arange(len(o))
        for b in range(1, max_bounces + 1):
            ok, t, n, sid = self._cast(o[alive], dirs[alive])
            alive, t, n, sid = alive[ok], t[ok], n[ok], sid[ok]
            if not len(alive):
                break
            din = dirs[alive]
            x = o[alive] + t[:, None] * din
            cosd = np.sum(n * din, 1)
            n = np.where(cosd[:, None] > 0, -n, n)       # facet normal facing the incoming ray
            if sea_mss > 0 and len(self.mats) > 1:      # unresolved (sub-mesh) sea slopes: random facet tilt per ray (Cox-Munk share below the mesh scale)
                sea_hit = np.array([self.mats[s_] == 'sea' for s_ in range(len(self.mats))])[sid]
                if sea_hit.any():
                    k_ = int(sea_hit.sum())
                    sl = rng.normal(0.0, math.sqrt(sea_mss / 2), (k_, 2))
                    nn_ = n[sea_hit] + np.c_[sl, np.zeros(k_)] * np.sign(n[sea_hit][:, 2:3])
                    n[sea_hit] = nn_ / np.linalg.norm(nn_, axis=1)[:, None]
            dh = np.zeros(len(alive))
            for j_, rf in self._rough.items():         # steel plate unfairness (IACS Rec. 47): height deviation and tilt of the plating
                hit = sid == j_
                if hit.any():
                    h_, gw = rf(x[hit])
                    gt = gw - np.sum(gw * n[hit], 1)[:, None] * n[hit]
                    nn_ = n[hit] - gt
                    n[hit] = nn_ / np.linalg.norm(nn_, axis=1)[:, None]
                    dh[hit] = h_
            cosd = np.sum(n * din, 1)
            n = np.where(cosd[:, None] > 0, -n, n)
            cosd = -np.abs(cosd)
            if b == 1:
                x1 = np.zeros_like(o)
                x1[alive] = x
                first_sea = np.zeros(len(o), bool)
                first_sea[alive] = np.array([self.mats[s] == 'sea' for s in sid]) if len(self.mats) > 1 else False
            else:
                seg[alive] += t
            # PO return toward the radar from this facet
            back_ok = np.ones(len(alive), bool) if b == 1 else ~self._occluded(x + n * 1e-3, np.broadcast_to(-d, x.shape))
            is_sea = np.array([self.mats[s] == 'sea' for s in sid]) if len(self.mats) > 1 else np.zeros(len(alive), bool)
            add = back_ok & ~(is_sea & (b == 1))
            if add.any():
                i = np.nonzero(add)[0]
                q = self.k * (din[i] + d)
                ni = n[i]
                cin = np.abs(cosd[i])
                def proj(e):
                    return e - (np.sum(ni * e, 1) / np.sum(ni * din[i], 1))[:, None] * din[i]
                e1p, e2p = proj(E1[alive[i]]) * ds, proj(E2[alive[i]]) * ds
                f = np.abs(np.sum(ni * (din[i] + d), 1)) / 2
                afp = ds * ds / np.maximum(cin, 1e-6)
                # this facet's own reflection coefficient at the bistatic half-angle
                cos_h = np.abs(np.sum(ni * (din[i] + d), 1)) / np.maximum(np.linalg.norm(din[i] + d, axis=1), 1e-9)   # specular half-vector of incident din and scattered -d
                g_self = self.gamma(sid[i], cos_h, pol, sea_rough_m)
                amp = (1j / self.lam) * f * afp * sinc(np.sum(q * e1p, 1) / 2) * sinc(np.sum(q * e2p, 1) / 2) * G[alive[i]] * (-g_self)
                amp = amp * np.exp(1j * self.k * dh[i] * (cin + np.abs(np.sum(ni * d, 1))))
                xa = x1[alive[i]]
                pt = 0.5 * (xa + x[i])
                along = 0.5 * (xa @ d + x[i] @ d + seg[alive[i]])
                pt = pt + (along - pt @ d)[:, None] * d
                keep = np.abs(amp) > min_amp
                P.append(pt[keep])
                A.append(amp[keep])
                NB.append(np.full(int(keep.sum()), b, np.int8))
                SID.append(sid[i][keep])
            # reflect and continue
            g = self.gamma(sid, np.abs(cosd), pol, sea_rough_m)
            G[alive] *= g * np.exp(1j * 2 * self.k * dh * np.abs(cosd))
            dref = din - 2 * np.sum(din * n, 1)[:, None] * n
            def refl(e):
                return e - 2 * np.sum(e * n, 1)[:, None] * n
            E1[alive], E2[alive] = refl(E1[alive]), refl(E2[alive])
            dirs[alive] = dref
            o[alive] = x + n * 1e-3
        out = dict(p=np.concatenate(P) if P else np.zeros((0, 3)), a=np.concatenate(A) if A else np.zeros(0, complex),
                   nb=np.concatenate(NB) if NB else np.zeros(0, np.int8), sid=np.concatenate(SID) if SID else np.zeros(0, np.int16),
                   n_rays=len(U), ds=ds, d=d)
        return out

    def rcs(self, sc, d=None):
        d = sc['d'] if d is None else d
        s = np.sum(sc['a'] * np.exp(1j * 2 * self.k * (sc['p'] @ d)))
        return 4 * math.pi * abs(s) ** 2
