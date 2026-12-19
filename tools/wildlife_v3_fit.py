"""MIT. Wildlife v3 rig fit: drive a prepared third-party animal mesh with the procedural wildlife v1/v2 skeleton, gaits and clips.

Input : Saved/AssetStaging/wildlife_v3/src/<key>/{lo.npz, albedo.png, normal.png, prep.json} (tools/prepare_wildlife_v3_blender.py)
Output: Saved/AssetStaging/wildlife_v3/fit/<key>.npz (+ <key>_fit.json, textures) consumed by tools/bake_wildlife_v3_blender.py.

Method (nothing keyed by scene or location; per-asset data only = data/assets/wildlife_v3/sources_v3.json; docs/WILDLIFE_V3.md):
  Quadrupeds (fit_model)
  1. Scale: uniform, to the procedural model of the same key (length x height geometric mean), so sizes, strides and clip timings
     stay those of the validated procedural model. Body axis from the four ground contacts.
  2. Legs: connected components of thin horizontal bands tracked up from the ground contacts (leg_columns); joints on the column
     centre lines at the procedural joint heights, procedural offsets above the column tops (fit_quadruped_legs).
  3. Trunk / neck / head / tail: per-axis bbox alignment + non-rigid Coherent Point Drift (Myronenko & Song 2010) of the exterior
     procedural surface; joints by the affine map (heights about the ground), head translated with the registered head, neck blended.
  4. Skin weights: bone heat (Baran & Popovic 2007) on the welded source mesh with part-local bone segments as the visibility proxy;
     hoof / paw contact patches on the foot bones.
  5. Rest stance: IK re-pose to a square stance (toe pivots mirrored at the pair means, raised feet lowered) -> new bind; head
     effector markers on the source head; non-foot ground penetrations clamped to 5 mm.
  6. The unchanged procedural clips are solved on the fitted skeleton; source vertices linear-blend skinned.
  Birds (fit_bird_hybrid, default): the fitted source bird (spread-wing scan / model, wings re-posed level, procedural wing weights by
  normalised span / chord) for the flight clips and the procedural bird for the ground clips, in one mesh (the unused one collapsed to
  its body joint per frame). fit_bird_mesh alone ('mode': 'fold') folds the source wing with procedural feather blades;
  fit_bird ('mode': 'plumage') only transfers the plumage onto the procedural bird. Both looked worse and are kept for reference.
  Checks (validate): finite; planted-foot contact (locomotion / standing / grazing clips) <= 2 cm; ground penetration >= -2 cm;
  measured stride = clip stride (<= 3 %); per-clip foot slide p95 <= 5 cm.
  Textures (build_textures): variant 0 = the baked source albedo (named by 'variant0'); other procedural colour variants re-coloured
  through the registration correspondence: 'ratio' (luminance ratio + procedural chroma) or 'detail' (procedural colour x source
  band-pass detail, for patterned sources). Mask: R roughness, G sheen, B 1. Per-frame tangent frames (VAT_T) for the normal map.

Usage: .venv/Scripts/python.exe tools/wildlife_v3_fit.py <key> [<key> ...] [--plot]
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')  # LAPACK solves are 100x slower with 24 threads on a busy machine
import numpy as np  # noqa: E402
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import wildlife_bodies_v1 as wb  # noqa: E402
import wildlife_bodies_v2  # noqa: E402,F401  (registers the v2 models)

STAGE = ROOT / 'Saved/AssetStaging/wildlife_v3'
CFG = ROOT / 'data/assets/wildlife_v3/sources_v3.json'
FOOT_SLIDE_P95_MAX_M = .05


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def srgb2lin(c): c = np.asarray(c, np.float64); return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def lin2srgb(c): c = np.clip(c, 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


# ================================================================================================ geometry helpers
def vertex_normals(P, F, weld):
    return wb.vertex_normals(P, F, weld)


def adjacency(F, weld, n):
    """Sparse row-normalised adjacency over welded vertices (seam duplicates share neighbours)."""
    from scipy import sparse
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    w = weld[e]
    g = int(weld.max()) + 1
    A = sparse.coo_matrix((np.ones(len(w) * 2), (np.concatenate([w[:, 0], w[:, 1]]), np.concatenate([w[:, 1], w[:, 0]]))), shape=(g, g)).tocsr()
    A.data[:] = 1.
    deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    return sparse.diags(1. / deg) @ A


def tangents(P, F, UV, N, weld):
    """Per-vertex tangent (xyz) + bitangent sign from UVs (accumulated per weld group, orthogonalised against N)."""
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    ua, ub, uc = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]
    e1, e2 = b - a, c - a; d1, d2 = ub - ua, uc - ua
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    bt = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    T = np.zeros_like(P); B = np.zeros_like(P)
    for k in range(3):
        np.add.at(T, F[:, k], t); np.add.at(B, F[:, k], bt)
    T = T - N * np.sum(T * N, 1, keepdims=True)
    ln = np.linalg.norm(T, axis=1, keepdims=True); bad = ln[:, 0] < 1e-12
    alt = np.cross(N, np.array([0., 0, 1.])); alt2 = np.cross(N, np.array([1., 0, 0]))
    alt = np.where(np.linalg.norm(alt, axis=1, keepdims=True) > .1, alt, alt2)
    T[bad] = alt[bad]; T /= np.linalg.norm(T, axis=1, keepdims=True)
    sgn = np.where(np.sum(np.cross(N, T) * B, 1) < 0, -1., 1.)
    return T, sgn


# ================================================================================================ coherent point drift (non-rigid)
def cpd_nonrigid(X, Y, beta, lam, w=.1, iters=90, tol=1e-7):
    """Moves Y (M,3) onto X (N,3). Returns (W, G-kernel width beta) so that T(y) = y + G(y, Y) W."""
    N, D = X.shape; M = len(Y)
    def sq(A, B): return np.maximum((A * A).sum(1)[:, None] - 2 * A @ B.T + (B * B).sum(1)[None], 0.)
    G = np.exp(-sq(Y, Y) / (2 * beta * beta))
    W = np.zeros((M, D)); T = Y.copy()
    sigma2 = float(sq(X, T).sum() / (D * M * N))
    prev = np.inf
    for it in range(iters):
        Pm = np.exp(-sq(T, X) / (2 * sigma2))
        c = (2 * math.pi * sigma2) ** (D / 2) * w / (1 - w) * M / N
        den = Pm.sum(0) + c; Pm /= den[None]
        Pt1 = Pm.sum(0); P1 = Pm.sum(1); Np = P1.sum()
        PX = Pm @ X
        A = P1[:, None] * G + lam * sigma2 * np.eye(M)
        W = np.linalg.solve(A, PX - P1[:, None] * Y)
        T = Y + G @ W
        s2 = (float((Pt1 * (X * X).sum(1)).sum()) - 2 * float((PX * T).sum()) + float((P1 * (T * T).sum(1)).sum())) / (Np * D)
        sigma2 = max(s2, 1e-10)
        if abs(prev - sigma2) < tol: break
        prev = sigma2
    return W, T, dict(iterations=it + 1, sigma=round(math.sqrt(sigma2), 5))


def sample_surface(P, F, n, seed):
    """Area-weighted surface samples (deterministic)."""
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(F), n, p=ar / ar.sum())
    u = rng.random(n); v = rng.random(n); fl = u + v > 1; u[fl] = 1 - u[fl]; v[fl] = 1 - v[fl]
    return a[idx] + (b[idx] - a[idx]) * u[:, None] + (c[idx] - a[idx]) * v[:, None]


# ================================================================================================ fit
class SrcMesh(wb.Mesh):
    pass


def load_source(key):
    d = STAGE / 'src' / key
    z = np.load(d / 'lo.npz')
    P = z['P'].astype(np.float64); F = z['F'].astype(np.int64); UV = z['UV'].astype(np.float64); weld = z['weld'].astype(np.int64)
    _, weld = np.unique(weld, return_inverse=True)
    return dict(P=P, F=F, UV=UV, weld=weld.ravel(), prep=json.loads((d / 'prep.json').read_text()), dir=d)


def scale_source(src, m, body):
    Pp = m.mesh.V; Ps = src['P']
    Lp = np.ptp(Pp[:, 0]); Ls = np.ptp(Ps[:, 0])
    if body == 'bird':
        s = Lp / Ls
    else:
        Hp = Pp[:, 2].max(); Hs = Ps[:, 2].max()
        s = math.sqrt(Lp / Ls * Hp / Hs)
    P = Ps * s
    P[:, 2] -= P[:, 2].min()
    return P, s


LEG_KINDS = ('leg', 'paw')


def exterior_mask(m):
    """Procedural vertices on the outer surface of the union of parts (parts overlap: a leg top or the neck base buried in the trunk
    is interior). Test point = vertex + normal x 1.5 voxels against the voxelised union."""
    size = float(np.ptp(m.mesh.V, 0).max()); h = size / 160
    occ, lo, h = wb.voxel_occupancy(m.mesh, m.parts, h)
    N = wb.vertex_normals(m.mesh.V, m.mesh.F, m.mesh.weld)
    q = np.round((m.mesh.V + N * 1.6 * h - lo) / h).astype(int)
    ok = np.all((q >= 0) & (q < np.array(occ.shape)), 1)
    inside = np.zeros(len(q), bool); inside[ok] = occ[q[ok, 0], q[ok, 1], q[ok, 2]]
    return ~inside


def kabsch(A, B, w):
    """Weighted rigid transform (R, t) with R A + t ~ B."""
    w = w / w.sum(); ca = (w[:, None] * A).sum(0); cb = (w[:, None] * B).sum(0)
    Hm = ((A - ca) * w[:, None]).T @ (B - cb)
    U, S_, Vt = np.linalg.svd(Hm); d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - R @ ca


def seg_dist(Q, a, b):
    ab = b - a; t = np.clip(((Q - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(Q - (a + t[:, None] * ab), axis=1)


def bone_heat(P, F, weld, seg_fn, B, heat_c=1.):
    """Bone-heat skin weights (Baran & Popovic 2007, 'Automatic rigging and animation of 3D characters'): per bone b solve
    (L + M H) w_b = M H p_b on the welded mesh (L cotangent Laplacian, M lumped vertex areas, H = c / d^2 to the nearest bone,
    p_b = 1 where b is the nearest bone). Visibility is replaced by part-local bone segments: seg_fn(Pg, weld group ids) returns the
    (groups x bones) distance matrix (inf = bone not a candidate for that vertex)."""
    from scipy import sparse
    from scipy.sparse.linalg import splu
    g = int(weld.max()) + 1
    Pg = np.zeros((g, 3)); Pg[weld] = P
    Fg = weld[F]; Fg = Fg[(Fg[:, 0] != Fg[:, 1]) & (Fg[:, 1] != Fg[:, 2]) & (Fg[:, 0] != Fg[:, 2])]
    i0, i1, i2 = Fg.T

    def cot(a, b, c_):
        u = Pg[b] - Pg[a]; v = Pg[c_] - Pg[a]
        return np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12), -10, 10)
    c0, c1, c2 = cot(i0, i1, i2), cot(i1, i2, i0), cot(i2, i0, i1)
    I = np.concatenate([i1, i2, i2, i0, i0, i1]); J = np.concatenate([i2, i1, i0, i2, i1, i0])
    Wv = .5 * np.maximum(np.concatenate([c0, c0, c1, c1, c2, c2]), 1e-4)
    C = sparse.coo_matrix((Wv, (I, J)), shape=(g, g)).tocsr()
    L = sparse.diags(np.asarray(C.sum(1)).ravel()) - C
    area = np.linalg.norm(np.cross(Pg[i1] - Pg[i0], Pg[i2] - Pg[i0]), axis=1) / 2
    Mv = np.zeros(g); np.add.at(Mv, i0, area / 3); np.add.at(Mv, i1, area / 3); np.add.at(Mv, i2, area / 3)
    Mv = np.maximum(Mv, Mv[Mv > 0].min() if (Mv > 0).any() else 1e-9)
    Dm = seg_fn(Pg)
    mask = np.isfinite(Dm)
    dmin = Dm.min(1)
    near = Dm <= dmin[:, None] * 1.0001 + 1e-9
    Pn = near / near.sum(1, keepdims=True)
    Hd = heat_c / np.maximum(dmin, 1e-4) ** 2
    lu = splu((L + sparse.diags(Mv * Hd)).tocsc())
    used = np.nonzero(Pn.sum(0) > 0)[0]
    Wg = np.zeros((g, B))
    Wg[:, used] = lu.solve((Mv * Hd)[:, None] * Pn[:, used])
    Wg = np.clip(Wg, 0, None)
    Wg[Wg < .01] = 0
    s_ = Wg.sum(1, keepdims=True); bad = s_[:, 0] <= 0
    Wg[bad] = Pn[bad]; s_ = Wg.sum(1, keepdims=True)
    Wg /= s_
    return Wg[weld]


def leg_columns(P, F, H, log, only_base=False, n_legs=4):
    """Leg columns of a standing quadruped source (grounded at z = 0): connected xy components of thin height bands, tracked
    upward from the four ground contacts until they merge (with the trunk or each other). Returns ({leg key: column}, cell)."""
    S = sample_surface(P, F, 80000, 5)
    cell = .012 * H; dz = cell
    lo = S[:, :2].min(0) - 3 * cell; shape = tuple(np.ceil((S[:, :2].max(0) + 3 * cell - lo) / cell).astype(int) + 1)

    def comps(z0, z1):
        Q = S[(S[:, 2] >= z0) & (S[:, 2] < z1)]
        if len(Q) < 4: return []
        ij = np.floor((Q[:, :2] - lo) / cell).astype(int)
        g = np.zeros(shape, bool); g[ij[:, 0], ij[:, 1]] = True
        g = ndimage.binary_closing(g, iterations=1) | g
        lab, n = ndimage.label(g)
        out = []
        for k_ in range(1, n + 1):
            pts = Q[lab[ij[:, 0], ij[:, 1]] == k_]
            if len(pts) < 6: continue
            out.append(dict(c=pts[:, :2].mean(0), area=float((lab == k_).sum()) * cell * cell, pts=pts))
        return out
    base = []
    for zz in (2 * dz, 4 * dz, 7 * dz):
        base = sorted(comps(0, zz), key=lambda q: -q['area'])
        if len(base) >= 4: break
    def split2(q):  # two hooves touching in the ground band: 2-means on the contact points
        pts = q['pts']; c_ = pts[:, :2]; ax = np.argmax(np.ptp(c_, 0))
        cen = np.array([c_[c_[:, ax].argmin()], c_[c_[:, ax].argmax()]])
        for _ in range(20):
            lab = np.argmin(((c_[:, None] - cen[None]) ** 2).sum(-1), 1)
            cen = np.array([c_[lab == k_].mean(0) if (lab == k_).any() else cen[k_] for k_ in range(2)])
        return [dict(c=cen[k_], area=q['area'] / 2, pts=pts[lab == k_]) for k_ in range(2)]
    while 1 <= len(base) < n_legs:
        base = sorted(base[1:] + split2(base[0]), key=lambda q: -q['area'])
    if len(base) < n_legs: raise RuntimeError(f'leg detection: {len(base)} ground contacts')
    base = base[:n_legs]
    if only_base: return base
    legs = {}
    if n_legs == 2:  # bird feet: left = +y
        groups = (('', base),)
    else:
        xs = sorted(q['c'][0] for q in base); split = (xs[1] + xs[2]) / 2
        groups = (('F', [q for q in base if q['c'][0] > split]), ('H', [q for q in base if q['c'][0] <= split]))
    for fh, sel in groups:
        if len(sel) != 2: raise RuntimeError('leg detection: front / hind split')
        sel.sort(key=lambda q: -q['c'][1])
        for side, q in zip(('L', 'R'), sel):
            legs[side + fh] = dict(z=[dz], c=[q['c']], area=[q['area']], bottom=q['pts'], active=True, z0=float(q['pts'][:, 2].min()))
    z = dz
    while any(l_['active'] for l_ in legs.values()) and z < .8 * H:
        cs = comps(z, z + dz); z += dz
        claim = {}
        for key, l_ in legs.items():
            if not l_['active']: continue
            lifted = z <= l_['z0'] + dz * (1 if n_legs == 4 else 4)  # a raised foot starts above the first bands (bird toes: spread)
            if not cs:
                if not lifted: l_['active'] = False
                continue
            d = [np.linalg.norm(q['c'] - l_['c'][-1]) for q in cs]; j = int(np.argmin(d))
            if d[j] > (6 if n_legs == 4 else 14) * cell:
                if not lifted: l_['active'] = False
                continue
            if cs[j]['area'] > 3.5 * max(l_['area']) + 8 * cell * cell: l_['active'] = False; continue
            claim.setdefault(j, []).append(key)
        for j, ks in claim.items():
            if len(ks) == 2 and cs[j]['area'] < 2.5 * sum(np.median(legs[k_]['area']) for k_ in ks) + 6 * cell * cell:
                # two legs touching (crossed / close hooves): split the band component, seeded by the legs' previous centres
                c_ = cs[j]['pts'][:, :2]; cen = np.array([legs[k_]['c'][-1] for k_ in ks])
                for _ in range(10):
                    lab = np.argmin(((c_[:, None] - cen[None]) ** 2).sum(-1), 1)
                    cen = np.array([c_[lab == i_].mean(0) if (lab == i_).any() else cen[i_] for i_ in range(2)])
                for i_, k_ in enumerate(ks):
                    legs[k_]['z'].append(z); legs[k_]['c'].append(cen[i_]); legs[k_]['area'].append(cs[j]['area'] / 2)
                continue
            if len(ks) > 1:
                for key in ks: legs[key]['active'] = False
                continue
            l_ = legs[ks[0]]; l_['z'].append(z); l_['c'].append(cs[j]['c']); l_['area'].append(cs[j]['area'])
    for key, l_ in legs.items():
        l_['z'] = np.array(l_['z']); l_['c'] = np.array(l_['c']); l_['top'] = float(l_['z'][-1])
        l_['r'] = np.sqrt(np.array(l_['area']) / math.pi)
    log('WILDLIFE_V3_LEGS ' + ' '.join(f'{k}: top {l_["top"]:.3f} x {l_["c"][0][0]:.3f} y {l_["c"][0][1]:.3f} r {np.median(l_["r"]):.3f}'
                                       for k, l_ in legs.items()))
    return legs, cell


def fit_quadruped_legs(m, legs, cell, zs):
    """Joint heights from the procedural leg (x source / procedural height), positions on the source column centre line below the
    column top, procedural offsets carried above it; toe pivot = front of the hoof / paw contact patch."""
    out = {}
    for key, lg in m.legs.items():
        col = legs[key]
        part = next(p for p in m.parts if p.name == f'leg_{key}')
        cd = part.curve.dense
        order = np.argsort(cd[:, 2])

        def proc_c(zq):
            return np.array([np.interp(zq, cd[order, 2], cd[order, 0]), np.interp(zq, cd[order, 2], cd[order, 1])])
        top = col['top']; ctop = col['c'][-1]
        dtop = ctop - proc_c(top / zs)
        J = []
        for j in lg.J:
            zj = j[2] * zs
            if zj <= top - cell:
                xy = np.array([np.interp(zj, col['z'], col['c'][:, 0]), np.interp(zj, col['z'], col['c'][:, 1])])
            else:
                xy = j[:2] + dtop
            J.append(np.array([xy[0], xy[1], zj]))
        bp = col['bottom']; bp = bp[bp[:, 2] < max(2 * cell, float(np.percentile(bp[:, 2], 20)))]
        T = np.array([np.percentile(bp[:, 0], 96), bp[:, 1].mean(), float(np.percentile(bp[:, 2], 2))])  # raised feet: lowered by the stance re-pose
        out[key] = (J, T)
    return out


def fit_bird_legs(m, legs, cell, zs, aff):
    """Bird (standing source) legs: toe base J3 on the tarsus column just above the toes, ankle J2 on the column at the procedural height
    (or the column top), knee / hip from the body map; toe pivot = front of the toe contact patch."""
    out = {}
    for key, lg in m.legs.items():
        col = legs[key]; top = col['top']
        def cxy(z_): return np.array([np.interp(z_, col['z'], col['c'][:, 0]), np.interp(z_, col['z'], col['c'][:, 1])])
        z3 = max(lg.J[3][2] * zs, 2.5 * cell); z2 = min(lg.J[2][2] * zs, top - cell)
        J3 = np.array([*cxy(z3), lg.J[3][2] * zs]); J2 = np.array([*cxy(z2), z2])
        J1 = aff(lg.J[1]); J0 = aff(lg.J[0])
        J1[:2] = J1[:2] + (J2[:2] - aff(lg.J[2])[:2]) * .6; J0[1] = J2[1] * .8 + J0[1] * .2
        bp = col['bottom']; bp = bp[bp[:, 2] < max(2 * cell, float(np.percentile(bp[:, 2], 20)))]
        T = np.array([np.percentile(bp[:, 0], 97), J3[1], float(np.percentile(bp[:, 2], 2))])
        out[key] = ([J0, J1, J2, J3], T)
    return out


def cut_base(P, F, UV, weld, log, key):
    """Remove a taxidermy base / pedestal / perch: bottom bands much wider than the bands above the feet."""
    H = float(np.ptp(P[:, 2])); z0 = float(P[:, 2].min()); nb = 60
    S_ = sample_surface(P, F, 60000, 9); cell = H / 80
    areas = []
    for i in range(nb):
        q = S_[(S_[:, 2] >= z0 + i * H / nb) & (S_[:, 2] < z0 + (i + 1) * H / nb)]
        areas.append(len(np.unique(np.floor(q[:, :2] / cell).astype(int), axis=0)) if len(q) else 0)
    areas = np.array(areas, float); ref = np.median(areas[nb // 5: nb // 2])
    cut = None
    for i in range(nb // 3):
        if areas[i] > 2.5 * max(ref, 1) and areas[i + 1] < .6 * areas[i]:
            cut = z0 + (i + 1.15) * H / nb
    if cut is None: return P, F, UV, weld
    keepv = P[:, 2] > cut; remap = -np.ones(len(P), np.int64); remap[keepv] = np.arange(keepv.sum())
    F2 = remap[F[np.all(keepv[F], 1)]]
    used = np.zeros(keepv.sum(), bool); used[F2.ravel()] = True
    P2, UV2, w2 = P[keepv], UV[keepv], weld[keepv]
    r2 = -np.ones(len(P2), np.int64); r2[used] = np.arange(used.sum())
    log(f'WILDLIFE_V3_BASE {key} cut at {cut - z0:.3f} of {H:.3f} (base removed: {int((~keepv).sum())} vertices)')
    return P2[used], r2[F2], UV2[used], np.unique(w2[used], return_inverse=True)[1].ravel()


HEAD_KINDS = ('head', 'eye', 'ear', 'horn', 'antler', 'beard')
POLL_CONE = 30.


def head_similarity(Pp, head_sel, match_sel, P, Fs, zs, log, key):
    skull = head_sel  # the head part only (skull + muzzle; no ears / horns / antlers)
    """Quadruped head: similarity transform (uniform scale + pitch in the sagittal plane) of the procedural head onto the source skull
    from two landmarks: the nose tip (forward-most point) and the poll (highest point of the head on the midline; ears, horns and
    antlers are lateral, so the midline slab skips them). The blob registration let a long source face (ears far behind the muzzle)
    keep a short procedural head, the head pivot ended up mid-face and every head-down pose folded the face.
    Returns X -> mapped X."""
    S_ = sample_surface(P, Fs, 40000, 7); tS = cKDTree(S_)
    Hs = float(P[:, 2].max())
    up = S_[S_[:, 2] > .35 * Hs]
    tip_s = up[np.argmax(up[:, 0])]
    hp = Pp[skull]; tip_p = hp[np.argmax(hp[:, 0])]
    wp = .15 * float(np.ptp(hp[:, 1]))
    mid_p = hp[np.abs(hp[:, 1]) < wp]; poll_p = mid_p[np.argmax(mid_p[:, 2])]
    Lp = float(np.linalg.norm((poll_p - tip_p)[[0, 2]]))
    ws = .15 * float(np.ptp(hp[:, 1])) * zs
    vp = (poll_p - tip_p)[[0, 2]]; ap = math.atan2(vp[1], vp[0])
    d_ = S_ - tip_s; aw = np.arctan2(d_[:, 2], d_[:, 0])
    # window: midline slab, within a +-POLL_CONE cone about the procedural nose -> poll direction (antler / horn bases rise steeper
    # above the forehead), no further than 2.2 procedural head lengths
    win = S_[(np.abs(d_[:, 1]) < ws) & (np.abs(np.angle(np.exp(1j * (aw - ap)))) < math.radians(POLL_CONE))
             & (np.hypot(d_[:, 0], d_[:, 2]) < 2.2 * Lp * zs) & (d_[:, 2] > 0)]
    # highest point; on a flat crown (wool, fur) the back-most point within 1 % of the head length of the top
    top = win[win[:, 2] > win[:, 2].max() - .01 * max(float(np.hypot(*(win[np.argmax(win[:, 2])] - tip_s)[[0, 2]])), 1e-6)]
    poll_s = top[np.argmin(top[:, 0])]
    vs = (poll_s - tip_s)[[0, 2]]
    s = float(np.linalg.norm(vs) / max(np.linalg.norm(vp), 1e-9))
    ang = math.atan2(vs[1], vs[0]) - math.atan2(vp[1], vp[0])  # rotation in the x-z plane (counter-clockwise seen from -y)
    ca, sa = math.cos(ang), math.sin(ang)
    R_ = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]]) * s
    R_[1, 1] = s

    def f(x):
        x = np.asarray(x, float); q = (x - tip_p) @ R_.T + tip_s; q[..., 1] = (x[..., 1] - tip_p[1]) * s + tip_s[1]
        return q
    a_ = float(tS.query(f(Pp[match_sel]))[0].mean())
    log(f'WILDLIFE_V3_HEAD {key} nose {np.round(tip_s, 3).tolist()} poll {np.round(poll_s, 3).tolist()} scale x{s / zs:.2f} '
        f'pitch {math.degrees(ang):.0f} deg; head surface -> source {a_ * 100:.1f} cm')
    return f


GRAZE_HEAD_DEG = 65.  # head-down poses: head joint -> muzzle line below the horizontal
GRAZE_SPAN = .9  # head-down poses: minimum neck base -> head joint span as a fraction of the neck chain length
GRAZE_REACH = .5  # head-down muzzle target: fraction of the way from the front hooves to the rest muzzle
TURN_PER_CYCLE_DEG = 25.  # turn-in-place variant: body yaw per gait cycle (a pivoting walk)


def add_gait_variants(m, log, key, base='walk'):
    """Runtime blend targets of the walk (same frame count and phase as the walk, appended after the procedural clips):
      walk_turn_l / walk_turn_r: the walk with every foot target rotated about the body origin by (dx / rho) instead of translated by dx
        (dx = the foot's fore-aft offset from its neutral stance point), the foot yawed with it: per cycle the body pivots
        +-TURN_PER_CYCLE_DEG with planted feet fixed on the ground. The runtime advances one phase by travelled distance / stride +
        |heading change| / turn per cycle and blends walk -> turn by the turning share, so curved paths keep the feet planted;
      walk_settle: stance feet as in the walk, swing feet set down on the ground under their swing path; the runtime blends towards it
        as the gait slows (replaces the cross-fade to the stand pose, which slid the planted feet: a stopped animal keeps its stagger)."""
    c = next((c_ for c_ in m.clips if c_.name == base and c_.kind == 'distance'), None)
    if c is None: return
    psi = math.radians(TURN_PER_CYCLE_DEG); rho = c.stride / psi
    T0 = {k: np.asarray(lg.T, float) for k, lg in m.legs.items()}

    def turn_fn(sign):
        def fn(p):
            pose = c.fn(p)
            for k, lg in pose['legs'].items():
                if lg is None: continue
                toe = np.asarray(lg['toe'], float); th = sign * (toe[0] - T0[k][0]) / rho
                q = np.array([T0[k][0], T0[k][1], toe[2]])
                lg['toe'] = wb.Rz(th) @ q; lg['yaw'] = th
            return pose
        return fn

    def settle_fn(p):
        pose = c.fn(p)
        for k, lg in pose['legs'].items():
            if lg is None: continue
            toe = np.asarray(lg['toe'], float)
            if toe[2] > 1e-6:  # swing foot: lowered onto the ground under its swing path (continuous at lift-off and touch-down)
                lg['toe'] = np.array([toe[0], toe[1], 0.])  # toe tip down, heel up (pitch capped at the breakover angle: a swing-folded
                lg['alpha'] = min(float(lg.get('alpha', 0.)), math.radians(35.))  # hoof set on the ground pushes the fetlock below it)
        return pose
    for nm, fn, turn in (('walk_turn_l', turn_fn(1.), psi), ('walk_turn_r', turn_fn(-1.), -psi), ('walk_settle', settle_fn, None)):
        cl = wb.Clip(nm, 'distance', c.count, fn, stride=c.stride, speed=c.speed, note=f'{base} variant (runtime blend target)')
        cl.base = base; cl.turn = turn; m.clips.append(cl)
    log(f'WILDLIFE_V3_GAIT_VARIANTS {key} {base}: turn {TURN_PER_CYCLE_DEG:.0f} deg / cycle (rho {rho:.2f} m), settle')


def fit_model(key, cfg, log):
    t0 = time.time()
    c = cfg[key]; m = wb.build_model(key); body = c.get('body', 'quadruped')
    muzzle_proc = np.array(m.markers['muzzle'][1], float) if 'muzzle' in m.markers else None
    src = load_source(key)
    if c.get('cut_base'):
        src['P'], src['F'], src['UV'], src['weld'] = cut_base(src['P'], src['F'], src['UV'], src['weld'], log, key)
    P, s = scale_source(src, m, 'quadruped')
    F, weld, UV = src['F'], src['weld'], src['UV']
    Ns = vertex_normals(P, F, weld)
    Pp = m.mesh.V.copy(); Fp = m.mesh.F; Wp = m.mesh.W.copy(); proc_mesh0 = m.mesh
    Hp = float(Pp[:, 2].max()); Hs = float(P[:, 2].max()); zs = Hs / Hp
    size = float(np.ptp(P, 0).max())
    kinds_p = np.array([p.kind for p in m.parts])
    quad = body == 'quadruped'; biped = body == 'bird_ground'
    proc_leg = np.isin(kinds_p[m.mesh.part], LEG_KINDS if quad else BIRD_LEG_KINDS + BIRD_WING_KINDS if biped else ())
    ext = exterior_mask(m)
    # ---- legs (quadrupeds): geometric columns -> leg joints; source vertex leg membership
    src_leg = np.full(len(P), -1); leg_keys = list(m.legs)
    legs, legfit, cell = {}, {}, .012 * Hs
    if biped:
        legs, cell = leg_columns(P, F, Hs, log, n_legs=2)
    if quad:
        # body axis from the hoof contacts: hind pair centre -> front pair centre becomes +x (sources standing at an angle)
        base = leg_columns(P, F, Hs, log, only_base=True)
        bc_ = np.array([q['c'] for q in base]); o_ = np.argsort(bc_[:, 0])
        d_ = bc_[o_[2:]].mean(0) - bc_[o_[:2]].mean(0); phi = math.atan2(d_[1], d_[0])
        if abs(phi) > math.radians(2):
            Rz_ = wb.Rz(-phi); P = P @ Rz_.T; mid = (bc_ @ Rz_[:2, :2].T)[:, 1].mean(); P[:, 1] -= mid
            Ns = vertex_normals(P, F, weld)
        log(f'WILDLIFE_V3_AXIS {key} hoof axis yaw {math.degrees(phi):.1f} deg')
        legs, cell = leg_columns(P, F, Hs, log)
        legfit = fit_quadruped_legs(m, legs, cell, zs)
    if quad or biped:
        best = np.full(len(P), np.inf)
        for li, k_ in enumerate(leg_keys):
            col = legs[k_]
            under = P[:, 2] < col['top']
            cx = np.interp(P[:, 2], col['z'], col['c'][:, 0]); cy = np.interp(P[:, 2], col['z'], col['c'][:, 1])
            r = np.interp(P[:, 2], col['z'], col['r'])
            d = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
            ok = under & (d < 2.2 * r + cell) & (d < best)
            src_leg[ok] = li; best[ok] = d[ok]
    # ---- blob registration (trunk / neck / head / tail ...): per-axis bbox alignment + non-rigid CPD
    blob_s = src_leg < 0
    lo_p, hi_p = Pp[~proc_leg].min(0), Pp[~proc_leg].max(0); lo_s, hi_s = P[blob_s].min(0), P[blob_s].max(0)
    sc = (hi_s - lo_s) / np.maximum(hi_p - lo_p, 1e-9)
    if body == 'bird': sc[1] = sc[0]; sc[2] = sc[0]
    c0 = (lo_p + hi_p) / 2; c1 = (lo_s + hi_s) / 2

    def aff_reg(x): return (np.asarray(x, float) - c0) * sc + c1  # registration pre-alignment (surfaces)

    def aff(x):  # joints: x / y like the surfaces, heights scaled about the ground (wool / fur hanging lower must not lower joints)
        q = aff_reg(x); q[..., 2] = np.asarray(x, float)[..., 2] * zs; return q
    keepF_p = Fp[~np.any(proc_leg[Fp], 1) & np.all(ext[Fp], 1)]
    keepF_s = F[~np.any((~blob_s)[F], 1)]
    Ys = sample_surface(Pp, keepF_p, c.get('cpd_points', 1200), 1)
    Xs = sample_surface(P, keepF_s, c.get('cpd_points', 1200) * 2, 2)
    Ya = aff_reg(Ys)
    beta = c.get('cpd_beta', .06) * size; lam = c.get('cpd_lambda', 2.)
    W, T, info = cpd_nonrigid(Xs, Ya, beta, lam)
    dS = T - Ya; stree = cKDTree(Ya)
    spacing = float(np.median(stree.query(Ya, 2)[0][:, 1]))

    def shep(x):
        dd_, ii_ = stree.query(x, 8); w_ = np.exp(-(dd_ / (1.5 * spacing)) ** 2) + 1e-12
        return np.einsum('nk,nkd->nd', w_ / w_.sum(1, keepdims=True), dS[ii_])
    Pa = aff_reg(Pp); Pw = Pa + shep(Pa); dV = Pw - Pa
    blob = ~proc_leg & ext
    bidx = np.nonzero(blob)[0]; btree = cKDTree(Pp[blob])

    def near_disp(x, k=8):
        dd_, ii_ = btree.query(np.atleast_2d(x), k); w_ = 1 / (dd_ + 1e-4)
        return np.einsum('nk,nkd->nd', w_ / w_.sum(1, keepdims=True), dV[bidx[ii_]])
    dres, _ = cKDTree(sample_surface(Pw, keepF_p, 6000, 3)).query(P[blob_s])
    info.update(beta_m=round(beta, 4), lam=lam, residual_p50_m=round(float(np.percentile(dres, 50)), 4),
                residual_p95_m=round(float(np.percentile(dres, 95)), 4), residual_max_m=round(float(dres.max()), 4))
    # ---- skeleton. Trunk / tail / neck base: the per-axis affine map of the procedural joints (the blob bounding boxes agree);
    # head subtree: rigid fit (Kabsch) of the procedural head surface onto its registered position; neck joints: the head
    # displacement blended in along the neck (procedural arc-length fractions); legs: fitted columns.
    if biped: legfit = fit_bird_legs(m, legs, cell, zs, aff)
    sk = m.sk; H0 = np.array(sk.head); Hw = np.array([aff(h_) for h_ in H0])
    Wb = Wp * blob[:, None]
    def subtree(root):
        out = [sk.index[root]]; i_ = 0
        while i_ < len(out):
            out += [j for j, p_ in enumerate(sk.parent) if p_ == out[i_]]; i_ += 1
        return out
    Xhead = None; hsim = None
    if quad and 'head' in sk and c.get('head_fit', True):
        hk_ = np.isin(kinds_p[m.mesh.part], HEAD_KINDS)
        # matched surface: the skull in front of the head joint (behind it the procedural head sinks into the neck) + the ears
        ms_ = np.isin(kinds_p[m.mesh.part], ('head', 'eye')) & (Pp[:, 0] > H0[sk.index['head']][0])
        hsim = head_similarity(Pp, kinds_p[m.mesh.part] == 'head', ms_, P, keepF_s, zs, log, key)
        for bi in subtree('head'): Hw[bi] = hsim(H0[bi])
        nb = [sk.index[b] for b in getattr(m, 'neck_bones', [])] + [sk.index['head']]
        L_ = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(H0[nb], axis=0), axis=1))]); L_ /= max(L_[-1], 1e-9)
        dh = Hw[nb[-1]] - aff(H0[nb[-1]])
        for t_, bi in zip(L_[:-1], nb[:-1]): Hw[bi] = aff(H0[bi]) + t_ * dh
        # registered procedural surface (part labels): head parts follow the head fit; the neck blends from its CPD position at the
        # base to the head fit at the head joint
        Pw[hk_] = hsim(Pp[hk_])
        nk_ = (kinds_p[m.mesh.part] == 'neck') | (kinds_p[m.mesh.part] == 'mane')
        a0, a1 = H0[nb[0]], H0[nb[-1]]; ax_ = a1 - a0
        t_n = np.clip((Pp[nk_] - a0) @ ax_ / max(ax_ @ ax_, 1e-9), 0, 1)[:, None]
        Pw[nk_] = Pw[nk_] * (1 - t_n) + hsim(Pp[nk_]) * t_n
        Xhead = 'sim'
    elif 'head' in sk:
        hp_ = np.isin(kinds_p[m.mesh.part], ('head', 'bill')) & ext
        if hp_.sum() >= 8:
            # translation only: a rotation estimated from a near-spherical head blob is unstable
            Xhead = (np.eye(3), (Pw[hp_] - Pa[hp_]).mean(0) + (Pa[hp_] - aff(Pp[hp_])).mean(0))
            for bi in subtree('head'): Hw[bi] = Xhead[0] @ aff(H0[bi]) + Xhead[1]
            nb = [sk.index[b] for b in getattr(m, 'neck_bones', [])] + [sk.index['head']]
            if len(nb) > 1:
                L_ = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(H0[nb], axis=0), axis=1))]); L_ /= max(L_[-1], 1e-9)
                dh = Hw[nb[-1]] - aff(H0[nb[-1]])
                for t_, bi in zip(L_[:-1], nb[:-1]): Hw[bi] = aff(H0[bi]) + t_ * dh
    for k_, (J, Tt) in legfit.items():
        for b, j in zip(m.legs[k_].bones, J): Hw[sk.index[b]] = j
    head_set = set(subtree('head')) if 'head' in sk else set()

    def map_pt(pt, bone):
        bi = sk.index[bone]
        if hsim is not None and bi in head_set: return hsim(pt)
        if Xhead is not None and bi in head_set: return Xhead[0] @ aff(pt) + Xhead[1]
        return aff(pt) + (Hw[bi] - aff(H0[bi]))
    sk.head = [h_ for h_ in Hw]
    for lk, lg in list(m.legs.items()):
        if lk in legfit: J, Tt = legfit[lk]; Tt = np.array(Tt, float)
        else: J = [Hw[sk.index[b]] for b in lg.bones]; Tt = np.array(map_pt(lg.T, lg.bones[3]), float); Tt[2] = 0.
        scap = (lg.scap[0], Hw[sk.index[lg.scap[0]]]) if lg.scap else None
        m.legs[lk] = wb.Leg(lk, [np.asarray(j, float) for j in J], Tt, lg.bones, lg.bend, lg.parent, scap=scap, scap_gain=lg.scap_gain)
    for mk, (b, pt) in list(m.markers.items()):
        m.markers[mk] = (b, map_pt(pt, b))
    if hasattr(m, 'tail_base'): m.tail_base = map_pt(m.tail_base, 'tail' if 'tail' in sk else 'body')
    # ---- part labels (clip ground snaps, dimensions, texture masks): nearest registered exterior procedural vertices
    Nw = vertex_normals(Pw, Fp, m.mesh.weld)
    tree = cKDTree(Pw[blob]); k = 10
    dd, ii = tree.query(P, k); ii = bidx[ii]
    h = np.maximum(dd[:, :1], size * .004)
    agree = np.einsum('nkd,nd->nk', Nw[ii], Ns)
    wgt = np.exp(-(dd / (h * 2.5)) ** 2) * (np.clip(agree, 0, 1) ** 2 + .02); wgt /= wgt.sum(1, keepdims=True)
    pv = np.zeros((len(P), len(m.parts))); np.add.at(pv, (np.repeat(np.arange(len(P)), k), m.mesh.part[ii].ravel()), wgt.ravel())
    part = np.argmax(pv, 1)
    B = len(sk.names)
    A = adjacency(F, weld, len(P))
    G1 = np.zeros((A.shape[0], len(m.parts))); np.add.at(G1, (weld, part), 1.)
    for _ in range(3): G1 = G1 + A @ G1
    part = np.argmax(G1[weld], 1)
    for li, k_ in enumerate(leg_keys):
        if (src_leg == li).any(): part[src_leg == li] = next(i for i, p in enumerate(m.parts) if p.name in (f'leg_{k_}', f'tarsus_{k_}'))
    # ---- bone segments per procedural part (part chains / rigid part axes mapped onto the fitted skeleton; legs: fitted joints).
    # A vertex only sees the segments of its own part (visibility proxy): a trunk-chain segment running under the neck does not
    # capture the neck, a tail hanging on the rump does not capture the rump.
    H0p = np.array(H0)

    def mapc(pt, bone):
        d_ = np.linalg.norm(H0p - pt, axis=1); j_ = int(np.argmin(d_))
        return Hw[j_].copy() if d_[j_] < 1e-6 else map_pt(pt, bone)
    part_segs = {}
    for pi, prt in enumerate(m.parts):
        sk_ = prt.skin; L_ = []
        if isinstance(sk_, str):
            ctrl = prt.curve.ctrl; L_.append((sk.index[sk_], map_pt(ctrl[0], sk_), map_pt(ctrl[-1], sk_)))
        elif isinstance(sk_, dict):
            ch_ = sk_['chain']; bs = sk_['bones']
            for i_, bn in enumerate(bs): L_.append((sk.index[bn], mapc(np.asarray(ch_[i_], float), bn), mapc(np.asarray(ch_[i_ + 1], float), bn)))
        part_segs[pi] = L_
    trunk_parts = [pi for pi, prt in enumerate(m.parts) if prt.kind == 'trunk']
    leg_segs = {}
    for li, k_ in enumerate(leg_keys):
        lg = m.legs[k_]; L_ = []
        pts_ = list(lg.J) + [lg.T]
        for i_, bn in enumerate(lg.bones): L_.append((sk.index[bn], pts_[i_], pts_[i_ + 1]))
        if lg.scap: L_.append((sk.index[lg.scap[0]], lg.scap[1], lg.J[0]))
        else:  # hind legs: the pelvis via the trunk chain
            for pi in trunk_parts: L_ += [s_ for s_ in part_segs[pi] if s_[0] == sk.index[lg.parent]]
        leg_segs[li] = L_
    pg = np.full(int(weld.max()) + 1, -1); pg[weld] = part
    lgw = np.full(int(weld.max()) + 1, -1); lgw[weld] = src_leg

    neck_pi = next((pi for pi, prt in enumerate(m.parts) if prt.kind == 'neck'), None) if quad and getattr(m, 'neck_bones', None) else None

    def seg_fn(Pg):
        D = np.full((len(Pg), B), np.inf)
        groups = [((lgw < 0) & (pg == pi), part_segs.get(pi, [])) for pi in range(len(m.parts))] + [(lgw == li, leg_segs[li]) for li in leg_segs]
        for sel, L_ in groups:
            if not sel.any() or not L_: continue
            Q = Pg[sel]
            for b, a_, b_ in L_:
                D[sel, b] = np.minimum(D[sel, b], seg_dist(Q, a_, b_))
        if neck_pi is not None:
            # trunk-labelled vertices ahead of the neck base also see the neck chain: a short, thick source neck (wool, dewlap) is
            # mostly labelled trunk and would otherwise stay rigid on the chest while the head goes down (a crease at the poll)
            n0 = Hw[sk.index[m.neck_bones[0]]]; ax_ = Hw[sk.index['head']] - n0; ax_ = ax_ / max(np.linalg.norm(ax_), 1e-9)
            sel = (lgw < 0) & np.isin(pg, trunk_parts) & ((Pg - n0) @ ax_ > 0)
            if sel.any():
                Q = Pg[sel]
                for b, a_, b_ in part_segs[neck_pi]:
                    if b == sk.index['head']: continue
                    D[sel, b] = np.minimum(D[sel, b], seg_dist(Q, a_, b_))
        none = ~np.isfinite(D).any(1)
        if none.any():  # vertices whose part has no skin segments: every blob segment
            for L_ in part_segs.values():
                for b, a_, b_ in L_: D[none, b] = np.minimum(D[none, b], seg_dist(Pg[none], a_, b_))
        return D
    Wsrc = bone_heat(P, F, weld, seg_fn, B, c.get('heat_c', 1.))
    # hoof / paw: the contact patch of every leg column belongs to the foot bone (planted feet; also guarantees foot vertices)
    for li, k_ in enumerate(leg_keys):
        sel = np.nonzero(src_leg == li)[0]
        if not len(sel): continue
        lg = m.legs[k_]; fb = sk.index[lg.bones[3]]
        hz = max(.6 * float(lg.J[3][2]), 2 * cell)
        w_ = np.clip((hz - P[sel, 2]) / (.35 * hz), 0, 1)
        Wsrc[sel] = Wsrc[sel] * (1 - w_[:, None]); Wsrc[sel, fb] += w_
    # ---- loose pieces (hair / mane / tail cards, horn caps, eyeballs: small disconnected components) take the weights of the nearest
    # body vertex that is not a leg: diffusion cannot cross into them, and a mane card nearer the chest segment than the neck chain
    # stayed up when the neck went down
    if quad:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        nw_ = int(weld.max()) + 1; e_ = np.concatenate([weld[F[:, [0, 1]]], weld[F[:, [1, 2]]]])
        _k, lab_ = connected_components(coo_matrix((np.ones(len(e_)), (e_[:, 0], e_[:, 1])), shape=(nw_, nw_)), directed=False)
        szc = np.bincount(lab_); vl = lab_[weld]; main = vl == int(np.argmax(szc))
        small = szc[vl] < .02 * len(P)
        leg_b = {sk.index[b] for lg in m.legs.values() for b in lg.bones}
        donor = np.nonzero(main & ~np.isin(np.argmax(Wsrc, 1), list(leg_b)) & (src_leg < 0))[0]
        donor_leg = np.nonzero(main & (src_leg >= 0))[0]
        if small.any() and len(donor):
            # pieces inside a leg column (separate hoof / dewclaw meshes) take the nearest leg vertex instead: given body weights they
            # stayed with the trunk when the leg moved (cattle hooves in the lying pose)
            in_leg = small & (src_leg >= 0)
            s_ = small & ~in_leg
            if s_.any(): _d, j_ = cKDTree(P[donor]).query(P[s_]); Wsrc[s_] = Wsrc[donor[j_]]
            if in_leg.any() and len(donor_leg): _d, j_ = cKDTree(P[donor_leg]).query(P[in_leg]); Wsrc[in_leg] = Wsrc[donor_leg[j_]]
            log(f'WILDLIFE_V3_LOOSE {key} {int((szc < .02 * len(P)).sum())} loose pieces ({int(small.sum())} vertices) weighted from the nearest body vertex')
    # ---- tail labels follow the tail bones: a long source tail registered next to the procedural legs / trunk kept those labels, and
    # the lying pose's snap (trunk / leg parts onto the ground) then stopped on the tail tip with the body in the air
    tail_pi = next((pi for pi, prt in enumerate(m.parts) if prt.kind == 'tail'), None)
    if tail_pi is not None and getattr(m, 'tail_bones', None):
        tb_ = [sk.index[b] for b in m.tail_bones]
        part[np.isin(np.argmax(Wsrc, 1), tb_) & (src_leg < 0)] = tail_pi
    # ---- head effector markers on the source geometry: grazing / pecking targets then put the real muzzle / bill tip on the ground
    hb = sk.index['head'] if 'head' in sk else None
    if hb is not None:
        domh = (np.argmax(Wsrc, 1) == hb)
        if domh.sum() >= 10:
            Ph = P[domh]
            for mk in ('muzzle', 'bill_tip'):
                if mk not in m.markers: continue
                old_pt = m.markers[mk][1]
                fwd = Ph[:, 0] - .35 * np.abs(Ph[:, 2] - old_pt[2])  # forward-most, near the old marker height
                tip = Ph[np.argmax(fwd)].copy()
                if mk == 'muzzle': tip[2] = min(tip[2], float(Ph[Ph[:, 0] > tip[0] - .06 * size, 2].min()) if (Ph[:, 0] > tip[0] - .06 * size).any() else tip[2])
                m.markers[mk] = ('head', tip)
    # ---- rest stance: the source may stand asymmetrically (a leg back); re-pose it to the procedural square stance (left / right
    # toe pivots mirrored at the pair means) and make that the bind: gaits and the stand pose then start from a square stance.
    ms0 = SrcMesh(); ms0.V = P; ms0.F = F; ms0.W = Wsrc; ms0.weld = weld; ms0.part = part
    if (quad or biped) and c.get('square_stance', True):
        tgt = {}
        for fh in (('F', 'H') if quad else ('',)):
            l_, r_ = m.legs['L' + fh].T, m.legs['R' + fh].T
            x_ = (l_[0] + r_[0]) / 2; y_ = (abs(l_[1]) + abs(r_[1])) / 2
            tgt['L' + fh] = np.array([x_, y_, 0.]); tgt['R' + fh] = np.array([x_, -y_, 0.])
        lp_ = {k_: dict(toe=tgt[k_], alpha=0.) for k_ in m.legs}
        pose = wb.quad_pose(m, legs=lp_) if quad else wb.bird_pose(m, legs=lp_)
        m.mesh = ms0
        R, H = m.solve(pose)
        P = wb.skin(ms0, R, H, sk.H0)
        if quad:
            # a leg whose sole still floats after the re-pose cannot reach (the source stood with that leg under the body or on a slope):
            # lower the body until every sole is down (the other legs flex a little)
            dom0 = np.argmax(Wsrc, 1)
            gap = max(float(P[dom0 == sk.index[lg.bones[3]], 2].min()) - float(P[:, 2].min()) for lg in m.legs.values())
            if gap > .005:
                pose = wb.quad_pose(m, legs={k_: dict(toe=tgt[k_], alpha=0.) for k_ in m.legs}, dz=-gap)
                R, H = m.solve(pose); P = wb.skin(ms0, R, H, sk.H0)
                log(f'WILDLIFE_V3_STANCE {key} body lowered {gap * 100:.1f} cm so every sole reaches the ground in the square stance')
        for mk, (b, pt) in list(m.markers.items()): m.markers[mk] = (b, sk.point(R, H, b, pt))
        if hasattr(m, 'tail_base'): m.tail_base = sk.point(R, H, 'pelvis' if 'pelvis' in sk else 'body', m.tail_base)
        sk.head = [h_ for h_ in H]
        for lk, lg in list(m.legs.items()):
            J = [H[sk.index[b]] for b in lg.bones]
            scap = (lg.scap[0], H[sk.index[lg.scap[0]]]) if lg.scap else None
            m.legs[lk] = wb.Leg(lk, J, tgt[lk], lg.bones, lg.bend, lg.parent, scap=scap, scap_gain=lg.scap_gain)
        P[:, 2] -= min(0., float(P[:, 2].min()))
    m._dbg = dict(Pw=Pw, Pp=Pp, P=P, part_proc=m.mesh.part.copy(), Ya=Ya, T=T, Xs=Xs, part_src=part, src_leg=src_leg, legs=legs)
    # ---- swap the mesh, evaluate the procedural clips on the fitted skeleton
    ms = SrcMesh(); ms.V = P; ms.F = F; ms.W = Wsrc; ms.weld = weld; ms.part = part; ms.UVsrc = UV
    proc_mesh = proc_mesh0
    m.mesh = ms
    if quad: add_gait_variants(m, log, key)
    if quad and 'muzzle' in m.markers:
        # head-down targets (graze / sniff / browse): the muzzle reaches the ground GRAZE_REACH of the way from the front hooves to the
        # rest muzzle (a forward-reaching neck, as grazing ungulates do). The procedural specs put it near the front hooves, which folds
        # a long fitted neck back under the chest.
        fx = float(np.mean([lg.T[0] for k_, lg in m.legs.items() if k_.endswith('F')]))
        want = fx + GRAZE_REACH * (float(m.markers['muzzle'][1][0]) - fx)
        # long necks: at least far enough that, with the head at GRAZE_HEAD_DEG, the neck base -> head joint span is GRAZE_SPAN of the
        # neck chain length (a neck folded shorter than that curls into a hook)
        jn_ = [np.asarray(m.sk.head[m.sk.index[b_]], float) for b_ in m.neck_bones + ['head']]
        Ln_ = float(sum(np.linalg.norm(jn_[i + 1] - jn_[i]) for i in range(len(jn_) - 1)))
        lh_ = float(np.linalg.norm(np.asarray(m.markers['muzzle'][1], float) - jn_[-1]))
        hjz = .03 + lh_ * math.sin(math.radians(GRAZE_HEAD_DEG)); dz_ = float(jn_[0][2]) - hjz
        if GRAZE_SPAN * Ln_ > abs(dz_):
            want = max(want, float(jn_[0][0]) + math.sqrt((GRAZE_SPAN * Ln_) ** 2 - dz_ ** 2) + lh_ * math.cos(math.radians(GRAZE_HEAD_DEG)))
        for cl in m.clips:
            if cl.name not in ('graze', 'sniff', 'browse', 'feed'): continue
            tx = [float(ch_['target'][0]) for p_ in np.linspace(0, 1, 8, endpoint=False) for ch_ in cl.fn(p_).get('chains', []) if ch_.get('effector') == 'head']
            if not tx: continue
            dxm = want - float(np.mean(tx))
            # head attitude: the head joint -> muzzle line GRAZE_HEAD_DEG below the horizontal on average (the spec's world pitch was set
            # for the procedural head's rest attitude); the spec's bite / chew oscillation is kept
            hj = np.asarray(m.sk.head[m.sk.index['head']], float); v_ = np.asarray(m.markers['muzzle'][1], float) - hj
            rest_down = math.degrees(math.atan2(-v_[2], v_[0]))
            hp_ = [math.degrees(math.atan2(np.asarray(ch_['head_R'])[0, 2], np.asarray(ch_['head_R'])[0, 0]))
                   for p_ in np.linspace(0, 1, 8, endpoint=False) for ch_ in cl.fn(p_).get('chains', []) if ch_.get('effector') == 'head' and ch_.get('head_R') is not None]
            dpitch = (GRAZE_HEAD_DEG - rest_down - float(np.mean(hp_))) if hp_ else 0.

            def shifted(p, fn=cl.fn, dx=dxm, dp=dpitch):
                pose = fn(p)
                for ch_ in pose.get('chains', []):
                    if ch_.get('effector') != 'head': continue
                    ch_['target'] = np.asarray(ch_['target'], float) + np.array([dx, 0., 0.])
                    if ch_.get('head_R') is not None: ch_['head_R'] = wb.Ry(math.radians(dp)) @ np.asarray(ch_['head_R'], float)
                return pose
            cl.fn = shifted
            log(f'WILDLIFE_V3_HEAD_TARGET {key} {cl.name}: muzzle target {want:.2f} m (front hooves {fx:.2f}, shift {dxm * 100:+.1f} cm), '
                f'head {rest_down:.0f} deg at rest -> {GRAZE_HEAD_DEG:.0f} deg (pitch {dpitch:+.0f})')
    ev = wb.evaluate(m)
    for cl in m.clips:  # turning / settle variants share the base clip's phase; their stride is not a straight-line stride
        if getattr(cl, 'base', None): ev['checks']['stride'].pop(cl.name, None)
    # head effectors: if a grazing / sniffing frame still pushes the head below ground (beards, lips lower than the muzzle marker),
    # lower the marker by the penetration and re-solve (<= 3 passes)
    for _ in range(3):
        pen = [(-float(ev['P'][i][:, 2].min())) for i, (cl, *_r) in enumerate(ev['poses']) if cl.name in ('graze', 'sniff', 'feed', 'browse', 'peck')]
        mk_ = 'muzzle' if 'muzzle' in m.markers else 'bill_tip'
        if not pen or max(pen) < .002 or mk_ not in m.markers: break
        b_, pt_ = m.markers[mk_]; m.markers[mk_] = (b_, pt_ - np.array([0, 0, max(pen) + .002]))
        ev = wb.evaluate(m)
    # ground clamp for the rest (tail tips / manes swinging below the ground in a gallop): non-foot vertices lifted to 5 mm,
    # counted in the report
    dom_ = np.argmax(Wsrc, 1); footb = {sk.index[lg.bones[3]] for lg in m.legs.values()}
    nonfoot = ~np.isin(dom_, list(footb)); clamped = 0
    for i in range(len(ev['P'])):
        lowv = nonfoot & (ev['P'][i][:, 2] < .005) & (ev['P'][i][:, 2] > -.1)
        if lowv.any():
            clamped += int(lowv.sum()); ev['P'][i][lowv, 2] = .005
            ev['N'][i] = wb.vertex_normals(ev['P'][i], F, weld)
    ev['checks']['min_z_m'] = round(min(float(ev['P'][i][:, 2].min()) for i, (cl, *_r) in enumerate(ev['poses']) if cl.legs_check), 5)
    ev['checks']['ground_clamped_vertex_samples'] = clamped
    ch = ev['checks']
    slide = foot_slide(m, ev)
    ch['foot_slide'] = slide
    log(f'WILDLIFE_V3_FIT {key} scale {s:.4f} cpd {info} contact {ch["contact_max_err_m"]} {ch["contact_worst"]} minz {ch["min_z_m"]} '
        f'stride {[(k_, v["rel_err"]) for k_, v in ch["stride"].items()]} slide_p95 {slide["p95_m"]} ({time.time() - t0:.1f}s)')
    return dict(m=m, ev=ev, src=src, P=P, F=F, UV=UV, weld=weld, W=Wsrc, part=part, scale=s, cpd=info, proc_mesh=proc_mesh, Pw=Pw)


def foot_slide(m, ev):
    """World-space slide of planted foot vertices in distance clips: for consecutive frames where a leg is in stance (target z = 0),
    the foot-bone vertices lower than 1.5 cm in both frames move by (dx_local + stride / N) in the ground frame."""
    dom = np.argmax(m.mesh.W, 1)
    out = []; per = {}
    names = ev['names']
    for c in m.clips:
        if c.kind != 'distance' or not c.legs_check: continue
        if getattr(c, 'base', None) and getattr(c, 'turn', None) is None: continue  # settle: a blend target, not a gait
        rows = [i for i, (cc, *_r) in enumerate(ev['poses']) if cc is c]
        Nf = len(rows); adv = c.stride / Nf
        turn = getattr(c, 'turn', None)
        Rt = wb.Rz(turn / Nf) if turn is not None else None
        vals = []
        for key, leg in m.legs.items():
            fb = m.sk.index[leg.bones[3]]
            sel = np.nonzero(dom == fb)[0]
            if not len(sel): continue
            for j in range(Nf):
                i0, i1 = rows[j], rows[(j + 1) % Nf]
                l0 = ev['poses'][i0][4]['legs'].get(key); l1 = ev['poses'][i1][4]['legs'].get(key)
                if l0 is None or l1 is None or abs(float(np.asarray(l0['toe'])[2])) > 1e-6 or abs(float(np.asarray(l1['toe'])[2])) > 1e-6: continue
                p0 = ev['P'][i0][sel]; p1 = ev['P'][i1][sel]
                low = (p0[:, 2] < .015) & (p1[:, 2] < .015)
                if not low.any(): continue
                if Rt is not None: d = p1[low] @ Rt.T - p0[low]  # the body pivoted by turn / N about its origin
                else: d = p1[low] - p0[low]; d[:, 0] += adv
                vals.extend(np.linalg.norm(d[:, :2], axis=1).tolist())
        if vals:
            per[c.name] = dict(p50_m=round(float(np.percentile(vals, 50)), 4), p95_m=round(float(np.percentile(vals, 95)), 4), samples=len(vals))
            out.extend(vals)
    return dict(p95_m=round(float(np.percentile(out, 95)), 4) if out else None, max_m=round(float(max(out)), 4) if out else None, clips=per)


# ================================================================================================ textures
def raster_uv(UV, F, res):
    """Texel centres covered by each triangle in UV space -> (texel index, tri, barycentrics). UV v up (Blender)."""
    uvp = np.column_stack((UV[:, 0] * res, (1 - UV[:, 1]) * res))  # pixel coords, row 0 = top
    tex = []; tri = []; bary = []
    A = uvp[F[:, 0]]; B = uvp[F[:, 1]]; C = uvp[F[:, 2]]
    lo = np.floor(np.minimum(np.minimum(A, B), C)).astype(int); hi = np.ceil(np.maximum(np.maximum(A, B), C)).astype(int)
    for t in range(len(F)):
        x0, y0 = max(lo[t, 0], 0), max(lo[t, 1], 0); x1, y1 = min(hi[t, 0], res - 1), min(hi[t, 1], res - 1)
        if x1 < x0 or y1 < y0: continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        q = np.column_stack((xs.ravel(), ys.ravel()))
        v0 = B[t] - A[t]; v1 = C[t] - A[t]; v2 = q - A[t]
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12: continue
        b1 = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den; b2 = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den; b0 = 1 - b1 - b2
        ins = (b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4)
        if not ins.any(): continue
        qi = (q[ins, 1] - .5).astype(int) * res + (q[ins, 0] - .5).astype(int)
        tex.append(qi); tri.append(np.full(ins.sum(), t)); bary.append(np.column_stack((b0[ins], b1[ins], b2[ins])))
    tex = np.concatenate(tex); tri = np.concatenate(tri); bary = np.concatenate(bary)
    _, first = np.unique(tex, return_index=True)
    return tex[first], tri[first], bary[first]


def closest_on_tris(q, a, b, c):
    """Closest points of q (n,3) on triangles (n,3 each): barycentrics (clamped by region tests, Ericson 5.1.5)."""
    ab = b - a; ac = c - a; ap = q - a
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = q - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = q - c; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = va + vb + vc; den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    v = vb / den; w = vc / den
    bc = np.column_stack((1 - v - w, v, w))
    # vertex / edge regions
    m_a = (d1 <= 0) & (d2 <= 0); bc[m_a] = (1, 0, 0)
    m_b = (d3 >= 0) & (d4 <= d3); bc[m_b] = (0, 1, 0)
    m_c = (d6 >= 0) & (d5 <= d6); bc[m_c] = (0, 0, 1)
    m_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0) & ~(m_a | m_b | m_c)
    t = d1 / np.where(np.abs(d1 - d3) < 1e-20, 1e-20, d1 - d3); bc[m_ab] = np.column_stack((1 - t, t, 0 * t))[m_ab]
    m_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~(m_a | m_b | m_c | m_ab)
    t = d2 / np.where(np.abs(d2 - d6) < 1e-20, 1e-20, d2 - d6); bc[m_ac] = np.column_stack((1 - t, 0 * t, t))[m_ac]
    m_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~(m_a | m_b | m_c | m_ab | m_ac)
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-20, 1e-20, (d4 - d3) + (d5 - d6)); bc[m_bc] = np.column_stack((0 * t, 1 - t, t))[m_bc]
    pt = a * bc[:, :1] + b * bc[:, 1:2] + c * bc[:, 2:3]
    return bc, np.linalg.norm(pt - q, axis=1)


def proc_lookup(points, normals, Pw, Fp, proc_mesh, k=4):
    """Nearest registered procedural surface point for each query: (procedural triangle, barycentrics)."""
    tree = cKDTree(Pw)
    inc = [[] for _ in range(len(Pw))]
    for t, f in enumerate(Fp):
        for v in f: inc[v].append(t)
    mx = max(len(x) for x in inc); I = np.full((len(Pw), mx), -1, np.int64)
    for v, x in enumerate(inc): I[v, :len(x)] = x
    best_t = np.zeros(len(points), np.int64); best_b = np.zeros((len(points), 3)); best_d = np.full(len(points), np.inf)
    for s0 in range(0, len(points), 65536):
        q = points[s0:s0 + 65536]
        _, vi = tree.query(q, k)
        cand = I[vi].reshape(len(q), -1)
        for j in range(cand.shape[1]):
            t = cand[:, j]; ok = t >= 0; tt = np.where(ok, t, 0)
            f = Fp[tt]
            bc, d = closest_on_tris(q, Pw[f[:, 0]], Pw[f[:, 1]], Pw[f[:, 2]])
            d = np.where(ok, d, np.inf)
            better = d < best_d[s0:s0 + len(q)]
            idx = np.nonzero(better)[0] + s0
            best_d[idx] = d[better]; best_t[idx] = tt[better]; best_b[idx] = bc[better]
    return best_t, best_b, best_d


def bilinear(img, x, y):
    H, W = img.shape[:2]
    x = np.clip(x - .5, 0, W - 1.001); y = np.clip(y - .5, 0, H - 1.001)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


ROUGH = dict(eye=.08, bill=.45, hoof=.5, horn=.45, antler=.55, toe=.55, tarsus=.6, web=.55, udder=.55, nose=.4)
SHEEN_OFF = {'eye', 'bill', 'horn', 'antler', 'toe', 'tarsus', 'web'}


def build_textures(fit, key, c, out_dir, log):
    m = fit['m']; res = c.get('texture_px', 2048)
    src_dir = fit['src']['dir']
    alb = np.asarray(Image.open(src_dir / 'albedo.png').convert('RGB'), np.float64) / 255.
    assert alb.shape[0] == res, (alb.shape, res)
    strip_rows = 0
    if fit.get('bird_reserved') is not None:  # source texture squeezed into the top (1 - RESERVED); legs / wing blades below
        strip_rows = int(round(RESERVED * res))

        def squeeze(img, fill):
            top = np.asarray(Image.fromarray(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((res, res - strip_rows), Image.LANCZOS), np.float64) / 255.
            out = np.empty_like(img); out[:res - strip_rows] = top; out[res - strip_rows:] = fill
            return out
        alb = squeeze(alb, np.median(alb.reshape(-1, 3), 0)); alb[res - strip_rows:] = fit['bird_reserved']
    # correspondence on a coarser grid (procedural colours are smooth at that scale), upsampled
    cres = min(res, 1024)
    tex, tri, bary = raster_uv(fit['UV'], fit['F'], cres)
    P = fit['P']; F = fit['F']
    pts = (P[F[tri, 0]] * bary[:, :1] + P[F[tri, 1]] * bary[:, 1:2] + P[F[tri, 2]] * bary[:, 2:3])
    pm = fit['proc_mesh']
    pt, pb, pd = proc_lookup(pts, None, fit['Pw'], pm.F, pm)
    Fp = pm.F
    uvpx = pm.UVpx[Fp[pt, 0]] * pb[:, :1] + pm.UVpx[Fp[pt, 1]] * pb[:, 1:2] + pm.UVpx[Fp[pt, 2]] * pb[:, 2:3]
    part = pm.part[Fp[pt, np.argmax(pb, 1)]]
    kinds = np.array([p.kind for p in m.parts])[part]
    # procedural variant colours (sRGB atlas, tiles side by side)
    m_proc = wb.build_model(key)
    ptex, _ctx, _ao = wb.bake_texture(m_proc)
    pres = m_proc.tile; V = len(m_proc.variants)
    variants = list(m_proc.variants)
    v0 = c.get('variant0', variants[0]); assert v0 in variants, (key, v0, variants)
    vi0 = variants.index(v0)
    # per-texel kind / roughness / sheen on the coarse grid
    is_hoof = np.zeros(len(tex), bool)
    if any(p.kind == 'leg' for p in m.parts):
        hz = np.array([p.tags.get('hoof_z', 0.) if p.kind == 'leg' else 0. for p in m.parts])[part]
        is_hoof = (kinds == 'leg') & (pts[:, 2] < hz * 1.05)
    rough = np.full(len(tex), .82 if m.body_class != 'bird' else .7)
    for kk, r in ROUGH.items(): rough[kinds == kk] = r
    rough[is_hoof] = ROUGH['hoof']
    sheen = np.where(np.isin(kinds, list(SHEEN_OFF)) | is_hoof, 0., 1. if m.body_class != 'bird' else .55)
    keepk = (np.isin(kinds, ('eye', 'horn', 'antler', 'bill', 'toe', 'tarsus', 'web')) | is_hoof).astype(float)
    def grid(vals, fill):
        g = np.full((cres * cres,) + vals.shape[1:], fill, np.float64); g[tex] = vals; return g.reshape((cres, cres) + vals.shape[1:])
    cover = grid(np.ones(len(tex)), 0.)
    def dilate_fill(img, cov, iters=24):
        img = img.copy(); cov = cov > 0
        for _ in range(iters):
            if cov.all(): break
            acc = np.zeros_like(img); n = np.zeros(cov.shape)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                sh = np.roll(np.roll(img * cov[..., None] if img.ndim == 3 else img * cov, dy, 0), dx, 1); sc = np.roll(np.roll(cov, dy, 0), dx, 1)
                acc += sh; n += sc
            new = (~cov) & (n > 0)
            img[new] = (acc[new] / n[new][..., None]) if img.ndim == 3 else acc[new] / n[new]
            cov = cov | new
        return img
    def up(img):
        z = res / cres
        return ndimage.zoom(img, (z, z) + (1,) * (img.ndim - 2), order=1, mode='nearest')
    mask = np.stack([up(dilate_fill(grid(rough, .82), cover)), up(dilate_fill(grid(sheen, 0.), cover)), np.ones((res, res))], -1)
    # source fine detail: luminance / guided base (linear)
    alin = srgb2lin(alb)
    L = (alin * np.array([.2126, .7152, .0722])).sum(-1) + 1e-4
    # fine detail (fur / wool / feather texture) = band-pass of log luminance; suppressed across the source's own large colour
    # patterns (Holstein patches etc.): there the large-scale field has a strong gradient
    lL = np.log(L); px = res / 1024.
    if c.get('recolour', 'ratio') == 'detail':
        # patterned source (e.g. a Holstein): split the hide into its pattern classes (2-means on the smoothed log luminance), then
        # take the hide detail relative to the local mean of the texel's own class (masked Gaussian): fur, wrinkles and the medium-scale
        # shading inside each patch survive, the patch edges do not (v3.0 kept only a 4 px band-pass with the edges suppressed: the
        # re-coloured variants read as flat paint)
        sm = ndimage.gaussian_filter(lL, 3 * px); v_ = sm[np.isfinite(sm)].ravel()
        lo_, hi_ = np.percentile(v_, 20), np.percentile(v_, 80)
        for _ in range(12):
            th = (lo_ + hi_) / 2; lo_, hi_ = v_[v_ < th].mean() if (v_ < th).any() else lo_, v_[v_ >= th].mean() if (v_ >= th).any() else hi_
        cls = (sm >= (lo_ + hi_) / 2).astype(float)
        d = np.zeros_like(lL)
        for cm in (cls, 1 - cls):
            w_ = ndimage.gaussian_filter(cm, 24 * px) + 1e-6
            mu = ndimage.gaussian_filter(lL * cm, 24 * px) / w_
            d += cm * (lL - mu)
        amb = ndimage.gaussian_filter(cls, 5 * px); amb = np.clip(np.abs(amb - .5) * 2, 0, 1) ** 2  # 0 at patch edges (halo, anti-aliasing)
        detail = np.exp(np.clip(d * amb, -.45, .35))
    else:
        d = lL - ndimage.gaussian_filter(lL, 4 * px)
        Gl = ndimage.gaussian_filter(lL, 12 * px)
        E = np.hypot(*np.gradient(Gl)) * 12 * px
        detail = np.exp(np.clip(d * np.exp(-(E / .35) ** 2), -.7, .5))
    keep_g = ndimage.gaussian_filter(up(dilate_fill(grid(keepk, 0.), cover)), 1.5)
    tiles = []
    for vi, vn in enumerate(variants):
        col = ptex[:, vi * pres:(vi + 1) * pres]
        cv = bilinear(srgb2lin(col), uvpx[:, 0], uvpx[:, 1])
        cvg = up(dilate_fill(grid(cv, 0.), cover))
        if vn == v0:
            t_ = alb.copy()
            tiles.append(t_); continue
        # dark source features (eyes, nostrils, hoof soles) stay as they are
        # source colour kept on eyes, horns / antlers, bills, feet and hooves (dark source fur patterns are re-coloured)
        keep = keep_g[..., None]
        if c.get('recolour', 'ratio') == 'ratio':
            # unpatterned sources: source x (procedural variant / procedural source variant) at the same correspondence, so
            # registration errors cancel and the source's own shading / fur detail are kept
            # luminance: source x (procedural variant / procedural source-variant luminance); chroma: the procedural variant's
            c0v = bilinear(srgb2lin(ptex[:, vi0 * pres:(vi0 + 1) * pres]), uvpx[:, 0], uvpx[:, 1])
            lw = np.array([.2126, .7152, .0722])
            lr = np.clip(((cv @ lw) + .005) / ((c0v @ lw) + .005), .12, 6.)
            chroma = cv / ((cv @ lw)[:, None] + 1e-4)
            lrg = up(ndimage.gaussian_filter(dilate_fill(grid(np.log(lr), 0.), cover), 1.5))
            chg = up(ndimage.gaussian_filter(dilate_fill(grid(chroma, 1.), cover), (1.5, 1.5, 0)))
            outl = np.clip(chg * (L * np.exp(lrg))[..., None], 0, 1) * (1 - keep) + alin * keep
        else:  # patterned sources (e.g. Holstein): procedural variant colour x source fine detail
            outl = cvg * detail[..., None] * (1 - keep) + alin * keep
        tiles.append(lin2srgb(outl))
    if fit.get('bird_reserved_variants') is not None:
        for vi_, t_ in enumerate(tiles): t_[res - strip_rows:] = fit['bird_reserved_variants'][vi_]
    atlas = np.concatenate(tiles, 1)
    has_alpha = (src_dir / 'alpha.png').exists()
    if has_alpha:  # opacity of hair / feather cards (masked material), the same for every variant
        al = np.asarray(Image.open(src_dir / 'alpha.png').convert('L'), np.float64) / 255.
        if strip_rows: al = squeeze(np.repeat(al[..., None], 3, -1), 1.)[..., 0]
        atlas = np.concatenate([atlas, np.tile(al, (1, len(tiles)))[..., None]], -1)
    Image.fromarray(np.round(np.clip(atlas, 0, 1) * 255).astype(np.uint8)).save(out_dir / f'{key}_basecolor.png')
    Image.fromarray(np.round(np.clip(mask, 0, 1) * 255).astype(np.uint8)).save(out_dir / f'{key}_mask.png')
    nrm = Image.open(src_dir / 'normal.png').convert('RGB')
    if strip_rows:
        nrm = Image.fromarray(np.round(squeeze(np.asarray(nrm, np.float64) / 255., np.array([.5, .5, 1.])) * 255).astype(np.uint8))
    nrm.save(out_dir / f'{key}_normal.png')
    log(f'WILDLIFE_V3_TEX {key} variants {variants} (source tile {v0}) corr_p95 {np.percentile(pd, 95):.4f} m')
    return dict(variants=variants, variant0=v0, tile_px=res, correspondence_p95_m=round(float(np.percentile(pd, 95)), 4), alpha_mask=bool(has_alpha))


# ================================================================================================ birds: plumage transfer
KEEP_PROC_BIRD = ('eye', 'tarsus', 'toe', 'web')


def fit_bird(key, cfg, out_dir, log):
    """Birds keep the procedural body (feather-blade wings, wing fold, legs, flap / glide / walk clips: tools/wildlife_bodies_v1.py)
    and take their plumage from a scanned / modelled bird in a spread-wing pose: every procedural texel (its 3D bind position on the
    spread-wing bind pose) is mapped through a non-rigid registration (per-axis bbox alignment + CPD) onto the source surface,
    preferring the side whose normal agrees (upper / under wing), and samples the source's baked albedo. Eyes and bare legs / feet
    stay procedural, as does anything farther than 12 % of the body length from the source surface (tucked legs, folded-away parts).
    Other colour variants: the procedural variant's chroma x source luminance x procedural luminance ratio. Detail normal map from
    the transferred plumage luminance (feather edges / barbs)."""
    t0 = time.time(); c = cfg[key]
    m = wb.MODELS[key](); m.tile = c.get('texture_px', 1024); m.build()
    src = load_source(key)
    Ps, Fs, UVs, welds = src['P'], src['F'], src['UV'], src['weld']
    Pp = m.mesh.V; Fp = m.mesh.F
    # scale: wingspan of the spread bind pose vs the source span (wings along y)
    span_p = float(np.ptp(Pp[:, 1])); span_s = float(np.ptp(Ps[:, 1]))
    s = span_p / span_s; Ps = Ps * s; Ps[:, 2] -= Ps[:, 2].min()
    Ns = vertex_normals(Ps, Fs, welds)
    lo_p, hi_p = Pp.min(0), Pp.max(0); lo_s, hi_s = Ps.min(0), Ps.max(0)
    sc = (hi_s - lo_s) / np.maximum(hi_p - lo_p, 1e-9)
    c0 = (lo_p + hi_p) / 2; c1 = (lo_s + hi_s) / 2

    def aff(x): return (np.asarray(x, float) - c0) * sc + c1
    kinds_p = np.array([p.kind for p in m.parts])
    reg_parts = ~np.isin(kinds_p[m.mesh.part], KEEP_PROC_BIRD + ('thigh',))
    keepF = Fp[np.all(reg_parts[Fp], 1)]
    size = float(np.ptp(Ps, 0).max())
    Ys = sample_surface(Pp, keepF, c.get('cpd_points', 1400), 1); Xs = sample_surface(Ps, Fs, c.get('cpd_points', 1400) * 2, 2)
    Ya = aff(Ys); beta = c.get('cpd_beta', .05) * size
    W, T, info = cpd_nonrigid(Xs, Ya, beta, c.get('cpd_lambda', 2.))
    dS = T - Ya; stree = cKDTree(Ya); spacing = float(np.median(stree.query(Ya, 2)[0][:, 1]))

    def warp(x):
        xa = aff(x); dd_, ii_ = stree.query(xa, 8); w_ = np.exp(-(dd_ / (1.5 * spacing)) ** 2) + 1e-12
        return xa + np.einsum('nk,nkd->nd', w_ / w_.sum(1, keepdims=True), dS[ii_])
    # ---- procedural texels -> source surface
    tex_p, ctx, _ao = wb.bake_texture(m)
    res = m.tile; V = len(m.variants); variants = list(m.variants)
    v0 = c.get('variant0', variants[0]); vi0 = variants.index(v0)
    Q = warp(ctx.P)
    Nq = ctx.N  # bind normals (the registration is mostly translation / scale: good enough for the side test)
    stri, sbar, sd = surface_lookup(Q, Nq, Ps, Fs, Ns)
    suv = UVs[Fs[stri, 0]] * sbar[:, :1] + UVs[Fs[stri, 1]] * sbar[:, 1:2] + UVs[Fs[stri, 2]] * sbar[:, 2:3]
    alb = np.asarray(Image.open(src['dir'] / 'albedo.png').convert('RGB'), np.float64) / 255.
    H_, W_ = alb.shape[:2]
    scol = bilinear(srgb2lin(alb), suv[:, 0] * W_, (1 - suv[:, 1]) * H_)
    blen = float(m.spec['body_len'])
    wsrc = np.clip((.12 * blen - sd) / (.04 * blen), 0, 1) * (~np.isin(ctx.kind, KEEP_PROC_BIRD))
    pv0 = srgb2lin(tex_p[:, vi0 * res:(vi0 + 1) * res].reshape(-1, 3)[ctx.idx])
    lw = np.array([.2126, .7152, .0722])
    # exposure: scans / textures are often baked dark or bright; match the source's median plumage luminance to the procedural
    # variant it represents (procedural colours are calibrated to field-guide references), within a factor 0.6 .. 2.5
    body = wsrc > .5
    gain = float(np.clip(np.median(pv0[body] @ lw) / max(np.median(scol[body] @ lw), 1e-4), .6, 2.5)) if body.any() else 1.
    scol = scol * gain
    tiles = []
    for vi, vn in enumerate(variants):
        pv = srgb2lin(tex_p[:, vi * res:(vi + 1) * res].reshape(-1, 3)[ctx.idx])
        if vi == vi0: tgt = scol
        else:
            lr = np.clip(((pv @ lw) + .005) / ((pv0 @ lw) + .005), .12, 6.)
            tgt = pv / ((pv @ lw)[:, None] + 1e-4) * ((scol @ lw) * lr)[:, None]
        col = tgt * wsrc[:, None] + pv * (1 - wsrc[:, None])
        img = np.tile(np.median(col, 0), (res * res, 1)); img[ctx.idx] = np.clip(col, 0, 1)
        tiles.append(lin2srgb(img.reshape(res, res, 3)))
    Image.fromarray(np.round(np.clip(np.concatenate(tiles, 1), 0, 1) * 255).astype(np.uint8)).save(out_dir / f'{key}_basecolor.png')
    # detail normal from the transferred plumage luminance; mask: roughness / sheen per part kind
    Lg = np.full(res * res, np.nan); Lg[ctx.idx] = np.log((lin2srgb(scol) @ lw) + .02)
    Lg = np.where(np.isnan(Lg), np.nanmedian(Lg), Lg).reshape(res, res)
    hp = Lg - ndimage.gaussian_filter(Lg, 2.)
    gy, gx = np.gradient(ndimage.gaussian_filter(hp, .7))
    k = c.get('bump', .35)
    nrm = np.stack([-gx * k, gy * k, np.ones_like(gx)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    wmap = np.zeros(res * res); wmap[ctx.idx] = wsrc; wmap = wmap.reshape(res, res)
    nrm = nrm * wmap[..., None] + np.array([0, 0, 1.]) * (1 - wmap[..., None]); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    Image.fromarray(np.round((nrm * .5 + .5) * 255).astype(np.uint8)).save(out_dir / f'{key}_normal.png')
    rough = np.full(res * res, .82); sheen = np.full(res * res, .3)
    for kk, r in ROUGH.items():
        sel = ctx.idx[ctx.kind == kk]; rough[sel] = r
    sel = ctx.idx[np.isin(ctx.kind, list(SHEEN_OFF))]; sheen[sel] = 0
    mask = np.stack([rough.reshape(res, res), sheen.reshape(res, res), np.ones((res, res))], -1)
    Image.fromarray(np.round(mask * 255).astype(np.uint8)).save(out_dir / f'{key}_mask.png')
    # ---- animation: the procedural clips unchanged
    ev = wb.evaluate(m)
    ch = ev['checks']; ch['foot_slide'] = foot_slide(m, ev)
    UV = np.column_stack((m.mesh.UVpx[:, 0] / res, 1 - m.mesh.UVpx[:, 1] / res))
    info.update(exposure_gain=round(gain, 3), scale=round(s, 6), plumage_from_source=round(float((wsrc > .5).mean()), 3), surface_dist_p50_m=round(float(np.median(sd)), 4))
    log(f'WILDLIFE_V3_BIRD {key} scale {s:.4f} cpd {info} contact {ch["contact_max_err_m"]} minz {ch["min_z_m"]} slide_p95 {ch["foot_slide"]["p95_m"]} '
        f'({time.time() - t0:.1f}s)')
    tex = dict(variants=variants, variant0=v0, tile_px=res, alpha_mask=False, plumage_transfer=True)
    return dict(m=m, ev=ev, src=src, P=m.mesh.V, F=m.mesh.F, UV=UV, weld=m.mesh.weld, W=m.mesh.W, part=m.mesh.part, scale=s, cpd=info), tex


def surface_lookup(Q, Nq, P, F, N, k=8):
    """Closest source surface point per query, preferring triangles whose normal agrees with the query normal (upper / under
    side of a thin wing): returns (triangle, barycentrics, distance)."""
    tree = cKDTree(P)
    inc = [[] for _ in range(len(P))]
    for t, f in enumerate(F):
        for v in f: inc[v].append(t)
    mx = max(len(x) for x in inc); I = np.full((len(P), mx), -1, np.int64)
    for v, x in enumerate(inc): I[v, :len(x)] = x
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    bt = np.zeros(len(Q), np.int64); bb = np.zeros((len(Q), 3)); bd = np.full(len(Q), np.inf); bs = np.full(len(Q), np.inf)
    for s0 in range(0, len(Q), 32768):
        q = Q[s0:s0 + 32768]; nq = Nq[s0:s0 + 32768]
        _, vi = tree.query(q, k)
        cand = I[vi].reshape(len(q), -1)
        for j in range(cand.shape[1]):
            t = cand[:, j]; ok = t >= 0; tt = np.where(ok, t, 0); f = F[tt]
            bc, d = closest_on_tris(q, P[f[:, 0]], P[f[:, 1]], P[f[:, 2]])
            agree = np.sum(fn[tt] * nq, 1)
            score = np.where(ok, d * (1 + 2.5 * (agree < 0)), np.inf)
            better = score < bs[s0:s0 + len(q)]
            idx = np.nonzero(better)[0] + s0
            bs[idx] = score[better]; bd[idx] = d[better]; bt[idx] = tt[better]; bb[idx] = bc[better]
    return bt, bb, bd


# ================================================================================================ birds: source mesh on the procedural bird rig
BIRD_LEG_KINDS = ('thigh', 'tarsus', 'toe', 'web')
BIRD_WING_KINDS = ('wing', 'sec', 'prim')
RESERVED = .25  # bottom fraction of a bird texture reserved for the procedural legs / feet and folded-wing blades


def wing_profile(Q, u, nb=24):
    """Leading / trailing edge (max / min chord coordinate) per span bin. Q: (n, 2) = (span, chord) coordinates."""
    edges = np.linspace(0, 1, nb + 1); le = np.full(nb, np.nan); te = np.full(nb, np.nan)
    for i in range(nb):
        sel = (u >= edges[i]) & (u <= edges[i + 1])
        if sel.sum() >= 3: le[i] = np.percentile(Q[sel, 1], 98); te[i] = np.percentile(Q[sel, 1], 2)
    ok = ~np.isnan(le); cen = (edges[:-1] + edges[1:]) / 2
    le = np.interp(cen, cen[ok], le[ok]); te = np.interp(cen, cen[ok], te[ok])
    return cen, le, te


def fit_bird_mesh(key, cfg, out_dir, log):
    """Birds from a spread-wing source mesh (flight-pose model or taxidermy): the source body / head / tail are registered to the
    procedural bird (bbox alignment + CPD), its wings get a geometric wing chain (span axis, leading edge; shoulder / elbow / wrist /
    tip at the procedural bone fractions) and are re-posed level with the span along y (the procedural bind) before skinning; wing
    vertices then take the procedural wing weights (arm bones + every secondary / primary feather bone, so the fold stacks the
    feathers) by their normalised (span, chord) position; legs and feet are the procedural ones (appended geometry, coloured in a
    reserved strip of the texture) because flight-pose sources tuck or dangle them. All procedural clips run unchanged."""
    t0 = time.time(); c = cfg[key]
    m = wb.build_model(key); S = m.spec; sk = m.sk
    src = load_source(key)
    P, F, UV, weld = src['P'].copy(), src['F'], src['UV'].copy(), src['weld']
    Pp = m.mesh.V.copy(); Fp = m.mesh.F; Wp = m.mesh.W.copy(); proc_mesh0 = m.mesh
    kinds_p = np.array([p.kind for p in m.parts]); kp = kinds_p[m.mesh.part]
    p_leg = np.isin(kp, BIRD_LEG_KINDS); p_wing = np.isin(kp, BIRD_WING_KINDS); p_body = ~p_leg & ~p_wing
    # ---- scale + place: body length (central slab) to the procedural body; the source body centre onto the procedural one
    def slab(X, frac): return X[np.abs(X[:, 1]) < frac * np.ptp(X[:, 1])]
    Lp = np.ptp(slab(Pp[p_body], .5)[:, 0]); Ls = np.ptp(slab(P, .08)[:, 0])
    s = Lp / Ls; P = P * s
    W_half = S['body_w'] / 2
    y_root = 1.3 * W_half
    s_wing = np.abs(P[:, 1] - np.median(P[:, 1])) > y_root
    P[:, 1] -= np.median(P[~s_wing, 1])
    s_wing = np.abs(P[:, 1]) > y_root
    bp = Pp[p_body]; bs = P[~s_wing]
    shift = (bp.min(0) + bp.max(0)) / 2 - (bs.min(0) + bs.max(0)) / 2; shift[1] = 0
    P = P + shift
    # drop dangling source legs (small components hanging below the body): the procedural legs replace them
    from scipy.sparse.csgraph import connected_components
    from scipy import sparse
    g = int(weld.max()) + 1; Fg = weld[F]
    A0 = sparse.coo_matrix((np.ones(len(Fg) * 3), (Fg.ravel(), np.roll(Fg, 1, 1).ravel())), shape=(g, g))
    ncomp, lab = connected_components(A0, directed=False)
    labv = lab[weld]; sizes = np.bincount(labv, minlength=ncomp)
    body_bottom = float(P[~s_wing, 2].min())
    drop = np.zeros(len(P), bool)
    for ci in range(ncomp):
        sel = labv == ci
        if sizes[ci] < .04 * len(P) and P[sel, 2].mean() < body_bottom + .35 * np.ptp(P[~s_wing, 2]) and not s_wing[sel].any():
            drop |= sel
    # attached hanging legs: anything of the body column below the procedural belly
    belly = float(Pp[kp == 'body', 2].min())
    drop |= ~s_wing & (P[:, 2] < belly - .01 * np.ptp(Pp[p_body], 0).max())
    if drop.any():
        keepv = ~drop; remap = -np.ones(len(P), np.int64); remap[keepv] = np.arange(keepv.sum())
        F = remap[F[np.all(keepv[F], 1)]]; P = P[keepv]; UV = UV[keepv]; weld = np.unique(weld[keepv], return_inverse=True)[1].ravel()
        s_wing = s_wing[keepv]
    Ns = vertex_normals(P, F, weld)
    # ---- body registration (procedural body / neck / head / tail vs source non-wing)
    lo_p, hi_p = bp.min(0), bp.max(0); lo_s, hi_s = P[~s_wing].min(0), P[~s_wing].max(0)
    sc = (hi_s - lo_s) / np.maximum(hi_p - lo_p, 1e-9); sc[1] = sc[0]
    c0 = (lo_p + hi_p) / 2

    def aff(x): return (np.asarray(x, float) - c0) * sc + c0
    size = float(np.ptp(P[~s_wing], 0).max())
    keepF_p = Fp[np.all(p_body[Fp], 1)]; keepF_s = F[np.all(~s_wing[F], 1)]
    Ys = sample_surface(Pp, keepF_p, 1000, 1); Xs = sample_surface(P, keepF_s, 2000, 2)
    Ya = aff(Ys); beta = c.get('cpd_beta', .07) * size
    _W, T, info = cpd_nonrigid(Xs, Ya, beta, c.get('cpd_lambda', 2.))
    dS = T - Ya; stree = cKDTree(Ya); spacing = float(np.median(stree.query(Ya, 2)[0][:, 1]))

    def shep(x):
        dd_, ii_ = stree.query(x, 8); w_ = np.exp(-(dd_ / (1.5 * spacing)) ** 2) + 1e-12
        return np.einsum('nk,nkd->nd', w_ / w_.sum(1, keepdims=True), dS[ii_])
    Pa = aff(Pp); Pw = Pa + shep(Pa) * p_body[:, None]; dV = Pw - Pa
    H0 = np.array(sk.head); Hw = np.array([aff(h_) for h_ in H0])
    # head subtree / neck: head displacement (as quadrupeds)
    def subtree(root):
        out = [sk.index[root]]; i_ = 0
        while i_ < len(out): out += [j for j, p_ in enumerate(sk.parent) if p_ == out[i_]]; i_ += 1
        return out
    hp_ = np.isin(kp, ('head', 'bill'))
    dh_head = (Pw[hp_] - Pa[hp_]).mean(0)
    for bi in subtree('head'): Hw[bi] = aff(H0[bi]) + dh_head
    nb = [sk.index[b] for b in m.neck_bones] + [sk.index['head']]
    Lc = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(H0[nb], axis=0), axis=1))]); Lc /= max(Lc[-1], 1e-9)
    for t_, bi in zip(Lc[:-1], nb[:-1]): Hw[bi] = aff(H0[bi]) + t_ * dh_head
    tb = [sk.index[b] for b in ['tail'] + [bn for bn, _f in m.tail_fan]]
    tl_ = kp == 'tailf'
    if tl_.any():
        dt_ = (Pw[tl_] - Pa[tl_]).mean(0)
        for bi in tb: Hw[bi] = aff(H0[bi]) + dt_
    # ---- wings: span axis / leading edge per side; joints at the procedural bone fractions
    semi_eff = S['semispan'] - abs(S['shoulder'][1])
    fr = np.array([0, S['hum'], S['hum'] + S['fore'], S['hum'] + S['fore'] + S['hand']]) / semi_eff
    W_init = np.zeros((len(P), len(sk.names)))
    wing_fit = {}
    for side, sg in (('L', 1), ('R', -1)):
        sel = s_wing & (np.sign(P[:, 1]) == sg)
        Sj = Hw[sk.index[f'{side}_hum']].copy()
        Q = P[sel] - Sj
        cov = np.cov(Q.T); ev_, evec = np.linalg.eigh(cov)
        d = evec[:, 2]; d = d * np.sign(d[1] * sg)
        n = evec[:, 0]; n = n * (1 if n[2] >= 0 else -1)
        a = np.array([1., 0, 0]) - d * d[0] - n * n[0]; a /= np.linalg.norm(a)
        proj = Q @ d; Lw = float(np.percentile(proj, 99.5))
        u = np.clip(proj / Lw, 0, 1)
        cen, le, te = wing_profile(np.column_stack((u, Q @ a)), u)
        J = []
        for f_ in fr:
            uu = min(f_, .98); lev = np.interp(uu, cen, le); tev = np.interp(uu, cen, te)
            near_ = np.abs(u - uu) < .06
            J.append(Sj + d * (uu * Lw) + a * (lev - .12 * (lev - tev)) + n * (float(np.median((Q @ n)[near_])) if near_.any() else 0.))
        J[0] = Sj
        wing_fit[side] = dict(J=J, d=d, n=n, a=a, L=Lw)
        for b, j in zip([f'{side}_fore', f'{side}_hand'], J[1:3]): Hw[sk.index[b]] = j
        # provisional arm-chain weights for the re-pose
        chain = [Sj - sg * np.array([0, y_root * .6, 0]), Sj, J[1], J[2], J[3] + d * .3 * Lw]
        wd = wb.chain_weights(P[sel], chain, ['body', f'{side}_hum', f'{side}_fore', f'{side}_hand'], [y_root * .4, .05 * Lw, .05 * Lw])
        for bn, w_ in wd.items(): W_init[np.nonzero(sel)[0], sk.index[bn]] += w_
    W_init[~s_wing, sk.index['body']] = 1.
    W_init /= np.maximum(W_init.sum(1, keepdims=True), 1e-12)
    # ---- re-pose the source wings level, span along +-y, chord along +x (the procedural bind)
    sk.head = [h_ for h_ in Hw]
    wrot = {}
    for side, sg in (('L', 1), ('R', -1)):
        J = wing_fit[side]['J']; n = wing_fit[side]['n']
        for bn, a_, b_ in ((f'{side}_hum', J[0], J[1]), (f'{side}_fore', J[1], J[2]), (f'{side}_hand', J[2], J[3])):
            wrot[bn] = wb.frame_from([0, sg, 0], [0, 0, 1.]) @ wb.frame_from(b_ - a_, n).T
    R, H = sk.fk(wrot=wrot)
    msi = SrcMesh(); msi.V = P; msi.F = F; msi.W = W_init; msi.weld = weld
    P = wb.skin(msi, R, H, sk.H0)
    for side in ('L', 'R'):
        for bn in (f'{side}_hum', f'{side}_fore', f'{side}_hand'): Hw[sk.index[bn]] = H[sk.index[bn]]
    # feather bones: procedural roots relative to their arm bone, scaled to the source wing
    for side, sg in (('L', 1), ('R', -1)):
        kL = wing_fit[side]['L'] / semi_eff
        for bn in [x for x in sk.names if x.startswith(f'{side}_s') or x.startswith(f'{side}_p')]:
            bi = sk.index[bn]; par = sk.parent[bi]
            Hw[bi] = Hw[par] + (H0[bi] - H0[par]) * kL
    sk.head = [h_ for h_ in Hw]
    Ns = vertex_normals(P, F, weld)
    # ---- weights. Wings: procedural wing weights by normalised (span, chord); body: nearest registered procedural body vertex
    B = len(sk.names); Wsrc = np.zeros((len(P), B)); cage = {}
    for side, sg in (('L', 1), ('R', -1)):
        Sj = Hw[sk.index[f'{side}_hum']]
        def uc(X, Sx, L_):
            uu = np.clip((sg * (X[:, 1] - Sx[1])) / L_, 0, 1.05)
            cen, le, te = wing_profile(np.column_stack((np.minimum(uu, 1), X[:, 0])), np.minimum(uu, 1))
            lev = np.interp(uu, cen, le); tev = np.interp(uu, cen, te)
            return np.column_stack((uu, (lev - X[:, 0]) / np.maximum(lev - tev, 1e-6)))
        sel_s = s_wing & (np.sign(P[:, 1]) == sg)
        sel_p = p_wing & (np.sign(Pp[:, 1]) == sg)
        Sp = H0[sk.index[f'{side}_hum']]
        Up = uc(Pp[sel_p], Sp, semi_eff); Us = uc(P[sel_s], Sj, wing_fit[side]['L'])
        t_ = cKDTree(Up * np.array([1., .5]))
        dd_, ii_ = t_.query(Us * np.array([1., .5]), 6); w_ = 1 / (dd_ + 1e-3); w_ /= w_.sum(1, keepdims=True)
        Wsrc[np.nonzero(sel_s)[0]] = np.einsum('nk,nkb->nb', w_, Wp[np.nonzero(sel_p)[0][ii_]])
        cage[side] = (np.nonzero(sel_s)[0], np.nonzero(sel_p)[0][ii_], w_, Us, np.nonzero(sel_p)[0], Up)
    bidx = np.nonzero(p_body)[0]; tree = cKDTree(Pw[p_body])
    Nw = vertex_normals(Pw, Fp, m.mesh.weld)
    dd, ii = tree.query(P[~s_wing], 8); ii = bidx[ii]
    agree = np.einsum('nkd,nd->nk', Nw[ii], Ns[~s_wing])
    wgt = np.exp(-(dd / np.maximum(dd[:, :1] * 2.5, size * .01)) ** 2) * (np.clip(agree, 0, 1) ** 2 + .02); wgt /= wgt.sum(1, keepdims=True)
    Wsrc[~s_wing] = np.einsum('nk,nkb->nb', wgt, Wp[ii])
    part = np.zeros(len(P), np.int64)
    pv = np.zeros(((~s_wing).sum(), len(m.parts))); np.add.at(pv, (np.repeat(np.arange((~s_wing).sum()), 8), m.mesh.part[ii].ravel()), wgt.ravel())
    part[~s_wing] = np.argmax(pv, 1)
    part[s_wing] = [next(i for i, p in enumerate(m.parts) if p.name == ('wing_L' if y > 0 else 'wing_R')) for y in P[s_wing, 1]]
    A = adjacency(F, weld, len(P))
    Wg = np.zeros((A.shape[0], B)); cnt = np.zeros(A.shape[0]); np.add.at(Wg, weld, Wsrc); np.add.at(cnt, weld, 1); Wg /= cnt[:, None]
    for _ in range(c.get('smooth_iters', 3)): Wg = .5 * Wg + .5 * (A @ Wg)
    Wsrc = Wg[weld]; Wsrc /= np.maximum(Wsrc.sum(1, keepdims=True), 1e-12)
    # ---- procedural legs (hip displacement) and procedural folded-wing feather blades appended; their texels live in the reserved
    # bottom quarter of the texture (4 squares: legs, left wing blades, right wing blades, spare); the source texture is squeezed above.
    # Blade texels take the source wing colour at the same (span, chord) position and side (upper / under surface); legs keep
    # their procedural colours. Folded-wing frames show the blades (a scanned wing cannot fold), flight frames the scanned wing.
    res = int(c.get('texture_px', 2048)); q = int(round(RESERVED * res))
    alb_src = np.asarray(Image.open(src['dir'] / 'albedo.png').convert('RGB'), np.float64) / 255.
    reserved = np.tile(np.median(alb_src.reshape(-1, 3), 0), (q, res, 1))
    n_src = len(P)
    legv = np.nonzero(p_leg)[0]
    disp = {}
    for side in ('L', 'R'):
        b0 = sk.index[f'{side}_thigh']; disp[side] = Hw[b0] - H0[b0]; disp[side][2] = 0.  # legs keep the procedural standing height
        for bn in m.legs[side].bones[1:]: Hw[sk.index[bn]] = H0[sk.index[bn]] + disp[side]
    m2 = wb.build_model(key); ptex2, _c2, _a2 = wb.bake_texture(m2); pres = m2.tile
    vi0 = m2.variants.index(c.get('variant0', m2.variants[0]))
    Np_ = vertex_normals(Pp, Fp, m.mesh.weld); Ns_r = vertex_normals(P, F, weld)
    Psrc_r = P.copy(); Fsrc = F.copy()

    def place(part_ids, sq):
        """Re-pack these procedural parts into square sq of the reserved region: returns per-vertex UVs (Blender, v up) and the
        texel context (positions / normals / parts of every texel)."""
        parts = [m.parts[i] for i in part_ids]; saved = [p_.rect for p_ in parts]
        wb.pack_atlas(parts, q); ctx = wb.texel_context(parts, q); rects = [p_.rect for p_ in parts]
        for p_, r_ in zip(parts, saved): p_.rect = r_
        uvs = {}
        for pi, (x0, y0, w0, h0) in zip(part_ids, rects):
            vv = np.nonzero(m.mesh.part == pi)[0]; st = m.mesh.st[vv]
            px = x0 + st[:, 1] / (2 * math.pi) * w0 + sq * q; py = y0 + st[:, 0] * h0 + (res - q)
            uvs[pi] = (vv, np.column_stack((px / res, 1 - py / res)))
        return uvs, ctx, part_ids

    def put(ctx, sq, col):
        y_ = ctx.idx // q; x_ = ctx.idx % q
        reserved[y_, x_ + sq * q] = col
    blocks = []
    leg_parts = sorted(set(m.mesh.part[legv].tolist()))
    uvs, ctx, pids = place(leg_parts, 0)
    # procedural leg colours (source variant) at the texels' original atlas positions
    pi_ = np.array(pids)[ctx.part]; r_ = np.array([m2.parts[i].rect for i in pi_])
    ox = r_[:, 0] + ctx.th / (2 * math.pi) * r_[:, 2]; oy = r_[:, 1] + ctx.s * r_[:, 3]
    put(ctx, 0, bilinear(ptex2[:, vi0 * pres:(vi0 + 1) * pres], ox, oy))
    Pl = Pp[legv] + np.array([disp['L'] if y > 0 else disp['R'] for y in Pp[legv, 1]])
    blocks.append((legv, Pl, uvs))
    blade_idx = {}
    for sq, (side, sg) in zip((1, 2), (('L', 1), ('R', -1))):
        vs, _vi, _vw, Us, vp, Up = cage[side]; hb = sk.index[f'{side}_hum']
        wing_parts = sorted(set(m.mesh.part[vp].tolist()))
        uvs, ctx, pids = place(wing_parts, sq)
        # texel (span, chord) on the procedural bind wing -> source wing point with the same coordinates and side
        Sp = H0[hb]
        uu = np.clip((sg * (ctx.P[:, 1] - Sp[1])) / semi_eff, 0, 1.05)
        cen, le, te = wing_profile(np.column_stack((np.minimum(Up[:, 0], 1), Pp[vp, 0])), np.minimum(Up[:, 0], 1))
        lev = np.interp(uu, cen, le); tev = np.interp(uu, cen, te)
        Ut = np.column_stack((uu, (lev - ctx.P[:, 0]) / np.maximum(lev - tev, 1e-6)))
        col = np.zeros((len(Ut), 3))
        # source side (upper / under surface) from the height above the local wing mid-surface (scan normals can be unreliable)
        nn_ = cKDTree(Us * np.array([1., .5])).query(Us * np.array([1., .5]), 12)[1]
        zmid = np.median(Psrc_r[vs][nn_, 2], 1); side_s = np.where(Psrc_r[vs, 2] >= zmid, 1, -1)
        for up_ in (1, -1):
            ss_ = side_s == up_; st_ = np.sign(ctx.N[:, 2]) == up_
            if not st_.any(): continue
            if not ss_.any(): ss_ = np.ones(len(vs), bool)
            dd_, jj_ = cKDTree(Us[ss_] * np.array([1., .5])).query(Ut[st_] * np.array([1., .5]), 4)
            w_ = 1 / (dd_ + 1e-4); w_ /= w_.sum(1, keepdims=True)
            q3 = np.einsum('nk,nkd->nd', w_, Psrc_r[vs[ss_][jj_]])
            tri, bar, _d = surface_lookup(q3, np.tile([0, 0, float(up_)], (len(q3), 1)), Psrc_r, Fsrc, Ns_r)
            suv = UV[Fsrc[tri, 0]] * bar[:, :1] + UV[Fsrc[tri, 1]] * bar[:, 1:2] + UV[Fsrc[tri, 2]] * bar[:, 2:3]
            col[st_] = bilinear(alb_src, suv[:, 0] * alb_src.shape[1], (1 - suv[:, 1]) * alb_src.shape[0])
        put(ctx, sq, col)
        Pb = Hw[hb] + (Pp[vp] - H0[hb]) * (wing_fit[side]['L'] / semi_eff)
        blocks.append((vp, Pb, uvs)); blade_idx[side] = None
    reserved = ndimage.median_filter(reserved, size=(2, 2, 1))
    UV2 = UV.copy(); UV2[:, 1] = RESERVED + (1 - RESERVED) * UV[:, 1]
    for bi_, (vv_, Pv_, uvs) in enumerate(blocks):
        remap = -np.ones(len(Pp), np.int64); remap[vv_] = np.arange(len(vv_)) + len(P)
        Fv = remap[Fp[np.all(np.isin(Fp, vv_), 1)]]
        UVv = np.zeros((len(vv_), 2))
        pos = {v: i for i, v in enumerate(vv_)}
        for pi, (vv2, uv2) in uvs.items():
            UVv[[pos[v] for v in vv2]] = uv2
        if bi_ >= 1: blade_idx['L' if bi_ == 1 else 'R'] = np.arange(len(vv_)) + len(P)
        P = np.vstack([P, Pv_]); F = np.vstack([F, Fv]); UV2 = np.vstack([UV2, UVv])
        weld = np.concatenate([weld, int(weld.max()) + 1 + np.unique(m.mesh.weld[vv_], return_inverse=True)[1].ravel()])
        Wsrc = np.vstack([Wsrc, Wp[vv_]]); part = np.concatenate([part, m.mesh.part[vv_]])
    Pl = blocks[0][1]
    sk.head = [h_ for h_ in Hw]
    for lk, lg in list(m.legs.items()):
        Jl = [Hw[sk.index[b]] for b in lg.bones]; Tt = lg.T + disp[lk]; Tt[2] = 0.
        m.legs[lk] = wb.Leg(lk, Jl, Tt, lg.bones, lg.bend, lg.parent)
    for mk, (b, pt) in list(m.markers.items()):
        bi = sk.index[b]
        m.markers[mk] = (b, aff(pt) + (dh_head if bi in subtree('head') else 0.))
    domh = np.argmax(Wsrc[:len(Ns)], 1) == sk.index['head']
    if domh.sum() >= 10 and 'bill_tip' in m.markers:  # graze / peck targets put the real bill tip on the ground
        Ph = P[:len(Ns)][domh]; m.markers['bill_tip'] = ('head', Ph[np.argmax(Ph[:, 0])].copy())
    # registered procedural positions (texture correspondence and wing / tail cages): body registered; wings scaled onto the re-posed
    # source wings; legs translated with the hips
    for side, sg in (('L', 1), ('R', -1)):
        sel_p = p_wing & (np.sign(Pp[:, 1]) == sg); hb = sk.index[f'{side}_hum']
        Pw[sel_p] = Hw[hb] + (Pp[sel_p] - H0[hb]) * (wing_fit[side]['L'] / semi_eff)
    Pw[legv] = Pl
    # tail cage: source tail vertices follow the procedural tail fan (open in flight, closed on the ground)
    tail_p = np.nonzero(kp == 'tailf')[0]
    tail_s = np.nonzero(np.isin(part[:len(Ns)], [i for i, p_ in enumerate(m.parts) if p_.kind == 'tailf']))[0]
    tail_cage = None
    if len(tail_p) and len(tail_s):
        dd_, ii_ = cKDTree(Pw[tail_p]).query(P[tail_s], 4); w_ = 1 / (dd_ + 1e-4); w_ /= w_.sum(1, keepdims=True)
        tail_cage = (tail_s, tail_p[ii_], w_)
    m.mesh = SrcMesh(); m.mesh.V = P; m.mesh.F = F; m.mesh.W = Wsrc; m.mesh.weld = weld; m.mesh.part = part
    ev = wb.evaluate(m)
    # Folded-wing frames: a scanned wing is one continuous surface, so blending feather bones crumples it; instead every source wing
    # vertex sits on the procedural folded wing at its (span, chord) correspondence (cage), offset to its own side (upper / under
    # surface). Flight frames keep the skinned source wing; clip cross-fades morph between the two (the wing opening / closing).
    PM = SrcMesh(); PM.V = Pw; PM.F = Fp; PM.W = Wp; PM.weld = proc_mesh0.weld
    Hb = sk.H0; Ns0 = vertex_normals(P, F, weld)
    up_side = {}
    off = float(S.get('feather_t', .0025)) * .8
    fold_clips = {'stand', 'walk', 'hop', 'peck', 'swim', 'dabble', 'strike'}
    for fi, (cl, k_, R, H, pose) in enumerate(ev['poses']):
        Pproc = wb.skin(PM, R, H, Hb); Nproc = vertex_normals(Pproc, Fp, PM.weld)
        Pf = ev['P'][fi]
        if tail_cage is not None:
            ts, ti, tw = tail_cage; Pf[ts] = np.einsum('nk,nkd->nd', tw, Pproc[ti])
        for side in cage:
            sh_ = H[sk.index[f'{side}_hum']]
            if cl.name in fold_clips: Pf[cage[side][0]] = sh_  # scanned wing hidden, feather blades folded on the body
            else: Pf[blade_idx[side]] = sh_                  # flight: the scanned wing, blades hidden
        ev['N'][fi] = vertex_normals(Pf, F, weld)
    ev['P'][:, :, 2] = np.maximum(ev['P'][:, :, 2], ev['P'][:, :, 2])  # (no-op: keeps the array writable / explicit)
    ch = ev['checks']; ch['foot_slide'] = foot_slide(m, ev)
    ch['min_z_m'] = round(float(min(ev['P'][i][:, 2].min() for i, (cl, *_r) in enumerate(ev['poses']) if cl.legs_check)), 5)
    info.update(scale=round(s, 6), wing_span_m=[round(float(wing_fit[k_]['L']), 4) for k_ in ('L', 'R')], dropped_vertices=int(drop.sum()))
    log(f'WILDLIFE_V3_BIRD {key} scale {s:.4f} cpd {info} contact {ch["contact_max_err_m"]} minz {ch["min_z_m"]} slide_p95 {ch["foot_slide"]["p95_m"]} '
        f'({time.time() - t0:.1f}s)')
    fit = dict(m=m, ev=ev, src=src, P=P, F=F, UV=UV2, weld=weld, W=Wsrc, part=part, scale=s, cpd=info, proc_mesh=proc_mesh0, Pw=Pw,
               bird_reserved=reserved, n_src=n_src)
    return fit



GROUND_CLIPS = {'stand', 'walk', 'hop', 'peck', 'swim', 'dabble', 'strike'}


def fit_bird_hybrid(key, cfg, out_dir, log):
    """Default bird mode: the fitted source bird (scanned / modelled wings and plumage, skinned to the fitted procedural rig) for the
    flight clips (flap, glide / flare), the procedural bird of the same key for the ground clips (stand, walk / hop, peck, swim ...),
    in one VAT mesh: in each frame the unused one is collapsed to its body joint (inside the other). Clip cross-fades morph between
    them (wings opening / closing at take-off / landing). Ground behaviour, foot contact and strides are exactly the procedural
    model's; the procedural texture tiles (per variant) sit in the reserved bottom quarter of the atlas."""
    ground_src = cfg[key].get('body') == 'bird_ground'  # standing source: source bird on the ground, procedural bird in flight
    if ground_src:
        fit = fit_model(key, cfg, log)
        fit['n_src'] = len(fit['P'])
        fit['UV'] = np.column_stack((fit['UV'][:, 0], RESERVED + (1 - RESERVED) * fit['UV'][:, 1]))
        fit['bird_reserved'] = np.zeros((1, 1, 3))
    else:
        fit = fit_bird_mesh(key, cfg, out_dir, log)
    n_s = fit['n_src']; ev_s = fit['ev']; m_s = fit['m']
    m2 = wb.build_model(key); ev_p = wb.evaluate(m2); ptex2, _c2, _a2 = wb.bake_texture(m2); pres = m2.tile
    assert ev_s['names'] == ev_p['names'], key
    res = int(cfg[key].get('texture_px', 2048)); q = int(round(RESERVED * res))
    Fs = fit['F'][np.all(fit['F'] < n_s, 1)]
    UVs = fit['UV'][:n_s]
    UVp = np.column_stack((m2.mesh.UVpx[:, 0] / pres * q / res, 1 - (res - q + m2.mesh.UVpx[:, 1] / pres * q) / res))
    P0 = np.vstack([fit['P'][:n_s], m2.mesh.V]); F = np.vstack([Fs, m2.mesh.F + n_s]); UV = np.vstack([UVs, UVp])
    weld = np.concatenate([fit['weld'][:n_s], int(fit['weld'][:n_s].max()) + 1 + m2.mesh.weld])
    part = np.concatenate([np.full(n_s, -1), m2.mesh.part])
    bs = m_s.sk.index['body']; bp = m2.sk.index['body']
    Pf = np.zeros((len(ev_p['names']), len(P0), 3)); Nf = np.zeros_like(Pf); Tf = np.zeros((len(ev_p['names']), len(P0), 4))
    T0s, sgs = tangents(fit['P'][:n_s], Fs, UVs, vertex_normals(fit['P'][:n_s], Fs, fit['weld'][:n_s]), fit['weld'][:n_s])
    T0p, sgp = tangents(m2.mesh.V, m2.mesh.F, UVp, vertex_normals(m2.mesh.V, m2.mesh.F, m2.mesh.weld), m2.mesh.weld)
    for fi, ((cl, _k, Rs, Hs, _ps), (_cl2, _k2, Rp, Hp, _pp)) in enumerate(zip(ev_s['poses'], ev_p['poses'])):
        ps = ev_s['P'][fi][:n_s].copy(); pp = ev_p['P'][fi].copy()
        ns_ = vertex_normals(ps, Fs, fit['weld'][:n_s]); np_ = ev_p['N'][fi]
        src_shown = (cl.name in GROUND_CLIPS) == ground_src
        if not src_shown: ps[:] = Hp[bp]   # source bird hidden inside the procedural body
        else: pp[:] = Hs[bs]               # procedural bird hidden inside the source body
        Pf[fi] = np.vstack([ps, pp]); Nf[fi] = np.vstack([ns_, np_])
        for (lo_, hi_, T0, sg, W_, R_) in ((0, n_s, T0s, sgs, fit['W'][:n_s], Rs), (n_s, len(P0), T0p, sgp, m2.mesh.W, Rp)):
            t = np.einsum('nij,nj->ni', np.einsum('nb,bij->nij', W_, R_), T0); n = Nf[fi][lo_:hi_]
            t = t - n * (t * n).sum(1, keepdims=True); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            Tf[fi, lo_:hi_, :3] = t; Tf[fi, lo_:hi_, 3] = sg
    ev = dict(ev_p); ev['P'] = Pf; ev['N'] = Nf
    ch = ev['checks']; ch['foot_slide'] = foot_slide(m2, ev_p)
    if ground_src:  # ground clips come from the fitted source bird: its checks
        ch.update({k_: ev_s['checks'][k_] for k_ in ('contact_max_err_m', 'contact_worst', 'min_z_m', 'stride')}); ch['foot_slide'] = ev_s['checks']['foot_slide']
    # reserved quarter per variant: the procedural tile (first square), the rest neutral
    reserved_v = []
    for vi in range(len(m2.variants)):
        tile = ptex2[:, vi * pres:(vi + 1) * pres]
        r_ = np.tile(np.median(tile.reshape(-1, 3), 0), (q, res, 1))
        r_[:, :q] = np.asarray(Image.fromarray(np.round(tile * 255).astype(np.uint8)).resize((q, q), Image.LANCZOS), np.float64) / 255.
        reserved_v.append(r_)
    dims = wb.dims(m2, ev_p)
    fl = [i for i, n_ in enumerate(ev_p['names']) if n_.startswith(('flap', 'glide'))]
    if fl: dims['wingspan'] = round(max(float(np.ptp(Pf[i][:, 1])) for i in fl), 4)
    out = dict(fit, dims_override=dims, m=m2, ev=ev, P=P0, F=F, UV=UV, weld=weld, part=part, W=np.vstack([fit['W'][:n_s], m2.mesh.W]), T_frames=Tf, bird_reserved=reserved_v[0], bird_reserved_variants=reserved_v,
               proc_part_offset=n_s,
               # runtime: a state change between a ground clip and a flight clip swaps the two birds in one frame (no cross-fade morph)
               hybrid=dict(ground='source' if ground_src else 'procedural', ground_clips=sorted({c_.name for c_ in m2.clips} & GROUND_CLIPS)))
    info = fit['cpd']; info['mode'] = 'hybrid: source bird in flight clips, procedural bird in ground clips'
    log(f'WILDLIFE_V3_BIRD_HYBRID {key} source verts {n_s} procedural verts {len(m2.mesh.V)} total {len(P0)}')
    return out


# ================================================================================================ output
def write_fit(fit, key, c, tex, out_dir):
    m = fit['m']; ev = fit['ev']
    names = ev['names']; Fn = len(names)
    Pf = ev['P'].astype(np.float32); Nf = ev['N'].astype(np.float32)
    if fit.get('T_frames') is not None:
        Tf = fit['T_frames'].astype(np.float32); poses_ = []
    else:
        T0, sgn = tangents(fit['P'], fit['F'], fit['UV'], vertex_normals(fit['P'], fit['F'], fit['weld']), fit['weld'])
        Tf = np.zeros((Fn, len(T0), 4), np.float32); poses_ = ev['poses']
    for i, (_c, _k, R, H, _pose) in enumerate(poses_):
        Mv = np.einsum('nb,bij->nij', fit['W'], R)
        t = np.einsum('nij,nj->ni', Mv, T0)
        n = Nf[i].astype(np.float64)
        t = t - n * (t * n).sum(1, keepdims=True); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        Tf[i, :, :3] = t; Tf[i, :, 3] = sgn
    clips = []
    for cl in m.clips:
        clips.append(dict(name=cl.name, kind=cl.kind, count=cl.count, stride=cl.stride, speed=cl.speed, rate=cl.rate, note=cl.note, frame_names=cl.frame_names,
                          **({'base': cl.base, 'turn_rad': None if cl.turn is None else round(cl.turn, 6)} if getattr(cl, 'base', None) else {})))
    ch = ev['checks']
    # contact of planted feet in the locomotion / standing / grazing clips (resting sit / lie poses fold the legs onto the source
    # body's own geometry and are reported separately)
    dom_ = np.argmax(fit['W'], 1); cont = []; rest_ = []
    for i, (cl, k_, R_, H_, pose_) in enumerate(ev['poses']):
        if not cl.legs_check: continue
        for lk_, lg_ in (pose_.get('legs') or {}).items():
            if lg_ is None or abs(float(np.asarray(lg_['toe'])[2])) > 1e-6: continue
            sel_ = dom_[:len(ev['P'][i])] == m.sk.index[m.legs[lk_].bones[3]]
            if sel_.any(): (rest_ if cl.name in ('sit', 'lie') else cont).append(abs(float(ev['P'][i][sel_, 2].min())))
    checks = dict(foot_contact_max_err_m=ch['contact_max_err_m'], foot_contact_locomotion_m=round(max(cont, default=0.), 5),
                  foot_contact_rest_poses_m=round(max(rest_, default=0.), 5), min_z_m=ch['min_z_m'], nan=ch['nan'],
                  stride={k: dict(stride_m=v['stride_m'], measured_m=v['measured_m'], rel_err=v['rel_err']) for k, v in ch['stride'].items()},
                  foot_slide=ch['foot_slide'], head_target_max_err_m=ch.get('head_target_max_err_m'))
    dims = fit.get('dims_override') or wb.dims(m, ev)
    np.savez_compressed(out_dir / f'{key}.npz', P=Pf, N=Nf, T=Tf, F=fit['F'], UV=fit['UV'], weld=fit['weld'], names=np.array(names))
    meta = dict(key=key, uid=c['uid'], body_class=m.body_class, size_class=getattr(m, 'size_class', 'bird' if m.body_class == 'bird' else 'large'),
                locomotion=list(m.locomotion), clips=clips, dims_m=dims, checks=checks, scale=round(fit['scale'], 6), cpd=fit['cpd'],
                textures=tex, notes=list(m.notes), vertices=int(len(fit['P'])), triangles=int(len(fit['F'])), **({'hybrid': fit['hybrid']} if fit.get('hybrid') else {}),
                generator=dict(fit=sha(Path(__file__)), bodies=sha(ROOT / 'tools/wildlife_bodies_v1.py'), bodies_v2=sha(ROOT / 'tools/wildlife_bodies_v2.py'),
                               prep=fit['src']['prep']))
    (out_dir / f'{key}_fit.json').write_text(json.dumps(meta, indent=1) + '\n')
    return meta


def validate(meta):
    ch = meta['checks']; key = meta['key']
    errs = []
    if ch['nan']: errs.append('NaN')
    if ch.get('foot_contact_locomotion_m', ch['foot_contact_max_err_m']) > .02: errs.append(f'foot contact {ch.get("foot_contact_locomotion_m")}')
    if ch['min_z_m'] < -.02: errs.append(f'ground penetration {ch["min_z_m"]}')
    for k, v in ch['stride'].items():
        if v['rel_err'] is None or v['rel_err'] > (.06 if meta['body_class'] == 'bird' else .03): errs.append(f'stride {k} {v}')  # thin bird legs: IK reach
    fs = ch['foot_slide']['p95_m']
    if fs is not None and fs > FOOT_SLIDE_P95_MAX_M: errs.append(f'foot slide p95 {fs}')
    return errs


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith('--')]
    cfg = json.loads(CFG.read_text())['models']
    keys = argv or [k for k in cfg if cfg[k].get('enabled', True)]
    out_dir = STAGE / 'fit'; out_dir.mkdir(parents=True, exist_ok=True)
    logs = []
    def log(s): print(s, flush=True); logs.append(s)
    bad = {}
    for key in keys:
        if cfg[key].get('body') == 'bird' and cfg[key].get('mode') == 'plumage':
            fit, tex = fit_bird(key, cfg, out_dir, log)
        elif cfg[key].get('body') == 'bird' and cfg[key].get('mode') == 'fold':
            fit = fit_bird_mesh(key, cfg, log=log, out_dir=out_dir)
            tex = build_textures(fit, key, cfg[key], out_dir, log)
        elif cfg[key].get('body') in ('bird', 'bird_ground'):
            fit = fit_bird_hybrid(key, cfg, out_dir, log)
            tex = build_textures(fit, key, cfg[key], out_dir, log)
        else:
            fit = fit_model(key, cfg, log)
            tex = build_textures(fit, key, cfg[key], out_dir, log)
        meta = write_fit(fit, key, cfg[key], tex, out_dir)
        errs = validate(meta)
        if errs: bad[key] = errs; log(f'WILDLIFE_V3_FIT_FAIL {key} {errs}')
        else: log(f'WILDLIFE_V3_FIT_OK {key}')
    raise SystemExit(1 if bad else 0)


if __name__ == '__main__':
    main()
