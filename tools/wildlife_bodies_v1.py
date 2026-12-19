"""MIT. Wildlife v1 bodies: original procedural (CC0) animal body plans for vertex-animation-texture (VAT) animals.

Pure numpy (importable without Blender; tools/bake_wildlife_v1_blender.py turns the result into FBX + VAT + textures).
Everything is deterministic (noise is hashed from fixed seeds).

Conventions (bake frame): metres, +x forward, +y left, +z up; origin on the ground under the body (birds: between the feet).
The baker converts to UE local cm as (x*100, -y*100, z*100).

Building blocks
  * Part: a closed loft along a Catmull-Rom centre curve with superellipse cross sections (half width w along the 'side'
    axis, half heights a / b towards / away from the 'up' axis, exponent p). Parts may intersect (legs start inside the
    trunk, the head overlaps the neck) so no pose opens a gap. The surface is analytic: surface(s, theta) gives the rest
    position for any (s, theta), which is what the texture baker evaluates per texel (patterns live on the 3D rest surface,
    so UV seams are invisible).
  * Skeleton: bones with a head (pivot) position and identity rest orientation; forward kinematics with local rotations,
    local translations and world-rotation overrides (written by the leg IK).
  * Skinning: analytic weights per part (chain projection along joint polylines with smooth blends at joints, or rigid).
  * Gaits: footfall phase offsets + duty factor per leg; in stance a foot moves backward in the body frame at exactly
    stride/cycle (planted), in swing it follows a minimum-jerk arc. Leg IK: foot pitch about the toe pivot, cannon/tarsus
    direction heuristic, analytic two-bone solve for the upper segments (with a reachability search).
  * Linear blend skinning, welded smooth normals, texture atlas + per-texel pattern evaluation + voxel ambient occlusion.

Models are registered in MODELS (name -> builder); see the model sections at the end of the file.
"""
from __future__ import annotations

import math

import numpy as np

I3 = np.eye(3)
MIRROR = np.diag([1., -1., 1.])


# ================================================================================================ math helpers
def Rx(a):
    c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def Ry(a):
    """Positive angle: +x tips towards -z (a forward-pointing segment pitches nose-down); a downward segment swings its lower end back."""
    c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def Rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def axis_angle(axis, ang):
    k = np.asarray(axis, float); k = k / max(np.linalg.norm(k), 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return I3 + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def rot_between(a, b):
    """Minimal rotation taking direction a to direction b."""
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b)); s = float(np.linalg.norm(v))
    if s < 1e-10:
        if c > 0: return I3.copy()
        perp = np.cross(a, [1., 0, 0]) if abs(a[0]) < .9 else np.cross(a, [0, 1., 0])
        return axis_angle(perp, math.pi)
    return axis_angle(v / s, math.atan2(s, c))


def frame_from(span, normal):
    """Rotation whose columns are (x', y', z') with y' = span, z' = normal (orthogonalised), x' = y' x z'."""
    y = np.asarray(span, float); y = y / np.linalg.norm(y)
    z = np.asarray(normal, float); z = z - np.dot(z, y) * y; z = z / np.linalg.norm(z)
    return np.column_stack((np.cross(y, z), y, z))


def mirror_R(R): return MIRROR @ R @ MIRROR


def mirror_v(v): v = np.array(v, float); v[..., 1] *= -1; return v


def smooth(x):
    x = np.clip(x, 0., 1.); return x * x * (3 - 2 * x)


def mjerk(x):
    x = np.clip(x, 0., 1.); return x ** 3 * (10 - 15 * x + 6 * x * x)


def deg(a): return math.radians(a)


def cyc(p, a=1.):
    """cos(2*pi*a*p)."""
    return math.cos(2 * math.pi * a * p)


def scy(p, a=1.):
    return math.sin(2 * math.pi * a * p)


def pchip(xk, yk, x):
    """Monotone cubic Hermite interpolation (Fritsch-Carlson). xk (K,), yk (K, F), x (n,) -> (n, F)."""
    xk = np.asarray(xk, float); yk = np.asarray(yk, float)
    if yk.ndim == 1: yk = yk[:, None]
    K = len(xk); x = np.clip(np.asarray(x, float), xk[0], xk[-1])
    if K == 1: return np.repeat(yk, len(x), 0)
    h = np.diff(xk); d = np.diff(yk, axis=0) / h[:, None]
    m = np.zeros_like(yk)
    m[0] = d[0]; m[-1] = d[-1]
    for i in range(1, K - 1):
        w1 = 2 * h[i] + h[i - 1]; w2 = h[i] + 2 * h[i - 1]
        a, b = d[i - 1], d[i]
        ok = a * b > 0
        m[i] = np.where(ok, (w1 + w2) / np.where(ok, w1 / np.where(ok, a, 1) + w2 / np.where(ok, b, 1), 1), 0.)
    i = np.clip(np.searchsorted(xk, x, side='right') - 1, 0, K - 2)
    t = ((x - xk[i]) / h[i])[:, None]; hh = h[i][:, None]
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * yk[i] + (t3 - 2 * t2 + t) * hh * m[i] + (-2 * t3 + 3 * t2) * yk[i + 1] + (t3 - t2) * hh * m[i + 1])


# ================================================================================================ noise (deterministic)
_M64 = np.uint64(0xffffffffffffffff)


def _hash(ix, iy, iz, seed):
    with np.errstate(over='ignore'):
        h = (ix.astype(np.int64).astype(np.uint64) * np.uint64(0x8da6b343) + iy.astype(np.int64).astype(np.uint64) * np.uint64(0xd8163841)
             + iz.astype(np.int64).astype(np.uint64) * np.uint64(0xcb1ab31f) + np.uint64((seed * 0x165667b1 + 0x9e3779b9) & 0xffffffff))
        h ^= h >> np.uint64(29); h *= np.uint64(0xbf58476d1ce4e5b9); h ^= h >> np.uint64(32); h *= np.uint64(0x94d049bb133111eb); h ^= h >> np.uint64(29)
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def vnoise(P, seed=0):
    """Smooth value noise in [-1, 1] at points P (n, 3) (unit lattice)."""
    P = np.asarray(P, float); f = np.floor(P); t = P - f; i = f.astype(np.int64)
    u = t * t * t * (t * (t * 6 - 15) + 10)
    out = 0.
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
                out = out + w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out * 2 - 1


def fbm(P, freq, octaves=4, seed=0, gain=.5):
    P = np.asarray(P, float) * freq; out = 0.; amp = 1.; tot = 0.
    for o in range(octaves):
        out = out + amp * vnoise(P * (2.03 ** o) + o * 17.17, seed + 31 * o); tot += amp; amp *= gain
    return out / tot


def streak(P, T, freq, along=.12, seed=0, octaves=2):
    """Anisotropic noise elongated along the unit directions T (hair / feather flow): low frequency along T, high across."""
    P = np.asarray(P, float); T = np.asarray(T, float)
    pa = np.sum(P * T, 1, keepdims=True)
    Q = (P - pa * T) * freq + pa * T * (freq * along)
    return fbm(Q, 1., octaves, seed)


def worley(P, freq, seed=0, jitter=1.):
    """Cellular noise: (F1, F2, id in [0,1)) of the nearest feature point (one jittered point per unit cell)."""
    P = np.asarray(P, float) * freq; f = np.floor(P).astype(np.int64); n = len(P)
    F1 = np.full(n, 1e9); F2 = np.full(n, 1e9); ID = np.zeros(n)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cx, cy, cz = f[:, 0] + dx, f[:, 1] + dy, f[:, 2] + dz
                fp = np.column_stack((cx + .5 + jitter * (_hash(cx, cy, cz, seed) - .5), cy + .5 + jitter * (_hash(cx, cy, cz, seed + 1) - .5),
                                      cz + .5 + jitter * (_hash(cx, cy, cz, seed + 2) - .5)))
                d = np.linalg.norm(P - fp, axis=1)
                closer = d < F1
                F2 = np.where(closer, F1, np.minimum(F2, d)); ID = np.where(closer, _hash(cx, cy, cz, seed + 3), ID); F1 = np.where(closer, d, F1)
    return F1, F2, ID


def hexlin(h):
    """'#rrggbb' sRGB -> linear rgb."""
    h = h.lstrip('#'); c = np.array([int(h[i:i + 2], 16) / 255. for i in (0, 2, 4)])
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def lin2srgb(c):
    c = np.clip(c, 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - .055)


def mix(a, b, t):
    a = np.asarray(a, float); b = np.asarray(b, float); t = np.asarray(t, float)
    if t.ndim == 1: t = t[:, None]
    return a * (1 - t) + b * t


# ================================================================================================ curves + lofts
def _catmull(pts, n_per=24):
    """Centripetal Catmull-Rom through pts; returns dense points and the dense index of every control point."""
    P = np.asarray(pts, float)
    if len(P) == 2:
        t = np.linspace(0, 1, n_per + 1)[:, None]; return P[0] + (P[1] - P[0]) * t, np.array([0, n_per])
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = ext[i:i + 4]
        def tj(ti, a, b): return ti + max(float(np.linalg.norm(b - a)), 1e-9) ** .5
        t0 = 0.; t1 = tj(t0, p0, p1); t2 = tj(t1, p1, p2); t3 = tj(t2, p2, p3)
        t = np.linspace(t1, t2, n_per, endpoint=False)[:, None]
        A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
        B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    out.append(P[-1:])
    return np.vstack(out), np.arange(len(P)) * n_per


class Curve:
    def __init__(self, pts, n_per=32):
        self.ctrl = np.asarray(pts, float)
        self.dense, idx = _catmull(self.ctrl, n_per)
        seg = np.linalg.norm(np.diff(self.dense, axis=0), axis=1); cum = np.concatenate([[0.], np.cumsum(seg)])
        self.L = float(cum[-1]); self.sd = cum / self.L; self.knots = self.sd[idx]
        tg = np.gradient(self.dense, axis=0); self.td = tg / np.linalg.norm(tg, axis=1, keepdims=True)

    def pos(self, s):
        s = np.atleast_1d(np.asarray(s, float))
        return np.column_stack([np.interp(s, self.sd, self.dense[:, k]) for k in range(3)])

    def tan(self, s):
        s = np.atleast_1d(np.asarray(s, float))
        t = np.column_stack([np.interp(s, self.sd, self.td[:, k]) for k in range(3)])
        return t / np.linalg.norm(t, axis=1, keepdims=True)


class Part:
    """Closed loft. pts: centre curve control points; sec: per control point (w, a, b[, p]) = half width along 'side',
    half height towards 'up', half height away from 'up', superellipse exponent (2 = ellipse).
    Frame: side = ref projected perpendicular to the tangent, up = tangent x side. vertical=True keeps side=+y, up=+z
    (vertical sections, exact side/top silhouettes for trunks whose curve is monotone in x).
    skin: bone name (rigid), or dict(chain=[points], bones=[names], blend=r | [r per joint]) or a callable(P) -> {bone: w}."""

    def __init__(self, name, kind, pts, sec, rings=16, around=12, skin='root', ref=(0, 1, 0), vertical=False, caps=(True, True),
                 tex=1., tags=None, ring_s=None):
        self.name = name; self.kind = kind; self.curve = Curve(pts)
        sec = np.asarray(sec, float)
        if sec.shape[1] == 3: sec = np.column_stack((sec, np.full(len(sec), 2.)))
        self.sec = sec; self.rings = rings; self.around = around; self.skin = skin
        self.ref = np.asarray(ref, float); self.vertical = vertical; self.caps = caps; self.tex = tex; self.tags = tags or {}
        self.ring_s = ring_s
        sd = self.curve.sd
        self._secd = pchip(self.curve.knots, sec, sd)  # sections on the dense curve samples
        self._secd[:, :3] = np.maximum(self._secd[:, :3], 1e-4)

    def section(self, s):
        s = np.atleast_1d(s); return np.column_stack([np.interp(s, self.curve.sd, self._secd[:, k]) for k in range(4)])

    def frames(self, s):
        t = self.curve.tan(s)
        if self.vertical:
            side = np.tile([0., 1., 0.], (len(t), 1)); up = np.tile([0., 0., 1.], (len(t), 1)); return t, side, up
        r = np.broadcast_to(self.ref, t.shape)
        side = r - np.sum(r * t, 1, keepdims=True) * t; side /= np.linalg.norm(side, axis=1, keepdims=True)
        up = np.cross(t, side)
        return t, side, up

    def surface(self, s, th):
        s = np.asarray(s, float).ravel(); th = np.asarray(th, float).ravel()
        c = self.curve.pos(s); t, side, up = self.frames(s); sec = self.section(s)
        cs, sn = np.cos(th), np.sin(th); e = 2. / sec[:, 3]
        x = np.sign(cs) * np.abs(cs) ** e; y = np.sign(sn) * np.abs(sn) ** e
        h = np.where(y > 0, sec[:, 1], sec[:, 2])
        return c + side * (sec[:, 0] * x)[:, None] + up * (h * y)[:, None]

    def normal(self, s, th, eps=1e-3):
        s = np.asarray(s, float).ravel(); th = np.asarray(th, float).ravel()
        ds = np.where(s > .5, -eps, eps)
        Ps = (self.surface(s + ds, th) - self.surface(s, th)) * np.sign(ds)[:, None]
        Pt = self.surface(s, th + eps) - self.surface(s, th - eps)
        n = np.cross(Pt, Ps); ln = np.linalg.norm(n, axis=1, keepdims=True)
        bad = ln[:, 0] < 1e-12
        if bad.any():  # degenerate (pole): use the outward radial direction
            c = self.curve.pos(s[bad]); n[bad] = self.surface(s[bad], th[bad]) - c; ln[bad] = np.linalg.norm(n[bad], axis=1, keepdims=True) + 1e-12
        return n / ln

    def ring_params(self):
        if self.ring_s is not None: return np.asarray(self.ring_s, float)
        return np.linspace(0, 1, self.rings)

    def mean_circumference(self):
        sec = self._secd
        a = sec[:, 0]; b = (sec[:, 1] + sec[:, 2]) / 2
        per = math.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))
        return float(per.mean())


# ================================================================================================ skeleton
class Skeleton:
    def __init__(self):
        self.names = []; self.parent = []; self.head = []; self.index = {}

    def add(self, name, parent, head):
        assert name not in self.index, name
        self.index[name] = len(self.names); self.names.append(name)
        self.parent.append(self.index[parent] if parent is not None else -1); self.head.append(np.asarray(head, float))
        return name

    def __contains__(self, n): return n in self.index

    @property
    def H0(self): return np.array(self.head)

    def fk(self, rot=None, loc=None, wrot=None):
        """rot: {bone: local rotation}; loc: {bone: local translation (parent frame)}; wrot: {bone: world rotation override}.
        Returns world rotations (B,3,3) and world heads (B,3)."""
        rot = rot or {}; loc = loc or {}; wrot = wrot or {}
        B = len(self.names); R = np.zeros((B, 3, 3)); H = np.zeros((B, 3))
        for b, name in enumerate(self.names):
            p = self.parent[b]; h0 = self.head[b]
            off = loc.get(name)
            if p < 0:
                R[b] = wrot.get(name, rot.get(name, I3)); H[b] = h0 + (off if off is not None else 0.)
            else:
                d = h0 - self.head[p]
                if off is not None: d = d + off
                H[b] = H[p] + R[p] @ d
                R[b] = wrot[name] if name in wrot else R[p] @ rot.get(name, I3)
        return R, H

    def point(self, R, H, bone, p_rest):
        b = self.index[bone]; return H[b] + R[b] @ (np.asarray(p_rest, float) - self.head[b])


def chain_weights(P, pts, bones, blend):
    """Partition-of-unity weights along a joint polyline: segment i belongs to bones[i]; smooth ramps of half width blend[j] at joint j."""
    pts = np.asarray(pts, float); k = len(pts) - 1
    if np.isscalar(blend): blend = [blend] * max(k - 1, 1)
    A = pts[:-1]; Bv = pts[1:]; D = Bv - A; L = np.linalg.norm(D, axis=1); cum = np.concatenate([[0.], np.cumsum(L)])
    best = np.full(len(P), 1e9); xi = np.zeros(len(P))
    for i in range(k):
        t = np.clip(((P - A[i]) @ D[i]) / max(L[i] ** 2, 1e-12), 0, 1)
        d = np.linalg.norm(P - (A[i] + t[:, None] * D[i]), axis=1)
        better = d < best - 1e-9
        best = np.where(better, d, best); xi = np.where(better, cum[i] + t * L[i], xi)
    out = {}
    for i in range(k):
        w = np.ones(len(P))
        if i > 0:
            r = blend[i - 1]; w = w * smooth((xi - (cum[i] - r)) / (2 * r))
        if i < k - 1:
            r = blend[i]; w = w * (1 - smooth((xi - (cum[i + 1] - r)) / (2 * r)))
        out[bones[i]] = out.get(bones[i], 0.) + w
    return out


# ================================================================================================ mesh
class Mesh:
    pass


def build_mesh(parts, sk):
    """Vertices / triangles / tile-local UVs (pixel-space rect set by pack_atlas) / weld ids / part ids / dense weights."""
    V = []; F = []; UVs = []; weld = []; pid = []; meta = []
    nv = 0; wid = 0
    for pi, part in enumerate(parts):
        s = part.ring_params(); R = len(s); M = part.around
        th = 2 * math.pi * np.arange(M + 1) / M
        S, TH = np.meshgrid(s, th, indexing='ij')
        P = part.surface(S.ravel(), TH.ravel())
        x0, y0, w, h = part.rect
        uv = np.column_stack((x0 + TH.ravel() / (2 * math.pi) * w, y0 + S.ravel() * h))
        ii, jj = np.meshgrid(np.arange(R), np.arange(M + 1), indexing='ij')
        wl = wid + ii.ravel() * M + (jj.ravel() % M)
        base = nv
        def vid(i, j): return base + i * (M + 1) + j
        fl = []
        for i in range(R - 1):
            for j in range(M):
                a, b, c, d = vid(i, j), vid(i, j + 1), vid(i + 1, j + 1), vid(i + 1, j)
                fl.append((a, b, c)); fl.append((a, c, d))
        V.append(P); UVs.append(uv); weld.append(wl); pid.append(np.full(len(P), pi))
        meta.append(np.column_stack((S.ravel(), TH.ravel())))
        nv += len(P); wid += R * M
        if part.caps[0]:
            pole = part.curve.pos(0.)[0]; V.append(pole[None]); UVs.append(np.array([[x0 + w / 2, y0]])); weld.append(np.array([wid])); pid.append(np.array([pi]))
            meta.append(np.array([[0., 0.]]))
            for j in range(M): fl.append((nv, vid(0, j + 1), vid(0, j)))
            nv += 1; wid += 1
        if part.caps[1]:
            pole = part.curve.pos(1.)[0]; V.append(pole[None]); UVs.append(np.array([[x0 + w / 2, y0 + h]])); weld.append(np.array([wid])); pid.append(np.array([pi]))
            meta.append(np.array([[1., 0.]]))
            for j in range(M): fl.append((nv, vid(R - 1, j), vid(R - 1, j + 1)))
            nv += 1; wid += 1
        F.append(np.array(fl, np.int64))
    m = Mesh()
    m.V = np.vstack(V); m.F = np.vstack(F); m.UVpx = np.vstack(UVs); m.weld = np.concatenate(weld); m.part = np.concatenate(pid)
    m.st = np.vstack(meta)
    # weights
    B = len(sk.names); W = np.zeros((len(m.V), B))
    for pi, part in enumerate(parts):
        sel = m.part == pi; P = m.V[sel]
        sk_ = part.skin
        if isinstance(sk_, str): wd = {sk_: np.ones(len(P))}
        elif callable(sk_): wd = sk_(P)
        else: wd = chain_weights(P, sk_['chain'], sk_['bones'], sk_.get('blend', .02))
        Wp = np.zeros((len(P), B))
        for bn, w in wd.items(): Wp[:, sk.index[bn]] += w
        W[sel] = Wp
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    m.W = W
    return m


def vertex_normals(P, F, weld):
    """Area-weighted smooth normals, shared across weld groups (UV-seam duplicates get identical normals)."""
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    fn = np.cross(b - a, c - a)
    ng = int(weld.max()) + 1; acc = np.zeros((ng, 3))
    for k in range(3): np.add.at(acc, weld[F[:, k]], fn)
    n = acc[weld]; ln = np.linalg.norm(n, axis=1, keepdims=True); ln[ln < 1e-20] = 1
    return n / ln


def skin(mesh, R, H, H0):
    """Linear blend skinning of the rest vertices with bone world transforms (R, H) (rest rotation = identity, rest heads H0)."""
    P0 = mesh.V; out = np.zeros_like(P0)
    for b in np.nonzero(mesh.W.max(0) > 0)[0]:
        w = mesh.W[:, b]; sel = w > 0
        out[sel] += w[sel, None] * ((P0[sel] - H0[b]) @ R[b].T + H[b])
    return out


# ================================================================================================ atlas + texture
def pack_atlas(parts, res, gutter=4):
    """Shelf-pack one rect per part (width ~ mean circumference, height ~ length, x part.tex) into a res x res tile."""
    dims = [(p.mean_circumference() * p.tex, p.curve.L * p.tex) for p in parts]
    def place(k):
        x = y = 0; shelf_h = 0; rects = [None] * len(parts)
        order = sorted(range(len(parts)), key=lambda i: -dims[i][1])
        for i in order:
            w = max(4., dims[i][0] * k); h = max(4., dims[i][1] * k)
            if x + w + 2 * gutter > res:
                x = 0; y += shelf_h; shelf_h = 0
            rects[i] = (x + gutter, y + gutter, w, h)
            x += w + 2 * gutter; shelf_h = max(shelf_h, h + 2 * gutter)
            if y + shelf_h > res: return None
        return rects
    lo, hi = 1., 1e5
    for _ in range(40):
        mid = (lo * hi) ** .5
        if place(mid) is None: hi = mid
        else: lo = mid
    rects = place(lo)
    for p, r in zip(parts, rects): p.rect = (float(np.floor(r[0])), float(np.floor(r[1])), float(np.floor(r[2])), float(np.floor(r[3])))
    return lo


class TexCtx:
    """Per-texel evaluation context: rest position P, normal N, curve tangent T, part index, loft params s / th."""
    pass


def texel_context(parts, res, gutter=4):
    pix = np.full((res, res), -1, np.int64)
    Ps = []; Ns = []; Ts = []; pid = []; ss = []; ths = []; idx = []
    for pi, p in enumerate(parts):
        x0, y0, w, h = p.rect
        xs = np.arange(int(x0 - gutter), int(x0 + w + gutter)); ys = np.arange(int(y0 - gutter), int(y0 + h + gutter))
        xs = xs[(xs >= 0) & (xs < res)]; ys = ys[(ys >= 0) & (ys < res)]
        X, Y = np.meshgrid(xs, ys)
        u = (X.ravel() + .5 - x0) / w; v = (Y.ravel() + .5 - y0) / h
        th = (u % 1.) * 2 * math.pi; s = np.clip(v, 0, 1)
        Ps.append(p.surface(s, th)); Ns.append(p.normal(s, th)); Ts.append(p.curve.tan(s))
        pid.append(np.full(len(s), pi)); ss.append(s); ths.append(th); idx.append(Y.ravel() * res + X.ravel())
    c = TexCtx()
    c.P = np.vstack(Ps); c.N = np.vstack(Ns); c.T = np.vstack(Ts); c.part = np.concatenate(pid); c.s = np.concatenate(ss); c.th = np.concatenate(ths)
    c.idx = np.concatenate(idx); c.res = res; c.n = len(c.s)
    c.kinds = [p.kind for p in parts]; c.names = [p.name for p in parts]
    c.kind = np.array(c.kinds, dtype=object)[c.part]; c.parts = parts
    c.name = np.array(c.names, dtype=object)[c.part]
    return c


def voxel_occupancy(mesh, parts, h):
    """Solid occupancy grid of the union of all closed parts (z-ray parity per part)."""
    lo = mesh.V.min(0) - 3 * h; hi = mesh.V.max(0) + 3 * h
    dims = np.ceil((hi - lo) / h).astype(int) + 1
    occ = np.zeros(dims, bool)
    xc = lo[0] + (np.arange(dims[0]) + .0) * h; yc = lo[1] + (np.arange(dims[1]) + .0) * h
    for pi in range(len(parts)):
        fsel = mesh.part[mesh.F[:, 0]] == pi
        Fp = mesh.F[fsel]; P = mesh.V
        cross = {}
        for f in Fp:
            a, b, c = P[f[0]], P[f[1]], P[f[2]]
            x0, x1 = min(a[0], b[0], c[0]), max(a[0], b[0], c[0]); y0, y1 = min(a[1], b[1], c[1]), max(a[1], b[1], c[1])
            i0 = int(np.ceil((x0 - lo[0]) / h)); i1 = int(np.floor((x1 - lo[0]) / h)); j0 = int(np.ceil((y0 - lo[1]) / h)); j1 = int(np.floor((y1 - lo[1]) / h))
            if i1 < i0 or j1 < j0: continue
            det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(det) < 1e-18: continue
            I, J = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing='ij'); I = I.ravel(); J = J.ravel()
            px = xc[I]; py = yc[J]
            l1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / det
            l2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / det
            l3 = 1 - l1 - l2
            ins = (l1 >= 0) & (l2 >= 0) & (l3 > 0) | (l1 > 0) & (l2 > 0) & (l3 >= 0)
            if not ins.any(): continue
            z = l1 * a[2] + l2 * b[2] + l3 * c[2]
            for ii, jj, zz in zip(I[ins], J[ins], z[ins]): cross.setdefault((ii, jj), []).append(zz)
        for (ii, jj), zs in cross.items():
            zs = np.sort(zs)
            for k in range(0, len(zs) - 1, 2):
                k0 = int(np.ceil((zs[k] - lo[2]) / h)); k1 = int(np.floor((zs[k + 1] - lo[2]) / h))
                if k1 >= k0: occ[ii, jj, k0:k1 + 1] = True
    return occ, lo, h


def ambient_occlusion(ctx, occ, lo, h, radius, n_dir=10, seed=3):
    """Fraction of hemisphere samples (around N, at 3 distances up to radius) that land inside the solid."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_dir, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    out = np.zeros(ctx.n); dims = np.array(occ.shape)
    tot = 0.
    for d in dirs:
        D = ctx.N * 0. + d; flip = np.sum(D * ctx.N, 1) < 0; D[flip] *= -1
        D = D + ctx.N * .6; D /= np.linalg.norm(D, axis=1, keepdims=True)
        for k, dist in enumerate((.25, .55, 1.)):
            Q = ctx.P + ctx.N * (h * .9) + D * (radius * dist)
            ijk = np.round((Q - lo) / h).astype(int)
            ok = np.all((ijk >= 0) & (ijk < dims), 1)
            hit = np.zeros(ctx.n, bool); hit[ok] = occ[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
            wgt = (1.3, 1., .7)[k]; out += wgt * hit; tot += wgt
    return out / tot


# ================================================================================================ model
class Clip:
    def __init__(self, name, kind, count, fn, stride=None, speed=None, rate=None, legs_check=True, note=None, frame_names=None):
        self.name = name; self.kind = kind; self.count = count; self.fn = fn
        self.stride = stride; self.speed = speed; self.rate = rate; self.legs_check = legs_check; self.note = note
        self.frame_names = frame_names


class Leg:
    """Four-segment limb: joints J0 (hip/shoulder) J1 (stifle/elbow/knee) J2 (hock/carpus/ankle) J3 (fetlock/ball) and
    contact pivot T (toe tip on the ground). bones = (upper, lower, cannon, foot); bend = +1 knee forward, -1 elbow back.
    scap: optional (bone, pivot) above J0 that rocks fore/aft with protraction."""

    def __init__(self, key, J, T, bones, bend, parent, scap=None, scap_gain=0.):
        self.key = key; self.J = [np.asarray(j, float) for j in J]; self.T = np.asarray(T, float); self.bones = bones; self.bend = bend
        self.parent = parent; self.scap = scap; self.scap_gain = scap_gain
        self.L = [float(np.linalg.norm(self.J[i + 1] - self.J[i])) for i in range(3)]


class Model:
    def __init__(self, name, body_class):
        self.name = name; self.body_class = body_class
        self.sk = Skeleton(); self.parts = []; self.legs = {}; self.clips = []; self.variants = []; self.tile = 1024
        self.markers = {}  # name -> (bone, rest point)
        self.locomotion = []; self.dims_extra = {}; self.notes = []

    # ---------------------------------------------------------------- geometry
    def add(self, part): self.parts.append(part); return part

    def build(self):
        pack_atlas(self.parts, self.tile)
        self.mesh = build_mesh(self.parts, self.sk)
        return self.mesh

    # ---------------------------------------------------------------- posing
    def solve(self, pose):
        """pose: dict(rot={}, loc={}, legs={key: dict(toe=xyz, alpha=, delta=, protract=)}, chain=[...]) -> (R, H) world."""
        rot = dict(pose.get('rot', {})); loc = dict(pose.get('loc', {})); wrot = {}
        legs = pose.get('legs', {})
        # scapula rocking
        for key, lg in legs.items():
            leg = self.legs[key]
            if leg.scap and lg is not None and 'scap' in lg:
                r = Ry(lg['scap']); rot[leg.scap[0]] = (mirror_R(r) if key.startswith('R') else r) @ rot.get(leg.scap[0], I3)
        R, H = self.sk.fk(rot, loc)
        for cs in pose.get('chains', []):  # neck / head target solves
            rot.update(self.solve_chain(rot, loc, **cs)); R, H = self.sk.fk(rot, loc)
        for key, lg in legs.items():
            if lg is None: continue
            leg = self.legs[key]
            wrot.update(self.solve_leg(leg, R, H, **{k: v for k, v in lg.items() if k != 'scap'}))
        R, H = self.sk.fk(rot, loc, wrot)
        return R, H

    def solve_leg(self, leg, R, H, toe, alpha=0., delta=0., lat=None, yaw=0.):
        """yaw: foot rotation about the vertical through the toe pivot (turning gaits: a planted foot turns with the ground)."""
        sk = self.sk; pb = sk.index[leg.parent if not leg.scap else leg.scap[0]]
        J0 = H[pb] + R[pb] @ (leg.J[0] - sk.head[pb])
        ylat = R[pb] @ np.array([0, 1., 0]) if lat is None else np.asarray(lat, float)
        ylat = ylat - ylat[2] * np.array([0, 0, 1.]) * 0; ylat /= np.linalg.norm(ylat)
        T1 = np.asarray(toe, float)
        R3 = (Rz(yaw) @ axis_angle([0, 1., 0], alpha)) if yaw else axis_angle([0, 1., 0], alpha)
        J3 = T1 + R3 @ (leg.J[3] - leg.T)
        d2 = (leg.J[3] - leg.J[2]) / leg.L[2]
        L0, L1 = leg.L[0], leg.L[1]
        def solve_with(dl):
            d2p = axis_angle([0, 1., 0], dl) @ d2
            if yaw: d2p = Rz(yaw) @ d2p
            J2 = J3 - leg.L[2] * d2p
            return J2, float(np.linalg.norm(J2 - J0))
        J2, dist = solve_with(delta)
        if not (abs(L0 - L1) * 1.02 + 1e-6 < dist < (L0 + L1) * .995):
            best = None
            for dd in np.linspace(-math.pi * .6, math.pi * .6, 241):
                J2c, dc = solve_with(delta + dd)
                if abs(L0 - L1) * 1.02 + 1e-6 < dc < (L0 + L1) * .995 and (best is None or abs(dd) < abs(best)): best = dd
            if best is not None: J2, dist = solve_with(delta + best)
        u = (J2 - J0) / max(dist, 1e-9)
        d = min(max(dist, abs(L0 - L1) + 1e-6), L0 + L1 - 1e-6)
        a = (L0 * L0 - L1 * L1 + d * d) / (2 * d); hh = math.sqrt(max(L0 * L0 - a * a, 0.))
        pdir = leg.bend * np.cross(u, ylat); pdir /= max(np.linalg.norm(pdir), 1e-9)
        J1 = J0 + u * a + pdir * hh
        J2 = J0 + u * d  # if the reach was clamped, J2 slides along u (foot will not reach: caught by the checks)
        out = {}
        out[leg.bones[0]] = rot_between(leg.J[1] - leg.J[0], J1 - J0)
        out[leg.bones[1]] = rot_between(leg.J[2] - leg.J[1], J2 - J1)
        out[leg.bones[2]] = rot_between(leg.J[3] - leg.J[2], J3 - J2) if np.linalg.norm(J3 - J2) > 1e-9 else I3
        # the cannon rotation above is minimal; the foot keeps its commanded pitch
        out[leg.bones[3]] = R3
        return out

    def solve_chain(self, rot, loc, bones, u, v, effector, point, target, head=None, head_R=None, yaw=0., yaw_w=None, iters=30):
        """Pitch-only (about the body lateral axis) neck solve: local pitch_i = A*u_i + B*v_i on `bones` (plus yaw distributed by yaw_w);
        `effector` bone (usually the head) gets world rotation head_R (if given) and its `point` should reach `target`."""
        sk = self.sk; target = np.asarray(target, float)
        yaw_w = yaw_w or [1. / len(bones)] * len(bones)
        def eval_(A, B):
            r = dict(rot)
            for i, bn in enumerate(bones):
                r[bn] = Rz(yaw * yaw_w[i]) @ Ry(A * u[i] + B * v[i]) @ rot.get(bn, I3)
            wr = {effector: head_R} if head_R is not None else {}
            R, H = sk.fk(r, loc, wr)
            return sk.point(R, H, effector, point), r, R
        best = None
        for x0 in ((0., 0.), (.8, 0.), (1.4, -.4), (.5, .8)):  # multi-start damped Gauss-Newton; prefer small bends on ties
            x = np.array(x0)
            for it in range(iters):
                p, r, _ = eval_(*x)
                res = np.array([p[0] - target[0], p[2] - target[2]])
                if np.linalg.norm(res) < 1e-5: break
                Jm = np.zeros((2, 2))
                for k in range(2):
                    dx = np.zeros(2); dx[k] = 1e-4
                    pk, _, _ = eval_(*(x + dx))
                    Jm[:, k] = (np.array([pk[0], pk[2]]) - np.array([p[0], p[2]])) / 1e-4
                step = np.linalg.solve(Jm.T @ Jm + 1e-4 * np.eye(2), -Jm.T @ res)
                x = np.clip(x + np.clip(step, -.4, .4), -2.2, 2.2)
            p, r, _ = eval_(*x)
            score = float(np.linalg.norm(p - target)) + .002 * float(np.abs(x).sum())
            if best is None or score < best[0] - 1e-6: best = (score, x.copy())
            if np.linalg.norm(p - target) < 1e-4 and x0 == (0., 0.): break
        p, r, R = eval_(*best[1])
        if head_R is not None:  # convert the world head rotation into a local one
            hp = sk.parent[sk.index[effector]]
            r[effector] = R[hp].T @ head_R
        self._last_chain_err = float(np.linalg.norm(p - target))
        return r

    def leg_errors(self, pose, R, H, stance_only=False):
        out = {}
        for key, lg in pose.get('legs', {}).items():
            if lg is None: continue
            tgt = np.asarray(lg['toe'], float)
            if stance_only and abs(tgt[2]) > 1e-6: continue
            leg = self.legs[key]; fb = self.sk.index[leg.bones[3]]
            out[key] = float(np.linalg.norm(H[fb] + R[fb] @ (leg.T - self.sk.head[fb]) - tgt))
        return out

    def frames(self):
        """[(frame_name, clip, k, R, H, info)]"""
        out = []
        for c in self.clips:
            for k in range(c.count):
                pose = c.fn(k / c.count if c.kind != 'pose' else k)
                R, H = self.solve(pose)
                if pose.get('chains'): pose['_chain_err'] = self._last_chain_err
                if pose.get('auto_height'):  # lower the body until every planted foot reaches its target (natural bob)
                    for _ in range(6):
                        err = self.leg_errors(pose, R, H, stance_only=True)
                        e = max(err.values(), default=0.)
                        if e < 5e-4: break
                        pose['loc']['body'] = pose['loc']['body'] - np.array([0, 0, e * 1.1])
                        R, H = self.solve(pose)
                if pose.get('snap'):  # lower / raise the body until the chosen parts rest on the ground (sitting, lying)
                    sn = pose['snap']; sel = np.isin(self.mesh.part, [i for i, p in enumerate(self.parts) if p.kind in sn['kinds']])
                    for _ in range(4):
                        z = float(skin(self.mesh, R, H, self.sk.H0)[sel, 2].min())
                        if abs(z - sn.get('z', 0.)) < 1e-4: break
                        dzv = np.array([0, 0, sn.get('z', 0.) - z])
                        pose['loc']['body'] = pose['loc']['body'] + dzv
                        if sn.get('rigid'):  # lift the folded legs with the body
                            for lg in pose.get('legs', {}).values():
                                if lg is not None: lg['toe'] = np.asarray(lg['toe'], float) + dzv
                        R, H = self.solve(pose)
                nm = c.name if c.count == 1 else f'{c.name}_{k:02d}'
                out.append((nm, c, k, R, H, pose))
        return out


# ================================================================================================ gait helper
def foot_cycle(u, duty, stride, lift, alpha_off=deg(35), alpha_swing=deg(60), breakover=.18):
    """Foot trajectory in the body frame for the local phase u (0 = touchdown). Returns (dx, dz, alpha, stance)."""
    u = u % 1.
    if u < duty:
        dx = stride * (duty / 2 - u)
        b = smooth((u - (duty - breakover * duty)) / (breakover * duty)) if breakover > 0 else 0.
        return dx, 0., float(alpha_off * b), True
    w = (u - duty) / (1 - duty)
    dx = stride * (-duty / 2 + duty * float(mjerk(w)))
    dz = lift * (math.sin(math.pi * w) ** 1.3)
    al = alpha_off + (alpha_swing - alpha_off) * float(smooth(w / .3)) if w < .3 else alpha_swing * (1 - float(smooth((w - .3) / .55)))
    return dx, dz, float(al), False


# ================================================================================================ registry
MODELS = {}


def register(name):
    def deco(fn): MODELS[name] = fn; return fn
    return deco


def build_model(name):
    m = MODELS[name](); m.build(); return m



# ================================================================================================ evaluation + checks + texture
def evaluate(m):
    """Pose every frame: returns dict(names, clips, P (F,n,3), N (F,n,3), checks)."""
    frames = m.frames(); H0 = m.sk.H0; mesh = m.mesh
    names = []; Ps = []; Ns = []; poses = []
    for nm, c, k, R, H, pose in frames:
        P = skin(mesh, R, H, H0); Nn = vertex_normals(P, mesh.F, mesh.weld)
        names.append(nm); Ps.append(P); Ns.append(Nn); poses.append((c, k, R, H, pose))
    Ps = np.array(Ps); Ns = np.array(Ns)
    checks = dict(nan=bool(np.isnan(Ps).any() or np.isnan(Ns).any()))
    # dominant bone per vertex -> foot vertices of every leg
    dom = np.argmax(mesh.W, 1)
    contact = []; penetr = []; stride = {}
    for fi, (c, k, R, H, pose) in enumerate(poses):
        if not c.legs_check: continue
        legs = pose.get('legs', {})
        penetr.append(float(Ps[fi][:, 2].min()))
        for key, lg in legs.items():
            if lg is None: continue
            leg = m.legs[key]; fb = m.sk.index[leg.bones[3]]
            if abs(float(np.asarray(lg['toe'])[2])) > 1e-6: continue  # swing (or not on the ground)
            sel = dom == fb
            contact.append((abs(float(Ps[fi][sel, 2].min())), c.name, k, key))
    for c in m.clips:
        if c.kind != 'distance' or not c.legs_check: continue
        rows = [i for i, (cc, *_r) in enumerate(poses) if cc is c]
        meas = []
        for key, leg in m.legs.items():
            fb = m.sk.index[leg.bones[3]]
            xs = []; st = []
            for i in rows:
                _c, k, R, H, pose = poses[i]
                lg = pose['legs'].get(key)
                xs.append(float((H[fb] + R[fb] @ (leg.T - m.sk.head[fb]))[0])); st.append(lg is not None and abs(float(np.asarray(lg['toe'])[2])) < 1e-6)
            Nf = len(rows)
            d = [xs[(j + 1) % Nf] - xs[j] for j in range(Nf) if st[j] and st[(j + 1) % Nf]]
            if d: meas.append(-float(np.mean(d)) * Nf)
        stride[c.name] = dict(stride_m=c.stride, measured_m=round(float(np.mean(meas)), 5) if meas else None,
                              rel_err=round(abs(float(np.mean(meas)) - c.stride) / c.stride, 5) if meas else None,
                              per_leg=[round(x, 4) for x in meas])
    mz = {}
    for (c, k, R, H, pose), P in zip(poses, Ps):
        mk = 'trunk_tip' if (c.name == 'feed' and 'trunk_tip' in m.markers) else 'muzzle'
        if c.name in ('graze', 'sniff', 'feed') and mk in m.markers:
            b, pt = m.markers[mk]; z = float(m.sk.point(R, H, b, pt)[2])
            mz.setdefault(c.name, []).append(z)
    checks['muzzle_z_m'] = {k: [round(min(v), 4), round(max(v), 4)] for k, v in mz.items()}
    checks['head_target_max_err_m'] = round(max([p_[4].get('_chain_err', 0.) for p_ in poses], default=0.), 4)
    checks['contact_max_err_m'] = round(max([c[0] for c in contact], default=0.), 5)
    checks['contact_worst'] = max(contact, default=None)
    checks['min_z_m'] = round(min(penetr, default=0.), 5)
    checks['stride'] = stride
    return dict(names=names, poses=poses, P=Ps, N=Ns, checks=checks)


def bake_texture(m, ao_strength=.5, under=.12):
    """Base colour atlas: (res, V*res, 3) sRGB in [0,1] (row 0 = top). Patterns are evaluated on the rest surface."""
    res = m.tile
    ctx = texel_context(m.parts, res); ctx.parts = m.parts; ctx.model = m
    ext = float(np.max(m.mesh.V.max(0) - m.mesh.V.min(0)))
    occ, lo, h = voxel_occupancy(m.mesh, m.parts, ext / 170.)
    ao = ambient_occlusion(ctx, occ, lo, h, radius=ext * getattr(m, 'ao_radius', .035))
    shade = (1 - ao_strength * ao) * (1 - under * np.clip(-ctx.N[:, 2], 0, 1))
    tiles = []
    for v in m.variants:
        col = np.clip(m.colour(ctx, v), 0, 1) * shade[:, None]
        img = np.tile(np.median(col, 0), (res * res, 1)); img[ctx.idx] = col
        tiles.append(img.reshape(res, res, 3))
    lin = np.concatenate(tiles, 1)
    return np.round(lin2srgb(lin) * 255) / 255., ctx, ao


def mesh_uv(m):
    """UV0 in Blender convention (v up), variant tile 0 only: u in [0, 1/V)."""
    V = len(m.variants); res = m.tile
    u = m.mesh.UVpx[:, 0] / res / V; v = 1 - m.mesh.UVpx[:, 1] / res
    return np.column_stack((u, v))


def dims(m, ev):
    """Real-world dimensions measured on the baked frames."""
    i = ev['names'].index('stand') if 'stand' in ev['names'] else ev['names'].index('stand_00')
    P = ev['P'][i]
    out = dict(length=float(P[:, 0].max() - P[:, 0].min()), height=float(P[:, 2].max()), width=float(P[:, 1].max() - P[:, 1].min()))
    if m.body_class == 'bird':
        gi = [j for j, n in enumerate(ev['names']) if n.startswith('glide') or n.startswith('flap')]
        if gi: out['wingspan'] = max(float(ev['P'][j][:, 1].max() - ev['P'][j][:, 1].min()) for j in gi)  # widest flight frame
        bi = m.parts.index(next(p for p in m.parts if p.kind == 'body'))
        out['shoulder_height'] = float(P[m.mesh.part == bi, 2].max())
    else:
        ti = [i for i, p in enumerate(m.parts) if p.kind == 'trunk']
        out['shoulder_height'] = float(P[np.isin(m.mesh.part, ti), 2].max())  # top of the trunk (withers; croup if higher)
    out.update(m.dims_extra)
    return {k: round(v, 4) for k, v in out.items()}


# ================================================================================================ birds
def _blade(name, kind, root, tip, width, thick, prof, bone, ref=None, rings=9, around=6, tags=None, emarg=0., camber=0.):
    """Flat feather blade (primary / secondary / tail feather) from root to tip; prof = width fractions along the blade."""
    root = np.asarray(root, float); tip = np.asarray(tip, float); d = tip - root; L = float(np.linalg.norm(d)); t = d / L
    fr = np.linspace(0, 1, len(prof))
    pts = [root + d * f + np.array([0, 0, -camber * L * math.sin(math.pi * f)]) for f in fr]
    if ref is None: ref = np.array([-t[1], t[0], 0.]) if abs(t[2]) < .95 else np.array([0, 1., 0])
    sec = []
    for f, w in zip(fr, prof):
        ww = w * (1 - emarg * float(smooth((f - .45) / .2)))
        th_ = thick * (1 - .5 * f)
        sec.append((width / 2 * ww, th_ / 2, th_ / 2, 2.))
    return Part(name, kind, pts, sec, rings=rings, around=around, skin=bone, ref=ref, tags=tags or {})


def build_bird(name, S):
    """Generic bird. S: spec dict (metres; bind pose = standing posture with the wings spread horizontally)."""
    m = Model(name, 'bird'); sk = m.sk; m.spec = S
    m.tile = S.get('tile', 512)
    tilt = deg(S['tilt']); a = np.array([math.cos(tilt), 0, math.sin(tilt)]); n = np.array([-math.sin(tilt), 0, math.cos(tilt)])
    m.axis = a; m.up = n
    C = np.array([S['body_c'][0], 0, S['body_c'][1]]); L = S['body_len']; W = S['body_w'] / 2; D = S['body_d'] / 2
    sk.add('root', None, (0, 0, 0)); sk.add('body', 'root', C)
    # ---- body: ellipsoid-like loft along the tilted axis (rear -> front); breast fuller at the front bottom
    ks = np.array([0, .1, .3, .5, .7, .86, 1.])
    pw = np.array(S.get('prof_w', (.3, .62, .9, 1., .92, .7, .25)))
    pt = np.array(S.get('prof_top', (.28, .55, .82, .92, .9, .72, .25)))
    pb = np.array(S.get('prof_bot', (.3, .6, .9, 1., 1.02, .8, .25)))
    pts = [C + a * (k - .5) * L + n * S.get('belly_sag', 0.) * math.sin(math.pi * k) * D for k in ks]
    sec = [(W * w_, D * t_, D * b_, 2.2) for w_, t_, b_ in zip(pw, pt, pb)]
    m.add(Part('body', 'body', pts, sec, rings=S.get('body_rings', 18), around=S.get('body_around', 16), skin='body', tex=1.2))
    # ---- neck + head
    nb = C + a * S['neck_base'][0] * L + n * S['neck_base'][1] * D
    ht = np.array([S['head_c'][0], 0, S['head_c'][1]])
    hr = S['head_r']; hl = S['head_len']; hp = deg(S.get('head_pitch', 0)); ha = np.array([math.cos(hp), 0, -math.sin(hp)])
    hj = ht - ha * hl * .18 - np.array([0, 0, hr * .35])  # head joint (atlas) behind / below the head centre
    nm = (nb + hj) / 2 + np.array(S.get('neck_bend', (-.004, 0, 0)))
    r0, r1 = S['neck_r']
    if S.get('neck_s'):  # long S-shaped neck (heron): extra control points
        p1 = nb + (hj - nb) * .33 + np.array(S['neck_s'][0]); p2 = nb + (hj - nb) * .66 + np.array(S['neck_s'][1])
        npts = [nb - a * .002, p1, p2, hj, hj + ha * hr * .3]
        nsec = [(r0, r0, r0 * 1.05), (r0 * .7 + r1 * .3,) * 3, (r1 * 1.05,) * 3, (r1,) * 3, (r1 * .9,) * 3]
        sk.add('neck1', 'body', nb); sk.add('neck2', 'neck1', p1); sk.add('neck3', 'neck2', p2); sk.add('head', 'neck3', hj)
        neck_bones = ['neck1', 'neck2', 'neck3']
        nchain = dict(chain=[nb - a * .01, p1, p2, hj, hj + ha * hr * 2], bones=['neck1', 'neck2', 'neck3', 'head'], blend=[r0 * 1.2, r1 * 1.5, r1 * 1.3])
    else:
        rm = r0 * .55 + r1 * .45
        npts = [nb - a * .002, nm, hj, hj + ha * hr * .4]
        nsec = [(r0, r0, r0 * 1.05), (rm, rm, rm * 1.05), (r1, r1, r1 * 1.05), (r1 * .9,) * 3]
        sk.add('neck1', 'body', nb); sk.add('neck2', 'neck1', nm); sk.add('head', 'neck2', hj)
        neck_bones = ['neck1', 'neck2']
        nchain = dict(chain=[nb - a * .01, nm, hj, hj + ha * hr * 2], bones=['neck1', 'neck2', 'head'], blend=[r1 * 1.3, r1 * 1.3])
    m.neck_bones = neck_bones
    m.add(Part('neck', 'neck', npts, nsec, rings=S.get('neck_rings', 9), around=12, skin=nchain, tex=1.3))
    hpts = [ht - ha * hl * .5, ht - ha * hl * .2, ht + ha * hl * .12, ht + ha * hl * .5]
    hs = S.get('head_prof', ((.5, .5, .45), (.95, 1., .85), (.9, .92, .8), (.42, .42, .38)))
    m.add(Part('head', 'head', hpts, [(hr * w_, hr * t_, hr * b_) for w_, t_, b_ in hs], rings=10, around=14, skin='head', tex=2.2))
    # bill
    bl = S['bill_len']; bw = S['bill_w']; bd = S['bill_d']; bdr = deg(S.get('bill_droop', 0)); ba = np.array([math.cos(hp + bdr), 0, -math.sin(hp + bdr)])
    bb = ht + ha * hl * S.get('bill_root', .38) + np.array([0, 0, S.get('bill_z', -.1) * hr])
    hook = S.get('bill_hook', 0.)
    bpts = [bb - ba * bl * .1, bb + ba * bl * .35, bb + ba * bl * .75 - np.array([0, 0, hook * .3]), bb + ba * bl - np.array([0, 0, hook])]
    bsec = S.get('bill_prof', ((1., .55, .55), (.75, .45, .4), (.5, .32, .3), (.12, .1, .12)))
    m.add(Part('bill', 'bill', bpts, [(bw * w_, bd * t_, bd * b_) for w_, t_, b_ in bsec], rings=8, around=10, skin='head', tex=2.))
    m.markers['bill_tip'] = ('head', bpts[-1]); m.markers['bill_base'] = ('head', bb)
    # eyes
    er = S['eye_r']
    for side in (1, -1):
        ec = ht + ha * S.get('eye_fwd', .12) * hl + np.array([0, side * hr * S.get('eye_out', .78), hr * S.get('eye_up', .22)])
        m.add(Part(f'eye_{"L" if side > 0 else "R"}', 'eye', [ec - np.array([0, side * er * .6, 0]), ec + np.array([0, side * er * .5, 0])],
                   [(er, er, er), (er * .55, er * .55, er * .55)], rings=4, around=8, skin='head', ref=(1, 0, 0), tex=1.5))
    # ---- tail feathers (blades on per-feather bones -> spread)
    tb = C - a * S['tail_base'][0] * L + n * S['tail_base'][1] * D
    td = deg(S['tail_droop']); dt = np.array([-math.cos(td), 0, -math.sin(td)])
    sk.add('tail', 'body', tb)
    K = S.get('tail_n', 6); w0, w1 = S['tail_w0'], S['tail_w1']; bwid = S.get('tail_blade_w', w1 / K * 1.9)
    m.tail_fan = []; m.tail_len = S['tail_len']; m.tail_dir = dt; m.tail_base = tb
    for i in range(K):
        f = (i / (K - 1) - .5) if K > 1 else 0.
        root = tb + np.array([0, f * w0 * .7, 0])
        tip = tb + dt * S['tail_len'] * (1 - S.get('tail_fork', 0.) * (1 - abs(2 * f)) - S.get('tail_round', 0.) * abs(2 * f) ** 2) + np.array([0, f * (w1 - bwid), 0])
        bn = sk.add(f'tail_{i}', 'tail', root)
        m.tail_fan.append((bn, f))
        prof = S.get('tail_prof', (.55, .9, 1., 1., .9, .5))
        m.add(_blade(f'tail_{i}', 'tailf', root + np.array([0, 0, .0004 * (K - abs(i - (K - 1) / 2))]), tip, bwid, S.get('tail_t', S.get('feather_t', .0025)), prof, bn, ref=(0, 1, 0),
                     tags=dict(idx=i, f=f)))
    # ---- wings
    sh = np.array(S['shoulder'], float)
    m.wing = {}
    for side, sg in (('L', 1), ('R', -1)):
        Ssh = sh * np.array([1, sg, 1])
        hum, fore, hand = S['hum'], S['fore'], S['hand']
        E = Ssh + np.array([0, sg * hum, 0]); Wr = E + np.array([0, sg * fore, 0]); He = Wr + np.array([0, sg * hand, 0])
        sk.add(f'{side}_hum', 'body', Ssh); sk.add(f'{side}_fore', f'{side}_hum', E); sk.add(f'{side}_hand', f'{side}_fore', Wr)
        le = S.get('le_fwd', .01)

        def xle(y_rel, Ssh=Ssh, hum=hum, fore=fore, hand=hand, le=le):  # leading-edge x as function of |y - shoulder|
            span_arm = hum + fore
            return Ssh[0] + le * min(1., y_rel / span_arm) - S.get('le_hand_back', .01) * max(0., (y_rel - span_arm) / hand)
        cov = [c_ * S.get('cov_scale', .62) for c_ in S['covert_chord']]  # chord of the arm (coverts) loft at root / elbow / wrist / hand end
        ys = [-.25 * W, .5 * hum, hum, hum + .5 * fore, hum + fore, hum + fore + .6 * hand, hum + fore + hand]
        chords = [cov[0], cov[0] * .9 + cov[1] * .1, cov[1], (cov[1] + cov[2]) / 2, cov[2], (cov[2] + cov[3]) / 2, cov[3]]
        tk = S['wing_t']
        thick = [tk, tk * .85, tk * .6, tk * .5, tk * .45, tk * .35, tk * .25]
        wpts = [np.array([xle(max(y, 0)) - c / 2 + .1 * c, Ssh[1] + sg * y, Ssh[2]]) for y, c in zip(ys, chords)]
        wsec = [(c / 2, t_ / 2, t_ / 2, 2.) for c, t_ in zip(chords, thick)]
        wchain = dict(chain=[Ssh - np.array([0, sg * W, 0]), E, Wr, He + np.array([0, sg * hand, 0])], bones=[f'{side}_hum', f'{side}_fore', f'{side}_hand'],
                      blend=[hum * .3, fore * .25])
        m.add(Part(f'wing_{side}', 'wing', wpts, wsec, rings=14, around=12, skin=wchain, ref=(1, 0, 0), tex=1.,
                   tags=dict(side=sg, xle=xle(0), y0=Ssh[1], span=hum + fore + hand)))
        # secondaries (+ tertials): blades rooted along humerus+forearm, pointing back
        Ks = S.get('sec_n', 5); slen = S['sec_len'] * S.get('sec_scale', 1.15); sw = S.get('sec_w', fore / Ks * 2.)
        secs = []
        for i in range(Ks):
            f = (i + .5) / Ks
            yr = S.get('sec_root0', .35) * hum + f * (hum * (1 - S.get('sec_root0', .35)) + fore)
            parent = f'{side}_hum' if yr < hum else f'{side}_fore'
            root = np.array([xle(yr) - cov[1] * .35, Ssh[1] + sg * yr, Ssh[2] - tk * .15])
            ang = deg(S.get('sec_splay', 8)) * (f - .3)  # slight outward splay
            lenf = slen * (S.get('tert_short', .8) + (1 - S.get('tert_short', .8)) * min(1., f * 2.5))
            tip = root + lenf * np.array([-math.cos(ang), sg * math.sin(ang), 0])
            bn = sk.add(f'{side}_s{i}', parent, root)
            secs.append(bn)
            m.add(_blade(f'{side}_s{i}', 'sec', root - np.array([0, 0, .0003 * i]), tip, sw, S.get('feather_t', .0025), S.get('sec_prof', (.7, .95, 1., 1., .85, .35)),
                         bn, tags=dict(side=sg, idx=i, f=f)))
        # primaries: rooted along the hand; tips on a rounded outline from the wingtip to the inner trailing edge
        Kp = S.get('prim_n', 7); pw_ = S['prim_w']
        Ptip = np.array([xle(hum + fore + hand) - S['tip_back'], Ssh[1] + sg * (S['semispan'] - abs(Ssh[1]) * 0)])
        Ptip[1] = sg * S['semispan']
        Pin = np.array([xle(hum + fore) - slen * .95 - cov[2] * .3, Ssh[1] + sg * (hum + fore + hand * .55)])
        Pc = np.array([Pin[0] + (Ptip[0] - Pin[0]) * S.get('tip_round', .15) - S.get('tip_bulge', .02), Ptip[1] - sg * S.get('tip_inset', .02)])
        prims = []
        for i in range(Kp):  # i = 0 outermost
            q = i / (Kp - 1)
            qq = S.get('p_outer', .06) + (1 - S.get('p_outer', .06)) * q
            tipxy = (1 - qq) ** 2 * Ptip + 2 * (1 - qq) * qq * Pc + qq ** 2 * Pin
            yr = hum + fore + hand * (1. - .85 * q)
            root = np.array([xle(min(yr, hum + fore + hand)) - cov[3] * .45 - .3 * cov[2] * q, Ssh[1] + sg * yr, Ssh[2] - tk * .2])
            tip = np.array([tipxy[0], tipxy[1], Ssh[2] - tk * .2])
            if i == 0 and S.get('p10_short', 0.): tip = root + (tip - root) * (1 - S['p10_short'])
            bn = sk.add(f'{side}_p{i}', f'{side}_hand', root)
            d = tip - root; phi = math.atan2(-d[0], abs(d[1]))  # sweep-back angle of the blade relative to the span axis
            prims.append((bn, phi))
            em = S.get('emarg', 0.) if i < S.get('emarg_n', 0) else 0.
            m.add(_blade(f'{side}_p{i}', 'prim', root - np.array([0, 0, .0004 * (Kp - i)]), tip, pw_ * (1 - .25 * (1 - q) * S.get('outer_narrow', 1.)),
                         S.get('feather_t', .0025), S.get('prim_prof', (.6, .9, 1., .95, .72, .25)), bn, tags=dict(side=sg, idx=i, q=q), emarg=em))
        m.wing[side] = dict(S=Ssh, E=E, Wr=Wr, He=He, secs=secs, prims=prims)
    # ---- legs
    m.legs = {}
    for side, sg in (('L', 1), ('R', -1)):
        J0 = np.array([S['hip'][0], sg * S['hip'][1], S['hip'][2]])
        fy = sg * S['foot_y']; tr = S['toe_r']
        J3 = np.array([S.get('foot_x', 0.), fy, tr])
        ta = deg(S['tarsus_angle'])
        J2 = J3 + S['tarsus'] * np.array([-math.sin(ta), 0, math.cos(ta)])
        dist = float(np.linalg.norm(J2 - J0)); Lf, Lt = S['femur'], S['tibia']
        if Lf + Lt < dist * 1.05: k_ = dist * 1.12 / (Lf + Lt); Lf *= k_; Lt *= k_
        u = (J2 - J0) / dist; aa = (Lf * Lf - Lt * Lt + dist * dist) / (2 * dist); hh = math.sqrt(max(Lf * Lf - aa * aa, 0))
        pdir = np.cross(u, [0, 1., 0]); pdir /= np.linalg.norm(pdir)
        J1 = J0 + u * aa + pdir * hh
        toe = S['toe']; T = J3 + np.array([toe, 0, -tr])
        b = [sk.add(f'{side}_thigh', 'body', J0), sk.add(f'{side}_shank', f'{side}_thigh', J1), sk.add(f'{side}_tars', f'{side}_shank', J2),
             sk.add(f'{side}_toe', f'{side}_tars', J3)]
        m.legs[side] = Leg(side, [J0, J1, J2, J3], T, b, +1, 'body')
        lr = S['leg_r']; thr = S['thigh_r']
        m.add(Part(f'thigh_{side}', 'thigh', [J0 + np.array([0, 0, thr * .3]), J1, (J1 + J2) / 2, J2],
                   [(thr, thr, thr), (thr * .8,) * 3, (lr * 1.6, lr * 1.5, lr * 1.6), (lr * 1.15,) * 3], rings=8, around=8,
                   skin=dict(chain=[J0 + np.array([0, 0, .1]), J0, J1, J2], bones=['body', b[0], b[1]], blend=[thr * .5, lr * 2]), tex=.8))
        m.add(Part(f'tarsus_{side}', 'tarsus', [J2 + (J1 - J2) * .08, J2, (J2 + J3) / 2, J3 - np.array([0, 0, tr * .2])],
                   [(lr * 1.1,) * 3, (lr * 1.05,) * 3, (lr * .9,) * 3, (lr * .85,) * 3], rings=6, around=8,
                   skin=dict(chain=[J1, J2, J3, T], bones=[b[1], b[2], b[3]], blend=[lr * 1.5, lr]), tex=1.2))
        angs = S.get('toe_angles', (-30, 0, 30)); lens = S.get('toe_lens', (.8, 1., .78))
        for ti, (ang, ln) in enumerate(zip(angs, lens)):
            dd = np.array([math.cos(deg(ang)), math.sin(deg(ang)) * sg, 0])
            tip = J3 + dd * toe * ln + np.array([0, 0, -tr * .25])
            m.add(Part(f'toe_{side}{ti}', 'toe', [J3, J3 + dd * toe * ln * .5, tip], [(tr, tr, tr, 2.), (tr * .85,) * 3 + (2.,), (tr * .45,) * 3 + (2.,)], rings=5, around=6,
                       skin=b[3], tex=.8))
        if S.get('hind_toe', True):
            dd = np.array([-1., 0, 0]); tip = J3 + dd * toe * S.get('hind_toe_len', .55) + np.array([0, 0, -tr * .25])
            m.add(Part(f'toe_{side}h', 'toe', [J3, tip], [(tr * .9,) * 3, (tr * .45,) * 3], rings=4, around=6, skin=b[3], tex=.8))
        if S.get('web'):
            ww = toe * math.sin(deg(max(angs))) * .95
            m.add(Part(f'web_{side}', 'web', [J3 + np.array([-tr, 0, -tr * .45]), J3 + np.array([toe * .5, 0, -tr * .45]), J3 + np.array([toe * .92, 0, -tr * .5])],
                       [(tr * 1.2, tr * .25, tr * .25), (ww * .55, tr * .25, tr * .25), (ww, tr * .2, tr * .2)], rings=6, around=6, skin=b[3], tex=.8))
    m.markers['head_c'] = ('head', ht)
    return m


# ------------------------------------------------------------------------------------------------ bird posing
def bird_wing_rots(m, side, st):
    """Local rotations for one wing. st: 'fold' or dict(elev, sweep, twist, elbow, wrist, spread, sec_spread, hand_twist) in degrees."""
    S = m.spec; w = m.wing[side]; out = {}
    mir = (lambda R: mirror_R(R)) if side == 'R' else (lambda R: R)
    if st == 'fold':
        a, n, y = m.axis, m.up, np.array([0, 1., 0])
        f = S.get('fold', {})

        def V(c): c = np.asarray(c, float); return c[0] * a + c[1] * y + c[2] * n
        Rh = mir(frame_from(V(f.get('hum', (-.55, .1, -.8))), V(f.get('hum_n', (0, 1, .1)))))
        Rf = mir(frame_from(V(f.get('fore', (.9, .05, .38))), V(f.get('fore_n', (0, 1, .1)))))
        Rd = mir(frame_from(V(f.get('hand', (-1, -.05, .1))), V(f.get('hand_n', (0, 1, .45)))))
        out[f'{side}_hum'] = Rh; out[f'{side}_fore'] = Rh.T @ Rf; out[f'{side}_hand'] = Rf.T @ Rd
        # secondaries / primaries: stacked, pointing back along the body (bind blade frame: span along the blade, normal +z)
        sdir = f.get('sec', (-1, 0, -.12)); sn = V(f.get('sec_n', (0, 1, .25)))
        pdir = f.get('prim', (-1, -.03, .06)); pn = V(f.get('prim_n', (0, 1, .55)))
        hum_i = m.sk.index[f'{side}_hum']
        for i, bn in enumerate(w['secs']):
            bind = frame_from([-1., 0, 0], [0, 0, 1.])
            want = mir(frame_from(V(np.add(sdir, (0, 0, f.get('sec_fan', .0) * (i - 2)))), sn) @ bind.T)
            par = Rh if m.sk.parent[m.sk.index[bn]] == hum_i else Rf
            out[bn] = par.T @ want
        for i, (bn, phi) in enumerate(w['prims']):
            bind = frame_from(np.array([-math.sin(phi), math.cos(phi), 0]), [0, 0, 1.])
            want = mir(frame_from(V(np.add(pdir, (0, -.012 * i, .01 * i))), pn) @ bind.T)
            out[bn] = Rd.T @ want
        return out
    e = deg(st.get('elev', 0)); sw = deg(st.get('sweep', 0)); tw = deg(st.get('twist', 0))
    Rh = Rx(e) @ Rz(sw) @ Ry(-tw)
    Rf = Rz(-deg(st.get('elbow', 0))); Rd = Rz(deg(st.get('wrist', 0))) @ Ry(-deg(st.get('hand_twist', 0)))
    out[f'{side}_hum'] = mir(Rh); out[f'{side}_fore'] = mir(Rf); out[f'{side}_hand'] = mir(Rd)
    sp = st.get('spread', 1.); ssp = st.get('sec_spread', 1.)
    for i, (bn, phi) in enumerate(w['prims']):
        out[bn] = mir(Rz(phi * (sp - 1.) * (1 if sp < 1 else .6)))
    for i, bn in enumerate(w['secs']):
        out[bn] = mir(Rz(deg(4) * (ssp - 1.) * (i - 2)))
    return out


def bird_pose(m, body_pitch=0., body_dz=0., body_roll=0., body_yaw=0., body_dx=0., head_target=None, head_pitch=0., neck_rot=None,
              wings='fold', tail_pitch=0., tail_spread=0., legs='stand', head_yaw=0.):
    """Assemble a pose dict for a bird (angles in degrees). head_target: world (x, z) for the bill tip (neck solve) or None."""
    rot = {}; loc = {}
    rot['body'] = Rz(deg(body_yaw)) @ Rx(deg(body_roll)) @ Ry(deg(body_pitch))
    loc['body'] = np.array([body_dx, 0, body_dz])
    for side in ('L', 'R'):
        rot.update(bird_wing_rots(m, side, wings if isinstance(wings, (str, dict)) and not (isinstance(wings, dict) and 'L' in wings) else wings[side]))
    rot['tail'] = Ry(deg(-tail_pitch))
    for bn, f in m.tail_fan: rot[bn] = Rz(deg(tail_spread) * f * 2)
    if neck_rot:
        for bn, r in zip(m.neck_bones + ['head'], neck_rot): rot[bn] = Ry(deg(r))
    pose = dict(rot=rot, loc=loc, chains=[])
    if head_target is not None:
        bone, pt = m.markers['bill_tip']
        hR = Rz(deg(head_yaw)) @ Ry(deg(head_pitch))
        tgt = np.array([head_target[0], 0, head_target[1]])
        nb = len(m.neck_bones)
        u = [1. - .5 * i / max(nb - 1, 1) for i in range(nb)]; v = [i / max(nb - 1, 1) for i in range(nb)]
        pose['chains'].append(dict(bones=m.neck_bones, u=u, v=v, effector='head', point=pt, target=tgt, head_R=hR))
    if legs == 'stand':
        pose['legs'] = {k: dict(toe=lg.T.copy(), alpha=0.) for k, lg in m.legs.items()}
    elif legs == 'tuck':
        out = {}
        Rb = rot['body']; C = m.sk.head[m.sk.index['body']]
        for k, lg in m.legs.items():
            # feet drawn back under the tail (body frame -> world)
            t_rest = C + m.axis * (-m.spec['body_len'] * m.spec.get('tuck_back', .42)) - m.up * m.spec['body_d'] * .42 + np.array([0, lg.T[1] * .6, 0])
            tgt = C + Rb @ (t_rest - C) + loc['body']
            out[k] = dict(toe=tgt, alpha=deg(m.spec.get('tuck_alpha', 150)), delta=deg(-60))
        pose['legs'] = out
    elif isinstance(legs, dict):
        pose['legs'] = legs
    return pose


def bird_flap_state(S, p):
    """Wing state through one flap cycle p in [0,1): downstroke 0..d (extended), upstroke d..1 (flexed: elbow + wrist fold)."""
    d = S.get('down_frac', .55)
    up, down = S.get('flap_up', 62.), S.get('flap_down', -48.)
    mid = (up + down) / 2; amp = (up - down) / 2
    if p < d: e = mid + amp * math.cos(math.pi * p / d); q = 0.
    else: e = mid - amp * math.cos(math.pi * (p - d) / (1 - d)); q = math.sin(math.pi * (p - d) / (1 - d))
    sweep = -abs(S.get('flap_sweep', 10.)) * math.sin(math.pi * min(p / d, 1.)) if p < d else S.get('flap_sweep', 10.) * .6 * q
    tw = S.get('flap_twist', 12.) * (math.sin(math.pi * p / d) if p < d else -.8 * q)
    return dict(elev=e, sweep=sweep, twist=tw, elbow=S.get('up_elbow', 35.) * q, wrist=S.get('up_wrist', 45.) * q,
                spread=1. - S.get('up_spread', .25) * q, sec_spread=1., hand_twist=S.get('up_hand_twist', -15.) * q)


def bird_clips(m, S, which):
    """Standard bird clip library (subset by `which`: {clip: frame count})."""
    tilt = S['tilt']; clips = []
    rest_tip = m.markers['bill_tip'][1]
    if 'stand' in which:
        clips.append(Clip('stand', 'pose', 1, lambda k: bird_pose(m)))
    if 'walk' in which:
        N, stride, duty = which['walk'], S['walk_stride'], S.get('walk_duty', .62)
        bob = S.get('head_bob', True)

        def walk(p):
            legs = {}
            for k, off in (('L', 0.), ('R', .5)):
                lg = m.legs[k]; u = (p - off) % 1
                dx, dz, al, st = foot_cycle(u, duty, stride, S.get('walk_lift', .02), deg(25), deg(55), .2)
                legs[k] = dict(toe=lg.T + np.array([dx, 0, dz]), alpha=al, delta=deg(-10) * (0 if st else math.sin(math.pi * (u - duty) / (1 - duty))))
            q = (2 * p) % 1; h = S.get('hold_frac', .6); amp = stride / 2 * h
            if bob:
                hx = amp / 2 - stride / 2 * q if q < h else -amp / 2 + amp * float(mjerk((q - h) / (1 - h)))
                hz = -.15 * amp * (math.sin(math.pi * (q - h) / (1 - h)) if q >= h else 0)
            else:
                hx = S.get('walk_head_amp', .004) * math.cos(4 * math.pi * p); hz = 0.
            tgt = (rest_tip[0] + hx + S.get('walk_head_fwd', 0.), rest_tip[2] + hz)
            roll = S.get('walk_roll', 5.) * math.sin(2 * math.pi * p)
            dz = S.get('walk_bob', .003) * math.cos(4 * math.pi * p)
            return bird_pose(m, body_roll=roll, body_dz=dz, body_yaw=S.get('walk_yaw', 3.) * math.sin(2 * math.pi * p), head_target=tgt, legs=legs,
                             tail_pitch=S.get('walk_tail', 3.) * math.cos(4 * math.pi * p))
        clips.append(Clip('walk', 'distance', N, walk, stride=stride, speed=S['walk_speed']))
    if 'hop' in which:
        N, stride = which['hop'], S['hop_stride']; duty = .45

        def hop(p):
            dx, dz, al, st = foot_cycle(p, duty, stride, 0., deg(20), deg(40), .25)
            air = 0. if st else math.sin(math.pi * (p - duty) / (1 - duty))
            lift = S.get('hop_h', .03) * air
            legs = {k: dict(toe=m.legs[k].T + np.array([dx, 0, lift * .8]), alpha=al * (1 - air) + deg(35) * air, delta=0.) for k in ('L', 'R')}
            crouch = .006 * math.sin(math.pi * p / duty) if st else 0.
            return bird_pose(m, body_dz=lift - crouch, body_pitch=-6 * air + 5 * (crouch / .006), legs=legs, tail_pitch=10 * air,
                             head_target=(rest_tip[0], rest_tip[2] + lift - crouch * .5))
        clips.append(Clip('hop', 'distance', N, hop, stride=stride, speed=S['hop_speed'], note='both feet together; airborne phase lifts the whole bird'))
    if 'peck' in which:
        N = which['peck']

        def peck(p):
            d = float(smooth((.5 - .5 * math.cos(2 * math.pi * p)) * 1.15))
            gx = S.get('peck_x', .06)
            tgt = (rest_tip[0] * (1 - d) + gx * d, rest_tip[2] * (1 - d) + S.get('peck_z', .004) * d)
            return bird_pose(m, body_pitch=S.get('peck_body', 28.) * d, head_target=tgt, head_pitch=S.get('peck_head', 65.) * d,
                             tail_pitch=-S.get('peck_body', 28.) * .5 * d)
        clips.append(Clip('peck', 'time', N, peck, rate=S.get('peck_rate', 1.2)))
    if 'flap' in which:
        N = which['flap']

        def flap(p):
            st = bird_flap_state(S, p)
            bob = S.get('flap_bob', .004) * math.cos(2 * math.pi * (p - .3))
            return bird_pose(m, body_pitch=tilt + S.get('flight_pitch', 0.), body_dz=bob, wings=st, legs='tuck', tail_spread=S.get('flap_tail', 8.),
                             tail_pitch=-tilt * .6 + S.get('flight_tail', 0.), head_target=S.get('flight_head', None), head_pitch=S.get('flight_head_pitch', 0.))
        clips.append(Clip('flap', 'time', N, flap, rate=S['flap_hz'], legs_check=False))
    if 'glide' in which:
        N = which['glide']

        def glide(k):
            if k == 0:
                st = dict(elev=S.get('glide_elev', 6.), sweep=S.get('glide_sweep', -2.), twist=2., elbow=S.get('glide_elbow', 0.), wrist=S.get('glide_wrist', 0.),
                          spread=S.get('glide_spread', 1.), sec_spread=1.)
                return bird_pose(m, body_pitch=tilt + S.get('flight_pitch', 0.), wings=st, legs='tuck', tail_spread=S.get('glide_tail', 12.),
                                 tail_pitch=-tilt * .6 + S.get('flight_tail', 0.), head_target=S.get('flight_head', None), head_pitch=S.get('flight_head_pitch', 0.))
            st = dict(elev=35., sweep=-22., twist=28., elbow=8., wrist=10., spread=1.25, sec_spread=1.1)
            return bird_pose(m, body_pitch=tilt * .3, wings=st, legs='stand', tail_spread=S.get('flare_tail', 30.), tail_pitch=-tilt * .2 + 12)
        clips.append(Clip('glide', 'pose', N, glide, frame_names=['soar', 'flare'][:N], legs_check=False,
                          note='frame 0 soaring (wings spread, slight dihedral), frame 1 landing flare (spread tail, legs down)'))
    if 'swim' in which:
        N = which['swim']; wl = S['waterline']  # rest-pose height of the water surface on the floating body

        def swim(p):
            bob = S.get('swim_bob', .004) * math.sin(2 * math.pi * p)
            legs = {}
            dz = -wl + bob
            for k, off in (('L', 0.), ('R', .5)):
                lg = m.legs[k]; u = (p - off) % 1
                stroke = -math.cos(2 * math.pi * u)  # -1 forward .. +1 back
                tgt = lg.T + np.array([-S.get('paddle', .03) * stroke - S.get('swim_foot_back', .02), 0, S.get('swim_foot_up', .3) * wl + dz])
                legs[k] = dict(toe=tgt, alpha=deg(40 + 30 * stroke), delta=deg(-20))
            return bird_pose(m, body_dz=dz, body_pitch=S.get('swim_pitch', -6.), legs=legs, tail_pitch=S.get('swim_tail', 8.),
                             head_target=(rest_tip[0] + .004 * math.sin(2 * math.pi * p), rest_tip[2] + dz - .003), head_pitch=0.)
        kind = S.get('swim_kind', 'time')
        clips.append(Clip('swim', kind, N, swim, rate=S.get('swim_rate', .8) if kind == 'time' else None,
                          stride=S.get('swim_stride') if kind == 'distance' else None, speed=S.get('swim_speed') if kind == 'distance' else None, legs_check=False,
                          note='origin = waterline (body floats)'))
    if 'dabble' in which:
        N = which['dabble']; wl = S['waterline']

        def dabble(p):
            d = float(smooth((.5 - .5 * math.cos(2 * math.pi * p)) * 1.2))
            dz = -wl
            tgt = (rest_tip[0] * (1 - d) + (rest_tip[0] + .03) * d, (rest_tip[2] + dz) * (1 - d) + (-.03) * d)
            legs = {k: dict(toe=lg.T + np.array([-.02, 0, S.get('swim_foot_up', .3) * wl + dz]), alpha=deg(50), delta=deg(-20)) for k, lg in m.legs.items()}
            return bird_pose(m, body_dz=dz, body_pitch=-6 + 22 * d, legs=legs, tail_pitch=8 + 14 * d, head_target=tgt, head_pitch=75 * d)
        clips.append(Clip('dabble', 'time', N, dabble, rate=S.get('dabble_rate', .6), legs_check=False, note='origin = waterline; bill dips under water'))
    if 'strike' in which:
        N = which['strike']

        def strike(p):
            d = float(smooth(max(0., math.sin(math.pi * p)) ** .6))
            tgt = (rest_tip[0] * (1 - d) + S.get('strike_x', .3) * d, rest_tip[2] * (1 - d) + .01 * d)
            return bird_pose(m, body_pitch=25 * d, head_target=tgt, head_pitch=55 * d)
        clips.append(Clip('strike', 'time', N, strike, rate=S.get('strike_rate', .5)))
    return clips


# ------------------------------------------------------------------------------------------------ pigeon (feral rock dove)
PIGEON = dict(
    tile=512, tilt=18, body_c=(.0, .088), body_len=.155, body_w=.066, body_d=.076, tail_t=.007,
    fold=dict(hum=(-.55, .1, -.8), fore=(.97, -.05, .2), fore_n=(0, 1, -.05), hand=(-1, -.07, .1), hand_n=(0, 1, .35), sec=(-1, 0, -.04), sec_n=(0, 1, .45),
              prim=(-1, -.06, .12), prim_n=(0, 1, .4)),
    prof_w=(.3, .62, .9, 1., .95, .72, .28), prof_top=(.28, .55, .8, .9, .88, .7, .3), prof_bot=(.3, .62, .92, 1.02, 1.06, .86, .3),
    neck_base=(.3, .4), neck_r=(.024, .015), neck_bend=(-.004, 0, .003),
    head_c=(.09, .168), head_r=.0175, head_len=.044, head_pitch=4,
    bill_len=.019, bill_w=.0045, bill_d=.0065, bill_droop=6, bill_z=-.12,
    eye_r=.0042, eye_fwd=.1, eye_out=.74, eye_up=.25,
    tail_base=(.4, .25), tail_droop=10, tail_len=.118, tail_w0=.035, tail_w1=.064, tail_n=6, tail_round=.05,
    shoulder=(.035, .03, .128), hum=.045, fore=.058, hand=.045, semispan=.325, covert_chord=(.05, .045, .04, .03), wing_t=.008,
    sec_n=5, sec_len=.085, sec_w=.03, prim_n=7, prim_w=.028, tip_back=.065, p10_short=.06,
    hip=(-.008, .019, .077), foot_y=.02, foot_x=.0, femur=.04, tibia=.05, tarsus=.031, tarsus_angle=14, toe=.034, toe_r=.0032, leg_r=.0035, thigh_r=.013,
    walk_stride=.15, walk_speed=.3, walk_lift=.018, hold_frac=.62,
    flap_hz=7., flap_up=65., flap_down=-50., glide_elev=8.,
    peck_x=.075, peck_rate=1.4, peck_body=32., peck_head=70.,
)


@register('pigeon')
def make_pigeon():
    m = build_bird('pigeon', PIGEON)
    m.variants = ['blue_bar', 'checker', 'dark', 'red_ash', 'pied_white']
    m.clips = bird_clips(m, PIGEON, dict(stand=1, walk=12, peck=8, flap=16, glide=2))
    m.locomotion = ['walk', 'flap', 'glide']
    m.colour = pigeon_colour
    return m


# ================================================================================================ texture helpers
def tag(ctx, key, default=0.):
    vals = np.array([p.tags.get(key, default) for p in ctx.parts], float)
    return vals[ctx.part]


def kmask(ctx, *kinds):
    out = np.zeros(ctx.n, bool)
    for k in kinds: out |= ctx.kind == k
    return out


def nmask(ctx, *names):
    out = np.zeros(ctx.n, bool)
    for k in names: out |= ctx.name == k
    return out


def lc(c): return hexlin(c) if isinstance(c, str) else np.asarray(c, float)


def fill(ctx, c): return np.tile(lc(c), (ctx.n, 1))


def put(col, mask, c, t=1.):
    """col[mask] = mix(col, c, t) (c: colour or (n,3) array; t scalar or (n,) array)."""
    c = lc(c) if isinstance(c, str) else np.asarray(c, float)
    t = np.broadcast_to(np.asarray(t, float), (len(col),)) if np.ndim(t) else np.full(len(col), float(t))
    m = mask & (t > 0)
    cc = c[m] if c.ndim == 2 else c
    col[m] = col[m] * (1 - t[m, None]) + cc * t[m, None]
    return col


def feather_scales(ctx, size, seed=11):
    """Overlapping feather tips: darker crescent near each cell edge (F2 - F1 small), cells elongated along the flow."""
    P = ctx.P + ctx.T * 0.
    F1, F2, ID = worley(P, 1. / size, seed)
    edge = smooth(1 - (F2 - F1) / .35)
    return edge, ID


def blade_detail(ctx):
    """Rachis (shaft) line + barb streaks for feather blades: multiplicative factor around 1."""
    cw = np.cos(ctx.th)
    rach = np.exp(-(cw / .06) ** 2)
    barbs = streak(ctx.P, ctx.T, 900., along=.08, seed=5, octaves=1)
    return 1 + .06 * barbs - .1 * rach


def hair_detail(ctx, scale=1., strength=.12, seed=7):
    """Hair streak noise along the loft direction + low-frequency blotches: multiplicative factor around 1."""
    s1 = streak(ctx.P, ctx.T, 260. / scale, along=.09, seed=seed, octaves=2)
    s2 = fbm(ctx.P, 9. / scale, 3, seed + 3)
    return 1 + strength * s1 + .06 * s2


def eye_colour(ctx, col, iris='#7a4a1c', pupil_frac=.55, ring=None):
    """Eye parts: iris disc with a dark pupil (eyes are tiny lofts along +-y; th around the view axis, s from inside to outside)."""
    em = kmask(ctx, 'eye')
    if not em.any(): return col
    out = ctx.s > .25
    r = np.sqrt(np.clip(1 - ctx.s, 0, 1))  # 0 at the outer pole
    put(col, em, '#0b0806')
    put(col, em & out & (r > pupil_frac * .5), iris)
    put(col, em & out & (r <= pupil_frac * .5), '#050404')
    if ring is not None: put(col, em & (ctx.s < .5), ring)
    return col


# ------------------------------------------------------------------------------------------------ pigeon colours
def pigeon_colour(ctx, variant):
    k = ctx.kind; P = ctx.P; N = ctx.N
    up = N[:, 2] > 0
    base = {'blue_bar': '#9aa1ad', 'checker': '#8c929e', 'dark': '#4a4d55', 'red_ash': '#cdbfb6', 'pied_white': '#d8d8d6'}[variant]
    head = {'blue_bar': '#5e6370', 'checker': '#565b67', 'dark': '#2e3036', 'red_ash': '#b7a69c', 'pied_white': '#d0d0ce'}[variant]
    cov = {'blue_bar': '#aab1bc', 'checker': '#9aa0aa', 'dark': '#55585f', 'red_ash': '#d9ccc3', 'pied_white': '#e2e2df'}[variant]
    bar = {'blue_bar': '#202124', 'checker': '#26272b', 'dark': '#1b1b1e', 'red_ash': '#7a3b28', 'pied_white': '#7b7f88'}[variant]
    prim = {'blue_bar': '#4c4f57', 'checker': '#45484f', 'dark': '#2a2b2f', 'red_ash': '#b8a093', 'pied_white': '#c9c9c6'}[variant]
    col = fill(ctx, base)
    body = kmask(ctx, 'body')
    # breast: slightly darker, vinaceous tinge; rump paler
    fwd = (P[:, 0] - ctx.parts[0].curve.ctrl[:, 0].mean())
    put(col, body & (N[:, 2] < .2) & (fwd > .0), '#8a8592' if variant != 'red_ash' else '#c2aaa0', smooth((fwd - .0) / .04) * .6)
    rump = body & up & (fwd < -.03)
    if variant in ('blue_bar', 'checker'): put(col, rump, '#c3c8d0', smooth((-fwd - .03) / .03) * .5)
    # head + neck: darker, iridescent neck patch (green / purple sheen baked as dark green-violet)
    put(col, kmask(ctx, 'head'), head)
    nk = kmask(ctx, 'neck')
    sheen = .5 + .5 * np.sin(ctx.th * 2 + 6 * fbm(P, 40, 2, 3))
    if variant in ('blue_bar', 'checker', 'dark'):
        irid = mix(lc('#2f5a3c') * (1 if variant != 'dark' else .7), lc('#5b3a63') * (1 if variant != 'dark' else .7), sheen)
        put(col, nk, irid, smooth((ctx.s - .05) / .3) * .9)
        put(col, nk, head, smooth((ctx.s - .75) / .2))
        # spill onto the upper breast
        neckbase = ctx.parts[[p.name for p in ctx.parts].index('neck')].curve.pos(.1)[0]
        dn = np.linalg.norm(P - neckbase, axis=1)
        put(col, body, irid, smooth(1 - dn / .032) * .8)
    elif variant == 'red_ash':
        put(col, nk, '#b49b95', .5 + .3 * sheen)
    # wings: coverts paler, two dark bars on the inner wing (greater coverts + secondaries), dark primaries
    wing = kmask(ctx, 'wing'); sec = kmask(ctx, 'sec'); pr = kmask(ctx, 'prim')
    chord = (1 - np.cos(ctx.th)) / 2
    put(col, wing, cov)
    put(col, wing & ~up, '#c9ccd2' if variant != 'dark' else '#606369')  # pale underwing
    put(col, sec, cov)
    put(col, sec & ~up, '#bfc3c9' if variant != 'dark' else '#5a5d63')
    f = tag(ctx, 'f', .5)
    # bar 1 across the secondaries (towards their tips), bar 2 on the greater coverts (trailing edge of the arm loft)
    for b0, b1 in ((.28, .44), (.66, .84)):
        put(col, sec & up & (f > .15), bar, smooth((ctx.s - b0) / .04) * smooth((b1 - ctx.s) / .04) * .95)
    if variant == 'checker':
        F1, F2, ID = worley(P, 140., 21)
        chk = (F2 - F1 > .08) & (ID > .35)
        put(col, (wing | sec) & up & chk, bar, .75)
    if variant == 'pied_white':
        F1, F2, ID = worley(P, 18., 5)
        blot = (ID < .35) & (F1 < .5)
        put(col, (body | nk | kmask(ctx, 'head') | wing) & blot, '#6f7480', .9)
    q = tag(ctx, 'q', .5)
    put(col, pr, prim)
    put(col, pr, '#1d1d20' if variant != 'red_ash' else '#a08070', smooth((ctx.s - .45) / .3) * (1 - q) * .8)
    put(col, pr & ~up, '#8e9198' if variant != 'red_ash' else '#c8b6aa', .6)
    # tail: grey with a dark terminal band
    tl = kmask(ctx, 'tailf')
    put(col, tl, '#7b818c' if variant not in ('red_ash', 'pied_white', 'dark') else (base if variant != 'dark' else '#3c3e44'))
    put(col, tl, bar if variant != 'pied_white' else '#b7b8b6', smooth((ctx.s - .74) / .06) * .95)
    tf = tag(ctx, 'f', 0.)
    put(col, tl & (np.abs(tf) > .45) & (ctx.s < .74), '#d9dadc', .6)
    # feather detail
    edge, ID = feather_scales(ctx, .009)
    plum = body | nk | kmask(ctx, 'head') | wing
    col[plum] *= (1 - .1 * edge[plum])[:, None] * (1 + .05 * (ID[plum, None] - .5))
    bd = blade_detail(ctx); bl = sec | pr | tl
    col[bl] *= bd[bl, None]
    # bill: dark with a white cere at the base
    bi = kmask(ctx, 'bill')
    put(col, bi, '#3a3536')
    put(col, bi, '#e3ddd6', smooth((.32 - ctx.s) / .08) * smooth((N[:, 2] - .1) / .3))
    # legs + feet: coral pink-red, darker claws
    leg = kmask(ctx, 'tarsus', 'toe')
    put(col, leg, '#b8504f')
    put(col, kmask(ctx, 'toe'), '#2a2222', smooth((ctx.s - .82) / .08))
    th = kmask(ctx, 'thigh')
    put(col, th, base)
    put(col, th, '#b8504f', smooth((ctx.s - .93) / .05))
    col = eye_colour(ctx, col, iris='#c4601c', pupil_frac=.55)
    return col


# ================================================================================================ quadrupeds
def _xz(p, y=0.): return np.array([p[0], y, p[1]], float)


def build_quadruped(name, Q):
    """Generic quadruped from an explicit spec Q (metres, left side; bind pose = standing square)."""
    m = Model(name, 'mammal'); sk = m.sk; m.spec = Q
    m.tile = Q.get('tile', 1024); m.size_class = Q.get('size_class', 'large')
    sk.add('root', None, (0, 0, 0)); sk.add('body', 'root', _xz(Q['com']))
    sk.add('pelvis', 'body', _xz(Q['lumbar'])); sk.add('chest', 'body', _xz(Q['thoracic']))
    # ---- trunk: vertical sections (x, top, bottom, half width, z of max width, exponent)
    if Q.get('trunk_pts'):  # upright / curved trunk: perpendicular sections along a centre curve (kangaroo)
        pts = [_xz(p) for p in Q['trunk_pts']]; sec = Q['trunk_sec']
        span = float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))
        chain = [pts[0] - (pts[1] - pts[0]) * .5, _xz(Q['lumbar']), _xz(Q['thoracic']), pts[-1] + (pts[-1] - pts[-2]) * .5]
        m.add(Part('trunk', 'trunk', pts, sec, rings=Q.get('trunk_rings', 30), around=Q.get('trunk_around', 28),
                   skin=dict(chain=chain, bones=['pelvis', 'body', 'chest'], blend=[span * .12, span * .12]), tex=1.))
    else:
        tr = np.array(Q['trunk'], float)
        pts = [_xz((r[0], r[4])) for r in tr]
        sec = [(r[3], r[1] - r[4], r[4] - r[2], r[5]) for r in tr]
        x0, x1 = tr[0, 0], tr[-1, 0]
        chain = [_xz((x0 - .05, Q['lumbar'][1])), _xz(Q['lumbar']), _xz(Q['thoracic']), _xz((x1 + .05, Q['thoracic'][1]))]
        span = x1 - x0
        m.add(Part('trunk', 'trunk', pts, sec, rings=Q.get('trunk_rings', 30), around=Q.get('trunk_around', 28), vertical=True,
                   skin=dict(chain=chain, bones=['pelvis', 'body', 'chest'], blend=[span * .12, span * .12]), tex=1.))
    # ---- neck chain + head
    nj = [_xz(p) for p in Q['neck_joints']]  # neck bone heads (base first), last = head joint
    prev = 'chest'; nbones = []
    for i, p in enumerate(nj[:-1]):
        b = sk.add(f'neck{i + 1}', prev, p); nbones.append(b); prev = b
    sk.add('head', prev, nj[-1]); m.neck_bones = nbones
    npts = [_xz(p) for p in Q['neck_pts']]
    nlen = sum(np.linalg.norm(nj[i + 1] - nj[i]) for i in range(len(nj) - 1))
    nchain = [npts[0] - (npts[1] - npts[0]) * .3] + nj + [nj[-1] + (nj[-1] - nj[-2]) * .5]
    m.add(Part('neck', 'neck', npts, Q['neck_sec'], rings=Q.get('neck_rings', 16), around=Q.get('neck_around', 20),
               skin=dict(chain=nchain, bones=['chest'] + nbones + ['head'], blend=nlen * Q.get('neck_blend', .14)), tex=1.))
    hpts = [_xz(p) for p in Q['head_pts']]
    m.add(Part('head', 'head', hpts, Q['head_sec'], rings=Q.get('head_rings', 18), around=Q.get('head_around', 20), skin='head', tex=1.6))
    m.markers['muzzle'] = ('head', hpts[-1] + np.array([0, 0, -Q['head_sec'][-1][2] * .5]))
    m.markers['head_c'] = ('head', hpts[len(hpts) // 2])
    # eyes
    ex, ey, ez, er = Q['eye']
    for side, sg in (('L', 1), ('R', -1)):
        ec = np.array([ex, sg * ey, ez]); d = np.array([.15, sg, .05]); d /= np.linalg.norm(d)
        m.add(Part(f'eye_{side}', 'eye', [ec - d * er * .5, ec + d * er * .55], [(er, er, er), (er * .55,) * 3], rings=4, around=8, skin='head',
                   ref=(1, 0, 0), tex=1.5))
    # ears
    if Q.get('ears'):
        E = Q['ears']
        for side, sg in (('L', 1), ('R', -1)):
            ep = [np.array([p[0], sg * p[1], p[2]]) for p in E['pts']]
            b = sk.add(f'ear_{side}', 'head', ep[0])
            m.add(Part(f'ear_{side}', 'ear', ep, E['sec'], rings=E.get('rings', 7), around=8, skin=b, ref=E.get('ref', (1, 0, 0)), tex=1.2,
                       tags=dict(side=sg)))
    # tail
    if Q.get('tail_pts'):
        tp = [_xz(p) for p in Q['tail_pts']]; prev = 'pelvis'; tb = []
        for i, p in enumerate(tp[:-1][:Q.get('tail_bones', 5)]):
            b = sk.add(f'tail{i + 1}', prev, p); tb.append(b); prev = b
        m.tail_bones = tb
        jt = [tp[0] - (tp[1] - tp[0]) * .5] + [sk.head[sk.index[b]] for b in tb] + [tp[-1] + (tp[-1] - tp[-2]) * .3]
        m.add(Part('tail', 'tail', tp, Q['tail_sec'], rings=Q.get('tail_rings', 14), around=Q.get('tail_around', 10),
                   skin=dict(chain=jt, bones=['pelvis'] + tb, blend=.25 * float(np.linalg.norm(tp[-1] - tp[0])) / len(tb)), tex=1., ref=(0, 1, 0)))
    else:
        m.tail_bones = []
    # legs
    m.legs = {}
    for fh in ('F', 'H'):
        L = Q['legs'][fh]
        for side, sg in (('L', 1), ('R', -1)):
            key = side + fh; y = sg * L['y']
            P = {nm: np.array([p[0], y + sg * (p[2] if len(p) > 2 else 0.), p[1]]) for nm, p, r in L['pts']}
            order = [nm for nm, p, r in L['pts']]
            parent = 'chest' if fh == 'F' else 'pelvis'
            scap = None
            if fh == 'F' and L.get('scap'):
                sp = np.array([L['scap'][0], y * .6, L['scap'][1]])
                sk.add(f'{key}_scap', 'chest', sp); scap = (f'{key}_scap', sp); parent_up = f'{key}_scap'
            else:
                parent_up = parent
            bn = [sk.add(f'{key}_upper', parent_up, P['J0']), sk.add(f'{key}_lower', f'{key}_upper', P['J1']),
                  sk.add(f'{key}_cannon', f'{key}_lower', P['J2']), sk.add(f'{key}_foot', f'{key}_cannon', P['J3'])]
            T = np.array([L['T'][0], y, L['T'][1]])
            m.legs[key] = Leg(key, [P['J0'], P['J1'], P['J2'], P['J3']], T, bn, +1 if fh == 'H' else -1, parent, scap=scap)
            lp = [P[nm] for nm in order]; ls = [r for nm, p, r in L['pts']]
            jn = ['J0', 'J1', 'J2', 'J3']
            ch = [lp[0] + np.array([0, 0, .2])] + [P[j] for j in jn] + [lp[-1] - np.array([0, 0, .1])]
            blend = L.get('blend', [.03, .025, .02, .012])
            m.add(Part(f'leg_{key}', 'leg', lp, ls, rings=L.get('rings', 26), around=L.get('around', 14),
                       skin=dict(chain=ch, bones=[parent_up, bn[0], bn[1], bn[2], bn[3]], blend=[L.get('top_blend', .05)] + list(blend[1:])), tex=1.,
                       tags=dict(fore=1. if fh == 'F' else 0., side=sg, hoof_z=L.get('hoof_z', 0.))))
            if L.get('paw'):
                pw = L['paw']
                pp = [np.array([x, y, z]) for x, z in pw['pts']]
                m.add(Part(f'paw_{key}', 'paw', pp, pw['sec'], rings=8, around=12, skin=bn[3], tex=1.2, tags=dict(side=sg)))
    for fn in Q.get('extras', []): fn(m)
    return m


def _neck_angles(m, angs):
    """angs: degrees per neck bone then the head (local pitch, + = nose down)."""
    return {b: Ry(deg(a)) for b, a in zip(m.neck_bones + ['head'], angs)}


def quad_pose(m, dx=0., dz=0., pitch=0., roll=0., yaw=0., flex=0., legs=None, neck=None, target=None, head_pitch=0., head_yaw=0., neck_yaw=0.,
              tail=None, ears=None, snap=None, extra=None, auto=False):
    """Pose dict for a quadruped (degrees). target: world (x, z) for the muzzle (neck solve, head world pitch head_pitch)."""
    rot = {'body': Rz(deg(yaw)) @ Rx(deg(roll)) @ Ry(deg(pitch)), 'pelvis': Ry(deg(-flex)), 'chest': Ry(deg(flex * .7))}
    loc = {'body': np.array([dx, 0, dz])}
    if neck is not None: rot.update(_neck_angles(m, neck))
    if neck_yaw:
        nb = m.neck_bones
        for b in nb: rot[b] = Rz(deg(neck_yaw) / len(nb)) @ rot.get(b, I3)
    if tail is not None:
        for b, (tp, ty) in zip(m.tail_bones, tail): rot[b] = Rz(deg(ty)) @ Ry(deg(tp))
    if ears is not None:
        for side, sg in (('L', 1), ('R', -1)):
            if f'ear_{side}' in m.sk: rot[f'ear_{side}'] = Rx(deg(ears[1]) * sg) @ Ry(deg(ears[0]))
    if extra: rot.update(extra)
    pose = dict(rot=rot, loc=loc, chains=[])
    if legs is None:
        legs = {k: dict(toe=lg.T.copy(), alpha=0.) for k, lg in m.legs.items()}
    pose['legs'] = legs
    if target is not None:
        nb = len(m.neck_bones)
        u = [1. - .4 * i / max(nb - 1, 1) for i in range(nb)]; v = [i / max(nb - 1, 1) for i in range(nb)]
        pose['chains'].append(dict(bones=m.neck_bones, u=u, v=v, effector='head', point=m.markers['muzzle'][1], target=np.array([target[0], 0, target[1]]),
                                   head_R=Rz(deg(head_yaw)) @ Ry(deg(head_pitch))))
    if snap: pose['snap'] = snap
    if auto: pose['auto_height'] = True
    return pose


def gait_legs(m, G, p, body_R=None):
    """Foot targets for every leg at phase p from a gait spec G."""
    legs = {}; stance = {}
    for key, leg in m.legs.items():
        fh = key[1]
        u = (p - G['off'][key]) % 1
        dx, dz, al, st = foot_cycle(u, G['duty'], G['stride'], G['lift'][fh], deg(G['alpha_off'][fh]), deg(G['alpha_sw'][fh]), G.get('breakover', .2))
        toe = leg.T + np.array([G['x0'][fh] + dx, 0, dz])
        h = leg.J[0][2]
        sweep = -(toe[0] - leg.J[0][0] - (leg.T[0] - leg.J[0][0])) / h
        w = 0. if st else math.sin(math.pi * (u - G['duty']) / (1 - G['duty']))
        delta = G['dk'][fh] * sweep + deg(G['fold'][fh]) * w
        lg = dict(toe=toe, alpha=al, delta=delta)
        if leg.scap: lg['scap'] = G.get('scap_k', .35) * sweep
        legs[key] = lg; stance[key] = st
    return legs


def quad_gait_clip(m, name, N, G):
    """Locomotion clip from a gait spec: body bob / pitch / roll / spine flex / head nod / tail as harmonics of the phase."""
    def fn(p):
        legs = gait_legs(m, G, p)
        def harm(spec):
            if not spec: return 0.
            amp, ph, k = spec
            return amp * math.cos(2 * math.pi * (k * p - ph))
        neck = [a + harm(G.get('nod')) * w for a, w in zip(G.get('neck', [0.] * (len(m.neck_bones) + 1)), G.get('nod_w', [.5] * len(m.neck_bones) + [-.3]))]
        tail = [(G.get('tail_pitch', 0.) + harm(G.get('tail_p')), harm(G.get('tail_y'))) for _ in m.tail_bones]
        return quad_pose(m, dz=harm(G.get('bob')) + G.get('dz', 0.), dx=harm(G.get('surge')), pitch=harm(G.get('pitch')) + G.get('pitch0', 0.), roll=harm(G.get('roll')),
                         flex=harm(G.get('flex')), legs=legs, neck=neck, tail=tail, ears=G.get('ears'), auto=True)
    return Clip(name, 'distance', N, fn, stride=G['stride'], speed=G['speed'], note=G.get('note'))


def gait(kind, stride, speed, **kw):
    """Gait presets (footfall phase offsets: touchdown time of each foot in the cycle; duty = stance fraction)."""
    base = dict(lift=dict(F=.06, H=.05), x0=dict(F=0., H=0.), alpha_off=dict(F=35., H=30.), alpha_sw=dict(F=80., H=55.), dk=dict(F=.25, H=.35),
                fold=dict(F=25., H=-5.), breakover=.22)
    if kind == 'walk':     # lateral-sequence walk: LH, LF, RH, RF
        base.update(duty=.66, off=dict(LH=0., LF=.24, RH=.5, RF=.74), bob=(.008, .1, 2), pitch=(1.2, .35, 2), roll=(1.5, .0, 1), nod=(3., .15, 2))
    elif kind == 'pace':   # lateral pairs together (camel, giraffe)
        base.update(duty=.62, off=dict(LH=0., LF=.04, RH=.5, RF=.54), bob=(.01, .1, 2), roll=(3., .2, 1), nod=(3., .15, 2))
    elif kind == 'trot':   # diagonal pairs
        base.update(duty=.45, off=dict(LH=0., RF=.02, RH=.5, LF=.52), bob=(.02, .15, 2), pitch=(1., .3, 2), nod=(2., .2, 2))
    elif kind == 'gallop':  # rotary gallop: LH, RH, RF, LF (dog / cheetah style)
        base.update(duty=.3, off=dict(LH=0., RH=.1, RF=.48, LF=.58), bob=(.04, .55, 1), pitch=(7., .25, 1), flex=(10., .05, 1), nod=(6., .3, 1),
                    alpha_sw=dict(F=95., H=70.), fold=dict(F=45., H=-10.))
    elif kind == 'tgallop':  # transverse gallop: LH, RH, LF, RF (horse, cattle, zebra)
        base.update(duty=.35, off=dict(LH=0., RH=.12, LF=.4, RF=.52), bob=(.04, .5, 1), pitch=(5., .25, 1), flex=(3., .05, 1), nod=(7., .3, 1),
                    alpha_sw=dict(F=100., H=70.), fold=dict(F=55., H=-10.))
    elif kind == 'bound':  # half-bound: hind pair nearly together, fore pair offset (deer / antelope run)
        base.update(duty=.28, off=dict(LH=0., RH=.04, LF=.42, RF=.5), bob=(.08, .55, 1), pitch=(9., .25, 1), flex=(12., .05, 1), nod=(6., .3, 1),
                    alpha_sw=dict(F=100., H=80.), fold=dict(F=60., H=-15.))
    base.update(stride=stride, speed=speed)
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict): base[k] = dict(base[k], **v)
        else: base[k] = v
    return base


# ------------------------------------------------------------------------------------------------ dog (medium mixed breed, 55 cm withers, ~22 kg)
def _paw(cx, cz, ln, w, h):
    return dict(pts=[(cx - ln * .5, cz), (cx - ln * .15, cz + h * .05), (cx + ln * .22, cz), (cx + ln * .5, cz - h * .35)],
                sec=[(w * .55, h * .5, h * .6), (w, h, h), (w * .92, h * .8, h), (w * .4, h * .3, h * .45)])


DOG = dict(
    tile=1024, size_class='small',
    com=(0., .45), lumbar=(-.13, .47), thoracic=(.1, .47),
    trunk=[(-.365, .50, .445, .032, .47, 2.2), (-.34, .53, .385, .066, .465, 2.2), (-.30, .54, .345, .088, .46, 2.3), (-.23, .54, .345, .098, .455, 2.3),
           (-.15, .533, .37, .095, .46, 2.3), (-.06, .538, .34, .106, .45, 2.3), (.04, .545, .295, .117, .435, 2.3), (.12, .555, .272, .12, .43, 2.3),
           (.19, .56, .278, .114, .44, 2.3), (.25, .55, .31, .098, .45, 2.3), (.30, .518, .355, .076, .445, 2.3), (.33, .468, .4, .04, .435, 2.2)],
    neck_joints=[(.2, .48), (.28, .565), (.345, .63)],
    neck_pts=[(.15, .455), (.23, .525), (.29, .585), (.335, .63), (.36, .652)],
    neck_sec=[(.09, .085, .1), (.082, .076, .088), (.071, .066, .076), (.061, .06, .065), (.054, .054, .054)],
    head_pts=[(.325, .672), (.365, .684), (.408, .678), (.44, .66), (.48, .642), (.515, .63), (.54, .622)],
    head_sec=[(.036, .03, .032), (.06, .052, .06), (.062, .046, .062), (.047, .034, .052), (.036, .032, .043), (.03, .027, .034), (.015, .013, .015)],
    eye=(.432, .036, .676, .0085),
    ears=dict(pts=[(.352, .04, .708), (.35, .054, .718), (.345, .062, .695), (.347, .065, .655), (.353, .064, .618)],
              sec=[(.024, .007, .007), (.032, .007, .007), (.036, .006, .006), (.032, .005, .005), (.014, .004, .004)], ref=(1, 0, 0)),
    tail_pts=[(-.345, .50), (-.395, .49), (-.44, .455), (-.472, .395), (-.49, .325), (-.495, .255)],
    tail_sec=[(.034, .036, .034), (.031, .032, .031), (.027, .028, .027), (.023, .023, .023), (.018, .018, .018), (.008, .008, .008)],
    legs=dict(
        F=dict(y=.066, scap=(.17, .52), T=(.29, 0.),
               pts=[('top', (.19, .49, -.035), (.03, .045, .045)), ('J0', (.27, .41, -.015), (.042, .052, .055)), ('m01', (.235, .355, -.005), (.044, .054, .058)),
                    ('J1', (.192, .3), (.035, .039, .047)), ('m12', (.2, .2), (.031, .034, .036)), ('J2', (.212, .09), (.023, .024, .025)),
                    ('J3', (.232, .036), (.019, .02, .019)), ('end', (.238, .024), (.016, .016, .016))],
               paw=_paw(.258, .022, .07, .027, .023), blend=[.04, .03, .02, .012]),
        H=dict(y=.07, T=(-.222, 0.),
               pts=[('top', (-.24, .5, -.04), (.045, .065, .065)), ('J0', (-.22, .44, -.025), (.05, .072, .078)), ('m01', (-.19, .36, -.01), (.054, .07, .07)),
                    ('J1', (-.155, .29), (.04, .044, .048)), ('m12', (-.215, .21), (.032, .034, .044)), ('J2', (-.285, .135), (.023, .022, .029)),
                    ('J3', (-.272, .036), (.018, .019, .018)), ('end', (-.268, .024), (.016, .016, .016))],
               paw=_paw(-.25, .022, .064, .026, .022), blend=[.05, .03, .02, .012])),
)


@register('dog')
def make_dog():
    Q = DOG; m = build_quadruped('dog', Q)
    m.variants = ['tan', 'black', 'black_and_tan', 'white_brown_patched', 'grey_brindle', 'cream']
    m.colour = dog_colour
    nn = len(m.neck_bones) + 1
    paws = dict(alpha_sw=dict(F=55., H=45.), alpha_off=dict(F=30., H=28.))
    walk = gait('walk', .66, 1.0, **paws, lift=dict(F=.05, H=.045), neck=[-4, 2, 6], tail_pitch=-8., tail_y=(6., .0, 1))
    trot = gait('trot', 1.05, 2.6, **paws, lift=dict(F=.07, H=.06), neck=[6, 4, 2], tail_pitch=-12., tail_y=(4., .0, 1), dz=-.01)
    run = gait('gallop', 1.8, 5.5, alpha_sw=dict(F=70., H=55.), lift=dict(F=.1, H=.09), neck=[16, 6, 0], tail_pitch=-20., tail_p=(8., .3, 1), dz=-.02,
               x0=dict(F=.03, H=.02))

    def stand(p):
        s = math.sin(2 * math.pi * p)
        tail = [(-10., 18. * s * (.4 + .6 * i / 4)) for i in range(len(m.tail_bones))]
        return quad_pose(m, neck=[0, 0, 2 * math.sin(math.pi * 2 * p)], tail=tail, head_yaw=0., neck_yaw=6 * math.sin(2 * math.pi * p) * 0, dz=.002 * s)

    def sniff(p):
        s = math.sin(2 * math.pi * p); c = math.cos(2 * math.pi * p)
        legs = {k: dict(toe=lg.T.copy(), alpha=0.) for k, lg in m.legs.items()}
        return quad_pose(m, pitch=10., dz=-.05, legs=legs, target=(.42 + .02 * c, .03 + .008 * (1 - c)), head_pitch=60., neck_yaw=14 * s,
                         tail=[(-15., 8 * s) for _ in m.tail_bones])

    def sit(k):
        legs = {}
        for key, lg in m.legs.items():
            if key[1] == 'H': legs[key] = dict(toe=lg.T + np.array([.13, 0, 0]), alpha=0., delta=deg(-82))
            else: legs[key] = dict(toe=lg.T + np.array([-.02, 0, 0]), alpha=0.)
        return quad_pose(m, pitch=-36., dz=-.17, dx=-.0, legs=legs, neck=[-12, -4, 30], tail=[(50., 0.), (25, 0), (25, 0), (20, 0), (15, 0)],
                         snap=dict(kinds=('trunk', 'tail', 'leg', 'paw'), z=.0))

    m.clips = [Clip('stand', 'time', 8, stand, rate=1.5, note='idle: tail wag'), quad_gait_clip(m, 'walk', 16, walk), quad_gait_clip(m, 'trot', 12, trot),
               quad_gait_clip(m, 'run', 12, run), Clip('sniff', 'time', 8, sniff, rate=.8, note='nose near the ground'),
               Clip('sit', 'pose', 1, sit)]
    m.clips[3].note = 'rotary gallop'
    m.locomotion = ['walk', 'trot', 'run']
    return m


def dog_colour(ctx, variant):
    P = ctx.P; N = ctx.N; k = ctx.kind
    coat = {'tan': '#b07a45', 'black': '#1c1a19', 'black_and_tan': '#1e1b19', 'white_brown_patched': '#e4ddd0', 'grey_brindle': '#7a6e62', 'cream': '#e0c9a0'}[variant]
    light = {'tan': '#d6b48a', 'black': '#2a2725', 'black_and_tan': '#a8642e', 'white_brown_patched': '#ece7dc', 'grey_brindle': '#a59a8c', 'cream': '#efe0c4'}[variant]
    col = fill(ctx, coat)
    # countershading: belly, inner legs, chest, throat lighter
    belly = np.clip(-N[:, 2], 0, 1)
    inner = kmask(ctx, 'leg') & (np.abs(N[:, 1]) > .3) & (np.sign(N[:, 1]) != np.sign(P[:, 1]))
    if variant != 'black':
        put(col, kmask(ctx, 'trunk', 'neck', 'head'), light, smooth((belly - .25) / .5) * .85)
        put(col, inner, light, .7)
    head = kmask(ctx, 'head'); s = ctx.s
    if variant == 'black_and_tan':
        tanm = np.zeros(ctx.n)
        tanm = np.maximum(tanm, (head & (s > .55)).astype(float) * smooth((-N[:, 2] + .2) / .4))  # muzzle sides / under
        tanm = np.maximum(tanm, (kmask(ctx, 'leg', 'paw') & (P[:, 2] < .3)).astype(float))
        tanm = np.maximum(tanm, (kmask(ctx, 'trunk', 'neck') & (belly > .55)).astype(float) * .9)
        # eyebrow spots
        for sg in (1, -1):
            d = np.linalg.norm(P - np.array([.44, sg * .03, .722]), axis=1); tanm = np.maximum(tanm, (head & (d < .012)).astype(float))
        tanm = np.maximum(tanm, (kmask(ctx, 'tail') & (N[:, 2] < -.3) & (s < .3)).astype(float))
        put(col, np.ones(ctx.n, bool), light, smooth(tanm))
    if variant == 'tan':
        put(col, head & (s > .7), '#5a3d25', smooth((s - .7) / .15) * .6)  # darker muzzle
        put(col, kmask(ctx, 'ear'), '#7a5030', .6)
    if variant == 'white_brown_patched':
        F1, F2, ID = worley(P, 4.5, 41)
        n_ = fbm(P, 18., 3, 43)
        patch = smooth((.55 - F1 + .1 * n_) / .05) * (ID < .55)
        brown = '#6b4426'
        put(col, kmask(ctx, 'trunk', 'neck', 'tail', 'leg'), brown, patch)
        put(col, kmask(ctx, 'ear'), brown)
        put(col, head & (s < .55), brown, smooth((.5 - s) / .1) * smooth((np.abs(P[:, 1]) - .012) / .01))  # blaze stays white
    if variant == 'grey_brindle':
        q = P[:, 0] * 70 + 4 * fbm(P, 6., 3, 51) + 1.5 * fbm(P * np.array([1, 1, .15]), 40., 2, 52)
        br = smooth((np.sin(q * 2.2) - .2) / .5) * (.6 + .4 * fbm(P, 25., 2, 53))
        put(col, kmask(ctx, 'trunk', 'neck', 'leg', 'tail', 'head'), '#2e2721', np.clip(br, 0, 1) * .55)
        put(col, head & (s > .65), '#2a2420', .5)
    if variant == 'cream':
        put(col, kmask(ctx, 'ear'), '#c9a878', .6)
    # hair detail
    hd = hair_detail(ctx, 1., .1 if variant != 'black' else .2)
    fur = ~kmask(ctx, 'eye')
    col[fur] *= hd[fur, None]
    # nose leather, lips, pads, claws, eyes
    nose = head & (s > .93) & (N[:, 0] > .2)
    put(col, head, '#0e0c0c', smooth((s - .9) / .04) * smooth((N[:, 0] + .1) / .3))
    put(col, head & (s > .72) & (N[:, 2] < -.2) & (np.abs(N[:, 1]) > .4), '#1a1514', .5)  # lip line
    paw = kmask(ctx, 'paw')
    put(col, paw & (N[:, 2] < -.5), '#1a1716')
    put(col, paw & (ctx.s > .82) & (N[:, 2] < .3), '#24201d', .8)  # claws
    put(col, kmask(ctx, 'ear') & (ctx.N[:, 1] * tag(ctx, 'side', 1.) < -.3), '#8a6a5c' if variant in ('cream', 'white_brown_patched', 'tan') else coat, .3)
    col = eye_colour(ctx, col, iris='#4a2a12', pupil_frac=.45)
    return col


# ------------------------------------------------------------------------------------------------ shared ungulate helpers
def hoof_leg(top, J0, m01, J1, m12, J2, mc, J3, past, cor, r, hoof_r, top_dy=0., j0_dy=0., hoof_back=.0):
    """Leg point list for an unguligrade limb (top inside the trunk -> hoof bottom at z = 0).
    r: radii dict per point (w, front, back); hoof: coronet + flat bottom directly below."""
    hx, hz = cor
    return [('top', (top[0], top[1], top_dy), r['top']), ('J0', (J0[0], J0[1], j0_dy), r['J0']), ('m01', m01, r['m01']), ('J1', J1, r['J1']),
            ('m12', m12, r['m12']), ('J2', J2, r['J2']), ('mc', mc, r['mc']), ('J3', J3, r['J3']), ('past', past, r['past']),
            ('cor', (hx, hz), (hoof_r * .92, hoof_r * .95, hoof_r * .9)), ('bot', (hx - hoof_back, 0.), (hoof_r * 1.05, hoof_r * 1.12, hoof_r))]


def hoof_colour(ctx, col, c='#2b2622', z=None):
    lm = kmask(ctx, 'leg')
    zz = tag(ctx, 'hoof_z', .07) if z is None else z
    put(col, lm, c, smooth((zz - ctx.P[:, 2]) / .006))
    return col


def mammal_base(ctx, coat, belly=None, belly_amt=.6, detail=.1, scale=1., seed=7):
    col = fill(ctx, coat)
    if belly is not None:
        b = np.clip(-ctx.N[:, 2], 0, 1)
        put(col, kmask(ctx, 'trunk', 'neck'), belly, smooth((b - .3) / .5) * belly_amt)
    return col


def finish_fur(ctx, col, scale=1., strength=.1, seed=7):
    hd = hair_detail(ctx, scale, strength, seed)
    fur = ~kmask(ctx, 'eye')
    col[fur] *= hd[fur, None]
    return col


# ------------------------------------------------------------------------------------------------ cattle (European cow, 1.40 m withers, ~600 kg)
_CR = dict(top=(.13, .16, .16), J0=(.13, .15, .15), m01=(.12, .14, .15), J1=(.085, .09, .11), m12=(.072, .075, .085), J2=(.062, .062, .066),
           mc=(.045, .046, .05), J3=(.05, .052, .056), past=(.044, .046, .044))
_CRH = dict(top=(.15, .2, .2), J0=(.15, .2, .2), m01=(.13, .17, .17), J1=(.09, .11, .12), m12=(.08, .08, .11), J2=(.055, .055, .08),
            mc=(.045, .046, .05), J3=(.05, .052, .056), past=(.044, .046, .044))


def _udder(m):
    m.add(Part('udder', 'udder', [_xz((-.66, .73)), _xz((-.55, .7)), _xz((-.42, .7)), _xz((-.34, .74))],
               [(.07, .07, .05, 2.2), (.15, .1, .1, 2.4), (.15, .1, .1, 2.4), (.08, .07, .06, 2.2)], rings=10, around=16, vertical=True, skin='pelvis', tex=.8))


CATTLE = dict(
    tile=1024, size_class='large',
    com=(0., 1.0), lumbar=(-.35, 1.18), thoracic=(.3, 1.18),
    trunk=[(-.93, 1.36, 1.12, .07, 1.25, 2.6), (-.89, 1.41, .96, .17, 1.22, 2.8), (-.79, 1.43, .86, .25, 1.17, 3.), (-.63, 1.435, .8, .29, 1.12, 3.),
           (-.45, 1.425, .72, .31, 1.06, 2.8), (-.25, 1.415, .64, .345, 1.0, 2.6), (0., 1.41, .61, .355, .98, 2.6), (.25, 1.42, .64, .325, 1.01, 2.6),
           (.45, 1.425, .68, .28, 1.05, 2.6), (.62, 1.405, .72, .235, 1.07, 2.6), (.76, 1.31, .78, .18, 1.04, 2.5), (.84, 1.19, .86, .11, 1.0, 2.4),
           (.88, 1.09, .92, .05, .99, 2.2)],
    trunk_rings=34, trunk_around=30,
    neck_joints=[(.55, 1.0), (.82, 1.2), (1.05, 1.31)],
    neck_pts=[(.5, 1.1), (.74, 1.21), (.9, 1.28), (1.01, 1.31), (1.07, 1.32)],
    neck_sec=[(.21, .24, .34), (.19, .21, .32), (.16, .18, .26), (.13, .15, .17), (.11, .125, .13)],
    head_pts=[(1.02, 1.39), (1.1, 1.35), (1.19, 1.25), (1.27, 1.13), (1.33, 1.04), (1.36, .99), (1.375, .965)],
    head_sec=[(.095, .06, .09), (.12, .07, .12), (.11, .065, .115), (.09, .055, .1), (.085, .055, .08), (.08, .05, .065), (.05, .03, .04)],
    eye=(1.115, .112, 1.29, .022),
    ears=dict(pts=[(1.06, .09, 1.33), (1.06, .17, 1.335), (1.055, .25, 1.325), (1.05, .3, 1.315)],
              sec=[(.035, .015, .015), (.06, .016, .016), (.055, .012, .012), (.02, .008, .008)], ref=(1, 0, 0)),
    tail_pts=[(-.88, 1.42), (-.93, 1.36), (-.955, 1.15), (-.955, .9), (-.95, .68), (-.945, .56), (-.94, .48)],
    tail_sec=[(.055, .055, .055), (.042, .042, .042), (.03, .03, .03), (.025, .025, .025), (.03, .03, .03), (.045, .045, .045), (.01, .01, .01)],
    tail_bones=6,
    legs=dict(
        F=dict(y=.2, scap=(.55, 1.36), T=(.775, 0.), hoof_z=.075,
               pts=hoof_leg((.58, 1.25), (.74, 1.02), (.7, .9), (.62, .78), (.64, .6), (.66, .43), (.665, .29), (.67, .15), (.69, .1), (.71, .075), _CR, .062,
                            top_dy=-.06, j0_dy=-.03), blend=[.08, .06, .05, .03]),
        H=dict(y=.22, T=(-.605, 0.), hoof_z=.075,
               pts=hoof_leg((-.7, 1.3), (-.62, 1.1), (-.56, .95), (-.48, .8), (-.62, .66), (-.72, .52), (-.71, .33), (-.7, .15), (-.685, .1), (-.67, .075), _CRH, .062,
                            top_dy=-.09, j0_dy=-.06), blend=[.1, .07, .05, .03])),
    extras=[_udder],
)


def ungulate_clips(m, Q, G, idle=None, graze=None, lie=None):
    """Common clip set: walk / trot / run (distance), graze / stand (time), lie (pose); G: {clip: (frames, gait spec)}."""
    clips = []
    nn = len(m.neck_bones)
    def stand(p):
        s = math.sin(2 * math.pi * p); s2 = math.sin(4 * math.pi * p)
        tail = [(0., (idle or {}).get('swish', 25.) * s * (.3 + .7 * i / max(len(m.tail_bones) - 1, 1))) for i in range(len(m.tail_bones))]
        ear = (idle or {}).get('ear', 20.)
        return quad_pose(m, neck=[0.] * nn + [0.], neck_yaw=(idle or {}).get('turn', 14.) * s, head_yaw=0., tail=tail,
                         ears=(0., ear * max(0., s2) ** 3), dz=.003 * math.sin(2 * math.pi * p))
    clips.append(Clip('stand', 'time', (idle or {}).get('frames', 8), stand, rate=(idle or {}).get('rate', .25), note='idle: tail swish, head turn, ear flick'))
    for name in ('walk', 'trot', 'run'):
        if name in G:
            N, g = G[name]; clips.append(quad_gait_clip(m, name, N, g))
    if graze:
        def gz(p):
            s = math.sin(2 * math.pi * p); c = math.cos(2 * math.pi * p)
            legs = {k: dict(toe=lg.T + (np.array([graze.get('step', 0.), 0, 0]) if k == 'LF' else 0.), alpha=0.) for k, lg in m.legs.items()}
            return quad_pose(m, pitch=graze.get('pitch', 3.), legs=legs, target=(graze['x'] + graze.get('xa', .015) * c, graze.get('z', .035) + .008 * max(0., s)),
                             head_pitch=graze.get('head', 70.) + 4 * s, neck_yaw=graze.get('yaw', 10.) * s,
                             tail=[(0., 6 * s) for _ in m.tail_bones], ears=(0., 8 * c), dz=graze.get('dz', 0.), auto=True)
        clips.append(Clip('graze', 'time', graze.get('frames', 12), gz, rate=graze.get('rate', .5), note='muzzle at the ground, slow bite / chew head moves'))
    if lie:
        def ly(k):
            legs = {}
            for key, lg in m.legs.items():
                if key[1] == 'F':
                    legs[key] = dict(toe=lg.T + np.array([lie.get('fx', -.5), lie.get('fy', 0.) * np.sign(lg.T[1]), lie.get('fz', .05)]), alpha=deg(lie.get('fa', 170.)),
                                     delta=deg(lie.get('fd', 150.)))
                else:
                    side = lie.get('hside', (1.6, 1.15))[0 if key == 'LH' else 1]
                    legs[key] = dict(toe=lg.T * np.array([1, side, 1]) + np.array([lie.get('hx', .55), 0, lie.get('hz', .05)]), alpha=deg(lie.get('ha', 60.)),
                                     delta=deg(lie.get('hd', -95.)))
            return quad_pose(m, dz=lie['dz'], pitch=lie.get('pitch', 0.), roll=lie.get('roll', 4.), legs=legs, neck=lie.get('neck', [-10., -5., 5., 20.][:nn + 1]),
                             tail=[(20., 25.)] + [(5., 10.)] * (len(m.tail_bones) - 1), snap=dict(kinds=lie.get('snap', ('trunk',)), z=0., rigid=True))
        clips.append(Clip('lie', 'pose', 1, ly, legs_check=False, note='sternal recumbency (legs folded), resting on z = 0'))
    return clips


@register('cattle')
def make_cattle():
    Q = CATTLE; m = build_quadruped('cattle', Q)
    m.variants = ['black', 'brown_red', 'holstein', 'charolais', 'hereford']
    m.colour = cattle_colour
    hooves = dict(alpha_sw=dict(F=90., H=60.), alpha_off=dict(F=30., H=25.))
    G = dict(walk=(16, gait('walk', 1.45, 1.1, **hooves, lift=dict(F=.11, H=.09), neck=[2, 0, 0, 0], tail_y=(4., 0., 1), nod=(3., .15, 2))),
             trot=(12, gait('trot', 2.1, 2.8, **hooves, lift=dict(F=.15, H=.12), neck=[4, 0, 0, 0], tail_pitch=10.)))
    m.clips = ungulate_clips(m, Q, G, idle=dict(swish=30., turn=12., ear=25.), graze=dict(x=1.02, z=.035, head=20., pitch=5.),
                             lie=dict(dz=-.85, fx=-.5, fz=.1, hx=.75, hz=.06, fd=95., fa=100., ha=30., hd=-100., hside=(1.8, 1.), roll=10., snap=('trunk', 'leg')))
    m.locomotion = ['walk', 'trot']
    return m


def cattle_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'black': '#1b1918', 'brown_red': '#7d4426', 'holstein': '#e3e0d8', 'charolais': '#d9cdb2', 'hereford': '#6e321b'}[variant]
    col = mammal_base(ctx, coat)
    head = kmask(ctx, 'head')
    if variant == 'holstein':
        F1, F2, ID = worley(P * np.array([1., 1.3, 1.]), 2.2, 61)
        n_ = fbm(P, 6., 4, 62)
        blk = smooth((.62 - F1 + .16 * n_) / .04) * (ID < .55)
        blk = np.maximum(blk, (head & (np.abs(P[:, 1]) > .03)).astype(float) * smooth((s - .05) / .1) * smooth((.85 - s) / .1))
        lowleg = kmask(ctx, 'leg') & (P[:, 2] < .5)
        blk[lowleg | kmask(ctx, 'udder')] = 0
        put(col, np.ones(ctx.n, bool), '#141313', blk)
        put(col, kmask(ctx, 'tail') & (s > .8), '#e6e3dc')
    if variant == 'hereford':
        white = head.astype(float)
        white = np.maximum(white, kmask(ctx, 'trunk', 'neck').astype(float) * smooth((np.clip(-N[:, 2], 0, 1) - .45) / .2))
        white = np.maximum(white, (kmask(ctx, 'neck') & (N[:, 2] > .6)).astype(float) * .9)
        white = np.maximum(white, (kmask(ctx, 'leg') & (P[:, 2] < .35)).astype(float))
        white = np.maximum(white, (kmask(ctx, 'tail') & (s > .75)).astype(float))
        white = np.maximum(white, kmask(ctx, 'udder').astype(float))
        put(col, np.ones(ctx.n, bool), '#ddd5c8', np.clip(white + .25 * fbm(P, 12., 2, 3) * white, 0, 1))
        put(col, kmask(ctx, 'ear'), '#6e321b')
    if variant == 'brown_red':
        put(col, kmask(ctx, 'trunk') & (N[:, 2] < -.4), '#a06a45', .5)
        put(col, head & (s > .8), '#b08060', .6)  # light muzzle ring
    if variant == 'black':
        put(col, kmask(ctx, 'trunk', 'neck'), '#2a221d', smooth(fbm(P, 2., 2, 9) * 2) * .5)
    col = finish_fur(ctx, col, 3., .08 if variant not in ('black',) else .15)
    # muzzle / nose pad, udder, switch, hooves
    pink = variant in ('charolais', 'holstein', 'hereford')
    put(col, head, '#8c6e66' if pink else '#262120', smooth((s - .9) / .04) * smooth((N[:, 0] + .2) / .3))
    put(col, kmask(ctx, 'udder'), '#c79a8a' if pink else '#4a3b35', .85)
    if variant != 'holstein' and variant != 'hereford':
        put(col, kmask(ctx, 'tail') & (s > .78), '#151312' if variant != 'charolais' else '#c9b99a', .7)
    col = hoof_colour(ctx, col, '#2a2420' if variant != 'charolais' else '#6d5f52')
    put(col, kmask(ctx, 'ear') & (ctx.N[:, 2] < -.4), '#9a7a6c' if pink else coat, .35)
    col = eye_colour(ctx, col, iris='#2a1a10', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ sheep (0.75 m withers, woolly)
_SR = dict(top=(.07, .09, .09), J0=(.07, .08, .08), m01=(.06, .07, .075), J1=(.035, .04, .045), m12=(.025, .027, .029), J2=(.019, .02, .021),
           mc=(.013, .014, .015), J3=(.015, .016, .016), past=(.013, .014, .013))
_SRH = dict(top=(.09, .11, .11), J0=(.09, .11, .11), m01=(.07, .09, .09), J1=(.04, .05, .055), m12=(.029, .03, .04), J2=(.019, .02, .026),
            mc=(.013, .014, .015), J3=(.015, .016, .016), past=(.013, .014, .013))
SHEEP = dict(
    tile=1024, size_class='small',
    com=(0., .6), lumbar=(-.2, .66), thoracic=(.17, .66),
    trunk=[(-.52, .74, .56, .06, .66, 2.4), (-.48, .8, .47, .17, .64, 2.6), (-.38, .83, .43, .23, .63, 2.6), (-.22, .835, .41, .25, .62, 2.5),
           (0., .835, .4, .26, .61, 2.5), (.18, .84, .41, .25, .62, 2.5), (.32, .83, .44, .22, .64, 2.5), (.42, .79, .49, .17, .65, 2.4),
           (.48, .73, .56, .09, .65, 2.2), (.5, .69, .61, .03, .65, 2.)],
    neck_joints=[(.23, .55), (.42, .72), (.54, .83)],
    neck_pts=[(.22, .6), (.37, .69), (.47, .78), (.53, .84), (.56, .87)],
    neck_sec=[(.14, .14, .16), (.12, .12, .13), (.085, .085, .09), (.062, .062, .066), (.05, .05, .05)],
    head_pts=[(.52, .92), (.56, .925), (.61, .9), (.66, .85), (.7, .8), (.72, .775), (.73, .762)],
    head_sec=[(.04, .03, .04), (.055, .045, .055), (.05, .04, .055), (.04, .035, .045), (.032, .03, .035), (.027, .024, .028), (.014, .012, .014)],
    eye=(.6, .049, .895, .011),
    ears=dict(pts=[(.55, .04, .91), (.55, .09, .905), (.545, .13, .892), (.54, .15, .882)],
              sec=[(.018, .006, .006), (.025, .006, .006), (.021, .005, .005), (.008, .003, .003)], ref=(1, 0, 0)),
    tail_pts=[(-.5, .72), (-.54, .68), (-.56, .6), (-.565, .55)],
    tail_sec=[(.04, .04, .04), (.045, .045, .045), (.04, .04, .04), (.012, .012, .012)], tail_bones=3,
    legs=dict(
        F=dict(y=.1, scap=(.27, .72), T=(.395, 0.), hoof_z=.033,
               pts=hoof_leg((.3, .62), (.38, .52), (.36, .47), (.32, .41), (.33, .32), (.34, .22), (.345, .14), (.35, .07), (.36, .045), (.37, .032), _SR, .022,
                            top_dy=-.03, j0_dy=-.02), blend=[.05, .04, .03, .015]),
        H=dict(y=.11, T=(-.345, 0.), hoof_z=.033,
               pts=hoof_leg((-.38, .68), (-.34, .58), (-.31, .5), (-.27, .44), (-.34, .36), (-.4, .28), (-.395, .17), (-.39, .07), (-.38, .045), (-.37, .032), _SRH, .022,
                            top_dy=-.05, j0_dy=-.03), blend=[.06, .04, .03, .015])),
)


@register('sheep')
def make_sheep():
    Q = SHEEP; m = build_quadruped('sheep', Q)
    m.variants = ['white_face', 'black_face', 'grey_wool', 'brown', 'black']
    m.colour = sheep_colour
    hooves = dict(alpha_sw=dict(F=85., H=60.), alpha_off=dict(F=30., H=25.))
    G = dict(walk=(16, gait('walk', .85, 1.0, **hooves, lift=dict(F=.07, H=.06), neck=[2, 0, 0, 0], nod=(3., .15, 2))),
             run=(12, gait('tgallop', 1.7, 4.2, lift=dict(F=.12, H=.1), neck=[-5, 5, 0, 0], dz=-.02)))
    m.clips = ungulate_clips(m, Q, G, idle=dict(swish=10., turn=15., ear=25.), graze=dict(x=.64, z=.03, head=30., pitch=10., dz=-.05))
    m.clips[2].note = 'transverse gallop'
    m.locomotion = ['walk', 'run']
    return m


def wool(ctx, size=.016, seed=71):
    """Curly wool: cellular bumps (light tops, dark gaps) + fine fibre noise -> multiplicative factor."""
    F1, F2, ID = worley(ctx.P, 1. / size, seed)
    curls = 1 - .22 * smooth(1 - (F2 - F1) / .3) + .06 * (ID - .5) + .08 * fbm(ctx.P, 1. / (size * 4), 2, seed + 2)
    return curls * (1 + .12 * fbm(ctx.P, 1. / size * 3, 2, seed + 1))


def sheep_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    woolc = {'white_face': '#d4cbb8', 'black_face': '#cfc4ad', 'grey_wool': '#9b948a', 'brown': '#6b5340', 'black': '#2a2624'}[variant]
    skin = {'white_face': '#d8cfc2', 'black_face': '#1d1a19', 'grey_wool': '#cfc6b8', 'brown': '#5a4332', 'black': '#1e1b1a'}[variant]
    col = fill(ctx, woolc)
    # dirt: lower body / belly / rear darker and yellowish
    dirt = smooth((.65 - P[:, 2]) / .25) * .35 + .15 * smooth(fbm(P, 3., 3, 5) * 2)
    put(col, kmask(ctx, 'trunk', 'neck', 'leg', 'tail'), '#7d6a52' if variant != 'black' else '#1a1716', dirt)
    # bare parts: head (face), lower legs, ears
    woolly_leg = kmask(ctx, 'leg') & (P[:, 2] > .4)
    bare = kmask(ctx, 'head', 'ear') | (kmask(ctx, 'leg') & ~woolly_leg)
    w = wool(ctx)
    fleece = (kmask(ctx, 'trunk', 'neck', 'tail') | woolly_leg)
    col[fleece] *= w[fleece, None]
    # neck: wool stops before the head (poll tuft)
    put(col, bare, skin)
    put(col, kmask(ctx, 'leg'), skin, smooth((.45 - P[:, 2]) / .05) * (~woolly_leg))
    put(col, kmask(ctx, 'neck'), skin, smooth((s - .8) / .1))
    col = finish_fur(ctx, col, 1., .06)
    head = kmask(ctx, 'head')
    put(col, head, '#2a2220' if variant not in ('black_face', 'black') else '#121010', smooth((s - .9) / .04) * smooth((N[:, 0] + .2) / .3))
    put(col, kmask(ctx, 'ear') & (N[:, 2] < -.3), '#b08a80' if variant in ('white_face', 'grey_wool') else skin, .4)
    col = hoof_colour(ctx, col, '#2e2823' if variant != 'white_face' else '#5a4b40')
    col = eye_colour(ctx, col, iris='#6a5020', pupil_frac=.5)
    return col


# ------------------------------------------------------------------------------------------------ bird paint helper
def bird_regions(ctx):
    """Masks / coordinates shared by the bird colour functions (bind pose: wings spread, body tilted by spec tilt)."""
    m = ctx.model; a, n = m.axis, m.up
    C = m.sk.head[m.sk.index['body']]; L = m.spec['body_len']
    k = ctx.kind; N = ctx.N; P = ctx.P
    r = dict()
    along = (P - C) @ a / (L / 2)  # -1 rear .. +1 front
    nb = N @ n
    body = k == 'body'
    r['along'] = along; r['nb'] = nb
    r['back'] = body & (nb > .15)
    r['belly'] = body & (nb <= .15)
    r['breast'] = r['belly'] & (along > .15)
    r['vent'] = r['belly'] & (along < -.45)
    r['rump'] = r['back'] & (along < -.35)
    r['neck'] = k == 'neck'
    r['nape'] = r['neck'] & (N[:, 0] < 0)
    r['foreneck'] = r['neck'] & (N[:, 0] >= 0)
    hd = k == 'head'
    r['head'] = hd; r['crown'] = hd & (N[:, 2] > .55); r['throat'] = hd & (N[:, 2] < -.35)
    r['wing'] = k == 'wing'; r['sec'] = k == 'sec'; r['prim'] = k == 'prim'; r['tail'] = k == 'tailf'
    up = N[:, 2] > 0
    r['up'] = up
    r['chord'] = (1 - np.cos(ctx.th)) / 2
    r['bill'] = k == 'bill'
    r['legs'] = (k == 'tarsus') | (k == 'toe') | (k == 'web')
    r['thigh'] = k == 'thigh'
    return r


def bird_paint(ctx, c):
    """Base plumage from a region colour dict c (keys: belly, back, breast, head, crown, throat, nape, foreneck, rump, vent, cov, under, sec,
    prim, prim_tip, tail, tail_tip, bill, legs, eye, thigh); missing keys fall back to sensible neighbours."""
    r = bird_regions(ctx)
    def g(k_, d):
        if k_ in c: return c[k_]
        if isinstance(d, str) and not d.startswith('#'): return g(d, 'belly' if d != 'belly' else c['belly'])
        return d
    col = fill(ctx, c['belly'])
    put(col, r['back'], c['back'])
    put(col, r['breast'], g('breast', 'belly'), smooth((r['along'] - .15) / .2))
    put(col, r['rump'], g('rump', 'back'), smooth((-r['along'] - .35) / .2))
    put(col, r['vent'], g('vent', 'belly'), smooth((-r['along'] - .45) / .2))
    put(col, r['neck'], g('foreneck', 'breast')); put(col, r['nape'], g('nape', 'back'))
    put(col, r['head'], g('head', 'nape')); put(col, r['crown'], g('crown', 'head'), .9); put(col, r['throat'], g('throat', 'head'), .9)
    put(col, r['wing'], g('cov', 'back')); put(col, r['wing'] & ~r['up'], g('under', 'belly'))
    put(col, r['sec'], g('sec', 'cov')); put(col, r['sec'] & ~r['up'], g('under_sec', g('under', 'belly')))
    put(col, r['prim'], g('prim', 'sec'))
    q = tag(ctx, 'q', .5)
    put(col, r['prim'], g('prim_tip', 'prim'), smooth((ctx.s - c.get('prim_tip_s', .55)) / .15) * (1 - .6 * q))
    put(col, r['prim'] & ~r['up'], g('under_prim', g('under', 'belly')), c.get('under_prim_amt', .55))
    put(col, r['tail'], g('tail', 'back')); put(col, r['tail'], g('tail_tip', 'tail'), smooth((ctx.s - c.get('tail_tip_s', .78)) / .08))
    put(col, r['tail'] & ~r['up'], g('under_tail', 'tail'), .5)
    put(col, r['thigh'], g('thigh', 'belly'))
    put(col, r['thigh'], g('legs', '#555'), smooth((ctx.s - c.get('thigh_bare', .93)) / .05))
    put(col, r['legs'], g('legs', '#555'))
    put(col, kmask(ctx, 'toe'), g('claws', '#1e1c1c'), smooth((ctx.s - .85) / .08))
    put(col, r['bill'], c['bill'])
    if 'bill_tip' in c: put(col, r['bill'], c['bill_tip'], smooth((ctx.s - c.get('bill_tip_s', .75)) / .1))
    return col, r


def plumage_detail(ctx, col, r, size, amt=.1, blade=True):
    edge, ID = feather_scales(ctx, size)
    plum = kmask(ctx, 'body', 'neck', 'head', 'wing', 'thigh')
    col[plum] *= (1 - amt * edge[plum])[:, None] * (1 + .05 * (ID[plum, None] - .5))
    if blade:
        bd = blade_detail(ctx); bl = kmask(ctx, 'sec', 'prim', 'tailf')
        col[bl] *= bd[bl, None]
    return col


# ------------------------------------------------------------------------------------------------ gull (herring / black-headed gull-like)
GULL = dict(
    tile=512, tilt=8, body_c=(-.01, .175), body_len=.26, body_w=.115, body_d=.112, tail_t=.008, feather_t=.004,
    prof_w=(.3, .62, .9, 1., .95, .72, .3), prof_top=(.3, .55, .8, .9, .88, .7, .32), prof_bot=(.3, .65, .92, 1., 1., .82, .32),
    neck_base=(.32, .42), neck_r=(.042, .026), neck_bend=(-.008, 0, .006),
    head_c=(.165, .3), head_r=.029, head_len=.072, head_pitch=4,
    bill_len=.062, bill_w=.009, bill_d=.0165, bill_droop=4, bill_z=-.12, bill_hook=.005, bill_prof=((1., .5, .5), (.7, .42, .4), (.55, .38, .45), (.15, .15, .12)),
    eye_r=.0055, eye_fwd=.1, eye_out=.78, eye_up=.28,
    tail_base=(.42, .2), tail_droop=6, tail_len=.17, tail_w0=.05, tail_w1=.1, tail_n=6,
    shoulder=(.05, .035, .215), hum=.095, fore=.13, hand=.105, semispan=.7, covert_chord=(.11, .1, .075, .05), wing_t=.016,
    sec_n=6, sec_len=.12, sec_w=.045, prim_n=7, prim_w=.05, tip_back=.13, p10_short=.03, tip_round=.1, tip_inset=.03,
    fold=dict(hum=(-.55, .1, -.8), fore=(.97, -.05, .2), fore_n=(0, 1, -.05), hand=(-1, -.05, .06), hand_n=(0, 1, .35), sec=(-1, 0, -.02), sec_n=(0, 1, .45),
              prim=(-1, -.05, .06), prim_n=(0, 1, .45)),
    hip=(-.02, .03, .16), foot_y=.035, foot_x=.0, femur=.06, tibia=.08, tarsus=.065, tarsus_angle=10, toe=.055, toe_r=.004, leg_r=.0045, thigh_r=.02,
    web=True, hind_toe=False, toe_angles=(-28, 0, 28),
    walk_stride=.3, walk_speed=.55, walk_lift=.03, head_bob=False, walk_roll=6.,
    flap_hz=3., flap_up=48., flap_down=-38., up_elbow=30., up_wrist=40., glide_elev=4., glide_elbow=10., glide_wrist=14., glide_sweep=4.,
    waterline=.152, swim_bob=.006, swim_rate=.6, swim_foot_up=.2, paddle=.03,
)


@register('gull')
def make_gull():
    m = build_bird('gull', GULL)
    m.variants = ['herring', 'black_headed', 'juvenile']
    m.clips = bird_clips(m, GULL, dict(stand=1, walk=12, flap=16, glide=2, swim=8))
    m.locomotion = ['walk', 'flap', 'glide', 'swim']
    m.colour = gull_colour
    return m


def gull_colour(ctx, variant):
    if variant == 'herring':
        c = dict(belly='#e6e7e6', back='#a7afb8', cov='#a9b1ba', sec='#a9b1ba', prim='#1b1b1d', prim_tip='#1b1b1d', under='#e9eaea', under_prim='#6a6c70',
                 head='#e8e9e8', tail='#e8e9e8', bill='#d9b52c', legs='#d7a69e', rump='#e6e7e6')
    elif variant == 'black_headed':
        c = dict(belly='#e9e9e8', back='#bcc3cb', cov='#bec5cd', sec='#bec5cd', prim='#e0e2e4', prim_tip='#1c1c1e', under='#e9eaea', under_prim='#8a8c90',
                 head='#3d2b24', nape='#e9e9e8', tail='#ebebea', bill='#8c1f1a', legs='#a2302a', rump='#e9e9e8', prim_tip_s=.72)
    else:
        c = dict(belly='#a99c8c', back='#7d6f60', cov='#86786a', sec='#5e5246', prim='#2c2621', under='#a09486', head='#b5aa9c', tail='#6e6255',
                 tail_tip='#2e2823', bill='#2b2624', legs='#c9a9a0', rump='#c4bab0')
    col, r = bird_paint(ctx, c)
    P = ctx.P; idx = tag(ctx, 'idx', 0.); q = tag(ctx, 'q', .5)
    if variant != 'juvenile':
        # white "mirrors" near the tips of the outer primaries, white trailing edge on the secondaries, white leading edge (black-headed)
        put(col, r['prim'] & r['up'] & (idx < 2), '#f0f0ee', smooth(1 - np.abs(ctx.s - .9) / .05))
        put(col, r['prim'], '#efefed', smooth((ctx.s - .96) / .03) * .8)
        put(col, r['sec'], '#eeeeec', smooth((ctx.s - .8) / .1))
        if variant == 'black_headed':
            put(col, r['prim'] & r['up'], '#f2f2f0', smooth((.5 - np.cos(ctx.th) * tag(ctx, 'side', 1.) * 0 - .5) * 0 + .0) * 0)
            hood = r['head'] & (ctx.s > .25)
            put(col, r['head'], '#e9e9e8', smooth((.3 - ctx.s) / .1))
            put(col, r['bill'], '#5a1512', smooth((ctx.s - .8) / .1))
        else:
            put(col, r['bill'], '#c0392b', (ctx.N[:, 2] < -.2) * smooth(1 - np.abs(ctx.s - .78) / .08))  # red gonys spot
            # winter head streaks
            put(col, r['head'] | r['nape'], '#9a958e', np.clip(streak(P, ctx.T, 400., .1, 3) * .6, 0, 1) * .4)
    else:
        mott = worley(P, 90., 31)
        put(col, r['back'] | r['wing'] | r['sec'] | r['belly'], '#4e4338', smooth((mott[2] - .55) / .2) * .5)
    col = plumage_detail(ctx, col, r, .013, .08)
    col = eye_colour(ctx, col, iris='#d9c860' if variant == 'herring' else '#2a1c14', pupil_frac=.45)
    return col


# ------------------------------------------------------------------------------------------------ sparrow / starling (small flocking passerine)
SPARROW = dict(
    tile=512, tilt=24, body_c=(.0, .042), body_len=.078, body_w=.042, body_d=.044, tail_t=.003, feather_t=.0012,
    neck_base=(.3, .4), neck_r=(.015, .0105), neck_bend=(-.002, 0, .001),
    head_c=(.047, .085), head_r=.0125, head_len=.028, head_pitch=2,
    bill_len=.012, bill_w=.0048, bill_d=.0062, bill_droop=6, bill_z=-.12,
    eye_r=.0028, eye_fwd=.12, eye_out=.76, eye_up=.22,
    tail_base=(.42, .2), tail_droop=12, tail_len=.06, tail_w0=.016, tail_w1=.034, tail_n=6, tail_fork=.06,
    shoulder=(.014, .015, .062), hum=.021, fore=.028, hand=.02, semispan=.125, covert_chord=(.03, .028, .022, .016), wing_t=.006,
    sec_n=5, sec_len=.034, sec_w=.013, prim_n=6, prim_w=.013, tip_back=.022, p10_short=.25, tip_round=.35, tip_bulge=.006, tip_inset=.008,
    fold=dict(hum=(-.55, .1, -.8), fore=(.97, -.05, .2), fore_n=(0, 1, -.05), hand=(-1, -.07, .1), hand_n=(0, 1, .35), sec=(-1, 0, -.04), sec_n=(0, 1, .45),
              prim=(-1, -.06, .12), prim_n=(0, 1, .4)),
    hip=(-.004, .009, .033), foot_y=.01, foot_x=.0, femur=.018, tibia=.024, tarsus=.019, tarsus_angle=18, toe=.016, toe_r=.0016, leg_r=.0016, thigh_r=.006,
    hop_stride=.07, hop_speed=.35, hop_h=.018,
    flap_hz=14., flap_up=70., flap_down=-55., up_elbow=45., up_wrist=60., up_spread=.4,
    peck_x=.035, peck_rate=2., peck_body=30., peck_head=60.,
)


@register('sparrow')
def make_sparrow():
    m = build_bird('sparrow', SPARROW)
    m.variants = ['house_sparrow_male', 'sparrow_female', 'starling']
    clips = bird_clips(m, SPARROW, dict(stand=1, hop=8, peck=8, flap=12))
    tilt = SPARROW['tilt']

    def bound(k):  # flap-bounding flight: wings folded against the body between bursts
        return bird_pose(m, body_pitch=tilt, wings='fold', legs='tuck', tail_pitch=-tilt * .6, tail_spread=0.)
    clips.insert(4, Clip('glide', 'pose', 1, bound, legs_check=False, note='bounding-flight pose (wings folded) between flap bursts'))
    m.clips = clips
    m.locomotion = ['hop', 'flap', 'glide']
    m.colour = sparrow_colour
    return m


def sparrow_colour(ctx, variant):
    if variant == 'starling':
        c = dict(belly='#1d1d1f', back='#1a1b1d', head='#16181a', cov='#24221f', sec='#2a2723', prim='#232120', tail='#22201e', under='#3a3632',
                 bill='#c9a42a', legs='#a77068')
    elif variant == 'sparrow_female':
        c = dict(belly='#b7ab98', back='#8a6c4c', head='#8f826f', crown='#7c6a55', throat='#bdb3a2', cov='#86684a', sec='#6a4f37', prim='#4d3c2e',
                 tail='#5e4a39', under='#bdb2a1', bill='#9d8d72', legs='#b79a84')
    else:
        c = dict(belly='#aaa59d', back='#8b6544', head='#8a8a86', crown='#7f7f7d', nape='#7a4d2e', throat='#1d1a18', foreneck='#2a2522', cov='#8a5f3b',
                 sec='#6a4a30', prim='#4b3828', tail='#5a4634', under='#b9b2a7', bill='#2a2522', legs='#b39684', breast='#a39f98')
    col, r = bird_paint(ctx, c)
    P = ctx.P
    if variant == 'starling':
        sheen = .5 + .5 * np.sin(ctx.th * 3 + 30 * fbm(P, 60., 2, 4))
        irid = mix(lc('#13241a'), lc('#2a1a33'), sheen)
        put(col, r['back'] | r['head'] | r['neck'] | r['belly'], irid, .6)
        F1, F2, ID = worley(P, 260., 12)
        put(col, (r['back'] | r['belly'] | r['neck']) & (F1 < .18), '#cfc6b3', .7)  # pale spots
    else:
        # dark streaks on the mantle and wing coverts, white wing bar, eye stripe / supercilium
        st = streak(P, ctx.T, 350., .15, 8)
        put(col, r['back'] | r['wing'] | r['sec'], '#2a1e15', smooth((st - .15) / .2) * .7)
        put(col, r['wing'] & r['up'] & (r['chord'] > .55) & (ctx.s > .2) & (ctx.s < .6), '#ddd6c8', .8)
        hc = ctx.model.markers['head_c'][1]
        dz = P[:, 2] - hc[2]
        if variant == 'sparrow_female':
            put(col, r['head'] & (np.abs(dz - .005) < .0025) & (P[:, 0] < hc[0]), '#cdbf9e', .8)  # buff supercilium
        else:
            put(col, r['head'] & (np.abs(dz) < .0035) & (P[:, 0] > hc[0] - .004), '#2a2420', .6)  # eye stripe
            put(col, r['head'] & (P[:, 0] < hc[0] - .002) & (np.abs(dz - .002) < .005) & (np.abs(P[:, 1]) > .008), '#7a4a2a', .8)  # chestnut behind eye
            put(col, r['head'] & (dz < -.004) & (P[:, 0] > hc[0] - .006) & (np.abs(P[:, 1]) > .007), '#c9c4bb', .7)  # pale cheek
    col = plumage_detail(ctx, col, r, .005, .1)
    col = eye_colour(ctx, col, iris='#241810', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ crow (carrion / hooded crow)
CROW = dict(
    tile=512, tilt=16, body_c=(-.005, .13), body_len=.2, body_w=.098, body_d=.1, tail_t=.007, feather_t=.0035,
    neck_base=(.32, .42), neck_r=(.038, .025), neck_bend=(-.006, 0, .004),
    head_c=(.125, .225), head_r=.028, head_len=.068, head_pitch=4,
    bill_len=.056, bill_w=.012, bill_d=.02, bill_droop=6, bill_z=-.02, bill_hook=.005, bill_prof=((1., .55, .5), (.75, .45, .42), (.5, .32, .3), (.12, .1, .1)),
    eye_r=.0048, eye_fwd=.12, eye_out=.78, eye_up=.22,
    tail_base=(.42, .2), tail_droop=14, tail_len=.19, tail_w0=.04, tail_w1=.085, tail_n=6, tail_round=.08,
    shoulder=(.045, .032, .17), hum=.07, fore=.09, hand=.07, semispan=.475, covert_chord=(.09, .08, .065, .045), wing_t=.014,
    sec_n=6, sec_len=.115, sec_w=.04, prim_n=7, prim_w=.04, tip_back=.06, p10_short=.18, tip_round=.3, tip_bulge=.02, emarg=.4, emarg_n=4,
    fold=dict(hum=(-.55, .1, -.8), fore=(.97, -.05, .2), fore_n=(0, 1, -.05), hand=(-1, -.06, .1), hand_n=(0, 1, .35), sec=(-1, 0, -.04), sec_n=(0, 1, .45),
              prim=(-1, -.05, .1), prim_n=(0, 1, .4)),
    hip=(-.012, .028, .115), foot_y=.028, foot_x=.0, femur=.055, tibia=.07, tarsus=.06, tarsus_angle=12, toe=.05, toe_r=.0042, leg_r=.0045, thigh_r=.02,
    walk_stride=.26, walk_speed=.6, walk_lift=.03, head_bob=False, walk_head_amp=.008,
    flap_hz=4., flap_up=55., flap_down=-45., glide_elev=5., glide_spread=1.25,
    peck_x=.1, peck_rate=1., peck_body=30., peck_head=60.,
)


@register('crow')
def make_crow():
    m = build_bird('crow', CROW)
    m.variants = ['carrion_black', 'hooded', 'jackdaw']
    m.clips = bird_clips(m, CROW, dict(stand=1, walk=12, peck=8, flap=16, glide=2))
    m.locomotion = ['walk', 'flap', 'glide']
    m.colour = crow_colour
    return m


def crow_colour(ctx, variant):
    blk = '#121214'
    c = dict(belly=blk, back=blk, head=blk, cov='#151518', sec='#141417', prim='#121214', tail='#131316', under='#1c1c1f', bill='#0f0f10', legs='#151515',
             claws='#0b0b0b')
    if variant == 'hooded':
        c.update(belly='#8e8d8a', back='#8a8986', rump='#9a9996', vent='#8e8d8a', breast='#8e8d8a')
    if variant == 'jackdaw':
        c.update(nape='#6d6e70', belly='#2a2a2d', back='#232326', cov='#232326', breast='#2a2a2d')
    col, r = bird_paint(ctx, c)
    if variant == 'hooded':
        put(col, r['foreneck'], blk, smooth((ctx.s - .3) / .2))  # black bib
        put(col, r['belly'], blk, smooth((r['along'] - .7) / .1))
    if variant == 'jackdaw':
        put(col, r['head'] & (ctx.P[:, 0] < ctx.model.markers['head_c'][1][0]), '#6d6e70', .9)
    sheen = .5 + .5 * np.sin(ctx.th * 2 + 20 * fbm(ctx.P, 30., 2, 4))
    gl = kmask(ctx, 'body', 'wing', 'sec', 'prim', 'tailf', 'neck', 'head')
    put(col, gl & (np.sum(col, 1) < .05), mix(lc('#16182a'), lc('#1d1428'), sheen), .45)  # blue-purple gloss baked as tint
    col = plumage_detail(ctx, col, r, .012, .12)
    col = eye_colour(ctx, col, iris='#141010' if variant != 'jackdaw' else '#cfd2d6', pupil_frac=.6)
    return col


# ------------------------------------------------------------------------------------------------ duck (mallard)
DUCK = dict(
    tile=512, tilt=4, body_c=(.0, .15), body_len=.33, body_w=.17, body_d=.135, tail_t=.008, feather_t=.0035,
    prof_w=(.25, .6, .9, 1., .97, .8, .35), prof_top=(.3, .55, .78, .85, .82, .7, .35), prof_bot=(.25, .6, .9, 1., 1.02, .9, .4), belly_sag=-.05,
    neck_base=(.32, .38), neck_r=(.042, .026), neck_bend=(-.004, 0, .004),
    head_c=(.17, .29), head_r=.03, head_len=.075, head_pitch=0, head_prof=((.5, .5, .45), (.9, 1., .85), (.82, .85, .75), (.4, .35, .35)),
    bill_len=.058, bill_w=.024, bill_d=.0115, bill_droop=4, bill_z=-.28, bill_root=.33,
    bill_prof=((.55, .9, .7), (.95, .62, .45), (1., .5, .38), (.85, .35, .3)),
    eye_r=.0048, eye_fwd=.12, eye_out=.8, eye_up=.25,
    tail_base=(.44, .22), tail_droop=-6, tail_len=.1, tail_w0=.06, tail_w1=.07, tail_n=6, tail_round=.2,
    shoulder=(.06, .045, .19), hum=.07, fore=.085, hand=.075, semispan=.45, covert_chord=(.1, .09, .07, .045), wing_t=.016,
    sec_n=6, sec_len=.1, sec_w=.035, prim_n=7, prim_w=.035, tip_back=.08, p10_short=.05, tip_round=.12,
    fold=dict(hum=(-.5, .4, -.7), fore=(.92, .05, .3), fore_n=(0, 1, -.05), hand=(-1, -.04, .12), hand_n=(0, 1, .3), sec=(-1, 0, .02), sec_n=(0, 1, .45),
              prim=(-1, -.05, .14), prim_n=(0, 1, .35)),
    hip=(-.05, .045, .12), foot_y=.05, foot_x=.0, femur=.05, tibia=.07, tarsus=.045, tarsus_angle=8, toe=.055, toe_r=.004, leg_r=.0055, thigh_r=.02,
    web=True, hind_toe=False, toe_angles=(-28, 0, 28), tuck_back=.3,
    walk_stride=.2, walk_speed=.45, walk_lift=.025, head_bob=False, walk_roll=12., walk_yaw=6., walk_duty=.6,
    flap_hz=6., flap_up=58., flap_down=-45., glide_elev=5.,
    waterline=.155, swim_bob=.004, swim_kind='distance', swim_stride=.26, swim_speed=.55, swim_foot_up=.1, paddle=.045, dabble_rate=.5,
)


@register('duck')
def make_duck():
    m = build_bird('duck', DUCK)
    m.variants = ['mallard_drake', 'mallard_hen', 'domestic_white']
    m.clips = bird_clips(m, DUCK, dict(stand=1, walk=8, swim=8, dabble=8, flap=16))
    for c in m.clips:
        if c.name == 'walk': c.note = 'waddle'
        if c.name == 'swim': c.note = 'paddling; origin = waterline (body ~40% submerged)'
    m.locomotion = ['walk', 'swim', 'flap']
    m.colour = duck_colour
    return m


def duck_colour(ctx, variant):
    if variant == 'mallard_drake':
        c = dict(belly='#a9a9a5', back='#7d7468', head='#173a26', crown='#14301f', throat='#173a26', foreneck='#173a26', nape='#173a26', breast='#5c3324',
                 rump='#141414', vent='#171615', cov='#6f6b65', sec='#4b4a48', prim='#5c5650', under='#cfccc6', tail='#d8d6d0', bill='#c9b23c', legs='#d9822b')
    elif variant == 'mallard_hen':
        c = dict(belly='#8f7454', back='#6a5137', head='#8a7356', crown='#4a3826', throat='#b19c80', breast='#8a6e4e', cov='#6f5a44', sec='#5a4a3a',
                 prim='#5b4b3c', under='#cfc6b9', tail='#7d6a55', bill='#b8742e', legs='#d0782c')
    else:
        c = dict(belly='#dedcd6', back='#d9d7d1', head='#e0ded8', cov='#dcdad4', sec='#d6d4ce', prim='#d4d2cc', tail='#dddbd5', under='#e2e0da',
                 bill='#d9902c', legs='#d9802a')
    col, r = bird_paint(ctx, c)
    P = ctx.P; f = tag(ctx, 'f', .5)
    if variant != 'domestic_white':
        # blue speculum with white borders on the secondaries
        put(col, r['sec'] & r['up'] & (f > .25), '#1f2f7a', smooth((ctx.s - .35) / .05) * smooth((.82 - ctx.s) / .05))
        put(col, r['sec'] & r['up'] & (f > .25), '#e8e6e0', smooth(1 - np.abs(ctx.s - .9) / .05))
        put(col, r['wing'] & r['up'] & (r['chord'] > .8) & (ctx.s > .25) & (ctx.s < .6), '#e8e6e0', .8)
    if variant == 'mallard_drake':
        put(col, r['neck'], '#e9e7e2', smooth(1 - np.abs(ctx.s - .32) / .06))  # white collar
        put(col, r['neck'], '#5c3324', smooth((.25 - ctx.s) / .06))
        sheen = .5 + .5 * np.sin(ctx.th * 2)
        put(col, r['head'] | (r['neck'] & (ctx.s > .38)), mix(lc('#0f3a22'), lc('#1d2d4a'), sheen), .4)
        vermic = .5 + .5 * np.sin(P[:, 2] * 1400 + 4 * fbm(P, 80, 2, 3))
        put(col, r['belly'] & ~r['breast'] & ~r['vent'], '#7a7874', vermic * .35)
        put(col, r['tail'], '#151515', smooth((.4 - ctx.s) / .1))  # black curl / rump
        put(col, r['back'] & (r['along'] > -.35), '#6a6155', .4)
    if variant == 'mallard_hen':
        F1, F2, ID = worley(P, 120., 33)
        put(col, r['belly'] | r['back'] | r['breast'] | r['neck'], '#3a2a1c', smooth((.35 - F1) / .15) * (ID > .3) * .7)
        hc = ctx.model.markers['head_c'][1]
        put(col, r['head'] & (np.abs(P[:, 2] - hc[2] - .002) < .003) & (P[:, 0] > hc[0] - .03), '#3a2a1c', .7)  # eye stripe
        put(col, r['bill'] & (ctx.N[:, 2] > .3), '#3a2b20', smooth((ctx.s - .2) / .2) * smooth((.85 - ctx.s) / .1) * .7)
    put(col, r['bill'], '#1d1a17', smooth((ctx.s - .94) / .03))  # nail
    col = plumage_detail(ctx, col, r, .014, .08)
    col = eye_colour(ctx, col, iris='#2a1a10', pupil_frac=.6)
    return col


# ------------------------------------------------------------------------------------------------ raptor (buzzard / kite / vulture-like)
RAPTOR = dict(
    tile=512, tilt=38, body_c=(.0, .17), body_len=.22, body_w=.12, body_d=.12, tail_t=.008, feather_t=.004,
    prof_w=(.3, .62, .9, 1., .95, .75, .3), prof_top=(.3, .55, .8, .9, .9, .75, .32), prof_bot=(.3, .62, .92, 1.02, 1.04, .86, .32),
    neck_base=(.36, .35), neck_r=(.045, .032), neck_bend=(-.004, 0, .002),
    head_c=(.105, .31), head_r=.032, head_len=.066, head_pitch=6,
    bill_len=.034, bill_w=.012, bill_d=.02, bill_droop=10, bill_z=-.05, bill_hook=.016, bill_prof=((1., .6, .45), (.8, .55, .3), (.5, .4, .25), (.15, .12, .12)),
    eye_r=.0065, eye_fwd=.14, eye_out=.74, eye_up=.3,
    tail_base=(.42, .2), tail_droop=30, tail_len=.21, tail_w0=.06, tail_w1=.11, tail_n=7, tail_round=.06,
    shoulder=(.05, .04, .23), hum=.1, fore=.13, hand=.085, semispan=.625, covert_chord=(.13, .12, .1, .07), wing_t=.02,
    sec_n=6, sec_len=.16, sec_w=.055, prim_n=7, prim_w=.05, tip_back=.035, p10_short=.25, tip_round=.45, tip_bulge=.03, tip_inset=.04, emarg=.5, emarg_n=5,
    fold=dict(hum=(-.4, .35, -.85), fore=(.92, .0, .38), fore_n=(0, 1, -.05), hand=(-1, -.04, .05), hand_n=(0, 1, .3), sec=(-1, 0, -.05), sec_n=(0, 1, .1),
              prim=(-1, -.04, .05), prim_n=(0, 1, .35)),
    hip=(-.02, .035, .13), foot_y=.035, foot_x=.0, femur=.06, tibia=.08, tarsus=.07, tarsus_angle=6, toe=.045, toe_r=.0055, leg_r=.0065, thigh_r=.03,
    toe_angles=(-30, 0, 30), hind_toe_len=.7,
    flap_hz=2.5, flap_up=50., flap_down=-45., up_elbow=35., up_wrist=40., flight_pitch=-4., glide_elev=10., glide_spread=1.7, glide_sweep=-4., glide_tail=20.,
)


@register('raptor')
def make_raptor():
    m = build_bird('raptor', RAPTOR)
    m.variants = ['buzzard', 'dark_kite', 'vulture_dark']
    m.clips = bird_clips(m, RAPTOR, dict(stand=1, flap=16, glide=2))
    for c in m.clips:
        if c.name == 'glide': c.note = 'frame 0 soaring (fingered primaries, dihedral), frame 1 landing flare'
    m.locomotion = ['flap', 'glide']
    m.colour = raptor_colour
    return m


def raptor_colour(ctx, variant):
    if variant == 'buzzard':
        c = dict(belly='#cdbfa9', back='#5e4430', head='#7a5c40', throat='#c2b29a', breast='#8a6a4c', cov='#5c4330', sec='#4e3a2a', prim='#2a211b',
                 under='#d6cab7', under_sec='#bfb3a2', under_prim='#cfc4b4', tail='#8a7058', bill='#2a2522', legs='#d8c24a', thigh='#7a5c40')
    elif variant == 'dark_kite':
        c = dict(belly='#5a3f2c', back='#4a3626', head='#8f8170', cov='#5c4532', sec='#3e2e22', prim='#1f1916', under='#5e4632', under_prim='#6e604f',
                 tail='#6b4c33', bill='#2a2522', bill_tip='#2a2522', legs='#d1b83c', thigh='#5a3f2c')
    else:
        c = dict(belly='#2e2620', back='#29221d', head='#9a8e84', crown='#a69a8e', nape='#d6cfc4', cov='#30271f', sec='#241d18', prim='#1a1613',
                 under='#2c241e', tail='#221c18', bill='#c9c0b0', bill_tip='#2a2522', legs='#8f8c88', thigh='#2e2620', foreneck='#cfc6b8')
    col, r = bird_paint(ctx, c)
    P = ctx.P
    if variant == 'buzzard':
        st = streak(P, ctx.T, 300., .2, 5)
        put(col, r['belly'] | r['foreneck'], '#5e4430', smooth((st - .1) / .25) * .6)
        put(col, r['belly'], '#cfc1ab', smooth(1 - np.abs(r['along'] + .05) / .15) * .6)  # pale U band
        put(col, r['wing'] & ~r['up'], '#3a2a1e', smooth(1 - np.abs(r['chord'] - .15) / .12) * smooth((ctx.s - .55) / .2) * .8)  # carpal patch
    bars = (np.sin(ctx.s * 50) > .55)
    put(col, r['tail'] & bars, '#3a2a1e', .55)
    put(col, (r['sec'] | r['prim']) & bars & (variant != 'vulture_dark'), '#2a1f17', .3)
    put(col, r['bill'], c.get('bill_tip', '#1c1a18'), smooth((ctx.s - .55) / .15))
    put(col, r['bill'], '#d8c24a' if variant != 'vulture_dark' else '#8e8a86', smooth((.18 - ctx.s) / .06) * smooth((ctx.N[:, 2] - .1) / .3))  # cere
    col = plumage_detail(ctx, col, r, .015, .1)
    col = eye_colour(ctx, col, iris='#6a3d1c', pupil_frac=.6)
    return col


# ------------------------------------------------------------------------------------------------ spec scaling + extras (mane, horns, antlers, beard)
def scale_spec(Q, sx, sz, sy=None, **over):
    """Scale a quadruped spec (x by sx, heights by sz, widths by sy) -> new spec; keyword overrides replace entries."""
    sy = sx if sy is None else sy; sr = (sy + sz) / 2
    def xz(p): return (p[0] * sx, p[1] * sz) + tuple(v * sy for v in p[2:])
    q = dict(Q)
    q['com'] = xz(Q['com']); q['lumbar'] = xz(Q['lumbar']); q['thoracic'] = xz(Q['thoracic'])
    q['trunk'] = [(r[0] * sx, r[1] * sz, r[2] * sz, r[3] * sy, r[4] * sz, r[5]) for r in Q['trunk']]
    for k in ('neck_joints', 'neck_pts', 'head_pts', 'tail_pts'):
        if k in Q: q[k] = [xz(p) for p in Q[k]]
    for k in ('neck_sec', 'head_sec', 'tail_sec'):
        if k in Q: q[k] = [(s_[0] * sy, s_[1] * sr, s_[2] * sr) + tuple(s_[3:]) for s_ in Q[k]]
    q['eye'] = (Q['eye'][0] * sx, Q['eye'][1] * sy, Q['eye'][2] * sz, Q['eye'][3] * sr)
    if Q.get('ears'):
        e = dict(Q['ears']); e['pts'] = [(p[0] * sx, p[1] * sy, p[2] * sz) for p in Q['ears']['pts']]
        e['sec'] = [(s_[0] * sr, s_[1] * sr, s_[2] * sr) + tuple(s_[3:]) for s_ in Q['ears']['sec']]; q['ears'] = e
    legs = {}
    for fh, L in Q['legs'].items():
        L2 = dict(L); L2['y'] = L['y'] * sy; L2['T'] = (L['T'][0] * sx, 0.)
        if 'scap' in L: L2['scap'] = (L['scap'][0] * sx, L['scap'][1] * sz)
        L2['pts'] = [(nm, xz(p), (r[0] * sy, r[1] * sx, r[2] * sx) + tuple(r[3:])) for nm, p, r in L['pts']]
        if 'hoof_z' in L: L2['hoof_z'] = L['hoof_z'] * sz
        L2['blend'] = [b * sz for b in L.get('blend', [.03, .025, .02, .012])]
        if L.get('paw'):
            pw = L['paw']; L2['paw'] = dict(pts=[(x * sx, z * sz) for x, z in pw['pts']], sec=[(s_[0] * sy, s_[1] * sz, s_[2] * sz) for s_ in pw['sec']])
        legs[fh] = L2
    q['legs'] = legs
    q['_scale'] = (sx, sz, sy)
    q.update(over)
    return q


def neck_chain(m):
    Q = m.spec; nj = [_xz(p) for p in Q['neck_joints']]; npts = [_xz(p) for p in Q['neck_pts']]
    nlen = sum(np.linalg.norm(nj[i + 1] - nj[i]) for i in range(len(nj) - 1))
    chain = [npts[0] - (npts[1] - npts[0]) * .3] + nj + [nj[-1] + (nj[-1] - nj[-2]) * .5]
    return dict(chain=chain, bones=['chest'] + m.neck_bones + ['head'], blend=nlen * Q.get('neck_blend', .14))


def mane_extra(height=.06, width=.03, upright=False, s0=.12, s1=1.):
    """Mane along the neck crest: follows the neck loft's crest line (centre + up * crest radius) from s0 to s1."""
    def fn(m):
        nk = next(p for p in m.parts if p.name == 'neck')
        ss = np.linspace(s0, s1, 6)
        c = nk.curve.pos(ss); t, side, up = nk.frames(ss); sec = nk.section(ss)
        pts = c + up * (sec[:, 1:2] * .8)
        taper = np.sin(np.linspace(.25, 1., 6) * math.pi / 2) * np.array([1, 1, 1, 1, .9, .5])
        secs = [(width * (.6 + .4 * k), height * k, height * .4 * k + .01) for k in taper]
        pts = pts + up * np.array([[h] for h in [x_[1] * .5 for x_ in secs]])
        m.add(Part('mane', 'mane', pts, secs, rings=14, around=8, skin=neck_chain(m), ref=(0, 1, 0), tex=1., tags=dict(upright=float(upright))))
    return fn


def horn_extra(base, pts_rel, r0, r1, name='horn', rings=10, around=8, ref=(1, 0, 0), bone='head'):
    """Paired horns: base (x, y, z) on the head (left side), pts_rel offsets from the base (left side), mirrored to the right."""
    def fn(m):
        for side, sg in (('L', 1), ('R', -1)):
            b = np.array([base[0], sg * base[1], base[2]])
            pts = [b] + [b + np.array([p[0], sg * p[1], p[2]]) for p in pts_rel]
            n = len(pts); sec = [(r0 + (r1 - r0) * i / (n - 1),) * 3 for i in range(n)]
            m.add(Part(f'{name}_{side}', 'horn', pts, sec, rings=rings, around=around, skin=bone, ref=ref, tex=.8))
    return fn


def antler_extra(base, beam, tines, r0, r1, rt=None):
    """Antlers: main beam (offsets from the base, left side) + tines [(beam point index, (dx, dy, dz) tip offset, length scale)]."""
    def fn(m):
        for side, sg in (('L', 1), ('R', -1)):
            b = np.array([base[0], sg * base[1], base[2]])
            bp = [b] + [b + np.array([p[0], sg * p[1], p[2]]) for p in beam]
            n = len(bp); sec = [(r0 + (r1 - r0) * i / (n - 1),) * 3 for i in range(n)]
            m.add(Part(f'antler_{side}', 'antler', bp, sec, rings=12, around=7, skin='head', ref=(1, 0, 0), tex=.7))
            for ti, (i, off) in enumerate(tines):
                p0 = bp[i]; tip = p0 + np.array([off[0], sg * off[1], off[2]])
                rr = (rt or r1) * 1.0
                m.add(Part(f'tine_{side}{ti}', 'antler', [p0 - (tip - p0) * .08, (p0 + tip) / 2, tip], [(rr,) * 3, (rr * .75,) * 3, (rr * .25,) * 3], rings=5, around=6,
                           skin='head', ref=(1, 0, 0), tex=.5))
    return fn


def beard_extra(pts, sec):
    def fn(m):
        m.add(Part('beard', 'beard', [_xz(p) for p in pts], sec, rings=6, around=8, skin='head', ref=(0, 1, 0), tex=.6))
    return fn


def hump_extra(pts, sec, bone='chest', name='hump', kind='hump'):
    def fn(m):
        m.add(Part(name, kind, [_xz(p) for p in pts], sec, rings=12, around=16, vertical=True, skin=bone, tex=.9))
    return fn


# ------------------------------------------------------------------------------------------------ horse (1.6 m withers)
_HF = dict(top=(.09, .11, .11), J0=(.09, .1, .11), m01=(.09, .1, .12), J1=(.07, .08, .1), m12=(.065, .075, .07), J2=(.05, .052, .05),
           mc=(.034, .036, .036), J3=(.043, .046, .046), past=(.035, .037, .035))
_HH = dict(top=(.12, .15, .15), J0=(.12, .16, .16), m01=(.11, .15, .15), J1=(.09, .1, .11), m12=(.07, .07, .1), J2=(.045, .046, .07),
           mc=(.034, .036, .04), J3=(.043, .046, .046), past=(.035, .037, .035))
HORSE = dict(
    tile=1024, size_class='large',
    com=(0., 1.2), lumbar=(-.35, 1.38), thoracic=(.3, 1.38),
    trunk=[(-.86, 1.48, 1.22, .06, 1.36, 2.3), (-.82, 1.57, 1.04, .16, 1.32, 2.4), (-.7, 1.605, .94, .23, 1.27, 2.5), (-.52, 1.61, .9, .26, 1.24, 2.5),
           (-.32, 1.565, .88, .285, 1.2, 2.4), (-.1, 1.545, .86, .305, 1.17, 2.4), (.12, 1.555, .86, .305, 1.18, 2.4), (.32, 1.6, .875, .275, 1.2, 2.4),
           (.47, 1.625, .9, .225, 1.24, 2.4), (.6, 1.52, .95, .185, 1.24, 2.3), (.72, 1.37, 1.02, .14, 1.2, 2.2), (.78, 1.25, 1.08, .07, 1.17, 2.1)],
    trunk_rings=34, trunk_around=30,
    neck_joints=[(.5, 1.25), (.78, 1.55), (1.0, 1.82)],
    neck_pts=[(.45, 1.22), (.66, 1.42), (.83, 1.63), (.95, 1.78), (1.02, 1.86)],
    neck_sec=[(.19, .28, .34), (.165, .23, .26), (.135, .17, .18), (.105, .12, .12), (.088, .1, .095)],
    head_pts=[(.97, 1.9), (1.04, 1.865), (1.12, 1.77), (1.2, 1.63), (1.26, 1.51), (1.3, 1.43), (1.32, 1.39)],
    head_sec=[(.09, .075, .095), (.108, .075, .15), (.092, .065, .12), (.07, .055, .082), (.065, .05, .065), (.07, .05, .06), (.044, .033, .038)],
    eye=(1.075, .094, 1.8, .022),
    ears=dict(pts=[(1.0, .055, 1.94), (.99, .065, 2.02), (.985, .07, 2.09), (.982, .072, 2.12)],
              sec=[(.035, .014, .014), (.038, .012, .012), (.022, .008, .008), (.006, .004, .004)], ref=(0, 1, 0)),
    tail_pts=[(-.84, 1.5), (-.9, 1.43), (-.93, 1.22), (-.935, .95), (-.925, .72)],
    tail_sec=[(.055, .055, .055), (.075, .07, .075), (.085, .06, .075), (.075, .05, .06), (.03, .02, .025)], tail_bones=4,
    legs=dict(
        F=dict(y=.17, scap=(.5, 1.5), T=(.733, 0.), hoof_z=.1,
               pts=hoof_leg((.53, 1.3), (.665, 1.12), (.635, 1.02), (.57, .95), (.58, .75), (.6, .52), (.605, .36), (.61, .2), (.64, .13), (.66, .1), _HF, .065,
                            top_dy=-.05, j0_dy=-.03), blend=[.08, .06, .05, .03]),
        H=dict(y=.19, T=(-.507, 0.), hoof_z=.1,
               pts=hoof_leg((-.62, 1.4), (-.55, 1.22), (-.48, 1.07), (-.4, .95), (-.52, .78), (-.64, .6), (-.63, .4), (-.62, .2), (-.6, .13), (-.58, .1), _HH, .065,
                            top_dy=-.08, j0_dy=-.05), blend=[.1, .07, .05, .03])),
)
HORSE['extras'] = [mane_extra(.07, .028)]


def horse_like_clips(m, Q, walk, trot, gallop, graze, idle=None):
    hooves = dict(alpha_sw=dict(F=100., H=65.), alpha_off=dict(F=30., H=25.))
    G = dict(walk=(16, gait('walk', walk[0], walk[1], **hooves, lift=dict(F=.12, H=.1), neck=[3, 0, 0, 0], nod=(4., .15, 2), tail_y=(3., 0., 1))),
             trot=(12, gait('trot', trot[0], trot[1], **hooves, lift=dict(F=.18, H=.14), neck=[-2, 2, 4, 0], dz=-.02)),
             run=(12, gait('tgallop', gallop[0], gallop[1], lift=dict(F=.25, H=.18), neck=[12, 0, 4, 0], dz=-.06, tail_pitch=15.)))
    clips = ungulate_clips(m, Q, G, idle=idle or dict(swish=25., turn=15., ear=30.), graze=graze)
    for c in clips:
        if c.name == 'run': c.note = 'transverse gallop'
    return clips


@register('horse')
def make_horse():
    Q = HORSE; m = build_quadruped('horse', Q)
    m.variants = ['bay', 'chestnut', 'black', 'grey', 'white', 'palomino', 'dun']
    m.colour = horse_colour
    m.clips = horse_like_clips(m, Q, (1.7, 1.6), (2.7, 3.8), (3.9, 8.5), dict(x=1.0, z=.035, head=20., pitch=5.))
    m.locomotion = ['walk', 'trot', 'run']
    return m


def horse_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'bay': '#6a3a1e', 'chestnut': '#8a4a24', 'black': '#191716', 'grey': '#9c9a96', 'white': '#d8d4cb', 'palomino': '#c9a05e', 'dun': '#b39468'}[variant]
    points = {'bay': '#161312', 'chestnut': '#7a3e1c', 'black': '#141211', 'grey': '#4a4846', 'white': '#cfcac0', 'palomino': '#e6dcc4', 'dun': '#2a2420'}[variant]
    col = mammal_base(ctx, coat, belly={'bay': '#7a4a2a', 'chestnut': '#9a5a30', 'black': '#221e1c', 'grey': '#b5b2ad', 'white': '#ddd9d0',
                                         'palomino': '#d8b878', 'dun': '#c7ac84'}[variant], belly_amt=.4)
    if variant == 'grey':  # dapples
        F1, F2, ID = worley(P, 16., 81)
        put(col, kmask(ctx, 'trunk', 'neck'), '#c9c6c0', smooth((.45 - F1) / .2) * .55)
        put(col, kmask(ctx, 'head'), '#6a6865', .3)
    legs_dark = kmask(ctx, 'leg') & (P[:, 2] < .5)
    if variant in ('bay', 'dun', 'black'): put(col, legs_dark, points, smooth((.5 - P[:, 2]) / .12))
    if variant == 'dun':  # dorsal stripe
        put(col, kmask(ctx, 'trunk') & (np.abs(P[:, 1]) < .035) & (N[:, 2] > .8), '#3a2f25', .8)
    put(col, kmask(ctx, 'mane', 'tail'), points)
    if variant in ('chestnut', 'bay'):  # white facial blaze / sock variation
        head = kmask(ctx, 'head')
        put(col, head & (np.abs(P[:, 1]) < .025) & (N[:, 2] > -.2) & (s > .15) & (s < .9), '#e3ddd2', .9 if variant == 'chestnut' else 0.)
    col = finish_fur(ctx, col, 3., .07 if variant not in ('black',) else .12)
    hair = kmask(ctx, 'mane', 'tail')
    col[hair] *= (1 + .25 * streak(P[hair], ctx.T[hair], 600., .04, 9))[:, None]
    head = kmask(ctx, 'head')
    put(col, head, '#2a2523' if variant not in ('white', 'grey', 'palomino') else '#5a4e48', smooth((s - .86) / .06) * .8)
    col = hoof_colour(ctx, col, '#2b2622' if variant not in ('white', 'palomino') else '#6a5c4e')
    col = eye_colour(ctx, col, iris='#2a1a10', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ zebra (plains zebra, 1.3 m)
ZEBRA = scale_spec(HORSE, .82, .81, .88)
ZEBRA['ears'] = dict(ZEBRA['ears'], sec=[(.045, .014, .014), (.05, .012, .012), (.03, .008, .008), (.008, .004, .004)])
ZEBRA['ears']['pts'] = [(p[0], p[1] * 1.15, p[2] + (p[2] - ZEBRA['ears']['pts'][0][2]) * .35) for p in ZEBRA['ears']['pts']]
ZEBRA['tail_pts'] = [(-.69, 1.21), (-.74, 1.15), (-.76, .98), (-.765, .82), (-.76, .7)]
ZEBRA['tail_sec'] = [(.04, .04, .04), (.03, .03, .03), (.025, .025, .025), (.03, .03, .03), (.01, .01, .01)]
ZEBRA['extras'] = [mane_extra(.075, .014, upright=True)]


@register('zebra')
def make_zebra():
    Q = ZEBRA; m = build_quadruped('zebra', Q)
    m.variants = ['plains', 'grevys', 'shadow_striped']
    m.colour = zebra_colour
    m.clips = horse_like_clips(m, Q, (1.45, 1.5), (2.3, 3.6), (3.6, 9.), dict(x=.82, z=.035, head=22., pitch=5.))
    m.locomotion = ['walk', 'trot', 'run']
    return m


def zebra_colour(ctx, variant):
    """Stripes from a phase field: vertical on the trunk, bending to near-horizontal chevrons over the rump, horizontal on the legs,
    across the neck / mane and head (perpendicular to their axes)."""
    P = ctx.P; N = ctx.N; s = ctx.s; k = ctx.kind
    white = '#dcd8cf' if variant != 'shadow_striped' else '#cbbfae'
    black = '#151312'
    col = fill(ctx, white)
    f = {'plains': 9., 'grevys': 15., 'shadow_striped': 9.}[variant]  # stripes per metre
    x = P[:, 0]; z = P[:, 2]
    xr = -.4  # start of the rump chevron zone
    phi_body = x * f
    phi_rump = (xr * f) + (-(z - 1.0) * 1.1 + (x - xr) * .35) * f
    wr = smooth((xr + .05 - x) / .2)
    phi = phi_body * (1 - wr) + phi_rump * wr
    phi = np.where(k == 'leg', z * f * 1.6 + 3 * (P[:, 1] > 0), phi)
    blend_leg = (k == 'leg') & (z > .75)
    phi = np.where(blend_leg, phi_body * smooth((z - .75) / .2) + z * f * 1.6 * (1 - smooth((z - .75) / .2)), phi)
    neck = (k == 'neck') | (k == 'mane')
    nc = ctx.parts[[p.name for p in ctx.parts].index('neck')].curve
    phi = np.where(neck, s * nc.L * f * 1.1 * np.where(k == 'mane', 1., 1.), phi)
    hc = ctx.parts[[p.name for p in ctx.parts].index('head')].curve
    phi = np.where(k == 'head', s * hc.L * f * 1.8, phi)
    phi = np.where(k == 'tail', s * 8., phi)
    phi = np.where(k == 'ear', s * 4., phi)
    warp = .25 * fbm(P, 3., 2, 91)
    w = .5 + .5 * np.sin(2 * np.pi * (phi + warp))
    thick = np.where(k == 'leg', .48, .42)
    belly = smooth((np.clip(-N[:, 2], 0, 1) - .6) / .25) * (k == 'trunk')
    stripe = smooth((w - thick - belly * .4) / .04)
    put(col, np.ones(ctx.n, bool), black, stripe)
    if variant == 'shadow_striped':
        put(col, np.ones(ctx.n, bool), '#6a5a48', smooth((w - .25) / .1) * (1 - stripe) * .5)
    if variant == 'grevys':
        put(col, kmask(ctx, 'trunk') & (N[:, 2] < -.3), white, .9)
        put(col, kmask(ctx, 'trunk') & (np.abs(P[:, 1]) < .03) & (N[:, 2] > .8), black, .9)
    put(col, kmask(ctx, 'tail') & (s > .7), black)
    head = kmask(ctx, 'head')
    put(col, head, '#1c1817', smooth((s - .84) / .06))
    col = finish_fur(ctx, col, 2., .05)
    col = hoof_colour(ctx, col, '#1e1b19')
    col = eye_colour(ctx, col, iris='#1a1210', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ deer (red / white-tailed hind, 1.1 m)
_DF = dict(top=(.07, .09, .09), J0=(.065, .08, .08), m01=(.055, .07, .075), J1=(.04, .045, .055), m12=(.032, .035, .035), J2=(.024, .024, .024),
           mc=(.015, .017, .017), J3=(.018, .02, .02), past=(.015, .016, .015))
_DH = dict(top=(.09, .12, .12), J0=(.09, .12, .12), m01=(.08, .1, .1), J1=(.05, .055, .065), m12=(.035, .035, .05), J2=(.022, .022, .035),
           mc=(.015, .017, .018), J3=(.018, .02, .02), past=(.015, .016, .015))
DEER = dict(
    tile=1024, size_class='large',
    com=(0., .85), lumbar=(-.25, .95), thoracic=(.2, .95),
    trunk=[(-.6, 1.02, .86, .04, .94, 2.2), (-.56, 1.08, .74, .11, .92, 2.3), (-.46, 1.1, .66, .15, .88, 2.4), (-.3, 1.09, .64, .17, .86, 2.4),
           (-.12, 1.07, .62, .18, .84, 2.4), (.08, 1.08, .6, .18, .84, 2.4), (.26, 1.12, .62, .16, .86, 2.4), (.4, 1.12, .66, .13, .88, 2.3),
           (.5, 1.04, .72, .1, .88, 2.2), (.56, .95, .78, .055, .86, 2.1)],
    neck_joints=[(.34, .86), (.52, 1.12), (.64, 1.34)],
    neck_pts=[(.3, .86), (.46, 1.03), (.56, 1.2), (.63, 1.32), (.67, 1.38)],
    neck_sec=[(.1, .115, .15), (.085, .095, .115), (.07, .075, .08), (.058, .062, .062), (.05, .055, .05)],
    head_pts=[(.63, 1.42), (.68, 1.43), (.75, 1.39), (.82, 1.33), (.88, 1.27), (.91, 1.24), (.925, 1.225)],
    head_sec=[(.045, .035, .045), (.065, .05, .06), (.055, .04, .055), (.04, .03, .045), (.032, .026, .035), (.028, .024, .028), (.014, .012, .014)],
    eye=(.735, .052, 1.42, .016),
    ears=dict(pts=[(.665, .04, 1.47), (.66, .07, 1.52), (.655, .1, 1.58), (.652, .115, 1.62)],
              sec=[(.022, .007, .007), (.045, .008, .008), (.035, .006, .006), (.006, .004, .004)], ref=(1, 1, 0)),
    tail_pts=[(-.58, 1.02), (-.62, .98), (-.64, .9), (-.645, .85)],
    tail_sec=[(.03, .025, .03), (.035, .025, .03), (.028, .022, .025), (.008, .008, .008)], tail_bones=3,
    legs=dict(
        F=dict(y=.1, scap=(.32, 1.03), T=(.458, 0.), hoof_z=.04,
               pts=hoof_leg((.34, .92), (.44, .78), (.42, .72), (.36, .66), (.37, .5), (.39, .33), (.395, .21), (.4, .1), (.42, .06), (.43, .04), _DF, .025,
                            top_dy=-.03, j0_dy=-.02), blend=[.05, .04, .03, .015]),
        H=dict(y=.11, T=(-.397, 0.), hoof_z=.04,
               pts=hoof_leg((-.42, .98), (-.38, .86), (-.33, .76), (-.27, .66), (-.36, .52), (-.46, .4), (-.455, .24), (-.45, .1), (-.435, .06), (-.425, .04), _DH, .025,
                            top_dy=-.05, j0_dy=-.03), blend=[.06, .045, .03, .015])),
)


def deer_like_clips(m, Q, walk, trot, run, graze):
    hooves = dict(alpha_sw=dict(F=100., H=70.), alpha_off=dict(F=30., H=25.))
    G = dict(walk=(16, gait('walk', walk[0], walk[1], **hooves, lift=dict(F=.09, H=.08), neck=[2, 0, 0, 0], nod=(3., .15, 2))),
             run=(12, gait('bound', run[0], run[1], lift=dict(F=.2, H=.16), neck=[8, 0, 2, 0], dz=-.04, tail_pitch=30.)))
    if trot: G['trot'] = (12, gait('trot', trot[0], trot[1], **hooves, lift=dict(F=.14, H=.11), neck=[-3, 0, 2, 0], dz=-.01))
    clips = ungulate_clips(m, Q, G, idle=dict(swish=8., turn=20., ear=35., rate=.3), graze=graze)
    for c in clips:
        if c.name == 'run': c.note = 'bounding gallop (hind pair together, then fore pair)'
        if c.name == 'stand': c.note = 'alert idle: head up, look around, ear flicks'
    return clips


@register('deer')
def make_deer():
    Q = DEER; m = build_quadruped('deer', Q)
    m.variants = ['red_deer', 'white_tailed', 'fallow', 'roe_winter']
    m.colour = deer_colour
    m.clips = deer_like_clips(m, Q, (1.3, 1.3), (1.9, 3.0), (3.4, 9.), dict(x=.62, z=.03, head=28., pitch=5., dz=-.03))
    m.locomotion = ['walk', 'trot', 'run']
    m.notes.append('hornless (doe / hind) body; antlered males: deer_stag')
    return m


def deer_colour(ctx, variant, stag=False):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'red_deer': '#7a4a2c', 'white_tailed': '#8a6a48', 'fallow': '#8f5f34', 'roe_winter': '#6a5c4e', 'reindeer': '#6e6152'}[variant]
    belly = {'red_deer': '#a88e70', 'white_tailed': '#ddd5c8', 'fallow': '#e3dccf', 'roe_winter': '#b0a596', 'reindeer': '#cfc6b6'}[variant]
    col = mammal_base(ctx, coat, belly=belly, belly_amt=.75)
    put(col, kmask(ctx, 'leg') & (np.sign(N[:, 1]) != np.sign(P[:, 1])) & (np.abs(N[:, 1]) > .3), belly, .35)
    x0 = ctx.parts[0].curve.ctrl[0][0]
    tb = ctx.model.spec['tail_pts'][0]
    dr = np.sqrt(((P[:, 2] - tb[1] + .1) / 1.3) ** 2 + (P[:, 1] / 1.) ** 2)
    rump = kmask(ctx, 'trunk') & (P[:, 0] < x0 + .14) & (N[:, 0] < -.15)
    put(col, rump, '#e2d9c8' if variant != 'red_deer' else '#cbb48e', smooth((.13 - dr) / .03) * .9)
    put(col, kmask(ctx, 'tail') & (N[:, 2] < .2), '#e8e1d6', .9)
    if variant == 'fallow':
        F1, F2, ID = worley(P, 28., 101)
        put(col, kmask(ctx, 'trunk') & (N[:, 2] > -.2), '#e6dccb', smooth((.22 - F1) / .06) * .9)
    if variant == 'reindeer':
        put(col, kmask(ctx, 'neck'), '#d6cdbf', .7)
        put(col, kmask(ctx, 'leg'), '#3a3028', smooth((.6 - P[:, 2]) / .15))
    head = kmask(ctx, 'head')
    put(col, head & (s > .82) & (N[:, 2] < -.1), '#e4ddd2', .6)  # pale chin / muzzle band
    put(col, head, '#1a1615', smooth((s - .9) / .04) * smooth((N[:, 0] + .1) / .3))
    put(col, kmask(ctx, 'ear') & (N[:, 0] > .3), '#cfc3b2', .5)
    col = finish_fur(ctx, col, 2., .08)
    put(col, kmask(ctx, 'antler'), '#8a7458')
    if (ctx.kind == 'antler').any():
        put(col, kmask(ctx, 'antler'), '#e2d8c4', smooth((ctx.s - .8) / .15) * .8)
    col = hoof_colour(ctx, col, '#1e1a18')
    col = eye_colour(ctx, col, iris='#1a1210', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ antelope (impala / gazelle-like, 0.9 m)
ANTELOPE = scale_spec(DEER, .84, .82, .8)
ANTELOPE['ears'] = dict(ANTELOPE['ears'], sec=[(.02, .006, .006), (.04, .007, .007), (.03, .005, .005), (.005, .003, .003)])


@register('antelope')
def make_antelope():
    Q = ANTELOPE; m = build_quadruped('antelope', Q)
    m.variants = ['impala', 'thomsons_gazelle', 'springbok']
    m.colour = antelope_colour
    m.clips = [c for c in deer_like_clips(m, Q, (1.1, 1.2), None, (3.6, 11.), dict(x=.52, z=.03, head=28., pitch=5., dz=-.03))]
    m.locomotion = ['walk', 'run']
    m.notes.append('hornless body (horns on males would be geometry; not modelled)')
    return m


def antelope_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'impala': '#9a5c2e', 'thomsons_gazelle': '#a8763e', 'springbok': '#b07a40'}[variant]
    col = mammal_base(ctx, coat)
    b = np.clip(-N[:, 2], 0, 1)
    tr = kmask(ctx, 'trunk', 'neck')
    # two-tone flank (impala) / dark flank band (gazelle, springbok)
    zb = ctx.parts[0].curve.ctrl[:, 2].mean()
    put(col, tr & (P[:, 2] < zb + .02), {'impala': '#b98a5c', 'thomsons_gazelle': '#a8763e', 'springbok': '#b07a40'}[variant], .6)
    if variant != 'impala':
        put(col, kmask(ctx, 'trunk') & (np.abs(P[:, 2] - (zb - .03)) < .025) & (np.abs(N[:, 1]) > .5), '#2a1d14', .85)
    put(col, tr | kmask(ctx, 'leg'), '#e8e2d8', smooth((b - .45) / .2))
    put(col, kmask(ctx, 'leg') & (np.sign(N[:, 1]) != np.sign(P[:, 1])) & (np.abs(N[:, 1]) > .3), '#e0d8cb', .7)
    x0 = ctx.parts[0].curve.ctrl[0][0]
    put(col, kmask(ctx, 'trunk') & (P[:, 0] < x0 + .08) & (N[:, 0] < -.3), '#ebe5da', .9)
    if variant == 'impala':
        put(col, kmask(ctx, 'trunk') & (P[:, 0] < x0 + .1) & (np.abs(np.abs(P[:, 1]) - .06) < .012) & (N[:, 0] < -.2), '#1a1412', .9)
    head = kmask(ctx, 'head')
    put(col, head & (np.abs(P[:, 1]) > .02) & (N[:, 2] > -.3), '#e4ddd0', smooth(1 - np.abs(s - .45) / .2) * .5)
    put(col, head, '#1a1615', smooth((s - .9) / .04) * smooth((N[:, 0] + .1) / .3))
    put(col, kmask(ctx, 'ear'), '#2a1d14', smooth((ctx.s - .8) / .1) * .8)
    col = finish_fur(ctx, col, 2., .06)
    col = hoof_colour(ctx, col, '#1e1a18')
    col = eye_colour(ctx, col, iris='#1a1210', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ goat (0.7 m, horns, beard)
GOAT = scale_spec(DEER, .74, .64, .95)
GOAT['trunk'] = [(r[0], r[1], r[2] - .03 * smooth(1 - abs(r[0]) / .4), r[3] * 1.05, r[4], r[5]) for r in GOAT['trunk']]
GOAT['ears'] = dict(pts=[(.47, .035, .935), (.47, .07, .925), (.475, .1, .905), (.48, .115, .885)],
                    sec=[(.018, .006, .006), (.028, .006, .006), (.022, .005, .005), (.006, .003, .003)], ref=(1, 0, 0))
GOAT['tail_pts'] = [(-.43, .66), (-.46, .69), (-.48, .73), (-.485, .75)]
GOAT['tail_sec'] = [(.02, .02, .02), (.022, .015, .02), (.018, .012, .015), (.005, .005, .005)]
GOAT['extras'] = [horn_extra((.47, .028, .94), [(-.03, .01, .06), (-.08, .02, .1), (-.14, .035, .1)], .016, .005),
                  beard_extra([(.6, .82), (.6, .78), (.595, .73)], [(.012, .01, .01), (.016, .012, .012), (.004, .004, .004)])]


@register('goat')
def make_goat():
    Q = GOAT; m = build_quadruped('goat', Q)
    m.size_class = 'small'
    m.variants = ['white', 'brown', 'black', 'brown_white']
    m.colour = goat_colour
    hooves = dict(alpha_sw=dict(F=90., H=60.), alpha_off=dict(F=30., H=25.))
    G = dict(walk=(16, gait('walk', .8, .95, **hooves, lift=dict(F=.06, H=.05), neck=[2, 0, 0, 0], nod=(3., .15, 2))),
             run=(12, gait('tgallop', 1.5, 4., lift=dict(F=.1, H=.08), neck=[-4, 4, 0, 0], dz=-.02, tail_pitch=-10.)))
    m.clips = ungulate_clips(m, Q, G, idle=dict(swish=15., turn=18., ear=20.), graze=dict(x=.47, z=.03, head=28., pitch=6., dz=-.03))
    m.locomotion = ['walk', 'run']
    return m


def goat_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'white': '#d9d3c8', 'brown': '#6e4a2e', 'black': '#1d1a19', 'brown_white': '#d6cfc4'}[variant]
    col = mammal_base(ctx, coat)
    if variant == 'brown_white':
        F1, F2, ID = worley(P, 6., 111)
        put(col, kmask(ctx, 'trunk', 'neck', 'head', 'leg'), '#6a4128', smooth((.5 - F1 + .1 * fbm(P, 15., 2, 3)) / .05) * (ID < .6))
        put(col, kmask(ctx, 'ear'), '#6a4128')
    if variant == 'brown':
        put(col, kmask(ctx, 'trunk') & (np.abs(P[:, 1]) < .02) & (N[:, 2] > .8), '#1d1612', .8)
        put(col, kmask(ctx, 'leg'), '#2a1f18', smooth((.3 - P[:, 2]) / .1) * .8)
        put(col, kmask(ctx, 'head'), '#2a1f18', smooth(1 - np.abs(np.abs(P[:, 1]) - .025) / .01) * (N[:, 2] > -.2) * .6)
    col = finish_fur(ctx, col, 1., .12)
    head = kmask(ctx, 'head')
    put(col, head, '#3a302c' if variant != 'white' else '#9a8a80', smooth((s - .9) / .04) * smooth((N[:, 0] + .1) / .3))
    put(col, kmask(ctx, 'horn'), '#6e6252'); put(col, kmask(ctx, 'horn'), '#3a332c', smooth((ctx.s - .6) / .3) * .5)
    put(col, kmask(ctx, 'beard'), '#4a3e36' if variant != 'white' else '#cfc8bc')
    col = hoof_colour(ctx, col, '#2a2420')
    col = eye_colour(ctx, col, iris='#b8902a', pupil_frac=.35)
    return col


# ------------------------------------------------------------------------------------------------ giraffe (5.0 m to the ossicones, 3.3 m withers)
_GF = dict(top=(.12, .14, .14), J0=(.11, .13, .13), m01=(.1, .12, .12), J1=(.08, .08, .09), m12=(.06, .065, .065), J2=(.05, .05, .05),
           mc=(.035, .038, .04), J3=(.045, .05, .05), past=(.04, .042, .04))
_GH = dict(top=(.14, .17, .17), J0=(.14, .17, .17), m01=(.12, .14, .14), J1=(.08, .09, .1), m12=(.06, .06, .08), J2=(.045, .045, .06),
           mc=(.035, .038, .04), J3=(.045, .05, .05), past=(.04, .042, .04))
GIRAFFE = dict(
    tile=1024, size_class='large',
    com=(0., 2.45), lumbar=(-.45, 2.62), thoracic=(.3, 2.8),
    trunk=[(-1.0, 2.55, 2.27, .06, 2.42, 2.3), (-.95, 2.66, 2.07, .17, 2.38, 2.4), (-.82, 2.71, 1.99, .24, 2.36, 2.4), (-.62, 2.74, 1.96, .27, 2.36, 2.4),
           (-.38, 2.81, 1.91, .3, 2.38, 2.4), (-.1, 2.94, 1.87, .32, 2.42, 2.4), (.15, 3.09, 1.85, .32, 2.48, 2.4), (.38, 3.23, 1.87, .29, 2.56, 2.4),
           (.55, 3.28, 1.96, .25, 2.62, 2.3), (.68, 3.11, 2.11, .2, 2.62, 2.3), (.78, 2.86, 2.31, .13, 2.58, 2.2), (.83, 2.63, 2.46, .06, 2.55, 2.1)],
    trunk_rings=32, trunk_around=26,
    neck_joints=[(.5, 2.65), (.88, 3.25), (1.25, 3.85), (1.55, 4.42)],
    neck_pts=[(.42, 2.55), (.75, 3.05), (1.05, 3.55), (1.33, 4.03), (1.53, 4.4), (1.62, 4.52)],
    neck_sec=[(.2, .26, .36), (.15, .19, .23), (.12, .13, .15), (.1, .1, .11), (.085, .088, .088), (.08, .08, .075)], neck_rings=24,
    head_pts=[(1.58, 4.63), (1.67, 4.64), (1.8, 4.57), (1.93, 4.47), (2.05, 4.37), (2.12, 4.31), (2.15, 4.28)],
    head_sec=[(.075, .07, .08), (.1, .08, .11), (.09, .065, .1), (.07, .05, .08), (.06, .045, .06), (.055, .04, .05), (.03, .025, .03)],
    eye=(1.78, .085, 4.62, .03),
    ears=dict(pts=[(1.62, .07, 4.68), (1.6, .13, 4.7), (1.58, .19, 4.7), (1.575, .21, 4.695)],
              sec=[(.03, .012, .012), (.05, .012, .012), (.035, .01, .01), (.008, .005, .005)], ref=(1, 0, 0)),
    tail_pts=[(-.95, 2.6), (-1.0, 2.45), (-1.02, 2.1), (-1.02, 1.8), (-1.015, 1.62), (-1.01, 1.5)],
    tail_sec=[(.045, .045, .045), (.03, .03, .03), (.022, .022, .022), (.02, .02, .02), (.045, .045, .045), (.01, .01, .01)], tail_bones=5,
    legs=dict(
        F=dict(y=.22, scap=(.45, 2.95), T=(.75, 0.), hoof_z=.11,
               pts=hoof_leg((.48, 2.6), (.65, 2.35), (.6, 2.2), (.52, 2.0), (.55, 1.5), (.58, 1.0), (.59, .6), (.6, .2), (.63, .13), (.66, .1), _GF, .08,
                            top_dy=-.06, j0_dy=-.03), blend=[.12, .1, .07, .04], rings=30),
        H=dict(y=.22, T=(-.63, 0.), hoof_z=.11,
               pts=hoof_leg((-.75, 2.5), (-.68, 2.3), (-.62, 2.1), (-.52, 1.9), (-.65, 1.5), (-.78, 1.1), (-.77, .65), (-.76, .2), (-.74, .13), (-.72, .1), _GH, .08,
                            top_dy=-.07, j0_dy=-.05), blend=[.14, .1, .07, .04], rings=30)),
)
GIRAFFE['extras'] = [horn_extra((1.63, .05, 4.71), [(0., .012, .09), (.01, .018, .17)], .032, .038, name='ossicone', rings=6),
                     mane_extra(.06, .02, upright=True, s0=.08, s1=.95)]


@register('giraffe')
def make_giraffe():
    Q = GIRAFFE; m = build_quadruped('giraffe', Q)
    m.variants = ['reticulated', 'masai', 'southern']
    m.colour = giraffe_colour
    hooves = dict(alpha_sw=dict(F=90., H=60.), alpha_off=dict(F=30., H=25.))
    nn = len(m.neck_bones)
    walk = gait('pace', 2.8, 1.8, **hooves, lift=dict(F=.2, H=.16), neck=[2, 0, 0, 0, 0], nod=(4., .1, 2), nod_w=[.6, .3, .2, -.4])
    run = gait('gallop', 5.0, 9., lift=dict(F=.4, H=.3), neck=[-6, 4, 4, 2, 0], nod=(10., .3, 1), nod_w=[1., .4, .2, -.6], dz=-.08, tail_pitch=30.)

    def stand(p):  # browsing / idle: head high, small reach + chew, tail swish
        s = math.sin(2 * math.pi * p)
        return quad_pose(m, neck=[0, -2 * s, -3 * s, 0, 4 * s], neck_yaw=10 * s, tail=[(0., 20 * s)] * len(m.tail_bones), ears=(0., 12 * max(0., s) ** 3))

    def graze(p):  # forelegs splayed wide, neck down to the ground
        s = math.sin(2 * math.pi * p); c = math.cos(2 * math.pi * p)
        legs = {}
        for k, lg in m.legs.items():
            if k[1] == 'F': legs[k] = dict(toe=lg.T + np.array([.15, np.sign(lg.T[1]) * .55, 0]), alpha=0.)
            else: legs[k] = dict(toe=lg.T.copy(), alpha=0.)
        return quad_pose(m, pitch=12., dz=-.45, legs=legs, target=(1.75 + .03 * c, .04 + .01 * max(0., s)), head_pitch=25., auto=True,
                         tail=[(0., 10 * s)] * len(m.tail_bones))
    m.clips = [Clip('stand', 'time', 8, stand, rate=.3, note='browse / idle: head high, small reach and chew'),
               quad_gait_clip(m, 'walk', 16, walk), quad_gait_clip(m, 'run', 12, run),
               Clip('graze', 'time', 8, graze, rate=.3, legs_check=True, note='forelegs splayed, neck down to the ground')]
    m.clips[1].note = 'pace (same-side legs together)'; m.clips[2].note = 'rotary gallop'
    m.locomotion = ['walk', 'run']
    return m


def giraffe_colour(ctx, variant):
    """Reticulated patch pattern: Voronoi cells (patches) separated by pale lines; patches smaller on the neck, legs fade to cream."""
    P = ctx.P; N = ctx.N; s = ctx.s; k = ctx.kind
    line = {'reticulated': '#d8cbb2', 'masai': '#d3c3a2', 'southern': '#d6c7aa'}[variant]
    patch = {'reticulated': '#6e3a1c', 'masai': '#5a3420', 'southern': '#8a5a32'}[variant]
    col = fill(ctx, line)
    sc = np.where(np.isin(k, ['neck', 'head']), 6.5, 4.2)
    Q = P * np.array([1., 1.15, 1.])
    if variant == 'masai':
        Q = Q + .05 * np.column_stack([fbm(P, 6., 2, 1), fbm(P, 6., 2, 2), fbm(P, 6., 2, 3)])
    F1a, F2a, IDa = worley(Q, 4.2, 121); F1b, F2b, IDb = worley(Q, 6.5, 122)
    big = np.isin(k, ['neck', 'head'])
    F1 = np.where(big, F1b, F1a); F2 = np.where(big, F2b, F2a); ID = np.where(big, IDb, IDa)
    width = {'reticulated': .1, 'masai': .2, 'southern': .24}[variant]
    edge = smooth((F2 - F1 - width) / .05)
    tone = mix(lc(patch), lc(patch) * 1.25, ID)
    body = np.isin(k, ['trunk', 'neck', 'head', 'leg', 'tail', 'ear', 'mane'])
    fade = np.where(k == 'leg', smooth((P[:, 2] - .7) / .5), 1.)
    fade = fade * np.where(k == 'head', smooth((.85 - s) / .15), 1.)
    put(col, body, tone, edge * fade)
    put(col, kmask(ctx, 'trunk'), line, smooth((np.clip(-N[:, 2], 0, 1) - .6) / .2) * .7)
    put(col, kmask(ctx, 'mane', 'ossicone'), '#4a3424', .6)
    put(col, kmask(ctx, 'ossicone') if False else kmask(ctx, 'horn'), '#3a2a20', smooth((ctx.s - .7) / .2))
    put(col, kmask(ctx, 'tail') & (s > .78), '#1a1512')
    col = finish_fur(ctx, col, 3., .05)
    put(col, kmask(ctx, 'head'), '#3a2c26', smooth((s - .9) / .05) * .7)
    col = hoof_colour(ctx, col, '#2a2420')
    col = eye_colour(ctx, col, iris='#1a1210', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ elephant (African, 3.0 m shoulder)
_EF = dict(top=(.3, .35, .35), J0=(.3, .32, .32), m01=(.28, .3, .3), J1=(.24, .25, .26), m12=(.22, .22, .22), J2=(.2, .2, .2),
           mc=(.2, .2, .2), J3=(.21, .21, .21), past=(.22, .22, .22))
_EH = dict(top=(.32, .38, .38), J0=(.32, .38, .38), m01=(.29, .34, .34), J1=(.25, .26, .27), m12=(.22, .22, .22), J2=(.2, .2, .2),
           mc=(.2, .2, .2), J3=(.21, .21, .21), past=(.22, .22, .22))


def _elephant_extras(m):
    sk = m.sk
    # trunk (proboscis): chain of 5 bones hanging from the head
    pts = [_xz(p) for p in [(1.9, 2.32), (1.97, 1.95), (1.99, 1.55), (1.98, 1.15), (1.96, .78), (1.98, .5), (2.03, .38)]]
    prev = 'head'; tb = []
    for i in range(5):
        tb.append(sk.add(f'trunk{i + 1}', prev, pts[i])); prev = tb[-1]
    m.trunk_bones = tb
    sec = [(.17, .17, .17), (.13, .13, .13), (.11, .11, .11), (.09, .09, .09), (.075, .075, .075), (.06, .06, .06), (.045, .045, .045)]
    m.add(Part('proboscis', 'proboscis', pts, sec, rings=24, around=14, skin=dict(chain=[pts[0] + np.array([-.1, 0, .2])] + pts[:5] + [pts[-1] + np.array([.05, 0, -.05])],
                                                                                    bones=['head'] + tb, blend=.1), ref=(0, 1, 0), tex=1.))
    m.markers['trunk_tip'] = (tb[-1], pts[-1])
    # big ears: flat lofts hanging down / back from the side of the head
    for side, sg in (('L', 1), ('R', -1)):
        b = sk.add(f'bigear_{side}', 'head', np.array([1.42, sg * .38, 2.95]))
        ep = [np.array([x, sg * y, z]) for x, y, z in [(1.36, .4, 3.2), (1.25, .5, 2.95), (1.18, .56, 2.55), (1.2, .54, 2.15), (1.27, .47, 1.9)]]
        es = [(.25, .04, .04), (.52, .05, .05), (.57, .05, .05), (.42, .04, .04), (.15, .03, .03)]
        m.add(Part(f'bigear_{side}', 'ear', ep, es, rings=12, around=12, skin=b, ref=(1, 0, 0), tex=1., tags=dict(side=sg)))
    horn_extra((1.86, .17, 2.32), [(.08, .02, -.28), (.28, .04, -.48), (.52, .05, -.5), (.7, .04, -.4)], .07, .022, name='tusk', rings=10)(m)


ELEPHANT = dict(
    tile=1024, size_class='large',
    com=(0., 2.0), lumbar=(-.6, 2.4), thoracic=(.5, 2.5),
    trunk=[(-1.35, 2.5, 1.72, .15, 2.15, 2.2), (-1.25, 2.75, 1.46, .4, 2.15, 2.4), (-1.05, 2.86, 1.31, .55, 2.1, 2.5), (-.75, 2.83, 1.21, .64, 2.05, 2.5),
           (-.4, 2.78, 1.16, .7, 2.0, 2.5), (0., 2.8, 1.13, .72, 2.0, 2.5), (.35, 2.92, 1.16, .7, 2.05, 2.5), (.7, 3.02, 1.26, .64, 2.15, 2.5),
           (.95, 2.97, 1.41, .55, 2.2, 2.4), (1.15, 2.77, 1.61, .42, 2.2, 2.3), (1.3, 2.52, 1.86, .25, 2.2, 2.2)],
    trunk_rings=32, trunk_around=30,
    neck_joints=[(1.0, 2.35), (1.3, 2.55), (1.45, 2.68)],
    neck_pts=[(.95, 2.3), (1.15, 2.45), (1.32, 2.58), (1.45, 2.66)],
    neck_sec=[(.45, .45, .5), (.42, .42, .45), (.38, .4, .42), (.35, .36, .38)],
    head_pts=[(1.33, 3.0), (1.5, 3.07), (1.68, 2.97), (1.82, 2.72), (1.9, 2.47), (1.93, 2.27)],
    head_sec=[(.3, .25, .3), (.4, .3, .42), (.38, .28, .44), (.3, .22, .34), (.22, .18, .22), (.16, .14, .15)],
    eye=(1.74, .3, 2.75, .035),
    tail_pts=[(-1.3, 2.6), (-1.38, 2.4), (-1.41, 2.0), (-1.41, 1.6), (-1.4, 1.42), (-1.395, 1.32)],
    tail_sec=[(.06, .06, .06), (.045, .045, .045), (.032, .032, .032), (.025, .025, .025), (.04, .04, .04), (.01, .01, .01)], tail_bones=5,
    legs=dict(
        F=dict(y=.45, scap=(.85, 2.55), T=(1.15, 0.), hoof_z=.09,
               pts=hoof_leg((.85, 2.2), (.95, 1.95), (.92, 1.75), (.85, 1.5), (.86, 1.1), (.87, .65), (.875, .4), (.88, .2), (.885, .12), (.89, .09), _EF, .24,
                            top_dy=-.12, j0_dy=-.05), blend=[.2, .15, .12, .08], around=18),
        H=dict(y=.45, T=(-.59, 0.), hoof_z=.09,
               pts=hoof_leg((-.9, 2.3), (-.85, 2.1), (-.83, 1.8), (-.78, 1.45), (-.82, 1.0), (-.86, .6), (-.86, .4), (-.86, .2), (-.86, .12), (-.86, .09), _EH, .24,
                            top_dy=-.12, j0_dy=-.06), blend=[.22, .15, .12, .08], around=18)),
    extras=[_elephant_extras],
)


@register('elephant')
def make_elephant():
    Q = ELEPHANT; m = build_quadruped('elephant', Q)
    m.variants = ['savanna_grey', 'dusty_red', 'wet_dark']
    m.colour = elephant_colour
    tb = m.trunk_bones
    feet = dict(alpha_sw=dict(F=25., H=20.), alpha_off=dict(F=10., H=10.), dk=dict(F=.15, H=.2), fold=dict(F=25., H=10.), breakover=.15)
    walk = gait('walk', 2.1, 1.4, **feet, lift=dict(F=.16, H=.14), neck=[0, 0, 0], nod=(2., .1, 2), duty=.7)

    def trunk_rot(angs, yaw=0.):
        return {b: Rz(deg(yaw / len(tb))) @ Ry(deg(a)) for b, a in zip(tb, angs)}

    base_fn = quad_gait_clip(m, 'walk', 16, walk).fn

    def walk_fn(p):
        pose = base_fn(p); s = math.sin(2 * math.pi * p)
        pose['rot'].update(trunk_rot([-3 - 3 * s, -4 * s, -6 * s, -8 * s, -6 * s], yaw=10 * math.sin(2 * math.pi * p + 1)))
        for side, sg in (('L', 1), ('R', -1)): pose['rot'][f'bigear_{side}'] = Rz(deg(sg * 5 * s))
        return pose

    def stand(p):
        s = math.sin(2 * math.pi * p); s2 = math.sin(4 * math.pi * p)
        extra = trunk_rot([-2 * s, -5 * s, -8 * s, -10 * s, -12 * s], yaw=14 * s)
        for side, sg in (('L', 1), ('R', -1)): extra[f'bigear_{side}'] = Rz(deg(sg * 22 * max(0., s2)))
        return quad_pose(m, neck=[0, 2 * s, 0], tail=[(0., 15 * s)] * len(m.tail_bones), extra=extra)

    tip0 = m.markers['trunk_tip'][1]
    ground = np.array([2.15, 0, .07]); mouth = np.array([1.9, 0, 2.05])

    def feed(p):  # trunk tip: down to the ground in front, pick up, curl back up to the mouth, release (trunk-tip IK)
        def lerp(a_, b_, t): return a_ + (b_ - a_) * float(smooth(t))
        if p < .35: tgt = lerp(tip0, ground, p / .35); low = float(smooth(p / .35))
        elif p < .45: tgt = ground; low = 1.
        elif p < .8: tgt = lerp(ground, mouth, (p - .45) / .35); low = 1. - float(smooth((p - .45) / .35))
        else: tgt = lerp(mouth, tip0, (p - .8) / .2); low = 0.
        extra = {}
        for side, sg in (('L', 1), ('R', -1)): extra[f'bigear_{side}'] = Rz(deg(sg * 6 * math.sin(2 * math.pi * p)))
        pose = quad_pose(m, neck=[12 * low, 14 * low, 16 * low], pitch=4 * low, extra=extra, auto=True, tail=[(0., 6 * math.sin(2 * math.pi * p))] * len(m.tail_bones))
        nb = len(tb)
        pose['chains'].append(dict(bones=tb, u=[1. - .15 * i for i in range(nb)], v=[(i / (nb - 1)) ** 1.5 for i in range(nb)], effector=tb[-1], point=tip0,
                                   target=np.asarray(tgt, float), head_R=None))
        return pose
    m.clips = [Clip('stand', 'time', 8, stand, rate=.25, note='idle: ear flap, trunk sway'), Clip('walk', 'distance', 16, walk_fn, stride=2.1, speed=1.4),
               Clip('feed', 'time', 8, feed, rate=.3, note='trunk reaches to the ground and curls back to the mouth')]
    m.locomotion = ['walk']
    return m


def elephant_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    skin = {'savanna_grey': '#6e6a66', 'dusty_red': '#7d5e4c', 'wet_dark': '#3e3b39'}[variant]
    col = fill(ctx, skin)
    # wrinkles: fine cellular cracks + horizontal folds on the trunk and legs
    F1, F2, ID = worley(P, 45., 131)
    put(col, np.ones(ctx.n, bool), lc(skin) * .55, smooth(1 - (F2 - F1) / .12) * .5)
    folds = .5 + .5 * np.sin(P[:, 2] * 90 + 2 * fbm(P, 5., 2, 132))
    put(col, kmask(ctx, 'proboscis', 'leg'), lc(skin) * .6, smooth((folds - .75) / .15) * .6)
    put(col, np.ones(ctx.n, bool), lc(skin) * 1.25, smooth(fbm(P, 1.5, 3, 133) * 1.5) * .35)
    if variant == 'dusty_red':
        put(col, np.ones(ctx.n, bool), '#9a7458', smooth((1.4 - P[:, 2]) / .8) * .4)
    put(col, kmask(ctx, 'ear'), '#8a7a72' if variant != 'wet_dark' else skin, smooth((N[:, 0] * -1 - .2) / .4) * .25)
    put(col, kmask(ctx, 'horn'), '#d8ceb8'); put(col, kmask(ctx, 'horn'), '#8a7458', smooth((.25 - ctx.s) / .2) * .7)
    put(col, kmask(ctx, 'tail') & (s > .78), '#1a1816')
    col = hoof_colour(ctx, col, '#4a4440', z=.07)
    col = eye_colour(ctx, col, iris='#2a1a10', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ camel (dromedary, 1.9 m withers, single hump)
_CF = dict(top=(.075, .09, .09), J0=(.075, .09, .09), m01=(.07, .085, .085), J1=(.06, .065, .075), m12=(.05, .055, .055), J2=(.045, .045, .045),
           mc=(.03, .032, .032), J3=(.04, .045, .045), past=(.04, .04, .04))
_CH = dict(top=(.09, .12, .12), J0=(.09, .12, .12), m01=(.085, .1, .1), J1=(.06, .07, .08), m12=(.045, .05, .06), J2=(.04, .04, .05),
           mc=(.03, .032, .032), J3=(.04, .045, .045), past=(.04, .04, .04))
CAMEL = dict(
    tile=1024, size_class='large',
    com=(0., 1.5), lumbar=(-.35, 1.65), thoracic=(.25, 1.7),
    trunk=[(-.75, 1.8, 1.47, .05, 1.65, 2.2), (-.7, 1.88, 1.32, .16, 1.62, 2.3), (-.58, 1.9, 1.24, .22, 1.58, 2.4), (-.38, 1.9, 1.19, .26, 1.55, 2.4),
           (-.15, 1.89, 1.15, .28, 1.52, 2.4), (.1, 1.9, 1.12, .28, 1.52, 2.4), (.32, 1.93, 1.14, .25, 1.55, 2.3), (.48, 1.9, 1.2, .2, 1.58, 2.3),
           (.6, 1.78, 1.3, .14, 1.56, 2.2), (.66, 1.62, 1.42, .06, 1.53, 2.1)],
    neck_joints=[(.45, 1.48), (.82, 1.56), (1.06, 1.92), (1.15, 2.15)],
    neck_pts=[(.4, 1.48), (.68, 1.5), (.9, 1.63), (1.04, 1.85), (1.11, 2.05), (1.15, 2.15)],
    neck_sec=[(.15, .2, .22), (.11, .14, .15), (.09, .1, .11), (.08, .085, .09), (.075, .08, .08), (.07, .075, .07)],
    head_pts=[(1.09, 2.2), (1.16, 2.23), (1.26, 2.2), (1.36, 2.15), (1.44, 2.1), (1.49, 2.07), (1.51, 2.06)],
    head_sec=[(.08, .07, .08), (.1, .08, .1), (.085, .06, .09), (.065, .05, .075), (.055, .045, .06), (.05, .04, .05), (.03, .025, .03)],
    eye=(1.26, .088, 2.26, .025),
    ears=dict(pts=[(1.12, .06, 2.29), (1.11, .075, 2.35), (1.105, .082, 2.39)], sec=[(.022, .01, .01), (.02, .008, .008), (.006, .004, .004)], ref=(0, 1, 0)),
    tail_pts=[(-.72, 1.82), (-.77, 1.75), (-.79, 1.55), (-.79, 1.32), (-.785, 1.2)],
    tail_sec=[(.035, .035, .035), (.025, .025, .025), (.02, .02, .02), (.028, .028, .028), (.008, .008, .008)], tail_bones=4,
    legs=dict(
        F=dict(y=.17, scap=(.4, 1.8), T=(.655, 0.), hoof_z=.07,
               pts=hoof_leg((.42, 1.5), (.55, 1.35), (.52, 1.28), (.45, 1.2), (.47, .95), (.49, .6), (.495, .4), (.5, .18), (.53, .1), (.56, .07), _CF, .085,
                            top_dy=-.05, j0_dy=-.03), blend=[.1, .08, .06, .04]),
        H=dict(y=.17, T=(-.425, 0.), hoof_z=.07,
               pts=hoof_leg((-.55, 1.6), (-.5, 1.42), (-.45, 1.3), (-.38, 1.15), (-.48, .95), (-.6, .68), (-.59, .42), (-.58, .18), (-.55, .1), (-.52, .07), _CH, .085,
                            top_dy=-.05, j0_dy=-.03), blend=[.1, .08, .06, .04])),
    extras=[hump_extra([(-.48, 1.75), (-.28, 1.78), (-.02, 1.8), (.22, 1.78), (.4, 1.74)], [(.06, .08, .1), (.17, .3, .15), (.21, .45, .15), (.17, .3, .15), (.06, .08, .1)],
                       bone='body')],
)


@register('camel')
def make_camel():
    Q = CAMEL; m = build_quadruped('camel', Q)
    m.variants = ['tan', 'light_sand', 'dark_brown', 'white']
    m.colour = camel_colour
    pads = dict(alpha_sw=dict(F=70., H=50.), alpha_off=dict(F=25., H=20.))
    G = dict(walk=(16, gait('pace', 1.9, 1.3, **pads, lift=dict(F=.13, H=.1), neck=[0, 0, 0, 0, 0], nod=(4., .1, 2), nod_w=[.6, .3, .2, -.4])),
             run=(12, gait('pace', 3.4, 4.5, **pads, duty=.42, lift=dict(F=.22, H=.17), neck=[-4, 4, 4, 0, 0], dz=-.04, roll=(5., .2, 1), note='fast pace')))
    clips = ungulate_clips(m, Q, G, idle=dict(swish=15., turn=15., ear=15.), graze=dict(x=.95, z=.04, head=30., pitch=10., frames=8, rate=.35, dz=-.1),
                           lie=dict(dz=-1.2, fx=-.5, fz=.1, hx=.75, hz=.08, fd=95., fa=100., ha=40., hd=-110., hside=(1.25, 1.25), roll=0., snap=('trunk',),
                                    neck=[-25, 10, 10, 10, 0]))
    for c in clips:
        if c.name == 'lie': c.name = 'kneel'; c.note = 'couched (kneeling / lying with the legs folded under), resting on z = 0'
        if c.name == 'walk': c.note = 'pace (same-side legs together)'
    m.clips = clips
    m.locomotion = ['walk', 'run']
    return m


def camel_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'tan': '#a8875e', 'light_sand': '#c9ae84', 'dark_brown': '#5e4430', 'white': '#d8cfc0'}[variant]
    col = mammal_base(ctx, coat)
    put(col, kmask(ctx, 'hump', 'neck') & (N[:, 2] > .3), lc(coat) * 1.12, .5)
    put(col, kmask(ctx, 'trunk') & (N[:, 2] < -.5), lc(coat) * .7, .5)  # chest pad / belly
    put(col, kmask(ctx, 'leg') & (P[:, 2] > 1.0) & (N[:, 0] > .3), lc(coat) * .8, .3)
    col = finish_fur(ctx, col, 2., .1)
    hair = kmask(ctx, 'hump') & (N[:, 2] > .6)
    col[hair] *= (1 + .2 * streak(P[hair], ctx.T[hair], 300., .1, 9))[:, None]
    put(col, kmask(ctx, 'head'), '#4a3a30', smooth((s - .88) / .06) * .6)
    col = hoof_colour(ctx, col, '#4a3c32')
    col = eye_colour(ctx, col, iris='#2a1a10', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ water buffalo (Asian, 1.5 m, swept-back crescent horns)
WATER_BUFFALO = scale_spec(CATTLE, 1.04, 1.07, 1.1)
WATER_BUFFALO['ears'] = dict(WATER_BUFFALO['ears'], pts=[(p[0], p[1], p[2] - .04) for p in WATER_BUFFALO['ears']['pts']])
WATER_BUFFALO['extras'] = [horn_extra((1.09, .07, 1.5), [(-.04, .14, .03), (-.13, .3, .02), (-.27, .4, .06), (-.42, .4, .14), (-.5, .33, .22)], .065, .015,
                                      rings=14, around=10)]


@register('water_buffalo')
def make_water_buffalo():
    Q = WATER_BUFFALO; m = build_quadruped('water_buffalo', Q)
    m.variants = ['slate_grey', 'dark', 'mud_caked', 'pink_grey']
    m.colour = buffalo_colour
    hooves = dict(alpha_sw=dict(F=85., H=60.), alpha_off=dict(F=30., H=25.))
    G = dict(walk=(16, gait('walk', 1.45, 1.0, **hooves, lift=dict(F=.11, H=.09), neck=[2, 0, 0, 0], tail_y=(4., 0., 1), nod=(3., .15, 2))))
    m.clips = ungulate_clips(m, Q, G, idle=dict(swish=30., turn=10., ear=20.), graze=dict(x=1.05, z=.035, head=20., pitch=5.),
                             lie=dict(dz=-.9, fx=-.5, fz=.1, hx=.75, hz=.06, fd=95., fa=100., ha=30., hd=-100., hside=(1.8, 1.), roll=10., snap=('trunk', 'leg')))
    m.locomotion = ['walk']
    return m


def buffalo_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'slate_grey': '#3c3c3d', 'dark': '#211f1f', 'mud_caked': '#4a4038', 'pink_grey': '#a08d88'}[variant]
    col = mammal_base(ctx, coat)
    F1, F2, ID = worley(P, 30., 141)
    put(col, np.ones(ctx.n, bool), lc(coat) * .7, smooth(1 - (F2 - F1) / .15) * .3)  # sparse-haired skin texture
    if variant == 'mud_caked':
        put(col, np.ones(ctx.n, bool), '#7a6650', smooth((.75 - P[:, 2]) / .25) * (.6 + .4 * smooth(fbm(P, 5., 3, 142) * 2)))
    put(col, kmask(ctx, 'neck') & (N[:, 2] < -.3) & (np.abs(P[:, 1]) < .1), '#bfb6aa' if variant != 'pink_grey' else '#d8c8c0', smooth(1 - np.abs(ctx.s - .55) / .08) * .7)  # chevron
    put(col, kmask(ctx, 'leg') & (P[:, 2] < .35), '#8a8278' if variant != 'dark' else coat, .4)
    col = finish_fur(ctx, col, 2., .05)
    put(col, kmask(ctx, 'horn'), '#2a2622'); put(col, kmask(ctx, 'horn'), '#5a5248', smooth((.3 - ctx.s) / .2) * .5)
    put(col, kmask(ctx, 'head'), '#1d1b1a', smooth((s - .9) / .04))
    col = hoof_colour(ctx, col, '#1e1c1a')
    col = eye_colour(ctx, col, iris='#1a1210', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ reindeer (1.1 m, antlers on both sexes)
REINDEER = scale_spec(DEER, 1.0, .98, 1.25)
REINDEER['extras'] = [antler_extra((.665, .04, 1.45), [(-.06, .07, .12), (-.16, .13, .26), (-.2, .18, .42), (-.13, .2, .56), (-.03, .17, .64)],
                                   [(1, (.15, .0, .02)), (2, (.1, .04, .1)), (3, (.08, .06, .09)), (4, (.07, .03, .08))], .026, .014, rt=.013),
                      mane_extra(.05, .05, s0=.15, s1=.8)]


@register('reindeer')
def make_reindeer():
    Q = REINDEER; m = build_quadruped('reindeer', Q)
    m.variants = ['wild_grey_brown', 'domestic_pale', 'dark']
    m.colour = lambda ctx, v: deer_colour(ctx, 'reindeer') * ({'wild_grey_brown': 1., 'domestic_pale': 1.35, 'dark': .7}[v])
    m.clips = deer_like_clips(m, Q, (1.35, 1.3), (2.0, 3.2), (3.2, 8.), dict(x=.62, z=.03, head=28., pitch=5., dz=-.03))
    for c in m.clips:
        if c.name == 'run': c.note = 'gallop'
    m.locomotion = ['walk', 'trot', 'run']
    return m


# ------------------------------------------------------------------------------------------------ deer stag (red deer male with antlers)
DEER_STAG = scale_spec(DEER, 1.1, 1.1, 1.15)
DEER_STAG['extras'] = [antler_extra((.71, .035, 1.6), [(-.04, .08, .1), (-.12, .17, .25), (-.18, .24, .4), (-.17, .28, .55), (-.12, .27, .65)],
                                    [(1, (.16, .02, .05)), (2, (.13, .03, .08)), (3, (.1, .05, .1)), (4, (.04, .06, .1)), (5, (-.02, .03, .09))], .03, .014, rt=.015),
                       mane_extra(.05, .06, s0=.1, s1=.85)]


@register('deer_stag')
def make_deer_stag():
    Q = DEER_STAG; m = build_quadruped('deer_stag', Q)
    m.variants = ['red_deer', 'white_tailed', 'fallow', 'roe_winter']
    m.colour = deer_colour
    m.clips = deer_like_clips(m, Q, (1.45, 1.4), (2.1, 3.2), (3.7, 9.), dict(x=.68, z=.03, head=28., pitch=5., dz=-.03))
    m.locomotion = ['walk', 'trot', 'run']
    return m


# ------------------------------------------------------------------------------------------------ zebu cattle (hump, dewlap, drooping ears)
ZEBU = dict(CATTLE)
ZEBU['trunk'] = [(r[0], r[1], r[2], r[3] * .9, r[4], r[5]) for r in CATTLE['trunk']]
ZEBU['ears'] = dict(pts=[(1.06, .09, 1.33), (1.06, .16, 1.31), (1.055, .22, 1.25), (1.05, .25, 1.18)],
                    sec=[(.035, .012, .012), (.06, .012, .012), (.055, .01, .01), (.02, .006, .006)], ref=(1, 0, 0))


def _dewlap(m):
    nk = next(p for p in m.parts if p.name == 'neck')
    ss = np.linspace(.05, .85, 6); c = nk.curve.pos(ss); t, side, up = nk.frames(ss); sec = nk.section(ss)
    pts = c - up * (sec[:, 2:3] * .75)
    hang = np.array([.06, .16, .2, .16, .1, .03])
    pts = pts - np.array([[0, 0, h * .55] for h in hang])
    m.add(Part('dewlap', 'dewlap', pts, [(.025, h * .6, h * .6) for h in hang], rings=12, around=8, skin=neck_chain(m), ref=(0, 1, 0), tex=.8))


ZEBU['extras'] = [hump_extra([(.32, 1.4), (.42, 1.46), (.52, 1.47), (.62, 1.42)], [(.06, .05, .08), (.13, .16, .1), (.13, .15, .1), (.05, .04, .08)], bone='chest'),
                  _dewlap, horn_extra((1.05, .08, 1.42), [(-.01, .04, .06), (.0, .06, .12)], .03, .012, rings=5)]


@register('cattle_zebu')
def make_zebu():
    Q = ZEBU; m = build_quadruped('cattle_zebu', Q)
    m.variants = ['white', 'light_grey', 'red_brown']
    m.colour = zebu_colour
    hooves = dict(alpha_sw=dict(F=90., H=60.), alpha_off=dict(F=30., H=25.))
    G = dict(walk=(16, gait('walk', 1.5, 1.15, **hooves, lift=dict(F=.11, H=.09), neck=[2, 0, 0, 0], tail_y=(4., 0., 1), nod=(3., .15, 2))),
             trot=(12, gait('trot', 2.1, 2.8, **hooves, lift=dict(F=.15, H=.12), neck=[4, 0, 0, 0], tail_pitch=10.)))
    m.clips = ungulate_clips(m, Q, G, idle=dict(swish=30., turn=12., ear=15.), graze=dict(x=1.02, z=.035, head=20., pitch=5.),
                             lie=dict(dz=-.85, fx=-.5, fz=.1, hx=.75, hz=.06, fd=95., fa=100., ha=30., hd=-100., hside=(1.8, 1.), roll=10., snap=('trunk', 'leg')))
    m.locomotion = ['walk', 'trot']
    return m


def zebu_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'white': '#d9d4ca', 'light_grey': '#a9a7a2', 'red_brown': '#7a4026'}[variant]
    col = mammal_base(ctx, coat)
    if variant != 'red_brown':
        put(col, kmask(ctx, 'hump', 'neck') & (N[:, 2] > -.2), '#5a5856', .45 if variant == 'light_grey' else .25)
        put(col, kmask(ctx, 'head'), '#7a7874', smooth((s - .5) / .3) * .3)
    col = finish_fur(ctx, col, 3., .06)
    put(col, kmask(ctx, 'head'), '#2a2524', smooth((s - .9) / .04) * smooth((N[:, 0] + .2) / .3))
    put(col, kmask(ctx, 'tail') & (s > .78), '#151312', .8)
    put(col, kmask(ctx, 'horn'), '#3a3430')
    col = hoof_colour(ctx, col, '#2a2420')
    col = eye_colour(ctx, col, iris='#2a1a10', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ wildebeest (blue wildebeest, 1.3 m, sloping back)
WILDEBEEST = scale_spec(CATTLE, .88, .93, .74)
WILDEBEEST['trunk'] = [(r[0], r[1] - .12 * smooth(-r[0] / .7), r[2] - .03 * smooth(-r[0] / .7), r[3], r[4] - .06 * smooth(-r[0] / .7), r[5])
                       for r in WILDEBEEST['trunk']]
WILDEBEEST['trunk'] = [(r[0], r[1] - .07 * smooth(-r[0] / .7), r[2], r[3], r[4] - .03 * smooth(-r[0] / .7), r[5]) for r in WILDEBEEST['trunk']]
_wh = dict(WILDEBEEST['legs']['H'])
_wh['pts'] = [(nm, (p[0], p[1] - {'top': .2, 'J0': .14, 'm01': .08}.get(nm, 0.)) + tuple(p[2:]), r) for nm, p, r in _wh['pts']]
WILDEBEEST['legs'] = dict(WILDEBEEST['legs'], H=_wh)
WILDEBEEST['tail_pts'] = [(p[0], p[1] - .19) for p in WILDEBEEST['tail_pts']]
WILDEBEEST['lumbar'] = (WILDEBEEST['lumbar'][0], WILDEBEEST['lumbar'][1] - .12)
WILDEBEEST['extras'] = [horn_extra((.94, .06, 1.32), [(.0, .1, -.01), (.01, .18, -.04), (.05, .25, .02), (.05, .26, .1)], .035, .01, rings=10),
                        mane_extra(.07, .03, upright=True, s0=.05, s1=.95),
                        beard_extra([(.9, 1.05), (.86, .98), (.82, .92), (.76, .86)], [(.02, .05, .03), (.03, .07, .05), (.03, .07, .05), (.01, .02, .02)])]


@register('wildebeest')
def make_wildebeest():
    Q = WILDEBEEST; m = build_quadruped('wildebeest', Q)
    m.variants = ['blue', 'black_white_tailed', 'pale_brindle']
    m.colour = wildebeest_colour
    hooves = dict(alpha_sw=dict(F=95., H=65.), alpha_off=dict(F=30., H=25.))
    G = dict(walk=(16, gait('walk', 1.4, 1.3, **hooves, lift=dict(F=.1, H=.08), neck=[2, 0, 0, 0], nod=(4., .15, 2))),
             trot=(12, gait('trot', 2.0, 3.2, **hooves, lift=dict(F=.14, H=.11), neck=[4, 0, 0, 0])),
             run=(12, gait('tgallop', 3.6, 9., lift=dict(F=.22, H=.16), neck=[8, 0, 2, 0], dz=-.05, tail_pitch=20.)))
    m.clips = ungulate_clips(m, Q, G, idle=dict(swish=40., turn=12., ear=20.), graze=dict(x=.9, z=.035, head=20., pitch=5.))
    m.locomotion = ['walk', 'trot', 'run']
    return m


def wildebeest_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'blue': '#5e5f62', 'black_white_tailed': '#2c2826', 'pale_brindle': '#7a7066'}[variant]
    col = mammal_base(ctx, coat)
    bands = .5 + .5 * np.sin(P[:, 0] * 55 + 2 * fbm(P, 4., 2, 151))
    put(col, kmask(ctx, 'trunk', 'neck') & (P[:, 0] > -.1), '#2a2826', smooth((bands - .6) / .2) * .6)
    put(col, kmask(ctx, 'head'), '#1e1c1b', smooth((s - .3) / .2) * .8)
    put(col, kmask(ctx, 'mane', 'beard', 'tail'), '#151413' if variant != 'black_white_tailed' else '#151413')
    if variant == 'black_white_tailed':
        put(col, kmask(ctx, 'tail') & (s > .3), '#d8d4cc')
        put(col, kmask(ctx, 'beard'), '#d8d4cc', .8)
    put(col, kmask(ctx, 'leg') & (P[:, 2] < .4), '#3a3632', .5)
    col = finish_fur(ctx, col, 2., .07)
    put(col, kmask(ctx, 'horn'), '#2a2622')
    col = hoof_colour(ctx, col, '#1a1816')
    col = eye_colour(ctx, col, iris='#1a1210', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ domestic cat (25 cm shoulder)
CAT = scale_spec(DOG, .5, .455, .45)
CAT['head_pts'] = [(.158, .3), (.178, .312), (.203, .308), (.222, .296), (.236, .287), (.244, .282)]
CAT['head_sec'] = [(.02, .018, .02), (.031, .029, .03), (.031, .026, .03), (.022, .018, .022), (.014, .012, .014), (.006, .005, .006)]
CAT['eye'] = (.214, .018, .304, .0065)
CAT['ears'] = dict(pts=[(.183, .017, .325), (.181, .021, .342), (.179, .025, .357)], sec=[(.013, .003, .003), (.008, .0025, .0025), (.0015, .001, .001)], ref=(0, 1, 0))
CAT['tail_pts'] = [(-.168, .222), (-.2, .232), (-.235, .26), (-.252, .31), (-.256, .36), (-.25, .4)]
CAT['tail_sec'] = [(.013, .013, .013), (.011, .011, .011), (.01, .01, .01), (.009, .009, .009), (.008, .008, .008), (.004, .004, .004)]


@register('cat')
def make_cat():
    Q = CAT; m = build_quadruped('cat', Q)
    m.size_class = 'small'
    m.variants = ['tabby', 'black', 'ginger', 'white', 'grey', 'calico']
    m.colour = cat_colour
    k = .455
    paws = dict(alpha_sw=dict(F=55., H=45.), alpha_off=dict(F=30., H=28.))
    walk = gait('walk', .36, .45, **paws, lift=dict(F=.025, H=.022), neck=[-2, 2, 4], tail_pitch=0., tail_y=(5., 0., 1))
    trot = gait('trot', .55, 1.2, **paws, lift=dict(F=.035, H=.03), neck=[2, 2, 2], tail_pitch=5., dz=-.005)

    def stand(p):
        s = math.sin(2 * math.pi * p)
        tail = [(0., 6. * s * (.3 + .7 * i / 4)) for i in range(len(m.tail_bones))]
        return quad_pose(m, neck=[0, 0, 3 * s], neck_yaw=10 * s, tail=tail, ears=(0., 15 * max(0., math.sin(4 * math.pi * p)) ** 3))

    def sit(kk):
        legs = {}
        for key, lg in m.legs.items():
            if key[1] == 'H': legs[key] = dict(toe=lg.T + np.array([.13 * k / .455 * .45, 0, 0]), alpha=0., delta=deg(-82))
            else: legs[key] = dict(toe=lg.T + np.array([-.01, 0, 0]), alpha=0.)
        return quad_pose(m, pitch=-30., dz=-.07, legs=legs, neck=[-14, -4, 25], tail=[(60., 25.), (10, 15), (5, 15), (0, 10), (0, 10)],
                         snap=dict(kinds=('trunk', 'tail', 'leg', 'paw'), z=.0))
    m.clips = [Clip('stand', 'time', 8, stand, rate=.5, note='idle: tail tip flick, head turn, ear twitch'), quad_gait_clip(m, 'walk', 16, walk),
               quad_gait_clip(m, 'trot', 12, trot), Clip('sit', 'pose', 1, sit)]
    m.locomotion = ['walk', 'trot']
    return m


def cat_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'tabby': '#7a6e5e', 'black': '#151413', 'ginger': '#c07a3a', 'white': '#dedbd3', 'grey': '#6e6e70', 'calico': '#e0dbd0'}[variant]
    col = mammal_base(ctx, coat, belly={'tabby': '#b8ab96', 'black': '#1e1c1b', 'ginger': '#d9a874', 'white': '#e3e0d8', 'grey': '#8a8a8c', 'calico': '#e6e2d8'}[variant],
                      belly_amt=.7)
    if variant in ('tabby', 'ginger'):
        ph = np.where(np.isin(ctx.kind, ['leg', 'tail']), P[:, 2] * 180, P[:, 0] * 150 + 1.5 * fbm(P, 30., 2, 161))
        ph = np.where(ctx.kind == 'tail', s * 14., ph)
        st = .5 + .5 * np.sin(ph * 2)
        put(col, np.ones(ctx.n, bool) & ~kmask(ctx, 'eye'), '#2a221a' if variant == 'tabby' else '#8a4a1c', smooth((st - .62) / .12) * .5 * (1 - smooth((np.clip(-N[:, 2], 0, 1) - .4) / .3)))
    if variant == 'calico':
        F1, F2, ID = worley(P, 30., 171)
        put(col, kmask(ctx, 'trunk', 'neck', 'head', 'tail', 'leg') & (N[:, 2] > -.4), '#c47a36', smooth((.45 - F1) / .06) * (ID < .4))
        put(col, kmask(ctx, 'trunk', 'neck', 'head', 'tail', 'leg') & (N[:, 2] > -.4), '#1c1a19', smooth((.45 - F1) / .06) * (ID > .7))
    col = finish_fur(ctx, col, .6, .1)
    head = kmask(ctx, 'head')
    put(col, head, '#c58a8a' if variant not in ('black', 'grey') else '#2a2625', smooth((s - .93) / .03) * smooth((N[:, 0] - .2) / .3))
    put(col, kmask(ctx, 'ear') & (N[:, 0] > .3), '#b88e86', .4)
    put(col, kmask(ctx, 'paw') & (N[:, 2] < -.5), '#3a2a2a' if variant in ('black', 'tabby', 'grey') else '#b8807c')
    col = eye_colour(ctx, col, iris='#9a9a2a', pupil_frac=.3)
    return col


# ------------------------------------------------------------------------------------------------ kangaroo (red / grey kangaroo, 1.5 m standing upright)
KANGAROO = dict(
    tile=1024, size_class='small',
    com=(-.02, .62), lumbar=(-.12, .6), thoracic=(.05, .95),
    trunk_pts=[(-.26, .5), (-.17, .6), (-.07, .78), (.03, .96), (.08, 1.08), (.1, 1.15)],
    trunk_sec=[(.1, .12, .12), (.165, .16, .18), (.15, .12, .16), (.125, .095, .13), (.1, .075, .09), (.065, .05, .055)],
    trunk_rings=26, trunk_around=24,
    neck_joints=[(.08, 1.1), (.13, 1.24), (.155, 1.33)],
    neck_pts=[(.06, 1.06), (.11, 1.18), (.14, 1.28), (.16, 1.35)],
    neck_sec=[(.07, .07, .075), (.055, .055, .06), (.045, .045, .05), (.042, .042, .042)],
    head_pts=[(.12, 1.41), (.165, 1.425), (.225, 1.4), (.28, 1.365), (.315, 1.345), (.332, 1.337)],
    head_sec=[(.045, .045, .045), (.06, .055, .055), (.05, .04, .05), (.035, .03, .036), (.025, .022, .026), (.012, .011, .013)],
    eye=(.205, .048, 1.425, .013),
    ears=dict(pts=[(.14, .035, 1.47), (.13, .045, 1.55), (.12, .052, 1.62), (.117, .054, 1.645)],
              sec=[(.028, .006, .006), (.034, .006, .006), (.02, .004, .004), (.004, .002, .002)], ref=(0, 1, 0)),
    tail_pts=[(-.19, .53), (-.36, .29), (-.56, .12), (-.8, .05), (-1.0, .04), (-1.14, .04)],
    tail_sec=[(.1, .1, .1), (.08, .08, .08), (.06, .06, .058), (.045, .045, .042), (.03, .03, .028), (.012, .012, .011)], tail_bones=5,
    legs=dict(
        F=dict(y=.1, scap=(.05, 1.05), T=(.235, .66),
               pts=[('top', (.06, 1.0, -.03), (.035, .04, .04)), ('J0', (.11, .97, -.01), (.035, .035, .035)), ('m01', (.1, .9), (.03, .03, .03)),
                    ('J1', (.08, .82), (.022, .024, .024)), ('m12', (.13, .76), (.018, .02, .02)), ('J2', (.18, .7), (.014, .015, .015)),
                    ('J3', (.205, .685), (.013, .013, .013)), ('end', (.235, .67), (.007, .007, .007))], blend=[.03, .02, .015, .01], rings=16, around=10),
        H=dict(y=.12, T=(.27, 0.),
               pts=[('top', (-.16, .63, -.04), (.1, .12, .12)), ('J0', (-.12, .55, -.02), (.11, .13, .13)), ('m01', (-.03, .47), (.1, .12, .1)),
                    ('J1', (.08, .38), (.06, .06, .07)), ('m12', (-.04, .22), (.045, .045, .05)), ('J2', (-.15, .055), (.035, .035, .04)),
                    ('mc', (0., .045), (.03, .03, .03)), ('J3', (.15, .03), (.025, .025, .025)), ('end', (.26, .018), (.016, .016, .016))],
               blend=[.06, .04, .03, .02], rings=22, around=12)),
)


@register('kangaroo')
def make_kangaroo():
    Q = KANGAROO; m = build_quadruped('kangaroo', Q)
    m.variants = ['red', 'eastern_grey', 'western_grey']
    m.colour = kangaroo_colour
    nt = len(m.tail_bones)
    arm_tuck = {k: dict(toe=lg.T + np.array([-.04, 0, .05]), alpha=0.) for k, lg in m.legs.items() if k[1] == 'F'}

    def stand(p):
        s = math.sin(2 * math.pi * p)
        legs = dict(arm_tuck); legs.update({k: dict(toe=lg.T.copy(), alpha=0.) for k, lg in m.legs.items() if k[1] == 'H'})
        return quad_pose(m, legs=legs, neck=[0, 0, 4 * s], neck_yaw=18 * s, ears=(0., 20 * max(0., math.sin(4 * math.pi * p)) ** 3), dz=.004 * s)

    stride, duty = 2.4, .36

    def hop(p):  # both hind feet together; airborne phase lifts the body; tail counterbalances; arms tucked
        dx, dz, al, st = foot_cycle(p, duty, stride, 0., deg(35), deg(60), .3)
        air = 0. if st else math.sin(math.pi * (p - duty) / (1 - duty))
        lift = .22 * air
        crouch = .1 * math.sin(math.pi * p / duty) if st else 0.
        legs = {}
        for k, lg in m.legs.items():
            if k[1] == 'H':
                legs[k] = dict(toe=lg.T + np.array([dx + .1, 0, lift * .9]), alpha=al if st else deg(40) * air,
                               delta=deg(28) if st else deg(28 + 30 * air))
        body_p = 32. - 8. * air
        for k, lg in arm_tuck.items():  # arms move with the body: targets relative to the pitched chest
            C = _xz(Q['com']); Rb = Ry(deg(body_p))
            legs[k] = dict(toe=C + Rb @ (lg['toe'] - C) + np.array([0, 0, lift - crouch - .1]), alpha=0.)
        tail = [(-12. + 18 * air, 0.)] + [(3. * (1 - 2 * air), 0.)] * (nt - 1)
        return quad_pose(m, pitch=body_p, dz=lift - crouch - .05, dx=-.08, legs=legs, neck=[-20, -8, -4], tail=tail, ears=(-15., 0.), auto=True)

    def crawl_legs(p):
        legs = {}
        for k, lg in m.legs.items():
            if k[1] == 'H':
                u = p % 1; dxh, dzh, alh, sth = foot_cycle(u, .55, .7, .08, deg(20), deg(45), .2)
                legs[k] = dict(toe=lg.T + np.array([dxh - .05, 0, dzh]), alpha=alh)
            else:
                u = (p - .5) % 1; dxf, dzf, alf, stf = foot_cycle(u, .55, .7, .05, deg(15), deg(30), .2)
                legs[k] = dict(toe=np.array([.4 + dxf, lg.T[1] * 1.1, dzf]), alpha=alf)
        return legs

    def crawl(p):  # pentapedal walk: arms + tail support while the hind feet swing forward together
        legs = crawl_legs(p)
        tail = [(-44., 0.)] + [(5., 0.)] * (nt - 1)
        return quad_pose(m, pitch=66., dz=-.34 + .02 * math.sin(2 * math.pi * p), legs=legs, neck=[-30, -15, 0], tail=tail, auto=True)

    def graze(p):
        s = math.sin(2 * math.pi * p)
        legs = crawl_legs(.25)
        for k in legs: legs[k] = dict(toe=np.array([legs[k]['toe'][0], legs[k]['toe'][1], 0.]), alpha=0.)
        tail = [(-44., 0.)] + [(5., 0.)] * (nt - 1)
        return quad_pose(m, pitch=66., dz=-.34, legs=legs, target=(.62 + .02 * s, .03), head_pitch=45., neck_yaw=8 * s, tail=tail, auto=True)
    m.clips = [Clip('stand', 'time', 8, stand, rate=.3, note='upright alert: head turns, ear twitches'),
               Clip('hop', 'distance', 10, hop, stride=stride, speed=6.0, note='both hind feet together; airborne phase lifts the body'),
               Clip('crawl', 'distance', 12, crawl, stride=.7, speed=.6, note='slow pentapedal walk (arms + tail support, hind feet swing together)'),
               Clip('graze', 'time', 8, graze, rate=.4, note='crouched on arms + tail, muzzle at the ground')]
    m.locomotion = ['hop', 'crawl']
    return m


def kangaroo_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'red': '#9a5232', 'eastern_grey': '#7e7468', 'western_grey': '#6a5546'}[variant]
    belly = {'red': '#d6c2a8', 'eastern_grey': '#cfc6b8', 'western_grey': '#b8a594'}[variant]
    col = mammal_base(ctx, coat)
    front = (N[:, 0] > .35) & kmask(ctx, 'trunk', 'neck')
    put(col, front, belly, .75)
    put(col, kmask(ctx, 'leg') & (np.sign(N[:, 1]) != np.sign(P[:, 1])), belly, .4)
    put(col, kmask(ctx, 'tail') & (N[:, 2] < -.3), belly, .5)
    put(col, kmask(ctx, 'tail'), '#2a2420', smooth((s - .85) / .1) * (.8 if variant != 'red' else .3))
    head = kmask(ctx, 'head')
    put(col, head & (N[:, 2] < -.2), belly, .5)
    put(col, head, '#1c1918', smooth((s - .88) / .06) * smooth((N[:, 0] + .1) / .3))
    put(col, kmask(ctx, 'leg') & (P[:, 2] < .08), '#2a221c', .6)  # dark feet
    put(col, kmask(ctx, 'leg') & (ctx.name == 'leg_LF') | (ctx.name == 'leg_RF'), '#3a2a20', smooth((s - .75) / .1) * .7)
    put(col, kmask(ctx, 'ear') & (N[:, 0] > .3), '#d6c8b8', .5)
    col = finish_fur(ctx, col, 1., .08)
    col = eye_colour(ctx, col, iris='#1a1210', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ monkey (macaque-like, 55 cm head + body)
def _hand(cx, cz, ln, w, h):
    return dict(pts=[(cx - ln * .5, cz), (cx - ln * .2, cz), (cx + ln * .25, cz - h * .1), (cx + ln * .5, cz - h * .4)],
                sec=[(w * .6, h * .7, h), (w, h, h), (w * .95, h * .8, h), (w * .5, h * .4, h * .55)])


MONKEY = dict(
    tile=1024, size_class='small',
    com=(0., .34), lumbar=(-.1, .37), thoracic=(.08, .36),
    trunk=[(-.24, .39, .33, .03, .36, 2.2), (-.21, .42, .29, .07, .355, 2.3), (-.15, .425, .27, .085, .35, 2.3), (-.06, .41, .28, .08, .345, 2.3),
           (.04, .405, .27, .085, .34, 2.3), (.12, .41, .26, .09, .34, 2.3), (.18, .4, .27, .085, .34, 2.2), (.22, .37, .3, .06, .335, 2.1),
           (.24, .345, .32, .03, .335, 2.)],
    neck_joints=[(.17, .355), (.22, .385), (.255, .405)],
    neck_pts=[(.15, .35), (.2, .375), (.24, .4), (.265, .415)],
    neck_sec=[(.05, .05, .05), (.042, .042, .042), (.036, .036, .036), (.033, .033, .033)],
    head_pts=[(.235, .435), (.265, .448), (.305, .444), (.332, .43), (.348, .415), (.355, .405)],
    head_sec=[(.03, .03, .03), (.05, .05, .045), (.048, .045, .045), (.036, .032, .036), (.025, .021, .026), (.012, .01, .012)],
    eye=(.328, .018, .438, .007),
    ears=dict(pts=[(.282, .044, .441), (.281, .053, .446), (.28, .056, .448)], sec=[(.012, .003, .003), (.01, .003, .003), (.003, .002, .002)], ref=(1, 0, 0)),
    tail_pts=[(-.22, .38), (-.28, .39), (-.34, .37), (-.39, .33), (-.42, .27), (-.43, .2)],
    tail_sec=[(.018, .018, .018), (.015, .015, .015), (.013, .013, .013), (.011, .011, .011), (.009, .009, .009), (.004, .004, .004)],
    legs=dict(
        F=dict(y=.07, scap=(.13, .38), T=(.215, 0.),
               pts=[('top', (.14, .37, -.02), (.035, .04, .04)), ('J0', (.17, .33), (.033, .034, .034)), ('m01', (.15, .27), (.028, .03, .03)),
                    ('J1', (.12, .22), (.022, .024, .026)), ('m12', (.135, .13), (.02, .022, .02)), ('J2', (.15, .035), (.016, .016, .016)),
                    ('J3', (.185, .012), (.012, .012, .012)), ('end', (.19, .01), (.01, .01, .01))],
               paw=_hand(.18, .011, .065, .022, .011), blend=[.03, .025, .02, .012]),
        H=dict(y=.07, T=(-.03, 0.),
               pts=[('top', (-.16, .38, -.02), (.05, .06, .06)), ('J0', (-.15, .35), (.05, .055, .055)), ('m01', (-.1, .3), (.045, .05, .05)),
                    ('J1', (-.05, .24), (.03, .032, .035)), ('m12', (-.1, .15), (.025, .026, .03)), ('J2', (-.15, .05), (.018, .018, .02)),
                    ('J3', (-.07, .014), (.014, .014, .014)), ('end', (-.06, .012), (.012, .012, .012))],
               paw=_hand(-.085, .012, .11, .024, .012), blend=[.04, .03, .02, .012])),
)


@register('monkey')
def make_monkey():
    Q = MONKEY; m = build_quadruped('monkey', Q)
    m.variants = ['rhesus_brown', 'long_tailed_grey', 'japanese_pale']
    m.colour = monkey_colour
    paws = dict(alpha_sw=dict(F=40., H=40.), alpha_off=dict(F=25., H=30.))
    walk = gait('walk', .55, .9, **paws, off=dict(LH=0., RF=.25, RH=.5, LF=.75), lift=dict(F=.04, H=.04), neck=[-6, 4, 6], tail_pitch=-5., tail_y=(6., 0., 1),
                note='diagonal-sequence walk (primate)')
    run = gait('gallop', 1.0, 3.2, alpha_sw=dict(F=55., H=55.), lift=dict(F=.06, H=.06), neck=[0, 4, 6], tail_pitch=10., dz=-.01)

    def sit(p):  # seated on the haunches, body upright; right hand brings food from the ground to the mouth
        s = math.sin(2 * math.pi * p)
        legs = {}
        for key, lg in m.legs.items():
            if key[1] == 'H': legs[key] = dict(toe=lg.T + np.array([.2, np.sign(lg.T[1]) * .03, 0]), alpha=0., delta=deg(-10))
        k_ = float(smooth(.5 - .5 * math.cos(2 * math.pi * p)))
        legs['LF'] = dict(toe=np.array([.2, .09, .005]), alpha=0.)
        legs['RF'] = dict(toe=np.array([.2 - .05 * k_, -.07, .005 + .38 * k_]), alpha=deg(30) * k_)
        return quad_pose(m, pitch=-62., dz=-.06, legs=legs, neck=[12, 15, 30 + 6 * k_], neck_yaw=10 * s, tail=[(55., 0.), (25, 10), (15, 10), (5, 5), (0, 5)],
                         snap=dict(kinds=('trunk',), z=.01))
    m.clips = [Clip('stand', 'pose', 1, lambda k: quad_pose(m, neck=[-6, 4, 6], tail=[(-5., 0.)] * len(m.tail_bones))),
               quad_gait_clip(m, 'walk', 12, walk), quad_gait_clip(m, 'run', 12, run),
               Clip('sit', 'time', 8, sit, rate=.25, legs_check=False, note='seated idle: hand to mouth (feeding), look around')]
    m.locomotion = ['walk', 'run']
    return m


def monkey_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'rhesus_brown': '#8a7258', 'long_tailed_grey': '#7a7466', 'japanese_pale': '#a69a8a'}[variant]
    col = mammal_base(ctx, coat, belly='#c2b6a4', belly_amt=.6)
    if variant == 'rhesus_brown':
        put(col, kmask(ctx, 'trunk') & (P[:, 0] < -.05), '#a87a4c', .5)  # orange-ish hindquarters
    head = kmask(ctx, 'head')
    face = head & (N[:, 0] > .25) & (s > .35)
    put(col, face, '#c48a7c' if variant != 'long_tailed_grey' else '#a87e70', .9)
    put(col, kmask(ctx, 'ear'), '#b08070', .8)
    put(col, kmask(ctx, 'paw'), '#4a3c34', .85)
    put(col, kmask(ctx, 'leg') & (P[:, 2] < .05), '#4a3c34', .6)
    col = finish_fur(ctx, col, .8, .1)
    col = eye_colour(ctx, col, iris='#5a3a1a', pupil_frac=.5)
    return col


# ------------------------------------------------------------------------------------------------ heron (grey heron 95 cm tall; white egret tile)
HERON = dict(
    tile=512, tilt=28, body_c=(-.02, .63), body_len=.3, body_w=.12, body_d=.13, tail_t=.008, feather_t=.004,
    neck_base=(.3, .38), neck_r=(.034, .018), neck_s=((.04, 0, .06), (-.03, 0, .02)), neck_rings=14,
    head_c=(.14, .9), head_r=.022, head_len=.07, head_pitch=-4,
    bill_len=.125, bill_w=.009, bill_d=.016, bill_droop=4, bill_z=-.15, bill_prof=((1., .55, .55), (.7, .45, .42), (.45, .3, .3), (.1, .08, .08)),
    eye_r=.0045, eye_fwd=.15, eye_out=.78, eye_up=.15,
    tail_base=(.42, .2), tail_droop=30, tail_len=.15, tail_w0=.05, tail_w1=.1, tail_n=6, tail_round=.15,
    shoulder=(.07, .045, .7), hum=.15, fore=.2, hand=.14, semispan=.875, covert_chord=(.18, .16, .13, .085), wing_t=.02,
    sec_n=6, sec_len=.21, sec_w=.07, prim_n=7, prim_w=.07, tip_back=.06, p10_short=.2, tip_round=.45, tip_bulge=.03, emarg=.3, emarg_n=4,
    fold=dict(hum=(-.6, .1, -.6), fore=(.97, -.05, .35), fore_n=(0, 1, -.05), hand=(-1, -.05, .15), hand_n=(0, 1, .3), sec=(-1, 0, .25), sec_n=(0, 1, .45),
              prim=(-1, -.05, .15), prim_n=(0, 1, .35)),
    hip=(-.04, .045, .58), foot_y=.06, foot_x=.0, femur=.13, tibia=.25, tarsus=.17, tarsus_angle=4, toe=.1, toe_r=.005, leg_r=.0065, thigh_r=.022,
    feather_to=.35, hind_toe_len=.6, tuck_back=1.2, tuck_alpha=10,
    walk_stride=.48, walk_speed=.3, walk_lift=.06, head_bob=False, walk_head_amp=.015, walk_roll=3., walk_duty=.66,
    flap_hz=2.2, flap_up=45., flap_down=-40., up_elbow=30., up_wrist=40., glide_elev=4., glide_spread=1.3,
    strike_x=.34, strike_rate=.6,
)


@register('heron')
def make_heron():
    S = HERON; m = build_bird('heron', S)
    m.variants = ['grey_heron', 'great_egret', 'little_egret']
    m.clips = bird_clips(m, S, dict(stand=1, walk=16, strike=8, flap=16, glide=2))
    for c in m.clips:
        if c.name == 'walk': c.note = 'slow stalking walk'
        if c.name == 'strike': c.note = 'neck shoots forward-down to the water surface and back'
        if c.name in ('flap', 'glide'): c.note = (c.note or '') + ' neck retracted, legs trailing'
    m.locomotion = ['walk', 'flap', 'glide']
    m.colour = heron_colour
    return m


def heron_colour(ctx, variant):
    if variant == 'grey_heron':
        c = dict(belly='#d6d5d0', back='#8e939a', head='#e2e1dc', crown='#1c1c1e', foreneck='#d9d8d2', nape='#c9c9c6', cov='#8a9098', sec='#5e636a',
                 prim='#24252a', under='#7e848c', tail='#868c94', bill='#c9a53c', legs='#8a7a4a', thigh='#c9c8c2', thigh_bare=.5)
    else:
        c = dict(belly='#e4e3de', back='#e2e1dc', head='#e6e5e0', cov='#e2e1dc', sec='#dddcd6', prim='#dcdbd5', under='#e0dfda', tail='#e0dfda',
                 bill='#d4ac2c' if variant == 'great_egret' else '#1e1e1e', legs='#1c1c1c', thigh='#e0dfda', thigh_bare=.5)
    col, r = bird_paint(ctx, c)
    if variant == 'grey_heron':
        put(col, r['foreneck'], '#3a3a40', (np.abs(ctx.P[:, 1]) < .006) * .8)  # black streaks down the foreneck
        hc = ctx.model.markers['head_c'][1]
        put(col, r['head'] & (np.abs(ctx.P[:, 2] - hc[2] - .004) < .006) & (ctx.P[:, 0] < hc[0] + .01), '#1c1c1e', .9)  # black eyebrow stripe
        put(col, r['back'] & (np.abs(ctx.P[:, 1]) > .03) & (r['along'] > .2), '#2a2a2e', .5)  # black shoulder patch
    if variant == 'little_egret':
        put(col, kmask(ctx, 'toe'), '#c9b23a')
    col = plumage_detail(ctx, col, r, .015, .07)
    col = eye_colour(ctx, col, iris='#d9c44a', pupil_frac=.45)
    return col
