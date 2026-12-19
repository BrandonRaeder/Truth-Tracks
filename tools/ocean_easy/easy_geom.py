"""MIT. Geometry helpers for the easy dual-channel ocean set (pure numpy, no dataset I/O).

Conventions: scene ENU metres about the scene origin; ground plane z = 0; frame grid north-up, row 0 = north, pixel centres at
integer (col, row): east = x0 + col * pix, north = y0 - row * pix. Line-of-sight velocity is positive when the target recedes.
"""
import math
import numpy as np

SIZE_CLASSES = ['small_under_15m', 'boat_15_40m', 'medium_40_100m', 'large_100_200m', 'very_large_200m_plus']


def size_class(L):
    return SIZE_CLASSES[int(np.searchsorted([15, 40, 100, 200], L, side='right'))]


def look(sat, p=None):
    """u: ground unit vector radar -> point, a: iso-range unit vector (u rotated +90 deg: (-u_n, u_e)), graze (rad), slant range,
    los: 3-D unit vector radar -> point."""
    p = np.zeros(3) if p is None else np.asarray(p, float)
    d = p - sat
    r = np.linalg.norm(d)
    u = d[:2] / np.linalg.norm(d[:2])
    return u, np.array([-u[1], u[0]]), math.asin(-d[2] / r), r, d / r


def apparent(sat, satv, p, v):
    """Ground point (e, n) with the same range and range rate as a target at ENU p moving with ENU velocity v, seen from a
    radar at sat with velocity satv: where the target is imaged by a stationary-scene backprojection."""
    p = np.asarray(p, float)
    v = np.asarray(v, float)
    d0 = p - sat
    r0 = np.linalg.norm(d0)
    rd0 = (v - satv) @ (d0 / r0)

    def f(q):
        d = np.array([q[0], q[1], 0.0]) - sat
        r = np.linalg.norm(d)
        return np.array([r - r0, (-satv) @ (d / r) - rd0])
    q = np.array(p[:2], float)
    for _ in range(40):
        F = f(q)
        J = np.zeros((2, 2))
        for i in range(2):
            dq = np.zeros(2)
            dq[i] = 0.5
            J[:, i] = (f(q + dq) - F) / 0.5
        st = np.linalg.solve(J, -F)
        q = q + st
        if np.abs(st).max() < 1e-6:
            break
    return q


def shift_per_mps(sat, satv, p=None):
    """ENU (e, n) image displacement per 1 m/s of line-of-sight velocity (+ receding) for a target at p (default scene centre)."""
    p = np.zeros(3) if p is None else np.asarray(p, float)
    u, a, gr, r, los = look(sat, p)
    q0 = apparent(sat, satv, p, np.zeros(3))
    dv = np.array([u[0], u[1], 0.0])
    q1 = apparent(sat, satv, p, dv)
    return (q1 - q0) / (dv @ los)


def half_width(x, L, B):
    """waterline half-breadth of the parametric hull at body x (stern -L/2 .. bow +L/2); same outline as the scatterer model"""
    u = (np.asarray(x, float) + L / 2) / L
    w = np.where(u > 0.7, np.sqrt(np.clip(1 - ((u - 0.7) / 0.3) ** 2, 0, 1)), 1.0)
    w = np.where(u < 0.08, 0.7 + 0.3 * u / 0.08, w)
    w = np.where((u < 0) | (u > 1), 0.0, w)
    return 0.5 * B * w


def outline_body(L, B, n=14):
    """closed plan-view outline polygon in body coordinates (x fwd, y port), counter-clockwise, without repeating the first point"""
    xs = np.concatenate([np.linspace(-L / 2, 0.2 * L, 4), -L / 2 + L * (0.7 + 0.3 * np.sin(np.linspace(0, np.pi / 2, n - 4)))])
    hw = half_width(np.clip(xs, -L / 2, L / 2 - 1e-9), L, B)
    hw[-1] = 0.0
    stbd = np.stack([xs, -hw], 1)
    port = np.stack([xs[::-1], hw[::-1]], 1)
    return np.concatenate([stbd, port[1:]])


def hull_solid(L, B, height, house=None):
    """parametric 3-D hull used for the cast shadow: deck prism at the freeboard over the outline + deckhouse block.
    house: optional dict(x0_frac, len_frac, h_frac, hy_frac) (fractions of L, L, height, B); default aft house."""
    zmax = max(float(height), 1.0)
    fb = float(min(np.clip(0.08 * L, 0.6, 14.0), 0.6 * zmax))
    hp = dict(x0_frac=-0.42, len_frac=0.20, h_frac=0.9, hy_frac=0.35)
    hp.update(house or {})
    hd = hp['h_frac'] * zmax
    house = dict(x0=hp['x0_frac'] * L, x1=(hp['x0_frac'] + hp['len_frac']) * L, hy=hp['hy_frac'] * B, h=hd) if hd > fb + 1.0 else None
    return dict(freeboard=fb, house=house, hmax=max(fb, hd if house else fb))


def body_to_enu(pts_b, pos, heading_vec):
    """2-D body points (x fwd, y port) -> ENU for a ship at pos (e, n) with unit heading vector (e, n)"""
    h = np.asarray(heading_vec, float)
    port = np.array([-h[1], h[0]])
    return np.asarray(pos, float)[None, :2] + np.outer(pts_b[:, 0], h) + np.outer(pts_b[:, 1], port)


def convex_hull(pts):
    pts = np.unique(np.round(np.asarray(pts, float), 4), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in pts[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def poly_mask(poly, E, N):
    """boolean mask of grid points (E, N arrays) inside a polygon (even-odd rule)"""
    x, y = E.ravel(), N.ravel()
    inside = np.zeros(x.shape, bool)
    px, py = poly[:, 0], poly[:, 1]
    j = len(poly) - 1
    for i in range(len(poly)):
        c = ((py[i] > y) != (py[j] > y)) & (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i] + 1e-30) + px[i])
        inside ^= c
        j = i
    return inside.reshape(E.shape)
