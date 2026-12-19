"""MIT. veg3 grass stand colour model (numpy only; used by Blender tools/generate_veg_opaque_v2_blender.py --stand-albedo and
by tools/prepare_crop_scatter_v1.py).

Nadir aggregate radiance of a closed opaque-grass stand of one type, per channel, relative to a white (albedo 1) ground
under the same light (measured in Cycles with the type's own geometry and palettes, blade normals blended to +Z like
M_VegBladeV2):
    L(c, T) = A c + V T + B c T + C c^2
  c = per-instance colour multiplier on the blade palette, T = ground albedo under the stand (the imagery tint, which the
  ground shader paints there); A = single-scatter blade aggregate, V = visible unshadowed ground share, B = blade<->ground
  interreflection, C = blade<->blade interreflection (B, C fitted from renders at several (c, T)).
The instance colour that makes the stand look like its ground tint from altitude solves L(c, T) = T.
"""
import numpy as np


def solve(T, sa, lo=.05, hi=12.):
    """T: (..., 3) linear tint; sa: catalog stand_albedo entry. Returns c (..., 3)."""
    T = np.asarray(T, np.float64)
    A = np.asarray(sa['A'], np.float64); V = float(sa['V'])
    B = np.asarray(sa.get('B', [0, 0, 0]), np.float64); C = np.asarray(sa.get('C', [0, 0, 0]), np.float64)
    a1 = A + B * T
    rhs = T * (1 - V)
    with np.errstate(invalid='ignore', divide='ignore'):
        quad = (-a1 + np.sqrt(np.maximum(a1 * a1 + 4 * C * rhs, 0))) / (2 * C)
        lin = rhs / np.maximum(a1, 1e-6)
    c = np.where(np.abs(C) * lin > 1e-3 * np.maximum(a1, 1e-9), quad, lin)
    c = np.where(np.isfinite(c), c, lin)
    return np.clip(c, lo, hi)


def fit_interreflection(samples, A, V):
    """samples: list of (c[3], T[3], L[3]) with L = aggregate / white ground. Per-channel least squares of the residual
    L - A c - V T on [c T, c^2]."""
    B, C = np.zeros(3), np.zeros(3)
    for k in range(3):
        X = np.array([[s[0][k] * s[1][k], s[0][k] ** 2] for s in samples])
        y = np.array([s[2][k] - A[k] * s[0][k] - V * s[1][k] for s in samples])
        sol, *_ = np.linalg.lstsq(X, y, rcond=None)
        B[k], C[k] = sol
    return B, C
