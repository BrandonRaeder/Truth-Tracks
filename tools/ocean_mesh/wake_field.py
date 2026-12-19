"""MIT. Per-ship Kelvin wave field for one clip, the single source used by the radar sea (mesh_gen.py) and by the Unreal water
(TruthVesselWakes, height texture per ship): linear steady ship waves by FFT (wake_fft.wake_smooth: smooth equivalent hull of the
catalogue length, beam and draft, Cb 0.6, deep water), scaled by C_FIELD = 0.75 from the one full-scale check (wake_check.py), and
limited to the Stokes steepness (slope <= pi / 7 everywhere), with the pressure-patch near field tapered out. The pattern is steady in the ship frame (x forward, y port) at the ship's
mean speed over the clip and is carried rigidly with the ship's pose: turns and speed changes are not propagated into the pattern.

File: <clip work dir>/wake_<ship id>.npz with zeta (ny, nx) float32 metres, x0, y0, dx (ship frame metres), speed, L, B, T.
"""
import math
from pathlib import Path

import numpy as np

C_FIELD = 0.75
SLOPE_MAX = math.pi / 7


def ship_field(L, B, T, U, out=None):
    import wake_fft as W
    if U < 0.5:
        return None
    lam = 2 * math.pi * U * U / 9.81
    dx = float(np.clip(min(lam / 12.0, L / 40.0), 0.25, 4.0))
    trail = min(max(8 * L, 20 * lam), 1500.0)
    n = int(2 ** math.ceil(math.log2(max((trail + 2 * L) / dx, 256))))
    if n > 2048:                            # cap the grid (texture memory in Unreal); coarser spacing for long slow-ship trails
        dx *= n / 2048
        n = 2048
    z, xs, ys, D, (ux, uy, uz) = W.wake_smooth(L, B, T, U, n=n, dx=dx, ahead=min(0.5, (1.5 * L) / (n * dx) + 0.02), with_velocity=True)
    from scipy.ndimage import gaussian_filter
    z = z * C_FIELD
    inside = D > 0
    # the pressure-patch near field (within about half a ship length of the hull) is not the flow around a real hull: taper it out
    # and keep the propagating Kelvin waves (the ferry check at 60 m, 1.7 L, is outside the taper)
    X, Y = np.meshgrid(xs, ys)
    dd = np.sqrt(np.maximum(np.abs(X) - L / 2, 0) ** 2 + np.maximum(np.abs(Y) - B / 2, 0) ** 2)
    tw = np.clip((dd - 0.1 * L) / (0.4 * L), 0, 1)
    tw = (tw * tw * (3 - 2 * tw))
    tw[inside] = 0.0
    z = z * tw
    flim = np.ones_like(z)
    # Stokes steepness limit: no surface slope above pi / 7 (a k of the steepest stable wave). The heights are scaled down by a
    # smooth factor wherever the largest slope within 2 cells exceeds the limit, and this is repeated until the slope field itself
    # obeys the limit (review of 12 Nov: the first version applied one per-cell factor to the heights, and the gradient of that
    # factor left slopes up to 0.8 behind small fast boats).
    from scipy.ndimage import maximum_filter
    for _ in range(40):
        gy, gx = np.gradient(z, dx)
        s = np.sqrt(gx * gx + gy * gy)
        if s.max() <= 1.03 * SLOPE_MAX:
            break
        lim = gaussian_filter(np.minimum(1.0, SLOPE_MAX / np.maximum(maximum_filter(s, 5), 1e-9)), 1.5)
        z = z * lim
        flim = flim * lim
    z = z.astype(np.float32)
    f = (tw * flim).astype(np.float32)
    vel = [(q * C_FIELD * f).astype(np.float32) for q in (ux, uy, uz)]
    for q in vel:
        q[inside] = 0.0                         # under the hull there is no free surface (the hull mesh is there)
    rec = dict(zeta=z, u_fwd=vel[0], u_port=vel[1], w_up=vel[2], x0=float(xs[0]), y0=float(ys[0]), dx=float(dx), speed=float(U), L=float(L), B=float(B), T=float(T), c_field=C_FIELD,
               slope_max=SLOPE_MAX, steepness_limited_share=float((flim < 0.99).mean()), near_field_taper='smoothstep 0.1 L to 0.5 L from the hull box')
    if out:
        np.savez_compressed(out, **rec)
    return rec


class WakeSampler:
    """height and slope of all ships' wake fields at ENU points and time t (cupy)"""

    def __init__(self, ships, recs):
        import cupy as cp
        self.cp = cp
        self.items = [(s, {k: (cp.asarray(v) if k in ('zeta', 'u_fwd', 'u_port', 'w_up') else v) for k, v in r.items()}) for s, r in zip(ships, recs) if r is not None]

    def sample(self, t, e, n, pose_fn):
        cp = self.cp
        h = cp.zeros(e.shape)
        sx = cp.zeros(e.shape)
        sy = cp.zeros(e.shape)
        ve, vn, vu = cp.zeros(e.shape), cp.zeros(e.shape), cp.zeros(e.shape)
        for s, r in self.items:
            pos, R = pose_fn(s, t)
            fx, fy = R[0, 0], R[1, 0]
            hn = math.hypot(fx, fy) or 1.0
            fx, fy = fx / hn, fy / hn
            de, dn = e - pos[0], n - pos[1]
            xb = de * fx + dn * fy                   # forward
            yb = -de * fy + dn * fx                  # port
            z = r['zeta']
            ny, nx = z.shape
            gi = (yb - r['y0']) / r['dx']
            gj = (xb - r['x0']) / r['dx']
            ok = (gi >= 0) & (gi < ny - 1) & (gj >= 0) & (gj < nx - 1)
            i0 = cp.clip(cp.floor(gi).astype(cp.int64), 0, ny - 2)
            j0 = cp.clip(cp.floor(gj).astype(cp.int64), 0, nx - 2)
            fi, fj = gi - i0, gj - j0
            z00, z01, z10, z11 = z[i0, j0], z[i0, j0 + 1], z[i0 + 1, j0], z[i0 + 1, j0 + 1]
            hv = z00 * (1 - fi) * (1 - fj) + z01 * (1 - fi) * fj + z10 * fi * (1 - fj) + z11 * fi * fj
            dzx = ((z01 - z00) * (1 - fi) + (z11 - z10) * fi) / r['dx']     # d/d(forward)
            dzy = ((z10 - z00) * (1 - fj) + (z11 - z01) * fj) / r['dx']     # d/d(port)
            def bil(q):
                return q[i0, j0] * (1 - fi) * (1 - fj) + q[i0, j0 + 1] * (1 - fi) * fj + q[i0 + 1, j0] * fi * (1 - fj) + q[i0 + 1, j0 + 1] * fi * fj
            uf, up, wu = bil(r['u_fwd']), bil(r['u_port']), bil(r['w_up'])
            ve += cp.where(ok, uf * fx - up * fy, 0.0)
            vn += cp.where(ok, uf * fy + up * fx, 0.0)
            vu += cp.where(ok, wu, 0.0)
            h += cp.where(ok, hv, 0.0)
            sx += cp.where(ok, dzx * fx - dzy * fy, 0.0)                     # east slope
            sy += cp.where(ok, dzx * fy + dzy * fx, 0.0)                     # north slope
        return h, sx, sy, (ve, vn, vu)

def write_unreal(rec, out_dir, ship_id):
    """kelvin_<id>.bin (float32 RGBA, row = port axis index, col = forward axis index: R height, G slope along forward, B slope along
    port) + kelvin_<id>.json, read by ATruthSimulation::LoadKelvinFields (-TTKelvinDir=)"""
    import json
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.asarray(rec['zeta'], np.float32)
    gy, gx = np.gradient(z, rec['dx'])
    rgba = np.stack([z, gx.astype(np.float32), gy.astype(np.float32), np.zeros_like(z)], -1)
    (out_dir / ('kelvin_%s.bin' % ship_id)).write_bytes(np.ascontiguousarray(rgba, '<f4').tobytes())
    meta = dict(id=ship_id, bin='kelvin_%s.bin' % ship_id, width=int(z.shape[1]), height=int(z.shape[0]), x0=rec['x0'], y0=rec['y0'], dx=rec['dx'],
                speed=rec['speed'], L=rec['L'], B=rec['B'], T=rec['T'], c_field=rec['c_field'], frame='ship frame: x forward, y port, metres')
    (out_dir / ('kelvin_%s.json' % ship_id)).write_text(json.dumps(meta, indent=1))
