"""MIT. Linear steady ship wave field by FFT (Havelock pressure-distribution model, deep water), used as the physics reference for
the wake that goes into the Unreal ocean.

The hull is represented by the hydrostatic pressure of its immersed body, p(x, y) = rho g T(x, y), T = local draft taken from the
Unreal LOD0 mesh (vertical ray cast). In the frame moving with the ship at speed U along +x, the linearised free surface gives
    zeta_hat(k) = - (k / (rho g)) * P_hat(k) * g / (g k - U^2 kx^2 + i eps U kx)        (deep water, Rayleigh damping eps)
so zeta = IFFT(zeta_hat): Kelvin divergent and transverse waves, the 19.47 deg Kelvin angle and the hull's near-field depression
all come out of the dispersion relation, with an amplitude set by the hull volume and the Froude number (no tuning).
Limits: linear (no breaking), steady (constant speed and heading), no propeller, deep water.
"""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import math
from pathlib import Path

import numpy as np

G0 = 9.80665


def draft_map(v, t, nx, ny, dx, x0, y0):
    """local draft T(x, y) >= 0 of a hull mesh (FLU, still water z = 0) on a grid: depth of the lowest hull surface below z = 0"""
    import cupy as cp
    import rtsar_gpu
    tr = rtsar_gpu.TracerGPU([(v, t, 'pec')])
    xs = x0 + (np.arange(nx) + 0.5) * dx
    ys = y0 + (np.arange(ny) + 0.5) * dx
    X, Y = np.meshgrid(xs, ys)
    o = cp.asarray(np.c_[X.ravel(), Y.ravel(), np.full(X.size, -60.0)])
    ok, tt, n, sid = tr._cast_g(o, cp.tile(cp.asarray([0, 0, 1.0]), (X.size, 1)))
    z = -60.0 + cp.asnumpy(tt)
    T = np.where(cp.asnumpy(ok) & (z < 0), -z, 0.0).reshape(ny, nx)
    return T


def wake(v, t, speed, n=2048, dx=0.5, eps=None, ahead=0.15):
    """steady wave elevation (m) on an n x n grid, ship frame: x forward, y port; ship centre at x = 0 placed `ahead` of the far end
    Returns zeta (ny, nx), xs, ys."""
    import cupy as cp
    L = n * dx
    x0 = -L * (1 - ahead)
    y0 = -L / 2
    lo, hi = v.min(0), v.max(0)
    # draft only where the hull is: compute on a sub-grid and paste
    ix0 = int((lo[0] - x0) // dx) - 2
    iy0 = int((lo[1] - y0) // dx) - 2
    nxs = int((hi[0] - lo[0]) / dx) + 5
    nys = int((hi[1] - lo[1]) / dx) + 5
    Ts = draft_map(v, t, nxs, nys, dx, x0 + ix0 * dx, y0 + iy0 * dx)
    T = np.zeros((n, n))
    T[iy0:iy0 + nys, ix0:ix0 + nxs] = Ts
    k_ = 2 * np.pi * np.fft.fftfreq(n, dx)
    KX, KY = np.meshgrid(k_, k_)
    K = np.sqrt(KX ** 2 + KY ** 2)
    U = max(speed, 1e-3)
    if eps is None:
        eps = 0.02 * G0 / U          # weak Rayleigh damping: decays over ~ tens of transverse wavelengths
    Tg = cp.asarray(T)
    Ph = cp.fft.fft2(Tg) * G0          # P_hat / rho
    Kg, KXg = cp.asarray(K), cp.asarray(KX)
    den = G0 * Kg - U * U * KXg ** 2 - 1j * eps * U * KXg
    zh = -(Kg / G0) * Ph * G0 / cp.where(Kg == 0, 1.0, den)
    zh[0, 0] = 0.0
    z = cp.real(cp.fft.ifft2(zh))
    xs = x0 + (np.arange(n) + 0.5) * dx
    ys = y0 + (np.arange(n) + 0.5) * dx
    return cp.asnumpy(z), xs, ys, T


def wake_smooth(L, B, T, speed, n=2048, dx=0.5, cb=0.6, eps=None, ahead=0.15, with_velocity=False):
    """same solver with a smooth equivalent hull: draft T * cos^2 profiles in length and beam, scaled to the displaced volume
    cb * L * B * T (the mesh draft map is unusable: several Unreal hulls have no closed underwater body, and sharp mesh edges
    put unphysical short-wave energy into a pressure model)"""
    try:
        import cupy as cp
        to_np = cp.asnumpy
    except ImportError:            # CPU fallback (the Unreal render process has no cupy): same maths in numpy
        cp = np
        to_np = np.asarray
    Ln = n * dx
    x0, y0 = -Ln * (1 - ahead), -Ln / 2
    xs = x0 + (np.arange(n) + 0.5) * dx
    ys = y0 + (np.arange(n) + 0.5) * dx
    cx = np.where(np.abs(xs / L) < 0.5, np.cos(np.pi * xs / L) ** 2, 0.0)
    cy = np.where(np.abs(ys / B) < 0.5, np.cos(np.pi * ys / B) ** 2, 0.0)
    D = np.outer(cy, cx)
    D *= cb * L * B * T / (D.sum() * dx * dx)
    k_ = 2 * np.pi * np.fft.fftfreq(n, dx)
    KX, KY = np.meshgrid(k_, k_)
    K = np.sqrt(KX ** 2 + KY ** 2)
    U = max(speed, 1e-3)
    if eps is None:
        eps = 0.02 * G0 / U
    Ph = cp.fft.fft2(cp.asarray(D)) * G0
    Kg, KXg = cp.asarray(K), cp.asarray(KX)
    den = G0 * Kg - U * U * KXg ** 2 - 1j * eps * U * KXg
    zh = -(Kg / G0) * Ph * G0 / cp.where(Kg == 0, 1.0, den)
    zh[0, 0] = 0.0
    z = to_np(cp.real(cp.fft.ifft2(zh)))
    if not with_velocity:
        return z, xs, ys, D
    # water-particle velocity at the surface, earth frame, ship-frame axes (deep-water linear waves; the pattern is steady in the
    # ship frame, so a component of wavevector k has earth-frame frequency U kx): u = (U kx / |k|) k zeta, w = -U d(zeta)/dx
    Kn = cp.where(Kg == 0, 1.0, Kg)
    ux = to_np(cp.real(cp.fft.ifft2(U * KXg * KXg / Kn * zh)))
    uy = to_np(cp.real(cp.fft.ifft2(U * KXg * cp.asarray(KY) / Kn * zh)))
    uz = to_np(cp.real(cp.fft.ifft2(-1j * U * KXg * zh)))
    return z, xs, ys, D, (ux, uy, uz)

if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hullmesh as HM
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases = [('CommercialTug', 6.0), ('CommercialContainerShip', 10.0), ('Ship_Swiftboat', 12.0), ('Ship_NimitzKarlabs', 8.0)]
    fig, ax = plt.subplots(len(cases), 1, figsize=(12, 3.4 * len(cases)))
    rows = []
    for i, (h, U) in enumerate(cases):
        v, t, m, meta = HM.load(h)
        c_ = meta['catalogue']
        z, xs, ys, T = wake_smooth(c_['length_m'], c_['beam_m'], c_['draft_m'] or 0.06 * c_['length_m'], U, n=2048, dx=0.5 if c_['length_m'] < 100 else 1.0)
        L = meta['catalogue']['length_m']
        behind = (xs[None, :] < -0.6 * L) & (xs[None, :] > -0.6 * L - 300) & (np.abs(ys[:, None]) < 0.5 * np.abs(xs[None, :]))
        zz = z[behind]
        rows.append((h, U, L, U / math.sqrt(G0 * L), float(np.abs(z).max()), float(np.percentile(np.abs(zz), 99)), float(T.max()), float(T.sum() * (xs[1] - xs[0]) ** 2)))
        a = ax[i]
        lim = np.percentile(np.abs(z), 99.5)
        a.imshow(z, extent=(xs[0], xs[-1], ys[0], ys[-1]), origin='lower', cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='equal')
        a.set_xlim(xs[0], xs[-1] * 0 + 0.3 * L + 50)
        a.set_title('%s at %.1f m/s (Fr %.2f): max |height| %.2f m, 99th pct behind the ship %.2f m, displaced volume %.0f m3' % (
            h, U, U / math.sqrt(G0 * L), rows[-1][4], rows[-1][5], rows[-1][7]), fontsize=9)
    fig.tight_layout()
    out = Path(str(WORK_ROOT / 'Runs/mesh_v1/wake'))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'wake_fft_reference.png', dpi=90)
    for r in rows:
        print('%-24s U %.1f L %.0f Fr %.2f  max %.3f m  p99 behind %.3f m  Tmax %.1f m  vol %.0f m3' % r)
