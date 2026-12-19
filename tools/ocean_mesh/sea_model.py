"""MIT. X-band sea brightness (sigma0) for the mesh generator: two-scale composite model with a published short-wave spectrum.

Why this file exists (review of 12 Nov): tools/ocean_sar_v2.sigma0_sea, inherited from the earlier sets, caps the short-wave
curvature spectrum at 0.02 and its calibration constant is computed with the cap active, so the cap binds at every wind speed
above about 1 m/s: the sea came out equally bright at 2 and at 14 m/s (VV, 40 deg incidence: -9.6 dB at every wind). That function
is left untouched for the old tools; the mesh generator uses this one.

Model (no tuned constant):
 * Bragg term: sigma0 = 16 pi k^4 cos^4(theta) |g_pp|^2 W(2 k sin(theta), phi), first-order small-perturbation scattering from
   the short waves, evaluated at the LOCAL incidence angle theta of each sea scatterer (tilt by the resolved Unreal waves and by
   the ship waves is therefore included by the generator, not here).
 * W(K, phi) = B_h(K) (1 + Delta(K) cos 2 phi) / (2 pi K^4): the high-wavenumber curvature spectrum B_h and the spreading
   Delta of Elfouhaily, Chapron, Katsaros and Vandemark, "A unified directional spectrum for long and short wind-driven waves",
   J. Geophys. Res. 102 (C7), 1997 (their eqs. 40-41, 44 and 57):
       B_h = 0.5 alpha_m (c_m / c) exp(-(K / k_m - 1)^2 / 4),  c_m = 0.23 m/s, k_m = 370 rad/m, c = sqrt(g (1 + (K/k_m)^2) / K)
       alpha_m = 0.01 (1 + ln(u*/c_m)) for u* < c_m, 0.01 (1 + 3 ln(u*/c_m)) otherwise
       Delta = tanh(ln(2) / 4 + 0.13 (u*/c_m) (c_m / c)^2.5)        (the long-wave term of Delta is negligible at Bragg scales)
   u* from the 10 m wind with the drag law already used in this project (Cd = (0.8 + 0.065 U10) 1e-3).
 * Below the short-wave threshold (u* < c_m / e, about 2.7 m/s wind) the published alpha_m is negative: no Bragg waves. It is
   floored at 2e-4 (sigma0 about 20 dB under its 10 m/s value), far below the noise floor either way.
 * Specular (geometric optics) term for facets near normal incidence: unchanged from ocean_sar_v2.
Checked values are printed by `python sea_model.py` (table against wind and incidence, both polarisations).
Known limits: pure Bragg polarisation ratio (HH comes out a few dB low at incidence beyond about 45 deg, where breaking waves add
to the real HH return); no upwind / downwind difference.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.80665
C_M = 0.23
K_M = 370.0
EPS_SEA_X = complex(55.0, -38.0)        # as tools/ocean_sar_v2.py (sea water near 9.6 GHz, 20 C, 35 psu)
ALPHA_M_FLOOR = 2e-4


def ustar(u10):
    return u10 * math.sqrt((0.8 + 0.065 * u10) * 1e-3)


def alpha_m(us):
    a = 0.01 * (1 + math.log(us / C_M)) if us < C_M else 0.01 * (1 + 3 * math.log(us / C_M))
    return max(a, ALPHA_M_FLOOR)


def _g2(th, pol, xp):
    s2 = xp.sin(th) ** 2
    c = xp.cos(th)
    eps = EPS_SEA_X
    root = xp.sqrt(eps - s2.astype(xp.complex64))
    if pol.upper() == 'VV':
        g = (eps - 1) * (s2 - eps * (1 + s2)) / (eps * c + root) ** 2
    else:
        g = (eps - 1) / (c + root) ** 2
    return (g.real ** 2 + g.imag ** 2).astype(xp.float32)


def sigma0_sea(theta, u10, phi, pol='VV', lam=0.0306, xp=np):
    """sigma0 (linear) of the sea at local incidence theta [rad]; u10 [m/s]; phi = radar look azimuth minus wind-from direction
    [rad] (0 = looking upwind). numpy or cupy arrays."""
    th = xp.clip(theta, 0.0, 1.45)
    k = 2 * math.pi / lam
    u10 = max(float(u10), 0.5)
    us = ustar(u10)
    # geometric-optics specular term (slopes of waves longer than about 3 wavelengths: Cox-Munk x 0.6), as before
    mss = 0.6 * (0.003 + 5.12e-3 * u10)
    r0 = abs((np.sqrt(EPS_SEA_X) - 1) / (np.sqrt(EPS_SEA_X) + 1)) ** 2
    spec = r0 / (mss * xp.cos(th) ** 4) * xp.exp(-xp.tan(th) ** 2 / mss)
    # Bragg term with the Elfouhaily short-wave spectrum
    kb = 2 * k * xp.maximum(xp.sin(th), 0.05)
    c = xp.sqrt(G / kb * (1 + (kb / K_M) ** 2))
    bh = 0.5 * alpha_m(us) * (C_M / c) * xp.exp(-0.25 * (kb / K_M - 1) ** 2)
    delta = xp.tanh(math.log(2) / 4 + 0.13 * (us / C_M) * (C_M / c) ** 2.5)
    w = bh * (1 + delta * xp.cos(2 * phi)) / (2 * math.pi * kb ** 4)
    bragg = 16 * math.pi * k ** 4 * xp.cos(th) ** 4 * _g2(th, pol, xp) * w
    return spec + bragg


if __name__ == '__main__':
    print('sigma0 (dB), flat facet. rows: wind m/s; columns: incidence 30, 35, 40, 45, 50 deg (graze 60 .. 40)')
    for pol in ('VV', 'HH'):
        for phi, name in ((0.0, 'upwind'), (math.pi / 2, 'crosswind')):
            print(pol, name)
            for u in (2, 3, 4, 5, 7, 10, 14):
                print('  U=%2d ' % u + ' '.join('%6.1f' % (10 * math.log10(sigma0_sea(np.array([math.radians(t)]), u, np.array([phi]), pol)[0])) for t in (30, 35, 40, 45, 50)))
