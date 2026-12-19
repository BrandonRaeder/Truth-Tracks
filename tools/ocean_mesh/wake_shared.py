"""MIT. Shared Kelvin wake height field (the same formula as the Unreal water material's vessel wake, tools/vessel_wake_material.py,
extended from optical slopes to surface height), with its amplitude taken from physics instead of the old appearance prior:

    amplitude = C_FIELD * A_fft(L, B, T, U)        (A_fft fitted to the linear FFT ship-wave model, wake_fft.wake_smooth)

The stationary-phase geometry (two Kelvin branches, caustic envelope, 1/sqrt(r) decay, pressure-footprint filter) is unchanged;
only `amplitude` differs. C_FIELD scales the linear model to the one full-scale measurement found so far (wake_check.py), and wave
steepness is capped at the Stokes limit (ak <= pi / 7). Height only; the turbulent strip is a roughness field (foam / wash), not height.
"""
import math

import numpy as np

G = 9.80665
C_FIELD = 0.75
STEEP_MAX = math.pi / 7


def smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def kelvin(points, pose, shape, amp_coef=None, xp=np):
    """height (m), slope (2) and wash (0..1) of one moving source at ENU points (N, 2).
    pose = (east, north, heading_e, heading_n), shape = (length, beam, speed, draft). amp_coef(L, B, T, U) -> amplitude scale (m)."""
    length, beam, speed, draft = [float(x) for x in shape]
    out_h = xp.zeros(points.shape[0])
    out_s = xp.zeros((points.shape[0], 2))
    wash = xp.zeros(points.shape[0])
    if speed < 0.5:
        return out_h, out_s, wash
    fwd = xp.asarray(pose[2:], dtype=float)
    side = xp.asarray([-pose[3], pose[2]], dtype=float)
    rel = points - xp.asarray(pose[:2], dtype=float)
    x = rel @ fwd
    y = rel @ side
    behind = 0.45 * length - x
    trail = min(600.0, max(4 * length, 60 * speed))
    valid = (behind > 0) & (behind <= trail) & (xp.abs(y) <= 0.36 * behind + 3 * beam)
    start = smooth(behind / max(2.0, 0.5 * beam))
    tail = 1 - smooth((behind - 0.8 * trail) / (0.2 * trail))
    outside = xp.maximum(0, xp.abs(y) - behind / math.sqrt(8)) / (0.5 * beam + 0.015 * behind)
    envelope = start * tail * xp.exp(-outside ** 2) * xp.sqrt(beam / (beam + xp.maximum(behind, 0)))
    r = xp.minimum(xp.abs(y) / xp.maximum(behind, 0.001), 1 / math.sqrt(8))
    delta = xp.sqrt(xp.maximum(0, 1 - 8 * r * r))
    A0 = amp_coef(length, beam, draft, speed) if amp_coef else min(0.25, 0.10 * speed * speed / G * draft / beam)
    for branch in (0, 1):
        tangent = 2 * r / (1 + delta) if branch == 0 else (1 + delta) / (4 * xp.maximum(r, 0.005))
        cosine = 1 / xp.sqrt(1 + tangent * tangent)
        sine = tangent * cosine * xp.where(y < 0, -1, 1)
        k = G / (speed * speed * cosine * cosine)
        pressure = xp.exp(-0.5 * ((max(0.4, 0.25 * draft) * k * cosine) ** 2 + (max(0.4, 0.3 * beam) * k * sine) ** 2))
        a = A0 * envelope * pressure / xp.sqrt(xp.maximum(0.05, delta))
        a = xp.minimum(a, STEEP_MAX / k)                   # Stokes steepness limit
        phase = k * (-behind * cosine + y * sine) + (-1 if branch == 0 else 1) * math.pi / 4
        active = valid & (pressure >= 1e-6) & ((r >= 0.005) if branch else True)
        out_h += xp.where(active, a * xp.sin(phase), 0.0)
        g = xp.where(active, a * xp.cos(phase) * k, 0.0)
        out_s += g[:, None] * xp.stack([cosine * fwd[0] + sine * side[0], cosine * fwd[1] + sine * side[1]], 1)
    stern = -x - 0.5 * length
    width = max(0.4, 0.12 * beam) + 0.09 * xp.sqrt(xp.maximum(stern, 0) * beam)
    wash = 0.45 * min(1, speed / 4) * xp.exp(-xp.maximum(stern, 0) / speed / 18 - (y / width) ** 2) * smooth(stern / 2) * tail * valid * (stern > 0)
    return out_h, out_s, wash
