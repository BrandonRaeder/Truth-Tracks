"""Phase history of a static scene plus moving bodies at the full PRF.

The static scene's echo, referenced to the SRP, is band-limited in slow time (its Doppler spread is set by the
scene size), so it is synthesised on every r-th pulse only and interpolated back to every pulse with a windowed
sinc. The moving bodies are synthesised on every pulse, so their Doppler (which can exceed the scene band and
alias like a real system's) is exact. The two are summed. The static returns the bodies shadow are cancelled on
every pulse along with the bodies' own echo (mover_shadow.ShadowedMovers).
"""
from __future__ import annotations

import time

import numpy as np

from . import cphd_io as cio
from .synth import synth_fx


def sinc_interp_slow_time(x, r, half_taps=16, beta=8.0, chunk=4096, device="cpu"):
    """Upsample (n, Ns) by integer r along axis 0 with a Kaiser-windowed sinc; returns ((n-1)*r+1, Ns) complex64.
    Samples at multiples of r are copied exactly. device="gpu" runs the same arithmetic with cupy."""
    if device == "gpu":
        try:
            return _sinc_interp_gpu(x, r, half_taps, beta, chunk)
        except Exception as e:  # out of memory etc.: CPU path
            print(f"  GPU slow-time interpolation failed ({e}); using the CPU", flush=True)
    n, ns = x.shape
    m = np.arange(-half_taps + 1, half_taps + 1)              # taps relative to floor(i/r)
    out = np.empty(((n - 1) * r + 1, ns), np.complex64)
    out[::r] = x
    for j in range(1, r):
        f = j / r
        u = f - m                                             # distance (in input samples) from tap to target
        h = (np.sinc(u) * np.kaiser(2 * half_taps, beta)).astype(np.float32)
        h /= h.sum()
        # target k = i*r + j between input i and i+1, i = 0..n-2
        for a in range(0, n - 1, chunk):
            b = min(n - 1, a + chunk)
            acc = np.zeros((b - a, ns), np.complex64)
            for t, hm in zip(m, h):
                src = np.clip(np.arange(a, b) + t, 0, n - 1)
                acc += hm * x[src]
            out[a * r + j:(b - 1) * r + j + 1:r] = acc
    return out


def _sinc_interp_gpu(x, r, half_taps, beta, chunk):
    import cupy as cp

    n, ns = x.shape
    m = np.arange(-half_taps + 1, half_taps + 1)
    out = np.empty(((n - 1) * r + 1, ns), np.complex64)
    out[::r] = x
    xg = cp.asarray(np.ascontiguousarray(x, np.complex64))
    for j in range(1, r):
        f = j / r
        u = f - m
        h = (np.sinc(u) * np.kaiser(2 * half_taps, beta)).astype(np.float32)
        h /= h.sum()
        for a in range(0, n - 1, chunk):
            b = min(n - 1, a + chunk)
            acc = cp.zeros((b - a, ns), cp.complex64)
            for t, hm in zip(m, h):
                src = cp.asarray(np.clip(np.arange(a, b) + t, 0, n - 1))
                acc += hm * xg[src]
            out[a * r + j:(b - 1) * r + j + 1:r] = acc.get()
    return out


def synth_scene_with_movers(col, static_pts, static_amps, movers, scene, static_step=None, device="gpu",
                            progress=True, mover_t0=0.0, shadows=True, **kw):
    """(signal (N', Ns) complex64, collect trimmed to N' pulses, info). static_step: pulse step for the static scene
    (default: from the scene's Doppler spread, see umbra.auto_steps). mover_t0: mover-track time of the first
    pulse. shadows: cancel the static returns the moving bodies shadow, pulse by pulse (mover_shadow)."""
    t0 = time.perf_counter()
    r = int(static_step or 1)
    n = col.num_vectors
    n_dec = (n - 1) // r + 1
    n_full = (n_dec - 1) * r + 1
    colf = cio.decimate(col, pulse_step=1, pulse_slice=slice(0, n_full)) if n_full != n else col
    info = dict(static_step=r, pulses=n_full)
    if len(static_pts):
        cold = cio.decimate(colf, pulse_step=r)
        s_dec, st = synth_fx(cold, static_pts, static_amps, device=device, progress=progress, **kw)
        info["static_s"] = st.seconds
        t1 = time.perf_counter()
        sig = sinc_interp_slow_time(s_dec, r, device=device) if r > 1 else s_dec
        info["static_interp_s"] = time.perf_counter() - t1
    else:
        sig = np.zeros((n_full, col.num_samples), np.complex64)
    if movers is not None and len(movers):
        if shadows and len(static_pts):
            from .mover_shadow import ShadowedMovers

            movers = ShadowedMovers(movers, static_pts, static_amps, scene, colf, mover_t0=mover_t0, progress=progress)
            info.update(movers.info)
        s_mov, st = synth_fx(colf, np.zeros((0, 3)), np.zeros(0, np.complex64), movers=movers, scene=scene,
                             device=device, progress=progress, mover_t0=mover_t0, **kw)
        info["movers_s"] = st.seconds
        sig += s_mov
    info["seconds"] = time.perf_counter() - t0
    return sig, colf, info
