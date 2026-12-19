"""FX-domain phase-history synthesis by non-uniform FFT.

For each pulse p the CPHD FX-domain signal of point scatterers is

    s[p, n] = sum_k a_k * exp(SGN * 1j * 2*pi * f[p, n] * dtoa[p, k]),   f[p, n] = SC0[p] + n * SCSS[p]

with dtoa the two-way time of arrival relative to the SRP. Splitting f into SC0 + n*SCSS turns the
sum into a type-1 NUFFT over the integer index n:

    s[p, n] = sum_k c_k * exp(SGN * 1j * n * x_k),   c_k = a_k * exp(SGN * 1j * 2*pi * SC0 * dtoa_k),
                                                     x_k = 2*pi * SCSS * dtoa_k

Geometry and the carrier phase are always float64 (spaceborne ranges need it). The transform itself runs
in double ("double") or single ("single") precision.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

C = 299_792_458.0


@dataclass
class SynthStats:
    pulses: int = 0
    scatterers: int = 0
    seconds: float = 0.0
    geometry_s: float = 0.0
    nufft_s: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def contributions_per_s(self) -> float:
        return self.pulses * self.scatterers / max(self.seconds, 1e-12)


def _xp_for(device):
    if device == "gpu":
        import cupy as cp

        return cp
    return np


_FX_KERNEL = None


def _fx_kernel():
    """Fused per-pulse GPU kernel: two-way delay (float64), wrapped carrier/NUFFT phases (float64), then a
    float32 sincos of the already-wrapped phase. One pass over the points instead of ~15 cupy temporaries."""
    global _FX_KERNEL
    if _FX_KERNEL is None:
        import cupy as cp

        _FX_KERNEL = cp.ElementwiseKernel(
            "float64 px, float64 py, float64 pz, float64 pp, float32 ar, float32 ai, "
            "float64 tx0, float64 tx1, float64 tx2, float64 tt, float64 rx0, float64 rx1, float64 rx2, "
            "float64 rr2, int32 same, float64 r0, float64 sc0, float64 scss, float64 half, float32 sgn",
            "X x, C c",
            """
            const double TWO_PI = 6.283185307179586;
            const double PI = 3.141592653589793;
            double rt = sqrt(pp - 2.0 * (px * tx0 + py * tx1 + pz * tx2) + tt);
            double rr = same ? rt : sqrt(pp - 2.0 * (px * rx0 + py * rx1 + pz * rx2) + rr2);
            double dt = (rt + rr - r0) * (1.0 / 299792458.0);
            double car = sc0 * dt;
            car -= floor(car);
            double xx = TWO_PI * scss * dt;
            xx -= TWO_PI * floor((xx + PI) / TWO_PI);
            double ph = TWO_PI * car + half * xx;
            ph -= TWO_PI * floor(ph / TWO_PI + 0.5);
            float sn, cs;
            sincosf((float)ph, &sn, &cs);
            sn *= sgn;
            x = (X)xx;
            c = C(ar * cs - ai * sn, ar * sn + ai * cs);
            """,
            "rfecho_fx",
        )
    return _FX_KERNEL


def gpu_nufft_opts():
    """cufinufft plan options. Default: GM spreading without bin sort, about 2x faster than the library default for
    these 1-D transforms (a few thousand modes, up to ~16M points; same result to rounding). RFECHO_NUFFT_OPTS
    overrides, e.g. "gpu_method=2" or "default" for the library defaults."""
    import os

    env = os.environ.get("RFECHO_NUFFT_OPTS")
    if env is None:
        return dict(gpu_method=1, gpu_sort=0)
    if env.strip() in ("", "default"):
        return {}
    return {kv.split("=")[0].strip(): int(kv.split("=")[1]) for kv in env.split(",") if kv.strip()}


def delta_toa_xp(xp, pts, tx, rcv, srp, pp=None):
    """Two-way TOA of pts relative to the SRP for one pulse (float64). pts (M,3), tx/rcv/srp (3,).

    Uses r = sqrt(|p|^2 - 2 p.t + |t|^2) with pts in a local frame (|p| ~ km), which keeps float64
    error far below a micrometre at orbital ranges while needing one mat-vec per antenna position.
    """
    if pp is None:
        pp = (pts * pts).sum(axis=1)
    tx_h = _to_np(tx).astype(np.float64)
    rcv_h = _to_np(rcv).astype(np.float64)
    srp_h = _to_np(srp).astype(np.float64)
    r_tx = xp.sqrt(pp - 2.0 * (pts @ xp.asarray(tx_h)) + float(tx_h @ tx_h))
    if np.array_equal(tx_h, rcv_h):
        r_rcv = r_tx
    else:
        r_rcv = xp.sqrt(pp - 2.0 * (pts @ xp.asarray(rcv_h)) + float(rcv_h @ rcv_h))
    r0 = float(np.linalg.norm(srp_h - tx_h) + np.linalg.norm(srp_h - rcv_h))
    return (r_tx + r_rcv - r0) / C


def _to_np(a):
    try:
        import cupy as cp

        if isinstance(a, cp.ndarray):
            return a.get()
    except ImportError:
        pass
    return np.asarray(a)


def synth_fx(collect, pts_ecef, amps, eps=1e-9, device="cpu", precision="double", nthreads=None,
             local_origin=None, progress=True, movers=None, scene=None, band="X", pol="VV", mover_t0=0.0):
    """Synthesise FX-domain phase history for all pulses of `collect`.

    pts_ecef: (M,3) float64 ECEF; amps: (M,) complex. Returns ((N, Ns) complex64, SynthStats).
    local_origin: optional ECEF point subtracted from everything before differencing (improves float64
    cancellation; defaults to the SRP).
    movers: optional movers.MoverSet whose bodies move pulse by pulse (time = TxTime - TxTime[0] + mover_t0); scene: the
    ScenePack whose ENU frame the mover trajectories use (required with movers).
    """
    xp = _xp_for(device)
    pvp = collect.pvp
    sgn = int(collect.sgn)
    n_pulses = int(collect.num_vectors)
    ns = int(collect.num_samples)
    origin = np.asarray(collect.srp if local_origin is None else local_origin, dtype=np.float64)

    pts = xp.asarray(np.asarray(pts_ecef, dtype=np.float64) - origin)
    a = xp.asarray(np.asarray(amps, dtype=np.complex128))
    n_static = int(pts.shape[0])
    mv = None
    if movers is not None and len(movers):
        if scene is None:
            raise ValueError("movers need the scene pack that defines their ENU frame")
        if device == "gpu" and n_static == 0:
            from . import mover_gpu

            if mover_gpu.supported(movers, precision):
                # batched fused kernels: many pulses per GPU call, zero contributions skipped (see mover_gpu)
                t0 = time.perf_counter()
                out = np.empty((n_pulses, int(collect.num_samples)), dtype=np.complex64)
                stats = SynthStats(pulses=n_pulses, scatterers=len(movers))
                mover_gpu.synth_movers_batched(
                    movers, band, pol, np.asarray(scene.enu_basis, np.float64),
                    np.asarray(scene.origin_ecef, np.float64) - origin,
                    np.asarray(pvp["TxTime"], np.float64) - float(pvp["TxTime"][0]) + float(mover_t0),
                    np.asarray(pvp["TxPos"], np.float64) - origin, np.asarray(pvp["RcvPos"], np.float64) - origin,
                    np.asarray(pvp["SRPPos"], np.float64) - origin, np.asarray(pvp["SC0"], np.float64),
                    np.asarray(pvp["SCSS"], np.float64), sgn, int(collect.num_samples), eps, out, stats,
                    progress=progress)
                stats.seconds = time.perf_counter() - t0
                return out, stats
        mv = dict(set=movers, dev=movers.device_arrays(xp, band, pol), B=np.asarray(scene.enu_basis, np.float64),
                  o=np.asarray(scene.origin_ecef, np.float64) - origin,
                  t=np.asarray(pvp["TxTime"], np.float64) - float(pvp["TxTime"][0]) + float(mover_t0))
        nm = len(movers)
        pts = xp.concatenate([pts, xp.zeros((nm, 3))])
        a = xp.concatenate([a, xp.zeros(nm, a.dtype)])
    pp = (pts * pts).sum(axis=1)
    tx_all = np.asarray(pvp["TxPos"], dtype=np.float64) - origin
    rcv_all = np.asarray(pvp["RcvPos"], dtype=np.float64) - origin
    srp_all = np.asarray(pvp["SRPPos"], dtype=np.float64) - origin
    sc0 = np.asarray(pvp["SC0"], dtype=np.float64)
    scss = np.asarray(pvp["SCSS"], dtype=np.float64)

    cdt = np.complex128 if precision == "double" else np.complex64
    rdt = np.float64 if precision == "double" else np.float32
    out = np.empty((n_pulses, ns), dtype=np.complex64)
    half = ns // 2
    stats = SynthStats(pulses=n_pulses, scatterers=int(pts.shape[0]))

    def mover_update(p, tgt):
        """Write this pulse's mover positions/amplitudes into the tail of the fused-path arrays."""
        mp, ma = mv["set"].scatterers(xp, mv["dev"], mv["t"][p], tx_all[p], mv["B"], mv["o"])
        px, py, pz, ar, ai = tgt
        px[n_static:], py[n_static:], pz[n_static:] = mp[:, 0], mp[:, 1], mp[:, 2]
        pp[n_static:] = (mp * mp).sum(axis=1)
        ar[n_static:] = ma.real.astype(ar.dtype)
        ai[n_static:] = ma.imag.astype(ai.dtype)

    def pulse_points(p):
        """(pts, amps, |pts|^2) for pulse p on the expression path; movers in fresh arrays (thread safe)."""
        if mv is None:
            return pts, a, pp
        mp, ma = mv["set"].scatterers(xp, mv["dev"], mv["t"][p], tx_all[p], mv["B"], mv["o"])
        return (xp.concatenate([pts[:n_static], mp]), xp.concatenate([a[:n_static], ma.astype(a.dtype)]),
                xp.concatenate([pp[:n_static], (mp * mp).sum(axis=1)]))

    two_pi = 2.0 * np.pi
    ptype = np.dtype(cdt).name

    fused = None
    if device == "gpu":
        try:
            k = _fx_kernel()
            px, py, pz = (xp.ascontiguousarray(pts[:, i]) for i in range(3))
            ar = xp.ascontiguousarray(a.real.astype(xp.float32))
            ai = xp.ascontiguousarray(a.imag.astype(xp.float32))
            xbuf = xp.empty(pts.shape[0], rdt)
            cbuf = xp.empty(pts.shape[0], cdt)
            fused = (k, px, py, pz, ar, ai, xbuf, cbuf)
            del pts
        except Exception as e:  # fall back to the cupy expression path
            print(f"  fused GPU kernel unavailable ({e}); using cupy expressions", flush=True)
            fused = None

    def one_fused(p, plan):
        k, px, py, pz, ar, ai, xbuf, cbuf = fused
        tg = time.perf_counter()
        if mv is not None:
            mover_update(p, (px, py, pz, ar, ai))
        t, r = tx_all[p], rcv_all[p]
        same = np.int32(np.array_equal(t, r))
        r0 = float(np.linalg.norm(srp_all[p] - t) + np.linalg.norm(srp_all[p] - r))
        k(px, py, pz, pp, ar, ai, float(t[0]), float(t[1]), float(t[2]), float(t @ t),
          float(r[0]), float(r[1]), float(r[2]), float(r @ r), same, r0, float(sc0[p]), float(scss[p]),
          float(half), np.float32(sgn), xbuf, cbuf)
        xp.cuda.Device().synchronize()
        tn = time.perf_counter()
        plan.setpts(xbuf)
        out[p] = _to_np(plan.execute(cbuf)).astype(np.complex64)
        return tn - tg, time.perf_counter() - tn

    def one(p, plan):
        if fused is not None:
            return one_fused(p, plan)
        tg = time.perf_counter()
        pts_p, a_p, pp_p = pulse_points(p)
        dtoa = delta_toa_xp(xp, pts_p, tx_all[p], rcv_all[p], srp_all[p], pp_p)
        # carrier phase in float64, wrapped before it is ever converted
        carrier = xp.mod(sc0[p] * dtoa, 1.0)
        x = xp.mod(two_pi * scss[p] * dtoa + np.pi, two_pi) - np.pi
        # shift modes so output index n runs 0..ns-1 (finufft modes are -ns/2..ns/2-1)
        ph = two_pi * carrier + half * x
        c = a_p * (xp.cos(ph) + (sgn * 1j) * xp.sin(ph))
        if device == "gpu":
            xp.cuda.Device().synchronize()
        tn = time.perf_counter()
        # one plan per worker; only the points change per pulse, so planning cost is paid once
        plan.setpts(x.astype(rdt))
        out[p] = _to_np(plan.execute(c.astype(cdt))).astype(np.complex64)
        return tn - tg, time.perf_counter() - tn

    t0 = time.perf_counter()
    step = max(1, n_pulses // 20)
    if device == "gpu":
        import cufinufft

        plan = cufinufft.Plan(1, (ns,), n_trans=1, eps=eps, isign=sgn, dtype=ptype, **gpu_nufft_opts())
        if fused is not None and mv is None:
            # static scene: launch pulse after pulse without host syncs, copy results back once per batch
            k, px, py, pz, ar, ai, xbuf, cbuf = fused
            nb = 64
            obuf = xp.empty((nb, ns), cdt)
            ev = [xp.cuda.Event() for _ in range(3)]
            for b0 in range(0, n_pulses, nb):
                b1 = min(n_pulses, b0 + nb)
                for p in range(b0, b1):
                    t, r = tx_all[p], rcv_all[p]
                    same = np.int32(np.array_equal(t, r))
                    r0 = float(np.linalg.norm(srp_all[p] - t) + np.linalg.norm(srp_all[p] - r))
                    if p == b0:
                        ev[0].record()
                    k(px, py, pz, pp, ar, ai, float(t[0]), float(t[1]), float(t[2]), float(t @ t),
                      float(r[0]), float(r[1]), float(r[2]), float(r @ r), same, r0, float(sc0[p]), float(scss[p]),
                      float(half), np.float32(sgn), xbuf, cbuf)
                    if p == b0:
                        ev[1].record()
                    plan.setpts(xbuf)
                    plan.execute(cbuf, out=obuf[p - b0])
                    if p == b0:
                        ev[2].record()
                out[b0:b1] = obuf[:b1 - b0].get().astype(np.complex64)
                # geometry/NUFFT split sampled on the first pulse of each batch
                g = xp.cuda.get_elapsed_time(ev[0], ev[1]) * 1e-3
                n = xp.cuda.get_elapsed_time(ev[1], ev[2]) * 1e-3
                stats.geometry_s += g * (b1 - b0)
                stats.nufft_s += n * (b1 - b0)
                if progress and (b0 // nb) % max(1, step // nb) == 0:
                    print(f"  pulse {b0}/{n_pulses}  {time.perf_counter() - t0:.1f}s elapsed", flush=True)
        else:
            for p in range(n_pulses):
                g, n = one(p, plan)
                stats.geometry_s += g
                stats.nufft_s += n
                if progress and p % step == 0:
                    print(f"  pulse {p}/{n_pulses}  {time.perf_counter() - t0:.1f}s elapsed", flush=True)
    else:
        # CPU: pulses in parallel threads (numpy and finufft release the GIL), single-threaded plans
        import os
        import threading
        from concurrent.futures import ThreadPoolExecutor

        import finufft

        local = threading.local()

        def work(p):
            if not hasattr(local, "plan"):
                local.plan = finufft.Plan(1, (ns,), n_trans=1, eps=max(eps, 1e-6 if rdt == np.float32 else eps),
                                          isign=sgn, dtype=ptype, nthreads=1)
            return one(p, local.plan)

        with ThreadPoolExecutor(nthreads or os.cpu_count()) as ex:
            for p, (g, n) in enumerate(ex.map(work, range(n_pulses))):
                stats.geometry_s += g
                stats.nufft_s += n
                if progress and p % step == 0:
                    print(f"  pulse {p}/{n_pulses}  {time.perf_counter() - t0:.1f}s elapsed", flush=True)
    stats.seconds = time.perf_counter() - t0
    return out, stats


def synth_fx_direct(collect, pts_ecef, amps, pulses=None):
    """Brute-force float64 reference (small problems only)."""
    pvp = collect.pvp
    sgn = int(collect.sgn)
    ns = int(collect.num_samples)
    origin = np.asarray(collect.srp, dtype=np.float64)
    pts = np.asarray(pts_ecef, dtype=np.float64) - origin
    a = np.asarray(amps, dtype=np.complex128)
    idx = range(int(collect.num_vectors)) if pulses is None else pulses
    rows = []
    n = np.arange(ns)
    for p in idx:
        tx = pvp["TxPos"][p] - origin
        rcv = pvp["RcvPos"][p] - origin
        srp = pvp["SRPPos"][p] - origin
        dtoa = delta_toa_xp(np, pts, tx, rcv, srp)
        f = pvp["SC0"][p] + n * pvp["SCSS"][p]
        rows.append((a[None, :] * np.exp(sgn * 1j * 2 * np.pi * f[:, None] * dtoa[None, :])).sum(axis=1))
    return np.array(rows)
