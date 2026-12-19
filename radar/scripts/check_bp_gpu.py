#!/usr/bin/env python
"""Check the CUDA backprojection kernel against the numpy reference and time it.

    python scripts/check_bp_gpu.py [--head runs/texas/head.cphd]

Uses a synthetic port scene with three static points and one moving point. Passes when the GPU and numpy images
agree (relative error < 1e-3 of the peak), with and without a per-pulse MBP transform.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rfecho import cphd_io as cio, movers as mv, regeom, videosar as vs  # noqa: E402
from rfecho.scene import synthetic_port  # noqa: E402
from rfecho.synth import synth_fx  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, help="any real collect header (CPHD)")
    ap.add_argument("--seconds", type=float, default=0.5)
    a = ap.parse_args()
    import cupy as cp

    sc = synthetic_port(size_m=200)
    col = regeom.retarget(cio.load_collect(a.head), *sc.origin_llh)
    prf = 1 / np.median(np.diff(col.pvp["TxTime"]))
    col = cio.decimate(col, pulse_step=1, sample_step=64, pulse_slice=slice(0, int(a.seconds * prf)))
    enu = np.array([[0, 0, 0], [20, -15, 0], [-30, 25, 0]], float)
    sig, _ = synth_fx(col, sc.origin_ecef + enu @ sc.enu_basis, np.ones(3, np.complex64), device="gpu",
                      progress=False)
    T = np.linspace(0, a.seconds + 0.2, 200)
    pos = np.zeros((1, len(T), 3))
    pos[0, :, 0], pos[0, :, 1] = -5 + 10 * T, 40
    quat = np.zeros((1, len(T), 4))
    quat[..., 0] = 1
    M = mv.MoverSet(np.zeros((1, 3)), np.array([[0, 0, 1.0]]), np.zeros(1, int), np.zeros(1, int),
                    np.array([2], np.uint8), [mv.Body("pt", 0, None, "rigid", np.zeros(3), np.array([0, 0, 1.0]))],
                    T, pos, quat)
    s_mov, _ = synth_fx(col, np.zeros((0, 3)), np.zeros(0, np.complex64), movers=M, scene=sc, device="gpu",
                        progress=False)
    sig = sig + s_mov
    geo = vs.Geometry.from_collect(col)
    n = col.num_vectors
    grid, shp, xs, ys = vs.ground_grid(sc, col.srp, 100, 0.5, height=0.0)
    tc = 0.5 * (geo.t[0] + geo.t[-1])
    ic = int(np.argmin(np.abs(geo.t - tc)))
    P, R = M.actor_track(0, geo.t)
    xf = vs.track_xform(sc, col.srp, P, R, ic)
    chip, cs = vs.chip_grid(P[ic], 20, 0.25, sc, col.srp)
    ok = True
    for name, g, x in (("static grid", grid, None), ("MBP chip", chip, xf)):
        prof, L = vs.range_compress(sig, geo, 0, n)
        ref = vs.backproject(prof, L, geo, 0, n, g, xform=x)
        prof_g, L = vs.range_compress(sig, geo, 0, n, xp=cp)
        gpu = vs.backproject(prof_g, L, geo, 0, n, cp.asarray(g, dtype=cp.float32), xform=x, xp=cp).get()
        err = np.abs(gpu - ref).max() / np.abs(ref).max()
        print(f"{name}: {len(g):,} px x {n:,} pulses, max |gpu - numpy| / peak = {err:.2e}")
        ok &= err < 1e-3
    # throughput on a large grid
    big, bshp, _, _ = vs.ground_grid(sc, col.srp, 1000, 0.5, height=0.0)
    gb = cp.asarray(big, dtype=cp.float32)
    prof_g, L = vs.range_compress(sig, geo, 0, n, xp=cp)
    vs.backproject(prof_g, L, geo, 0, 64, gb, xp=cp)
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    vs.backproject(prof_g, L, geo, 0, n, gb, xp=cp)
    cp.cuda.Device().synchronize()
    dt = time.perf_counter() - t0
    print(f"throughput: {len(big) * n / dt / 1e9:.1f} G pixel-pulses/s ({len(big):,} px x {n:,} pulses in {dt:.2f}s)")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
