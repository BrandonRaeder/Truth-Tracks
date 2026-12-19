"""Profile / compare the VideoSAR synthesis on a slice of the Alki heli benchmark run.

Rebuilds the static scatterers and movers exactly as run_alki_heli_gpubench.sh did, reads the trimmed collect from the
benchmark's head.cphd and synthesises pulses [p0, p0+n) of the mover path (and optionally the static path).

  python scripts/prof_synth.py --n 2000 --what movers --save out.npy   [--code DIR to import rfecho from DIR]
"""
import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--code", default="", help="directory holding an alternative rfecho package (baseline)")
ap.add_argument("--p0", type=int, default=20000)
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--what", default="movers", choices=["movers", "static", "both"])
ap.add_argument("--static-step", type=int, default=5)
ap.add_argument("--save", default="")
ap.add_argument("--profile", action="store_true")
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, a.code or os.path.dirname(HERE))
sys.path.insert(1, HERE)

import numpy as np  # noqa: E402

from rfecho import cphd_io as cio, movers as mvs, scatter, scene as scn  # noqa: E402
from rfecho.synth import synth_fx  # noqa: E402
import rfecho  # noqa: E402

print("rfecho from", os.path.dirname(rfecho.__file__), flush=True)
R = str(WORK_ROOT / 'Saved/Runs/radar')
T = ""
V = R + "/videosar/alki"
W = V + "/run_heli_gpubench"
sc = scn.load_scene_pack(T + "/Saved/Runs/radar/results/ue_packs/ecology_alki_classes_v3_lanes_v1")
M, meta = mvs.load_movers(V + "/alki_heli_movers.npz", seed=0)
colf = cio.load_collect(W + "/head.cphd")
mover_t0 = 0.0
t = time.perf_counter()
S = scatter.generate(sc, colf, density=16.0, outer_halfwidth_m=0.0, seed=0, drop=(), lattice=("steel_structure",),
                     dihedral_len=0.5, dihedral_loss_db=-6, hardpoint_density=0.03, hardpoint_rcs_db=0.0,
                     facade_rcs_db=0.0, water_multibounce=True)
print(f"static {len(S):,} ({time.perf_counter() - t:.1f}s), movers {len(M):,}, pulses {colf.num_vectors}, "
      f"samples {colf.num_samples}", flush=True)

res = {}
if a.what in ("movers", "both"):
    from rfecho.mover_shadow import ShadowedMovers

    sm = ShadowedMovers(M, S.pts, S.amps, sc, colf, mover_t0=mover_t0)     # candidates over the whole collect
    sub = cio.decimate(colf, pulse_slice=slice(a.p0, a.p0 + a.n))
    t0 = float(colf.pvp["TxTime"][a.p0] - colf.pvp["TxTime"][0]) + mover_t0
    synth_fx(cio.decimate(colf, pulse_slice=slice(a.p0, a.p0 + 8)), np.zeros((0, 3)), np.zeros(0, np.complex64),
             movers=sm, scene=sc, device="gpu", progress=False, mover_t0=t0, eps=1e-6)        # warm-up / JIT
    if a.profile:
        import cProfile
        import pstats

        pr = cProfile.Profile()
        pr.enable()
    t = time.perf_counter()
    s, st = synth_fx(sub, np.zeros((0, 3)), np.zeros(0, np.complex64), movers=sm, scene=sc, device="gpu",
                     progress=False, mover_t0=t0, eps=1e-6)
    dt = time.perf_counter() - t
    if a.profile:
        pr.disable()
        pstats.Stats(pr).sort_stats("cumulative").print_stats(30)
    print(f"MOVERS {a.n} pulses {dt:.2f}s = {1e3 * dt / a.n:.2f} ms/pulse  geometry {st.geometry_s:.2f}s "
          f"nufft {st.nufft_s:.2f}s  extra {st.extra}", flush=True)
    res["movers"] = s
if a.what in ("static", "both"):
    sub = cio.decimate(cio.decimate(colf, pulse_step=a.static_step), pulse_slice=slice(a.p0 // a.static_step,
                                                                                         a.p0 // a.static_step + a.n))
    synth_fx(cio.decimate(sub, pulse_slice=slice(0, 4)), S.pts, S.amps, device="gpu", progress=False, eps=1e-6)
    t = time.perf_counter()
    s, st = synth_fx(sub, S.pts, S.amps, device="gpu", progress=False, eps=1e-6)
    dt = time.perf_counter() - t
    print(f"STATIC {a.n} pulses {dt:.2f}s = {1e3 * dt / a.n:.2f} ms/pulse  geometry {st.geometry_s:.2f}s "
          f"nufft {st.nufft_s:.2f}s  extra {st.extra}", flush=True)
    res["static"] = s
if a.save:
    np.savez(a.save, **res)
