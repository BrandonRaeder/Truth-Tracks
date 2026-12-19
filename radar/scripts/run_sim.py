#!/usr/bin/env python
"""Simulate the echo of a scene pack with a real collect's geometry and write CPHD (optionally focus with FastSAR).

    python scripts/run_sim.py --cphd COLLECT.cphd --scene scenes/portla_v1 --out out/sim.cphd \
        [--center LAT,LON] [--half-size 600] [--pulse-step 4] [--sample-step 8] [--pulse-slice a:b] \
        [--density 16] [--outer 1100] [--device gpu] [--precision double] [--nesz-db -22] [--form --extent 1200]
        [--jam barrage_tracking@80,-40m;power_w=1] [--jam cw_rfi@33.74,-118.27] [--jam-config emitters.json]

--cphd only needs the header/XML/PVP part of the file (a truncated download works).
With --synthetic instead of --scene a small synthetic port is used (for tests without a scene pack).
The phase history is referenced to the scene origin (or --center), matching realdata.filter_decimate on the real file.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rfecho import cphd_io as cio, interference, realdata, scatter, scene as scn, synth  # noqa: E402


def parse_slice(s):
    if not s:
        return None
    a, b = s.split(":")
    return slice(int(a) if a else None, int(b) if b else None)


def resolution(col):
    """(ground range, azimuth) resolution [m] of the (decimated) collect about its SRP."""
    lam = cio.C / col.fxc
    arp = 0.5 * (col.pvp["TxPos"] + col.pvp["RcvPos"]) - col.srp
    u = arp / np.linalg.norm(arp, axis=1, keepdims=True)
    dth = np.arccos(np.clip(u[0] @ u[-1], -1, 1))
    graze = np.radians(col.graze_deg)
    return cio.C / (2 * col.fxbw * np.cos(graze)), lam / (2 * dth)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cphd", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--scene")
    g.add_argument("--synthetic", type=float, metavar="SIZE_M")
    ap.add_argument("--out", required=True)
    ap.add_argument("--center", help="LAT,LON of the reference point (default: scene origin)")
    ap.add_argument("--half-size", type=float, default=0, help="crop the scene to +- this many metres")
    ap.add_argument("--geoid-offset", type=float, default=None)
    ap.add_argument("--pulse-step", type=int, default=4)
    ap.add_argument("--sample-step", type=int, default=8)
    ap.add_argument("--pulse-slice", default="")
    ap.add_argument("--density", type=float, default=16.0, help="surface scatterers per m^2")
    ap.add_argument("--outer", type=float, default=0.0, help="half-width (m) of the coarse outer clutter ring")
    ap.add_argument("--outer-cell", type=float, default=8.0)
    ap.add_argument("--max-points", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--precision", default="double", choices=["double", "single"])
    ap.add_argument("--eps", type=float, default=1e-9)
    ap.add_argument("--nesz-db", type=float, default=None, help="add thermal noise at this NESZ")
    ap.add_argument("--seed", type=int, default=0)
    interference.add_cli_args(ap)
    ap.add_argument("--remap", action="append", default=[], metavar="CLASS=MATERIAL",
                    help="use another sigma0 model for a scene class, e.g. water=water_rough (repeatable)")
    ap.add_argument("--top-offset", action="append", default=[], metavar="CLASS=DB",
                    help="dB offset on near-horizontal surfaces of a class, e.g. steel_container=-10 (repeatable)")
    ap.add_argument("--wall-offset", action="append", default=[], metavar="CLASS=DB",
                    help="dB offset on walls and wall-ground dihedrals of a class (repeatable)")
    ap.add_argument("--dihedral-len", type=float, default=2.0, help="coherent length (m) of wall-ground corners")
    ap.add_argument("--dihedral-loss-db", type=float, default=0.0, help="extra loss on wall-ground corners (dB)")
    ap.add_argument("--hardpoints", type=float, default=0.0, help="discrete man-made reflectors per m^2")
    ap.add_argument("--hardpoint-rcs-db", type=float, default=0.0, help="their median RCS (dBsm)")
    ap.add_argument("--facade-rcs-db", type=float, default=None, help="window-grid points on tall man-made walls")
    ap.add_argument("--multibounce", action="store_true", help="water double/triple bounce (bridges, piers, ships)")
    ap.add_argument("--drop", default="ship", help="comma list of classes whose heights are removed ('' = none)")
    ap.add_argument("--lattice", default="crane", help="comma list of open-frame classes ('' = none)")
    ap.add_argument("--lattice-density", type=float, default=0.3)
    ap.add_argument("--lattice-rcs", type=float, default=0.5)
    ap.add_argument("--street-clutter", type=float, default=0.0, help="street-level hard targets per m^2 of lit paved ground, "
                    "scaled by local building share (0 = off)")
    ap.add_argument("--street-clutter-rcs-db", type=float, default=8.0)
    ap.add_argument("--export-points", default="", metavar="DIR", help="write the scatterers for the 3-D viewer")
    ap.add_argument("--points-only", action="store_true", help="stop after --export-points (no echo synthesis)")
    ap.add_argument("--form", action="store_true", help="focus with FastSAR and save a PNG")
    ap.add_argument("--extent", type=float, default=0, help="FastSAR image extent (m), default 2*half-size")
    ap.add_argument("--spacing", type=float, default=0.25)
    a = ap.parse_args(argv)
    t_all = time.perf_counter()
    timings = {}

    t = time.perf_counter()
    full = cio.load_collect(a.cphd)
    if a.scene:
        sc = scn.load_scene_pack(a.scene, geoid_offset_m=a.geoid_offset)
    else:
        sc = scn.synthetic_port(size_m=a.synthetic, origin_llh=tuple(full.iarp_llh))
    if a.half_size > 0:
        sc = sc.crop(a.half_size)
    if a.center:
        lat, lon = map(float, a.center.split(","))
        e, n = sc.ecef_to_enu(cio.llh_to_ecef(lat, lon, sc.origin_llh[2]))[:2]
        i = int(round((sc.y0 - n) / sc.res)); j = int(round((e - sc.x0) / sc.res))
        h = float(sc.dsm[np.clip(i, 0, sc.shape[0] - 1), np.clip(j, 0, sc.shape[1] - 1)])
        center = cio.llh_to_ecef(lat, lon, h if sc.dtm is None else float(sc.dtm[i, j]))
    else:
        center = sc.origin_ecef
    ns_used = full.num_samples // a.sample_step * a.sample_step
    psl = parse_slice(a.pulse_slice)
    pidx = np.arange(full.num_vectors)[psl if psl is not None else slice(None)]
    pidx = pidx[:len(pidx) // a.pulse_step * a.pulse_step]
    col = cio.decimate(full, pulse_step=a.pulse_step, sample_step=a.sample_step,
                       pulse_slice=slice(int(pidx[0]), int(pidx[-1]) + 1), sample_slice=slice(0, ns_used))
    col = realdata.recentred(col, center)
    half = 0.5 / col.pvp["SCSS"] * 0.999
    for k1, k2 in (("TOA1", "TOA2"), ("TOAE1", "TOAE2")):
        if k1 in col.pvp:
            col.pvp[k1], col.pvp[k2] = -half, half
    col.xml = cio._sync_xml(col)
    timings["load_s"] = time.perf_counter() - t
    rg, az = resolution(col)
    print(f"collect {col.num_vectors} x {col.num_samples}, graze {col.graze_deg:.1f}, res {rg:.3f} x {az:.3f} m;"
          f" scene {sc.shape} @ {sc.res} m", flush=True)

    kv = lambda items: {k: v for k, v in (i.split("=", 1) for i in items)}
    lst = lambda s: tuple(x for x in s.split(",") if x)
    S = scatter.generate(sc, col, density=a.density, outer_halfwidth_m=a.outer, outer_cell_m=a.outer_cell,
                         seed=a.seed, max_points=a.max_points or None, remap=kv(a.remap), drop=lst(a.drop),
                         lattice=lst(a.lattice), lattice_density=a.lattice_density, lattice_rcs=a.lattice_rcs,
                         top_offsets_db={k: float(v) for k, v in kv(a.top_offset).items()},
                         wall_offsets_db={k: float(v) for k, v in kv(a.wall_offset).items()},
                         dihedral_len=a.dihedral_len, dihedral_loss_db=a.dihedral_loss_db,
                         hardpoint_density=a.hardpoints, hardpoint_rcs_db=a.hardpoint_rcs_db,
                         facade_rcs_db=a.facade_rcs_db, water_multibounce=a.multibounce,
                         street_clutter_density=a.street_clutter, street_clutter_rcs_db=a.street_clutter_rcs_db)
    timings["scatter"] = S.timings
    print(f"scatterers {len(S):,} {S.info}  ({S.timings['total_s']:.1f}s)", flush=True)
    if a.export_points:
        from rfecho import pointexport

        pm = pointexport.export(S, sc, a.export_points, title=os.path.basename(a.out))
        print(f"points: {pm['n']:,} of {pm['n_total']:,} -> {a.export_points}", flush=True)
        if a.points_only:
            return

    sig, st = synth.synth_fx(col, S.pts, S.amps, eps=a.eps, device=a.device, precision=a.precision)
    timings["synth_s"] = st.seconds
    timings["synth_geometry_s"] = st.geometry_s
    timings["synth_nufft_s"] = st.nufft_s
    timings["contributions_per_s"] = st.contributions_per_s
    print(f"synth {st.seconds:.1f}s  ({st.contributions_per_s / 1e9:.2f} G contributions/s)", flush=True)

    if a.nesz_db is not None:
        var = 10 ** (a.nesz_db / 10) * rg * az * col.num_vectors * col.num_samples
        rng = np.random.default_rng(a.seed + 99)
        sig += (np.sqrt(var / 2) * (rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape))
                ).astype(np.complex64)

    jam = None
    if a.jam or a.jam_config:
        nv = 10 ** ((a.nesz_db if a.nesz_db is not None else -20.0) / 10) * rg * az * col.num_vectors * col.num_samples
        jam = interference.from_cli(a, sig, col, nv, out_json=os.path.splitext(a.out)[0] + "_jam.json")
    t = time.perf_counter()
    cio.write_cphd(a.out, col, sig, tropo="zero")
    timings["write_s"] = time.perf_counter() - t
    meta = {"args": vars(a), "timings": timings, "scatterers": S.info, "n_scatterers": len(S),
            "resolution_m": [rg, az], "center_ecef": list(map(float, center))}
    if jam:
        meta["interference"] = {k: v for k, v in jam.items() if k != "emitters"}
        meta["interference"]["emitters"] = [{k: v for k, v in e.items() if k != "per_pulse_jnr_db"}
                                            for e in jam["emitters"]]
    if a.form:
        meta["form"] = form_image(a.out, a.extent or 2 * (a.half_size or sc.shape[0] * sc.res / 2), a.spacing)
    timings["total_s"] = time.perf_counter() - t_all
    with open(os.path.splitext(a.out)[0] + "_run.json", "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print(json.dumps(timings, indent=1, default=str))


def form_image(path, extent, spacing, backend="auto", png=None):
    import fastsar
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = time.perf_counter()
    out = fastsar.form_cphd(path, backend=backend, spacing=(spacing, spacing), extent=(extent, extent))
    dt = time.perf_counter() - t
    img = np.abs(np.asarray(out["image"]))
    np.save(os.path.splitext(path)[0] + "_img.npy", img.astype(np.float32))
    db = 20 * np.log10(img + 1e-12)
    ref = np.median(db[np.isfinite(db)])
    png = png or os.path.splitext(path)[0] + "_img.png"
    plt.imsave(png, db.T[::-1], cmap="gray", vmin=ref - 12, vmax=ref + 28)
    print(f"focused {img.shape} in {dt:.1f}s -> {png}", flush=True)
    return {"form_s": dt, "png": png, "shape": img.shape}


if __name__ == "__main__":
    main()
