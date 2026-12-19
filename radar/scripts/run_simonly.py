#!/usr/bin/env python
"""Simulate a scene where no real collect exists: borrow a real Umbra collect's geometry (graze, aperture,
bandwidth), move it to the scene origin with a chosen look direction, pick the pulse window and decimation from
the scene size, synthesise, focus, and export the scatterers for the 3-D viewer.

    python scripts/run_simonly.py --name ggb --scene runs/simonly/ggb/scene --source-head runs/ucdavis/head.cphd \
        --look-az 266 --work runs/simonly/ggb [--az-res 0.5] [--device gpu] [--points-only]
look-az: azimuth (deg from north, clockwise) from the scene towards the radar, e.g. perpendicular to a bridge.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rfecho import cphd_io as cio, regeom, scene as scn, umbra  # noqa: E402
import run_sim  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--source-head", required=True, help="header-only (or full) CPHD whose geometry is borrowed")
    ap.add_argument("--look-az", type=float, default=None)
    ap.add_argument("--work", required=True)
    ap.add_argument("--az-res", type=float, default=0.5)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--density", type=float, default=16.0)
    ap.add_argument("--spacing", type=float, default=0.25)
    ap.add_argument("--points-only", action="store_true")
    ap.add_argument("--sim-arg", action="append", default=[])
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    sc = scn.load_scene_pack(a.scene)
    src = cio.load_collect(a.source_head)
    lat, lon, hae = sc.origin_llh
    col = regeom.retarget(src, lat, lon, hae, a.look_az)
    head = os.path.join(a.work, "head.cphd")
    cio.write_cphd(head, col, None, tropo="keep")
    col = cio.load_collect(head)
    p0, p1 = umbra.aperture_window(col, sc.origin_ecef, a.az_res)
    hs = sc.shape[0] * sc.res / 2
    lo = float(np.nanmin(sc.dtm if sc.dtm is not None else sc.dsm)) - sc.origin_llh[2]
    hi = float(np.nanmax(sc.dsm)) - sc.origin_llh[2]
    corners = [sc.enu_to_ecef([x, y, z]) for x in (-hs, hs) for y in (-hs, hs) for z in (lo, hi)]
    ps, ss = umbra.auto_steps(col, sc.origin_ecef, corners, p0, p1)
    print(f"[{a.name}] look az {col.azimuth_deg:.1f}, graze {col.graze_deg:.1f}, pulses {p0}:{p1}, steps {ps},{ss}",
          flush=True)
    sim = os.path.join(a.work, "sim.cphd")
    args = ["--cphd", head, "--scene", a.scene, "--out", sim, "--pulse-step", str(ps), "--sample-step", str(ss),
            "--pulse-slice", f"{p0}:{p1}", "--device", a.device, "--eps", "1e-6", "--density", str(a.density),
            "--nesz-db", "-18", "--drop", "", "--lattice", "steel_structure",
            "--dihedral-len", "0.5", "--dihedral-loss-db", "-6", "--hardpoints", "0.03", "--hardpoint-rcs-db", "0",
            "--facade-rcs-db", "0", "--multibounce", "--export-points", os.path.join(a.work, "points"),
            "--spacing", str(a.spacing)]
    args += ["--points-only"] if a.points_only else ["--form"]
    run_sim.main(args + a.sim_arg)
    with open(os.path.join(a.work, "simonly.json"), "w") as f:
        json.dump({"name": a.name, "source_head": a.source_head, "look_az_deg": a.look_az, "pulses": [p0, p1],
                   "steps": [ps, ss], "graze_deg": col.graze_deg}, f, indent=1)


if __name__ == "__main__":
    main()
