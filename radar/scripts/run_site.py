#!/usr/bin/env python
"""Real vs simulated comparison for any site with an Umbra CPHD and US lidar. No site-specific code.

    python scripts/run_site.py --name iowa --cphd "<s3 key | https URL | local .cphd>" --work runs/iowa \
        [--center LAT,LON] [--half-size 600] [--res 0.5] [--az-res 0.5] [--device gpu] [--density 16]

Stages (each skipped when its output exists, so a rerun resumes):
 1. header + PVPs of the CPHD (ranged download for a URL)
 2. scene pack from 3DEP lidar + WorldCover around the centre (default: the CPHD's IARP)
 3. pulse window (--az-res) and decimation steps chosen from the scene size
 4. real data: ranged download of that pulse window, re-centre + filter-decimate
 5. simulated echo on the same decimated grid (scripts/run_sim.py)
 6. FastSAR focus of both, geocode north up on the scene grid, register, statistics, side-by-side PNG
Outputs in --work: scene/, real.cphd, sim.cphd, compare/side_by_side.png, compare/compare.json, site.json.
"""
import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rfecho import cphd_io as cio, compare, realdata, scene as scn, sitebuild, umbra  # noqa: E402
import run_sim  # noqa: E402


def collect_month(col):
    e = cio._find(ET.fromstring(col.xml), "Global/Timeline/CollectionStart")
    return int(e.text.strip()[5:7]) if e is not None and e.text else 6


def crop_for_month(m):
    return "crop_tall" if 6 <= m <= 9 else "crop_low" if m in (5, 10) else "bare_soil_moist"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cphd", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--center", default="")
    ap.add_argument("--half-size", type=float, default=600.0)
    ap.add_argument("--res", type=float, default=0.5)
    ap.add_argument("--az-res", type=float, default=None, help="use the central part of the aperture for this "
                    "azimuth resolution [m] (smaller download); default: all pulses")
    ap.add_argument("--geoid", type=float, default=None)
    ap.add_argument("--ept", default=None, help="lidar project name (default: newest covering the site)")
    ap.add_argument("--water", default="freshwater_lake", help="material for water (e.g. water_harbour for sea)")
    ap.add_argument("--crop", default=None, help="material for cropland (default: from the collect month)")
    ap.add_argument("--conifer", default=None, choices=["yes", "no"])
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--density", type=float, default=16.0)
    ap.add_argument("--outer", type=float, default=0.0)
    ap.add_argument("--nesz-db", type=float, default=-18.0)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--spacing", type=float, default=0.25)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--sim-arg", action="append", default=[], help="extra run_sim.py argument (repeatable), "
                    "e.g. --sim-arg=--wall-offset --sim-arg=building_generic=-3")
    ap.add_argument("--steps", default="", help="force PULSE_STEP,SAMPLE_STEP")
    ap.add_argument("--pulses", default="", help="force the pulse window P0:P1")
    ap.add_argument("--download", action="store_true", help="download the pulse window to disk instead of streaming")
    ap.add_argument("--real-only", action="store_true", help="stop after the real data: also form and geocode it "
                    "to real_geo.npy (float16 dB, to hand to the machine that runs the simulation)")
    ap.add_argument("--real-geo", default="", help="use this geocoded real image (from --real-only) instead of "
                    "processing the real data here")
    ap.add_argument("--redo", default="", help="comma list of stages to redo: scene,real,sim,compare")
    a = ap.parse_args(argv)
    W = a.work
    os.makedirs(W, exist_ok=True)
    redo = set(filter(None, a.redo.split(",")))
    T = {}
    info_path = os.path.join(W, "site.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}

    t = time.perf_counter()
    head = os.path.join(W, "head.cphd")
    col = umbra.fetch_header(a.cphd, head)
    T["header_s"] = time.perf_counter() - t
    iarp = col.iarp_llh
    lat, lon = (map(float, a.center.split(","))) if a.center else (float(iarp[0]), float(iarp[1]))
    month = collect_month(col)
    print(f"[{a.name}] {col.num_vectors} pulses x {col.num_samples} samples, graze {col.graze_deg:.1f}, "
          f"IARP {iarp[0]:.5f},{iarp[1]:.5f},{iarp[2]:.1f} m, month {month}", flush=True)

    sdir = os.path.join(W, "scene")
    if "scene" in redo or not os.path.exists(os.path.join(sdir, "scene.json")):
        t = time.perf_counter()
        sitebuild.build_site(lat, lon, sdir, half_size_m=a.half_size, res=a.res, geoid=a.geoid,
                             ref_llh=tuple(map(float, iarp)), ept_name=a.ept, water_material=a.water,
                             conifer=None if a.conifer is None else a.conifer == "yes",
                             crop_material=a.crop or crop_for_month(month))
        T["scene_s"] = time.perf_counter() - t
    sc = scn.load_scene_pack(sdir)
    center = sc.origin_ecef

    # aperture window and decimation
    p0, p1 = (map(int, a.pulses.split(":"))) if a.pulses else umbra.aperture_window(col, center, a.az_res)
    h_lo, h_hi = float(np.nanmin(sc.dtm if sc.dtm is not None else sc.dsm)), float(np.nanmax(sc.dsm))
    hs = a.half_size + a.outer
    corners = [sc.enu_to_ecef([x, y, z - sc.origin_llh[2]]) for x in (-hs, hs) for y in (-hs, hs) for z in (h_lo, h_hi)]
    if a.steps:
        ps, ss = map(int, a.steps.split(","))
    else:
        ps, ss = umbra.auto_steps(col, center, corners, p0, p1)
    npo = (p1 - p0) // ps
    print(f"[{a.name}] pulses {p0}:{p1} ({p1 - p0}), steps {ps},{ss} -> {npo} x {col.num_samples // ss}", flush=True)
    info.update(name=a.name, cphd=a.cphd, center=[lat, lon], iarp=list(map(float, iarp)), month=month,
                graze_deg=col.graze_deg, pulses=[p0, p1], steps=[ps, ss], half_size=a.half_size,
                scene=json.load(open(os.path.join(sdir, "scene.json"))))

    real = os.path.join(W, "real.cphd")
    if not a.real_geo and ("real" in redo or not os.path.exists(real)):
        t = time.perf_counter()
        if os.path.exists(a.cphd) or a.download:
            sig = umbra.signal_window(a.cphd, col, p0, p1, out_npy=os.path.join(W, "signal_window.npy"))
        else:
            sig = umbra.RangedSignal(a.cphd, col, p0, p1)
        T["fetch_s"] = time.perf_counter() - t
        t = time.perf_counter()
        realdata.filter_decimate(None, real, center_ecef=center, pulse_step=ps, sample_step=ss,
                                 pulse_slice=slice(p0, p1), collect=col, signal=sig, signal_row0=p0,
                                 tmp_path=os.path.join(W, "tmp_range.npy"))
        T["real_decimate_s"] = time.perf_counter() - t
        for f in ("tmp_range.npy",):
            try:
                os.remove(os.path.join(W, f))
            except OSError:
                pass

    if a.real_only:
        t = time.perf_counter()
        ro = compare.form(real, 2 * a.half_size, a.spacing, a.backend)
        compare.save_geo(os.path.join(W, "real_geo.npy"), compare.geocode(ro, sc, 0.5))
        T["form_real_s"] = time.perf_counter() - t
        info.setdefault("timings", {}).update(T)
        with open(info_path, "w") as f:
            json.dump(info, f, indent=1, default=str)
        print(f"[{a.name}] real-only done: {os.path.join(W, 'real_geo.npy')}", flush=True)
        return

    sim = os.path.join(W, "sim.cphd")
    if "sim" in redo or not os.path.exists(sim):
        t = time.perf_counter()
        args = ["--cphd", head, "--scene", sdir, "--out", sim, "--pulse-step", str(ps), "--sample-step", str(ss),
                "--pulse-slice", f"{p0}:{p1}", "--device", a.device, "--eps", str(a.eps), "--density", str(a.density),
                "--outer", str(a.outer), "--nesz-db", str(a.nesz_db), "--drop", "", "--lattice", "steel_structure",
                "--dihedral-len", "0.5", "--dihedral-loss-db", "-6",
                "--hardpoints", "0.03", "--hardpoint-rcs-db", "0", "--facade-rcs-db", "0", "--multibounce"]
        run_sim.main(args + a.sim_arg)
        T["sim_s"] = time.perf_counter() - t
        info["sim_run"] = json.load(open(os.path.splitext(sim)[0] + "_run.json"))

    cdir = os.path.join(W, "compare")
    if "compare" in redo or not os.path.exists(os.path.join(cdir, "compare.json")) or {"real", "sim"} & redo:
        t = time.perf_counter()
        ext = 2 * a.half_size
        ro = None if a.real_geo else compare.form(real, ext, a.spacing, a.backend)
        so = compare.form(sim, ext, a.spacing, a.backend)
        T["form_s"] = time.perf_counter() - t
        res = compare.compare(ro, so, sc, cdir, title=f"{a.name}  {info['scene'].get('lidar_project', '')}",
                              real_geo=compare.load_geo(a.real_geo) if a.real_geo else None)
        info["compare"] = res
        print(json.dumps(res, indent=1), flush=True)
    info.setdefault("timings", {}).update(T)
    with open(info_path, "w") as f:
        json.dump(info, f, indent=1, default=str)


if __name__ == "__main__":
    main()
