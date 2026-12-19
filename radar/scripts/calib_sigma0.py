"""Measure per-material sigma0 offsets (real Umbra minus model) on the comparison sites.

For each site: local incidence from the DSM and the collect's look vector, shadow/layover/edge masks, the real
geocoded image (uncalibrated dB) multilooked to 2 m and registered to the model image. Then a robust two-way fit
real - model = site_offset + material_offset(+ incidence bin), with the natural-surface classes as the gauge.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rfecho import cphd_io, compare, materials, scatter  # noqa: E402
from rfecho.scene import load_scene_pack  # noqa: E402

LOOK = 4                    # 0.5 m -> 2 m
GAUGE = ("grass_short", "grass_tall", "crop_low", "bare_soil_dry", "bare_soil_moist", "shrub")
INC_BINS = np.array([0, 20, 30, 40, 50, 60, 70, 90])


def ml(x, look=LOOK):
    h, w = (x.shape[0] // look) * look, (x.shape[1] // look) * look
    return x[:h, :w].reshape(h // look, look, w // look, look).mean((1, 3))


def site_samples(run_dir):
    sc = load_scene_pack(os.path.join(run_dir, "scene"))
    col = cphd_io.load_collect(os.path.join(run_dir, "head.cphd"))
    u, graze = scatter.look_geometry(col, sc)
    res = sc.res
    dsm = sc.dsm.astype(np.float32)
    dtm = sc.dtm.astype(np.float32)
    mat = sc.material.astype(np.int64)
    water = np.zeros(dsm.shape, bool) if sc.water is None else sc.water.astype(bool)
    names = {int(k): str(v) for k, v in sc.legend.items()}
    rf = {k: materials.resolve_material(v) for k, v in names.items()}
    rf_name = {k: materials.MATERIAL_NAMES[i] for k, i in rf.items()}

    # local incidence from a lightly smoothed DSM (rows run north -> south)
    z = ndimage.gaussian_filter(dsm, 1.0)
    gy, gx = np.gradient(z, res)
    n = np.stack([-gx, gy, np.ones_like(z)], -1)          # d/drow = -d/dnorth
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    cosi = np.clip(n @ u.astype(np.float32), -1, 1)
    inc = np.degrees(np.arccos(cosi))

    hv = scatter.shadow_height(dsm, res, u, graze)
    lit = dsm >= hv - 0.3
    nd = dsm - dtm
    tall = nd > 2.5
    # layover/edge exclusion: ground cells near tall objects, roof cells near roof edges
    near_tall = ndimage.maximum_filter(tall, size=int(25 / res))
    roofish = np.isin(mat, [k for k, v in rf_name.items() if "roof" in v or v in ("concrete_smooth",)])
    roof_core = ndimage.binary_erosion(roofish & tall, iterations=int(3 / res))
    canopy = np.isin(mat, [k for k, v in rf_name.items() if "canopy" in v])
    canopy_core = ndimage.binary_erosion(canopy, iterations=int(3 / res))
    uniform = ndimage.minimum_filter(mat, size=int(4 / res)) == ndimage.maximum_filter(mat, size=int(4 / res))
    ok = lit & uniform & (inc < 85) & ((~near_tall) | roof_core | canopy_core)

    # model mean sigma0 (dB), no texture
    model = np.full(dsm.shape, np.nan, np.float32)
    for k, i in rf.items():
        m = mat == k
        if m.any():
            model[m] = materials.sigma0_curve(i, np.radians(inc[m]), band="X", pol="VV", db=True)
    real = compare.load_geo(os.path.join(run_dir, "real_geo.npy")).astype(np.float64)   # linear intensity
    rv = np.isfinite(real) & (real > 0)
    R = compare._db(ml(np.where(rv, real, 0)) / np.maximum(ml(rv.astype(float)), 1e-9))
    M = compare._db(ml(np.where(np.isfinite(model), 10 ** (model / 10), 0)))
    V = (ml((ok & rv & np.isfinite(model)).astype(float)) > 0.999)
    dy, dx, pk = compare.register(R, M, V & np.isfinite(R), look=1, max_shift_px=20)
    M = np.roll(M, (-dy, -dx), (0, 1))   # register: shift of b that matches a
    V2 = np.roll(V, (-dy, -dx), (0, 1)) & V
    MAT = ml(mat.astype(float))
    INC = ml(inc)
    sel = V2 & np.isfinite(R) & (MAT == np.round(MAT))
    mids = MAT[sel].astype(int)
    return dict(name=os.path.basename(run_dir.rstrip("/")), graze=float(np.degrees(graze)), shift=(int(dy), int(dx)), peak=pk,
                mat=np.array([rf_name[m] for m in mids]), inc=INC[sel], real=R[sel], model=M[sel],
                water_frac=float(water.mean()))


def fit(samples, iters=20):
    sites = [s["name"] for s in samples]
    mats = sorted(set(np.concatenate([s["mat"] for s in samples])))
    off_s = {s: 0.0 for s in sites}
    off_m = {m: 0.0 for m in mats}
    r_all = [(s["name"], s["mat"], s["real"] - s["model"]) for s in samples]
    for _ in range(iters):
        for sn, ma, r in r_all:
            off_s[sn] = float(np.median(r - np.array([off_m[m] for m in ma]))) if len(r) else 0.0
        for m in mats:
            rr = np.concatenate([r[ma == m] - off_s[sn] for sn, ma, r in r_all])
            off_m[m] = float(np.median(rr)) if len(rr) else 0.0
        # gauge: pixel-weighted natural-surface classes average 0
        g = [(off_m[m], sum(int((ma == m).sum()) for _, ma, _ in r_all)) for m in mats if m in GAUGE]
        if g:
            w = sum(c for _, c in g)
            gm = sum(o * c for o, c in g) / max(w, 1)
            for m in mats:
                off_m[m] -= gm
            for s in sites:
                off_s[s] += gm
    # per material x incidence bin and per site breakdown
    table = {}
    for m in mats:
        rows = []
        for a, b in zip(INC_BINS[:-1], INC_BINS[1:]):
            rr = np.concatenate([(r - off_s[sn])[(ma == m) & (s["inc"] >= a) & (s["inc"] < b)]
                                 for (sn, ma, r), s in zip(r_all, samples)])
            rows.append(dict(inc=[int(a), int(b)], n=int(len(rr)), med=float(np.median(rr)) if len(rr) > 50 else None))
        per_site = {}
        for (sn, ma, r) in r_all:
            k = ma == m
            if k.sum() > 200:
                per_site[sn] = dict(n=int(k.sum()), med=float(np.median(r[k] - off_s[sn])),
                                    iqr=float(np.subtract(*np.percentile(r[k], [75, 25]))))
        n = sum(int((ma == m).sum()) for _, ma, _ in r_all)
        table[m] = dict(offset_db=off_m[m], n=n, by_inc=rows, by_site=per_site)
    return off_s, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--sites", default="intel,ucdavis,houston,savannah,thacker,centerfield")
    ap.add_argument("--out", default="runs/calib")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    samples = []
    for s in a.sites.split(","):
        d = site_samples(os.path.join(a.runs, s))
        print(f"{d['name']}: graze {d['graze']:.1f} shift {d['shift']} peak {d['peak']:.2f} n={len(d['real'])}", flush=True)
        samples.append(d)
        np.savez_compressed(os.path.join(a.out, f"{d['name']}_samples.npz"), mat=d["mat"], inc=d["inc"],
                            real=d["real"], model=d["model"])
    off_s, table = fit(samples)
    json.dump(dict(site_offset_db=off_s, materials=table,
                   sites={s["name"]: dict(graze=s["graze"], shift=s["shift"], peak=s["peak"]) for s in samples}),
              open(os.path.join(a.out, "calib.json"), "w"), indent=1)
    print("site offsets:", {k: round(v, 1) for k, v in off_s.items()})
    for m, t in sorted(table.items(), key=lambda kv: -kv[1]["n"]):
        bs = " ".join(f"{k}:{v['med']:+.1f}" for k, v in t["by_site"].items())
        print(f"{m:24s} n={t['n']:8d} off={t['offset_db']:+5.1f}  | {bs}")


if __name__ == "__main__":
    main()
