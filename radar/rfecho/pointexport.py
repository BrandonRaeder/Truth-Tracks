"""Export modelled scatterers for 3-D viewing: a subsample in scene ENU (metres from the scene origin, up =
height above the origin), kind and brightness, as points_bin.wasm (raw binary; .wasm because web hosts serve that type) + points.json (read by viewer/points.html)."""
from __future__ import annotations

import json
import os

import numpy as np

from . import cphd_io as cio

KINDS = ["surface", "wall", "wall-ground corner", "outer clutter", "lattice", "hard point", "facade window",
         "water double bounce", "water triple bounce"]


def export(S, scene, out_dir, max_points=2_000_000, seed=0, title=""):
    """Write out_dir/points_bin.wasm (N*12 bytes float32 xyz, N bytes kind, N bytes brightness, then N float16 sigma0 dB: sigma0 for
    surface/wall samples (kinds 0, 1), RCS dBsm for discrete reflectors) and
    points.json. Keeps the strongest quarter of the budget outright and a uniform sample of the rest, so bright
    reflectors are never dropped."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    pw = np.abs(S.amps).astype(np.float64) ** 2
    n = len(pw)
    if n > max_points:
        k = max_points // 4
        top = np.argpartition(pw, n - k)[n - k:]
        rest = np.setdiff1d(np.arange(n), top, assume_unique=True)
        idx = np.concatenate([top, rng.choice(rest, max_points - k, replace=False)])
    else:
        idx = np.arange(n)
    o = cio.llh_to_ecef(*scene.origin_llh)
    E = np.stack(cio._enu_basis(scene.origin_llh[0], scene.origin_llh[1]), 1)
    enu = ((S.pts[idx] - o) @ E).astype(np.float32)
    db = 10 * np.log10(np.maximum(pw[idx], 1e-30))
    ref = float(np.median(10 * np.log10(np.maximum(pw[pw > 0], 1e-30)))) if (pw > 0).any() else 0.0
    lo, hi = ref - 15.0, ref + 45.0
    b = np.clip((db - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    kind = S.kind[idx].astype(np.uint8)
    s0 = (S.s0_db[idx] if S.s0_db is not None else np.full(len(idx), np.nan)).astype("<f2")
    with open(os.path.join(out_dir, "points_bin.wasm"), "wb") as f:
        f.write(enu.astype("<f4").tobytes())
        f.write(kind.tobytes())
        f.write(b.tobytes())
        f.write(s0.tobytes())
    counts = np.bincount(S.kind, minlength=len(KINDS))
    meta = {"title": title, "bin": "points_bin.wasm", "n": int(len(idx)), "n_total": int(n), "kinds": KINDS,
            "kind_counts_total": [int(c) for c in counts[:len(KINDS)]],
            "brightness_db": [lo, hi], "sigma0_kinds": [0, 1],
            "sigma0_db_range": [float(np.nanpercentile(s0[np.isin(kind, (0, 1))], 1)) if np.isin(kind, (0, 1)).any() else -30.0,
                                float(np.nanpercentile(s0[np.isin(kind, (0, 1))], 99.5)) if np.isin(kind, (0, 1)).any() else 10.0], "frame": "scene ENU metres from the scene origin",
            "origin_llh": [float(x) for x in scene.origin_llh],
            "extent": [float(v) for v in np.r_[enu.min(0), enu.max(0)]], "info": S.info}
    with open(os.path.join(out_dir, "points.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    return meta
