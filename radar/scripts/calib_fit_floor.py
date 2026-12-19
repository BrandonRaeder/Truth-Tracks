"""Floor-aware fit on calib_sigma0 samples: real = o_s + 10log10(10^((model + c_m)/10) + 10^(N_s/10)).

Cells are (site, material, model-dB bin) medians. Natural-surface gauge (pixel-weighted c over GAUGE = 0).
"""
import json, sys, os
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(__file__))
from calib_sigma0 import GAUGE

sites = sys.argv[1].split(",") if len(sys.argv) > 1 else ["intel", "ucdavis", "thacker", "centerfield"]
cells = []
for s in sites:
    d = np.load(f"runs/calib/{s}_samples.npz")
    for m in np.unique(d["mat"]):
        q = d["mat"] == m
        for a in range(-40, 15, 3):
            k = q & (d["model"] >= a) & (d["model"] < a + 3)
            if k.sum() >= 60:
                cells.append((s, str(m), float(np.median(d["model"][k])), float(np.median(d["real"][k])), int(k.sum())))
mats = sorted({c[1] for c in cells})
S = {s: i for i, s in enumerate(sites)}; M = {m: i for i, m in enumerate(mats)}
ns, nm = len(sites), len(mats)
w = np.sqrt(np.array([c[4] for c in cells], float)); w /= w.max()
nat = np.array([sum(c[4] for c in cells if c[1] == m) if m in GAUGE else 0 for m in mats], float)

def res(p):
    o, N, cm = p[:ns], p[ns:2 * ns], p[2 * ns:]
    r = []
    for (s, m, mod, real, n) in cells:
        pred = o[S[s]] + 10 * np.log10(10 ** ((mod + cm[M[m]]) / 10) + 10 ** (N[S[s]] / 10))
        r.append(real - pred)
    r = np.array(r) * w
    gauge = 10.0 * (nat @ cm) / max(nat.sum(), 1)
    prior = 0.05 * cm                      # weak shrinkage to the model
    return np.concatenate([r, [gauge], prior])

p0 = np.concatenate([[np.median([c[3] - c[2] for c in cells if c[0] == s]) for s in sites], np.full(ns, -20.0), np.zeros(nm)])
sol = least_squares(res, p0, loss="soft_l1", f_scale=1.0)
p = sol.x
out = {"sites": {s: {"offset_db": p[S[s]], "floor_db_model_units": p[ns + S[s]]} for s in sites},
       "material_offset_db": {}}
for m in mats:
    n = sum(c[4] for c in cells if c[1] == m)
    per = {}
    for s in sites:
        cs = [c for c in cells if c[1] == m and c[0] == s]
        if cs:
            per[s] = sum(c[4] for c in cs)
    out["material_offset_db"][m] = {"c_db": p[2 * ns + M[m]], "n": n, "sites": per}
json.dump(out, open("runs/calib/calib_floor.json", "w"), indent=1)
for s in sites:
    print(f"{s:12s} offset {p[S[s]]:7.1f}  floor {p[ns+S[s]]:6.1f} dB (model units)")
for m in sorted(mats, key=lambda m: -out['material_offset_db'][m]['n']):
    e = out["material_offset_db"][m]
    print(f"{m:24s} c={e['c_db']:+5.1f}  n={e['n']:7d}  sites={list(e['sites'])}")
