import sys as _tt_sys, pathlib as _tt_pl
_tt_sys.path.insert(0, str(_tt_pl.Path(__file__).resolve().parents[2] / 'tools'))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cupy as cp
from rfecho import cphd_io as cio, movers as mvs, scatter, scene as scn, mover_gpu
from rfecho.mover_shadow import ShadowedMovers
from rfecho.synth import SynthStats
R = str(WORK_ROOT / 'Saved/Runs/radar'); T = ""; V = R + "/videosar/alki"
sc = scn.load_scene_pack(T + "/Saved/Runs/radar/results/ue_packs/ecology_alki_classes_v3_lanes_v1")
M, meta = mvs.load_movers(V + "/alki_heli_movers.npz", seed=0)
colf = cio.load_collect(V + "/run_heli_gpubench/head.cphd")
S = scatter.generate(sc, colf, density=16.0, outer_halfwidth_m=0.0, seed=0, drop=(), lattice=("steel_structure",),
                     dihedral_len=0.5, dihedral_loss_db=-6, hardpoint_density=0.03, hardpoint_rcs_db=0.0,
                     facade_rcs_db=0.0, water_multibounce=True)
sm = ShadowedMovers(M, S.pts, S.amps, sc, colf, progress=False)
p = int(sys.argv[1])
pvp = colf.pvp; origin = np.asarray(colf.srp, np.float64)
B = np.asarray(sc.enu_basis, np.float64); o = np.asarray(sc.origin_ecef, np.float64) - origin
t = np.asarray(pvp["TxTime"], np.float64) - float(pvp["TxTime"][0])
tx = np.asarray(pvp["TxPos"], np.float64) - origin
dev = sm.device_arrays(cp)
mp, ma = sm.scatterers(cp, dev, t[p], tx[p], B, o)
ma = ma.get(); ar = ma.real.astype(np.float32); ai = ma.imag.astype(np.float32)
nzb = (ar != 0) | (ai != 0)
dbg = {}
out = np.empty((1, colf.num_samples), np.complex64)
sl = slice(p, p + 1)
mover_gpu.synth_movers_batched(sm, "X", "VV", B, o, t[sl], tx[sl], (np.asarray(pvp["RcvPos"]) - origin)[sl],
                               (np.asarray(pvp["SRPPos"]) - origin)[sl], np.asarray(pvp["SC0"])[sl],
                               np.asarray(pvp["SCSS"])[sl], int(colf.sgn), colf.num_samples, 1e-6, out, SynthStats(),
                               progress=False, debug=dbg)
C = dbg["C"][0]; P = dbg["P"]
nzn = C != 0
print("P", P, "nonzero base", nzb.sum(), "new", nzn.sum(), " movers base/new", nzb[:P].sum(), nzn[:P].sum(),
      " cands base/new", nzb[P:].sum(), nzn[P:].sum())
diff = np.flatnonzero(nzb != nzn)
print("differing indices", len(diff), diff[:20])
both = nzb & nzn
# amplitude comparison: |c| = |a| (phase factor unit)
am = np.abs(ar + 1j * ai); cm = np.abs(C)
rel = np.abs(cm[both] - am[both]) / am[both]
print("amp rel diff on common: max", rel.max(), "count>1e-6", (rel > 1e-6).sum())
if len(diff):
    for i in diff[:10]:
        print(i, "base", ar[i], ai[i], "new", C[i])
bad = np.flatnonzero(both)[rel > 1e-6][:10]
for i in bad:
    print("amp", i, am[i], cm[i])
