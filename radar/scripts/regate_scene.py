#!/usr/bin/env python
"""Apply the sitebuild terrain gate to an existing scene pack built from a lidar project without building/veg
classes: above-ground components labelled roof/steel/vehicle with no WorldCover built-up within 30 m become
scree_talus.   python scripts/regate_scene.py runs/kilauea/scene"""
import json, math, os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rfecho import sitebuild as sb  # noqa: E402

d = sys.argv[1]
sc = json.load(open(os.path.join(d, "scene.json")))
leg = {v: int(k) for k, v in json.load(open(os.path.join(d, "material_legend.json"))).items()}
dsm, dtm = np.load(os.path.join(d, "dsm.npy")), np.load(os.path.join(d, "dtm.npy"))
mat, water = np.load(os.path.join(d, "material.npy")), np.load(os.path.join(d, "water.npy")).astype(bool)
n, res, lat, lon = dsm.shape[0], sc["res_m"], sc["origin_lat"], sc["origin_lon"]
x0 = -(n - 1) / 2 * res
h = (n * res / 2 + 50) / 111000.0
wc, tr = sb._worldcover(lat, lon, h, h / math.cos(math.radians(lat)))
jj, ii = np.meshgrid(x0 + np.arange(n) * res, -x0 - np.arange(n) * res)
glat, glon = lat + ii / 111132.0, lon + jj / (111320.0 * math.cos(math.radians(lat)))
lc = wc[((glat - tr.f) / tr.e).astype(int).clip(0, wc.shape[0] - 1), ((glon - tr.c) / tr.a).astype(int).clip(0, wc.shape[1] - 1)]
nd = dsm - dtm
obj = ndimage.binary_opening(ndimage.median_filter(nd, size=3) > 2.0) & ~water
lab, nb = ndimage.label(obj)
ids = np.arange(1, nb + 1)
man = np.isin(mat, [leg[m] for m in ("membrane_roof", "gravel_roof", "metal_roof_flat", "metal_roof_corrugated",
                                     "tile_roof", "steel_structure", "vehicles") if m in leg])
near = ndimage.binary_dilation(lc == sb.WC_BUILT, iterations=int(round(30 / res)))
cnt = np.maximum(ndimage.sum(np.ones_like(nd), lab, ids), 1)
f_man = ndimage.sum(man, lab, ids) / cnt
f_built = ndimage.sum(near, lab, ids) / cnt
flip = np.r_[False, (f_man > 0.5) & (f_built < 0.05)]
m = flip[lab] & man
# small objects outside components (vehicles under the 2 m opening) far from built-up too
m |= man & ~near & (lab == 0)
mat[m] = leg["scree_talus"]
np.save(os.path.join(d, "material.npy"), mat)
objs = sc.get("objects", {})
objs["terrain_relabelled"] = int(flip.sum())
sc["objects"] = objs
sc["terrain_gate"] = "roof/steel/vehicle components without WorldCover built-up within 30 m -> scree_talus"
json.dump(sc, open(os.path.join(d, "scene.json"), "w"), indent=1)
print(f"relabelled {int(flip.sum())} components, {int(m.sum())} cells; man-made cells left {int(np.isin(mat, [leg[x] for x in ('membrane_roof','gravel_roof','metal_roof_flat','metal_roof_corrugated','tile_roof','steel_structure','vehicles') if x in leg]).sum())}")
