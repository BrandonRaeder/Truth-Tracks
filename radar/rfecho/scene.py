"""Scene packs: gridded DSM + material + optional colour/water rasters on a local ENU grid.

Grid convention: pixel (i, j) centre is at east = x0 + j*res, north = y0 - i*res (row 0 is the north edge),
up = height (m, HAE after conversion) about the ENU origin `origin_llh`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .cphd_io import _enu_basis, llh_to_ecef


@dataclass
class ScenePack:
    dsm: np.ndarray                 # (H, W) float32, metres HAE
    material: np.ndarray            # (H, W) integer material ids
    res: float                      # metres per pixel
    origin_llh: tuple               # (lat, lon, hae) of the ENU origin
    x0: float = 0.0                 # east of pixel (0, 0) centre
    y0: float = 0.0                 # north of pixel (0, 0) centre
    rgb: np.ndarray | None = None   # (H, W, 3) uint8 or float in [0, 1]
    water: np.ndarray | None = None  # (H, W) bool
    dtm: np.ndarray | None = None   # (H, W) bare earth, metres HAE
    legend: dict = field(default_factory=dict)   # material id -> material name
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.dsm.shape

    @property
    def origin_ecef(self):
        return llh_to_ecef(*self.origin_llh)

    @property
    def enu_basis(self):
        """(3, 3) rows e, n, u in ECEF."""
        return np.stack(_enu_basis(self.origin_llh[0], self.origin_llh[1]))

    def enu_to_ecef(self, enu):
        return self.origin_ecef + np.asarray(enu, np.float64) @ self.enu_basis

    def ecef_to_enu(self, ecef):
        return (np.asarray(ecef, np.float64) - self.origin_ecef) @ self.enu_basis.T

    def pixel_enu(self, i, j):
        return self.x0 + np.asarray(j) * self.res, self.y0 - np.asarray(i) * self.res

    def crop(self, half_size_m):
        """Square crop of +-half_size_m about the ENU origin."""
        h, w = self.shape
        jc, ic = (0 - self.x0) / self.res, (self.y0 - 0) / self.res
        n = int(round(half_size_m / self.res))
        i0, i1 = max(0, int(ic) - n), min(h, int(ic) + n)
        j0, j1 = max(0, int(jc) - n), min(w, int(jc) + n)
        sl = (slice(i0, i1), slice(j0, j1))
        f = lambda a: None if a is None else a[sl]
        return ScenePack(self.dsm[sl], self.material[sl], self.res, self.origin_llh,
                         self.x0 + j0 * self.res, self.y0 - i0 * self.res, f(self.rgb), f(self.water),
                         f(self.dtm), self.legend, self.meta)


def load_scene_pack(path, geoid_offset_m=None) -> ScenePack:
    """Load a Truth Tracks scene pack directory (scene.json + .npy rasters).

    scene.json keys used: res_m, origin_lat, origin_lon, origin_h (HAE), x0, y0 (optional, default: grid centred
    on the origin), height_ref ("hae" | "msl"/"orthometric"), geoid_undulation_m. Heights given as orthometric are
    converted to HAE by adding the geoid undulation (geoid_offset_m overrides the file).
    """
    with open(os.path.join(path, "scene.json")) as f:
        meta = json.load(f)
    ld = lambda name: np.load(os.path.join(path, name)) if os.path.exists(os.path.join(path, name)) else None
    dsm = ld("dsm.npy").astype(np.float32)
    mat = ld("material.npy")
    dtm = ld("dtm.npy")
    rgb = ld("rgb.npy")
    water = ld("water.npy")
    legend = {}
    lp = os.path.join(path, "material_legend.json")
    if os.path.exists(lp):
        with open(lp) as f:
            raw = json.load(f)
        legend = {int(k): v for k, v in raw.items()} if isinstance(raw, dict) else {i: v for i, v in enumerate(raw)}
    res = float(meta.get("res_m", meta.get("resolution_m", 1.0)))
    h, w = dsm.shape
    x0 = float(meta.get("x0", -(w - 1) / 2 * res))
    y0 = float(meta.get("y0", (h - 1) / 2 * res))
    href = str(meta.get("height_ref", "hae")).lower()
    off = geoid_offset_m
    if off is None:
        off = float(meta.get("geoid_undulation_m", 0.0)) if href not in ("hae", "ellipsoid", "wgs84") else 0.0
    dsm = dsm + np.float32(off)
    if dtm is not None:
        dtm = dtm.astype(np.float32) + np.float32(off)
    origin = (float(meta["origin_lat"]), float(meta["origin_lon"]), float(meta.get("origin_h", 0.0)) +
              (off if meta.get("origin_h_ref", href) not in ("hae", "ellipsoid", "wgs84") else 0.0))
    return ScenePack(dsm, mat, res, origin, x0, y0, rgb, None if water is None else water.astype(bool), dtm,
                     legend, meta)


def synthetic_port(size_m=400.0, res=0.5, origin_llh=(33.745705, -118.235770, -36.24), seed=1) -> ScenePack:
    """Small synthetic port: water basin, wharf, container stacks, a warehouse, some trees and a crane-ish block."""
    rng = np.random.default_rng(seed)
    n = int(round(size_m / res))
    x = (np.arange(n) - (n - 1) / 2) * res
    X, Y = np.meshgrid(x, -x)
    base = origin_llh[2]
    dsm = np.full((n, n), base + 3.0, np.float32)        # wharf deck 3 m above water
    mat = np.full((n, n), 2, np.uint8)                   # 2 = asphalt/concrete deck
    water = Y > size_m * 0.25
    dsm[water] = base
    mat[water] = 0
    # container stacks: blocks 12 x 2.4 m, 2-5 high (2.6 m each), in rows
    for r0 in np.arange(-size_m * 0.4, size_m * 0.15, 16.0):
        for c0 in np.arange(-size_m * 0.45, size_m * 0.05, 14.0):
            for k in range(4):
                hgt = 2.6 * rng.integers(1, 6)
                m = (X >= c0) & (X < c0 + 12.2) & (Y >= r0 + k * 2.5) & (Y < r0 + k * 2.5 + 2.44)
                dsm[m] = base + 3.0 + hgt
                mat[m] = 3                               # 3 = painted corrugated steel
    # warehouse
    m = (X > size_m * 0.12) & (X < size_m * 0.42) & (Y > -size_m * 0.35) & (Y < -size_m * 0.05)
    dsm[m] = base + 3.0 + 14.0
    mat[m] = 4                                           # 4 = metal roof
    # grass + trees strip
    m = (Y < -size_m * 0.42)
    mat[m] = 5                                           # 5 = grass
    for _ in range(40):
        cx, cy, rr = rng.uniform(-size_m / 2, size_m / 2), rng.uniform(-size_m / 2, -size_m * 0.42), rng.uniform(2, 5)
        t = (X - cx) ** 2 + (Y - cy) ** 2 < rr ** 2
        dsm[t] = np.maximum(dsm[t], base + 3.0 + rng.uniform(6, 12))
        mat[t] = 6                                       # 6 = tree canopy
    legend = {0: "water_calm", 2: "concrete", 3: "steel_painted", 4: "metal_roof", 5: "grass", 6: "tree_broadleaf"}
    return ScenePack(dsm, mat, res, origin_llh, float(x[0]), float(-x[0]), None, water, None, legend,
                     {"synthetic": True})
