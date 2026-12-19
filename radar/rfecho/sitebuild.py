"""Build a scene pack for any US site from public data, with no site-specific code.

Heights: USGS 3DEP lidar read straight from the Entwine Point Tiles in s3://usgs-lidar-public (EPSG:3857,
NAVD88 metres). Land cover: ESA WorldCover 2021 (10 m). Materials come from the lidar classification
(building, vegetation, water, bridge, wires/towers), WorldCover, lidar intensity (asphalt vs concrete),
slope (rock) and height above ground, with per-building random roof types.

    pack = build_site(lat, lon, out_dir, half_size_m=600, res=0.5, geoid=None, ref_llh=(lat, lon, hae))

The pack is the format scene.load_scene_pack reads (scene.json + dsm/dtm/material/water .npy +
material_legend.json), heights NAVD88 with geoid_undulation_m giving HAE = H + N.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import io
import json
import math
import os
import re
import time
import urllib.request

import numpy as np
from scipy import ndimage

from . import cphd_io as cio

EPT_ROOT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/"
WC_ROOT = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
R_MERC = 6378137.0

# WorldCover classes
WC_TREE, WC_SHRUB, WC_GRASS, WC_CROP, WC_BUILT, WC_BARE, WC_SNOW, WC_WATER, WC_WETLAND, WC_MANGROVE, WC_MOSS = \
    10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100

LEGEND = ["unknown", "asphalt_aged", "concrete_rough", "gravel", "bare_soil_dry", "sand_dry", "grass_short",
          "grass_tall", "shrub", "crop_low", "ploughed_field", "deciduous_canopy", "conifer_canopy", "wetland_marsh",
          "granite", "scree_talus", "snow_dry", "freshwater_lake", "water_harbour", "membrane_roof", "gravel_roof",
          "metal_roof_flat", "metal_roof_corrugated", "tile_roof", "steel_structure", "vehicles", "concrete_smooth",
          "asphalt_new", "rail_ballast", "crop_tall", "bare_soil_moist", "bridge_deck"]
MID = {n: i for i, n in enumerate(LEGEND)}


def _get(url, tries=4, rng=None):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def merc(lat, lon):
    return R_MERC * np.radians(lon), R_MERC * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def unmerc(x, y):
    return np.degrees(2 * np.arctan(np.exp(np.asarray(y) / R_MERC)) - np.pi / 2), np.degrees(np.asarray(x) / R_MERC)


# ------------------------------------------------------------------------------------------------- EPT
def ept_index():
    """{project: {"b": bounds (EPSG:3857 xmin, ymin, zmin, xmax, ymax, zmax), "n": points}}, cached in data/."""
    p = os.path.join(os.path.dirname(__file__), "data", "ept_index.json.gz")
    if not os.path.exists(p):
        build_ept_index(p)
    with gzip.open(p, "rt") as f:
        return json.load(f)


def build_ept_index(path):
    names, tok = [], None
    while True:
        q = {"list-type": "2", "delimiter": "/"}
        if tok:
            q["continuation-token"] = tok
        x = _get(EPT_ROOT + "?" + __import__("urllib.parse").parse.urlencode(q)).decode()
        names += re.findall(r"<Prefix>([^<]*)/</Prefix>", x)
        m = re.search(r"<NextContinuationToken>([^<]*)<", x)
        if not m:
            break
        tok = m.group(1)

    def one(n):
        try:
            e = json.loads(_get(EPT_ROOT + n + "/ept.json", tries=2))
            return n, {"b": [round(v) for v in e["boundsConforming"]], "n": e["points"]}
        except Exception:
            return n, None
    with cf.ThreadPoolExecutor(64) as ex:
        idx = {n: v for n, v in ex.map(one, names) if v}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(idx, f)


def _year(name):
    m = re.findall(r"(?:19|20)(\d\d)", name)
    yrs = [int("20" + y) for y in m if 0 <= int(y) <= 40]
    b = re.search(r"_[A-D](\d\d)$", name)          # USGS "B22"/"D23" suffix
    if b:
        yrs.append(2000 + int(b.group(1)))
    return max(yrs) if yrs else 0


def find_ept(lat, lon, half_size_m=600, prefer=None):
    """Lidar projects whose bounds cover the square, newest first (by the year in the project name)."""
    idx = ept_index()
    x, y = merc(lat, lon)
    d = half_size_m / math.cos(math.radians(lat))
    hits = [n for n, v in idx.items() if v["b"][0] <= x - d and x + d <= v["b"][3] and v["b"][1] <= y - d and y + d <= v["b"][4]]
    hits.sort(key=lambda n: (n != prefer, -_year(n), "FullState" in n, idx[n]["n"]))
    return hits


class EPT:
    def __init__(self, name):
        self.name = name
        self.base = EPT_ROOT + name + "/"
        self.info = json.loads(_get(self.base + "ept.json"))
        self.bounds = np.array(self.info["bounds"], float)
        self._hier = {}

    def _hierarchy(self, key):
        if key not in self._hier:
            self._hier[key] = json.loads(_get(self.base + f"ept-hierarchy/{key}.json"))
        return self._hier[key]

    def node_bounds(self, d, x, y, z):
        b = self.bounds
        size = (b[3:] - b[:3]) / 2 ** d
        lo = b[:3] + size * np.array([x, y, z])
        return lo, lo + size

    def nodes(self, bbox, max_depth=None):
        """Keys of data nodes whose xy bounds overlap bbox (xmin, ymin, xmax, ymax), all depths."""
        out = []
        stack = [(0, 0, 0, 0)]
        hier = self._hierarchy("0-0-0-0")
        counts = dict(hier)
        while stack:
            d, x, y, z = stack.pop()
            key = f"{d}-{x}-{y}-{z}"
            c = counts.get(key)
            if c is None:
                continue
            if c == -1:
                counts.update(self._hierarchy(key))
                c = counts[key]
                if c == -1:
                    continue
            lo, hi = self.node_bounds(d, x, y, z)
            if hi[0] < bbox[0] or lo[0] > bbox[2] or hi[1] < bbox[1] or lo[1] > bbox[3]:
                continue
            if c > 0:
                out.append(key)
            if max_depth is None or d < max_depth:
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            stack.append((d + 1, 2 * x + dx, 2 * y + dy, 2 * z + dz))
        return out

    def iter(self, bbox, workers=16, progress=True):
        """Points in bbox (EPSG:3857), one dict per data node (x, y, z float64, cls, ret, nret, intensity)."""
        import laspy

        keys = self.nodes(bbox)
        t0 = time.perf_counter()

        def one(k):
            las = laspy.read(io.BytesIO(_get(self.base + f"ept-data/{k}.laz")))
            x, y = np.asarray(las.x), np.asarray(las.y)
            m = (x >= bbox[0]) & (x <= bbox[2]) & (y >= bbox[1]) & (y <= bbox[3])
            return dict(x=x[m], y=y[m], z=np.asarray(las.z)[m], cls=np.asarray(las.classification)[m].astype(np.uint8),
                        ret=np.asarray(las.return_number)[m].astype(np.uint8),
                        nret=np.asarray(las.number_of_returns)[m].astype(np.uint8),
                        intensity=np.asarray(las.intensity)[m].astype(np.float32))

        npts = 0
        with cf.ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(one, k) for k in keys[:2 * workers]]
            nxt = len(futs)
            for i in range(len(keys)):
                p = futs[i].result()
                futs[i] = None
                if nxt < len(keys):
                    futs.append(ex.submit(one, keys[nxt]))
                    nxt += 1
                npts += len(p["x"])
                if progress and i % 200 == 0:
                    print(f"  lidar {i}/{len(keys)} nodes, {npts:,} points, {time.perf_counter() - t0:.0f}s", flush=True)
                yield p
        if progress:
            print(f"  lidar {npts:,} points from {len(keys)} nodes in {time.perf_counter() - t0:.0f}s", flush=True)


class _Cells:
    """Streaming per-cell reductions of lidar points on the n x n ENU grid."""

    def __init__(self, lat, lon, n, res):
        self.n, self.res, self.x0 = n, res, -(n - 1) / 2 * res
        self.o = cio.llh_to_ecef(lat, lon, 0.0)
        self.e_, self.n_, _ = cio._enu_basis(lat, lon)
        N = n * n
        self.dsm = np.full(N, -np.inf)
        self.dtm = np.full(N, np.inf)
        self.top = np.zeros(N, np.uint8)
        self.isum = np.zeros(N)
        self.icnt = np.zeros(N)
        self.c = {k: np.zeros(N, np.float32) for k in ("water", "ng", "multi", "veg", "bld", "wire", "brg")}
        self.npts = 0

    def add(self, p):
        plat, plon = unmerc(p["x"], p["y"])
        rel = cio.llh_to_ecef(plat, plon, np.zeros_like(plat)) - self.o
        E, Nn = rel @ self.e_, rel @ self.n_
        j = np.rint((E - self.x0) / self.res).astype(np.int64)
        i = np.rint((-self.x0 - Nn) / self.res).astype(np.int64)
        inb = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        cls = p["cls"]
        good = inb & ~np.isin(cls, (7, 18))
        self.npts += int(inb.sum())
        lin = (i * self.n + j)[good]
        Z, cls, ret, nret = p["z"][good].astype(np.float64), cls[good], p["ret"][good], p["nret"][good]
        if not len(lin):
            return
        # highest point per cell in this chunk, then merge
        order = np.lexsort((Z, lin))
        lg = lin[order]
        last = np.r_[lg[1:] != lg[:-1], True]
        cells, zmax, cmax = lg[last], Z[order][last], cls[order][last]
        up = zmax > self.dsm[cells]
        self.dsm[cells[up]] = zmax[up]
        self.top[cells[up]] = cmax[up]
        g = np.isin(cls, (2, 9))
        np.minimum.at(self.dtm, lin[g], Z[g])
        lr = ret == nret
        self.isum += np.bincount(lin[lr], weights=p["intensity"][good][lr], minlength=self.n * self.n)
        self.icnt += np.bincount(lin[lr], minlength=self.n * self.n)
        ng = ~g
        for k, m in (("water", cls == 9), ("ng", ng), ("multi", ng & (nret > 1)), ("veg", np.isin(cls, (3, 4, 5))),
                     ("bld", cls == 6), ("wire", np.isin(cls, (14, 15, 16))), ("brg", cls == 17)):
            self.c[k] += np.bincount(lin[m], minlength=self.n * self.n)


# ------------------------------------------------------------------------------------------------- rasters
def _fill_nearest(a, valid):
    if valid.all():
        return a
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def _worldcover(lat, lon, half_deg_lat, half_deg_lon):
    import rasterio
    from rasterio.windows import from_bounds

    la0, lo0 = int(math.floor(lat / 3) * 3), int(math.floor(lon / 3) * 3)
    name = f"ESA_WorldCover_10m_2021_v200_{'N' if la0 >= 0 else 'S'}{abs(la0):02d}{'E' if lo0 >= 0 else 'W'}{abs(lo0):03d}_Map.tif"
    with rasterio.open("/vsicurl/" + WC_ROOT + name) as ds:
        w = from_bounds(lon - half_deg_lon, lat - half_deg_lat, lon + half_deg_lon, lat + half_deg_lat, ds.transform)
        w = w.round_offsets().round_lengths()
        arr = ds.read(1, window=w)
        tr = ds.window_transform(w)
    return arr, tr


def geoid_from_pyproj(lat, lon):
    """NAVD88 (GEOID18) undulation via PROJ if the grid is installed, else EGM96; None if neither."""
    try:
        import pyproj
        from pyproj import Transformer
        pyproj.network.set_network_enabled(True)
        for crs in ("EPSG:4979", ):
            for v in ("EPSG:4269+5703", "EPSG:4326+5773"):
                t = Transformer.from_crs(v, crs, always_xy=True)
                _, _, h = t.transform(lon, lat, 0.0)
                if np.isfinite(h) and abs(h) > 1e-6:
                    return float(h)
    except Exception:
        pass
    return None


def build_site(lat, lon, out_dir, half_size_m=600.0, res=0.5, geoid=None, ref_llh=None, ept_name=None,
               water_material=None, conifer=None, crop_material="crop_low", seed=0, progress=True):
    """Build a scene pack centred on (lat, lon). Geoid undulation N: `geoid` if given, else PROJ GEOID18 (CONUS
    projects), else ref_llh's HAE minus the lidar ground there (ref_llh: (lat, lon, hae) of a ground point with
    known ellipsoidal height, e.g. a CPHD's IARP). crop_material: what WorldCover cropland is. Returns the pack dir."""
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    names = [ept_name] if ept_name else find_ept(lat, lon, half_size_m)
    if not names:
        raise RuntimeError(f"no 3DEP lidar project covers {lat}, {lon}")
    origin = (lat, lon, 0.0)
    pad = 20.0
    n = int(round(2 * half_size_m / res))
    x0 = -(n - 1) / 2 * res
    # mercator bbox covering the ENU square (+pad)
    k = 1 / math.cos(math.radians(lat))
    cx, cy = merc(lat, lon)
    d = (half_size_m + pad) * k * 1.01
    bbox = (cx - d, cy - d, cx + d, cy + d)
    # WorldCover on the grid
    hlat = (half_size_m + pad) / 111000.0
    hlon = hlat * k
    wc, tr = _worldcover(lat, lon, hlat, hlon)
    jj, ii = np.meshgrid(x0 + np.arange(n) * res, -x0 - np.arange(n) * res)
    glat = lat + ii / 111132.0
    glon = lon + jj / (111320.0 * math.cos(math.radians(lat)))
    col = ((glon - tr.c) / tr.a).astype(int).clip(0, wc.shape[1] - 1)
    row = ((glat - tr.f) / tr.e).astype(int).clip(0, wc.shape[0] - 1)
    lc = wc[row, col]

    # lidar rarely returns from open water: judge coverage on land
    land = lc != WC_WATER
    if land.mean() < 0.05:
        land[:] = True
    best = None
    for nm in names:
        if progress:
            print(f"lidar project {nm}", flush=True)
        acc = _Cells(lat, lon, n, res)
        for p in EPT(nm).iter(bbox, progress=progress):
            acc.add(p)
        # the bounds test is a box; need real coverage of the square (cells with a point, at 2 m)
        hit = np.isfinite(acc.dsm).reshape(n, n)
        cov = float(ndimage.maximum_filter(hit, max(1, int(round(2.0 / res))))[land].mean())
        if progress:
            print(f"  coverage {cov:.2f}", flush=True)
        if best is None or cov > best[0]:
            best = (cov, nm, acc)
        if cov > 0.95:
            break
    cov, ept_name, acc = best
    if cov < 0.5:
        raise RuntimeError(f"lidar projects {names} cover too little here (best {cov:.2f})")
    o, e_, n_ = acc.o, acc.e_, acc.n_
    sh = (n, n)
    dsm = np.where(np.isfinite(acc.dsm), acc.dsm, np.nan).reshape(sh)
    dtm = np.where(np.isfinite(acc.dtm), acc.dtm, np.nan).reshape(sh)
    dv = np.isfinite(dsm)
    top_cls = acc.top.reshape(sh)
    inten = (acc.isum / np.maximum(acc.icnt, 1)).reshape(sh)
    water_pts = acc.c["water"].reshape(sh) > 0
    C = {k: v.reshape(sh) for k, v in acc.c.items()}

    # fill
    gv = np.isfinite(dtm)
    if gv.sum() < 100:
        raise RuntimeError("almost no ground points")
    dtm = ndimage.median_filter(_fill_nearest(dtm, gv), size=3) if gv.mean() < 0.999 else dtm
    dtm = _fill_nearest(dtm, gv) if not gv.all() else dtm
    dsm = np.where(dv, dsm, np.nan)
    dsm = _fill_nearest(dsm, dv)
    dsm = np.maximum(dsm, dtm)
    nd = dsm - dtm

    # water: lidar water class or WorldCover water without non-ground returns above it
    # (lidar over open water returns from wave crests and spray: allow up to 3 m there)
    water = (water_pts & (nd < 1.0)) | ((lc == WC_WATER) & (nd < 3.0))
    water = ndimage.binary_opening(water, iterations=2)
    water = ndimage.binary_fill_holes(water) & (nd < 1.0) | water
    lab, nlab = ndimage.label(water)
    for w in range(1, nlab + 1):
        m = lab == w
        if m.sum() < 400:
            water[m] = False
            continue
        lvl = float(np.nanmedian(dtm[m]))
        dsm[m] = dtm[m] = lvl
    nd = dsm - dtm

    # slope of the bare earth
    gy, gx = np.gradient(ndimage.gaussian_filter(dtm, 2), res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    elev = float(np.nanmedian(dtm))
    if conifer is None:
        conifer = elev > 900 or abs(lat) > 45
    rng = np.random.default_rng(seed)

    mat = np.full((n, n), MID["grass_short"], np.uint8)
    # ground cover from WorldCover
    lut = {WC_TREE: "grass_tall", WC_SHRUB: "shrub", WC_GRASS: "grass_short", WC_CROP: crop_material,
           WC_BUILT: "asphalt_aged", WC_BARE: "bare_soil_dry", WC_SNOW: "snow_dry", WC_WETLAND: "wetland_marsh",
           WC_MANGROVE: "wetland_marsh", WC_MOSS: "grass_short", WC_WATER: "bare_soil_moist"}
    for c, name in lut.items():
        mat[lc == c] = MID.get(name, MID["bare_soil_dry"])
    # built ground: lidar intensity separates dark asphalt from bright concrete
    inten = ndimage.median_filter(inten, size=7)
    b = (lc == WC_BUILT) & (nd < 0.5)
    if b.any():
        thr = np.percentile(inten[b & (inten > 0)], 65) if (b & (inten > 0)).any() else np.inf
        mat[b & (inten > thr)] = MID["concrete_rough"]
    # bare / rocky
    rock = (slope > 30) & np.isin(lc, (WC_BARE, WC_SHRUB, WC_GRASS, WC_TREE)) & (nd < 1.0)
    mat[rock] = MID["granite"]
    mat[(slope > 22) & (slope <= 30) & (lc == WC_BARE)] = MID["scree_talus"]
    # above-ground objects: classify connected components by their lidar classes and return structure, so
    # unclassified projects still separate trees (multiple returns, rough) from roofs (single returns, planar)
    cnt_hi, c_multi, c_veg, c_bld, c_wire, c_brg = (C[k].astype(float) for k in ("ng", "multi", "veg", "bld", "wire", "brg"))
    rough = np.abs(dsm - ndimage.median_filter(dsm, size=5))
    obj = ndimage.binary_opening(ndimage.median_filter(nd, size=3) > 2.0) & ~water
    lab, nb = ndimage.label(obj)
    shrub = (nd > 0.3) & (nd <= 2.0) & ~water & (lc != WC_BUILT) & (lc != WC_WATER)
    mat[shrub & (lc != WC_CROP)] = MID["shrub"]
    if nb:
        ids = np.arange(1, nb + 1)
        S = lambda a: np.asarray(ndimage.sum(a, lab, ids))
        area = S(np.ones_like(nd)) * res ** 2
        tot = np.maximum(S(cnt_hi), 1)
        f_multi, f_veg, f_bld, f_wire, f_brg = S(c_multi) / tot, S(c_veg) / tot, S(c_bld) / tot, S(c_wire) / tot, S(c_brg) / tot
        f_rough = S(rough) / np.maximum(S(np.ones_like(nd)), 1)
        hmax = np.asarray(ndimage.maximum(nd, lab, ids))
        kind = np.zeros(nb + 1, np.int8)      # 1 veg, 2 building, 3 steel, 4 vehicle, 5 bridge, 6 terrain
        classified = (f_veg + f_bld + f_wire + f_brg) > 0.3
        k = np.where(classified,
                     np.select([f_brg > 0.4, f_wire > 0.3, f_bld >= f_veg], [5, 3, 2], 1),
                     np.select([(f_multi > 0.35) | (f_rough > 0.8), area >= 25], [1, 2], 3))
        k = np.where((k == 2) & (area < 25) & (hmax < 4.0), 4, k)
        k = np.where((k == 3) & (hmax < 4.0) & (area < 40), 4, k)
        # return-structure guesses with no built-up land cover nearby are terrain (lava, boulders, cliff edges
        # missed by the ground filter), not man-made
        near_built = ndimage.binary_dilation(lc == WC_BUILT, iterations=max(1, int(round(30 / res))))
        f_built = S(near_built) / np.maximum(S(np.ones_like(nd)), 1)
        k = np.where(~classified & np.isin(k, (2, 3, 4)) & (f_built < 0.05), 6, k)
        # unclassified objects standing mostly over open water are bridges / piers (open below); return structure
        # cannot tell a deck with cables and water seen through gaps from canopy, so this also overrides "tree"
        # (water share within 30 m of each cell: a deck is narrow, the water is beside and under it)
        wet = ndimage.uniform_filter(((lc == WC_WATER) | water).astype(np.float32), int(round(60 / res)))
        f_wet = S(wet) / np.maximum(S(np.ones_like(nd)), 1)
        k = np.where((~classified | (k == 1)) & (f_wet > 0.35) & (area > 200), 5, k)
        kind[1:] = k
        K = kind[lab]
        mat[K == 1] = MID["conifer_canopy" if conifer else "deciduous_canopy"]
        mat[K == 3] = MID["steel_structure"]
        mat[K == 4] = MID["vehicles"]
        # bridges: the deck is open below (bridge_deck); parts well above the deck (towers, pylons) are solid
        deck = K == 5
        if deck.any():
            med = np.zeros(nb + 1)
            med[1:] = np.asarray(ndimage.median(dsm, lab, ids))
            mat[deck] = MID["bridge_deck"]
            mat[deck & (dsm > med[lab] + 10.0)] = MID["steel_structure"]
        mat[K == 6] = MID["scree_talus"]
        roofs = np.array([MID[r] for r in ("membrane_roof", "gravel_roof", "metal_roof_flat",
                                           "metal_roof_corrugated", "tile_roof")])
        big = np.r_[False, area > 2000]
        pick = np.where(big, rng.choice([0, 0, 1, 2, 3], nb + 1), rng.choice([4, 4, 2, 0], nb + 1))
        bm = K == 2
        mat[bm] = roofs[pick[lab[bm]]]
        meta_objects = {name: int((kind[1:] == v).sum()) for v, name in
                        ((1, "trees"), (2, "buildings"), (3, "steel"), (4, "vehicles"), (5, "bridges"),
                                       (6, "terrain_relabelled"))}
    else:
        meta_objects = {}
    # water
    mat[water] = MID[water_material or "freshwater_lake"]

    # geoid: lidar heights are orthometric (NAVD88 in CONUS); HAE = H + N
    n_ref = None
    if ref_llh is not None:
        rr = cio.llh_to_ecef(*ref_llh[:2], 0.0) - o
        ri, rj = int(round((-x0 - rr @ n_) / res)), int(round((rr @ e_ - x0) / res))
        r = int(round(50 / res))
        if 0 <= ri < n and 0 <= rj < n:
            win = dtm[max(0, ri - r):ri + r, max(0, rj - r):rj + r]
            n_ref = float(ref_llh[2]) - float(np.median(win))
    N, gsrc = None, None
    if isinstance(geoid, (int, float)):
        N, gsrc = float(geoid), "given"
    elif not ept_name.startswith(("HI_", "AK_", "PR_", "GU_", "VI_", "AS_")):
        N = geoid_from_pyproj(lat, lon)
        gsrc = "pyproj GEOID18" if N is not None else None
    if N is None and n_ref is not None:
        N, gsrc = n_ref, "reference HAE at the centre minus lidar ground"
    if N is None:
        raise RuntimeError("no geoid undulation: pass geoid=N or ref_llh=(lat, lon, hae), or install PROJ grids")

    np.save(os.path.join(out_dir, "dsm.npy"), dsm.astype(np.float32))
    np.save(os.path.join(out_dir, "dtm.npy"), dtm.astype(np.float32))
    np.save(os.path.join(out_dir, "material.npy"), mat)
    np.save(os.path.join(out_dir, "water.npy"), water)
    with open(os.path.join(out_dir, "material_legend.json"), "w") as f:
        json.dump({str(i): nm for i, nm in enumerate(LEGEND)}, f, indent=0)
    meta = dict(res_m=res, origin_lat=lat, origin_lon=lon, origin_h=float(np.median(dtm[n // 2 - 4:n // 2 + 4,
                                                                                          n // 2 - 4:n // 2 + 4])),
                origin_h_ref="msl", height_ref="msl", geoid_undulation_m=N, geoid_source=gsrc, geoid_check_from_ref=n_ref, x0=x0, y0=-x0,
                shape=[n, n], lidar_project=ept_name, lidar_year=_year(ept_name), landcover="ESA WorldCover 2021",
                n_points=int(acc.npts), conifer=bool(conifer), objects=meta_objects, builder="rfecho.sitebuild")
    with open(os.path.join(out_dir, "scene.json"), "w") as f:
        json.dump(meta, f, indent=1)
    quicklook(out_dir, dsm, mat, water)
    if progress:
        print(f"scene pack {out_dir} {n}x{n} @ {res} m, N={N:.2f} ({gsrc}), {time.perf_counter() - t0:.0f}s", flush=True)
    return out_dir


def quicklook(out_dir, dsm, mat, water):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ls = matplotlib.colors.LightSource(315, 45)
    hs = ls.hillshade(dsm, vert_exag=2)
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    ax[0].imshow(hs, cmap="gray")
    ax[0].set_title("lidar DSM (hillshade)")
    cmap = plt.get_cmap("tab20", len(LEGEND))
    ax[1].imshow(mat, cmap=cmap, vmin=-0.5, vmax=len(LEGEND) - 0.5, interpolation="nearest")
    ax[1].set_title("materials")
    present = np.unique(mat)
    handles = [matplotlib.patches.Patch(color=cmap(int(m)), label=LEGEND[m]) for m in present]
    ax[1].legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.8)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "quicklook.png"), dpi=90)
    plt.close(fig)
