"""Clutter from outside the main scene: antenna sidelobes, range ambiguities and azimuth ambiguities, on a curved
earth with real terrain and land cover.

    from rfecho import farclutter as fc
    far = fc.make_far_clutter(col, native_prf=info["native_prf_hz"], exclude_half_m=600)  # info from orbit.build_collect
    sig_far, st = fc.synth_far(col, far, device="gpu")
    signal = sig_main + sig_far                     # synthesis is linear; add before noise / EMI / ADC

What is modelled
- Every coarse ground cell inside the illuminated region (two-way antenna gain above `floor_db` relative to the SRP)
  whose echo lands in the receive window of some pulse: band k = 0 (same pulse, outside the scene), and range
  ambiguities k = +-1, +-2 ... (echo of the pulse transmitted k PRIs earlier).
- Points sit on the WGS84 ellipsoid + Copernicus GLO-30 heights (+ EGM geoid), so far points have the right range and
  incidence; land cover from ESA WorldCover drives sigma0 through rfecho.materials, with speckle, K-texture and Poisson
  bright scatterers in built-up cells (ships / cranes / buildings are what make visible ghosts).
- Per pulse: transmit position at TxTime - k PRI (from a polynomial fit of the track), receive position of the current
  pulse, delay relative to the current pulse's SRP reference, two-way gain from rfecho.antenna (real Umbra pattern by
  default) with spotlight steering, interpolated between gain nodes along the aperture, and a hard receive-window gate.
- Azimuth ambiguities come out of the physics as long as the pulse grid is the native PRF. When the collect was
  decimated in slow time (cio.decimate pulse_step > 1), pass native_prf: each point is then kept only while its
  Doppler, aliased at the native PRF, falls inside the decimated band, which is what a presum / decimation filter
  does to real data. Native-PRF ambiguities therefore survive decimation, and the extra aliasing that decimation alone
  would create does not.

Not modelled: transmit-pulse eclipsing (blind ranges are simply not recorded), partial-pulse capture at window edges,
multipath, and lobe-by-lobe pattern structure beyond the tabulated region (mean envelope there).
"""
from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import antenna, cphd_io as cio, geo

CACHE = os.path.join(os.path.expanduser("~"), ".cache", "rfecho")

# WorldCover class -> (material, bright-scatterer density per km^2, texture nu)
WC_MATERIAL = {
    10: ("deciduous_canopy", 0.5, 4.0), 20: ("shrub", 0.2, 6.0), 30: ("grass_short", 0.2, 8.0),
    40: ("crop_low", 0.3, 6.0), 50: ("building_generic", 60.0, 0.6), 60: ("bare_soil_dry", 0.1, 8.0),
    70: ("snow_dry", 0.0, 10.0), 80: ("water_rough", 0.0, 20.0), 90: ("wetland_marsh", 0.2, 5.0),
    95: ("wetland_marsh", 0.2, 5.0), 100: ("grass_short", 0.1, 8.0), 0: ("water_rough", 0.0, 20.0),
}
KIND_LAND, KIND_WATER, KIND_BUILT, KIND_BRIGHT, KIND_USER = 0, 1, 2, 3, 4


@dataclass
class FarClutter:
    pos: np.ndarray                  # (K, 3) ECEF float64
    amp: np.ndarray                  # (K,) complex64: sqrt(sigma0 * A) speckle, times range-spreading vs the SRP
    band: np.ndarray                 # (K,) int8 range-ambiguity index k (0: same pulse)
    kind: np.ndarray                 # (K,) uint8 KIND_*
    gain_db_coa: np.ndarray          # (K,) two-way gain at COA relative to the SRP (dB)
    native_prf: float
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.amp)

    def subset(self, m):
        return FarClutter(self.pos[m], self.amp[m], self.band[m], self.kind[m], self.gain_db_coa[m], self.native_prf,
                          dict(self.info))

    @staticmethod
    def concat(parts):
        parts = [p for p in parts if p is not None and len(p)]
        return FarClutter(np.concatenate([p.pos for p in parts]), np.concatenate([p.amp for p in parts]),
                          np.concatenate([p.band for p in parts]), np.concatenate([p.kind for p in parts]),
                          np.concatenate([p.gain_db_coa for p in parts]), parts[0].native_prf, dict(parts[0].info))


# ----------------------------------------------------------------------------------------------- public rasters
def _read_tile(url, bounds, shape, resampling):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    try:
        with rasterio.open("/vsicurl/" + url) as ds:
            w = from_bounds(*bounds, ds.transform)
            return ds.read(1, window=w, out_shape=shape, boundless=True, fill_value=0,
                           resampling=getattr(Resampling, resampling)).astype(np.float32)
    except Exception:
        return None


def lat_lon_rasters(lat0, lat1, lon0, lon1, res_deg, landcover=True, dem=True, workers=8):
    """Copernicus GLO-30 DEM (EGM2008 heights, m) and ESA WorldCover 2021 classes resampled to a regular lat/lon grid
    (row 0 = north). Missing tiles (open ocean) give height 0 and class 80 (water). Cached in ~/.cache/rfecho."""
    import concurrent.futures as cf

    nlat = max(2, int(math.ceil((lat1 - lat0) / res_deg)))
    nlon = max(2, int(math.ceil((lon1 - lon0) / res_deg)))
    key = hashlib.md5(repr((round(lat0, 6), round(lat1, 6), round(lon0, 6), round(lon1, 6), res_deg, landcover,
                            dem)).encode()).hexdigest()[:16]
    os.makedirs(CACHE, exist_ok=True)
    cpath = os.path.join(CACHE, f"farrasters_{key}.npz")
    if os.path.exists(cpath):
        d = np.load(cpath)
        return d["h"], d["lc"], d["lat"], d["lon"]
    lat = lat1 - (np.arange(nlat) + 0.5) * (lat1 - lat0) / nlat
    lon = lon0 + (np.arange(nlon) + 0.5) * (lon1 - lon0) / nlon
    H = np.zeros((nlat, nlon), np.float32)
    LC = np.full((nlat, nlon), 80, np.uint8)
    jobs = []
    if dem:
        for la in range(int(math.floor(lat0)), int(math.floor(lat1)) + 1):
            for lo in range(int(math.floor(lon0)), int(math.floor(lon1)) + 1):
                n = f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
                jobs.append(("h", f"https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif", la, lo, 1, "bilinear"))
    if landcover:
        for la in range(int(math.floor(lat0 / 3)) * 3, int(math.floor(lat1 / 3)) * 3 + 1, 3):
            for lo in range(int(math.floor(lon0 / 3)) * 3, int(math.floor(lon1 / 3)) * 3 + 1, 3):
                n = (f"ESA_WorldCover_10m_2021_v200_{'N' if la >= 0 else 'S'}{abs(la):02d}"
                     f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_Map.tif")
                jobs.append(("lc", "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/" + n, la, lo, 3,
                             "mode"))

    def run(j):
        what, url, la, lo, size, rs = j
        b = (max(lon0, lo), max(lat0, la), min(lon1, lo + size), min(lat1, la + size))
        if b[0] >= b[2] or b[1] >= b[3]:
            return None
        i0 = int(round((lat1 - b[3]) / (lat1 - lat0) * nlat))
        i1 = int(round((lat1 - b[1]) / (lat1 - lat0) * nlat))
        j0 = int(round((b[0] - lon0) / (lon1 - lon0) * nlon))
        j1 = int(round((b[2] - lon0) / (lon1 - lon0) * nlon))
        if i1 <= i0 or j1 <= j0:
            return None
        a = _read_tile(url, b, (i1 - i0, j1 - j0), rs)
        return what, (i0, i1, j0, j1), a

    with cf.ThreadPoolExecutor(workers) as ex:
        for r in ex.map(run, jobs):
            if r is None or r[2] is None:
                continue
            what, (i0, i1, j0, j1), a = r
            if what == "h":
                H[i0:i1, j0:j1] = np.where(a > -1000, a, 0)
            else:
                LC[i0:i1, j0:j1] = np.where(a > 0, a, 80).astype(np.uint8)
    np.savez_compressed(cpath, h=H, lc=LC, lat=lat, lon=lon)
    return H, LC, lat, lon


def geoid_undulation(lat, lon):
    """EGM2008 (else EGM96) geoid height N (m) via PROJ (needs the PROJ grids or cdn.proj.org), None if unavailable."""
    try:
        import pyproj
        from pyproj import Transformer

        pyproj.network.set_network_enabled(True)
        for v in ("EPSG:4326+3855", "EPSG:4326+5773"):
            t = Transformer.from_crs(v, "EPSG:4979", always_xy=True)
            _, _, h = t.transform(lon, lat, 0.0)
            if np.isfinite(h) and abs(h) > 1e-6:
                return float(h)
    except Exception:
        pass
    return None


# ----------------------------------------------------------------------------------------------- helpers
def _native_pri(col, native_prf):
    eff = 1.0 / float(np.median(np.diff(col.pvp["TxTime"])))
    nat = float(native_prf) if native_prf else eff
    return 1.0 / nat, nat, eff


def track_poly(col, key="TxPos", order=7):
    """Polynomial fit of a PVP position track vs TxTime (scaled time), for evaluating at TxTime - k PRI."""
    t = np.asarray(col.pvp["TxTime"], np.float64)
    tm, ts = 0.5 * (t[0] + t[-1]), max(0.5 * (t[-1] - t[0]), 1e-6)
    x = (t - tm) / ts
    order = min(order, max(1, len(t) - 1))
    cs = [np.polynomial.polynomial.polyfit(x, col.pvp[key][:, i], order) for i in range(3)]
    return lambda tt: np.stack([np.polynomial.polynomial.polyval((np.asarray(tt) - tm) / ts, c) for c in cs], -1)


def _window(col):
    p = col.pvp
    a = "TOAE1" if "TOAE1" in p else "TOA1"
    b = "TOAE2" if "TOAE2" in p else "TOA2"
    return float(np.median(p[a])), float(np.median(p[b]))


# ----------------------------------------------------------------------------------------------- generation
def make_far_clutter(col, native_prf=None, k_max=2, floor_db=-70.0, near_db=-45.0, cell_m=25.0, cell_far_m=100.0,
                     exclude_half_m=None, exclude_fn=None, landcover="worldcover", sea_material="water_rough",
                     land_material="grass_short", pat_tx=None, pat_rx=None, max_dc=0.25, seed=0, bright=True,
                     bright_rcs_dbsm=(18.0, 7.0), user_targets=None, band="X", pol="VV", max_points=6_000_000,
                     geoid_m=None, progress=True):
    """Coarse clutter for sidelobes and ambiguities (see module doc). Returns FarClutter.

    native_prf      : true radar PRF (Hz); default the collect's own pulse rate (only right for an undecimated collect).
    k_max           : range ambiguities k = -k_max..k_max (k=0 is the same-pulse band outside the scene).
    floor_db        : drop cells whose two-way gain at COA is below this, relative to the SRP (-70 dB keeps every
                      ambiguity that could matter against a -25 dB NESZ).
    near_db, cell_m : cells with two-way gain above near_db are sampled at cell_m, the rest at cell_far_m.
    exclude_half_m  : square (in the image-area uIAX/uIAY frame) around the SRP left to the main scene (k=0 only);
                      or exclude_fn(ecef (K,3)) -> bool mask of points to drop.
    landcover       : 'worldcover' (ESA WorldCover + Copernicus DEM), 'sea' (all water, ellipsoid), 'land' (all
                      land_material, ellipsoid) or a callable(lat, lon) -> (material name array, height HAE array).
    user_targets    : optional (pos_ecef (M,3), rcs_m2 (M,)) extra discrete targets (ships, platforms, ...).
    geoid_m         : geoid height N (m) for DEM heights -> HAE. Default: PROJ EGM2008/EGM96, else inferred from the
                      SRP (HAE of the SRP minus the DEM height there; over water the SRP sits on the geoid).
    """
    from . import materials as mat

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    pri, nat, eff = _native_pri(col, native_prf)
    pat_tx = pat_tx or antenna.AntennaPattern.from_collect(col, "tx")
    pat_rx = pat_rx or antenna.AntennaPattern.from_collect(col, "rcv")
    m = col.num_vectors // 2
    T = np.asarray(col.pvp["SRPPos"][m], np.float64)
    Pt, Pr = col.pvp["TxPos"][m], col.pvp["RcvPos"][m]
    R0 = np.linalg.norm(Pt - T) + np.linalg.norm(Pr - T)
    lat_t, lon_t, h_t = geo.ecef_to_llh(T)
    nrm = geo.ellipsoid_normal(T)
    g = T - Pt
    gx = g - (g @ nrm) * nrm
    ux = gx / np.linalg.norm(gx)                     # ground range direction (away from the sensor)
    uy = np.cross(nrm, ux)
    B = geo.enu_basis(lat_t, lon_t)
    ex, nx_ = ux @ B[0], ux @ B[1]
    ey, ny_ = uy @ B[0], uy @ B[1]
    w1, w2 = _window(col)
    gz = np.radians(col.graze_deg)
    Rs = 0.5 * R0
    g_ref = antenna.two_way_gain_db(col, T[None], [m], pat_tx, pat_rx, relative=False)[0, 0]

    # extent: azimuth from the pattern (DC radius where the two-way envelope reaches floor_db), range from the bands
    r_dc = np.linspace(0.002, max_dc, 400)
    g2 = 2 * pat_tx.gain_rel_db(r_dc, np.zeros_like(r_dc), freq=col.fxc)
    beyond = r_dc[g2 > floor_db + 3]
    az_half = min(max_dc, float(beyond.max()) if beyond.size else max_dc) * Rs
    dR = cio.C * pri / 2
    rg_lo = (-k_max * dR + w1 * cio.C / 2) / np.cos(gz) * 1.15 - 2e3
    rg_hi = (k_max * dR + w2 * cio.C / 2) / np.cos(gz) * 1.15 + 2e3
    # a far-out region in elevation can also be cut by the gain floor
    el_half = az_half / np.sin(max(gz, np.radians(15)))
    rg_lo, rg_hi = max(rg_lo, -el_half), min(rg_hi, el_half)

    # land cover / terrain rasters on a lat/lon grid covering the region
    corners = np.array([[rg_lo, -az_half], [rg_lo, az_half], [rg_hi, -az_half], [rg_hi, az_half]])
    ce = corners[:, 0] * ex + corners[:, 1] * ey
    cn = corners[:, 0] * nx_ + corners[:, 1] * ny_
    cl = geo.ecef_to_llh(geo.surface_to_ecef((lat_t, lon_t), ce, cn))
    lat0, lat1 = float(cl[0].min()) - 0.01, float(cl[0].max()) + 0.01
    lon0, lon1 = float(cl[1].min()) - 0.01, float(cl[1].max()) + 0.01
    res_deg = max(cell_m, 30.0) / 111e3 / 1.0
    if landcover == "worldcover":
        H, LC, la_ax, lo_ax = lat_lon_rasters(lat0, lat1, lon0, lon1, res_deg)
        N = geoid_m if geoid_m is not None else geoid_undulation(float(lat_t), float(lon_t))
        if N is None:
            i = int(np.argmin(np.abs(la_ax - lat_t)))
            j = int(np.argmin(np.abs(lo_ax - lon_t)))
            N = float(np.clip(h_t - (H[i, j] if LC[i, j] != 80 else 0.0), -110, 90))
    else:
        H = LC = None
        N = float(geoid_m) if geoid_m is not None else float(h_t)

    def sample_rasters(la, lo):
        if H is None:
            return None, None
        i = np.clip(((la_ax[0] - la) / (la_ax[0] - la_ax[-1]) * (len(la_ax) - 1)).round().astype(int), 0, len(la_ax) - 1)
        j = np.clip(((lo - lo_ax[0]) / (lo_ax[-1] - lo_ax[0]) * (len(lo_ax) - 1)).round().astype(int), 0, len(lo_ax) - 1)
        return H[i, j], LC[i, j]

    def place(xr, ya):
        e = xr * ex + ya * ey
        n = xr * nx_ + ya * ny_
        p0 = geo.surface_to_ecef((lat_t, lon_t), e, n)
        la, lo, _ = geo.ecef_to_llh(p0)
        h, lc = sample_rasters(la, lo)
        if h is None:
            h = np.zeros_like(la)
            lc = np.full(la.shape, 80 if landcover == "sea" else 30, np.uint8)
        hae = h + N
        hae = np.where(lc == 80, N, hae)          # sea surface on the geoid
        return geo.llh_to_ecef(la, lo, hae), la, lo, hae, lc

    def delays_gain(p):
        rt = np.linalg.norm(p - Pt, axis=-1)
        rr = np.linalg.norm(p - Pr, axis=-1)
        d0 = (rt + rr - R0) / cio.C
        gdb = antenna.two_way_gain_db(col, p, [m], pat_tx, pat_rx, relative=False)[0] - g_ref
        return d0, gdb, rt, rr

    # coarse grid
    xs = np.arange(rg_lo, rg_hi, cell_far_m) + cell_far_m / 2
    ys = np.arange(-az_half, az_half, cell_far_m) + cell_far_m / 2
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    keep_far, keep_near = [], []
    chunk = 400_000
    for s in range(0, len(X), chunk):
        p, *_ = place(X[s:s + chunk], Y[s:s + chunk])
        d0, gdb, *_ = delays_gain(p)
        inband = np.zeros(len(d0), bool)
        pad = cell_far_m * 2 / cio.C                      # a coarse cell straddling the window edge
        for k in range(-k_max, k_max + 1):
            dk = d0 - k * pri
            inband |= (dk > w1 - pad) & (dk < w2 + pad)
        ok = inband & (gdb > floor_db)
        idx = np.nonzero(ok)[0] + s
        near = gdb[ok] > near_db
        keep_near.append(idx[near])
        keep_far.append(idx[~near])
    kn = np.concatenate(keep_near)
    kf = np.concatenate(keep_far)
    sub = max(1, int(round(cell_far_m / cell_m)))
    # refine near cells into sub x sub cells, jitter everything
    o = (np.arange(sub) + 0.5) / sub - 0.5
    OX, OY = np.meshgrid(o, o, indexing="ij")
    Xn = (X[kn][:, None] + OX.ravel()[None] * cell_far_m).ravel()
    Yn = (Y[kn][:, None] + OY.ravel()[None] * cell_far_m).ravel()
    cn_m = cell_far_m / sub
    Xn += rng.uniform(-0.5, 0.5, Xn.shape) * cn_m
    Yn += rng.uniform(-0.5, 0.5, Yn.shape) * cn_m
    Xf = X[kf] + rng.uniform(-0.5, 0.5, kf.shape) * cell_far_m
    Yf = Y[kf] + rng.uniform(-0.5, 0.5, kf.shape) * cell_far_m
    XX = np.r_[Xn, Xf]
    YY = np.r_[Yn, Yf]
    AREA = np.r_[np.full(len(Xn), cn_m ** 2), np.full(len(Xf), cell_far_m ** 2)]
    if len(XX) > max_points:
        raise ValueError(f"{len(XX):,} far-clutter cells > max_points; raise cell_m / cell_far_m or floor_db")

    pos, la, lo, hae, lc = place(XX, YY)
    d0, gdb, rt, rr = delays_gain(pos)
    bandk = np.full(len(d0), 127, np.int16)
    for k in range(-k_max, k_max + 1):
        dk = d0 - k * pri
        bandk[(dk >= w1) & (dk <= w2)] = k
    ok = (bandk != 127) & (gdb > floor_db)
    if exclude_fn is not None:
        ok &= ~((bandk == 0) & exclude_fn(pos))
    elif exclude_half_m:
        rel = pos - T
        ok &= ~((bandk == 0) & (np.abs(rel @ ux) < exclude_half_m) & (np.abs(rel @ uy) < exclude_half_m))
    sel = np.nonzero(ok)[0]
    pos, la, lo, hae, lc, d0, gdb, rt, rr, bandk, AREA = (a[sel] for a in (pos, la, lo, hae, lc, d0, gdb, rt, rr, bandk, AREA))

    # local incidence from the terrain normal (finite differences on the placed surface)
    up = geo.ellipsoid_normal(pos)
    if H is not None:
        dl = 0.5 * (la_ax[0] - la_ax[-1]) / (len(la_ax) - 1)
        hn, _ = sample_rasters(la + dl, lo)
        hs, _ = sample_rasters(la - dl, lo)
        dlo = dl / max(np.cos(np.radians(float(lat_t))), 0.1)
        he, _ = sample_rasters(la, lo + dlo)
        hw, _ = sample_rasters(la, lo - dlo)
        dy = 2 * dl * 111.2e3
        dxm = 2 * dlo * 111.2e3 * np.cos(np.radians(la))
        sx = np.where(lc == 80, 0, (he - hw) / dxm)
        sy = np.where(lc == 80, 0, (hn - hs) / dy)
        Bt = B
        nloc = up - sx[:, None] * Bt[0] - sy[:, None] * Bt[1]
        nloc /= np.linalg.norm(nloc, axis=1, keepdims=True)
    else:
        nloc = up
    los = 0.5 * (Pt + Pr) - pos
    los /= np.linalg.norm(los, axis=1, keepdims=True)
    inc = np.arccos(np.clip((los * nloc).sum(1), -1, 1))

    names = np.empty(len(pos), object)
    nu = np.empty(len(pos), np.float32)
    dens = np.empty(len(pos), np.float32)
    kind = np.zeros(len(pos), np.uint8)
    for cls_ in np.unique(lc):
        mname, dn, tnu = WC_MATERIAL.get(int(cls_), (land_material, 0.2, 8.0))
        if int(cls_) in (0, 80):
            mname = sea_material
        if landcover == "land" and int(cls_) != 80:
            mname = land_material
        mm = lc == cls_
        names[mm], nu[mm], dens[mm] = mname, tnu, dn
        kind[mm] = KIND_WATER if int(cls_) in (0, 80) else (KIND_BUILT if int(cls_) == 50 else KIND_LAND)
    s0 = np.empty(len(pos), np.float32)
    for nm in np.unique(names):
        mm = names == nm
        s0[mm] = mat.sigma0(np.full(mm.sum(), nm, object), inc[mm].astype(np.float32), band=band, pol=pol,
                            texture=False, patch_variation=True, xy=(la[mm] * 111e3, lo[mm] * 111e3), seed=seed)
    tex = rng.gamma(nu, 1.0 / nu)                     # K-distribution texture (unit mean)
    pw = s0 * AREA * tex
    spread = (0.5 * R0) ** 2 / (rt * rr)              # 1/R^4 power relative to the SRP
    amp = np.sqrt(pw / 2 * spread) * (rng.standard_normal(len(pw)) + 1j * rng.standard_normal(len(pw)))
    parts = [FarClutter(pos, amp.astype(np.complex64), bandk.astype(np.int8), kind, gdb.astype(np.float32), nat)]

    # Poisson bright scatterers (buildings, cranes, ships at berth ...) in cells by class density
    if bright:
        lam_n = dens * AREA / 1e6
        nb = rng.poisson(lam_n)
        if nb.sum():
            src = np.repeat(np.arange(len(pos)), nb)
            jit = rng.uniform(-0.5, 0.5, (len(src), 2)) * np.sqrt(AREA[src])[:, None]
            bp = pos[src] + jit[:, :1] * ux + jit[:, 1:] * uy
            rcs = 10 ** ((bright_rcs_dbsm[0] + bright_rcs_dbsm[1] * rng.standard_normal(len(src))) / 10)
            ba = np.sqrt(rcs * spread[src]) * np.exp(2j * np.pi * rng.uniform(size=len(src)))
            parts.append(FarClutter(bp, ba.astype(np.complex64), bandk[src].astype(np.int8),
                                    np.full(len(src), KIND_BRIGHT, np.uint8), gdb[src].astype(np.float32), nat))
    if user_targets is not None:
        up_pos, up_rcs = np.asarray(user_targets[0], np.float64), np.asarray(user_targets[1], np.float64)
        d0u, gu, rtu, rru = delays_gain(up_pos)
        bk = np.full(len(d0u), 127, np.int16)
        for k in range(-k_max, k_max + 1):
            dk = d0u - k * pri
            bk[(dk >= w1) & (dk <= w2)] = k
        mu = bk != 127
        sp = (0.5 * R0) ** 2 / (rtu * rru)
        ua = np.sqrt(up_rcs * sp) * np.exp(2j * np.pi * rng.uniform(size=len(up_rcs)))
        parts.append(FarClutter(up_pos[mu], ua[mu].astype(np.complex64), bk[mu].astype(np.int8),
                                np.full(mu.sum(), KIND_USER, np.uint8), gu[mu].astype(np.float32), nat))
    far = FarClutter.concat(parts)
    # summary: integrated clutter power by band, gain-weighted, relative to an ideal sigma0 = 0 dB patch at the SRP
    p_lin = np.abs(far.amp) ** 2 * 10 ** (far.gain_db_coa / 10)
    by_band = {int(k): float(10 * np.log10(p_lin[far.band == k].sum() + 1e-30)) for k in np.unique(far.band)}
    far.info = dict(native_prf_hz=nat, collect_prf_hz=eff, pri_s=pri, k_max=k_max, floor_db=floor_db,
                    cells=int(len(pos)), bright=int((far.kind == KIND_BRIGHT).sum()), points=int(len(far)),
                    az_half_m=float(az_half), range_span_m=(float(rg_lo), float(rg_hi)), geoid_m=N,
                    power_db_by_band=by_band, landcover=str(landcover), seconds=time.perf_counter() - t0,
                    window_s=(w1, w2), range_ambiguity_slant_m=dR)
    if progress:
        print(f"  far clutter: {len(far):,} points ({far.info['bright']:,} bright) over "
              f"{(rg_hi - rg_lo) / 1e3:.0f} x {2 * az_half / 1e3:.0f} km, bands {sorted(by_band)}, "
              f"{far.info['seconds']:.1f}s", flush=True)
    return far


# ----------------------------------------------------------------------------------------------- synthesis
def gain_nodes(col, far, n_nodes=17, pat_tx=None, pat_rx=None, presum=True, xp=np):
    """(node pulse indices, (n_nodes, K) float32 amplitude weights): sqrt(two-way gain) relative to the SRP, times
    the presum mask (Doppler aliased at the native PRF must fall inside the collect's own pulse-rate band)."""
    pat_tx = pat_tx or antenna.AntennaPattern.from_collect(col, "tx")
    pat_rx = pat_rx or antenna.AntennaPattern.from_collect(col, "rcv")
    n = col.num_vectors
    nodes = np.unique(np.linspace(0, n - 1, max(2, n_nodes)).round().astype(int))
    pri, nat, eff = _native_pri(col, far.native_prf)
    W = np.empty((len(nodes), len(far)), np.float32)
    lam = cio.C / col.fxc
    for i, p in enumerate(nodes):
        g = antenna.two_way_gain_db(col, far.pos, [int(p)], pat_tx, pat_rx, relative=False)[0]
        gref = antenna.two_way_gain_db(col, col.pvp["SRPPos"][int(p)][None], [int(p)], pat_tx, pat_rx, relative=False)[0, 0]
        w = 10 ** ((g - gref) / 20)
        if presum and nat > eff * 1.001:
            tx, rx = col.pvp["TxPos"][p], col.pvp["RcvPos"][p]
            vt, vr = col.pvp["TxVel"][p], col.pvp["RcvVel"][p]
            srp = col.pvp["SRPPos"][p]

            def fd(x):
                ut = x - tx
                ur = x - rx
                ut = ut / np.linalg.norm(ut, axis=-1, keepdims=True)
                ur = ur / np.linalg.norm(ur, axis=-1, keepdims=True)
                return ((vt * ut).sum(-1) + (vr * ur).sum(-1)) / lam
            f = fd(far.pos) - fd(srp[None])[0]
            fa = (f + nat / 2) % nat - nat / 2
            w = w * (np.abs(fa) < 0.5 * eff)
        W[i] = w
    return nodes, W


def synth_far(col, far: FarClutter, device="cpu", eps=1e-6, n_nodes=17, pat_tx=None, pat_rx=None, presum=True,
              nthreads=None, progress=True):
    """FX-domain phase history of the far clutter for every pulse of col: ((N, Ns) complex64, stats dict).
    Same model and phase convention as synth.synth_fx, plus per-band transmit time offsets, antenna weighting and
    the receive-window gate."""
    from .synth import _to_np

    xp = np
    if device == "gpu":
        import cupy as cp

        xp = cp
    t0 = time.perf_counter()
    order = np.argsort(far.band, kind="stable")
    far = far.subset(order)
    nodes, W = gain_nodes(col, far, n_nodes, pat_tx, pat_rx, presum)
    t_nodes = time.perf_counter() - t0
    pri, nat, eff = _native_pri(col, far.native_prf)
    sgn = int(col.sgn)
    n_p, ns = int(col.num_vectors), int(col.num_samples)
    half = ns // 2
    origin = np.asarray(col.srp, np.float64)
    pts = xp.asarray(far.pos - origin)
    pp = (pts * pts).sum(1)
    a = xp.asarray(far.amp.astype(np.complex128))
    Wd = xp.asarray(W)
    bands = np.unique(far.band)
    sl = {int(k): slice(int(np.searchsorted(far.band, k, "left")), int(np.searchsorted(far.band, k, "right")))
          for k in bands}
    txf = track_poly(col, "TxPos")
    tt = np.asarray(col.pvp["TxTime"], np.float64)
    rcv_all = np.asarray(col.pvp["RcvPos"], np.float64) - origin
    tx_all = np.asarray(col.pvp["TxPos"], np.float64) - origin
    srp_all = np.asarray(col.pvp["SRPPos"], np.float64) - origin
    sc0 = np.asarray(col.pvp["SC0"], np.float64)
    scss = np.asarray(col.pvp["SCSS"], np.float64)
    w1, w2 = _window(col)
    out = np.empty((n_p, ns), np.complex64)
    two_pi = 2 * np.pi
    nidx = np.searchsorted(nodes, np.arange(n_p), side="right") - 1
    nidx = np.clip(nidx, 0, len(nodes) - 2)

    def one(p, plan):
        t_ = rcv_all[p]
        r0 = float(np.linalg.norm(srp_all[p] - tx_all[p]) + np.linalg.norm(srp_all[p] - t_))
        rr = xp.sqrt(pp - 2.0 * (pts @ xp.asarray(t_)) + float(t_ @ t_))
        dt_ = xp.empty_like(pp)
        for k, s in sl.items():
            tx = tx_all[p] if k == 0 else (txf(tt[p] - k * pri) - origin)
            rt = xp.sqrt(pp[s] - 2.0 * (pts[s] @ xp.asarray(tx)) + float(tx @ tx))
            dt_[s] = (rt + rr[s] - r0) / cio.C - k * pri
        i = nidx[p]
        f = (p - nodes[i]) / max(1, nodes[i + 1] - nodes[i])
        w = (1 - f) * Wd[i] + f * Wd[i + 1]
        w = w * ((dt_ >= w1) & (dt_ <= w2))
        carrier = xp.mod(sc0[p] * dt_, 1.0)
        x = xp.mod(two_pi * scss[p] * dt_ + np.pi, two_pi) - np.pi
        ph = two_pi * carrier + half * x
        c = a * w * (xp.cos(ph) + (sgn * 1j) * xp.sin(ph))
        plan.setpts(x)
        out[p] = _to_np(plan.execute(c)).astype(np.complex64)

    step = max(1, n_p // 10)
    if device == "gpu":
        import cufinufft

        plan = cufinufft.Plan(1, (ns,), n_trans=1, eps=eps, isign=sgn, dtype="complex128")
        for p in range(n_p):
            one(p, plan)
            if progress and p % step == 0:
                print(f"  far pulse {p}/{n_p}  {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        import threading
        from concurrent.futures import ThreadPoolExecutor

        import finufft

        local = threading.local()

        def work(p):
            if not hasattr(local, "plan"):
                local.plan = finufft.Plan(1, (ns,), n_trans=1, eps=eps, isign=sgn, dtype="complex128", nthreads=1)
            one(p, local.plan)

        with ThreadPoolExecutor(nthreads or os.cpu_count()) as ex:
            for j, _ in enumerate(ex.map(work, range(n_p))):
                if progress and j % step == 0:
                    print(f"  far pulse {j}/{n_p}  {time.perf_counter() - t0:.1f}s", flush=True)
    sec = time.perf_counter() - t0
    return out, dict(points=len(far), pulses=n_p, seconds=sec, nodes_s=t_nodes,
                     contributions_per_s=len(far) * n_p / max(sec, 1e-9))
