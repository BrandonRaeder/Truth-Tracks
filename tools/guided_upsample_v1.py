"""MIT. Guided, mean-preserving upsampling of coarse imagery (10 m Sentinel-2) onto the ~1 m surface-class grid.

Why: on Sentinel-only scenes the class grid used a bilinear 10 m -> 1 m resample. Bilinear is only C0: class
thresholds on it follow hyperbolic/diamond contours and every 10 m cell boundary leaves a crease, so the view from
120 m showed blobby diamonds instead of field edges, paths and tree lines.

Method (no learned model, no invented texture; every input is open data already in the scene):
1. Structure segments on the fine grid from higher-resolution open geometry: OSM area polygons (land use, fields,
   natural areas), roads/paths (buffered centrelines + road meshes), building footprints, water bodies, and the
   canopy-height model (CHM >= 2.5 m: crowns/tree lines at ~1-2 m). The 30 m DEM is not used (no hillshade structure).
2. Per fine pixel, purity a = share of its source cell covered by its own segment. A first estimate X0 is the
   segment-aware, purity^2-weighted normalized convolution of the source cells (domain-transform recursive filter that
   never crosses a segment edge): a field takes its colour from the cells that are mostly field, a road from the cells
   most covered by road.
3. Final colour X solves (matrix-free conjugate gradients, linear light, per channel)
       min  sum_p w_p (X_p - X0_p)^2 + lam sum_{p~p' same segment} (X_p - X_p')^2 + lam_x sum_{p~p' other} (...)^2
       s.t. mean of X over every source cell = the source pixel (penalty mu, then an exact per-cell correction),
   with w_p ~ purity^2: smooth (C1, no creases, no diamonds) inside a segment, crisp at segment edges, and every
   10 m cell keeps exactly its observed mean (colour fidelity at the source resolution). Mixed cells distribute their
   residual to the least certain pixels (thin roads, field margins), which is linear unmixing with known fractions.
4. Values are bounded to the local 3x3-cell source range (+-50 %), so nothing brighter/darker than the neighbourhood
   can appear; the mean correction is re-applied after the clamp.
"""
import math
import time

import numpy as np
from scipy import ndimage

import surface_classes as sc

CANOPY_MIN_M = 2.5          # CHM height that counts as tree/shrub crown structure
CANOPY_MIN_AREA_M2 = 12.0
SIGMA_CELLS = 0.8           # X0 normalized-convolution scale in source cells
LAM, LAM_CROSS = 0.3, 0.03  # smoothness inside a segment / weak coupling across segment edges (anchors tiny segments)
MU = 6.0                    # cell-mean penalty (exact correction afterwards)
LAM2 = 4.0                  # thin-plate (curvature) smoothness inside a segment: C2-like, no creases at cell borders
W_DATA, W_FLOOR = 0.08, 0.02
CG_ITERS = 160
CLAMP_EXTEND = 0.5


def _rasterize(shapes, grid, dtype=np.int32):
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    e = grid['extent_m']
    shapes = [(g, v) for g, v in shapes if g is not None and not g.is_empty]
    if not shapes:
        return np.zeros((grid['height'], grid['width']), dtype)
    tr = from_bounds(e['west_m'], e['south_m'], e['east_m'], e['north_m'], grid['width'], grid['height'])
    return rasterize(shapes, out_shape=(grid['height'], grid['width']), transform=tr, fill=0, dtype=dtype)


def structure_segments(osm, canopy, grid, canopy_min_m=CANOPY_MIN_M):
    """Integer segment labels (H, W) from OSM geometry + CHM, and a description of what was used."""
    H, W = grid['height'], grid['width']
    polys = sorted([c[0] for c in osm.get('categorised', []) if c[0] is not None], key=lambda p: -p.area)
    poly = _rasterize([(p, i + 1) for i, p in enumerate(polys)], grid) if polys else np.zeros((H, W), np.int32)
    oc = np.asarray(osm['osm_class'], np.int64)
    road = np.asarray(osm.get('road_mask', np.zeros((H, W), bool)), bool)
    bld = np.asarray(osm['buildings'], bool)
    water = np.asarray(osm['water'], bool)
    can = np.zeros((H, W), bool)
    if canopy is not None:
        chm = np.nan_to_num(np.asarray(canopy, np.float32), nan=0.0)
        spx = float(np.mean(grid['spacing_m']))
        chm = ndimage.gaussian_filter(chm, max(0.6 / spx, 0.5))  # CHM tiles are ~1-2.3 m nearest samples: round the steps
        can = chm >= canopy_min_m
        can = ndimage.binary_opening(can, iterations=1) | (chm >= 2 * canopy_min_m)
        lab, n = ndimage.label(can)
        if n:  # crowns below ~12 m2 are CHM noise (as in canopy_trees_v1) and would only become speckle segments
            area = np.bincount(lab.ravel(), minlength=n + 1) * spx * spx
            can &= (area >= CANOPY_MIN_AREA_M2)[lab]
    key = poly.astype(np.int64)
    key = key * 32 + oc
    key = (((key * 2 + road) * 2 + bld) * 2 + water) * 2 + can
    _, inv = np.unique(key, return_inverse=True)
    seg = inv.reshape(H, W).astype(np.int64)
    used = {'osm_area_polygons': len(polys), 'osm_class_pixels': round(float((oc > 0).mean()), 4),
            'road_pixels': round(float(road.mean()), 4), 'building_pixels': round(float(bld.mean()), 4),
            'water_pixels': round(float(water.mean()), 4), 'canopy_pixels': round(float(can.mean()), 4),
            'segments': int(seg.max() + 1)}
    return seg, used


def cell_map(src_shape, src_ext, grid):
    h, w = src_shape
    east, north = sc.pixel_centres(grid)
    rx = (src_ext['east_m'] - src_ext['west_m']) / w
    ry = (src_ext['north_m'] - src_ext['south_m']) / h
    ci = np.clip(np.floor((east - src_ext['west_m']) / rx).astype(np.int64), 0, w - 1)
    ri = np.clip(np.floor((src_ext['north_m'] - north) / ry).astype(np.int64), 0, h - 1)
    return ri, ci, (rx, ry)


class _Ops:
    """Matrix-free operators on the fine grid."""

    def __init__(self, seg, cell, ncell_total, valid_cell, lam, lam_x):
        self.H, self.W = seg.shape
        same_h = seg[:, 1:] == seg[:, :-1]
        same_v = seg[1:, :] == seg[:-1, :]
        self.ch = np.where(same_h, lam, lam_x).astype(np.float32)[..., None]
        self.cv = np.where(same_v, lam, lam_x).astype(np.float32)[..., None]
        deg = np.zeros((self.H, self.W), np.float32)
        deg[:, :-1] += self.ch[..., 0]; deg[:, 1:] += self.ch[..., 0]
        deg[:-1, :] += self.cv[..., 0]; deg[1:, :] += self.cv[..., 0]
        self.deg = deg
        self.cell = cell.ravel()
        self.n = np.bincount(self.cell, minlength=ncell_total).astype(np.float64)
        self.valid = valid_cell
        self.ncell_total = ncell_total

    def cell_mean(self, x):
        C = x.shape[-1]
        flat = x.reshape(-1, C)
        out = np.empty((self.ncell_total, C), np.float64)
        for c in range(C):
            out[:, c] = np.bincount(self.cell, weights=flat[:, c], minlength=self.ncell_total)
        return out / np.maximum(self.n, 1)[:, None]

    def broadcast(self, m):
        return m[self.cell].reshape(self.H, self.W, -1).astype(np.float32)

    def lap(self, x):
        out = np.zeros_like(x)
        f = self.ch * (x[:, 1:] - x[:, :-1])
        out[:, :-1] -= f; out[:, 1:] += f
        f = self.cv * (x[1:, :] - x[:-1, :])
        out[:-1, :] -= f; out[1:, :] += f
        return out


def upsample(src_lin, src_ext, grid, seg, weight_mask=None, sigma_cells=SIGMA_CELLS, iters=CG_ITERS, verbose=False):
    """src_lin: (h, w, C) linear values on src_ext (north-up). Returns (H, W, C) float32 on `grid` and stats.

    weight_mask (H, W) optional: 0 where a fine pixel must not drive the reconstruction (unused here; reserved)."""
    t0 = time.time()
    src = np.asarray(src_lin, np.float32)
    if src.ndim == 2:
        src = src[..., None]
    h, w, C = src.shape
    H, W = grid['height'], grid['width']
    ri, ci, (rx, ry) = cell_map((h, w), src_ext, grid)
    cell = ri[:, None] * w + ci[None, :]
    spx = float(np.mean(grid['spacing_m']))
    cell_px = 0.5 * (rx + ry) / spx
    seg = np.asarray(seg, np.int64)
    # purity of each fine pixel's segment inside its source cell
    nseg = int(seg.max()) + 1
    pair = cell.ravel() * nseg + seg.ravel()
    _, pinv, pcount = np.unique(pair, return_inverse=True, return_counts=True)
    ncell = np.bincount(cell.ravel(), minlength=h * w)
    purity = (pcount[pinv] / np.maximum(ncell[cell.ravel()], 1)).reshape(H, W).astype(np.float32)
    S = src.reshape(h * w, C)
    S_up = S[cell.ravel()].reshape(H, W, C)
    # 2. X0: segment-aware purity^2-weighted normalized convolution
    wgt = purity ** 2
    st = sc.segment_filter(np.concatenate([S_up * wgt[..., None], wgt[..., None]], -1), seg, sigma_cells * cell_px)
    support = st[..., C]
    X0 = st[..., :C] / np.maximum(support[..., None], 1e-6)
    # plain (segment-free) estimate for pixels with no support at all
    if (support < 1e-4).any():
        plain = ndimage.gaussian_filter(S_up, (sigma_cells * cell_px, sigma_cells * cell_px, 0))
        X0 = np.where((support < 1e-4)[..., None], plain, X0)
    # 3. constrained smooth reconstruction
    full = np.bincount(cell.ravel(), minlength=h * w)
    typical = float(np.median(full[full > 0]))
    valid_cell = full >= 0.6 * typical  # partial border cells: no mean constraint (their mean covers only part)
    ops = _Ops(seg, cell, h * w, valid_cell, 1.0, LAM_CROSS / LAM)
    wdat = (W_DATA * purity ** 2 + W_FLOOR).astype(np.float32)
    vmask = valid_cell.astype(np.float32)
    vpx = ops.broadcast(vmask[:, None])

    ops_in = _Ops(seg, cell, h * w, valid_cell, 1.0, 0.0)  # curvature never couples across a segment edge

    def A(x):
        return wdat[..., None] * x + LAM * ops.lap(x) + LAM2 * ops_in.lap(ops_in.lap(x)) + MU * vpx * ops.broadcast(ops.cell_mean(x))

    b = wdat[..., None] * X0 + MU * vpx * S_up
    diag = (wdat + LAM * ops.deg + LAM2 * (ops_in.deg ** 2 + ops_in.deg))[..., None] + MU * vpx / np.maximum(ops.broadcast(ops.n[:, None]), 1)
    # initial guess: X0 shifted to the exact cell means
    x = X0 + vpx * ops.broadcast(S - ops.cell_mean(X0))
    r = b - A(x)
    z = r / diag
    p = z.copy()
    rz = (r * z).reshape(-1, C).sum(0)
    r0 = np.sqrt((r * r).reshape(-1, C).sum(0))
    it = 0
    for it in range(iters):
        Ap = A(p)
        alpha = rz / np.maximum((p * Ap).reshape(-1, C).sum(0), 1e-20)
        x += alpha * p
        r -= alpha * Ap
        rn = np.sqrt((r * r).reshape(-1, C).sum(0))
        if (rn <= 1e-4 * r0).all():
            break
        z = r / diag
        rz_new = (r * z).reshape(-1, C).sum(0)
        p = z + (rz_new / np.maximum(rz, 1e-30)) * p
        rz = rz_new
    resid_cg = float(np.abs(ops.cell_mean(x) - S)[valid_cell].mean())
    # 4. bounded to the local source range (smooth bounds: per-cell bounds would print cell-shaped plateaus), then the
    # cell means are restored by a smooth multiplicative back-projection and a final (tiny) exact per-cell factor.
    east, north = sc.pixel_centres(grid)
    rr, cc = np.meshgrid(((src_ext['north_m'] - north) / ry - .5).astype(np.float32), ((east - src_ext['west_m']) / rx - .5).astype(np.float32), indexing='ij')

    def smooth_up(a):  # (h, w, C) cell field -> bilinear at fine pixel centres
        return np.stack([ndimage.map_coordinates(a[..., c].astype(np.float32), [rr, cc], order=1, mode='nearest') for c in range(a.shape[-1])], -1)

    lo = ndimage.minimum_filter(src, size=(3, 3, 1)); hi = ndimage.maximum_filter(src, size=(3, 3, 1))
    span = hi - lo
    lo_up = smooth_up(np.maximum(lo - CLAMP_EXTEND * span, 0)); hi_up = smooth_up(hi + CLAMP_EXTEND * span)
    clamped = float(((x < lo_up) | (x > hi_up)).any(-1).mean())
    for _ in range(6):
        x = np.clip(x, lo_up, hi_up)
        m = ops.cell_mean(x)
        fac = np.where(valid_cell[:, None] & (m > 1e-5), S / np.maximum(m, 1e-6), 1.0)
        x = x * smooth_up(np.clip(fac, 0.5, 2.0).reshape(h, w, C))
    m = ops.cell_mean(x)
    resid_smooth = float(np.abs(m - S)[valid_cell].mean())
    fac = np.where(valid_cell[:, None] & (m > 1e-5), S / np.maximum(m, 1e-6), 1.0)
    x = x * ops.broadcast(fac)
    m = ops.cell_mean(x)
    err = np.abs(m - S)[valid_cell]
    stats = {'method': 'segment-aware purity-weighted normalized convolution + cell-mean constrained smooth reconstruction (CG)',
             'source_cells': [int(w), int(h)], 'cell_px': round(cell_px, 2), 'cg_iterations': it + 1,
             'cg_mean_abs_cell_residual': round(resid_cg, 6), 'clamped_pixel_fraction': round(clamped, 4),
             'residual_before_exact_factor': round(resid_smooth, 6),
             'final_mean_abs_cell_error_linear': round(float(err.mean()), 6),
             'final_max_abs_cell_error_linear': round(float(err.max()), 6),
             'constrained_cells': int(valid_cell.sum()), 'mixed_pixel_fraction': round(float((purity < 0.95).mean()), 4),
             'seconds': round(time.time() - t0, 1)}
    if verbose:
        print(stats, flush=True)
    return x.astype(np.float32), stats


def bilinear(src, src_ext, grid):
    return sc.resample_to_grid(np.asarray(src, np.float32), src_ext, grid, order=1, reduce=False)


def load_source(scene):
    """The scene's core imagery at its native resolution: (sRGB DN float32 (h, w, 3), extent, native res m)."""
    from pathlib import Path
    from PIL import Image
    root = Path(__file__).resolve().parents[1]
    from imagery_deghost_v1 import core_imagery_path   # de-ghosted core when bound (tools/imagery_deghost_v1.py)
    t = scene['terrain']
    f = core_imagery_path(scene)
    if not f or not (root / f).exists():
        return None, None, None
    img = np.asarray(Image.open(root / f).convert('RGB'), np.float32)
    ext = t.get('imagery_extent_m') or {k: t[k] for k in ('west_m', 'east_m', 'south_m', 'north_m')}
    res = min((ext['east_m'] - ext['west_m']) / img.shape[1], (ext['north_m'] - ext['south_m']) / img.shape[0])
    return img, dict(ext), res


def cell_lookup(values, src_ext, grid):
    """Nearest source cell of every fine pixel (categorical / boolean source rasters)."""
    v = np.asarray(values)
    ri, ci, _ = cell_map(v.shape[:2], src_ext, grid)
    return v[ri[:, None], ci[None, :]]


def upsample_scene_imagery(scene, grid, osm, canopy):
    """Guided replacement for the bilinear class-grid imagery: returns (rgb sRGB DN float32 (H, W, 3), info, context)
    where context = {'seg', 'ext'} lets further source-grid bands (red/NIR) share the same reconstruction."""
    img, ext, res = load_source(scene)
    if img is None:
        return None, None, None
    seg, used = structure_segments(osm, canopy, grid)
    lin = sc.srgb_to_linear(img / 255.0)
    out, stats = upsample(lin, ext, grid, seg)
    rgb = np.clip(sc.linear_to_srgb(np.clip(out, 0, 1)) * 255.0, 0, 255).astype(np.float32)
    info = dict(stats, version=1, generator='tools/guided_upsample_v1.py', native_resolution_m=round(res, 3),
                structure=used, linear_light=True,
                rule='every source cell keeps its observed linear mean; edges only where open structure (OSM geometry, '
                     'CHM crowns) exists; no learned model, no invented texture; 30 m DEM not used')
    return rgb, info, {'seg': seg, 'ext': ext}


def upsample_red_nir(bands, context, grid):
    """Sentinel-2 B04/B08 reflectance (tools/sentinel_bands_v1.py) on the same guided reconstruction. Returns the
    (red, nir, valid) pack of prepare_surface_classes.load_nir, both bands in the BOA display encoding of the RGB
    (sentinel_season_v2.boa_encode: the DN-like scale the NDVI thresholds of surface_classes were set on)."""
    import sentinel_season_v2 as s2
    red, nir, valid = bands
    up, stats = upsample(np.stack([red, nir], -1), context['ext'], grid, context['seg'])
    ok = cell_lookup(valid, context['ext'], grid).astype(bool)
    return (s2.boa_encode(up[..., 0]), s2.boa_encode(up[..., 1]), ok), stats
