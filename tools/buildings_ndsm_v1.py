"""MIT. Building heights / roof shapes measured from the scene's nDSM (elevation_ndsm_v1; pure model, no scene writes).

tools/location_elevation_v1.py writes elevation_ndsm_v1 when the elevation provider has a DSM (nDSM = DSM - DTM on the
terrain grid, metres above the bare earth; under buildings DSM - interpolated DTM). This module turns it into per-building
height evidence for the storey model (tools/prepare_buildings_v4_heights.py, step 3c):

  * sample: nDSM pixels whose centres lie inside the footprint eroded by EDGE_ERODE_M (OSM / survey misregistration,
    eaves overhangs and wall pixels mixing roof and ground); small buildings fall back to a thinner erosion, below
    MIN_PIXELS they have no evidence;
  * vegetation: an RGB vegetation index of the scene's own imagery (excess green, no NIR band in the imagery products)
    averaged over each nDSM cell masks tree crowns over roofs; a building whose remaining sample is too small, whose
    nDSM holds ground (temporal mismatch: built / demolished after the survey, or a misplaced outline) or whose roof
    surface is too irregular for any planar model (crowns not seen as green: conifers, leaf-off, shadow) is unreliable;
  * roof shape: robust fits of a plane (flat when its gradient is small; skillion), a gable (height falls off across the
    footprint's short axis) and a hip (height grows with the distance to the outline); the best one gives eaves, ridge and
    pitch; flat roofs report the roof surface (p60, robust to HVAC / parapet remnants);
  * steps: flat roofs whose heights split into two plateaus (Otsu, >= ~1 storey apart, each plateau flat and >= 20 % of the
    sample) report the upper plateau as a building:part-like volume (polygon from the nDSM, clipped to the footprint).
Nothing here is location-specific; thresholds are physical (metres, pixels, shares). All values are measurements of one
survey at the provider's vintage, not mapped attributes.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

VERSION = 1
EDGE_ERODE_M = 0.75        # inner sample: >= 0.75 px from the outline on ~1 m grids
SMALL_ERODE_M = 0.3
MIN_PIXELS = 6
MIN_VALID = 0.85           # finite nDSM share of the sample
VEG_EXG = 0.07             # excess-green index (2g - r - b) / (r + g + b) above which a cell is a crown
CROWN_ROUGH_M = 0.4        # |nDSM - 3x3 median| above which a cell is crown texture
MAX_ROUGH_M = 0.12         # median roughness of a footprint above which it is canopy (leaf-off crowns are not green)
MAX_VEG_SHARE = 0.45
GROUND_M = 1.5             # nDSM below this inside a footprint = ground
MAX_GROUND_SHARE = 0.3
MIN_HEIGHT_M = 2.0
MAX_IRREGULAR_MAD_M = 0.85  # robust residual of the best roof model above this: not a roof surface (crowns, clutter)
FLAT_MAX_MAD_M = 0.6       # flat roofs are planar: a 'flat' fit this rough is canopy texture, not a roof
FLAT_GRADIENT = 0.1        # plane gradient (m/m) below which a roof is flat (~6 deg)
PITCH_MIN = 0.22           # gable / hip slope (m/m, ~12 deg) above which a roof is pitched
STEP_MIN_M = 2.6           # plateaus at least ~one storey apart
STEP_MAX_STD_M = 0.9
STEP_MIN_SHARE = 0.2
STEP_MIN_AREA_M2 = 25.0
# measured wall height -> storeys: floor-to-floor incl. slabs ~8 % above the regional storey height, + ~0.5 m plinth /
# eaves structure (mapped building:levels vs measured eaves in the validation scenes: ~3.5 m per level)
STOREY_SCALE = 1.08
WALL_OFFSET_M = 0.5


def _r(x, nd=3):
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _robust_lstsq(A, y, iters=3):
    """Least squares with residual trimming (2.5 x MAD); returns coefficients, MAD of the kept residuals, kept mask."""
    keep = np.ones(len(y), bool)
    coef = np.zeros(A.shape[1])
    for _ in range(iters):
        if keep.sum() < A.shape[1] + 2:
            break
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        r = y - A @ coef
        mad = float(np.median(np.abs(r[keep] - np.median(r[keep])))) * 1.4826 + 1e-3
        keep = np.abs(r) <= max(0.35, 2.5 * mad)
    r = y - A @ coef
    mad = float(np.median(np.abs(r[keep]))) * 1.4826 if keep.any() else float('inf')
    return coef, mad, keep


def gable_fit(q, v, step_deg=6):
    """v = a + s * (-|u - u0|), u = q . n(theta): ridge direction theta and offset u0 by least squares over a grid, then a
    robust refit. Returns (coef [a + s * w0 at the outline is eaves], mad, half-width, ridge bearing deg)."""
    best = None
    for th in np.radians(np.arange(0, 180, step_deg)):
        u = q @ np.array([math.cos(th), math.sin(th)])
        for u0 in np.quantile(u, np.linspace(0.2, 0.8, 7)):
            X = -np.abs(u - u0)
            vx = float(np.var(X))
            if vx < 1e-6:
                continue
            sl = float(np.mean((X - X.mean()) * (v - v.mean()))) / vx
            sse = float(np.sum((v - v.mean() - sl * (X - X.mean())) ** 2))
            if sl > 0 and (best is None or sse < best[0]):
                best = (sse, th, u0)
    if best is None:
        return np.array([float(np.median(v)), 0.0]), float('inf'), 1.0, None, np.ones(len(v), bool)
    _, th, u0 = best
    u = q @ np.array([math.cos(th), math.sin(th)])
    half = float(max(u.max() - u0, u0 - u.min()))
    w = half - np.abs(u - u0)       # distance from the outline across the slope (0 at the farther eaves)
    coef, mad, keep = _robust_lstsq(np.column_stack((np.ones(len(v)), w)), v)
    return coef, mad, half, round((math.degrees(th) + 90) % 180, 1), keep


def volume_fit(poly, xy, v):
    """Best single roof model of one volume: flat / skillion (plane), gabled (two planes, any ridge direction), hipped
    (height ~ distance to the outline). eaves = model height at the outline (the edge erosion extrapolated), ridge = p95."""
    import shapely
    p = {q: float(np.percentile(v, q)) for q in (5, 10, 60, 90, 95)}
    c = np.asarray(poly.centroid.coords[0]); q = xy - c
    pc, pmad, _ = _robust_lstsq(np.column_stack((np.ones(len(v)), q)), v)
    grad = float(math.hypot(pc[1], pc[2]))
    d = shapely.distance(shapely.points(xy), poly.exterior)
    hc, hmad, hkeep = _robust_lstsq(np.column_stack((np.ones(len(v)), d)), v)
    gc, gmad, half, ridge_dir, gkeep = gable_fit(q, v)
    spread = p[90] - p[10]
    res = dict(fits=dict(plane=dict(gradient=_r(grad), mad_m=_r(pmad)), hip=dict(slope=_r(hc[1]), mad_m=_r(hmad)),
                         gable=dict(slope=_r(gc[1]), mad_m=_r(gmad))))   # JSON-safe: failed fits are None, never Infinity
    if grad < FLAT_GRADIENT and spread < 1.5 or spread < 1.0 or (pmad <= min(hmad, gmad) and grad < PITCH_MIN and spread < 2.0):
        shape, mad = 'flat', pmad
    elif min(hmad, gmad) < pmad * 0.85 and max(hc[1], gc[1]) >= PITCH_MIN:
        if gmad <= hmad * 0.9 and gc[1] >= PITCH_MIN:
            shape, coef, mad, keep = 'gabled', gc, gmad, gkeep
            res['ridge_bearing_deg'] = ridge_dir
        else:
            shape, coef, mad, keep = 'hipped', hc, hmad, hkeep
        res['pitch_deg'] = round(math.degrees(math.atan(float(coef[1]))), 1)
    elif grad >= PITCH_MIN and pmad < 0.6:
        shape, mad = 'skillion', pmad
        res['pitch_deg'] = round(math.degrees(math.atan(grad)), 1)
    else:
        shape, mad = 'flat', min(pmad, hmad, gmad)
    if shape == 'flat':
        res.update(shape='flat', eaves_m=round(p[60], 2), ridge_m=round(p[60], 2))
    elif shape == 'skillion':
        res.update(shape='skillion', eaves_m=round(p[5], 2), ridge_m=round(p[95], 2))
    else:
        ridge = float(np.percentile(v[keep], 97)) if keep.sum() >= 6 else p[95]   # model inliers: no chimney / crown tips
        eaves = float(np.clip(coef[0], p[5] - 0.4, ridge - 0.8))   # intercept at the outline, never far below the lowest roof cells
        res.update(shape=shape, eaves_m=round(eaves, 2), ridge_m=round(ridge, 2))
    res['mad_m'] = round(float(mad), 3) if math.isfinite(float(mad)) else 99.0   # degenerate fit: never a reliable roof
    return res


def otsu(v, bins=64):
    hist, edges = np.histogram(v, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w = np.cumsum(hist); w2 = w[-1] - w
    m = np.cumsum(hist * mids)
    with np.errstate(divide='ignore', invalid='ignore'):
        mu1 = m / w; mu2 = (m[-1] - m) / w2
        between = w * w2 * (mu1 - mu2) ** 2
    between[~np.isfinite(between)] = -1
    return float(edges[int(np.argmax(between)) + 1])


class NdsmEvidence:
    """nDSM + imagery vegetation index on the terrain grid of one scene."""

    def __init__(self, scene, root):
        from PIL import Image
        rec = scene.get('elevation_ndsm_v1') or {}
        self.ok = False
        self.reason = None
        f = (rec.get('ndsm') or {}).get('file')
        if not f or not (Path(root) / f).exists():
            self.reason = 'no elevation_ndsm_v1 raster in this scene (provider without DSM, or baseline elevation)'
            return
        path = Path(root) / f
        if rec['ndsm'].get('sha256') and _sha(path) != rec['ndsm']['sha256']:
            self.reason = 'nDSM sha256 mismatch: ignored'
            return
        a = np.asarray(Image.open(path), np.float32)
        a = np.where(a <= float(rec.get('nodata', -9999)) + 0.5, np.nan, a)
        self.z = a
        self.h, self.w = a.shape
        self.west, self.north = float(rec['west_m']), float(rec['north_m'])
        self.sx, self.sy = (float(v) for v in rec['sample_spacing_m'])
        self.record = rec
        src = rec.get('dsm_source') or {}
        self.provider = dict(provider_id=rec.get('provider_id'), provider=src.get('provider'), vintage=src.get('vintage'),
                             vintage_year=src.get('vintage_year'), native_resolution_m=src.get('native_resolution_m'),
                             licence=rec.get('licence'), attribution=rec.get('attribution'), ndsm_sha256=rec['ndsm'].get('sha256'))
        t = scene.get('terrain') or {}
        self.img = None
        if t.get('imagery_file') and (Path(root) / t['imagery_file']).exists():
            Image.MAX_IMAGE_PIXELS = None
            self.img = Image.open(Path(root) / t['imagery_file']).convert('RGB')
            self.img_ext = t['imagery_extent_m']
            self.provider['vegetation_index'] = 'excess green of ' + str((t.get('imagery_source') or {}).get('provider_id') or 'scene imagery')
        self.ok = True

    # -------------------------------------------------------------- sampling
    def _window(self, poly, pad=2):
        x0, y0, x1, y1 = poly.bounds
        c0 = max(0, int(math.floor((x0 - self.west) / self.sx)) - pad); c1 = min(self.w, int(math.ceil((x1 - self.west) / self.sx)) + pad + 1)
        r0 = max(0, int(math.floor((self.north - y1) / self.sy)) - pad); r1 = min(self.h, int(math.ceil((self.north - y0) / self.sy)) + pad + 1)
        if c1 - c0 < 1 or r1 - r0 < 1:
            return None
        xs = self.west + np.arange(c0, c1) * self.sx; ys = self.north - np.arange(r0, r1) * self.sy
        gx, gy = np.meshgrid(xs, ys)
        return (r0, r1, c0, c1), gx, gy

    def _greenness(self, r0, r1, c0, c1):
        """Excess-green index averaged over each nDSM cell of the window (box filter of the imagery)."""
        from PIL import Image
        if self.img is None:
            return None
        e = self.img_ext; W, H = self.img.size
        px = (e['east_m'] - e['west_m']) / W; py = (e['north_m'] - e['south_m']) / H
        left = self.west + (c0 - 0.5) * self.sx; right = self.west + (c1 - 0.5) * self.sx
        top = self.north - (r0 - 0.5) * self.sy; bottom = self.north - (r1 - 0.5) * self.sy
        box = ((left - e['west_m']) / px, (e['north_m'] - top) / py, (right - e['west_m']) / px, (e['north_m'] - bottom) / py)
        if box[0] < 0 or box[1] < 0 or box[2] > W or box[3] > H:
            return None
        rgb = np.asarray(self.img.resize((c1 - c0, r1 - r0), Image.BOX, box=box), np.float32)
        s = rgb.sum(-1) + 1e-3
        exg = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / s
        return np.where(s > 45, exg, 0.0)   # very dark (shadow) cells carry no colour evidence

    # -------------------------------------------------------------- per building
    def measure(self, footprint, sample=False):
        """Measured roof of one footprint (local metres): dict(status='ok'|'height_only'|reason, ...). sample=True also
        returns the used cells (_xy, _v: not serialisable) for evaluations."""
        import shapely
        from shapely.geometry import Polygon
        poly = Polygon([p[:2] for p in footprint]).buffer(0)
        if poly.is_empty or poly.geom_type != 'Polygon':
            return dict(status='invalid_footprint')
        win = self._window(poly)
        if win is None:
            return dict(status='outside_ndsm_grid')
        (r0, r1, c0, c1), gx, gy = win
        z = self.z[r0:r1, c0:c1]
        erode = EDGE_ERODE_M; core = poly.buffer(-erode)
        inside = shapely.contains_xy(core, gx, gy) if not core.is_empty else np.zeros(gx.shape, bool)
        if inside.sum() < 2 * MIN_PIXELS:
            erode = SMALL_ERODE_M; core = poly.buffer(-erode)
            inside = shapely.contains_xy(core, gx, gy) if not core.is_empty else np.zeros(gx.shape, bool)
        n = int(inside.sum())
        out = dict(footprint_m2=round(poly.area, 1), erode_m=erode, pixels=n)
        if n < MIN_PIXELS:
            return dict(out, status='too_small')
        v = z[inside]
        fin = np.isfinite(v)
        out['valid_fraction'] = round(float(fin.mean()), 3)
        if fin.mean() < MIN_VALID:
            return dict(out, status='no_coverage')
        g = self._greenness(r0, r1, c0, c1)
        green = (g[inside] > VEG_EXG) if g is not None else np.zeros(n, bool)
        # crowns without green (leaf-off flights, conifers, shadow): speckled nDSM, roofs are piecewise smooth
        from scipy.ndimage import median_filter
        zz = np.where(np.isfinite(z), z, 0.0)
        rough = np.abs(zz - median_filter(zz, size=3, mode='nearest'))[inside]
        out['roughness_m'] = round(float(np.median(rough[fin])), 3)
        rough_fp = out['roughness_m'] > MAX_ROUGH_M   # whole footprint speckled: crown, or a busy roof (decided by the fit)
        veg = green | ((rough > CROWN_ROUGH_M) & (not rough_fp))
        out['vegetation_share'] = round(float(veg.mean()), 3)
        use = fin & ~veg
        if veg.mean() > MAX_VEG_SHARE or use.sum() < max(MIN_PIXELS, 0.5 * n):
            return dict(out, status='vegetation')
        vals = v[use]
        ground = float((vals < GROUND_M).mean())
        out['ground_share'] = round(ground, 3)
        if ground > MAX_GROUND_SHARE:
            return dict(out, status='ground_inside')
        ok_px = vals >= GROUND_M
        xy = np.column_stack((gx[inside][use][ok_px], gy[inside][use][ok_px])); vals = vals[ok_px]
        if len(vals) < MIN_PIXELS:
            return dict(out, status='ground_inside')
        p = {q: float(np.percentile(vals, q)) for q in (5, 10, 25, 50, 60, 75, 90, 95)}
        out['p'] = {str(k): round(x, 2) for k, x in p.items()}
        if sample:
            out['_xy'], out['_v'] = xy, vals
        if p[95] < MIN_HEIGHT_M:
            return dict(out, status='too_low')
        model = self._roof_model(poly, xy, vals, p)
        out.update(model)
        if rough_fp and (model['mad_m'] > FLAT_MAX_MAD_M or model.get('step')):
            return dict(out, status='vegetation')   # speckled and no clean roof plane: canopy over / instead of the roof
        if model['mad_m'] > (FLAT_MAX_MAD_M if model['shape'] == 'flat' and not model.get('step') else MAX_IRREGULAR_MAD_M):
            # complex roof (cross gables, courtyards, misaligned outline) that no single model explains: the height
            # distribution is still evidence (eaves ~ p10, ridge ~ p90); the roof form stays the regional decision
            return dict(out, status='height_only', shape=None, eaves_m=round(p[10], 2), ridge_m=round(p[90], 2), mad_m=model['mad_m'],
                        fits=model.get('fits'))
        out['status'] = 'ok'
        return out

    def _roof_model(self, poly, xy, v, p):
        """One volume (flat / skillion / gabled / hipped), or two tiers: a lower flat podium (rear extensions, low wings,
        plinth blocks) + an upper volume with its own roof (building:part-like step)."""
        res = volume_fit(poly, xy, v)
        spread = p[90] - p[10]
        res['spread_m'] = round(spread, 2)
        res['step'] = None
        single_ok = res['mad_m'] <= 0.6 and not (res['shape'] == 'flat' and spread >= STEP_MIN_M)
        if single_ok or spread < STEP_MIN_M - 0.6 or len(v) < 24:
            return res
        t = otsu(v)
        lo, hi = v < t, v >= t
        if lo.mean() < STEP_MIN_SHARE or hi.mean() < STEP_MIN_SHARE or lo.sum() < 12 or hi.sum() < 12:
            return res
        ml, mh = float(np.median(v[lo])), float(np.median(v[hi]))
        if mh - ml < STEP_MIN_M - 0.6 or float(np.std(v[lo])) > STEP_MAX_STD_M:
            return res
        upper = self._step_polygon(poly, xy, hi)
        if upper is None:
            return res
        top = volume_fit(upper, xy[hi], v[hi])
        if top['mad_m'] > 0.8 or top['eaves_m'] < ml + 1.5:
            return res
        podium = float(np.percentile(v[lo], 60))
        ring = [[round(x, 3), round(y, 3)] for x, y in list(upper.exterior.coords)[:-1]]
        step = dict(ring=ring, area_m2=round(upper.area, 1), share=round(upper.area / poly.area, 3), podium_m=round(podium, 2),
                    shape=top['shape'], eaves_m=top['eaves_m'], ridge_m=top['ridge_m'], mad_m=top['mad_m'], pitch_deg=top.get('pitch_deg'),
                    ridge_bearing_deg=top.get('ridge_bearing_deg'))
        return dict(shape='flat', eaves_m=round(podium, 2), ridge_m=round(podium, 2), mad_m=round(max(float(np.std(v[lo])), top['mad_m']), 3),
                    fits=res['fits'], spread_m=round(spread, 2), single=dict((k, res[k]) for k in ('shape', 'eaves_m', 'ridge_m', 'mad_m')), step=step)

    def _step_polygon(self, poly, xy, hi):
        """Upper tier as a polygon: union of its sample cells, 1-cell gaps closed, the edge erosion given back, clipped to the
        footprint, simplified; None when it is too small / nearly the whole footprint."""
        import shapely
        from shapely.ops import unary_union
        if hi.sum() < STEP_MIN_AREA_M2 / (self.sx * self.sy) * 0.6:
            return None
        cells = [shapely.box(x - self.sx / 2, y - self.sy / 2, x + self.sx / 2, y + self.sy / 2) for x, y in xy[hi]]
        upper = unary_union(cells).buffer(0.6, join_style='mitre').buffer(-0.6, join_style='mitre')
        upper = upper.buffer(EDGE_ERODE_M, join_style='mitre').intersection(poly)
        if upper.geom_type in ('MultiPolygon', 'GeometryCollection'):
            polys = [g for g in upper.geoms if g.geom_type == 'Polygon']
            upper = max(polys, key=lambda g: g.area) if polys else None
        if upper is None or upper.is_empty:
            return None
        upper = upper.simplify(0.5).buffer(0)
        if upper.geom_type != 'Polygon' or upper.area < STEP_MIN_AREA_M2 or upper.area > 0.85 * poly.area or len(upper.exterior.coords) > 40:
            return None
        from shapely.geometry.polygon import orient
        return orient(upper, 1.0)


def storeys_for(eaves_m, storey_m, ground_extra_m):
    """Storey count for a measured wall height with the regional storey height (2.4-4.6 m per storey)."""
    n = max(1, int(round((eaves_m - ground_extra_m) / storey_m)))
    while n > 1 and eaves_m / n < 2.4:
        n -= 1
    while eaves_m / n > 4.6:
        n += 1
    return n
