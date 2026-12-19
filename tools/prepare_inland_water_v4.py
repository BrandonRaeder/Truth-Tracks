"""MIT. Inland water v4 for derived *_classes_v3 scenes: water optics from imagery + climate, river flow fields from the
inland_water_v3 flow lines, emergent reeds on wetland shores. Display only; key `inland_water_v4`, files under
data/rasters/inland_water_v4/ (sha256-checked natively by Source/TruthTracks/TruthInlandWaterV4.cpp). Other keys are
never touched; the scene file is re-read and replaced atomically with only this key changed.

1. Optics (every rendered inland body: inland_water bodies not replaced by v3, v3 river surfaces, v3 context lakes).
   Bio-optical three-component model (pure water, Pope & Fry 1997 absorption; phytoplankton CHL; coloured dissolved
   organic matter a_g(440) with S = 0.017 /nm; non-algal suspended sediment TSS with absorption and backscatter) at the
   RGB band centres 650/555/470 nm. Remote-sensing reflectance from the Gordon/Lee quasi-single-scattering form
   (r_rs = 0.089 u + 0.125 u^2, u = b_b / (a + b_b), Rrs = 0.52 r_rs / (1 - 1.7 r_rs)). The three concentrations are a
   MAP fit (log space) of the de-glinted water-leaving reflectance observed in the scene imagery (median inside the
   body, shore pixels eroded) against climate/morphology priors (Koppen class, altitude, river vs standing water,
   pond size): clear alpine / oligotrophic, humic boreal (tea), turbid tropical rivers (brown), eutrophic ponds (green).
   Bodies the imagery does not resolve keep the prior. Single Layer Water coefficients (isotropic phase): single-scatter
   albedo SLW_SCATTER b_b / (a + SLW_SCATTER b_b) (matches the analytic water-leaving reflectance) at an extinction of
   a + b_b + 0.25 b_p (bed visibility follows the turbidity). Context lakes joined to a core body share its optics.
2. River flow (v3 `kind == river` surfaces): per vertex direction from the nearest OSM waterway (ways point downstream;
   checked against the v3 surface's downhill gradient), else the downhill gradient; speed by Manning
   (n = 0.035) from the smoothed v3 water-surface slope and the v3 display depth at the vertex (depth(s) of the bank
   model, so it falls to zero at the banks); turbulence (foam) from the Froude number and steep reaches (rapids).
   Records float32 (east m/s, north m/s, turbulence 0..1, depth m), bound to the v3 mesh sha256.
3. Reeds: Phragmites / Typha clumps (BiomeV1 reeds meshes) in the -1.5..+0.3 m shore band of v3 bodies where the
   ground is wetland (surface-class mud_wetland share, WorldCover 90), standing on the v3 shaped bank / bed, not on
   buildings/roads, at most ~1 m deep.

Usage: prepare_inland_water_v4.py <scene_name_or_path> [--dry-run]
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shapely  # noqa: E402
from shapely.geometry import MultiLineString, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path('data/rasters/inland_water_v4')
SCHEMA = 1
LAMBDA = np.array([650.0, 555.0, 470.0])
AW = np.array([0.340, 0.0596, 0.0158])            # pure water absorption /m (Pope & Fry 1997)
BBW = np.array([0.00033, 0.00093, 0.0017])         # pure water backscatter /m (Morel 1974, b_w / 2)
APH = np.array([0.012, 0.006, 0.030])              # phytoplankton absorption per CHL^0.65 (Bricaud-like shape)
CDOM = np.exp(-0.017 * (LAMBDA - 440.0))           # a_g(lambda) / a_g(440)
NAP = 0.04 * np.exp(-0.0123 * (LAMBDA - 443.0))    # non-algal particle absorption per g/m3
BBP = 0.012 * (LAMBDA / 555.0) ** -0.7             # mineral particle backscatter per g/m3
BBPH = 0.0016 * (555.0 / LAMBDA)                   # phytoplankton backscatter per CHL^0.62
GLINT = np.array([0.002, 0.003, 0.005])            # residual sky reflection in BOA water pixels (subtracted)
MANNING_N = 0.035
# Single Layer Water single-scatter reflectance (sun + sky, isotropic phase) is ~ omega / 3.5 for small albedo omega;
# the analytic model gives pi Rrs ~ 0.145 b_b / (a + b_b): scattering = 0.5 b_b reproduces the fitted reflectance.
SLW_SCATTER = 0.5
REED_MESHES = {'phragmites_a': '/Game/Vegetation/BiomeV1/reeds/SM_reeds_phragmites_a.SM_reeds_phragmites_a',
               'phragmites_b': '/Game/Vegetation/BiomeV1/reeds/SM_reeds_phragmites_b.SM_reeds_phragmites_b',
               'cattail': '/Game/Vegetation/BiomeV1/reeds/SM_reeds_cattail_a.SM_reeds_cattail_a'}
REED_SPACING_M = 1.1


def write_blob(name, blob):
    h = hashlib.sha256(blob).hexdigest()
    path = OUT_DIR / f'{name}_{h[:16]}.bin'
    (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    if not (ROOT / path).exists():
        (ROOT / path).write_bytes(blob)
    return {'file': path.as_posix(), 'sha256': h, 'bytes': len(blob)}


# ------------------------------------------------------------------ optics
def iops(chl, ag, tss):
    a = AW + APH * chl ** 0.65 + ag * CDOM + NAP * tss
    bb = BBW + BBP * tss + BBPH * chl ** 0.62
    return a, bb


def water_reflectance(a, bb):
    u = bb / (a + bb)
    r = 0.089 * u + 0.125 * u * u
    return math.pi * 0.52 * r / (1 - 1.7 * r)


def koppen(scene):
    pol = ((scene.get('terrain') or {}).get('imagery_source') or {}).get('season_policy') or {}
    k = str(pol.get('koppen') or '').split(' ')[0]
    if not k:
        votes = {}
        for t in (scene.get('vegetation') or {}).get('instances', [])[:2000]:
            c = t.get('climate_class')
            if c:
                votes[c] = votes.get(c, 0) + 1
        k = max(votes, key=votes.get) if votes else ''
    return k


def priors(scene, kind, area_m2):
    """log10 means of (CHL mg/m3, a_g(440) /m, TSS g/m3) and their sd: climate, altitude, river vs pond."""
    k = koppen(scene); alt = float(scene['origin'].get('altitude_m') or 0.0)
    mu = np.log10([3.0, 0.3, 3.0]); notes = []
    def mul(f, why):
        nonlocal mu
        mu = mu + np.log10(f); notes.append(why)
    if k[:1] == 'A' or k in ('Cfa', 'Cwa', 'Cwb'):
        mul([2.0, 1.5, 3.0], 'warm humid climate: productive, sediment-laden')
    elif k[:1] == 'B':
        mul([2.0, 1.0, 2.5], 'arid climate: evaporative, turbid')
    elif k[:1] == 'D' and k[-1:] in ('c', 'd') or k[:1] == 'D' and alt < 800:
        mul([0.7, 4.0, 0.6], 'boreal climate: humic (tea-coloured) water')
    if k[:1] == 'E' or alt > 1200:
        mul([0.35, 0.35, 0.5], 'alpine / polar: oligotrophic, clear')
    if kind == 'river':
        mul([0.8, 1.5, 4.0], 'river: suspended sediment, catchment DOM')
    elif area_m2 < 1e4:
        mul([3.0, 1.5, 1.5], 'small pond: eutrophic, green')
    return mu, np.array([0.6, 0.5, 0.6]), dict(koppen=k, altitude_m=round(alt, 1), rules=notes)


def fit_optics(observed, mu, sd):
    from scipy.optimize import minimize
    def cost(x):
        a, bb = iops(*(10 ** x))
        m = water_reflectance(a, bb)
        c = 0.0 if observed is None else float((((np.log(m) - np.log(observed)) / 0.25) ** 2).sum())
        return c + float((((x - mu) / sd) ** 2).sum())
    lo, hi = np.log10([0.05, 0.005, 0.05]), np.log10([300.0, 20.0, 500.0])
    best = min((minimize(cost, np.clip(x0, lo, hi), method='L-BFGS-B', bounds=list(zip(lo, hi))) for x0 in (mu, mu + [0.5, 0, 0.5], mu - [0.5, 0, 0.5])),
               key=lambda r: r.fun)
    return 10 ** best.x


def optics_entry(observed, n_pixels, mu, sd, prior_notes):
    chl, ag, tss = fit_optics(observed, mu, sd)
    a, bb = iops(chl, ag, tss)
    model = water_reflectance(a, bb)
    # Single Layer Water: keep the single-scatter albedo of the reflectance calibration (SLW_SCATTER b_b against a) but
    # raise the extinction to a + b_b + 0.25 b_p (b_p total particle scattering, b_b/b ~ 0.019 minerals, 0.006 algae),
    # so the bed and banks fade with depth like the real beam attenuation (turbid rivers hide the bottom within decimetres).
    bp = BBP * tss / 0.019 + BBPH * chl ** 0.62 / 0.006
    omega = SLW_SCATTER * bb / (a + SLW_SCATTER * bb)
    sigma_t = a + bb + 0.25 * bp
    scattering, absorption = omega * sigma_t, (1 - omega) * sigma_t
    t = float(np.clip(math.log10(max(tss, 1.0)) / 2.5, 0, 1))
    foam = (np.array([0.82, 0.82, 0.80]) * (1 - t) + np.array([0.70, 0.64, 0.54]) * t).round(3).tolist()
    clarity = 'clear' if (chl < 2 and tss < 2 and ag < 0.4) else 'humic' if ag > 1.0 and tss < 10 else 'turbid' if tss > 15 else \
        'eutrophic' if chl > 15 else 'moderate'
    return dict(version=1, status='inferred' if observed is not None else 'prior', model='three_component_bio_optical_rgb_v1',
                class_hint=clarity, chl_mg_m3=round(float(chl), 3), cdom_ag440_per_m=round(float(ag), 4), tss_g_m3=round(float(tss), 3),
                absorption_per_m=[round(float(v), 5) for v in absorption], scattering_per_m=[round(float(v), 6) for v in scattering],
                water_absorption_per_m=[round(float(v), 5) for v in a], backscatter_per_m=[round(float(v), 6) for v in bb],
                particle_scattering_per_m=[round(float(v), 4) for v in bp], phase_g=0.0, foam_rgb=foam,
                secchi_estimate_m=round(float(1.7 / max(1e-3, (a + 18 * bb)[1])), 2),
                observed_water_reflectance=None if observed is None else [round(float(v), 5) for v in observed],
                modelled_water_reflectance=[round(float(v), 5) for v in model], imagery_pixels=int(n_pixels), prior=prior_notes)


class Imagery:
    """Scene imagery as BOA-like reflectance (Sentinel-2 BOA encoding inverted; other orthophotos: sRGB / 1.6)."""

    def __init__(self, path, ext, boa):
        self.img = np.asarray(Image.open(ROOT / path).convert('RGB'), np.float32)
        self.ext = ext; self.h, self.w = self.img.shape[:2]
        if boa:
            from sentinel_season_v2 import boa_reflectance
            self.refl = boa_reflectance(self.img)
        else:
            s = self.img / 255.0
            self.refl = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4) / 1.6
        self.px = (ext['east_m'] - ext['west_m']) / self.w

    def median_in(self, geom, erode_px=1.5):
        from rasterio import features as rf
        from rasterio.transform import from_bounds
        e = self.ext
        g = geom.buffer(-erode_px * self.px)
        if g.is_empty:
            return None, 0
        tr = from_bounds(e['west_m'], e['south_m'], e['east_m'], e['north_m'], self.w, self.h)
        m = rf.rasterize([(g, 1)], out_shape=(self.h, self.w), transform=tr, fill=0, dtype='uint8').astype(bool)
        n = int(m.sum())
        if n < 6:
            return None, n
        v = self.refl[m]
        v = v[(v.max(1) < 0.3)]  # drop sun glint / ice / bright mixed pixels
        if len(v) < 6:
            return None, n
        return np.maximum(np.median(v, 0) - GLINT, 5e-4), int(len(v))


def scene_imagery(scene):
    t = scene['terrain']
    boa = 'BOA' in str((t.get('imagery_source') or {}).get('provider', ''))
    from imagery_deghost_v1 import core_imagery_path   # de-ghosted core when bound: vessels never enter the water optics
    core = Imagery(core_imagery_path(scene), t['imagery_extent_m'], boa) if t.get('imagery_file') else None
    sur = scene.get('surroundings') or {}
    ctx = Imagery(sur['imagery_file'], sur['imagery_extent_m'], boa) if sur.get('imagery_file') else None
    return core, ctx


def load_ttc1(path):
    b = (ROOT / path).read_bytes()
    magic, version, count, length = struct.unpack('<4sIII', b[:16])
    assert magic == b'TTC1' and version == 1
    v = np.frombuffer(b, '<f4', count * 4, 16).reshape(-1, 4).astype(np.float64)
    f = np.frombuffer(b, '<u4', length, 16 + count * 16).reshape(-1, 3).astype(np.int64)
    return v, f


def mesh_polygon(v, f):
    return unary_union(shapely.polygons(v[f][:, :, :2])).buffer(0)


def boundary_lines(v, f, bounds=None):
    """Mesh boundary edges; edges on the core-domain rectangle (a clip, not a shore) are left out when bounds are given."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    b = u[c == 1]
    if bounds is not None and len(b):
        m = 0.5 * (v[b[:, 0], :2] + v[b[:, 1], :2]); w, s_, e_, n = bounds
        edge = np.minimum.reduce([np.abs(m[:, 0] - w), np.abs(m[:, 0] - e_), np.abs(m[:, 1] - s_), np.abs(m[:, 1] - n)])
        b = b[edge > 0.5] if (edge > 0.5).any() else b
    return MultiLineString([v[list(p), :2] for p in b])


# ------------------------------------------------------------------ flow
def vertex_gradient(v, f):
    p = v[f][:, :, :3]
    e1 = p[:, 1] - p[:, 0]; e2 = p[:, 2] - p[:, 0]
    n = np.cross(e1, e2); area = 0.5 * np.abs(n[:, 2])
    nz = np.where(np.abs(n[:, 2]) < 1e-12, 1e-12, n[:, 2])
    g = np.column_stack((-n[:, 0] / nz, -n[:, 1] / nz))  # dz/dx, dz/dy of each face plane
    acc = np.zeros((len(v), 2)); w = np.zeros(len(v))
    for k in range(3):
        np.add.at(acc, f[:, k], g * area[:, None]); np.add.at(w, f[:, k], area)
    return acc / np.maximum(w, 1e-12)[:, None]


def smooth(values, f, iterations):
    n = len(values)
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    deg = np.bincount(i, minlength=n).astype(float)
    x = values.astype(float).copy()
    for _ in range(iterations):
        s = np.zeros_like(x)
        np.add.at(s, i, x[j])
        x = 0.5 * x + 0.5 * s / np.maximum(deg, 1)[:, None] if x.ndim == 2 else 0.5 * x + 0.5 * s / np.maximum(deg, 1)
    return x


def river_flow(v, f, guides, bounds=None):
    from prepare_inland_water_v3 import depth
    xy = v[:, :2]; pts = shapely.points(xy); n = len(v)
    grad = smooth(vertex_gradient(v, f), f, 160)  # reach-scale slope (DSM-fitted profiles carry local steps)
    down = -grad; gnorm = np.linalg.norm(down, axis=1)
    direction = np.where(gnorm[:, None] > 1e-6, down / np.maximum(gnorm, 1e-12)[:, None], 0.0)
    best = np.full(n, np.inf); tang = np.zeros((n, 2)); guided = np.zeros(n, bool)
    for g in guides:
        line = g['line']
        d = shapely.distance(line, pts)
        near = (d < best) & (d < 60.0)
        if not near.any():
            continue
        t = shapely.line_locate_point(line, pts[near])
        a = np.asarray([p.coords[0][:2] for p in shapely.line_interpolate_point(line, np.maximum(t - 2.0, 0))])
        b = np.asarray([p.coords[0][:2] for p in shapely.line_interpolate_point(line, np.minimum(t + 2.0, line.length))])
        dv = b - a; dn = np.linalg.norm(dv, axis=1)
        ok = dn > 1e-6
        idx = np.flatnonzero(near)[ok]
        tang[idx] = dv[ok] / dn[ok][:, None]; best[idx] = d[near][ok]; guided[idx] = True
    # OSM direction checked against the downhill gradient of the fitted v3 surface (flip clear contradictions).
    agree = (tang * direction).sum(1)
    flip = guided & (gnorm > 2e-4) & (agree < -0.3)
    tang[flip] *= -1
    dirv = np.where(guided[:, None], tang, direction)
    dirv = smooth(dirv, f, 6); dn = np.linalg.norm(dirv, axis=1)
    dirv = np.where(dn[:, None] > 1e-6, dirv / np.maximum(dn, 1e-12)[:, None], 0.0)
    slope = np.clip((-grad * dirv).sum(1), 2e-5, 0.08)
    shore = boundary_lines(v, f, bounds)
    s = -shapely.distance(shore, pts)
    h = np.maximum(depth(s), 0.0)
    speed = (1.0 / MANNING_N) * np.maximum(h, 0.02) ** (2.0 / 3.0) * np.sqrt(slope)
    speed = np.where(dn > 1e-6, np.clip(speed, 0.0, 3.5), 0.0) * np.clip(h / 0.08, 0, 1)
    froude = speed / np.sqrt(9.80665 * np.maximum(h, 0.05))
    turb = np.clip(np.maximum((froude - 0.45) / 0.5, (slope - 0.006) / 0.03), 0, 1)
    turb = np.clip(smooth(turb, f, 4), 0, 1)
    rec = np.column_stack((dirv * speed[:, None], turb, h)).astype('<f4')
    stats = dict(guided_share=round(float(guided.mean()), 3), flipped=int(flip.sum()), speed_p50_m_s=round(float(np.median(speed)), 3),
                 speed_p95_m_s=round(float(np.percentile(speed, 95)), 3), turbulent_share=round(float((turb > 0.2).mean()), 4),
                 slope_p50=float('%.3g' % np.median(slope)))
    return rec, stats


# ------------------------------------------------------------------ reeds
def bank_heights(scene, rendered):
    from prepare_inland_water_v3 import BankHeights
    L = scene.get('inland_water_v3') or {}
    spec = L.get('banks')
    if not spec:
        return BankHeights(rendered, None)
    b = (ROOT / spec['file']).read_bytes()
    assert hashlib.sha256(b).hexdigest() == spec['sha256']
    _, _, count, n = struct.unpack('<4sIII', b[:16]); per = (n + 1) ** 2; rec = 12 + per * 4
    quads, zs = [], []
    for i in range(count):
        quads.append(struct.unpack('<I', b[16 + rec * i:20 + rec * i])[0]); zs.append(np.frombuffer(b[28 + rec * i:16 + rec * (i + 1)], '<f4'))
    return BankHeights(rendered, (None, np.concatenate(zs), n, quads))


def wetland_share(scene, xy):
    """Wetland evidence 0..1 within ~6 m: surface-class mud_wetland weight and WorldCover herbaceous wetland (90)."""
    out = np.zeros(len(xy))
    sc = (scene.get('ground_materials') or {}).get('surface_classes_v3')
    offs = np.array([[0, 0], [6, 0], [-6, 0], [0, 6], [0, -6]], float)
    if sc:
        ext = sc['extent_m']; wf = sc['weights'][11 // 4]['file']
        W = np.asarray(Image.open(ROOT / wf).convert('RGBA'), np.float32) / 255
        tot = sum(np.asarray(Image.open(ROOT / w['file']).convert('RGBA'), np.float32).sum(-1) / 255 for w in sc['weights'])
        h, w = W.shape[:2]
        for o in offs:
            p = xy + o
            c = np.clip(((p[:, 0] - ext['west_m']) / (ext['east_m'] - ext['west_m']) * w).astype(int), 0, w - 1)
            r = np.clip(((ext['north_m'] - p[:, 1]) / (ext['north_m'] - ext['south_m']) * h).astype(int), 0, h - 1)
            out = np.maximum(out, W[r, c, 11 % 4] / np.maximum(tot[r, c], 1e-3))
    lc = scene.get('landcover_raster')
    if isinstance(lc, dict) and lc.get('file') and (ROOT / lc['file']).exists():
        try:
            L = np.asarray(Image.open(ROOT / lc['file']))
            if L.ndim == 2:
                h, w = L.shape
                for o in offs:
                    p = xy + o
                    c = np.clip(((p[:, 0] - lc['west_m']) / (lc['east_m'] - lc['west_m']) * w).astype(int), 0, w - 1)
                    r = np.clip(((lc['north_m'] - p[:, 1]) / (lc['north_m'] - lc['south_m']) * h).astype(int), 0, h - 1)
                    out = np.maximum(out, (L[r, c] == 90).astype(float))
        except OSError:
            pass
    return out


def osm_wetlands(raw, origin):
    from prepare_scene import local_point
    polys = []
    for e in raw.get('elements', []):
        if e.get('type') != 'way' or (e.get('tags') or {}).get('natural') != 'wetland' or len(e.get('geometry', [])) < 4:
            continue
        pts = [local_point(q['lat'], q['lon'], origin['latitude'], origin['longitude'], digits=None)[:2] for q in e['geometry']]
        if pts[0] == pts[-1] or math.dist(pts[0], pts[-1]) < 1.0:
            g = Polygon(pts).buffer(0)
            if not g.is_empty:
                polys.append(g)
    return unary_union(polys) if polys else Polygon()


def reeds(scene, rendered, bodies, heights, domain, wet_osm):
    from prepare_inland_water_v3 import assign, levels_at, protected
    if not bodies:
        return None, 'no v3 bodies'
    band = unary_union([b.shore.buffer(1.6) for b in bodies]).intersection(domain)
    if band.is_empty:
        return None, 'no shore'
    x0, y0, x1, y1 = band.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, REED_SPACING_M), np.arange(y0, y1, REED_SPACING_M))
    xy = np.column_stack((gx.ravel(), gy.ravel()))
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256((scene['name'] + 'reeds_v4').encode()).digest()[:8], 'little'))
    xy = xy + rng.uniform(-0.45, 0.45, xy.shape) * REED_SPACING_M
    xy = xy[shapely.contains_xy(band, xy[:, 0], xy[:, 1])]
    if not len(xy):
        return None, 'no shore'
    wet = wetland_share(scene, xy)
    if not wet_osm.is_empty:  # mapped wetland (natural=wetland) within 8 m of the shore point
        wet = np.maximum(wet, shapely.contains_xy(wet_osm.buffer(8.0), xy[:, 0], xy[:, 1]).astype(float) * 0.8)
    keep = wet > 0.25
    xy, wet = xy[keep], wet[keep]
    if not len(xy):
        return None, 'shore ground is not wetland (surface classes / WorldCover)'
    s, which = assign(bodies, xy)
    keep = (s > -1.5) & (s < 0.3)
    xy, s, which, wet = xy[keep], s[keep], which[keep], wet[keep]
    prot = protected(scene)
    keep = ~shapely.contains_xy(prot, xy[:, 0], xy[:, 1]) if not prot.is_empty else np.ones(len(xy), bool)
    xy, s, which, wet = xy[keep], s[keep], which[keep], wet[keep]
    if not len(xy):
        return None, 'no free wetland shore'
    z = heights(xy); L = levels_at(bodies, xy, which)
    keep = (L - z) < 1.0
    xy, s, z, wet = xy[keep], s[keep], z[keep], wet[keep]
    pres = np.clip((wet - 0.25) / 0.35, 0, 1) * np.exp(-((s + 0.5) / 0.75) ** 2)
    keep = rng.uniform(0, 1, len(xy)) < pres
    xy, z = xy[keep], z[keep]
    if not len(xy):
        return None, 'no reeds after density'
    k = koppen(scene)
    share = [0.4, 0.4, 0.2] if k[:1] in ('C', 'D') else [0.5, 0.5, 0.0]
    kinds = list(REED_MESHES)
    variant = rng.choice(len(kinds), len(xy), p=share)
    yaw = rng.uniform(0, 360, len(xy)); scale = rng.uniform(0.7, 1.15, len(xy))
    col = np.ones((len(xy), 3)) * rng.uniform(0.85, 1.1, (len(xy), 1))
    groups = []
    for i, kind in enumerate(kinds):
        m = variant == i
        if not m.any():
            continue
        rec = np.column_stack((xy[m], z[m], yaw[m], scale[m], col[m])).astype('<f4')
        groups.append(dict(mesh=REED_MESHES[kind], stride=8, count=int(m.sum()), cull_m=260.0, **write_blob(f'reeds_{scene["name"]}_{kind}', rec.tobytes())))
    return groups, None


# ------------------------------------------------------------------ apply
def apply(scene, stem, dry_run=False):
    from grade_roads import render_terrain
    from shapely.geometry import box
    core_img, ctx_img = scene_imagery(scene)
    layer = {'schema_version': SCHEMA, 'generator': 'tools/prepare_inland_water_v4.py',
             'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'optics': {}, 'surfaces': [], 'notes': []}
    v3 = scene.get('inland_water_v3') or {}
    replaced = set(v3.get('replaces_bodies', []))
    # 1. optics: inland_water bodies still rendered
    for b in (scene.get('inland_water') or {}).get('bodies', []):
        if b['id'] in replaced:
            continue
        poly = unary_union([Polygon([p[:2] for p in r['exterior']], [[p[:2] for p in h] for h in r['holes']]) for r in b['regions']]).buffer(0)
        kind = 'river' if b.get('water_kind') == 'river' else 'standing'
        mu, sd, notes = priors(scene, kind, float(b.get('area_m2') or poly.area))
        obs, n = core_img.median_in(poly) if core_img else (None, 0)
        layer['optics'][b['id']] = optics_entry(obs, n, mu, sd, notes)
    # v3 surfaces: rivers (core imagery, flow) and context lakes (context imagery)
    guides = None
    for srf in v3.get('surfaces', []):
        spec = srf.get('mesh') or {}
        if not spec.get('file'):
            continue
        v, f = load_ttc1(spec['file'])
        poly = mesh_polygon(v, f)
        kind = 'river' if srf['kind'] == 'river' else 'standing'
        mu, sd, notes = priors(scene, kind, float(srf.get('area_m2') or poly.area))
        joined = str(srf.get('level_rule') or '')
        core_id = joined.split('core body ', 1)[1].split(' ')[0] if 'core body ' in joined else None
        if core_id and core_id in layer['optics']:  # the same lake continuing past the core edge: one water colour
            layer['optics'][srf['id']] = dict(layer['optics'][core_id], shared_with=core_id)
        else:
            img = core_img if srf['kind'] == 'river' else ctx_img
            obs, n = img.median_in(poly) if img else (None, 0)
            layer['optics'][srf['id']] = optics_entry(obs, n, mu, sd, notes)
        if srf['kind'] != 'river':
            continue
        if guides is None:
            from prepare_inland_water_v3 import load_raw, waterway_lines
            guides = waterway_lines(load_raw(scene), scene['origin'])
        t = scene['terrain']
        rec, stats = river_flow(v, f, guides, (t['west_m'], t['south_m'], t['east_m'], t['north_m']))
        layer['surfaces'].append(dict(id=srf['id'], v3_mesh_sha256=spec['sha256'], vertices=int(len(v)),
                                      flow=write_blob(f'flow_{stem}_{srf["id"].replace("#", "_")}', rec.tobytes()), **stats))
    # 3. reeds on wetland shores of the v3 bodies
    if v3.get('banks'):
        from prepare_inland_water_v3 import core_bodies, inferred_waterways, load_raw
        rendered = render_terrain(scene)
        domain = box(rendered['west_m'], rendered['south_m'], rendered['east_m'], rendered['north_m'])
        raw = load_raw(scene); notes_v3, skipped = [], []
        bodies, lines = core_bodies(scene, raw, rendered, domain, notes_v3)
        inferred, _ = inferred_waterways(scene, lines, bodies, rendered, domain, notes_v3, skipped)
        groups, why = reeds(scene, rendered, bodies + inferred, bank_heights(scene, rendered), domain, osm_wetlands(raw, scene['origin']))
        if groups:
            layer['reeds'] = {'groups': groups, 'count': sum(g['count'] for g in groups),
                              'rule': 'jittered 1.1 m lattice in the -1.5..+0.3 m shore band where mud_wetland share / WorldCover 90 / OSM natural=wetland > 0.25 '
                                      'within 6 m; presence exp(-((s+0.5)/0.75)^2); bed <= 1 m below the water; on the v3 bank surface'}
        else:
            layer['notes'].append({'id': 'reeds', 'reason': why})
    layer['limitations'] = [
        'Optics are a three-component bio-optical fit to one imagery colour per body plus climate priors, not water samples; '
        'bottom reflectance in shallow clear water and residual glint bias the fit.',
        'River velocities are Manning estimates from the smoothed display water surface and display depth (no gauge, no '
        'discharge); rapids/foam follow the Froude number and steep reaches only (no mapped rocks).',
        'Reeds follow wetland ground evidence at the shore, not mapped vegetation.']
    if not layer['optics'] and not layer['surfaces']:
        scene.pop('inland_water_v4', None)
        return {'inland_water_v4': 'nothing to do'}
    if not dry_run:
        scene['inland_water_v4'] = layer
    return {'inland_water_v4': {'optics': {k: {kk: o[kk] for kk in ('status', 'class_hint', 'chl_mg_m3', 'cdom_ag440_per_m', 'tss_g_m3', 'imagery_pixels')}
                                           for k, o in list(layer['optics'].items())[:12]},
                                'optics_count': len(layer['optics']),
                                'surfaces': [{k: v for k, v in s.items() if k != 'flow'} for s in layer['surfaces']],
                                'reeds': (layer.get('reeds') or {}).get('count', 0), 'notes': layer['notes']}}


def write_key_atomically(path, key, value):
    """Re-read the current scene, change only `key`, replace the file atomically (other agents may write other keys)."""
    current = json.loads(path.read_text(encoding='utf-8'))
    if value is None:
        current.pop(key, None)
    else:
        current[key] = value
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + '.', suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(current, separators=(',', ':')))
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(); p.add_argument('scene'); p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    path = Path(a.scene)
    if not path.exists():
        path = ROOT / 'data/scenes' / (a.scene + '.json')
    if not path.stem.endswith('_classes_v3'):
        raise SystemExit('inland_water_v4 writes derived *_classes_v3 scenes only')
    scene = json.loads(path.read_text(encoding='utf-8'))
    result = apply(scene, path.stem, a.dry_run)
    if not a.dry_run:
        write_key_atomically(path, 'inland_water_v4', scene.get('inland_water_v4'))
    print(json.dumps(result, indent=1, default=str)[:20000])


if __name__ == '__main__':
    main()
