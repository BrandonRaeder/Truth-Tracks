"""MIT. Water v2 for derived scenes: context-ring ocean + deterministic surf foam (display only).

1. Context marine partition. The context ring's land/water split comes from directed OSM coastline
   (tools/prepare_surroundings.py -> enrich_geography.classify_coast). That classifier labels each polygonized cell
   by the side of the single nearest coastline segment, which is ambiguous at polygon vertices: an open-sea cell
   with many island holes (archipelagos) can come out as land, so the sea renders as the photo on the land mesh
   (no water surface, no reflections). Here every coastline segment votes for the cells on its left (land) and
   right (water) by probing just beside its midpoint; cells take the length-weighted majority. When the result
   differs from the stored partition, the context land/water meshes are rebuilt on the same 60 m lattice
   (land heights = barycentric samples of the stored land mesh; water = mapped level minus curvature beyond the
   120 m seam blend, exactly as prepare_surroundings writes it). Inland lakes are never marine (OSM coastline only).
2. Context seabed. Where the core uses the satellite seabed (`satellite_bathymetry_v1`) and the context has no
   measured seabed, the same Stumpf log-ratio estimate runs on the context imagery (self-calibrated shore/deep
   ratio; water column = the core's Kd/body so both rings share one optical model) and is blended to the core
   estimate within 240 m of the core edge. Output: a seabed mesh on the context water lattice (true depth per
   vertex, geometry capped at 6 m like the core) + bottom-albedo texture over the context imagery extent.
3. Surf foam (`surf` sub-key). RGBA mask textures (core 2 m grid, context imagery grid):
   R = breaking intensity: reef-crest / surf pixels detected in the imagery (bright neutral water, connected,
   near shallow water or shore) + a shoreline swash band scaled by wave exposure (fraction of 32 rays that cross
   >= 9 km of water or leave the context domain) and, where estimated depth exists, damped inside reef-sheltered
   lagoons; G = distance to the shoreline (2 m units) so foam bands travel shoreward. Overlay meshes are the water
   triangles that touch surf (same vertices, wave-fade colour), drawn by M_SurfFoamV1.

Writes key `water_v2` on *_classes_v3 scenes only (parents untouched); files under data/rasters/water_v2/.
Usage: prepare_water_v2.py <scene_name_or_path> [--dry-run] [--preview out.png]
"""
import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shapely  # noqa: E402
from shapely.geometry import LineString, Polygon, box  # noqa: E402
from shapely.ops import polygonize, unary_union  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path('data/rasters/water_v2')
SEAM_BLEND_M = 240.0
GEOMETRY_CAP_M = 6.0
CORE_SURF_GRID_M = 2.0
SWASH_WIDTH_M = 18.0
EXPOSURE_FETCH_M = 9000.0
FOAM_MIN = 0.02
SHELF_M = 1800.0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def srgb_decode(x):
    return np.where(x <= .04045, x / 12.92, np.power((x + .055) / 1.055, 2.4))


def srgb(x):
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - .055)


# ---------------------------------------------------------------- meshes
def load_ttc1(path):
    b = (ROOT / path).read_bytes()
    magic, version, count, length = struct.unpack('<4sIII', b[:16])
    assert magic == b'TTC1' and version == 1
    v = np.frombuffer(b, '<f4', count * 4, 16).reshape(-1, 4).astype(np.float64)
    f = np.frombuffer(b, '<u4', length, 16 + count * 16).reshape(-1, 3).astype(np.int64)
    return v, f


def save_ttc1(name, vertices, faces, fade):
    vertices = np.asarray(vertices, np.float64); faces = np.asarray(faces, np.uint32)
    if not np.isfinite(vertices).all():
        raise ValueError('water_v2: nonfinite mesh vertex')
    fade = np.clip(np.asarray(fade, np.float64), 0, 1)
    blob = struct.pack('<4sIII', b'TTC1', 1, len(vertices), faces.size) + np.column_stack((vertices, fade)).astype('<f4').tobytes() + faces.astype('<u4').tobytes()
    h = hashlib.sha256(blob).hexdigest(); path = OUT_DIR / f'{name}_{h[:16]}.bin'
    (ROOT / OUT_DIR).mkdir(parents=True, exist_ok=True); (ROOT / path).write_bytes(blob)
    return dict(file=path.as_posix(), sha256=h, vertices=int(len(vertices)), triangles=int(len(faces)))


def save_blob(name, array):
    blob = np.asarray(array, '<f4').tobytes(); h = hashlib.sha256(blob).hexdigest(); path = OUT_DIR / f'{name}_{h[:16]}.bin'
    (ROOT / OUT_DIR).mkdir(parents=True, exist_ok=True); (ROOT / path).write_bytes(blob)
    return path.as_posix(), h


def save_png(name, rgb8, mode):
    (ROOT / OUT_DIR).mkdir(parents=True, exist_ok=True)
    tmp = ROOT / OUT_DIR / f'tmp_{name}.png'; Image.fromarray(rgb8, mode).save(tmp, optimize=True)
    h = sha(tmp); path = OUT_DIR / f'{name}_{h[:16]}.png'; tmp.replace(ROOT / path)
    return path.as_posix(), h


def barycentric_sample(vertices, faces, xy, default):
    """z of a triangle mesh at xy (covers: points on shared edges/seam resolve to either neighbour, same value)."""
    tris = shapely.polygons(vertices[faces][:, :, :2])
    tree = shapely.STRtree(tris)
    pts = shapely.points(xy)
    hit_p, hit_t = tree.query(pts, predicate='intersects')
    z = np.full(len(xy), np.nan)
    order = np.argsort(hit_p, kind='stable'); hit_p, hit_t = hit_p[order], hit_t[order]
    first = np.unique(hit_p, return_index=True)[1]
    p, t = hit_p[first], hit_t[first]
    a, b, c = (vertices[faces[t, k]] for k in range(3))
    q = xy[p]
    v0, v1, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], q - a[:, :2]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    w1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den; w2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    z[p] = a[:, 2] + w1 * (b[:, 2] - a[:, 2]) + w2 * (c[:, 2] - a[:, 2])
    return np.where(np.isnan(z), default, z), int(np.isnan(z).sum())


# ---------------------------------------------------------------- marine partition
def classify_marine(domain, lines):
    """Length-weighted side vote of every directed coastline segment (OSM: land left, water right)."""
    clipped = [l.intersection(domain) for l in lines]
    cells = [c for c in polygonize(unary_union([domain.boundary] + clipped)) if c.area > 1e-6]
    if len(cells) < 2:
        return None
    tree = shapely.STRtree(cells)
    segs = np.concatenate([np.column_stack((np.asarray(l.coords)[:-1, :2], np.asarray(l.coords)[1:, :2])) for l in lines if len(l.coords) > 1])
    a, b = segs[:, :2], segs[:, 2:]
    d = b - a; length = np.hypot(d[:, 0], d[:, 1]); keep = length > 1e-6
    a, d, length = a[keep], d[keep], length[keep]
    mid = a + d * .5; left = np.column_stack((-d[:, 1], d[:, 0])) / length[:, None]
    inside = shapely.contains_xy(domain, mid[:, 0], mid[:, 1])
    mid, left, length = mid[inside], left[inside], length[inside]
    eps = np.minimum(.25, .2 * length)[:, None]
    votes = np.zeros((len(cells), 2))
    for side, probe in ((0, mid + left * eps), (1, mid - left * eps)):
        pi, ci = tree.query(shapely.points(probe), predicate='within')
        np.add.at(votes[:, side], ci, length[pi])
    land, water = [], []
    from enrich_geography import classify_coast
    for i, cell in enumerate(cells):
        if votes[i].sum() == 0:  # no coastline on its boundary: fall back to the nearest-segment rule
            fl, fw, _ = classify_coast(cell, lines)
            (land if fl else water).append(cell)
        else:
            (land if votes[i, 0] >= votes[i, 1] else water).append(cell)
    return unary_union(land) if land else Polygon(), unary_union(water) if water else Polygon()


def coast_lines(surroundings, scene):
    from prepare_scene import local_point
    raw = json.loads((ROOT / surroundings['coastline_file']).read_text(encoding='utf-8'))
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    els = raw.get('elements') if isinstance(raw, dict) else None
    if not els:
        return []
    return [LineString([local_point(p['lat'], p['lon'], lat, lon)[:2] for p in e['geometry']])
            for e in els if e.get('tags', {}).get('natural') == 'coastline' and len(e.get('geometry', [])) > 1]


def rebuild_context_meshes(scene, sur, land_poly, water_poly):
    import prepare_surroundings as ps
    spacing = float(sur['grid_spacing_m']); latitude = sur['latitude']
    core = ps.core_boundary(ps.render_terrain(scene))
    bounds = core.bounds
    old_land_v, old_land_f = load_ttc1(sur['meshes']['land']['file'])
    level = scene['coast']['water_surface_local_m']
    out = {}
    for kind, geometry in (('land', land_poly), ('water', water_poly)):
        ring = geometry.difference(core)
        v, f = ps.triangulate_context(ring, spacing)
        if not len(v):
            out[kind] = (v, f); continue
        dist = np.maximum.reduce([bounds[0] - v[:, 0], v[:, 0] - bounds[2], bounds[1] - v[:, 1], v[:, 1] - bounds[3], np.zeros(len(v))])
        blend = np.clip(dist / 120, 0, 1); blend = blend * blend * (3 - 2 * blend)
        if kind == 'land':
            v[:, 2], missing = barycentric_sample(old_land_v[:, :3], old_land_f, v[:, :2], level)
            if missing > max(10, .002 * len(v)):
                raise ValueError(f'water_v2: {missing} new land vertices outside the stored land mesh')
        else:
            v[:, 2] = level - blend * ps.curvature(v, latitude)
        tri = v[f, :2]; ab = tri[:, 1] - tri[:, 0]; ac = tri[:, 2] - tri[:, 0]
        if abs(abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum() / 2 - ring.area) > max(.1, ring.area * 1e-6):
            raise ValueError('water_v2: context mesh area mismatch')
        out[kind] = (v, f)
    return out


def core_marine(scene):
    coast = scene['coast']
    if coast.get('water_regions'):
        return unary_union([Polygon([p[:2] for p in r['exterior']], [[p[:2] for p in hh] for hh in r['holes']]) for r in coast['water_regions']]).buffer(0)
    return unary_union([Polygon([p[:2] for p in r]) for r in coast.get('water_polygons', [])]).buffer(0)


# ---------------------------------------------------------------- imagery helpers
def raster_grid(extent, w, h):
    xs = extent['west_m'] + (np.arange(w) + .5) * (extent['east_m'] - extent['west_m']) / w
    ys = extent['north_m'] - (np.arange(h) + .5) * (extent['north_m'] - extent['south_m']) / h
    return xs, ys


def rasterize(geom, extent, w, h):
    from rasterio.features import rasterize as rr
    from rasterio.transform import from_bounds
    if geom.is_empty:
        return np.zeros((h, w), bool)
    t = from_bounds(extent['west_m'], extent['south_m'], extent['east_m'], extent['north_m'], w, h)
    return rr([(geom, 1)], out_shape=(h, w), transform=t, fill=0, all_touched=False).astype(bool)


def sample(grid, extent, xy, order=1):
    h, w = grid.shape[:2]
    c = (xy[:, 0] - extent['west_m']) / (extent['east_m'] - extent['west_m']) * w - .5
    r = (extent['north_m'] - xy[:, 1]) / (extent['north_m'] - extent['south_m']) * h - .5
    return ndimage.map_coordinates(grid, [r, c], order=order, mode='nearest')


def foam_pixels(img, water, px_m, near_ok):
    """Breaking-wave foam / reef-crest surf in the imagery: bright neutral water, connected (>= ~150 m2), and next to
    shallow water or shore (`near_ok`) so isolated boats, wakes and glint are rejected."""
    mx = img.max(-1); mn = img.min(-1)
    # Surf is a thin bright line: it must stand out of its ~50 m neighbourhood (white top-hat), which rejects bright
    # shallow sand flats that are uniformly pale.
    lum = img @ np.array([.2126, .7152, .0722])
    size = max(3, int(round(50 / px_m)) | 1)
    tophat = lum - ndimage.grey_opening(np.where(water, lum, 0), size=(size, size))
    foam = water & (mx > .5) & (mn / np.maximum(mx, 1e-3) > .6) & (tophat > .1)
    lab, n = ndimage.label(foam, structure=np.ones((3, 3)))
    if n:
        sizes = ndimage.sum(foam, lab, np.arange(1, n + 1)) * px_m * px_m
        touch = ndimage.maximum(near_ok.astype(np.uint8), lab, np.arange(1, n + 1))
        ok = (sizes >= 150) & (touch > 0)
        foam = ok[np.maximum(lab - 1, 0)] & (lab > 0)
    return foam


def exposure_field(marine, extent, cell_m=40.0, fetch_m=EXPOSURE_FETCH_M):
    """Fraction of 32 directions whose ray stays on water for fetch_m or leaves the domain (open sea)."""
    w = max(8, int(round((extent['east_m'] - extent['west_m']) / cell_m))); h = max(8, int(round((extent['north_m'] - extent['south_m']) / cell_m)))
    m = rasterize(marine, extent, w, h)
    m = ndimage.binary_opening(m) | (m & ~ndimage.binary_erosion(m))  # drop single-cell slivers but keep coasts
    shore = m & ~ndimage.binary_erosion(m, border_value=1)
    rows, cols = np.nonzero(shore | m)
    sel = shore[rows, cols] | ((rows % 3 == 0) & (cols % 3 == 0))
    rows, cols = rows[sel], cols[sel]
    steps = int(fetch_m / cell_m); exp = np.zeros(len(rows))
    for k in range(32):
        a = 2 * math.pi * (k + .5) / 32; dr, dc = -math.sin(a), math.cos(a)
        alive = np.ones(len(rows), bool); out = np.zeros(len(rows), bool)
        for s in range(1, steps + 1):
            r = np.round(rows + dr * s).astype(int); c = np.round(cols + dc * s).astype(int)
            outside = (r < 0) | (r >= h) | (c < 0) | (c >= w)
            out |= alive & outside
            inside = alive & ~outside
            alive[inside] = m[r[inside], c[inside]]
            alive &= ~outside
            if not alive.any():
                break
        exp += (alive | out)
    field = np.full((h, w), np.nan); field[rows, cols] = exp / 32
    idx = ndimage.distance_transform_edt(np.isnan(field), return_distances=False, return_indices=True)
    field = field[idx[0], idx[1]]
    return ndimage.gaussian_filter(field, 1.0), dict(west_m=extent['west_m'], east_m=extent['east_m'], south_m=extent['south_m'], north_m=extent['north_m'])


def surf_mask(img, water, extent, px_m, depth=None, exposure=None, shore_d=None, src_px=None):
    """RGBA8: R breaking intensity, G shore distance (2 m units), B reef-crest share, A 255."""
    h, w = water.shape
    if shore_d is None:  # raster edge = open water, not shore
        shore_d = ndimage.distance_transform_edt(np.pad(water, 2, constant_values=True))[2:-2, 2:-2] * px_m
    land = ~water
    near = (shore_d < 80)
    if depth is not None:
        near |= depth < 3.0
    # Mixed beach/water source pixels along the shoreline are bright too: crest foam starts > 2.5 source pixels out.
    foam = foam_pixels(img, water, px_m, near) & (shore_d > 2.5 * (src_px or px_m))
    crest = ndimage.gaussian_filter(ndimage.binary_dilation(foam, iterations=1).astype(float), .8 * 2 / max(px_m / 2, 1)) * water
    crest = np.clip(crest * 1.4, 0, 1)
    xs, ys = raster_grid(extent, w, h)
    X, Y = np.meshgrid(xs, ys)
    e = np.full((h, w), .5)
    if exposure is not None:
        e = sample(exposure[0], exposure[1], np.column_stack((X.ravel(), Y.ravel()))).reshape(h, w)
    open_sea = np.clip((e - .2) / .45, 0, 1)
    swash = np.exp(-np.maximum(shore_d - px_m * .5, 0) / SWASH_WIDTH_M) * water * open_sea ** 1.5
    if depth is None:  # no depth estimate to identify reef breaks: surf only breaks where the coast is exposed
        crest = crest * open_sea
    if depth is not None:
        # Reef-sheltered lagoon: water within 150 m of the shore stays shallow (< 2.5 m) all the way out -> waves
        # already broke on the reef crest; keep a faint lap line only.
        offshore = ndimage.grey_dilation(np.where(water, depth, 0), size=(max(3, int(150 / px_m)) | 1,) * 2)
        swash *= np.clip((offshore - 1.5) / 3.0, .15, 1)
    if not land.any():
        swash *= 0
    r = np.clip(np.maximum(crest, swash * .85), 0, 1)
    g = np.clip(shore_d / 2.0, 0, 255)
    b = crest / np.maximum(r, 1e-3) * (r > 0)
    rgba = np.stack([r * 255, g, np.clip(b, 0, 1) * 255, np.full_like(r, 255)], -1)
    return (rgba + .5).astype(np.uint8), dict(foam_pixels=int(foam.sum()), surf_pixels=int((r > FOAM_MIN).sum()), exposure_p50_at_shore=round(float(np.median(e[water & (shore_d < 3 * px_m)])) if (water & (shore_d < 3 * px_m)).any() else 0, 3))


def foam_triangles(vertices, faces, mask_r, extent):
    v = np.asarray(vertices, np.float64)
    grown = ndimage.maximum_filter(mask_r.astype(np.float64), size=3)
    val = sample(grown, extent, v[:, :2], order=0)
    sel = (val[faces] > FOAM_MIN * 255).any(1)
    return faces[sel]


def compact(vertices, faces, extra):
    used = np.unique(faces); remap = np.full(len(vertices), -1, np.int64); remap[used] = np.arange(len(used))
    return np.asarray(vertices)[used], remap[faces], np.asarray(extra)[used]


# ---------------------------------------------------------------- context seabed
def context_seabed(scene, sur, marine_full, water_v, core_res):
    import prepare_satellite_bathymetry_v1 as sdb
    ext = sur['imagery_extent_m']
    img = np.asarray(Image.open(ROOT / sur['imagery_file']).convert('RGB'), dtype=np.float64) / 255.0
    lin = srgb_decode(img); ih, iw = img.shape[:2]
    px = (ext['east_m'] - ext['west_m']) / iw
    water = rasterize(marine_full, ext, iw, ih)
    shore = ndimage.distance_transform_edt(np.pad(water, 2, constant_values=True))[2:-2, 2:-2] * px
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    mx = img.max(-1); mn = img.min(-1)
    foam = water & (mx > .55) & (mn / np.maximum(mx, 1e-3) > .62)
    glint = water & (R > .5) & ~foam
    bad = foam | glint
    ratio = np.log(1000 * np.maximum(B, 1 / 255)) / np.log(1000 * np.maximum(G, 1 / 255))
    idx = ndimage.distance_transform_edt(bad | ~water, return_distances=False, return_indices=True)
    ratio_f = ratio[idx[0], idx[1]]
    ratio_f = np.where(water, ndimage.gaussian_filter(np.where(water, ratio_f, 0), .6) / np.maximum(ndimage.gaussian_filter(water.astype(float), .6), 1e-3), ratio_f)
    clean = water & ~bad
    gdeep = np.percentile(G[clean], 3); glag = np.percentile(G[clean], 90)
    deep_px = clean & (G < gdeep + .12 * (glag - gdeep)) & (B > G)
    near_shore = clean & (shore > px * .9) & (shore < max(30, 3.2 * px))
    if deep_px.sum() < 50 or near_shore.sum() < 20:
        raise ValueError('context seabed: not enough optically deep or shoreline water pixels')
    r0 = float(np.median(ratio_f[near_shore])); rd = float(np.median(ratio_f[deep_px]))
    if rd - r0 < .05:
        raise ValueError(f'context seabed: log-ratio range too small ({r0:.3f}/{rd:.3f})')
    col = scene['satellite_bathymetry_v1']['water_column']; cal = scene['satellite_bathymetry_v1']['calibration']
    kd = np.asarray(col['attenuation_per_m']); body = np.asarray(col['body_albedo_linear'])
    deep_sat = float(cal['optically_deep_m']); deep_max = float(cal['max_depth_m'])
    # Haze / sun-glint gradients across the 20 km frame: the optically-deep reference (green level, ratio) is local
    # (2 km windows of the deep water itself), not one global value.
    win = max(5, int(2000 / px)) | 1
    gs = ndimage.gaussian_filter(G, 1.0)
    g_ref = ndimage.gaussian_filter(ndimage.minimum_filter(np.where(water, gs, 1), size=win), win / 3)
    r_ref = ndimage.gaussian_filter(ndimage.maximum_filter(np.where(water, ratio_f, 0), size=win), win / 3)
    r_ref = np.maximum(r_ref, r0 + .05)
    depth_i = sdb.SHORE_DEPTH_M + np.clip((ratio_f - r0) / (r_ref - r0), 0, 1) * (deep_sat - sdb.SHORE_DEPTH_M)
    deep_mask = water & (gs < g_ref + .18 * (glag - gdeep))
    deep_mask = ndimage.binary_opening(deep_mask, iterations=1)
    # Shelves are resolved within SHELF_M of land; beyond, the frame is open ocean (no GEBCO offline): optically deep.
    land_d = ndimage.distance_transform_edt(water) * px
    far = np.clip((land_d - SHELF_M) / 800.0, 0, 1)
    deep_mask |= water & (far >= 1)
    into = ndimage.distance_transform_edt(deep_mask) * px
    depth_i = np.where(deep_mask, np.minimum(deep_sat + sdb.DEEP_SLOPE * into, deep_max), depth_i)
    depth_i = depth_i * (1 - far) + deep_max * far
    depth_i = np.where(foam & ~deep_mask, np.minimum(depth_i, .8), depth_i)
    depth_i = np.minimum(depth_i, sdb.MIN_DEPTH_M + sdb.BEACH_SLOPE * np.maximum(shore - px * .5, 0) + .6)
    fill = ndimage.distance_transform_edt(~water, return_distances=False, return_indices=True)
    depth_fill = depth_i[fill[0], fill[1]]
    T = np.exp(-kd[None, None, :] * (sdb.SUN_PATH + 1.0) * depth_fill[..., None])
    obs = lin.copy(); obs[bad] = np.nan
    bottom = (obs - body * (1 - T)) / np.maximum(T, 1e-3)
    shallow_sand = clean & (depth_fill < 2.5) & (shore > px)
    gscale = sdb.SAND[1] / max(np.percentile(bottom[..., 1][shallow_sand], 85), 1e-3) if shallow_sand.sum() > 5 else 1.0
    gscale = float(np.clip(gscale, .5, 2.0))
    bright = np.clip(bottom[..., 1] * gscale / sdb.SAND[1], 0, 1.25); bright = np.where(np.isnan(bright), 1.0, bright)
    pal = np.where(bright[..., None] > .55, sdb.RUBBLE + (sdb.SAND - sdb.RUBBLE) * np.clip((bright[..., None] - .55) / .4, 0, 1),
                   sdb.SEAGRASS + (sdb.RUBBLE - sdb.SEAGRASS) * np.clip((bright[..., None] - .12) / .43, 0, 1))
    trust = (np.clip(1.6 - depth_fill, 0, 1) * (~bad))[..., None]
    meas = np.where(np.isnan(bottom), pal, np.clip(bottom * gscale, 0, 1))
    lum = lambda c: c @ np.array([.2126, .7152, .0722])
    meas = meas * (lum(pal) / np.maximum(lum(meas), 1e-3))[..., None]
    alb = pal * (1 - trust * .5) + meas * trust * .5
    alb = np.where(foam[..., None] & ~deep_mask[..., None], np.array([.55, .52, .46]), alb)
    alb = np.where(deep_mask[..., None], body, alb)
    alb = alb[fill[0], fill[1]]
    depth_fill = ndimage.gaussian_filter(depth_fill, .6)
    # The bottom is not resolved below ~8-18 m (Kd column): its palette guess fades to the body colour.
    alb = alb + (body - alb) * np.clip((depth_fill[..., None] - 8.0) / 10.0, 0, 1)
    # ---- seam: blend toward the core estimate within SEAM_BLEND_M of the core edge
    ce = core_res['extent']; xs, ys = raster_grid(ext, iw, ih); X, Y = np.meshgrid(xs, ys)
    dx = np.maximum(np.maximum(ce['west_m'] - X, X - ce['east_m']), 0); dy = np.maximum(np.maximum(ce['south_m'] - Y, Y - ce['north_m']), 0)
    dist = np.hypot(dx, dy); wgt = np.clip(1 - dist / SEAM_BLEND_M, 0, 1); wgt = wgt * wgt * (3 - 2 * wgt)
    inset = 6.0
    cx = np.clip(X, ce['west_m'] + inset, ce['east_m'] - inset); cy = np.clip(Y, ce['south_m'] + inset, ce['north_m'] - inset)
    cxy = np.column_stack((cx.ravel(), cy.ravel()))
    core_water = sample(core_res['water'].astype(float), ce, cxy, 0).reshape(ih, iw) > .5
    wgt = np.where(core_water, wgt, 0)
    core_depth = sample(core_res['depth'], ce, cxy).reshape(ih, iw)
    core_alb = np.stack([sample(core_res['albedo'][..., c], ce, cxy).reshape(ih, iw) for c in range(3)], -1)
    depth_fill = depth_fill * (1 - wgt) + core_depth * wgt
    alb = alb * (1 - wgt[..., None]) + core_alb * wgt[..., None]
    per_vertex = np.clip(sample(depth_fill, ext, water_v[:, :2]), sdb.MIN_DEPTH_M, deep_max).astype(np.float32)
    stats = dict(ratio_shore=round(r0, 4), ratio_optically_deep=round(rd, 4), shallow_pixels=int(near_shore.sum()), deep_pixels=int(deep_px.sum()),
                 foam_pixels=int(foam.sum()), albedo_gain=round(gscale, 4), pixel_m=round(px, 3))
    return dict(per_vertex=per_vertex, albedo=np.clip(alb, 0, 1), depth=depth_fill, extent=ext, kd=kd, body=body, stats=stats, img=img, water=water, px=px)


# ---------------------------------------------------------------- main entry
def apply(scene, stem, preview=None, dry_run=False):
    sur = scene.get('surroundings')
    if (scene.get('coast') or {}).get('status') != 'resolved' or not (scene.get('water_surfaces') or {}).get('vertices'):
        scene.pop('water_v2', None)
        return dict(scene=stem, skipped='no resolved coastal water')
    out = dict(schema_version=1, display_only=True, status='estimated_unmeasured')
    summary = dict(scene=stem)
    level = scene['coast']['water_surface_local_m']
    t = scene['terrain']
    core_ext = dict(west_m=t['west_m'], east_m=t['east_m'], south_m=t['south_m'], north_m=t['north_m'])
    sdb_res = None
    if scene.get('satellite_bathymetry_v1') and not (scene.get('terrain_bathymetry') or {}).get('vertex_overrides'):
        import prepare_satellite_bathymetry_v1 as sdb
        sdb_res = sdb.estimate(scene)
    marine_full = None; ctx_water_v = ctx_water_f = None; ctx = None
    if sur and not sur.get('meshes', {}).get('water_native', {}).get('file', '').endswith('.none'):
        dom = sur['imagery_extent_m']
        old_water_area = sur['audit']['geometry']['water']['area_m2']
        lines = coast_lines(sur, scene)
        ctx = dict(source_land_sha256=sur['meshes']['land']['sha256'], source_water_sha256=sur['meshes']['water']['sha256'],
                   source_seabed_sha256=sur['meshes']['seabed']['sha256'], previous_marine_ring_area_m2=round(old_water_area, 1), reclassified=False)
        lv, lf = load_ttc1(sur['meshes']['land']['file'])
        allv = np.vstack([lv[:, :2]] + [load_ttc1(sur['meshes'][k]['file'])[0][:, :2] for k in ('water', 'seabed') if sur['meshes'][k]['vertices']])
        domain = box(allv[:, 0].min(), allv[:, 1].min(), allv[:, 0].max(), allv[:, 1].max())
        part = classify_marine(domain, lines) if lines else None
        import prepare_surroundings as ps
        core = ps.core_boundary(ps.render_terrain(scene))
        if part is not None:
            land_poly, water_poly = part
            new_area = water_poly.difference(core).area
            ctx['marine_ring_area_m2'] = round(new_area, 1)
            if abs(new_area - old_water_area) > max(2e4, .005 * domain.area):
                meshes = rebuild_context_meshes(scene, sur, land_poly, water_poly)
                ctx['reclassified'] = True
                if not dry_run:
                    ctx['meshes'] = dict(land=save_ttc1(f'{stem}_ctx_land', meshes['land'][0], meshes['land'][1], np.zeros(len(meshes['land'][0]))),
                                         water=save_ttc1(f'{stem}_ctx_water', meshes['water'][0], meshes['water'][1], np.zeros(len(meshes['water'][0]))))
                ctx_water_v, ctx_water_f = meshes['water']
            marine_full = water_poly
        if ctx_water_v is None:
            wv, wf = load_ttc1(sur['meshes']['water']['file']); ctx_water_v, ctx_water_f = wv[:, :3], wf
        if marine_full is None:  # WorldCover fallback partitions: marine = stored ring water + core water
            ring = shapely.union_all(shapely.polygons(ctx_water_v[ctx_water_f][:, :, :2])) if len(ctx_water_f) else Polygon()
            core_water = core_marine(scene)
            marine_full = unary_union([ring.buffer(.01), core_water])
        summary.update(reclassified=ctx['reclassified'], marine_ring_km2=round(ctx.get('marine_ring_area_m2', old_water_area) / 1e6, 2), previous_marine_ring_km2=round(old_water_area / 1e6, 2))
        # ---- context seabed (satellite estimate) where the core uses one and the context has no measured seabed
        if sdb_res is not None and sur['meshes']['seabed']['vertices'] == 0 and len(ctx_water_f):
            try:
                cs = context_seabed(scene, sur, marine_full, ctx_water_v, sdb_res)
            except ValueError as error:
                cs = None; summary['context_seabed_skipped'] = str(error)
            if cs is not None:
                d = cs['per_vertex'].astype(np.float64)
                sv = ctx_water_v.copy(); sv[:, 2] = ctx_water_v[:, 2] - np.minimum(d, GEOMETRY_CAP_M)
                summary['context_seabed'] = dict(depth_range_m=[round(float(d.min()), 2), round(float(d.max()), 2)], **cs['stats'])
                if not dry_run:
                    dfile, dhash = save_blob(f'{stem}_ctx_seabed_depth', cs['per_vertex'])
                    afile, ahash = save_png(f'{stem}_ctx_seabed_albedo', (srgb(cs['albedo']) * 255 + .5).astype(np.uint8), 'RGB')
                    ctx['seabed'] = dict(mesh=save_ttc1(f'{stem}_ctx_seabed', sv, ctx_water_f, np.zeros(len(sv))), depth_file=dfile, depth_sha256=dhash,
                                         depth_encoding='float32 little-endian metres below water level, one per seabed vertex',
                                         albedo_file=afile, albedo_sha256=ahash, albedo_width=int(cs['albedo'].shape[1]), albedo_height=int(cs['albedo'].shape[0]),
                                         extent_m=cs['extent'], water_level_local_m=level,
                                         water_column=dict(attenuation_per_m=[round(float(x), 5) for x in cs['kd']], sun_path=scene['satellite_bathymetry_v1']['water_column']['sun_path'],
                                                           body_albedo_linear=[round(float(x), 5) for x in cs['body']]),
                                         calibration=dict(seam_blend_m=SEAM_BLEND_M, geometry_cap_m=GEOMETRY_CAP_M, **cs['stats']))
        else:
            cs = None
        out['context'] = ctx
    else:
        cs = None
    # ---- surf foam
    exposure = exposure_field(marine_full, sur['imagery_extent_m']) if marine_full is not None else None
    surf = dict(band_wavelength_m=14.0, band_period_s=9.0, model='imagery reef-crest/surf pixels + exposure-scaled shoreline swash; shoreward bands, deterministic in simulation time')
    # core: 2 m grid over the core terrain extent from the core imagery
    gw = int(math.ceil((core_ext['east_m'] - core_ext['west_m']) / CORE_SURF_GRID_M)); gh = int(math.ceil((core_ext['north_m'] - core_ext['south_m']) / CORE_SURF_GRID_M))
    core_ext = dict(west_m=core_ext['west_m'], east_m=core_ext['west_m'] + gw * CORE_SURF_GRID_M, south_m=core_ext['north_m'] - gh * CORE_SURF_GRID_M, north_m=core_ext['north_m'])
    from imagery_deghost_v1 import core_imagery_path   # de-ghosted core when bound (boats are not surf)
    cim = np.asarray(Image.open(ROOT / core_imagery_path(scene)).convert('RGB'), dtype=np.float64) / 255.0
    ie = t['imagery_extent_m']; xs, ys = raster_grid(core_ext, gw, gh); X, Y = np.meshgrid(xs, ys)
    ci = np.stack([sample(cim[..., c], ie, np.column_stack((X.ravel(), Y.ravel()))).reshape(gh, gw) for c in range(3)], -1)
    cwater = rasterize(core_marine(scene), core_ext, gw, gh)
    cdepth = None
    if sdb_res is not None:
        cdepth = sample(sdb_res['depth'], sdb_res['extent'], np.column_stack((X.ravel(), Y.ravel()))).reshape(gh, gw)
    # Shoreline distance ignores the core rectangle edge: pad the core water with the context partition.
    sd = None
    if marine_full is not None:
        pad = 300.0; o = int(pad / CORE_SURF_GRID_M)
        pe = dict(west_m=core_ext['west_m'] - o * CORE_SURF_GRID_M, east_m=core_ext['west_m'] + (gw + o) * CORE_SURF_GRID_M,
                  south_m=core_ext['north_m'] - (gh + o) * CORE_SURF_GRID_M, north_m=core_ext['north_m'] + o * CORE_SURF_GRID_M)
        big = rasterize(marine_full, pe, gw + 2 * o, gh + 2 * o); big[o:o + gh, o:o + gw] |= cwater
        sd = ndimage.distance_transform_edt(np.pad(big, 2, constant_values=True))[2:-2, 2:-2][o:o + gh, o:o + gw] * CORE_SURF_GRID_M
    core_mask, core_stats = surf_mask(ci, cwater, core_ext, CORE_SURF_GRID_M, cdepth, exposure, sd, (ie['east_m'] - ie['west_m']) / cim.shape[1])
    surf_core = dict(extent_m=core_ext, width=gw, height=gh, **core_stats)
    ws = scene['water_surfaces']; wv = np.asarray(ws['vertices'], np.float64); wf = np.asarray(ws['triangles'], np.int64).reshape(-1, 3)
    fade = np.asarray(ws['shore_fade'], np.float64)
    sel = foam_triangles(wv, wf, core_mask[..., 0], core_ext)
    summary['surf_core'] = dict(triangles=int(len(sel)), **core_stats)
    if len(sel) and not dry_run:
        v, f, fd = compact(wv, sel, fade)
        surf_core['mesh'] = save_ttc1(f'{stem}_surf_core', v, f, fd)
        surf_core['mask_file'], surf_core['mask_sha256'] = save_png(f'{stem}_surf_core_mask', core_mask, 'RGBA')
        surf['core'] = surf_core
    if cs is not None or (ctx is not None and ctx_water_f is not None and len(ctx_water_f)):
        ext = sur['imagery_extent_m']
        if cs is None:
            img = np.asarray(Image.open(ROOT / sur['imagery_file']).convert('RGB'), dtype=np.float64) / 255.0
            ih, iw = img.shape[:2]; cwm = rasterize(marine_full, ext, iw, ih); px = (ext['east_m'] - ext['west_m']) / iw; cd = None
        else:
            img, cwm, px, cd = cs['img'], cs['water'], cs['px'], cs['depth']
        ctx_mask, ctx_stats = surf_mask(img, cwm, ext, px, cd, exposure)
        sel = foam_triangles(ctx_water_v, ctx_water_f, ctx_mask[..., 0], ext)
        summary['surf_context'] = dict(triangles=int(len(sel)), **ctx_stats)
        if len(sel) and not dry_run:
            v, f, fd = compact(ctx_water_v, sel, np.zeros(len(ctx_water_v)))
            sc = dict(extent_m=ext, width=int(ctx_mask.shape[1]), height=int(ctx_mask.shape[0]), mesh=save_ttc1(f'{stem}_surf_ctx', v, f, fd), **ctx_stats)
            sc['mask_file'], sc['mask_sha256'] = save_png(f'{stem}_surf_ctx_mask', ctx_mask, 'RGBA')
            surf['context'] = sc
    if preview:
        tiles = [Image.fromarray(core_mask[..., :3]).resize((512, 512))]
        if 'ctx_mask' in locals():
            tiles.append(Image.fromarray(ctx_mask[..., :3]).resize((512, 512)))
        if cs is not None:
            dz = np.clip(np.log1p(cs['depth']) / np.log1p(30), 0, 1)
            tiles.append(Image.fromarray((np.stack([1 - dz, 1 - dz * .6, np.ones_like(dz)], -1) * 255 * cs['water'][..., None]).astype(np.uint8)).resize((512, 512)))
            tiles.append(Image.fromarray((srgb(cs['albedo']) * 255).astype(np.uint8)).resize((512, 512)))
        sheet = Image.new('RGB', (512 * len(tiles), 512))
        for i, im in enumerate(tiles):
            sheet.paste(im, (512 * i, 0))
        sheet.save(preview)
    if dry_run:
        return dict(dry_run=True, **summary)
    if 'core' in surf or 'context' in surf:
        out['surf'] = surf
    out['limitations'] = ['Context depth/albedo: unmeasured Stumpf estimate on ~10 m imagery, blended to the core estimate at the seam.',
                          'Surf: optical foam overlay from imagery surf pixels and an exposure prior; no wave transformation, setup or breaking forces.',
                          'Marine partition: OSM directed coastline; inland lakes in the context ring remain on the imagery-draped DEM surface.']
    scene['water_v2'] = out
    return summary


def main():
    p = argparse.ArgumentParser(); p.add_argument('scene'); p.add_argument('--dry-run', action='store_true'); p.add_argument('--preview', type=Path); a = p.parse_args()
    path = Path(a.scene)
    if not path.exists():
        path = ROOT / 'data/scenes' / (a.scene + '.json')
    if not path.stem.endswith('_classes_v3'):
        raise SystemExit('refusing: only derived *_classes_v3 scenes are written')
    scene = json.loads(path.read_text(encoding='utf-8'))
    summary = apply(scene, path.stem, a.preview, a.dry_run)
    if not a.dry_run:
        path.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    sys.exit(main())
