"""Prepare surface classes v3 (+ land use) for a prepared scene. CPU only.

Writes a DERIVED scene data/scenes/<stem>_classes_v3.json identical to the
parent except ground_materials.surface_classes_v3, plus hash-named PNGs in
data/rasters/surface_classes_v3/. The parent scene and all existing rasters are
only read. See tools/surface_classes.py for the raster convention.

  python tools/prepare_surface_classes.py data/scenes/ecology_alki.json
  python tools/prepare_surface_classes.py --benchmark   (all benchmark scenes, report + contact sheet)
"""
import argparse
import collections
import datetime as dt
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_classes as sc  # noqa: E402
import guided_upsample_v1 as gu  # noqa: E402
import sentinel_bands_v1 as sb  # noqa: E402
from ground_imagery_transients import transient_mask, SHADOW, VEHICLE, GLINT  # noqa: E402  (read-only reuse)

ROOT = Path(__file__).resolve().parents[1]
RASTER_DIR = ROOT / 'data/rasters/surface_classes_v3'
LANDUSE_DIR = ROOT / 'data/landuse'
BENCHMARK = ['ecology_alki', 'ecology_denver', 'ecology_nairobi', 'demo_corcovado', 'demo_melakwa', 'demo_konza',
             'demo_sossusvlei', 'ecology_longyearbyen', 'pnoa_teide']
FARM_BENCHMARK = ['farm_iowa_rural', 'farm_paddy_banaue']
TINT_NEAR_M, TINT_FAR_M = 60, 450


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def write_png(array, kind):
    RASTER_DIR.mkdir(parents=True, exist_ok=True)
    mode = 'RGBA' if array.ndim == 3 and array.shape[2] == 4 else ('RGB' if array.ndim == 3 else 'L')
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array), mode).save(buf, format='PNG', optimize=False, compress_level=6)
    data = buf.getvalue()
    digest = sha256_bytes(data)
    path = RASTER_DIR / ('%s_%s.png' % (kind, digest[:16]))
    if path.exists() and path.read_bytes() != data:
        raise ValueError('hash-named raster collision: %s' % path)
    if not path.exists():
        path.write_bytes(data)
    if len(data) > 64 * 1024 ** 2:
        raise ValueError('raster exceeds 64 MB: %s' % path)
    return {'file': rel(path), 'sha256': digest, 'width': int(array.shape[1]), 'height': int(array.shape[0])}


# ------------------------------------------------------------- geometry
def _polys():
    import shapely
    from shapely.geometry import Polygon
    return shapely, Polygon


def rasterize_shapes(shapes, grid, fill=0, dtype=np.uint8):
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    e = grid['extent_m']
    shapes = [(g, v) for g, v in shapes if g is not None and not g.is_empty]
    if not shapes:
        return np.full((grid['height'], grid['width']), fill, dtype)
    tr = from_bounds(e['west_m'], e['south_m'], e['east_m'], e['north_m'], grid['width'], grid['height'])
    return rasterize(shapes, out_shape=(grid['height'], grid['width']), transform=tr, fill=fill, dtype=dtype)


def _poly(points):
    _, Polygon = _polys()
    try:
        p = Polygon([q[:2] for q in points])
        if not p.is_valid:
            p = p.buffer(0)
        return p if not p.is_empty else None
    except Exception:
        return None


def mesh_polygons(mesh):
    shapely, _ = _polys()
    if not mesh or not mesh.get('vertices') or not mesh.get('triangles'):
        return []
    v = np.asarray(mesh['vertices'], dtype=float)[:, :2]
    f = np.asarray(mesh['triangles'], dtype=int).reshape(-1, 3)
    tris = shapely.polygons(v[f])
    return [t for t in tris if t.is_valid and t.area > 1e-4]


def osm_layers(scene, grid):
    """Rasterize OSM-derived exclusions, hard classes, soft families and land use."""
    shapely, Polygon = _polys()
    from shapely.geometry import LineString
    t0 = time.time()
    used = collections.Counter()
    buildings = [_poly(b['footprint']) for b in scene.get('buildings', [])]
    buildings = [b for b in buildings if b is not None]
    water = []
    inland = []
    builtup = []
    sea = []
    for ring in scene.get('coast', {}).get('water_polygons', []):
        p = _poly(ring)
        if p is not None:
            water.append(p)
            sea.append((p, 1))
    for item in scene.get('landcover', []):
        t_ = item.get('tags', {})
        if t_.get('natural') == 'bay' or t_.get('water') == 'lagoon' or t_.get('place') == 'sea':
            p = _poly(item.get('footprint', []))
            if p is not None:
                sea.append((p, 1))
    for body in scene.get('inland_water', {}).get('bodies', []):
        for r in body.get('regions', []):
            try:
                p = Polygon(r['exterior'], r.get('holes', []))
                water.append(p if p.is_valid else p.buffer(0))
                inland.append(water[-1])
            except Exception:
                pass
    hard, soft, landuse, fields, specials = [], [], [], [], collections.defaultdict(list)
    categorised = []
    crop_tags = collections.Counter()
    field_n = 0
    for item in scene.get('landcover', []):
        tags = item.get('tags', {})
        p = _poly(item.get('footprint', []))
        if p is None:
            continue
        h, s, lu, special = sc.landcover_rule(tags)
        if tags.get('landuse') in ('residential', 'commercial', 'industrial', 'retail', 'construction', 'railway') or \
                tags.get('amenity') == 'parking':
            builtup.append((p, 1))
        if h == 'EXCLUDE':
            water.append(p)
            if tags.get('natural') != 'bay' and tags.get('water') not in ('lagoon',):
                inland.append(p)
            used['osm_water_polygons'] += 1
            continue
        if h:
            hard.append((p, sc.C[h] + 1, p.area))
            used['osm_hard_polygons'] += 1
        if s:
            soft.append((p, s, p.area))
            used['osm_family_polygons'] += 1
        if lu:
            landuse.append((p, lu, special))
            field_n += 1
            fields.append((p, field_n))
            used['osm_landuse_polygons'] += 1
            if tags.get('crop'):
                crop_tags[str(tags['crop']).lower()] += 1
        if special:
            specials[special].append(p)
        if h or s or lu:
            categorised.append((p, h, s, lu, special))
    # roads: centrelines buffered by width; surface tags pick the class
    road_shapes, untagged_shapes = [], []
    for road in scene.get('roads', []):
        pts = [q[:2] for q in road.get('points', [])]
        if len(pts) < 2:
            continue
        try:
            g = LineString(pts).buffer(max(float(road.get('width_m') or 4), 1.0) / 2)
        except Exception:
            continue
        road_shapes.append((g, sc.C[sc.road_class(road.get('tags'))] + 1))
        if not (road.get('tags') or {}).get('surface') and sc.road_class(road.get('tags')) == 'asphalt':
            untagged_shapes.append((g.buffer(1.0), len(untagged_shapes) + 1))
    rs = scene.get('road_surfaces', {})
    asphalt_mesh = mesh_polygons(rs.get('asphalt'))
    sidewalk_mesh = mesh_polygons(rs.get('sidewalk'))
    used['road_centrelines'] = len(road_shapes)
    road_mask_shapes = [(g, 1) for g, _ in road_shapes] + [(t, 1) for t in mesh_polygons(scene.get('road_surfaces', {}).get('asphalt'))]
    used['road_mesh_triangles'] = len(asphalt_mesh)
    used['sidewalk_mesh_triangles'] = len(sidewalk_mesh)
    used['buildings'] = len(buildings)
    # hard classes: large polygons first so small ones overwrite; roads on top
    hard.sort(key=lambda x: -x[2])
    shapes = [(p, v) for p, v, _ in hard]
    shapes += [(t, sc.C['concrete'] + 1) for t in sidewalk_mesh]
    shapes += [(t, sc.C['asphalt'] + 1) for t in asphalt_mesh]
    # explicit non-asphalt road surfaces override the generic asphalt mesh
    shapes += [(g, v) for g, v in road_shapes if (v != sc.C['asphalt'] + 1) or not asphalt_mesh]
    osm_class = rasterize_shapes(shapes, grid)
    soft.sort(key=lambda x: -x[2])
    osm_family = rasterize_shapes([(p, v) for p, v, _ in soft], grid)
    bld_px = rasterize_shapes([(b.buffer(0.5), 1) for b in buildings], grid) > 0
    heights = [float(b.get('height_m') or 6.0) for b in scene.get('buildings', []) if _poly(b['footprint']) is not None]
    bld_tint = rasterize_shapes([(b.buffer(min(12.0, 2.0 + 0.6 * hh)), 1) for b, hh in zip(buildings, heights)], grid) > 0
    water_px = rasterize_shapes([(w.buffer(0.5), 1) for w in water], grid) > 0
    inland_px = rasterize_shapes([(w, 1) for w in inland], grid) > 0 if inland else np.zeros(water_px.shape, bool)
    builtup_px = rasterize_shapes(builtup, grid) > 0 if builtup else np.zeros(water_px.shape, bool)
    water_tint = rasterize_shapes([(w.buffer(1.5), 1) for w in water], grid) > 0
    field_index = rasterize_shapes(fields, grid, dtype=np.int32) if fields else None
    untagged = rasterize_shapes(untagged_shapes, grid, dtype=np.int32) if untagged_shapes else None
    return {'osm_class': osm_class, 'osm_family': osm_family, 'buildings': bld_px, 'buildings_tint': bld_tint,
            'water': water_px, 'water_tint': water_tint, 'landuse_polys': landuse, 'field_index': field_index,
            'categorised': categorised, 'inland_water': inland_px, 'builtup': builtup_px,
            'sea': rasterize_shapes(sea, grid) > 0 if sea else np.zeros(water_px.shape, bool),
            'specials': specials, 'crop_tags': crop_tags, 'used': dict(used), 'seconds': time.time() - t0,
            'untagged_roads': untagged,
            'road_mask': rasterize_shapes(road_mask_shapes, grid) > 0 if road_mask_shapes else np.zeros((grid['height'], grid['width']), bool)}


# --------------------------------------------------------------- inputs
def load_imagery(scene, grid):
    from imagery_deghost_v1 import core_imagery_path   # de-ghosted core when bound (tools/imagery_deghost_v1.py)
    t = scene['terrain']
    f = core_imagery_path(scene)
    if not f or not (ROOT / f).exists():
        return None, None
    img = Image.open(ROOT / f).convert('RGB')
    W, H = img.size
    ext = t.get('imagery_extent_m') or {k: t[k] for k in ('west_m', 'east_m', 'south_m', 'north_m')}
    res = min((ext['east_m'] - ext['west_m']) / W, (ext['north_m'] - ext['south_m']) / H)
    fct = int(min(grid['spacing_m']) / res)
    if fct >= 2:  # fast box reduce in PIL; track cropped extent
        w2, h2 = W // fct, H // fct
        img = img.crop((0, 0, w2 * fct, h2 * fct)).reduce(fct)
        ext = dict(ext)
        ext['east_m'] = ext['west_m'] + w2 * fct * (ext['east_m'] - ext['west_m']) / W
        ext['south_m'] = ext['north_m'] - h2 * fct * (ext['north_m'] - ext['south_m']) / H
    rgb = sc.resample_to_grid(np.asarray(img), ext, grid, order=1, reduce=False)
    return np.clip(rgb, 0, 255), {'file': f, 'native_resolution_m': round(res, 3), 'size': [W, H],
                                  'provider': (t.get('imagery_source') or {}).get('provider')}


SCL_CLEAR_GROUND = (4, 5, 6)  # Sentinel-2 SCL vegetation / not-vegetated / water: the L2A cloud mask says clear


def load_scl(source, extent, grid):
    """Sentinel-2 SCL labels recorded with a global-baseline composite (nearest, 0 = none). Bright pixels that SCL
    calls clear ground are salt/clay pans, playas, pale sand or limestone, not cloud."""
    sclmeta = (source or {}).get('scene_classification') or {}
    f = sclmeta.get('file')
    if not f or not extent or not (ROOT / f).exists():
        return None, None
    arr = np.asarray(Image.open(ROOT / f))
    if arr.ndim != 2:
        return None, None
    return sc.sample_categorical(arr, extent, grid), {'file': f, 'native_resolution_m': sclmeta.get('native_resolution_m')}


def load_nir(scene, grid):
    ve = scene.get('vegetation_evidence') or {}
    if ve.get('status') != 'ready' or not ve.get('file') or not (ROOT / ve['file']).exists():
        return None, None
    payload = (ROOT / ve['file']).read_bytes()
    if ve.get('sha256') and sha256_bytes(payload) != ve['sha256']:
        return None, {'error': 'vegetation evidence hash mismatch'}
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        red, nir, valid = z['red'], z['nir'], z['valid']
    ext = ve.get('extent_m') or scene['terrain']['imagery_extent_m']
    r = sc.resample_to_grid(red, ext, grid)
    n = sc.resample_to_grid(nir, ext, grid)
    v = sc.resample_to_grid(valid.astype(np.float32), ext, grid) > 0.99
    return (r, n, v), {'file': ve['file'], 'size': [int(red.shape[1]), int(red.shape[0])]}


def load_worldcover(scene, grid):
    lc = scene.get('landcover_raster') or {}
    if not lc.get('file') or not (ROOT / lc['file']).exists():
        return None, None, None
    classes = np.asarray(Image.open(ROOT / lc['file']))
    vals, counts = np.unique(classes[classes > 0], return_counts=True)
    hist = {int(v): float(c) / max(int(counts.sum()), 1) for v, c in zip(vals, counts)}
    ext = {k: lc[k] for k in ('west_m', 'east_m', 'south_m', 'north_m')}
    return sc.sample_categorical(classes, ext, grid), hist, {'file': lc['file']}


def load_koppen(scene):
    eco = scene.get('ecology') or {}
    if not eco.get('file') or not (ROOT / eco['file']).exists():
        return None, None
    try:
        from ecology import ClimateSampler
        code, how = ClimateSampler(eco).at(scene['origin']['longitude'], scene['origin']['latitude'])
        return (int(code) or None), {'file': eco['file'], 'sampling': how}
    except Exception as error:  # pragma: no cover - recorded, never fatal
        return None, {'error': type(error).__name__ + ': ' + str(error)[:120]}


def local_to_lonlat(scene, east, north):
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']
    phi = math.radians(lat0)
    den = 1 - 6.69437999014e-3 * math.sin(phi) ** 2
    meridian = 6378137 * (1 - 6.69437999014e-3) / den ** 1.5
    prime = 6378137 / math.sqrt(den)
    return lon0 + east / (prime * math.cos(phi)) * 180 / math.pi, lat0 + north / meridian * 180 / math.pi


def load_canopy(scene, grid):
    ce = scene.get('canopy_evidence') or {}
    if ce.get('status') != 'ready' or not ce.get('tiles'):
        return None, None
    east, north = sc.pixel_centres(grid)
    lon, lat = local_to_lonlat(scene, east, north)
    R = 6378137.0
    mx = R * np.radians(lon)
    my = R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    out = np.full((grid['height'], grid['width']), np.nan, np.float32)
    used = []
    for tile in ce['tiles']:
        p = ROOT / tile['file']
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as z:
            h, v = z['height_m'], z['valid']
        a, b, c, d, e, f = tile['transform']
        col = np.floor((mx - c) / a).astype(int)
        row = np.floor((my - f) / e).astype(int)
        okc = (col >= 0) & (col < h.shape[1])
        okr = (row >= 0) & (row < h.shape[0])
        rr, cc = np.clip(row, 0, h.shape[0] - 1), np.clip(col, 0, h.shape[1] - 1)
        vals = h[rr[:, None], cc[None, :]].astype(np.float32)
        good = okr[:, None] & okc[None, :] & v[rr[:, None], cc[None, :]] & np.isnan(out)
        out[good] = vals[good]
        used.append(tile['file'])
    if not used:
        return None, None
    return out, {'tiles': used, 'resolution_m': ce['tiles'][0].get('approximate_ground_spacing_m')}


def load_priors(scene, grid):
    g = scene['ground_materials']
    ext = g['extent_m']
    pri, used = {}, {}

    def png(path):
        return np.asarray(Image.open(ROOT / path).convert('RGBA'), dtype=np.float32) / 255.0
    if g.get('mask_file') and (ROOT / g['mask_file']).exists():
        m = sc.resample_to_grid(png(g['mask_file']), ext, grid)
        pri['grass'], pri['soil'], pri['sand'] = m[..., 0], m[..., 1], m[..., 2]
        pri['gravel'] = np.maximum(0, m[..., 3] - m[..., :3].sum(-1)) if g.get('schema_version', 1) >= 2 else None
        used['ground_mask'] = g['mask_file']
    ns = g.get('natural_surfaces') or {}
    if ns.get('mask_file') and (ROOT / ns['mask_file']).exists():
        m = sc.resample_to_grid(png(ns['mask_file']), ns.get('extent_m', ext), grid)
        pri['rock'], pri['snow'] = m[..., 0], m[..., 1]
        used['natural_surfaces'] = ns['mask_file']
    ff = g.get('forest_floor') or {}
    if ff.get('file') and (ROOT / ff['file']).exists():
        m = sc.resample_to_grid(png(ff['file']), ff.get('extent_m', ext), grid)
        # R = woodland support multiplied by resolved soil weight in the renderer
        soil = pri.get('soil')
        pri['forest'] = m[..., 0] * (soil if soil is not None else 1.0)
        used['forest_floor'] = ff['file']
    up = g.get('urban_paving') or {}
    if up.get('mask_file') and (ROOT / up['mask_file']).exists():
        m = sc.resample_to_grid(png(up['mask_file']), up.get('extent_m', ext), grid)
        pri['concrete'], pri['asphalt'] = m[..., 0], m[..., 1]
        used['urban_paving'] = up['mask_file']
    return {k: v for k, v in pri.items() if v is not None}, used


def scene_month(scene):
    """Scene date month: the scene's own date (explicit scene_utc first), never a preparation/fetch timestamp; else June."""
    PREP = ('prepar', 'fetch', 'generat', 'created', 'updated', 'download', 'acquisition', 'build')
    candidates = []
    for k, v in scene.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, str) and kk.lower() == 'scene_utc':
                    candidates.insert(0, (k + '.' + kk, vv))  # explicit scene date (e.g. location_imagery_v1.scene_utc)
    for k, v in scene.items():
        if any(w in k.lower() for w in PREP):
            continue
        if isinstance(v, str) and ('utc' in k.lower() or k.lower() in ('date', 'datetime')):
            candidates.append((k, v))
        elif isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, str) and kk.lower() in ('utc', 'date', 'requested_utc', 'prediction_utc'):
                    candidates.append((k + '.' + kk, vv))
    for key, value in candidates:
        try:
            d = dt.datetime.fromisoformat(value.replace('Z', '+00:00')[:25])
            return d.month, key
        except Exception:
            continue
    return 6, 'default_june'


def load_cdl(scene, grid):
    """Optional USDA CDL crop raster prepared by tools/fetch_landuse_cdl.py."""
    spec_path = LANDUSE_DIR / ('cdl_%s.json' % scene['name'])
    if not spec_path.exists():
        return None, None
    spec = json.loads(spec_path.read_text())
    arr = np.asarray(Image.open(ROOT / spec['file']))
    if sha256_bytes((ROOT / spec['file']).read_bytes()) != spec['sha256']:
        return None, {'error': 'CDL hash mismatch'}
    return sc.sample_categorical(arr, spec['extent_m'], grid), spec


CDL_PASTURE = {37, 58, 59, 60, 62, 176, 181}
CDL_NONCROP = {0, 63, 64, 65, 81, 82, 83, 87, 88, 92, 111, 112, 121, 122, 123, 124, 131, 141, 142, 143, 152, 190, 195}


# ---------------------------------------------------------------- core
def clipped_specks(rgb, spx, extensive_m2=2500.0):
    """Saturated pixels to drop from tint evidence: compact specks (roofs, glints, cars). Extensive saturated regions
    (salt/clay pans, playas, bright sand) are the surface itself: their near-white colour is the best evidence there,
    and dropping them would fill a white pan from its darker surroundings."""
    clipped = rgb.max(-1) >= 250
    if not clipped.any():
        return clipped
    lab, n = ndimage.label(clipped)
    areas = ndimage.sum(clipped, lab, np.arange(1, n + 1)) * spx * spx
    big = np.zeros(n + 1, bool)
    big[1:] = areas >= extensive_m2
    return clipped & ~big[lab]


CLOUD = 16  # extra transient bit: bright white without snow support


def classify_and_clean(F, biome, snow_context, rgb, nir_pack, spx, fill_radius_m, keep, untagged_ids, native_res):
    """Classify, flag transients (shadow/vehicle/glint/cloud), fill them from
    neighbours or prior-only labels, despeckle, re-apply mapped hard classes,
    and resolve untagged roads to concrete/asphalt from imagery brightness."""
    limits = []
    labels = sc.classify_pixels(F, biome['id'], snow_context)
    Fp = {k: v for k, v in F.items() if k in ('excluded', 'wc', 'osm_family', 'osm_class', 'priors', 'slope', 'canopy',
                                             'landuse', 'elev', 'treeline_m', 'latitude', 'fine_imagery')}
    prior_labels = sc.classify_pixels(Fp, biome['id'], snow_context)
    H, W = labels.shape
    flags = np.zeros((H, W), np.uint8)
    if rgb is not None:
        vehicle_px = 0 if native_res > 1.5 else int(round(21.6 / (spx * spx)))
        nr = nv = None
        if nir_pack is not None:
            nr, nv = nir_pack[1], nir_pack[2]
        flags = transient_mask(np.rint(rgb).astype(np.uint8), nr, nv, vehicle_max_area_px=vehicle_px)
        # Skylit shadows are blue-dominant; dark green canopy (G > B) is vegetation.
        flags[rgb[..., 1] > rgb[..., 2] * 1.05] &= ~np.uint8(SHADOW)
        # Glint is a compact specular blob; extensive bright regions are surface.
        glint = (flags & GLINT) > 0
        if glint.any():
            lab_g, n_g = ndimage.label(glint)
            areas = ndimage.sum(glint, lab_g, np.arange(1, n_g + 1)) * spx * spx
            big = np.zeros(n_g + 1, bool)
            big[1:] = areas > 50.0
            flags[big[lab_g]] &= ~np.uint8(GLINT)
            if big.any() and big[lab_g].mean() > 0.01:
                limits.append('%.0f%% of pixels are extensive near-saturated imagery (kept as surface; hue/luminance clipped)'
                              % (100 * float(big[lab_g].mean())))
        flags[labels == sc.C['snow_ice']] &= ~np.uint8(GLINT)
        # Bright white with snow colour but no snow support = cloud / haze suspect.
        fam = F['wc'] if F.get('wc') is not None else np.zeros((H, W), np.uint8)
        white = (F['Y'] > 0.40) & (F['sat'] < 0.18)
        cloud = white & ~sc.snow_support(F, fam, (F.get('priors') or {}).get('snow')) & \
            ~np.isin(labels, (sc.C['concrete'], sc.C['sand'])) & (fam != sc.WC_BUILT)
        if snow_context or native_res > 2.0:
            cloud &= sc.snow_colour_mask(F['Y'], F['sat'], F['warm']) | (F['Y'] > 0.6)
        else:
            cloud[:] = False
        scl = F.get('scl')
        if scl is not None and cloud.any():
            # The composite kept only pixels the L2A scene classification called clear: bright surface, not cloud.
            scl_clear = cloud & np.isin(scl, SCL_CLEAR_GROUND)
            if scl_clear.any():
                cloud &= ~scl_clear
                limits.append('%.1f%% of pixels are bright white but Sentinel-2 SCL says clear ground (pan/playa/pale '
                              'surface): kept as surface, not cloud' % (100 * float(scl_clear.mean())))
        if cloud.any() and native_res > 2.0:
            # Composite cloud/snow patches have a mixed-pixel halo (bluish, hazy) one or two source pixels wide that
            # passes the white test: treat it as part of the patch, or it becomes blue 'wetland' rims in the tint.
            halo = ndimage.binary_dilation(cloud, iterations=max(1, int(round(1.5 * native_res / spx))))
            cloud |= halo & ~keep & ~F['excluded']
        if cloud.any():
            flags[cloud] |= np.uint8(CLOUD)
            limits.append('%.1f%% of pixels look like cloud/unsupported snow (bright white without WorldCover-snow, '
                          'SCL-snow prior or fine-imagery elevation support); treated as transient and filled'
                          % (100 * float(cloud.mean())))
        # Cast shadows of buildings/trees that the absolute (blue, very dark)
        # test misses: non-vegetated pixels < 45% of the local (~8 m) mean
        # luminance, within shadow reach of a mapped building. Classified from
        # neighbours instead of becoming 'asphalt'.
        near = F.get('near_buildings')
        if near is not None and near.any():
            land = ~F['excluded']
            lf = land.astype(np.float32)
            sg = max(1.0, 8.0 / spx)
            local = ndimage.gaussian_filter(F['Y'] * lf, sg) / np.maximum(ndimage.gaussian_filter(lf, sg), 1e-3)
            rel = land & near & (F['vegp'] < 0.5) & (F['Y'] < 0.45 * local) & ~keep
            flags[rel] |= np.uint8(SHADOW)
            if rel.any():
                limits.append('%.1f%% of pixels flagged as building cast shadow (relative darkness near buildings)'
                              % (100 * float(rel.mean())))
    if rgb is not None:
        land = ~F['excluded']
        lf = land.astype(np.float32)
        sg = max(1.0, 15.0 / spx)
        local = ndimage.gaussian_filter(F['Y'] * lf, sg) / np.maximum(ndimage.gaussian_filter(lf, sg), 1e-3)
        fam = F['wc'] if F.get('wc') is not None else np.zeros(labels.shape, np.uint8)
        natural = np.isin(labels, (sc.C['forest_floor'], sc.C['grass'], sc.C['dry_grass'], sc.C['crop_green'],
                                   sc.C['pasture'], sc.C['special'])) & (fam != sc.WC_BUILT)
        bright = land & natural & (F['Y'] > 2.2 * local) & (F['Y'] > 0.12) & ~keep
        if bright.any():
            flags[bright] |= np.uint8(CLOUD)
            limits.append('%.2f%% of pixels flagged as bright outliers in vegetated ground (glare/cloud/unmapped roofs)'
                          % (100 * float(bright.mean())))
    transient = (flags & (SHADOW | VEHICLE | GLINT | CLOUD)) > 0
    labels = sc.fill_flagged(labels, transient, prior_labels, max_dist_px=max(1, int(round(fill_radius_m / spx))), keep=keep)
    cloudy = (flags & CLOUD) > 0
    if cloudy.any():
        allowed = keep | (F['builtup'] if F.get('builtup') is not None else np.zeros(labels.shape, bool))
        paved = np.isin(labels, (sc.C['concrete'], sc.C['asphalt'], sc.C['paving']))
        bad = cloudy & paved & ~allowed
        if bad.any():
            natural_src = ~np.isin(labels, (sc.C['concrete'], sc.C['asphalt'], sc.C['paving'], sc.EXCLUDED)) & ~cloudy
            if natural_src.any():
                _, (ri, ci) = ndimage.distance_transform_edt(~natural_src, return_indices=True)
                labels[bad] = labels[ri[bad], ci[bad]]
            else:
                labels[bad] = sc.C['soil']
            limits.append('%.1f%% cloud-filled pixels outside OSM built-up/paved areas took the nearest natural class instead of paving'
                          % (100 * float(bad.mean())))
        # Inside built-up areas the prior says 'concrete', but the ground under a cloud/snow patch continues what the
        # imagery shows around it (gravel, tundra, lawn between houses): take the nearest observed (non-cloud) label.
        inside = cloudy & ~keep & np.isin(labels, (sc.C['concrete'], sc.C['asphalt'], sc.C['paving']))
        observed = ~cloudy & (labels != sc.EXCLUDED) & ~keep
        if inside.any() and observed.any():
            _, (ri, ci) = ndimage.distance_transform_edt(~observed, return_indices=True)
            labels[inside] = labels[ri[inside], ci[inside]]
            limits.append('%.1f%% cloud-filled pixels inside built-up areas took the nearest observed (non-cloud) class'
                          % (100 * float(inside.mean())))
    labels = sc.majority_smooth(labels, sigma_px=max(0.8, 0.8 / spx))
    oc = F['osm_class']
    labels[oc > 0] = (oc[oc > 0] - 1).astype(np.uint8)
    # Untagged roads: imagery brightness decides concrete vs asphalt (per road).
    if untagged_ids is not None and untagged_ids.any() and rgb is not None and native_res <= 2.0:
        ids = np.where(transient | (labels == sc.EXCLUDED), 0, untagged_ids)
        n = int(untagged_ids.max())
        idx = np.arange(1, n + 1)
        counts = ndimage.sum(ids > 0, ids, idx)
        med = np.asarray(ndimage.median(F['Y'], ids, idx), dtype=float)
        concrete = np.zeros(n + 1, bool)
        concrete[1:] = (counts >= 20) & (np.nan_to_num(med) > 0.20)
        sel = concrete[untagged_ids] & (labels == sc.C['asphalt'])
        labels[sel] = sc.C['concrete']
        limits.append('untagged roads: %d of %d resolved to concrete from imagery brightness (median linear Y > 0.20)'
                      % (int(concrete.sum()), n))
    return labels, flags, limits


def prepare(scene_path, output=None, spacing=None, write_scene=True, context=True, out_dir=None):
    timing = {}
    t_all = time.time()
    scene_path = Path(scene_path)
    raw = scene_path.read_bytes()
    parent_sha = sha256_bytes(raw)
    scene = json.loads(raw.decode('utf-8-sig'))
    del raw
    timing['load_scene_s'] = round(time.time() - t_all, 2)
    t = scene['terrain']
    g = scene['ground_materials']
    ext = dict(g['extent_m'])
    inputs, missing, limits = {}, [], []
    native = min(t.get('imagery_resolution_m') or [1.0])
    sp = spacing or float(np.clip(native, 0.5, 1.0))
    grid = sc.make_grid(ext, sp)
    spx = float(np.mean(grid['spacing_m']))
    H, W = grid['height'], grid['width']

    t0 = time.time()
    rgb, info = load_imagery(scene, grid)
    if rgb is None:
        missing.append('imagery')
    else:
        inputs['imagery'] = info
        if info['native_resolution_m'] > 2.0:
            limits.append('Imagery native %.1f m upsampled to %.2f m: class edges follow %.0f m source pixels, '
                          'no vehicle/row-scale evidence' % (info['native_resolution_m'], spx, info['native_resolution_m']))
    nir_pack, ninfo = load_nir(scene, grid)
    if nir_pack is None:
        missing.append('nir (RGB ExG/VARI fallback)')
    else:
        inputs['nir'] = ninfo
    wc, wc_hist, wcinfo = load_worldcover(scene, grid)
    if wc is None:
        missing.append('worldcover')
    else:
        inputs['worldcover'] = wcinfo
    koppen, kinfo = load_koppen(scene)
    if koppen is None:
        missing.append('koppen_geiger')
    else:
        inputs['koppen_geiger'] = kinfo
    canopy, cinfo = load_canopy(scene, grid)
    if canopy is None:
        missing.append('canopy_height')
    else:
        inputs['canopy_height'] = cinfo
    priors, pinfo = load_priors(scene, grid)
    inputs['priors'] = pinfo
    for k in ('natural_surfaces', 'forest_floor', 'urban_paving'):
        if k not in pinfo:
            missing.append('prior:' + k)
    cdl, cdlinfo = load_cdl(scene, grid)
    if cdl is not None:
        inputs['usda_cdl'] = {k: cdlinfo[k] for k in ('file', 'sha256', 'year', 'license', 'source_url') if k in cdlinfo}
    elif sc_conus(scene):
        missing.append('usda_cdl (not fetched)')
    slope, elev = sc.slope_and_elevation(np.asarray(t['heights_m'], float).reshape(t['height'], t['width']), t, grid,
                                         t.get('origin_source_elevation_m', scene['origin'].get('altitude_m', 0)))
    inputs['terrain'] = {'dem_nodes': [t['width'], t['height']], 'max_slope_deg': round(float(slope.max()), 1)}
    timing['inputs_s'] = round(time.time() - t0, 2)

    t0 = time.time()
    osm = osm_layers(scene, grid)
    inputs['osm'] = osm['used']
    timing['osm_rasterize_s'] = round(time.time() - t0, 2)
    # Coarse (Sentinel-class) imagery: guided, mean-preserving upsampling onto the class grid instead of bilinear, so
    # class edges and tint follow OSM geometry and CHM crowns, not 10 m cells (tools/guided_upsample_v1.py).
    guided = False
    if rgb is not None and inputs['imagery']['native_resolution_m'] > 2.0 and os.environ.get('TT_GUIDED_UPSAMPLE', '1') != '0':
        t0 = time.time()
        g_rgb, ginfo, gctx = gu.upsample_scene_imagery(scene, grid, osm, canopy)
        if g_rgb is not None:
            rgb, guided = g_rgb, True
            inputs['imagery']['guided_upsample_v1'] = ginfo
            # Sentinel-2 B04/B08 of the same overpass (tools/sentinel_bands_v1.py): NDVI on the guided grid. Opt-in
            # (TT_SENTINEL_NIR=1): the NDVI thresholds of surface_classes were set on NAIP DN and move green grass to
            # dry_grass on Sentinel bands (Banaue in August 27 % -> 17 % grass); needs its own calibration first.
            bands, brec = sb.lookup(scene) if nir_pack is None and os.environ.get('TT_SENTINEL_NIR', '0') == '1' else (None, None)
            if bands is not None:
                nir_pack, nstats = gu.upsample_red_nir(bands, gctx, grid)
                inputs['nir'] = {'file': brec['file'], 'sha256': brec['sha256'], 'bands': 'Sentinel-2 L2A B04/B08 10 m (same overpass)',
                                 'valid_share': brec['valid_share'], 'encoding': 'boa_srgb_shoulder_v1 DN (as the RGB)',
                                 'upsampling': 'guided_upsample_v1 (same segments)'}
                missing = [m for m in missing if not m.startswith('nir')]
            limits = [l for l in limits if 'class edges follow' not in l]
            limits.append('Imagery native %.1f m: guided mean-preserving upsampling to %.2f m (every source pixel keeps its mean); '
                          'crisp edges only where OSM geometry / CHM crowns exist, elsewhere smooth (no sub-%.0f m texture)'
                          % (info['native_resolution_m'], spx, info['native_resolution_m']))
        timing['guided_upsample_s'] = round(time.time() - t0, 2)

    # --- features & biome
    t0 = time.time()
    F = {'wc': wc, 'osm_family': osm['osm_family'], 'osm_class': osm['osm_class'], 'priors': priors,
         'slope': slope, 'canopy': canopy}
    excluded = osm['buildings'] | osm['water']
    F['excluded'] = excluded
    if rgb is not None:
        F['scl'], sclinfo = load_scl(t.get('imagery_source'), t.get('imagery_extent_m'), grid)
        if sclinfo:
            inputs['imagery']['scene_classification'] = sclinfo
    if rgb is not None:
        red = nir = valid = None
        if nir_pack is not None:
            red, nir, valid = nir_pack
        F.update(sc.imagery_features(rgb, spx, red, nir, valid))
    if wc is not None and rgb is not None and (inputs['imagery']['native_resolution_m'] <= 2.0 or guided):
        # 10 m WorldCover cells -> snapped to imagery edges (no stair-step squares)
        wc = sc.snap_categorical(wc, np.log(ndimage.gaussian_filter(F["Y"], 2.0) + 0.01), 10.0 / spx, 0.6)
        F['wc'] = wc
        inputs['worldcover']['snapping'] = 'guided domain-transform smoothing of class one-hots on imagery log-luminance (10 m), argmax'
    land = ~excluded
    veg_fraction = float((F['vegp'][land] >= 0.5).mean()) if rgb is not None and land.any() else None
    osm_wet = float((osm['osm_family'] == sc.WC_WETLAND).mean())
    biome = sc.classify_biome(scene['origin']['latitude'], float(np.median(elev)), koppen, wc_hist, veg_fraction,
                              osm_wet, float(elev.max()))
    lat = scene['origin']['latitude']
    F['elev'] = elev
    F['treeline_m'] = sc.treeline_m(lat)
    F['latitude'] = lat
    F['fine_imagery'] = rgb is not None and inputs['imagery']['native_resolution_m'] <= 2.0
    snow_context = biome['id'] in ('arctic_tundra', 'alpine') or abs(lat) >= 60
    timing['features_biome_s'] = round(time.time() - t0, 2)

    # --- land use
    month, month_source = scene_month(scene)
    season, season_rule = sc.season_state(month, lat, biome['id'])
    if cdl is not None and rgb is not None:
        t_snap = time.time()
        cdl = sc.snap_categorical(cdl, np.log(ndimage.gaussian_filter(F["Y"], 2.0) + 0.01), 15.0 / spx, 0.6)
        inputs['usda_cdl']['snapping'] = 'guided domain-transform smoothing of CDL one-hots on imagery log-luminance (15 m, sigma_r 0.6), argmax (%.1f s)' % (time.time() - t_snap)
    lu, special_name, landuse_summary, row_ok = landuse_layer(osm, grid, wc, cdl, biome, F)

    F['landuse'] = lu
    if osm['sea'].any():
        # beaches: only along mapped sea coast (coastline polygons, bays, lagoons)
        F['near_coast'] = ndimage.distance_transform_edt(~osm['sea']) * spx <= 60.0
    inland_src = osm['inland_water'].copy()
    if wc is not None:
        # unmapped rivers: WorldCover water away from any mapped sea coast
        sea = osm['sea']
        far_from_sea = (ndimage.distance_transform_edt(~sea) * spx > 200.0) if sea.any() else np.ones(wc.shape, bool)
        inland_src |= (wc == sc.WC_WATER) & far_from_sea
    if inland_src.any():
        F['near_river'] = ndimage.distance_transform_edt(~inland_src) * spx <= 30.0
    tropical_coast = (abs(lat) < 30 and biome['id'] in ('tropical_rainforest', 'tropical_savanna')
                      and F.get('near_coast') is not None)
    F['coral'] = bool(tropical_coast)
    F['builtup'] = osm['builtup']
    if osm['buildings'].any():
        F['near_buildings'] = ndimage.distance_transform_edt(~osm['buildings']) * spx <= 15.0
    # --- classification
    t0 = time.time()
    labels, flags, cl_limits = classify_and_clean(F, biome, snow_context, rgb, nir_pack, spx, 6.0,
                                                  (osm['osm_class'] > 0) | excluded, osm['untagged_roads'],
                                                  inputs.get('imagery', {}).get('native_resolution_m', 99.0))
    limits += cl_limits
    poly_ids, poly_cats = osm_segments(osm, grid, special_name)
    field_index = osm['field_index']
    cdl_fields = 0
    if cdl is not None:
        agri = np.isin(lu, (sc.LU_CROP, sc.LU_PASTURE)) & (osm['osm_class'] == 0) & ~excluded & (labels != sc.C['forest_floor'])
        fid, fcodes = sc.categorical_fields(np.where(lu == sc.LU_PASTURE, 1000, cdl.astype(np.int32)), agri,
                                            min_px=int(400 / (spx * spx)))
        free = (poly_ids == 0) & (fid > 0)
        if free.any():
            off = len(poly_cats) - 1
            poly_ids = np.where(free, fid + off, poly_ids).astype(np.int32)
            extra = np.array([sc.C['pasture'] if c == 1000 else sc.C['crop_green'] for c in fcodes[1:]], np.uint8)
            poly_cats = np.concatenate([poly_cats, extra])
            cdl_fields = int(len(fcodes) - 1)
        if field_index is None:
            field_index = fid
    oc = osm['osm_class']
    # mapped roads/paths carve through area polygons (road/field edges stay crisp)
    carve = (oc > 0) & (poly_ids > 0) & ((oc.astype(np.int32) - 1) != poly_cats[poly_ids])
    poly_ids[carve] = 0
    overrides = []
    if rgb is not None:
        clean0 = sc.clean_mask(flags, osm['buildings_tint'] | osm['water_tint'])
        poly_cats, overrides = sc.polygon_overrides(poly_ids, poly_cats, clean0, F['vegp'], F['Y'], F['warm'])
        if overrides:
            limits.append('%d OSM polygon(s) re-categorised from imagery evidence (see segmentation.overrides)' % len(overrides))
    labels = sc.constrain_to_polygons(labels, poly_ids, poly_cats)
    road_px = (oc > 0) & (poly_ids == 0)
    labels[road_px] = np.where(labels[road_px] == sc.C['concrete'], sc.C['concrete'], (oc[road_px] - 1)).astype(np.uint8)
    labels[excluded] = sc.EXCLUDED
    if rgb is not None and (inputs['imagery']['native_resolution_m'] <= 2.0 or guided):
        # Snap unmapped class boundaries inherited from coarse sources (10 m
        # WorldCover/prior masks, 30 m CDL) to imagery edges: guided majority.
        free = (poly_ids == 0) & (oc == 0) & ~excluded
        t_s = time.time()
        snapped = sc.snap_categorical(np.where(excluded, sc.EXCLUDED, labels).astype(np.uint8),
                                      np.log(ndimage.gaussian_filter(F["Y"], 2.0) + 0.01), 8.0 / spx, 0.6)
        labels = np.where(free & (snapped != sc.EXCLUDED), snapped, labels).astype(np.uint8)
        limits.append('unmapped class edges snapped to imagery edges (guided majority, 8 m, %.0f s)' % (time.time() - t_s))
    lab_raw_excl = labels == sc.EXCLUDED
    poly_mask = (poly_ids > 0) & ~lab_raw_excl
    seg_w = np.where(poly_ids > 0, poly_ids.astype(np.int64), np.where(oc > 0, 2_000_000 + oc.astype(np.int64), 0))
    weights = sc.soft_weights_segmented(labels, seg_w, poly_mask, sigma_poly_px=4.0 / spx, sigma_bg_px=1.2)
    seg_t = np.where(poly_ids > 0, poly_ids.astype(np.int64),
                     np.where(oc > 0, 2_000_000 + labels.astype(np.int64), 1_000_000 + labels.astype(np.int64)))
    fractions, land_fraction = sc.class_fractions(weights)
    timing['classify_s'] = round(time.time() - t0, 2)

    # --- tint
    t0 = time.time()
    tint_excl = osm['buildings_tint'] | osm['water_tint'] | lab_raw_excl
    clean = sc.clean_mask(flags, tint_excl) if rgb is not None else np.zeros((H, W), bool)
    if rgb is not None:
        clipped = clipped_specks(rgb, spx)
        if clipped.mean() > 0.01 and (clean & ~clipped).sum() > 1000:
            # saturated sensor DN carries no hue/luminance: prefer unclipped evidence
            clean &= ~clipped
    if rgb is not None:
        # Relative cast shadows (building/tree shadows that are not blue enough for
        # the absolute test): non-vegetated pixels far darker than the clean mean
        # of their own segment within ~8 m. Removed from tint evidence only.
        cf = clean.astype(np.float32)
        loc = sc.segment_filter(np.stack([F['Y'] * cf, cf], -1), np.where(lab_raw_excl, -1, seg_t), 8.0 / spx)
        local_mean = loc[..., 0] / np.maximum(loc[..., 1], 1e-6)
        rel_shadow = clean & (F['vegp'] < 0.5) & (loc[..., 1] > 0.05) & (F['Y'] < 0.45 * local_mean)
        flags[rel_shadow] |= np.uint8(SHADOW)
        clean &= ~rel_shadow
        limits.append('%.1f%% of pixels removed from tint evidence as relative cast shadow' % (100 * float(rel_shadow.mean())))
        rgb_lin = sc.srgb_to_linear(rgb / 255.0)
        coherent_cat = np.isin(poly_cats, [sc.C[c] for c in sc.COHERENT_CATEGORIES])
        coherent = poly_mask & coherent_cat[poly_ids]
        # Ground colour at about the imagery's own resolution (the project owner, 2026-10-26): the visible ground is the classified materials
        # coloured per pixel by the cleaned imagery, so the tint keeps the source spacing (floored at 0.3 m: 8-12 cm
        # orthophotos would make huge textures) with a ~1 pixel edge-aware low-pass; mapped OSM polygons stay colour edges
        # (segments) and keep their own variation, except paved ones (below).
        tint_res = max(spx, 0.3)
        # paved mapped polygons (sidewalks, plazas, carriageways, gravel) keep their coherent polygon colour: at 0.3-0.6 m a
        # 1-2 m sidewalk's pixels mix in the neighbouring dirt / lawn (they turned brown); natural ground goes native
        coherent = poly_mask & np.isin(poly_cats, [sc.C[c] for c in ('concrete', 'paving', 'asphalt', 'gravel')])[poly_ids]
        # Tree crowns are not ground: at sub-metre spacing the tint copied crowns (dark green) and their shadow edges,
        # which the albedo clamp lifted into pale mint / lilac blotches under the rendered trees. Ground colour under a
        # crown comes from the ground visible in nearby gaps (same segment, then the smooth hole fill).
        crown = np.zeros((H, W), bool)
        if F.get('canopy') is not None:
            with np.errstate(invalid='ignore'):
                crown |= np.nan_to_num(F['canopy'], nan=0.0) >= 2.0
        if F.get('wc') is not None and F.get('vegp') is not None:
            crown |= (F['wc'] == sc.WC_TREE) & (F['vegp'] >= 0.5)
        if F.get('vegp') is not None:  # green canopy the height model missed: vegetated pixels in forest-floor ground, and
            # plants standing on bare classes (single trees / shrubs on scree, soil, sand, snow) are not that ground's colour
            crown |= np.isin(labels, [sc.C[c] for c in ('forest_floor', 'soil', 'rock', 'sand', 'snow_ice')]) & (F['vegp'] >= 0.5)
        crown = ndimage.binary_dilation(crown, iterations=max(1, int(round(1.0 / spx))))
        ev = clean & ~crown
        # isolated specks between crowns (a dark understory pixel, a missed shadow) would print as blobs: ground evidence
        # needs ~25 % clean support within ~2 m; crowns then take the smooth fill from the open ground around them
        ev &= ndimage.gaussian_filter(ev.astype(np.float32), max(1.0, 2.0 / spx)) >= 0.25
        clean_t = ev if ev.sum() > 1000 else clean
        limits.append('%.1f%% of pixels removed from tint evidence as tree crown (+1 m)' % (100 * float((clean & ~clean_t).mean())))
        f = max(1, int(tint_res / spx + 1e-6))
        ph, pw = (-H) % f, (-W) % f
        pad = lambda a: np.pad(a, ((0, ph), (0, pw)) + ((0, 0),) * (a.ndim - 2), mode='edge')
        tint_p, calib, f, tint_raw_p = sc.build_tint(
            pad(rgb_lin), pad(weights), pad(labels), pad(clean_t), spx, seg=pad(seg_t), poly_mask=pad(coherent),
            sigma_m=max(spx, 0.3), poly_sigma_m=15.0, tint_spacing_m=tint_res, sand_variant='coral' if F.get('coral') else None,
            chroma_sigma_m=2.0,
            neutral_classes=('asphalt', 'concrete', 'paving') if inputs['imagery']['native_resolution_m'] > 2.0 else ())
        e = grid['extent_m']
        padded_ext = {'west_m': e['west_m'], 'north_m': e['north_m'],
                      'east_m': e['west_m'] + (W + pw) * grid['spacing_m'][0],
                      'south_m': e['north_m'] - (H + ph) * grid['spacing_m'][1]}
        tgrid = sc.make_grid(ext, spx * f)
        tint = np.clip(np.rint(sc.resample_to_grid(tint_p.astype(np.float32), padded_ext, tgrid, reduce=False)), 0, 255).astype(np.uint8)
        tint_raw = np.clip(np.rint(sc.resample_to_grid(tint_raw_p.astype(np.float32), padded_ext, tgrid, reduce=False)), 0, 255).astype(np.uint8)
        mult, conf_info = confidence_multiplier(weights, flags, F, inputs['imagery']['native_resolution_m'], spx)
        tint[..., 3] = np.rint(tint[..., 3] * sc.resample_to_grid(mult, ext, tgrid)).astype(np.uint8)
        tint_raw[..., 3] = tint[..., 3]
    else:
        tint_raw = None
        tgrid = sc.make_grid(ext, 4.0)
        tint = np.zeros((tgrid['height'], tgrid['width'], 4), np.uint8)
        calib = {}
        limits.append('No imagery: tint has zero confidence')
    timing['tint_s'] = round(time.time() - t0, 2)

    # --- aux
    t0 = time.time()
    aux, aux_stats = sc.build_aux(labels, F, field_index, spx, season, special_name, row_ok=row_ok)
    timing['aux_s'] = round(time.time() - t0, 2)

    # --- write
    t0 = time.time()
    packs = sc.pack_weights(weights)
    wfiles = [write_png(p, 'weights%d' % i) for i, p in enumerate(packs)]
    aux_file = write_png(aux, 'aux')
    tint_file = write_png(tint, 'tint')
    tint_raw_file = write_png(tint_raw, 'preview_tint_unsmoothed') if tint_raw is not None else None
    preview = sc.colour_map(labels)
    timing['write_rasters_s'] = round(time.time() - t0, 2)

    paved_cat = np.isin(poly_cats, [sc.C[c] for c in sc.PAVED])
    paved_poly = poly_mask & paved_cat[poly_ids]
    grass_on_paved = int(weights[..., sc.C['grass']][paved_poly].max()) if paved_poly.any() else 0
    flatten_info, new_heights = flatten_terrain(scene, grid, labels, weights, paved_poly, osm, spx)
    glac_fam = np.isin(F['osm_family'], (sc.FAM_GLACIER,)) | ((F['wc'] == sc.WC_SNOW) if F.get('wc') is not None else False)
    glacier_px = float((glac_fam & (labels == sc.C['snow_ice'])).mean())
    debris_px = float((glac_fam & np.isin(labels, (sc.C['gravel'], sc.C['rock']))).mean())
    rock_px = (labels == sc.C['rock']) & clean
    if rgb is not None and rock_px.sum() > 200:
        volcanic, volcanic_reasons = sc.volcanic_flag(fractions, float(np.median(F['Y'][rock_px])),
                                                      float(np.median(F['warm'][rock_px])))
    else:
        volcanic, volcanic_reasons = sc.volcanic_flag(fractions)
    oc_asphalt = (labels == sc.C['asphalt']) & clean
    if rgb is not None and oc_asphalt.sum() > 100:
        bright = float((F['Y'][oc_asphalt] > 0.25).mean())
        if bright > 0.3:
            limits.append('%.0f%% of clean pixels on roads defaulted to asphalt (no surface tag) look bright like concrete; '
                          'tint calibration darkens them to asphalt albedo' % (100 * bright))
    transient_fr = {'shadow': float(((flags & SHADOW) > 0).mean()), 'vehicle': float(((flags & VEHICLE) > 0).mean()),
                    'glint': float(((flags & GLINT) > 0).mean())}
    classes = []
    for name in sc.CLASSES:
        entry = {'name': name, 'target_albedo': sc.TARGET_ALBEDO[name][0], 'fraction': fractions[name]}
        if name in calib:
            entry['target_albedo'] = calib[name]['target_albedo']
            entry['tint_calibration'] = calib[name]
        if name == 'special':
            entry['special_use'] = special_name
            entry['fallback_class'] = sc.SPECIAL_FALLBACK.get(special_name) if special_name else None
        classes.append(entry)
    gen_sha = {rel(p): sha256_bytes(Path(p).read_bytes()) for p in (Path(sc.__file__), Path(__file__))}
    key = {
        'schema_version': 3,
        'extent_m': {k: float(ext[k]) for k in ('west_m', 'east_m', 'south_m', 'north_m')},
        'weights': wfiles, 'aux': aux_file, 'tint': tint_file,
        'biome': biome['id'], 'tint_near_m': TINT_NEAR_M, 'tint_far_m': TINT_FAR_M,
        'classes': classes,
        'volcanic': bool(volcanic), 'volcanic_evidence': volcanic_reasons,
        'flatten': flatten_info,
        'variants': {
            'snow_ice': 'glacier_ice' if glacier_px > 0 else 'snow',
            'glacier': {'ice_fraction': round(glacier_px, 5), 'debris_cover_fraction': round(debris_px, 5),
                        'source': 'WorldCover 70 and OSM natural=glacier; colour test not required; dark debris -> gravel/rock over ice'},
            'sand': 'coral' if F.get('coral') else 'quartz',
            'sand_rule': 'tropical biome with mapped sea coast -> white coral sand (binder variant)' if F.get('coral') else 'tan quartz sand prior'},
        'segmentation': {'policy': 'OSM-first: one category per OSM polygon; imagery/NIR only blends related family variants inside it '
                                   '(weights sigma 4 m inside polygons, 1.2 px elsewhere, never across polygon/road edges)',
                         'osm_polygons': int(len(poly_cats) - 1), 'polygon_pixel_fraction': round(float(poly_mask.mean()), 4),
                         'overrides': overrides, 'cdl_field_polygons': cdl_fields, 'grass_weight_on_paved_polygons_max': grass_on_paved,
                         'families': {k: list(v) for k, v in sc.FAMILY.items()}},
        'tint_alpha': conf_info if rgb is not None else None,
        'tint_model': {'resolution_m': [round(v, 3) for v in tgrid['spacing_m']], 'unmapped_lowpass_sigma_m': 2.0,
                       'polygon_model': 'managed categories (grass, pasture, crops, special, paved, sand/gravel/soil): clean polygon mean x (15 m edge-aware low frequency / mean)^0.5; natural categories (forest, rock, scrub, wetland, snow): edge-aware 2 m low-pass bounded by the polygon',
                       'edges': 'OSM polygons and roads (and class regions where unmapped); no colour crosses an edge',
                       'transients': 'shadow, vehicle, glint, cloud, building lean + cast-shadow buffer (2 m + 0.6 x height, <= 12 m) + relative-darkness shadows, water: removed and filled from the same segment'},
        'convention': {
            'frame': 'local ENU metres about scene origin; raster edges = extent_m',
            'rows': 'row 0 = north edge, column 0 = west edge; pixel centre (i,j) at east=west+(j+.5)/W*span_e, north=north-(i+.5)/H*span_n',
            'ue': 'UE X = east*100 cm, UE Y = -north*100 cm; u=(X-west*100)/(span_e*100), v=(Y+north*100)/(span_n*100)',
            'weights': 'RGBA8 linear UNORM, 4 classes per file in class order; sum of all 16 = 255 on land, 0 = no coverage (water bodies, building footprints +0.5 m) keeps existing renderer behaviour',
            'tint': 'RGBA8: RGB sRGB-encoded calibrated far-field albedo (class-aware 12 m FWHM low-pass of clean imagery); A = linear confidence',
            'aux': 'RGBA8 linear: R row/field direction 0-255 = 0-180 deg counter-clockwise from local east (UE +X) toward north (UE -Y); G per-field random id (0 none); B crop state 0 bare/85 green/170 ripe/255 harvested; A row presence/strength'},
        'grid': {'width': W, 'height': H, 'spacing_m': [round(v, 5) for v in grid['spacing_m']],
                 'tint_spacing_m': [round(v, 4) for v in tgrid['spacing_m']]},
        'biome_detail': biome,
        'class_fractions': fractions, 'land_fraction': round(land_fraction, 5),
        'landuse': dict(landuse_summary, special_use=special_name,
                        special_fallback=sc.SPECIAL_FALLBACK.get(special_name) if special_name else None,
                        seasonal_state={'scene_month': month, 'month_source': month_source, 'hemisphere': 'north' if lat >= 0 else 'south',
                                        'expected_crop_state': season, 'rule': season_rule},
                        aux=aux_stats),
        'transient_fractions': {k: round(v, 5) for k, v in transient_fr.items()},
        'clean_pixel_fraction': round(float(clean.mean()), 4),
        'inputs_used': inputs, 'inputs_missing': missing, 'limitations': limits + STANDARD_LIMITS,
        'parent_scene': rel(scene_path), 'parent_sha256': parent_sha, 'generator_sha256': gen_sha,
        'sources': SOURCES, 'prepared_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
    }
    out_path = Path(output) if output else (Path(out_dir) if out_dir else scene_path.parent) / (scene_path.stem + '_classes_v3.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.resolve() == scene_path.resolve():
        raise ValueError('refusing to overwrite parent scene')
    context_key = None
    if context and scene.get('surroundings', {}).get('imagery_file'):
        t0 = time.time()
        try:
            context_key = prepare_context(scene, biome, season, parent_sha, scene_path, volcanic=bool(volcanic))
        except Exception as error:
            import traceback
            traceback.print_exc()
            limits.append('context ring failed: %s: %s' % (type(error).__name__, str(error)[:200]))
        timing['context_s'] = round(time.time() - t0, 2)
    if write_scene:
        t0 = time.time()
        bound = bind_materials(key, context_key)
        if bound:
            timing['material_binding'] = bound
        scene['ground_materials']['surface_classes_v3'] = key
        if new_heights is not None:
            t_ = scene['terrain']
            if 'heights_m_original' not in t_:
                t_['heights_m_original'] = t_['heights_m']
            t_['heights_m'] = [round(float(v), 4) for v in new_heights.ravel()]
            t_['heights_m_flatten_v3'] = {k: flatten_info[k] for k in ('file', 'sha256', 'changed_nodes', 'max_abs_change_m', 'method')}
            regen = regenerate_terrain_dependents(scene)
            flatten_info['dependents'] = regen
            if regen.get('failed'):
                # cannot regenerate a hash-bound dependent cleanly: keep the source terrain
                t_['heights_m'] = t_.pop('heights_m_original')
                t_.pop('heights_m_flatten_v3', None)
                flatten_info['status'] = 'reverted'
                flatten_info['reason'] = 'dependent layer regeneration failed: ' + regen['failed']
                if regen.get('deadwood_backup') is not None:
                    scene['deadwood'] = regen.pop('deadwood_backup')
            regen.pop('deadwood_backup', None)
        if context_key is not None:
            scene['surroundings']['surface_classes_v3'] = context_key
        tmp = out_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
        tmp.replace(out_path)
        timing['write_scene_s'] = round(time.time() - t0, 2)
    timing['total_s'] = round(time.time() - t_all, 2)
    key['timing'] = timing
    extra = {'scene': out_path, 'labels': labels, 'rgb': rgb, 'tint': tint, 'aux': aux, 'tint_raw_file': tint_raw_file}
    if context_key is not None:
        extra['context'] = {k: context_key[k] for k in ('extent_m', 'weights', 'aux', 'tint', 'grid', 'class_fractions',
                                                        'inputs_used', 'inputs_missing', 'limitations')}
    return key, extra


# ------------------------------------------------------------ context ring
def read_ttc1(path):
    import struct
    b = (ROOT / path).read_bytes()
    magic, _, nv, ni = struct.unpack('<4sIII', b[:16])
    if magic != b'TTC1':
        raise ValueError('not a TTC1 mesh')
    rec = np.frombuffer(b, '<f4', nv * 4, 16).reshape(-1, 4)
    faces = np.frombuffer(b, '<u4', ni, 16 + nv * 16).reshape(-1, 3)
    return rec, faces


def lonlat_to_local(scene, lon, lat):
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']
    phi = math.radians(lat0)
    den = 1 - 6.69437999014e-3 * math.sin(phi) ** 2
    meridian = 6378137 * (1 - 6.69437999014e-3) / den ** 1.5
    prime = 6378137 / math.sqrt(den)
    return ((np.asarray(lon) - lon0) * math.pi / 180 * prime * math.cos(phi),
            (np.asarray(lat) - lat0) * math.pi / 180 * meridian)


HIGHWAY_WIDTH = {'motorway': 14, 'trunk': 12, 'primary': 10, 'secondary': 9, 'tertiary': 8, 'unclassified': 6,
                 'residential': 6, 'living_street': 5, 'service': 4, 'track': 3, 'footway': 2, 'path': 1.5,
                 'cycleway': 2, 'pedestrian': 5, 'steps': 2, 'bridleway': 2}


def _width(tags, hw):
    try:
        return float(str(tags.get('width', '')).split()[0])
    except Exception:
        return float(HIGHWAY_WIDTH.get(hw, 4))


def paste_imagery(rgb, weight, img_path, ext, grid, feather_m):
    """Overlay a finer imagery window with a feathered edge (seam-free tint)."""
    if not img_path or not (ROOT / img_path).exists():
        return False
    img = np.asarray(Image.open(ROOT / img_path).convert('RGB'))
    sub = sc.resample_to_grid(img, ext, grid)
    east, north = sc.pixel_centres(grid)
    # Match the collar's low frequencies (source/date colour) to the mosaic so
    # the finer window adds detail without a visible square; ~250 m low-pass.
    inside = np.zeros(sub.shape[:2], np.float32)
    inside[np.ix_((north > ext['south_m']) & (north < ext['north_m']), (east > ext['west_m']) & (east < ext['east_m']))] = 1
    sig = max(2.0, 250.0 / float(np.mean(grid['spacing_m'])))
    den = np.maximum(ndimage.gaussian_filter(inside, sig), 1e-3)
    for c in range(3):
        lb = ndimage.gaussian_filter(rgb[..., c] * inside, sig) / den
        ls = ndimage.gaussian_filter(sub[..., c] * inside, sig) / den
        sub[..., c] *= np.clip((lb + 1.0) / (ls + 1.0), 0.33, 3.0)
    d = np.minimum.outer(np.minimum(north - ext['south_m'], ext['north_m'] - north),
                         np.minimum(east - ext['west_m'], ext['east_m'] - east))
    a = np.clip(d / feather_m, 0, 1).astype(np.float32)
    rgb *= (1 - a)[..., None]
    rgb += a[..., None] * sub
    weight[:] = np.maximum(weight, a)
    return True


def prepare_context(scene, biome, season, parent_sha, scene_path, volcanic=False):
    """Same classification for the surroundings ring (display only)."""
    su = scene['surroundings']
    ext = dict(su['imagery_extent_m'])
    span = max(ext['east_m'] - ext['west_m'], ext['north_m'] - ext['south_m'])
    sp = max(2.0, span / 4096 * 1.0001)
    grid = sc.make_grid(ext, sp)
    spx = float(np.mean(grid['spacing_m']))
    H, W = grid['height'], grid['width']
    inputs, missing, limits = {}, [], []
    feats = su.get('features') or {}
    from imagery_deghost_v1 import ring_imagery_path   # de-ghosted ring / collars when bound (tools/imagery_deghost_v1.py --rings)
    base = np.asarray(Image.open(ROOT / ring_imagery_path(scene, 'imagery')).convert('RGB'))
    rgb = sc.resample_to_grid(base, ext, grid)
    base_y = rgb.mean(-1)  # Sentinel base brightness, before finer collars are pasted (SCL describes these pixels)
    inputs['imagery'] = {'file': su['imagery_file'],
                         'native_resolution_m': round(float(np.mean(su.get('imagery_pixel_spacing_m', [10]))), 2)}
    fine = np.zeros((H, W), np.float32)
    collars = []
    for f, e in ((ring_imagery_path(scene, 'features_collar'), feats.get('collar_imagery_extent_m')),
                 (ring_imagery_path(scene, 'collar'), su.get('collar_imagery_extent_m'))):
        if f and e and paste_imagery(rgb, fine, f, e, grid, 150.0):
            collars.append(f)
    inputs['collar_imagery'] = collars
    rgb = np.clip(rgb, 0, 255)
    wc = np.zeros((H, W), np.uint8)
    lc_ctx = None
    feat_json = None
    if feats.get('file') and (ROOT / feats['file']).exists():
        feat_json = json.loads((ROOT / feats['file']).read_text(encoding='utf-8'))
        lc_ctx = feat_json.get('source', {}).get('landcover')
    for lc in (lc_ctx, scene.get('landcover_raster')):
        if lc and lc.get('file') and (ROOT / lc['file']).exists():
            arr = np.asarray(Image.open(ROOT / lc['file']))
            v = sc.sample_categorical(arr, {k: lc[k] for k in ('west_m', 'east_m', 'south_m', 'north_m')}, grid)
            wc = np.where(v > 0, v, wc)
            inputs.setdefault('worldcover', []).append(lc['file'])
    if not inputs.get('worldcover'):
        missing.append('worldcover')
    elif lc_ctx is None:
        missing.append('context worldcover (core crop only)')
    pri = {}
    gm = feats.get('ground_materials') or {}
    masks = gm.get('masks') or {}
    gext = gm.get('extent_m')
    if gext and masks.get('base') and (ROOT / masks['base']['file']).exists():
        def png(f):
            return np.asarray(Image.open(ROOT / f).convert('RGBA'), np.float32) / 255
        east, north = sc.pixel_centres(grid)
        inside = np.zeros((H, W), bool)
        inside[np.ix_((north >= gext['south_m']) & (north <= gext['north_m']),
                      (east >= gext['west_m']) & (east <= gext['east_m']))] = True
        m = sc.resample_to_grid(png(masks['base']['file']), gext, grid) * inside[..., None]
        pri['grass'], pri['soil'], pri['sand'] = m[..., 0], m[..., 1], m[..., 2]
        pri['gravel'] = np.maximum(0, m[..., 3] - m[..., :3].sum(-1))
        if masks.get('natural') and (ROOT / masks['natural']['file']).exists():
            n = sc.resample_to_grid(png(masks['natural']['file']), gext, grid) * inside[..., None]
            pri['rock'], pri['snow'] = n[..., 0], n[..., 1]
        if masks.get('forest') and (ROOT / masks['forest']['file']).exists():
            fo = sc.resample_to_grid(png(masks['forest']['file']), gext, grid) * inside[..., None]
            pri['forest'] = fo[..., 0] * pri['soil']
        inputs['context_ground_masks'] = {k: v['file'] for k, v in masks.items()}
    else:
        missing.append('context ground masks')
    slope = np.zeros((H, W), np.float32)
    elev = np.full((H, W), float(scene['origin'].get('altitude_m', 0)), np.float32)
    land_mesh = (su.get('meshes') or {}).get('land', {}).get('file')
    if land_mesh and (ROOT / land_mesh).exists():
        rec, _ = read_ttc1(land_mesh)
        col = np.floor((rec[:, 0] - ext['west_m']) / grid['spacing_m'][0]).astype(int)
        row = np.floor((ext['north_m'] - rec[:, 1]) / grid['spacing_m'][1]).astype(int)
        ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
        zsum = np.zeros((H, W), np.float64)
        zcnt = np.zeros((H, W), np.float64)
        np.add.at(zsum, (row[ok], col[ok]), rec[ok, 2])
        np.add.at(zcnt, (row[ok], col[ok]), 1)
        has = zcnt > 0
        z = np.where(has, zsum / np.maximum(zcnt, 1), 0).astype(np.float32)
        z = sc.push_pull_fill(z[..., None], has)[..., 0]
        z = ndimage.gaussian_filter(z, 1.0)
        gy, gx = np.gradient(z, grid['spacing_m'][1], grid['spacing_m'][0])
        slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
        elev = (z + float(scene['origin'].get('altitude_m', 0))).astype(np.float32)
        inputs['terrain'] = {'land_mesh': land_mesh, 'vertices': int(len(rec))}
    else:
        missing.append('context terrain mesh')
    from shapely.geometry import LineString
    import shapely
    excluded = np.zeros((H, W), bool)
    wm = (su.get('meshes') or {}).get('water', {})
    if wm.get('file') and (ROOT / wm['file']).exists() and (wm.get('triangles') or 0) > 0:
        rec, faces = read_ttc1(wm['file'])
        tris = shapely.polygons(rec[:, :2][faces.astype(np.int64)])
        excluded |= rasterize_shapes([(t, 1) for t in tris if t.is_valid and t.area > 0.5], grid) > 0
        inputs['water_mesh'] = wm['file']
    oc = np.zeros((H, W), np.uint8)
    untagged = np.zeros((H, W), np.int32)
    canopy_pts = None
    blds = []
    if feat_json is not None:
        for b in feat_json.get('buildings', []):
            ring = (b.get('wall_rings') or [[]])[0]
            if len(ring) >= 3:
                p = _poly(ring)
                if p is not None:
                    blds.append((p.buffer(0.5), 1))
        if blds:
            excluded |= rasterize_shapes(blds, grid) > 0
        trees = feat_json.get('trees', [])
        if trees:
            pts = np.asarray([t['position'][:2] for t in trees])
            col = np.floor((pts[:, 0] - ext['west_m']) / grid['spacing_m'][0]).astype(int)
            row = np.floor((ext['north_m'] - pts[:, 1]) / grid['spacing_m'][1]).astype(int)
            ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
            canopy_pts = np.zeros((H, W), np.float32)
            np.add.at(canopy_pts, (row[ok], col[ok]), 1.0)
        osm_file = feat_json.get('source', {}).get('osm', {}).get('file')
        if osm_file and (ROOT / osm_file).exists():
            raw = json.loads((ROOT / osm_file).read_text(encoding='utf-8'))
            shapes, ushapes = [], []
            for el in raw.get('elements', []):
                tags = el.get('tags', {})
                hw = tags.get('highway')
                geom = el.get('geometry')
                if not hw or not geom or len(geom) < 2 or tags.get('area') == 'yes':
                    continue
                x, y = lonlat_to_local(scene, [g['lon'] for g in geom], [g['lat'] for g in geom])
                g = LineString(np.column_stack([x, y])).buffer(_width(tags, hw) / 2)
                shapes.append((g, sc.C[sc.road_class(tags)] + 1))
                if not tags.get('surface') and sc.road_class(tags) == 'asphalt':
                    ushapes.append((g, len(ushapes) + 1))
            oc = rasterize_shapes(shapes, grid)
            if ushapes:
                untagged = rasterize_shapes(ushapes, grid, dtype=np.int32)
            inputs['osm_roads'] = len(shapes)
        inputs['osm_buildings'] = len(blds)
    else:
        missing.append('context OSM features')
    F = {'wc': wc, 'osm_class': oc, 'priors': pri, 'slope': slope, 'excluded': excluded, 'elev': elev,
         'treeline_m': sc.treeline_m(scene['origin']['latitude']), 'latitude': scene['origin']['latitude'],
         'fine_imagery': False, 'volcanic': volcanic}
    if canopy_pts is not None:
        dens = ndimage.gaussian_filter(canopy_pts, max(1.0, 6.0 / spx)) / (spx * spx)
        F['canopy'] = np.where(dens > 1 / 150.0, 10.0, np.nan).astype(np.float32)
    F.update(sc.imagery_features(rgb, spx))
    scl, sclinfo = load_scl(((su.get('source') or {}).get('imagery')), ext, grid)
    if scl is not None:
        # finer collar imagery replaced the Sentinel pixels there: SCL still vouches for a bright collar pixel when
        # the Sentinel base saw the same ground bright too (a pan), not when only the collar is white (its own cloud)
        scl[(fine > 0.5) & (base_y < 200)] = 0
        F['scl'] = scl
        inputs['imagery']['scene_classification'] = sclinfo
    lu = np.zeros((H, W), np.uint8)
    lu[wc == sc.WC_CROP] = sc.LU_CROP
    F['landuse'] = lu
    snow_context = biome['id'] in ('arctic_tundra', 'alpine') or abs(scene['origin']['latitude']) >= 60
    labels, flags, extra_limits = classify_and_clean(F, biome, snow_context, rgb, None, spx, 30.0,
                                                     (oc > 0) | excluded, untagged, inputs['imagery']['native_resolution_m'])
    limits += extra_limits
    labels[excluded] = sc.EXCLUDED
    seg_w = np.where(oc > 0, 2_000_000 + oc.astype(np.int64), 0)
    weights = sc.soft_weights_segmented(labels, seg_w, np.zeros((H, W), bool), 1.0, sigma_bg_px=1.0)
    seg_t = np.where(oc > 0, 2_000_000 + labels.astype(np.int64), 1_000_000 + labels.astype(np.int64))
    fractions, land_fraction = sc.class_fractions(weights)
    clean = sc.clean_mask(flags, excluded | (oc > 0))
    clipped = clipped_specks(rgb, spx)
    if clipped.mean() > 0.01 and (clean & ~clipped).sum() > 1000:
        clean &= ~clipped
    rgb_lin = sc.srgb_to_linear(rgb / 255.0)
    tint_res = max(8.0, spx * 2)
    f = max(1, int(tint_res / spx + 1e-6))
    ph, pw = (-H) % f, (-W) % f
    pad = lambda a: np.pad(a, ((0, ph), (0, pw)) + ((0, 0),) * (a.ndim - 2), mode='edge')
    tint_p, calib, f, _ = sc.build_tint(pad(rgb_lin), pad(weights), pad(labels), pad(clean), spx, seg=pad(seg_t),
                                        sigma_m=max(4.0, spx), tint_spacing_m=tint_res, neutral_classes=('asphalt', 'concrete', 'paving'))
    padded_ext = {'west_m': ext['west_m'], 'north_m': ext['north_m'],
                  'east_m': ext['west_m'] + (W + pw) * grid['spacing_m'][0],
                  'south_m': ext['north_m'] - (H + ph) * grid['spacing_m'][1]}
    tgrid = sc.make_grid(ext, spx * f)
    tint = np.clip(np.rint(sc.resample_to_grid(tint_p.astype(np.float32), padded_ext, tgrid, reduce=False)), 0, 255).astype(np.uint8)
    mult, conf_info = confidence_multiplier(weights, flags, F, inputs['imagery']['native_resolution_m'], spx)
    tint[..., 3] = np.rint(tint[..., 3] * sc.resample_to_grid(mult, ext, tgrid)).astype(np.uint8)
    limits.append('tint alpha: ' + conf_info['rule'])
    aux, aux_stats = sc.build_aux(labels, F, None, spx, season, None, row_ok=np.zeros((H, W), bool))
    wfiles = [write_png(p, 'ctx_weights%d' % i) for i, p in enumerate(sc.pack_weights(weights))]
    classes = []
    for name in sc.CLASSES:
        e = {'name': name, 'target_albedo': calib.get(name, {}).get('target_albedo', sc.TARGET_ALBEDO[name][0]),
             'fraction': fractions[name]}
        if name in calib:
            e['tint_calibration'] = calib[name]
        classes.append(e)
    limits += ['Display-only context ring at %.1f m/px (4096 px cap over the full context imagery extent); source imagery %.0f m outside the finer collars'
               % (spx, inputs['imagery']['native_resolution_m']),
               'Context OSM fetch has buildings + highways only (no landuse polygons): land use from WorldCover cropland, no crop rows',
               'Context canopy from placed display-tree density, not CHM rasters',
               'Inner core area is classified too but is covered by core meshes']
    return {'schema_version': 3, 'extent_m': {k: float(ext[k]) for k in ('west_m', 'east_m', 'south_m', 'north_m')},
            'weights': wfiles, 'aux': write_png(aux, 'ctx_aux'), 'tint': write_png(tint, 'ctx_tint'),
            'biome': biome['id'], 'tint_near_m': TINT_NEAR_M, 'tint_far_m': TINT_FAR_M, 'classes': classes,
            'volcanic': bool(volcanic),
            'grid': {'width': W, 'height': H, 'spacing_m': [round(v, 4) for v in grid['spacing_m']],
                     'tint_spacing_m': [round(v, 4) for v in tgrid['spacing_m']]},
            'class_fractions': fractions, 'land_fraction': round(land_fraction, 5),
            'biome_detail_ref': 'ground_materials.surface_classes_v3.biome_detail',
            'landuse': {'expected_crop_state': season, 'aux': aux_stats, 'sources': ['ESA WorldCover 40 cropland (no rows)']},
            'inputs_used': inputs, 'inputs_missing': missing, 'limitations': limits,
            'convention': 'identical to ground_materials.surface_classes_v3 (row 0 north, col 0 west, local ENU extent_m)',
            'parent_scene': rel(scene_path), 'parent_sha256': parent_sha}


def osm_segments(osm, grid, special_name):
    """OSM-first segmentation: polygon id raster + category per id."""
    polys = []
    for p, h, s_, lu, sp in osm['categorised']:
        if lu == sc.LU_SPECIAL and sp != special_name:
            fb = sc.SPECIAL_FALLBACK.get(sp)
            lu = sc.LU_CROP if fb in ('crop_green', 'crop_bare') else sc.LU_NONE
            if lu == sc.LU_NONE and not h and not s_:
                h = fb
        if lu == sc.LU_CROP and sp == special_name and sp:
            lu = sc.LU_SPECIAL
        cat = sc.polygon_category(h, s_, lu)
        if cat:
            polys.append((p, cat))
    polys.sort(key=lambda x: -x[0].area)  # small polygons drawn last (on top)
    cats = np.full(len(polys) + 1, sc.EXCLUDED, np.uint8)
    for i, (_, cat) in enumerate(polys):
        cats[i + 1] = sc.C[cat]
    ids = rasterize_shapes([(p, i + 1) for i, (p, _) in enumerate(polys)], grid, dtype=np.int32) if polys else \
        np.zeros((grid['height'], grid['width']), np.int32)
    return ids, cats


def flatten_terrain(scene, grid, labels, weights, paved_poly, osm, spx, max_delta=2.5):
    """Terrain-flattening hint for paved ground that is not a graded road:
    OSM plazas/parking/pedestrian areas plus unmapped ground classified
    asphalt/concrete/paving. Returns (info dict, new heights or None)."""
    t = scene['terrain']
    nx, ny = t['width'], t['height']
    dx = (t['east_m'] - t['west_m']) / max(nx - 1, 1)
    dy = (t['north_m'] - t['south_m']) / max(ny - 1, 1)
    info = {'schema_version': 1, 'method': 'paved nodes -> median of surrounding 21 m (planar slopes preserved), '
                                         'bounded +-%.1f m, 2 m feather, none within 30 m of water or on graded road meshes' % max_delta}
    if max(dx, dy) > 5.0:
        info.update({'status': 'skipped', 'reason': 'DEM node spacing %.1f m is too coarse to flatten paving' % max(dx, dy)})
        return info, None
    paved_lab = np.isin(labels, [sc.C[c] for c in sc.PAVED])
    paved_px = (paved_lab | paved_poly) & ~osm['road_mask'] & (labels != sc.EXCLUDED)
    xs = t['west_m'] + np.arange(nx) * dx
    ys = t['north_m'] - np.arange(ny) * dy
    e = grid['extent_m']
    col = np.clip(np.floor((xs - e['west_m']) / grid['spacing_m'][0]).astype(int), 0, grid['width'] - 1)
    row = np.clip(np.floor((e['north_m'] - ys) / grid['spacing_m'][1]).astype(int), 0, grid['height'] - 1)
    paved = paved_px[row[:, None], col[None, :]]
    water_dist = ndimage.distance_transform_edt(~osm['water']) * spx if osm['water'].any() else np.full(paved_px.shape, 1e9)
    keep_out = water_dist[row[:, None], col[None, :]] <= 30.0
    # Keep terrain unchanged within 3 m of every placed instance (trees, lights,
    # poles, rocks, shrubs, logs...) so nothing fitted to the DEM floats/sinks.
    pts = []
    for k_, v_ in scene.items():
        if isinstance(v_, dict):
            for kk, vv in v_.items():
                if isinstance(vv, list) and vv and isinstance(vv[0], dict):
                    for it in vv:
                        pos = it.get('position') or it.get('position_enu_m') if isinstance(it, dict) else None
                        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                            pts.append(pos[:2])
    if pts:
        pts = np.asarray(pts, float)
        ci = np.round((pts[:, 0] - t['west_m']) / dx).astype(int)
        ri = np.round((t['north_m'] - pts[:, 1]) / dy).astype(int)
        ok = (ci >= 0) & (ci < nx) & (ri >= 0) & (ri < ny)
        seeds = np.zeros((ny, nx), bool)
        seeds[ri[ok], ci[ok]] = True
        keep_out |= ndimage.distance_transform_edt(~seeds) * ((dx + dy) / 2) <= 3.0
        info['instance_keep_out'] = {'instances': int(ok.sum()), 'radius_m': 3.0}
    if not paved.any():
        info.update({'status': 'none', 'reason': 'no paved non-road ground'})
        return info, None
    h = np.asarray(t['heights_m'], np.float64).reshape(ny, nx)
    new, alpha, d = sc.flatten_paved_heights(h, paved, keep_out, (dx + dy) / 2, max_delta_m=max_delta)
    changed = np.abs(d) > 0.01
    mask = np.rint(alpha * 255).astype(np.uint8)
    f = write_png(mask, 'flatten_mask')
    info.update({'status': 'applied', 'file': f['file'], 'sha256': f['sha256'], 'width': nx, 'height': ny,
                 'encoding': 'uint8 PNG on terrain.heights_m node grid (row 0 = north): blend weight of the robust plane',
                 'changed_nodes': int(changed.sum()), 'max_abs_change_m': round(float(np.abs(d).max()), 3),
                 'mean_abs_change_m_changed': round(float(np.abs(d[changed]).mean()), 3) if changed.any() else 0.0,
                 'derived_terrain': 'terrain.heights_m replaced; original kept in terrain.heights_m_original'})
    return info, new


def confidence_multiplier(weights, flags, F, native_res, spx):
    """Tint alpha = confidence that imagery colour is the GROUND colour.
    Shader: colour = lerp(CC0 scan, tint, 0.8 x A). Under canopy the imagery
    sees leaves (A ~0.15); cloud/shadow/glare-filled pixels ~0.3; 10 m
    Sentinel-only imagery is capped at 0.5; clean high-res open ground ~1."""
    wf = weights.astype(np.float32) / 255.0
    canopy = wf[..., sc.C['forest_floor']].copy()
    if F.get('canopy') is not None:
        with np.errstate(invalid='ignore'):
            canopy = np.maximum(canopy, (F['canopy'] >= 3.0).astype(np.float32))
    if F.get('wc') is not None and F.get('vegp') is not None:
        canopy = np.maximum(canopy, ((F['wc'] == sc.WC_TREE) & (F['vegp'] >= 0.5)).astype(np.float32))
    canopy = ndimage.gaussian_filter(canopy, max(0.5, 2.0 / spx))
    mult = 1.0 - 0.8 * np.clip(canopy, 0, 1)
    filled = ((flags & (SHADOW | VEHICLE | GLINT | CLOUD)) > 0).astype(np.float32)
    filled = ndimage.gaussian_filter(filled, max(0.5, 1.5 / spx))
    mult *= 1.0 - 0.7 * np.clip(filled, 0, 1)
    cap = 0.5 if native_res > 2.0 else 1.0
    mult = np.minimum(mult, cap).astype(np.float32)
    return mult, {'rule': 'A = clean-support confidence x (1 - 0.8 canopy) x (1 - 0.7 transient-filled), capped at %.1f '
                          '(%s imagery %.1f m)' % (cap, 'Sentinel-class' if cap < 1 else 'high-res', native_res),
                  'canopy_fraction': round(float((canopy > 0.5).mean()), 4),
                  'transient_filled_fraction': round(float((filled > 0.5).mean()), 4), 'cap': cap}


def regenerate_terrain_dependents(scene):
    """Re-run canonical tools for layers that bind a hash of terrain.heights_m
    (runtime check: TruthDeadwood.cpp terrain_sha256). Other instance layers
    are protected by the flattening keep-out instead."""
    out = {'hash_bound_layers_checked': ['deadwood (Source/TruthTracks/TruthDeadwood.cpp terrain_sha256)']}
    if 'deadwood' in scene:
        backup = scene['deadwood']
        try:
            from prepare_deadwood import prepare as prepare_deadwood, terrain_digest
            from grade_roads import render_terrain
            before = len(backup.get('instances', []))
            scene['deadwood'] = prepare_deadwood(scene)['deadwood']  # tool works on a copy
            digest = terrain_digest({**scene['terrain']})
            rendered = terrain_digest(render_terrain(scene))
            if scene['deadwood']['terrain_sha256'] != rendered:
                raise ValueError('regenerated deadwood hash does not match terrain')
            out['deadwood'] = {'regenerated_with': 'tools/prepare_deadwood.py', 'instances_before': before,
                               'instances_after': len(scene['deadwood']['instances']),
                               'terrain_sha256': scene['deadwood']['terrain_sha256'],
                               'hash_basis': 'grade_roads.render_terrain(scene) heights (the runtime TerrainData), as the canonical tool',
                               'matches_rendered_terrain': True, 'raw_heights_digest': digest}
        except Exception as error:  # pragma: no cover
            out['failed'] = 'deadwood: %s: %s' % (type(error).__name__, str(error)[:160])
            out['deadwood_backup'] = backup
    else:
        out['deadwood'] = 'absent'
    return out


def bind_materials(key, context_key):
    """Bind CC0 library textures (tools/bind_surface_classes_v3.py, read-only
    reuse) into the keys before the derived scene is written, so a
    regeneration never drops the bindings Unreal needs."""
    imports_path = ROOT / 'data/assets/surfaces_v3/ground_class_v3_imports.json'
    library_path = ROOT / 'data/assets/surfaces_v3/library_v3.json'
    if not imports_path.exists() or not library_path.exists():
        return None
    from bind_surface_classes_v3 import bind_spec
    library = json.loads(library_path.read_text(encoding='utf-8'))
    imports = json.loads(imports_path.read_text(encoding='utf-8'))['imported']
    bind_spec(key, library, imports)
    if context_key is not None:
        bind_spec(context_key, library, imports)
    return 'bound via tools/bind_surface_classes_v3.bind_spec'


def sc_conus(scene):
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    return 24 <= lat <= 50 and -125 <= lon <= -66


def landuse_layer(osm, grid, wc, cdl, biome, F):
    """Per-pixel land-use codes + scene-level special-use selection."""
    H, W = grid['height'], grid['width']
    lu = np.zeros((H, W), np.uint8)
    sources = []
    areas = {name: sum(p.area for p in polys) for name, polys in osm['specials'].items()}
    if wc is not None:
        frac95 = float((wc == sc.WC_MANGROVE).mean())
        if frac95 > 0.05:
            areas['mangrove'] = areas.get('mangrove', 0) + frac95 * W * H * np.prod(grid['spacing_m'])
        frac100 = float((wc == sc.WC_MOSS).mean())
        if biome['id'] == 'arctic_tundra' and frac100 + float((wc == sc.WC_GRASS).mean()) > 0.05:
            areas['tundra'] = (frac100 + float((wc == sc.WC_GRASS).mean())) * W * H * np.prod(grid['spacing_m'])
    areas = {k: v for k, v in areas.items() if k in sc.SCENE_SPECIALS}  # cemetery/greenhouse never scene-level
    special = max(areas, key=areas.get) if areas else None
    if special and areas[special] < 400:  # < 400 m^2: not worth a scene-level slot
        special = None
    polys = []
    for p, code, sp in osm['landuse_polys']:
        if sp and sp == special:
            code = sc.LU_SPECIAL
        elif code == sc.LU_SPECIAL and sp != special:
            fb = sc.SPECIAL_FALLBACK.get(sp)
            code = sc.LU_CROP if fb in ('crop_green', 'crop_bare') else sc.LU_NONE
        if code:
            polys.append((p, code))
    row_ok = np.zeros((H, W), bool)
    if polys:
        polys.sort(key=lambda x: -x[0].area)
        lu = rasterize_shapes(polys, grid)
        sources.append('OSM landuse/crop/leisure tags (ODbL)')
        explicit = [(p, 1) for p, code in polys if code == sc.LU_CROP or (code == sc.LU_SPECIAL and special in sc.ROW_SPECIALS | {'paddy'})]
        if explicit:
            row_ok |= rasterize_shapes(explicit, grid) > 0
    if special in ('mangrove',) and wc is not None:
        lu[wc == sc.WC_MANGROVE] = sc.LU_SPECIAL
        sources.append('ESA WorldCover 95 mangrove')
    if special in ('bog',) and wc is not None and not osm['specials'].get('bog'):
        lu[wc == sc.WC_WETLAND] = sc.LU_SPECIAL
    if special == 'tundra' and wc is not None:
        lu[np.isin(wc, (sc.WC_MOSS, sc.WC_GRASS)) & (lu == 0)] = sc.LU_SPECIAL
        sources.append('ESA WorldCover 100 moss/lichen + 30 grassland in arctic biome')
    if cdl is not None:
        crop = ~np.isin(cdl, list(CDL_NONCROP | CDL_PASTURE)) & (lu == 0)
        lu[crop] = sc.LU_CROP
        row_ok |= crop
        lu[np.isin(cdl, list(CDL_PASTURE)) & (lu == 0)] = sc.LU_PASTURE
        sources.append('USDA NASS Cropland Data Layer (public domain)')
    if not polys and cdl is None and wc is not None and (wc == sc.WC_CROP).any():
        lu[(wc == sc.WC_CROP) & (lu == 0)] = sc.LU_CROP
        sources.append('ESA WorldCover 40 cropland (CC BY 4.0)')
    crop_types = dict(osm['crop_tags'])
    if cdl is not None:
        vals, counts = np.unique(cdl, return_counts=True)
        names = CDL_NAMES
        crop_types.update({('cdl:' + names.get(int(v), str(int(v)))): int(c) for v, c in zip(vals, counts)
                           if int(v) not in CDL_NONCROP and c > 0.005 * cdl.size})
    if not crop_types:
        crop_types = {'unknown': 'no OSM crop=* or CDL; prior only: ' + crop_prior(biome)}
    summary = {'pixel_fractions': {'crop': round(float((lu == sc.LU_CROP).mean()), 4),
                                   'pasture': round(float((lu == sc.LU_PASTURE).mean()), 4),
                                   'special': round(float((lu == sc.LU_SPECIAL).mean()), 4)},
               'special_candidates_m2': {k: round(float(v)) for k, v in areas.items()},
               'crop_types': crop_types, 'sources': sources or ['none: no land-use evidence in scene']}
    summary['row_sources'] = 'explicit cropland only (OSM farmland/crop, CDL); WorldCover-only cropland, prairie and pasture get no rows'
    return lu, special, summary, row_ok


def crop_prior(biome):
    return {'tropical_rainforest': 'rice/oil palm/cassava', 'tropical_savanna': 'maize/sorghum/millet',
            'arid_desert': 'irrigated cereals/dates', 'mediterranean': 'winter wheat/olives/vines',
            'temperate': 'maize/soy/wheat', 'boreal': 'barley/hay', 'arctic_tundra': 'none',
            'alpine': 'hay meadow/potato', 'wetland': 'rice'}.get(biome['id'], 'unknown')


CDL_NAMES = {1: 'corn', 2: 'cotton', 3: 'rice', 4: 'sorghum', 5: 'soybeans', 21: 'barley', 23: 'spring_wheat',
             24: 'winter_wheat', 26: 'dbl_winter_wheat_soy', 27: 'rye', 28: 'oats', 36: 'alfalfa', 37: 'other_hay',
             61: 'fallow_idle', 176: 'grass_pasture', 69: 'grapes', 75: 'almonds', 204: 'pistachios'}

SOURCES = {
    'openstreetmap': {'license': 'ODbL-1.0', 'url': 'https://www.openstreetmap.org/copyright'},
    'esa_worldcover_2021': {'license': 'CC BY 4.0', 'url': 'https://esa-worldcover.org/en/data-access'},
    'koppen_geiger_beck_2023': {'license': 'CC BY 4.0', 'doi': '10.6084/m9.figshare.21789074.v2'},
    'meta_wri_chm_v2': {'license': 'CC BY 4.0', 'url': 'https://registry.opendata.aws/dataforgood-fb-forestsv2/'},
    'naip': {'license': 'public domain (USDA)'},
    'usda_cdl': {'license': 'public domain (USDA NASS)', 'status': 'used only when data/landuse/cdl_<scene>.json exists'},
    'esa_worldcereal': {'status': 'future work: global 10 m products are large tiled COGs; not bounded-fetched'},
    'mapspam_2020': {'status': 'future work: global 5-arcmin crop GeoTIFF bundles (~hundreds MB); prior text only'},
}
STANDARD_LIMITS = [
    'Rule-based classifier (no learned model): dry_grass vs soil vs sand from RGB alone is ambiguous where NIR is absent',
    'Ground under tree canopy is inferred forest_floor (imagery sees canopy, not ground)',
    'Hard argmax labels with ~1-2 px soft edges; genuine sub-pixel mixtures (sparse grass on soil) are not represented',
    'Tint calibration assumes sRGB-decoded imagery DN is proportional to albedo within a class; targets are plausible priors, not measurements',
    'Crop state is the imagery-observed state; expected_crop_state for the scene date is recorded for material-side retiming',
    'Row direction from per-field structure tensor; meaningful only where imagery resolves tillage/row texture (<~1 m)',
]


# ------------------------------------------------------------ benchmark
def _font(size):
    for f in ('C:/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/arial.ttf'):
        try:
            return ImageFont.truetype(f, size)
        except Exception:
            pass
    return ImageFont.load_default()


def thumb(arr, size):
    im = Image.fromarray(np.ascontiguousarray(arr[..., :3] if arr.ndim == 3 else arr))
    return im.resize((size, size), Image.LANCZOS if im.width > size else Image.NEAREST)


def contact_sheet(rows, path, tile=300):
    font, small = _font(18), _font(13)
    label_w = 230
    head = 70
    sheet = Image.new('RGB', (label_w + 4 * (tile + 10) + 10, head + len(rows) * (tile + 12) + 10), (24, 24, 28))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(('imagery', 'surface classes (argmax)', 'tint before smoothing', 'tint (edge-aware, final)')):
        d.text((label_w + 10 + i * (tile + 10), 8), t, fill=(230, 230, 230), font=font)
    x = label_w + 10
    for k, name in enumerate(sc.CLASSES):
        cx = 10 + (k % 8) * 150 + (0 if k < 8 else 0)
        cy = 34 + (k // 8) * 16
        d.rectangle([cx, cy, cx + 12, cy + 12], fill=tuple(int(v) for v in sc.CLASS_COLOURS[k]))
        d.text((cx + 16, cy - 1), name, fill=(220, 220, 220), font=small)
    for r, row in enumerate(rows):
        y = head + r * (tile + 12)
        d.text((10, y + 6), row['scene'], fill=(255, 255, 255), font=font)
        d.text((10, y + 32), 'biome: %s (%.2f)' % (row['biome'], row['conf']), fill=(200, 220, 255), font=small)
        for j, line in enumerate(row['lines'][:12]):
            d.text((10, y + 54 + 16 * j), line, fill=(200, 200, 200), font=small)
        for i, im in enumerate(row['images']):
            sheet.paste(thumb(im, tile), (x + i * (tile + 10), y))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def sheet_row(name, entry, tile=300):
    """Contact-sheet row rebuilt from the written rasters (no recomputation)."""
    imagery = entry.get('imagery_file')
    if imagery and (ROOT / imagery).exists():
        im = Image.open(ROOT / imagery).convert('RGB')
        im.thumbnail((1200, 1200))
        img = np.asarray(im)
    else:
        img = np.zeros((tile, tile, 3), np.uint8)
    ws = [np.asarray(Image.open(ROOT / entry['rasters']['weights%d' % i]['file'])) for i in range(4)]
    w = np.concatenate(ws, -1)
    labels = np.where(w.sum(-1, dtype=np.int32) > 0, w.argmax(-1), sc.EXCLUDED).astype(np.uint8)
    tint = np.asarray(Image.open(ROOT / entry['rasters']['tint']['file']))
    raw_f = entry.get('tint_unsmoothed_preview')
    raw = np.asarray(Image.open(ROOT / raw_f['file'])) if raw_f and (ROOT / raw_f['file']).exists() else np.zeros_like(tint)
    top = sorted(entry['class_fractions'].items(), key=lambda kv: -kv[1])
    lines = ['%s %.0f%%' % (k, 100 * v) for k, v in top[:6] if v > 0.005]
    if entry['landuse'].get('special_use'):
        lines.append('special: %s' % entry['landuse']['special_use'])
    lines.append('img %.1fm  nir:%s' % (entry['inputs_used'].get('imagery', {}).get('native_resolution_m', 0),
                                        'y' if 'nir' in entry['inputs_used'] else 'n'))
    return {'scene': name, 'biome': entry['biome']['id'], 'conf': entry['biome']['confidence'], 'lines': lines,
            'images': [img, sc.colour_map(labels), raw, tint]}


def run_benchmark(names, report_path, sheet_path, order=None, context=True, out_dir=None):
    report = {'schema_version': 1, 'generator': 'tools/prepare_surface_classes.py', 'scenes': {}}
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding='utf-8'))
        except Exception:
            pass
    report['prepared_utc'] = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    for name in names:
        path = ROOT / 'data/scenes' / (name + '.json')
        if not path.exists():
            report['scenes'][name] = {'status': 'missing_scene'}
            continue
        print('==', name, flush=True)
        try:
            key, extra = prepare(path, context=context, out_dir=out_dir)
        except Exception as error:
            import traceback
            traceback.print_exc()
            report['scenes'][name] = {'status': 'error', 'error': type(error).__name__ + ': ' + str(error)[:300]}
            continue
        top = sorted(key['class_fractions'].items(), key=lambda kv: -kv[1])
        report['scenes'][name] = {
            'status': 'ok', 'derived_scene': rel(extra['scene']), 'parent_scene': key['parent_scene'],
            'parent_sha256': key['parent_sha256'], 'imagery_file': key['inputs_used'].get('imagery', {}).get('file'),
            'rasters': {'weights%d' % i: w for i, w in enumerate(key['weights'])} | {'aux': key['aux'], 'tint': key['tint']},
            'tint_unsmoothed_preview': extra.get('tint_raw_file'), 'segmentation': key['segmentation'], 'tint_model': key['tint_model'],
            'grid': key['grid'], 'biome': key['biome_detail'], 'volcanic': key['volcanic'], 'flatten': key['flatten'],
            'volcanic_evidence': key['volcanic_evidence'], 'class_fractions': key['class_fractions'],
            'dominant_classes': [k for k, v in top[:4] if v > 0.01], 'land_fraction': key['land_fraction'],
            'tint_calibration': {c['name']: c['tint_calibration'] for c in key['classes'] if 'tint_calibration' in c},
            'landuse': key['landuse'], 'transient_fractions': key['transient_fractions'],
            'clean_pixel_fraction': key['clean_pixel_fraction'],
            'timing': key['timing'], 'inputs_used': key['inputs_used'], 'inputs_missing': key['inputs_missing'],
            'limits': key['limitations']}
        if 'context' in extra:
            report['scenes'][name]['context'] = extra['context']
        print(json.dumps({'biome': key['biome'], 'top': top[:5], 'timing': key['timing']['total_s']}), flush=True)
        report_path.write_text(json.dumps(report, indent=1), encoding='utf-8')
        del extra
    report['contact_sheet'] = rel(sheet_path)
    report_path.write_text(json.dumps(report, indent=1), encoding='utf-8')
    order = order or (BENCHMARK + FARM_BENCHMARK)
    order = order + [n for n in report['scenes'] if n not in order]
    rows = [sheet_row(n, report['scenes'][n]) for n in order if report['scenes'].get(n, {}).get('status') == 'ok']
    contact_sheet(rows, sheet_path)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('scene', nargs='?', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--spacing', type=float)
    p.add_argument('--benchmark', action='store_true')
    p.add_argument('--farms', action='store_true', help='include farm benchmark scenes')
    p.add_argument('--only', nargs='*')
    p.add_argument('--no-context', action='store_true', help='skip the surroundings ring')
    p.add_argument('--out-dir', type=Path, help='directory for derived scenes (default: next to the parent)')
    p.add_argument('--report', type=Path, default=ROOT / 'reports/surface_classes_v3_prepare_v1.json')
    p.add_argument('--sheet', type=Path, default=ROOT / 'reports/screenshots/progress/surface_classes_v3_benchmark.png')
    a = p.parse_args()
    if a.benchmark:
        names = BENCHMARK + (FARM_BENCHMARK if a.farms else []) if a.only is None else a.only
        run_benchmark(names, a.report, a.sheet, context=not a.no_context, out_dir=a.out_dir)
    else:
        key, extra = prepare(a.scene, a.output, a.spacing, context=not a.no_context, out_dir=a.out_dir)
        print(json.dumps({'scene': str(extra['scene']), 'biome': key['biome_detail'], 'fractions': key['class_fractions'],
                          'timing': key['timing']}, indent=1))


if __name__ == '__main__':
    main()
