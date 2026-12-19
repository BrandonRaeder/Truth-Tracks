"""MIT. Fine surrounding terrain v2: the ground of the whole building ring follows fine elevation, in every scene.

Why (2026-11-17, downtown Seattle demo build): outside the detailed core the display ground was the 60 m overview grid
whenever tools/prepare_elevation_collar.py refused the scene - every coast-cut land mesh ("constrained_boundary_pending"),
every non-US / Swiss / Spanish elevation source ("regional_elevation_pending") - and, where it did run, only to the core
edge + 600 m while surrounding buildings reach the feature radius (2-5 km). On hills the overview grid stands metres above
the real street level, so the ring's buildings were half buried in a smooth lumpy ground.

v2 replaces the land surface inside a square patch that covers the whole feature (building) ring:
  * any land domain: the patch is whatever the overview land mesh covers inside the square (coastlines and other cuts
    included); its outline, the core edge samples and the outer patch edge are kept vertex for vertex;
  * any elevation source the core itself uses (USGS 3DEP, swisstopo, IGN, the global baseline), acquired once for the patch;
    missing samples (open water) fall back to the previous surface instead of refusing the scene;
  * error-driven mesh: 60 m overview cells are split (30, 15, 7.5, 3.75 m, never below the source pixel) only where the
    two-triangle cell is off the fine surface by more than a tolerance, the tolerance is raised until the mesh fits the
    native loader budget (flat ground stays coarse, hills get the detail);
  * same vertical model as v1 (and tools/wetland_stage_surface.py): fine source minus origin and curvature, the small
    core-edge mismatch removed over 20 m, 180 m blend into the retained overview surface at the outer edge.
Nothing is specific to a place. The core, the water / seabed meshes and the terrain outside the patch are unchanged.

    python tools/terrain_collar_v2.py <scene.json> --output <scene.json> [--feature-radius-m 2000]
    python tools/terrain_collar_v2.py check <scene.json> [--reference <other scene with a 1 m core>]

Scene keys: surroundings.meshes.land (new file under data/surroundings/relief2_<key>/), surroundings.fine_elevation_collar
(v1-compatible fields + version 2, tolerance, leaf statistics), surroundings.fine_elevation_status (code fine_collar_v2).
Existing features (buildings / trees) are re-anchored with the v1 routine when the scene already has them; in a normal
location build this stage runs before the features are prepared, so they are fitted to the fine surface directly.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box
from shapely.geometry.polygon import orient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

OVERVIEW_M = 60.            # overview grid the patch is aligned to (surroundings.grid_spacing_m)
OUTER_BLEND_M = 180.        # v1 value; tools/wetland_stage_surface.py reads it from the record
CORE_BLEND_M = 20.
TOLERANCES_M = (.2, .3, .45, .7, 1., 1.5, 2.5, 4.)
VERTEX_BUDGET = 900000      # native loader: <= 1,000,000 vertices, <= 6,000,000 indices, <= 48 MiB (ContextMesh.h)
INDEX_BUDGET = 5700000
PIXEL_CAP = 2049


class CollarUnsupported(ValueError):
    """The scene cannot get a fine collar (the previous surface is kept)."""


def log(**row):
    print(json.dumps(row), flush=True)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- elevation source

def valid_elevation(values):
    """Usable samples of a source raster. Services mark gaps with NaN, huge sentinels or 0 and resample across them, so
    sentinel neighbours are dropped too; a thin rim next to valid data is refilled from the nearest valid sample (keeps
    the interpolation stencils at data edges, e.g. shorelines); wider gaps stay missing (NaN)."""
    from scipy.ndimage import binary_dilation, distance_transform_edt
    v = np.asarray(values, float)
    garbage = ~np.isfinite(v) | (np.abs(v) > 9000) | (v < -500)
    missing = binary_dilation(garbage, iterations=2) | (v == 0)
    out = np.where(missing, np.nan, v)
    if missing.any() and not missing.all():
        distance, index = distance_transform_edt(missing, return_indices=True)
        rim = missing & (distance <= 2.5)
        out[rim] = out[index[0][rim], index[1][rim]]
    return out


def us_sources(bbox, cache):
    """3DEP catalog items for the patch, finest grid first, coarser ones kept behind them so that ground outside the
    finest survey still has samples (the patch is larger than one lidar project; tools/prepare_rasters.py
    select_dem_sources keeps only the single finest spacing, which left holes). NAVD88 items only."""
    import urllib.parse
    from prepare_rasters import SERVICES, acquisition_time, catalog_date
    endpoint = SERVICES['dem']
    service_path, service_meta = cache.fetch(endpoint + '?f=json'); service = json.loads(service_path.read_bytes())
    params = {'f': 'json', 'geometry': ','.join(map(str, bbox)), 'geometryType': 'esriGeometryEnvelope', 'inSR': 4326,
              'spatialRel': 'esriSpatialRelIntersects', 'where': 'Category=1', 'outFields': '*', 'returnGeometry': 'false', 'resultRecordCount': 1000}
    url = endpoint + '/query?' + urllib.parse.urlencode(params)
    path, meta = cache.fetch(url); catalog = json.loads(path.read_bytes())
    if 'error' in catalog or catalog.get('exceededTransferLimit'):
        raise ValueError('DEM catalog is incomplete; no source selection published')
    items = [f['attributes'] for f in catalog.get('features', [])]
    items = [i for i in items if isinstance(i.get('LowPS'), (int, float)) and not isinstance(i['LowPS'], bool) and math.isfinite(i['LowPS']) and i['LowPS'] > 0
             and isinstance(i.get('OBJECTID'), int) and i.get('VerticalDatum') == 'North American Vertical Datum of 1988 (NAVD 88)']
    if not items:
        raise ValueError('No NAVD88 DEM source with a documented resolution')

    def order(item):
        acquired = acquisition_time(item); published = catalog_date(item.get('pubdate'))
        return (round(item['LowPS'], 1), acquired is None, -(acquired if acquired is not None else 0),
                -(published if published is not None else 0), -item['OBJECTID'])
    items.sort(key=order)
    maximum = int(service.get('maxMosaicImageCount') or 20)
    if len(items) > maximum:                    # keep the finest and the two broadest (seamless) fall-backs
        items = items[:maximum - 2] + items[-2:]
    return items[0]['LowPS'], items, {'catalog_query': url, 'catalog_sha256': meta['sha256'], 'service_sha256': service_meta['sha256'],
                                      'max_mosaic_image_count': maximum}


def patch_radius(scene, feature_radius_m):
    """Half-width of the replaced square: the building ring + the outer blend, on the overview grid, inside the context."""
    context = scene['surroundings']; step = float(context.get('grid_spacing_m') or OVERVIEW_M)
    core = max(map(abs, context['core_bounds_m']))
    want = max(float(feature_radius_m or 0), core + 420.) + OUTER_BLEND_M
    radius = math.ceil(want / step - 1e-9) * step
    limit = math.floor((context['radius_m'] - 2 * step) / step) * step
    return min(radius, limit), step


def acquire(scene, radius, cap=PIXEL_CAP, cache_gib=2):
    """Elevation evidence for the patch square from the source family of the core (as tools/context_elevation.py, any
    radius, missing samples allowed)."""
    from download_cache import DownloadCache
    from prepare_rasters import SERVICES, download
    from prepare_surroundings import raster_terrain
    from global_rasters import conus, download_global
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    reach = radius + 2 * OVERVIEW_M
    dy = reach / 111000; dx = dy / math.cos(math.radians(lat)); bbox = [lon - dx, lat - dy, lon + dx, lat + dy]
    profile = scene.get('raster_profile', {}).get('id')
    cache = DownloadCache(ROOT / 'data/cache/http', int(cache_gib * 1024**3))
    try:
        catalog = None
        if profile == 'swiss_open':
            from swiss_rasters import download_swiss, DATUM
            if scene['origin'].get('vertical_datum') != DATUM:
                raise CollarUnsupported('Swiss collar must share the core LN02 datum')
            path, metadata = download_swiss('dem', bbox, cap, cache); datum = DATUM
        elif scene.get('raster_profile', {}).get('regional_elevation', {}).get('id') == 'ign_mdt05_egm2008':
            from spain_elevation import download as download_ign
            path, metadata = download_ign(bbox, cap, cache); datum = metadata['vertical_datum']
            if datum != scene['origin'].get('vertical_datum'):
                raise CollarUnsupported('Spanish collar requires the aligned core datum')
        elif profile == 'global_baseline':
            path, metadata = download_global('dem', bbox, cap, cache); datum = metadata.get('vertical_datum')
            if not datum or datum != scene['origin'].get('vertical_datum'):
                raise CollarUnsupported('Global collar datum must explicitly match the core')
        elif conus(lat, lon) and scene['terrain']['dem_source'].get('provider') == SERVICES['dem']:
            if 'NAVD 88' not in scene['origin'].get('vertical_datum', ''):
                raise CollarUnsupported('US core origin must explicitly declare NAVD88 heights')
            spacing, selected, catalog = us_sources(bbox, cache)
            size = min(cap, max(257, math.ceil(2 * reach / spacing) + 1))
            mosaic = {'mosaicMethod': 'esriMosaicLockRaster', 'lockRasterIds': [s['OBJECTID'] for s in selected], 'mosaicOperation': 'MT_FIRST'}
            path, metadata = download('dem', bbox, size, cache, mosaic)
            datum = 'North American Vertical Datum of 1988 (NAVD 88)'
            metadata = {**metadata, 'selected_catalog_items': selected, 'nominal_source_spacing_m': spacing,
                        'vertical_datum': datum, 'source_selection': 'finest_first_with_coarser_fallbacks_v2'}
        else:
            raise CollarUnsupported('No elevation source family shared with the core')
        field, values = raster_terrain(path, metadata, lat, lon)
        valid = np.isfinite(valid_elevation(values))
        if valid.mean() < .02:
            raise CollarUnsupported('Collar elevation has no usable samples')
        if field['west_m'] > -radius or field['east_m'] < radius or field['south_m'] > -radius or field['north_m'] < radius:
            raise CollarUnsupported('Elevation pixel centres do not contain the patch')
        payload = Path(path).read_bytes(); sha = hashlib.sha256(payload).hexdigest()
        if sha != metadata['sha256'] or len(payload) > 64 * 1024**2:
            raise CollarUnsupported('Elevation file identity or bounded size check failed')
        folder = ROOT / 'data/surroundings' / ('elevation_' + sha[:20]); folder.mkdir(parents=True, exist_ok=True)
        output = folder / 'dem.tif'; output.write_bytes(payload)
        record = {'schema_version': 2, 'file': output.relative_to(ROOT).as_posix(), 'sha256': sha, 'bytes': len(payload),
                  'origin': scene['origin'], 'core_bounds_m': scene['surroundings']['core_bounds_m'], 'source_radius_m': reach,
                  'pixel_cap': cap, 'metadata': metadata, 'catalog': catalog, 'vertical_datum': datum,
                  'width': field['width'], 'height': field['height'],
                  'extent_m': {k: field[k] for k in ('west_m', 'east_m', 'south_m', 'north_m')},
                  'output_pixel_spacing_m': [(field['east_m'] - field['west_m']) / (field['width'] - 1),
                                             (field['north_m'] - field['south_m']) / (field['height'] - 1)],
                  'valid_share': float(valid.mean()),
                  'generator': 'tools/terrain_collar_v2.py', 'generator_sha256': digest(__file__),
                  'scope': 'Bounded source elevation only. Output sampling is not vertical accuracy or newly surveyed detail.'}
        (folder / 'provenance_v2.json').write_text(json.dumps(record, indent=2))
        return record
    finally:
        cache.close()


# ----------------------------------------------------------------------------------------------- surface model

class Surface:
    """Target height of the patch: fine source in the scene frame, tied to the core edge and blended into the previous
    display surface at the outer edge (and wherever the source has no sample)."""

    def __init__(self, scene, source, radius):
        from prepare_surroundings import raster_terrain
        from grade_roads import render_terrain
        from context_features import SurfaceSampler
        self.scene = scene; self.radius = radius; self.bounds = np.asarray(scene['surroundings']['core_bounds_m'], float)
        self.lat = scene['origin']['latitude']; self.origin = scene['origin']['altitude_m']
        self.fine, values = raster_terrain(ROOT / source['file'], source['metadata'], self.lat, scene['origin']['longitude'])
        self.fine['heights_m'] = valid_elevation(values).ravel()
        self.core = render_terrain(scene); self.core['heights_m'] = np.asarray(self.core['heights_m'], float)
        self.old = SurfaceSampler(scene)

    def source_height(self, p):
        from prepare_surroundings import curvature
        from refine_terrain_surface import terrain_heights
        return terrain_heights(self.fine, p) - self.origin - curvature(p, self.lat)

    def previous(self, p):
        """Previous display surface, with the nearest triangle for points that round onto an outline."""
        z = self.old.sample(p); bad = np.flatnonzero(~np.isfinite(z))
        if len(bad):
            points = shapely.points(p[bad]); near = self.old.tree.nearest(points); tri = self.old.triangles[near]
            q = shapely.get_coordinates(shapely.shortest_line(self.old.polygons[near], points))[0::2]
            d = q - tri[:, 0, :2]; a = tri[:, 1, :2] - tri[:, 0, :2]; c = tri[:, 2, :2] - tri[:, 0, :2]; den = a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0]
            u = (d[:, 0] * c[:, 1] - d[:, 1] * c[:, 0]) / den; v = (a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]) / den
            z[bad] = tri[:, 0, 2] + u * (tri[:, 1, 2] - tri[:, 0, 2]) + v * (tri[:, 2, 2] - tri[:, 0, 2])
        return z

    def height(self, p, need=None):
        """Final height at points p (N,2). need: optional mask of points that matter (others may return NaN)."""
        from refine_terrain_surface import terrain_heights
        p = np.asarray(p, float).reshape(-1, 2); need = np.ones(len(p), bool) if need is None else need
        edge = np.clip(p, self.bounds[:2], self.bounds[2:]); distance = np.abs(p - edge).max(axis=1)
        target = self.source_height(p)
        close = need & (distance < CORE_BLEND_M)
        if close.any():
            correction = terrain_heights(self.core, edge[close]) - self.source_height(edge[close])
            # no source sample right at the core edge: the core heights carry the surface alone there
            target[close] = np.where(np.isfinite(correction), target[close] + correction * (1 - smooth(distance[close] / CORE_BLEND_M)), np.nan)
        weight = smooth((self.radius - np.abs(p).max(axis=1)) / OUTER_BLEND_M)
        weight = np.where(np.isfinite(target), weight, 0.)
        z = np.where(weight >= 1, target, np.nan)
        mix = need & (weight < 1)
        if mix.any():
            old = self.previous(p[mix]); w = weight[mix]
            z[mix] = np.where(w > 0, old * (1 - w) + np.nan_to_num(target[mix]) * w, old)
        return z


# ----------------------------------------------------------------------------------------------- adaptive mesh

def cell_errors(Z, n):
    """Max |two-triangle cell surface - Z| per cell of n x n sample intervals (Z rows run south -> north, columns west -> east)."""
    H, W = Z.shape; cy, cx = (H - 1) // n, (W - 1) // n
    view = np.lib.stride_tricks.sliding_window_view(Z, (n + 1, n + 1))[::n, ::n][:cy, :cx]   # (cy, cx, n+1, n+1), [v, u]
    za = view[:, :, 0, 0]; zb = view[:, :, 0, n]; zc = view[:, :, n, n]; zd = view[:, :, n, 0]
    u = np.arange(n + 1) / n; U, V = np.meshgrid(u, u)                                         # U along x, V along y
    lower = U >= V                                                                            # triangle a-b-c (diagonal a-c)
    fit = np.where(lower, za[..., None, None] + U * (zb - za)[..., None, None] + V * (zc - zb)[..., None, None],
                   za[..., None, None] + V * (zd - za)[..., None, None] + U * (zc - zd)[..., None, None])
    return np.nanmax(np.abs(fit - view), axis=(2, 3))


def leaves(Z, levels, tolerance, active):
    """Quadtree leaves over the overview cells. Z: fine samples (south -> north rows), 2**levels intervals per overview
    cell; active: overview cells that carry land. Returns per level a boolean leaf mask."""
    alive = active.copy(); result = []
    for level in range(levels + 1):
        n = 2 ** (levels - level)
        if level == levels:
            result.append(alive); break
        split = alive & (cell_errors(Z, n) > tolerance)
        result.append(alive & ~split)
        alive = np.repeat(np.repeat(split, 2, axis=0), 2, axis=1)
    return result


def triangulate(domain, squares):
    """Triangles of the leaf squares clipped to the land domain (as prepare_surroundings.triangulate_context, mixed sizes)."""
    from prepare_surroundings import conform_edges
    from enrich_geography import parts
    x, y, s = squares; tiles = shapely.box(x, y, x + s, y + s); shapely.prepare(domain)
    full = shapely.covers(domain, tiles); partial = shapely.intersects(domain, tiles) & ~full
    a = np.column_stack((x[full], y[full])); size = s[full][:, None]
    b = a + size * [1, 0]; c = a + size * [1, 1]; d = a + size * [0, 1]
    triangles = [np.stack((a, b, c), axis=1).reshape(-1, 2), np.stack((a, c, d), axis=1).reshape(-1, 2)]
    for polygon in shapely.intersection(tiles[partial], domain):
        for piece in parts(polygon, 'Polygon'):
            if piece.area < 1e-7:
                continue
            for tri in shapely.constrained_delaunay_triangles(piece).geoms:
                triangles.append(np.asarray(orient(tri, 1).exterior.coords)[:3, :2])
    points = np.round(np.concatenate(triangles), 6)
    xy, inverse = np.unique(points, axis=0, return_inverse=True)
    return conform_edges(np.column_stack((xy, np.zeros(len(xy)))), inverse.reshape(-1, 3).astype(np.uint32))


def prepare(scene, source, feature_radius_m=None, reanchor_features=True):
    from prepare_elevation_collar import read_mesh, reanchor
    from prepare_surroundings import conform_edges, save_mesh
    t0 = time.time(); original = scene; scene = copy.deepcopy(scene); context = scene['surroundings']
    if source['origin'] != scene['origin'] or source['core_bounds_m'] != context['core_bounds_m'] or digest(ROOT / source['file']) != source['sha256']:
        raise ValueError('Elevation collar does not match the scene or its source file')
    radius, step = patch_radius(scene, feature_radius_m)
    extent = source['extent_m']
    radius = min(radius, math.floor(min(-extent['west_m'], extent['east_m'], -extent['south_m'], extent['north_m']) / step) * step)
    bounds = context['core_bounds_m']
    if radius - max(map(abs, bounds)) < OUTER_BLEND_M + step:
        raise CollarUnsupported('Source elevation is too narrow for a patch with an outer blend')
    old_v, old_f = read_mesh(context['meshes']['land'])
    tri = old_v[old_f, :2]
    inside = (np.abs(tri) <= radius + 1e-5).all(axis=(1, 2))
    outside = (np.abs(tri.mean(axis=1)) >= radius - 1e-5).any(axis=1)
    if np.any(~inside & ~outside):
        raise CollarUnsupported('Patch would cut an existing overview triangle')
    if not inside.any():
        raise CollarUnsupported('No land inside the patch')
    e1 = tri[inside, 1] - tri[inside, 0]; e2 = tri[inside, 2] - tri[inside, 0]; area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    domain = shapely.coverage_union_all(shapely.polygons(tri[inside][area > 1e-9]))
    square = box(-radius, -radius, radius, radius).difference(box(*bounds))
    land_share = domain.area / square.area
    # fine sample lattice on the overview grid: never finer than the source pixels
    pixel = max(source['output_pixel_spacing_m'])
    levels = int(np.clip(math.floor(math.log2(step / max(pixel, step / 16)) + 1e-9), 0, 4))
    if levels == 0:
        raise CollarUnsupported('Source elevation is not finer than the overview grid')
    n = 2 ** levels; cells = int(round(2 * radius / step)); fine = step / n
    surface = Surface(original, source, radius)
    axis = -radius + np.arange(cells * n + 1) * fine
    X, Y = np.meshgrid(axis, axis); P = np.column_stack((X.ravel(), Y.ravel()))
    # overview cells that carry land (the only ones meshed) and the samples that matter
    cx = -radius + np.arange(cells) * step; CX, CY = np.meshgrid(cx, cx)
    shapely.prepare(domain)
    active = shapely.intersects(domain, shapely.box(CX.ravel(), CY.ravel(), CX.ravel() + step, CY.ravel() + step)).reshape(cells, cells)
    need = np.zeros((cells * n + 1, cells * n + 1), bool)
    for dy in (0, 1):
        for dx in (0, 1):
            need[dy:dy + cells * n, dx:dx + cells * n] |= np.repeat(np.repeat(active, n, axis=0), n, axis=1)
    log(stage='sample fine surface', radius_m=radius, lattice_m=fine, samples=int(need.sum()), land_share=round(land_share, 4))
    Z = surface.height(P, need.ravel()).reshape(X.shape)
    # samples off the displayed land (water side of a shore cell, inside the core) take the nearest land value: they must
    # not drive the refinement and must not leave gaps in the error estimate
    on_land = need.ravel() & shapely.covers(domain, shapely.points(P)) & np.isfinite(Z.ravel())
    if not on_land.any():
        raise CollarUnsupported('No fine samples on the displayed land')
    from scipy.ndimage import distance_transform_edt
    nearest = distance_transform_edt(~on_land.reshape(Z.shape), return_distances=False, return_indices=True)
    Zl = Z[nearest[0], nearest[1]]
    outer_f = old_f[~inside]; chosen = None
    for tolerance in TOLERANCES_M:
        masks = leaves(Zl, levels, tolerance, active)
        count = sum(int(m.sum()) for m in masks)
        estimate = len(old_v) + int(count * 1.25) + 20000
        log(stage='refine', tolerance_m=tolerance, leaves=count, by_size_m={str(step / 2 ** k): int(m.sum()) for k, m in enumerate(masks)}, vertex_estimate=estimate)
        if estimate > VERTEX_BUDGET or count * 2 * 3 * 1.3 + outer_f.size > INDEX_BUDGET:
            continue
        xs, ys, ss = [], [], []
        for level, mask in enumerate(masks):
            size = step / 2 ** level; iy, ix = np.nonzero(mask)
            xs.append(-radius + ix * size); ys.append(-radius + iy * size); ss.append(np.full(len(ix), size))
        near_v, near_f = triangulate(domain, (np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)))
        log(stage='triangulated', vertices=len(near_v), triangles=len(near_f), seconds=round(time.time() - t0, 1))
        if len(near_v) + len(old_v) <= VERTEX_BUDGET + 60000 and near_f.size + outer_f.size <= INDEX_BUDGET + 200000:
            chosen = tolerance; break
    if chosen is None:
        raise CollarUnsupported('Fine collar exceeds the mesh budget at every tolerance')
    tolerance = chosen
    combined = np.vstack((near_v, old_v)); faces = np.vstack((near_f, outer_f + len(near_v)))
    xy, inverse = np.unique(np.round(combined[:, :2], 6), axis=0, return_inverse=True)
    faces = inverse[faces]; vertices = np.column_stack((xy, np.zeros(len(xy))))
    touching = np.isclose(np.abs(vertices[faces, :2]), radius, atol=1e-5, rtol=0).any(axis=(1, 2))
    ids, seam_inverse = np.unique(faces[touching], return_inverse=True)
    seam_v, seam_f = conform_edges(vertices[ids], seam_inverse.reshape(-1, 3))
    extra = seam_v[len(ids):]; remap = np.r_[ids, np.arange(len(vertices), len(vertices) + len(extra))]
    vertices = np.vstack((vertices, extra)); faces = np.vstack((faces[~touching], remap[seam_f])).astype(np.uint32)
    if len(vertices) > 1000000 or faces.size > 6000000:
        raise CollarUnsupported('Fine collar exceeds the native mesh limits')
    active_v = (np.abs(vertices[:, :2]) <= radius + 1e-5).all(axis=1)
    z = np.full(len(vertices), np.nan)
    z[inverse[len(near_v):]] = old_v[:, 2]                                 # retained far surface: unchanged heights
    z[active_v] = surface.height(vertices[active_v, :2])
    rest = ~np.isfinite(z)                                                 # seam fan centres outside the patch
    if rest.any():
        z[rest] = surface.previous(vertices[rest, :2])
    if not np.isfinite(z).all():
        raise ValueError('New collar lacks complete displayed / source height support')
    vertices[:, 2] = z
    # audit: the mesh against the fine surface it approximates, on the fine lattice (land samples inside the full-weight zone)
    probe = on_land & (np.abs(P).max(axis=1) < radius - OUTER_BLEND_M)
    sample = np.flatnonzero(probe)[::max(1, int(probe.sum() // 400000))]
    key = hashlib.sha256((source['sha256'] + context['meshes']['land']['sha256'] + str(radius) + str(tolerance) + digest(__file__)).encode()).hexdigest()[:20]
    folder = ROOT / 'data/surroundings' / ('relief2_' + key); folder.mkdir(parents=True, exist_ok=True)
    old_mesh = context['meshes']['land']
    context['meshes']['land'] = save_mesh(folder / 'land.bin', vertices, faces, np.zeros(len(vertices)))
    scene_new = scene
    from context_features import SurfaceSampler
    fit = SurfaceSampler(scene_new).sample(P[sample]) - Z.ravel()[sample]; fit = fit[np.isfinite(fit)]
    previous = surface.previous(P[sample]) - Z.ravel()[sample]; previous = previous[np.isfinite(previous)]
    audit = {'samples': int(len(fit)),
             'mesh_minus_fine_surface_m': {'p50_abs': float(np.median(np.abs(fit))), 'p99_abs': float(np.quantile(np.abs(fit), .99)), 'max_abs': float(np.abs(fit).max())},
             'previous_minus_fine_surface_m': {'p50': float(np.median(previous)), 'p50_abs': float(np.median(np.abs(previous))), 'p95_abs': float(np.quantile(np.abs(previous), .95)),
                                               'p99_abs': float(np.quantile(np.abs(previous), .99)), 'share_above_1m': float((previous > 1).mean()), 'share_above_2m': float((previous > 2).mean())}}
    context['fine_elevation_collar'] = {
        'version': 2, 'source': source, 'mesh_spacing_m': fine, 'automatic_mesh_spacing': True, 'patch_radius_m': float(radius),
        'outer_blend_m': OUTER_BLEND_M, 'core_offset_blend_m': CORE_BLEND_M, 'previous_land_mesh': old_mesh,
        'tolerance_m': tolerance, 'leaves_by_size_m': {str(step / 2 ** k): int(m.sum()) for k, m in enumerate(masks)},
        'land_share_of_patch': land_share, 'feature_radius_m': feature_radius_m, 'audit': audit,
        'generator': 'tools/terrain_collar_v2.py', 'generator_sha256': digest(__file__),
        'scope': 'Display collar over the whole surrounding-building ring, any land outline. Core, water, seabed and far surface retained; no new collision or simulation extent.'}
    context['fine_elevation_status'] = {
        'status': 'prepared', 'code': 'fine_collar_v2', 'message': 'Detailed surrounding terrain prepared for the whole building ring.',
        'mesh_spacing_m': fine, 'tolerance_m': tolerance, 'source_output_spacing_m': source['output_pixel_spacing_m'],
        'scope': 'Error-driven display collar; distant geometry remains the overview grid.'}
    if reanchor_features and 'features' in context:
        spec = context['features']
        if digest(ROOT / spec['file']) != spec['sha256']:
            raise ValueError('Original features identity mismatch')
        reanchor(scene, json.loads((ROOT / spec['file']).read_bytes()))
    log(stage='prepared', mesh=context['meshes']['land'], tolerance_m=tolerance, audit=audit, seconds=round(time.time() - t0, 1))
    return scene


def upgrade(scene, feature_radius_m=None, cache_gib=2, source=None, reanchor_features=True):
    """Transactional stage: returns the scene with a v2 collar, or with fine_elevation_status explaining why the previous
    surface was kept. Geometry / re-anchoring errors propagate (nothing half-updated is published)."""
    def retained(code, message, detail=None):
        result = copy.deepcopy(scene)
        result['surroundings']['fine_elevation_status'] = {'status': 'retained', 'code': code, 'message': message, 'detail': detail,
                                                           'existing_geometry_preserved': True, 'generator': 'tools/terrain_collar_v2.py'}
        return result
    context = scene.get('surroundings')
    if not context or context.get('fine_elevation_collar'):
        return scene
    radius, _ = patch_radius(scene, feature_radius_m)
    if source is None:
        try:
            source = acquire(scene, radius, cache_gib=cache_gib)
        except CollarUnsupported as error:
            return retained('source_unsupported', 'Coarse surroundings retained; no finer elevation of the core source family.', str(error))
        except (OSError, RuntimeError, ValueError) as error:
            return retained('source_unavailable', 'Coarse surroundings retained; finer elevation could not be acquired and validated.', f'{type(error).__name__}: {error}')
    try:
        return prepare(scene, source, feature_radius_m, reanchor_features)
    except CollarUnsupported as error:
        return retained('collar_budget_or_boundary', 'Coarse surroundings retained; the fine collar is not supported for this geometry or budget.', str(error))


# ----------------------------------------------------------------------------------------------- check

def check(scene, reference=None):
    """Mesh topology (no cracks inside the land outline, no inverted triangles) and, with a reference scene whose 1 m core
    lies inside this scene's ring, the display ground against that core's source elevation."""
    from prepare_elevation_collar import read_mesh
    from context_features import SurfaceSampler
    context = scene['surroundings']; vertices, faces = read_mesh(context['meshes']['land'])
    tri = vertices[faces]; a = tri[:, 1, :2] - tri[:, 0, :2]; b = tri[:, 2, :2] - tri[:, 0, :2]; cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    xy, inverse = np.unique(vertices[:, :2], axis=0, return_inverse=True); welded = inverse[faces[cross > 0]]
    edges = np.sort(np.vstack((welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]])), axis=1)
    codes = edges[:, 0].astype(np.uint64) * len(xy) + edges[:, 1]; _, counts = np.unique(codes, return_counts=True)
    report = {'vertices': int(len(vertices)), 'triangles': int(len(faces)), 'inverted_triangles': int((cross < 0).sum()),
              'degenerate_triangles': int((cross == 0).sum()), 'nonmanifold_edges': int((counts > 2).sum()), 'boundary_edges': int((counts == 1).sum()),
              'status': context.get('fine_elevation_status'), 'collar_audit': (context.get('fine_elevation_collar') or {}).get('audit')}
    report['passed'] = report['inverted_triangles'] == 0 and report['nonmanifold_edges'] == 0
    if reference is not None:
        t = reference['terrain']; o = reference['origin']; lat = scene['origin']['latitude']
        de = (o['longitude'] - scene['origin']['longitude']) * 111320. * math.cos(math.radians(lat)); dn = (o['latitude'] - lat) * 111132.
        z = np.asarray(t['heights_m'], float).reshape(t['height'], t['width'])[::5, ::5]
        xs = np.linspace(t['west_m'], t['east_m'], t['width'])[::5]; ys = np.linspace(t['north_m'], t['south_m'], t['height'])[::5]
        X, Y = np.meshgrid(xs, ys); p = np.column_stack((X.ravel() + de, Y.ravel() + dn))
        from prepare_surroundings import curvature
        truth = z.ravel() + o['altitude_m'] - scene['origin']['altitude_m'] - curvature(p, lat)
        shown = SurfaceSampler(scene).sample(p)
        water = [shapely.Polygon(np.asarray(q)[:, :2]) for q in reference.get('coast', {}).get('water_polygons', [])]
        ok = np.isfinite(shown) & (np.hypot(X.ravel(), Y.ravel()) < reference['radius_m'])
        if water:
            ok &= ~shapely.covers(shapely.union_all(water), shapely.points(np.column_stack((X.ravel(), Y.ravel()))))
        d = (shown - truth)[ok]
        report['reference'] = {'offset_m': [round(de), round(dn)], 'samples': int(ok.sum()), 'display_minus_reference_m': {
            'p50': float(np.median(d)), 'p50_abs': float(np.median(np.abs(d))), 'p95_abs': float(np.quantile(np.abs(d), .95)),
            'share_above_1m': float((d > 1).mean()), 'share_above_2m': float((d > 2).mean())}} if ok.any() else {'samples': 0}
    return report


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('scene', type=Path); p.add_argument('--reference', type=Path)
        a = p.parse_args()
        r = check(json.loads(a.scene.read_bytes()), json.loads(a.reference.read_bytes()) if a.reference else None)
        print(json.dumps(r, indent=1)); raise SystemExit(0 if r['passed'] else 1)
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path); p.add_argument('--output', type=Path)
    p.add_argument('--feature-radius-m', type=float, help='surrounding-building radius the collar must cover (default: core edge + 420 m)')
    p.add_argument('--cache-gib', type=float, default=2)
    p.add_argument('--no-reanchor', action='store_true', help='mesh only (diagnostics): do not refit existing surrounding buildings / trees')
    a = p.parse_args()
    result = upgrade(json.loads(a.scene.read_bytes()), a.feature_radius_m, a.cache_gib, reanchor_features=not a.no_reanchor)
    output = a.output or a.scene; temporary = output.with_suffix('.collar2.tmp')
    temporary.write_text(json.dumps(result, separators=(',', ':'))); temporary.replace(output)
    print(json.dumps(result.get('surroundings', {}).get('fine_elevation_status', {'status': 'unchanged'})), flush=True)
