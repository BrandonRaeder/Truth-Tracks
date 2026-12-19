"""MIT. Prepare the wildlife layer (wildlife_v1) for a prepared scene: habitat raster + regional species selection + animal groups.

Usage: .venv/Scripts/python.exe tools/prepare_wildlife_v1.py <scene_name> [--scene-directory data/scenes] [--seed 7] [--plot]
       .venv/Scripts/python.exe tools/prepare_wildlife_v1.py <scene_name> --check      (is the prepared file still current?)

Output (the scene file is never modified):
  data/wildlife/<scene>_wildlife_v1.json      region, per-species priors resolved for this scene, groups, landing/thermal spots
  data/wildlife/<scene>_wildlife_v1_grid.bin  1 m raster, row 0 = south: float32 ground (max of rendered terrain, asphalt,
                                              sidewalk), float32 water level (NaN = dry), float32 obstacle top (building / tree
                                              crown tops, else ground), uint8 habitat code, uint8 flags
Nothing is keyed by scene or location: the species list comes from data/wildlife_v1/species_v1.json (priors by Natural
Earth continent / subregion / country, Koppen-Geiger class, habitat classes, proximity to people), and the habitat raster from
the scene's own layers (OSM land use / natural tags, GroundClassV3 surface classes, ESA WorldCover, buildings, roads, water).
Group counts are Poisson draws seeded by the scene name + species (deterministic); the runtime (Source/TruthTracks/
TruthWildlife.cpp) thins them by the activity factor at the clip's local solar hour / season.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

CATALOGUE = ROOT / 'data/wildlife_v1/species_v1.json'
OUT_DIR = ROOT / 'data/wildlife'
CELL = 1.0
HABITATS = ['none', 'building', 'carriageway', 'paved', 'urban_green', 'pasture', 'grassland', 'cropland', 'shrub', 'forest',
            'wetland', 'bare', 'beach', 'snow', 'water_shallow', 'water_deep', 'sea']
H = {n: i for i, n in enumerate(HABITATS)}
FLAG_BRIDGE, FLAG_TRUNK, FLAG_SHRUB, FLAG_CANOPY, FLAG_SIDEWALK = 1, 2, 4, 8, 16
SURFACE_V3 = ['grass', 'dry_grass', 'forest_floor', 'soil', 'sand', 'rock', 'snow_ice', 'gravel', 'asphalt', 'concrete', 'paving',
              'mud_wetland', 'crop_green', 'crop_bare', 'pasture', 'special']
WORLDCOVER = {10: 'forest', 20: 'shrub', 30: 'grassland', 40: 'cropland', 50: 'paved', 60: 'bare', 70: 'snow', 80: 'water_deep',
              90: 'wetland', 95: 'wetland', 100: 'grassland'}
# input keys whose content decides the prepared layer (offline staleness check; the runtime binds by scene name/origin)
INPUT_KEYS = ('origin', 'terrain', 'terrain_bathymetry', 'inland_bathymetry', 'terrain_grading', 'buildings', 'roads', 'road_surfaces',
              'inland_water', 'inland_water_v3', 'water_surfaces', 'landcover', 'landcover_raster', 'vegetation', 'canopy_trees_v1',
              'shrubs', 'ecology', 'ground_materials', 'placement_v5')
KOPPEN = None


def sha_bytes(b): return hashlib.sha256(b).hexdigest()


def hash01(*parts):
    """Deterministic uniform [0,1) from any parts (same as the runtime's group hash where used)."""
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], 'little') / 2 ** 64


class Rng:
    def __init__(self, *seed): self.r = np.random.default_rng(int.from_bytes(hashlib.sha256('|'.join(map(str, seed)).encode()).digest()[:8], 'little'))
    def u(self, a=0., b=1.): return float(self.r.uniform(a, b))
    def choice(self, n, p): return int(self.r.choice(n, p=p))
    def poisson(self, lam): return int(self.r.poisson(lam))


# ------------------------------------------------------------------------------------------------------------- region
def region_of(scene):
    from country_lookup_v1 import country_info
    from prepare_crowd_v1 import scene_climate, KOPPEN as K
    global KOPPEN
    KOPPEN = K
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    c = country_info(lat, lon) or {}
    clim = scene_climate(scene)
    return dict(latitude=lat, longitude=lon, hemisphere='north' if lat >= 0 else 'south', iso_a3=c.get('iso_a3'), country=c.get('name'),
                continent=c.get('continent'), subregion=c.get('subregion'), country_method=c.get('method'),
                koppen=(clim or {}).get('koppen_code'), climate=clim)


def region_keys(region):
    return [f"country:{region.get('iso_a3')}", f"subregion:{region.get('subregion')}", f"continent:{region.get('continent')}"]


def regional(mapping, region, default=None):
    """First match of country, subregion, continent in a {'country:XXX'|'subregion:..'|'continent:..': value} map."""
    if not mapping:
        return default
    for k in region_keys(region):
        if k in mapping:
            return mapping[k]
    return mapping.get('default', default)


def in_range(spec, region):
    r = spec.get('range') or {}
    cont, sub, iso = region.get('continent'), region.get('subregion'), region.get('iso_a3')
    if cont in (r.get('exclude_continents') or []) or sub in (r.get('exclude_subregions') or []) or iso in (r.get('exclude_countries') or []):
        return False, 'excluded region'
    inc = [r.get(k) for k in ('continents', 'subregions', 'countries') if r.get(k)]
    if inc and not (cont in (r.get('continents') or []) or sub in (r.get('subregions') or []) or iso in (r.get('countries') or [])):
        return False, 'outside range'
    kp = spec.get('koppen') or {}; code = region.get('koppen')
    if code:
        if kp.get('include') and code not in kp['include']:
            return False, f'climate {code} not in range'
        if code in (kp.get('exclude') or []):
            return False, f'climate {code} excluded'
    return True, 'in range'


def lat_weight(spec, lat):
    t = spec.get('abs_lat_weight')
    if not t:
        return 1.0
    a = abs(lat); xs = [p[0] for p in t]; ys = [p[1] for p in t]
    return float(np.interp(a, xs, ys))


# ------------------------------------------------------------------------------------------------------------- habitat raster
def _read_png(path):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(ROOT / path))


def _resample_north_up(arr, ext, g):
    """Nearest sample of a north-up raster covering ext (west/east/south/north) at the grid cell centres of g (north-up)."""
    Hs, Ws = arr.shape[:2]
    x = g.west + (np.arange(g.W) + .5) * g.cell; y = g.north - (np.arange(g.H) + .5) * g.cell
    j = np.clip(((x - ext['west_m']) / (ext['east_m'] - ext['west_m']) * Ws).astype(int), 0, Ws - 1)
    i = np.clip(((ext['north_m'] - y) / (ext['north_m'] - ext['south_m']) * Hs).astype(int), 0, Hs - 1)
    inside = ((x >= ext['west_m']) & (x <= ext['east_m']))[None, :] & ((y >= ext['south_m']) & (y <= ext['north_m']))[:, None]
    return arr[i][:, j], inside


def surface_dominant(scene, g):
    """Dominant GroundClassV3 class index per cell (-1 where no coverage)."""
    s = ((scene.get('ground_materials') or {}).get('surface_classes_v3') or {})
    if not s.get('weights'):
        return None
    ext = s['extent_m']; best = None; arg = None
    for f, w in enumerate(s['weights']):
        if not (ROOT / w['file']).exists():
            return None
        a, inside = _resample_north_up(_read_png(w['file']), ext, g)
        a = a.astype(np.int16)
        for c in range(4):
            v = np.where(inside, a[..., c], 0)
            if best is None:
                best = v.copy(); arg = np.zeros_like(v)
            else:
                m = v > best; best = np.where(m, v, best); arg = np.where(m, f * 4 + c, arg)
    return np.where(best > 0, arg, -1)


def worldcover(scene, g):
    lr = scene.get('landcover_raster') or {}
    if not lr.get('file') or not (ROOT / lr['file']).exists():
        return None
    a, inside = _resample_north_up(_read_png(lr['file']), lr, g)
    if a.ndim == 3:
        a = a[..., 0]
    return np.where(inside, a, 0)


def osm_landuse(scene, g):
    """Habitat code per cell from OSM landcover polygons (0 = none); later polygons win (small polygons drawn last)."""
    import shapely
    rules = [(('landuse', ('meadow', 'pasture', 'grass_pasture')), 'pasture'), (('landuse', ('farmland', 'orchard', 'vineyard', 'paddy', 'allotments', 'plant_nursery')), 'cropland'),
             (('landuse', ('forest',)), 'forest'), (('natural', ('wood',)), 'forest'), (('natural', ('scrub', 'heath')), 'shrub'),
             (('natural', ('grassland', 'fell', 'tundra')), 'grassland'), (('natural', ('wetland', 'marsh')), 'wetland'), (('wetland', None), 'wetland'),
             (('natural', ('beach', 'sand', 'dune')), 'beach'), (('natural', ('bare_rock', 'scree', 'shingle', 'rock')), 'bare'),
             (('natural', ('glacier',)), 'snow'), (('leisure', ('park', 'garden', 'pitch', 'golf_course', 'playground', 'dog_park')), 'urban_green'),
             (('landuse', ('grass', 'recreation_ground', 'village_green', 'cemetery')), 'urban_green'),
             (('landuse', ('residential', 'commercial', 'retail', 'industrial')), None)]
    shapes = []
    for lc in scene.get('landcover') or []:
        tags = lc.get('tags') or {}
        code = None
        for (k, vals), hab in rules:
            v = tags.get(k)
            if v is not None and (vals is None or v in vals):
                code = hab; break
        if not code or len(lc.get('footprint') or []) < 3:
            continue
        p = shapely.make_valid(shapely.Polygon(np.asarray(lc['footprint'], float)[:, :2]))
        if not p.is_empty:
            shapes.append((p.area, p, H[code]))
    shapes.sort(key=lambda s: -s[0])
    return g.rasterize(((p, c) for _, p, c in shapes), fill=0, dtype='uint8') if shapes else np.zeros((g.H, g.W), np.uint8)


ATTRACTOR_TAGS = {'landfill': (('landuse', ('landfill',)), ('amenity', ('waste_transfer_station', 'recycling'))),
                  'harbour': (('landuse', ('port', 'harbour')), ('industrial', ('port', 'shipyard')), ('harbour', None), ('leisure', ('marina',))),
                  'pier': (('man_made', ('pier', 'breakwater', 'groyne', 'quay')),),
                  'farmyard': (('landuse', ('farmyard',)),)}


def osm_attractor_masks(scene, g):
    """{name: bool raster} of mapped landfills, harbours / marinas, piers / breakwaters, farmyards (OSM landcover polygons)."""
    import shapely
    out = {}
    for lc in scene.get('landcover') or []:
        tags = lc.get('tags') or {}
        for name, rules in ATTRACTOR_TAGS.items():
            if any(tags.get(k) is not None and (vals is None or tags.get(k) in vals) for k, vals in rules) and len(lc.get('footprint') or []) >= 3:
                p = shapely.make_valid(shapely.Polygon(np.asarray(lc['footprint'], float)[:, :2]))
                if not p.is_empty:
                    out.setdefault(name, []).append(p.buffer(2.))
    return {k: g.rasterize(((p, 1) for p in v), fill=0, dtype='uint8').astype(bool) for k, v in out.items()}


def wire_spots(scene, L, rng, n=12):
    """Perch spots on overhead utility wires (scene key utilities, rendered by TruthUtilities.cpp): same geometry as the renderer
    (pole top = ground + height - 0.15 m, cables spread 1.6 m across the span, parabolic sag 4 sag t (1 - t), spans rendered only
    with >= 6.5 m clearance). [x, y, z, 4, bearing]: z = wire top, bearing of the wire (perched birds face across it)."""
    u = scene.get('utilities') or {}
    poles = {p['id']: p for p in u.get('poles') or []}
    g = L['g']; out = []

    def gz(x, y):
        i, j, ok = g.ij([[x, y]])
        return float(L['ground'][int(i[0]), int(j[0])]) if ok[0] else None
    cand = []
    for sp in u.get('spans') or []:
        a, b = poles.get(sp['a']), poles.get(sp['b'])
        if not a or not b:
            continue
        za, zb = gz(*a['position'][:2]), gz(*b['position'][:2])
        if za is None or zb is None:
            continue
        A = np.array([a['position'][0], a['position'][1], za + a['height_m'] - .15]); B = np.array([b['position'][0], b['position'][1], zb + b['height_m'] - .15])
        d = B[:2] - A[:2]; ln = float(np.hypot(*d))
        if ln < 5:
            continue
        D = d / ln; R = np.array([D[1], -D[0]])   # renderer 'Right' (UE y = -north) expressed in east / north
        nc = int(sp.get('cables', 1)); sag = float(sp.get('sag_m', .5))

        def at(c, t, A=A, B=B, R=R, nc=nc, sag=sag):
            off = 0. if nc == 1 else (c / (nc - 1) - .5) * 1.6
            p = A + (B - A) * t; p[:2] += R * off; p[2] -= 4 * sag * t * (1 - t); return p
        ok = True
        for c in range(nc):
            for t in np.linspace(0, 1, 9):
                q = at(c, t); z0 = gz(q[0], q[1])
                if z0 is None or q[2] - z0 < 6.5:
                    ok = False
        if ok:
            cand.append((at, nc, math.atan2(D[1], D[0])))
    for _ in range(n * 4):
        if len(out) >= n or not cand:
            break
        at, nc, brg = cand[min(len(cand) - 1, int(rng.u(0, len(cand))))]
        t = rng.u(.2, .8); c = min(nc - 1, int(rng.u(0, nc))); p = at(c, t)
        if any((p[0] - o[0]) ** 2 + (p[1] - o[1]) ** 2 < 36 for o in out):
            continue
        out.append([round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]) + .008, 3), 4, round(brg, 4)])
    return out


def tree_spots(L, rng, n=8, min_sep=15.):
    """Perch spots on tree crowns (local maxima of the crown-top raster over canopy cells, >= 4 m above ground) [x, y, z, 3]:
    z slightly below the crown top (birds sit in the outer twigs)."""
    from scipy import ndimage
    g = L['g']; out = []
    can = (L['flags'] & FLAG_CANOPY) > 0
    h = np.where(can, L['top'] - L['ground'], 0.)
    peak = can & (h >= 4.) & (L['top'] >= ndimage.maximum_filter(np.where(can, L['top'], -1e9), 5)) & ~L['edge'] & (L['hab'] != H['building'])
    ii, jj = np.nonzero(peak)
    if not len(ii):
        return out
    salt = rng.u()
    order = np.argsort([hash01('tree_spot', int(a), int(b), salt) for a, b in zip(ii, jj)])
    for k in order:
        if len(out) >= n:
            break
        i, j = ii[k], jj[k]; x = g.west + (j + .5) * g.cell; y = g.north - (i + .5) * g.cell
        if any((x - o[0]) ** 2 + (y - o[1]) ** 2 < min_sep ** 2 for o in out):
            continue
        out.append([round(float(x), 2), round(float(y), 2), round(float(L['top'][i, j]) - .3, 3), 3])
    return out


def sidewalk_heights(scene, m):
    g = m.g; rs = scene.get('road_surfaces') or {}; d = rs.get('sidewalk') or {}
    if not d.get('vertices'):
        return np.full((g.H, g.W), np.nan, np.float32)
    from scene_qa_v1 import tri_polys
    v = np.asarray(d['vertices'], float)
    if not d.get('baked_terrain_height'):
        v[:, 2] = m.bilinear(v[:, :2])
    polys, z = tri_polys(v, d['triangles'])
    return g.rasterize(zip(polys, z), fill=np.nan, dtype='float32')


def coastal_mask(scene, g):
    ws = scene.get('water_surfaces') or {}
    if not ws.get('vertices'):
        return np.zeros((g.H, g.W), bool)
    from scene_qa_v1 import tri_polys
    polys, z = tri_polys(np.asarray(ws['vertices'], float), ws['triangles'])
    return g.rasterize(((p, 1) for p in polys), fill=0, dtype='uint8').astype(bool)


def crowd_walkways(scene, path, g):
    """Mask of crowd walkway corridors (data/crowds/<scene>_crowd_v1.json, tools/prepare_crowd_v1.py) weighted by edge use:
    edges with weight >= the median, buffered 2 m. None without a crowd layer."""
    import shapely
    f = ROOT / 'data/crowds' / f'{Path(path).stem}_crowd_v1.json'
    if not f.is_file():
        return None
    c = json.loads(f.read_text()); nodes = np.asarray(c['nodes'], float); w = np.asarray(c.get('edge_weights') or [1] * len(c['edges']), float)
    keep = w >= np.median(w)
    lines = [shapely.LineString([nodes[e[0]], nodes[e[1]]]).buffer(2.) for e, k in zip(c['edges'], keep) if k and e[2] != 4]   # not crossings
    return g.rasterize(((p, 1) for p in lines), fill=0, dtype='uint8').astype(bool)[:, :] if lines else None


def habitat(scene, path, log=print):
    """Habitat raster + support layers (north-up arrays on the SceneModel grid)."""
    from scipy import ndimage
    from scene_qa_v1 import SceneModel, crown_grid
    from benchmark_views import vegetation_obstacles
    t0 = time.time()
    m = SceneModel(scene, path, cell=CELL); g = m.g
    log(f'  scene model {g.W}x{g.H} ({time.time() - t0:.1f}s)')
    ground = m.surface(m.gxy).reshape(g.H, g.W).astype(np.float32)
    sw = sidewalk_heights(scene, m)
    ground = np.where(np.isfinite(sw), np.maximum(ground, sw), ground).astype(np.float32)
    level = np.where(m.wet, m.level, np.nan).astype(np.float32)
    depth = np.where(m.wet, m.depth, 0.)
    bld = m.bld_id > 0
    hab = np.full((g.H, g.W), H['grassland'], np.uint8)
    # base: WorldCover, then GroundClassV3 dominant class, then OSM land use / natural polygons
    wc = worldcover(scene, g)
    if wc is not None:
        for code, name in WORLDCOVER.items():
            if name in ('water_deep',):
                continue
            hab[wc == code] = H[name]
    dom = surface_dominant(scene, g)
    if dom is not None:
        sm = {'grass': 'grassland', 'dry_grass': 'grassland', 'forest_floor': 'forest', 'soil': 'bare', 'sand': 'bare', 'rock': 'bare', 'snow_ice': 'snow',
              'gravel': 'bare', 'asphalt': 'paved', 'concrete': 'paved', 'paving': 'paved', 'mud_wetland': 'wetland', 'crop_green': 'cropland',
              'crop_bare': 'cropland', 'pasture': 'pasture', 'special': 'bare'}
        for k, name in enumerate(SURFACE_V3):
            hab[dom == k] = H[sm[name]]
    osm = osm_landuse(scene, g)
    hab = np.where(osm > 0, osm, hab).astype(np.uint8)
    # trees / shrubs: crown tops (flight clearance), trunk + shrub obstacles (ground animals)
    flags = np.zeros((g.H, g.W), np.uint8)
    rows = vegetation_obstacles(scene)
    top = np.where(bld, np.nan_to_num(m.bld_top, nan=0.), ground).astype(np.float32)
    if len(rows):
        lo, hi = crown_grid(m)
        canopy = np.isfinite(hi) & (hi > ground + 2.5)
        top = np.where(np.isfinite(hi), np.maximum(top, hi), top).astype(np.float32)
        flags |= np.where(canopy, FLAG_CANOPY, 0).astype(np.uint8)
        trunk = rows[rows[:, 2] > 0]; shrub = rows[rows[:, 2] <= 0]
        for sel, flag, scale, pad in ((trunk, FLAG_TRUNK, 0., .35), (shrub, FLAG_SHRUB, .7, 0.)):
            if not len(sel):
                continue
            rad = np.where(scale > 0, sel[:, 3] * scale, sel[:, 2] + pad)
            i, j, ok = g.ij(sel[:, :2])
            for ii, jj, r, o in zip(i, j, rad, ok):
                if not o:
                    continue
                k = int(math.ceil(r / g.cell))
                ys, xs = np.mgrid[max(0, ii - k):min(g.H, ii + k + 1), max(0, jj - k):min(g.W, jj + k + 1)]
                d = np.hypot((ys - ii) * g.cell, (xs - jj) * g.cell)
                flags[ys[d <= r], xs[d <= r]] |= flag
        # urban street trees do not make a forest; dense crowns outside the built-up fabric do
        forest_like = ndimage.uniform_filter(canopy.astype(np.float32), 15) > .55
        hab = np.where(forest_like & np.isin(hab, [H['grassland'], H['shrub'], H['pasture']]), H['forest'], hab).astype(np.uint8)
    # street trees and street furniture (street_furniture_v1): trunks / posts are obstacles, crowns raise the flight floor
    sf = scene.get('street_furniture_v1') or {}
    pts = []
    for grp in (sf.get('street_trees') or {}).get('groups') or []:
        if (ROOT / grp['file']).is_file():
            a = np.frombuffer((ROOT / grp['file']).read_bytes(), '<f4').reshape(-1, int(grp['stride'])).astype(float)
            for e, n, _z, _yaw, h, cd in a[:, :6]:
                pts.append((e, n, .35, max(.5, cd / 2), h))
    for x, y, r in sf.get('obstacles') or []:
        pts.append((x, y, r + .12, 0., 0.))
    for e, n, tr, cr, h in pts:
        i0, j0, ok = g.ij([[e, n]])
        if not ok[0]:
            continue
        i0, j0 = int(i0[0]), int(j0[0]); k = int(math.ceil(max(tr, cr) / g.cell)) + 1
        ys, xs = np.mgrid[max(0, i0 - k):min(g.H, i0 + k + 1), max(0, j0 - k):min(g.W, j0 + k + 1)]
        cx = g.west + (xs + .5) * g.cell; cy = g.north - (ys + .5) * g.cell; dd = np.hypot(cx - e, cy - n)
        tm = dd <= tr; flags[ys[tm], xs[tm]] |= FLAG_TRUNK
        if h > 0:
            cm = dd <= cr; top[ys[cm], xs[cm]] = np.maximum(top[ys[cm], xs[cm]], ground[ys[cm], xs[cm]] + h)
            flags[ys[cm], xs[cm]] |= np.uint8(FLAG_CANOPY)
    # proximity to people: building fraction within ~120 m
    k = int(round(240 / g.cell)) | 1
    urban = ndimage.uniform_filter(bld.astype(np.float32), size=min(k, 2 * (min(g.H, g.W) // 2) - 1), mode='nearest')
    hab = np.where((urban > .08) & np.isin(hab, [H['grassland'], H['pasture'], H['shrub']]), H['urban_green'], hab).astype(np.uint8)
    # hard layers
    coast = coastal_mask(scene, g) & m.wet
    sand_like = (hab == H['bare']) & (dom == SURFACE_V3.index('sand')) if dom is not None else (osm == H['beach'])
    if coast.any():
        dsea = ndimage.distance_transform_edt(~coast) * g.cell
        hab = np.where(sand_like & (dsea < 60), H['beach'], hab).astype(np.uint8)
    hab = np.where(m.sidewalk, H['paved'], hab).astype(np.uint8)
    flags |= np.where(m.sidewalk, FLAG_SIDEWALK, 0).astype(np.uint8)
    hab = np.where(m.asphalt & ~m.bridge, H['carriageway'], hab).astype(np.uint8)
    hab = np.where(m.asphalt & m.bridge, H['carriageway'], hab).astype(np.uint8)
    flags |= np.where(m.bridge, FLAG_BRIDGE, 0).astype(np.uint8)
    wet = m.wet & ~(m.asphalt & m.bridge)
    hab = np.where(wet & (depth <= .45), H['water_shallow'], hab).astype(np.uint8)
    hab = np.where(wet & (depth > .45), H['water_deep'], hab).astype(np.uint8)
    hab = np.where(coast & (depth > .45), H['sea'], hab).astype(np.uint8)
    hab = np.where(bld, H['building'], hab).astype(np.uint8)
    # scene edge margin: nothing is placed within 8 m of the core edge
    edge = np.zeros_like(bld); e = int(8 / g.cell); edge[:e] = edge[-e:] = True; edge[:, :e] = edge[:, -e:] = True
    attract = osm_attractor_masks(scene, g)
    walk = crowd_walkways(scene, path, g)
    log(f'  habitat raster done ({time.time() - t0:.1f}s)')
    return dict(attract=attract, scene=scene, walk=walk, m=m, g=g, ground=ground, level=level, depth=depth.astype(np.float32), top=top, hab=hab, flags=flags, urban=urban.astype(np.float32), edge=edge)


# ------------------------------------------------------------------------------------------------------------- species
def soft_window(x, lo, hi, soft=.4):
    """1 inside [lo, hi], smooth falloff outside (relative width soft)."""
    a = np.clip((x - lo * (1 - soft)) / max(lo * soft, 1e-4), 0, 1) if lo > 0 else np.ones_like(x)
    b = np.clip(((hi + .05) - x) / .05, 0, 1) if hi < 1 else np.ones_like(x)
    return a * b


def suitability(spec, L):
    from scipy import ndimage
    hab, g = L['hab'], L['g']
    w = np.zeros(len(HABITATS), np.float32)
    for k, v in (spec.get('habitat') or {}).items():
        w[H[k]] = v
    s = w[hab]
    s = s * np.where(L['edge'], 0, 1) * np.where(L['flags'] & (FLAG_TRUNK | FLAG_SHRUB), 0, 1)
    lo, hi = spec.get('urban_index', [0, 1])
    s = s * soft_window(L['urban'], lo, hi)
    nw = spec.get('needs_water')
    if nw:
        kinds = np.isin(hab, [H[k] for k in nw['kinds']])
        lab, n = ndimage.label(kinds)
        if n:
            area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * g.cell ** 2
            big = np.zeros(n + 1, bool); big[1:] = area >= nw.get('min_area_m2', 0); kinds = big[lab]
        d = ndimage.distance_transform_edt(~kinds) * g.cell if kinds.any() else np.full(hab.shape, np.inf)
        ok = d <= max(nw.get('within_m', 0), 1.5)
        if not kinds.any() and nw.get('else_kinds'):
            alt = np.isin(hab, [H[k] for k in nw['else_kinds']]); lab, n = ndimage.label(alt)
            if n:
                area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * g.cell ** 2
                big = np.zeros(n + 1, bool); big[1:] = area >= nw.get('else_min_area_m2', 0); alt = big[lab]
            if alt.any():
                d2 = ndimage.distance_transform_edt(~alt) * g.cell
                s = s * np.where(d2 <= nw.get('within_m', 0), nw.get('else_factor', .3), 0)
            else:
                s = s * 0
        else:
            s = s * ok
    at = spec.get('osm_attractors')
    if at and L.get('attract'):
        # places that concentrate a species (gulls: landfills, harbours, piers, fish quays): boost within_m of the mapped polygons
        m = np.zeros(hab.shape, bool)
        for key in at['tags']:
            if key in L['attract']:
                m |= L['attract'][key]
        if m.any():
            d = ndimage.distance_transform_edt(~m) * g.cell
            s = s * np.where(d <= at.get('within_m', 250), at.get('boost', 3.), 1.)
    ns = spec.get('near_sidewalk')
    if ns:
        # where people walk: the scene's crowd walkway graph when one is prepared (busy edges), else rendered sidewalks
        sw = L['walk'] if L.get('walk') is not None and L['walk'].any() else (L['flags'] & FLAG_SIDEWALK) > 0
        d = ndimage.distance_transform_edt(~sw) * g.cell if sw.any() else np.full(hab.shape, np.inf)
        s = s * np.where(d <= ns['within_m'], 1, ns.get('else_factor', .3))
    ne = spec.get('needs_edge')
    if ne:
        f = hab == H['forest']
        d = ndimage.distance_transform_edt(~f) * g.cell if f.any() else np.full(hab.shape, np.inf)
        s = s * np.where(d <= ne['forest_within_m'], 1, ne.get('else_factor', .3))
    return s.astype(np.float32)


def resolve_variants(spec, region):
    v = dict(spec.get('variants') or {})
    rv = regional(spec.get('regional_variants'), region)
    if rv:
        v = dict(rv)
    tot = sum(v.values()) or 1
    return {k: round(x / tot, 4) for k, x in v.items()}


def model_for(spec, region):
    zm = spec.get('zebu_model')
    if zm and any(k in zm['where'] for k in region_keys(region)):
        return zm['model'], spec['model']
    return spec['model'], spec.get('fallback_model')


def place_groups(key, spec, s, L, region, scene_name, seed, log):
    """Poisson group count from suitable area; homes sampled by suitability on connected allowed patches."""
    from scipy import ndimage
    g = L['g']
    area_km2 = float(s.sum()) * g.cell ** 2 / 1e6
    rw = regional(spec.get('regional_weight'), region, 1.0)
    lam = spec['density_groups_per_km2'] * area_km2 * rw * lat_weight(spec, region['latitude'])
    rng = Rng('wildlife_v1', scene_name, key, seed)
    n = min(rng.poisson(lam), spec.get('max_groups', 4))
    if n == 0 and spec.get('min_groups_if_possible') and area_km2 > .05:
        n = spec['min_groups_if_possible']
    groups = []
    if n == 0:
        return groups, dict(expected=round(lam, 3), suitable_km2=round(area_km2, 4), regional_weight=rw)
    flat = s.ravel(); tot = flat.sum()
    lab, _ = ndimage.label(s > .05)
    used = np.zeros_like(s, bool)
    for k in range(n * 6):
        if len(groups) >= n:
            break
        p = np.where(used.ravel(), 0, flat); pt = p.sum()
        if pt <= 0:
            break
        idx = rng.choice(len(p), p / pt)
        i, j = divmod(idx, g.W)
        lo, hi = spec['group_size']; size = int(round(math.exp(rng.u(math.log(lo), math.log(hi + .999))) - .499)); size = max(lo, min(hi, size))
        patch = lab == lab[i, j]
        patch_area = float(patch.sum()) * g.cell ** 2
        need = size * (12 if spec['behaviour'] in ('herd',) and spec['label_class'] not in ('sheep', 'goat') else 3)
        if patch_area < need:
            used |= patch; continue
        x = g.west + (j + .5) * g.cell; y = g.north - (i + .5) * g.cell
        # keep groups apart (no two herds/flocks of one species on top of each other)
        sep = 60 if spec['behaviour'] == 'herd' else 25
        ys, xs = np.ogrid[:g.H, :g.W]
        used |= ((ys - i) ** 2 + (xs - j) ** 2) * g.cell ** 2 < sep ** 2
        groups.append(dict(home=[round(x, 2), round(y, 2)], size=size, patch_area_m2=round(patch_area, 1), suitability=round(float(s[i, j]), 3)))
    return groups, dict(expected=round(lam, 3), suitable_km2=round(area_km2, 4), regional_weight=rw)


def spots_for(spec, s, L, rng, n=24, min_sep=12.):
    """Landing / resting spots for birds (xy, z, kind: 0 ground, 1 water surface): suitability-weighted, spread out."""
    from scipy import ndimage
    g = L['g']; out = []
    # spots only where the bird has room: >= 50 % suitable cells within ~2.5 m and a connected patch >= 40 m2
    ok = s > .05
    room = ndimage.uniform_filter(ok.astype(np.float32), 5) >= .5
    lab, nlab = ndimage.label(ok)   # (was `n`: overwrote the spot count with the patch count)
    if nlab:
        area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1)) * g.cell ** 2
        big = np.zeros(nlab + 1, bool); big[1:] = area >= 40; room &= big[lab]
    flat = np.where(room, s, 0).ravel()
    if flat.sum() <= 0:
        return out
    p = flat / flat.sum()
    for _ in range(n * 8):
        if len(out) >= n:
            break
        idx = rng.choice(len(p), p); i, j = divmod(idx, g.W)
        x = g.west + (j + .5) * g.cell; y = g.north - (i + .5) * g.cell
        if any((x - o[0]) ** 2 + (y - o[1]) ** 2 < min_sep ** 2 for o in out):
            continue
        water = L['hab'][i, j] in (H['water_deep'], H['sea'], H['water_shallow']) and np.isfinite(L['level'][i, j]) and L['depth'][i, j] >= .3   # swimmable (FSim::WaterOk)
        z = float(L['level'][i, j]) if water else float(L['ground'][i, j])
        out.append([round(x, 2), round(y, 2), round(z, 3), 1 if water else 0])
    return out


def thermals_for(L, rng, n=4):
    """Thermal centres for soaring birds over open, dry ground (not water, not dense forest)."""
    g = L['g']; hab = L['hab']
    warm = {'bare': 2., 'paved': 1.6, 'cropland': 1.4, 'beach': 1.4, 'grassland': 1., 'pasture': 1., 'shrub': 1., 'urban_green': .7}   # dry / dark ground heats faster
    s = np.zeros(hab.shape, np.float64)
    for k, w in warm.items():
        s[hab == H[k]] = w
    s *= ~L['edge']
    if s.sum() <= 0:
        s = (~L['edge']).astype(np.float64)
    p = s.ravel() / s.sum(); out = []
    for _ in range(n * 6):
        if len(out) >= n:
            break
        idx = rng.choice(len(p), p); i, j = divmod(idx, g.W)
        x = g.west + (j + .5) * g.cell; y = g.north - (i + .5) * g.cell
        if any((x - o[0]) ** 2 + (y - o[1]) ** 2 < 150 ** 2 for o in out):
            continue
        out.append([round(x, 2), round(y, 2), round(float(L['ground'][i, j]), 2)])
    return out


# ------------------------------------------------------------------------------------------------------------- main
def input_hashes(scene):
    from scene_io_v1 import key_hashes
    return key_hashes(scene, [k for k in INPUT_KEYS if k in scene])


def write_grid(L, path):
    """Little-endian layers, row 0 = SOUTH (flip of the north-up SceneModel grid)."""
    buf = io.BytesIO()
    for name, dt in (('ground', '<f4'), ('level', '<f4'), ('top', '<f4'), ('hab', 'u1'), ('flags', 'u1')):
        buf.write(np.ascontiguousarray(L[name][::-1]).astype(dt).tobytes())
    b = buf.getvalue(); path.write_bytes(b)
    return sha_bytes(b), len(b)


def prepare(scene_name, scene_dir, seed=7, log=print, plot=False):
    path = Path(scene_dir) / f'{scene_name}.json'
    raw = path.read_bytes(); scene = json.loads(raw)
    cat = json.loads(CATALOGUE.read_text(encoding='utf-8'))
    region = region_of(scene)
    log(f"{scene_name}: {region['country']} ({region['iso_a3']}, {region['subregion']}, {region['continent']}), Koppen {region['koppen']}")
    L = habitat(scene, path, log)
    g = L['g']
    counts = {n: int((L['hab'] == i).sum()) for i, n in enumerate(HABITATS)}
    species_out, groups, decisions = {}, [], {}
    for key, spec in cat['species'].items():
        ok, why = in_range(spec, region)
        if not ok:
            decisions[key] = dict(present=False, reason=why); continue
        model, fallback = model_for(spec, region)
        entry = dict(label_class=spec['label_class'], model=model, fallback_model=fallback, behaviour=spec['behaviour'], activity=spec.get('activity', 'diurnal'),
                     season=spec.get('season'), scale=spec.get('scale', [1, .05]), variants=resolve_variants(spec, region), variant_scale=spec.get('variant_scale', {}),
                     speeds_mps=spec.get('speeds_mps', {}), flee=spec.get('flee', {}), flight=spec.get('flight', {}), herd=spec.get('herd', {}), taxon=spec['taxon'],
                     habitat=spec.get('habitat', {}))
        if spec['behaviour'] == 'leash_dog':
            entry['owner_share'] = regional(spec.get('owner_share'), region, spec.get('owner_share', {}).get('default', .02))
            entry['leash'] = spec.get('leash', {})
            species_out[key] = entry; decisions[key] = dict(present=True, reason='leashed dogs follow crowd pedestrians (owner_share)', owner_share=entry['owner_share'])
            continue
        s = suitability(spec, L)
        gs, info = place_groups(key, spec, s, L, region, scene_name, seed, log)
        decisions[key] = dict(present=bool(gs), reason=why if gs else 'no suitable habitat sampled', groups=len(gs), **info)
        if not gs:
            continue
        rng = Rng('wildlife_v1_spots', scene_name, key, seed)
        if spec['behaviour'] in ('ground_flock_bird', 'coastal_bird', 'water_bird', 'wading_bird', 'formation_bird'):
            entry['spots'] = spots_for(spec, s, L, rng, n=28 if spec['behaviour'] != 'wading_bird' else 12, min_sep=10 if spec['label_class'] == 'bird' else 20)
        # perches (wildlife v2): tree crowns (kind 3) and overhead utility wires (kind 4) for species that use them
        if spec.get('tree_perch') and spec['behaviour'] in ('ground_flock_bird', 'coastal_bird'):
            entry['spots'] = entry.get('spots', []) + tree_spots(L, rng, n=max(2, int(round(28 * spec['tree_perch']))))
        if spec.get('wire_perch') and spec['behaviour'] in ('ground_flock_bird', 'aerial_hawker'):
            entry['spots'] = entry.get('spots', []) + wire_spots(L['scene'], L, rng, n=max(2, int(round(28 * spec['wire_perch']))))
        if spec['behaviour'] == 'soaring_bird':
            entry['thermals'] = thermals_for(L, rng, n=4)
        species_out[key] = entry
        for k, gr in enumerate(gs):
            gr.update(id=f'{key}_{k:02d}', species=key, activity_rank=round(hash01('wildlife_v1_active', scene_name, key, k, seed), 6))
            groups.append(gr)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grid_path = OUT_DIR / f'{scene_name}_wildlife_v1_grid.bin'
    gsha, gbytes = write_grid(L, grid_path)
    doc = dict(schema_version=1, model='wildlife_v1',
               scene=dict(name=scene_name, file=path.relative_to(ROOT).as_posix(), sha256=sha_bytes(raw), origin=scene['origin'], input_keys_sha256=input_hashes(scene)),
               generator=dict(file='tools/prepare_wildlife_v1.py', sha256=sha_bytes((ROOT / 'tools/prepare_wildlife_v1.py').read_bytes()),
                              catalogue=dict(file=CATALOGUE.relative_to(ROOT).as_posix(), sha256=sha_bytes(CATALOGUE.read_bytes())), seed=seed),
               region={k: v for k, v in region.items() if k != 'climate'}, climate=region.get('climate'),
               grid=dict(file=grid_path.relative_to(ROOT).as_posix(), sha256=gsha, bytes=gbytes, x0=round(g.west, 4), y0=round(g.north - g.H * g.cell, 4),
                         cell_m=g.cell, width=g.W, height=g.H, layers=['ground_f32', 'water_level_f32_nan_dry', 'obstacle_top_f32', 'habitat_u8', 'flags_u8'],
                         row_order='row 0 = south, column 0 = west; cell (i,j) centre = (x0 + (i+.5) cell, y0 + (j+.5) cell)',
                         habitat_codes=HABITATS, flags=dict(bridge=FLAG_BRIDGE, trunk=FLAG_TRUNK, shrub=FLAG_SHRUB, canopy=FLAG_CANOPY, sidewalk=FLAG_SIDEWALK)),
               habitat_cells=counts, species=species_out, groups=groups, decisions=decisions,
               limitations=['Presence and counts are regional/habitat priors, not surveys; group counts are Poisson draws.',
                            'Birds land on ground, water, flat roofs (view focus), tree crowns and mapped / inferred utility wires; no facade ledges.',
                            'Habitat raster at 1 m from OSM tags, GroundClassV3, WorldCover; unmapped fences/walls are not barriers.',
                            'Leashed dogs follow crowd pedestrians (needs a crowd layer); free-roaming dogs and other animals avoid carriageways entirely.'])
    out = OUT_DIR / f'{scene_name}_wildlife_v1.json'
    out.write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8')
    log(f'  wrote {out.relative_to(ROOT)}: {len(groups)} groups, species ' + ', '.join(f"{k}:{decisions[k].get('groups', '-')}" for k in species_out))
    if plot:
        debug_plot(L, doc, OUT_DIR / f'{scene_name}_wildlife_v1.png')
    return doc


def debug_plot(L, doc, path):
    from PIL import Image
    pal = np.array([[0, 0, 0], [60, 60, 60], [120, 60, 120], [200, 170, 200], [120, 200, 90], [170, 230, 90], [200, 210, 120], [230, 200, 60], [110, 140, 60],
                    [30, 100, 40], [80, 150, 150], [170, 150, 120], [240, 225, 170], [250, 250, 250], [120, 190, 240], [40, 100, 200], [10, 40, 140]], np.uint8)
    img = pal[L['hab']]
    g = L['g']
    for gr in doc['groups']:
        x, y = gr['home']; j = int((x - g.west) / g.cell); i = int((g.north - y) / g.cell)
        img[max(0, i - 4):i + 5, max(0, j - 4):j + 5] = [255, 0, 0]
    Image.fromarray(img).save(path)


def check(scene_name, scene_dir):
    doc = json.loads((OUT_DIR / f'{scene_name}_wildlife_v1.json').read_text())
    scene = json.loads((Path(scene_dir) / f'{scene_name}.json').read_bytes())
    now = input_hashes(scene); was = doc['scene']['input_keys_sha256']
    stale = sorted(k for k in set(now) | set(was) if now.get(k) != was.get(k))
    print(json.dumps(dict(scene=scene_name, current=not stale, changed_keys=stale)))
    return not stale


def main():
    p = argparse.ArgumentParser(); p.add_argument('scene'); p.add_argument('--scene-directory', default=str(ROOT / 'data/scenes'))
    p.add_argument('--seed', type=int, default=7); p.add_argument('--plot', action='store_true'); p.add_argument('--check', action='store_true')
    a = p.parse_args()
    if a.check:
        raise SystemExit(0 if check(a.scene, a.scene_directory) else 1)
    prepare(a.scene, a.scene_directory, a.seed, plot=a.plot)


if __name__ == '__main__':
    main()
