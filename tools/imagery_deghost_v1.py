"""MIT. Imagery de-ghosting v1: remove baked-in vehicles, aircraft, trains, boats and ships from the scene's ortho imagery.

Real objects photographed into the aerial / satellite imagery (parked aircraft on aprons, ships and boats on water, cars,
trucks, buses and trains on roads, parking lots and rail) show up on the rendered ground or water as flat, UNLABELLED
"ghost" objects; a detector trained on the renders learns them as background. This module finds them generically and
fills the area with surface continued from its surroundings. Nothing here is site specific: every parameter comes from
OSM tags / polygons, the imagery's own GSD and statistics, and physical object-size priors (docs/IMAGERY_DEGHOST_V1.md).

Detection (classical, context constrained; no learned weights, so no model licence):
  1. Context raster: OSM water (natural=water, waterway areas, leisure=marina, ...), the scene's sea / inland water
     surfaces, united with / checked against ESA WorldCover class 80 (closes multipolygons cut by the extract, keeps
     islands out); aeroway (apron, taxiway, helipad, stands = parking_position / gate +-35 m); runway; parking
     (amenity=parking, aisles + one stall row each side); road (drivable highways by width / lanes); rail (tracks by
     loading gauge). Fallback for unmapped ground: grey, unbuilt, non-vegetated areas >= 1500 m2 are apron inside an
     aerodrome, else a paved yard admitting vehicles only (not on port / industrial / rail / military land). Buildings,
     piers / quays / breakwaters, jet bridges, construction sites and (for water) bridges are excluded. Every context
     admits only the classes that can be there; classes the GSD cannot resolve are disabled.
  2. Surface model. Land: directional line morphology - the brightest / darkest value a straight segment 1.25 x longer
     than the longest admitted single object keeps through a pixel (24 orientations): lanes, strips, kerbs and markings
     contain such segments and stay in the model, compact objects cannot. Water: local lower-quantile water colour
     (blocks >= 2 beams wide, objects are a minority of any block).
  3. Residual z-scores (log luminance, log chroma) against the larger of the context's MAD and a local low-quantile
     texture scale; absolute floors; hysteresis; thin (< 0.9 m) structures opened away; vegetation and a 1.5 m border
     around it never seed; seeds within max(8 m, 2 GSD) of a water edge are shore residue.
  4. Components are measured on their principal axes (length, width, aspect, fill) and matched against size priors
     (car, van/truck/bus, vehicle group, train, aircraft, boat, ship, vessel group) plus mirror symmetry, an aircraft
     planform test (thin fuselage x thin wing) and, for few-pixel hulls, contrast against the surrounding plain water.
     Dark-only residue is never an aircraft, ship or group. Failures are re-tested as their bright parts alone and as
     watershed parts; what still matches nothing is KEPT (markings, planters, unknown structures are never removed).
  5. Completion: grow into nearby residual support inside the body's oriented box, fill small holes, attach cast shadow
     blobs (within reach, no larger than the body); aircraft take their planform hull. Aircraft fragments within 6.5 m
     are reassembled and re-tested. Shadow-guided aircraft: the image's shadow azimuth is measured on mapped buildings;
     an aircraft-shaped dark blob marks an airframe displaced toward the sun, found by the offset that puts the most
     bright residual under the shadow's planform (white airframes over light concrete).
Inpainting (classical exemplar + gradient domain): touching objects are filled together, each region absorbing the
residual halo within 2 m. The exemplar comes from clean pixels of the same surface at the offset whose surrounding ring
matches best (slab joints, paint lines and water texture continue) and whose brightness matches the ring; then a
harmonic correction anchored on clean same-surface boundary pixels only removes the ring mismatch (no step, local mean
colour = surroundings). Regions without a clean exemplar are filled in ~8 m tiles (onion order); a tile with no source
at all gets a membrane around the median clean colour nearby.

Outputs (data/rasters/imagery_deghost_v1/, hash-named): cleaned core imagery (same size / format as the source), a
per-pixel removed-object mask (uint8 class code), an object list (class, footprint, heading, size, context) for a
later step that may place labelled 3D models there. The original imagery file is never modified (provenance).
Scene key `imagery_deghost_v1` (written only via tools/scene_io_v1.py). Readers: TruthTerrain.cpp (displayed photo),
prepare_surface_classes.load_imagery, prepare_aeroway_surfaces_v1 and the water tools via core_imagery_path().
Existing derived scenes keep their surface classes; their GroundClassV3 tint is patched under the removed footprints
(--patch-tint, class-aware push-pull from surrounding clean tint) so no ghost colour reaches the far-field tint.

    python tools/imagery_deghost_v1.py <scene.json> [--write] [--patch-tint] [--preview DIR] [--report R.json]
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import datetime as dt
import hashlib
import io
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
Image.MAX_IMAGE_PIXELS = None

SCHEMA = 2
KEY = 'imagery_deghost_v1'
OUT_DIR = ROOT / 'data/rasters/imagery_deghost_v1'

# ------------------------------------------------------------------------------------------------ priors / contexts
WATER, AEROWAY, RUNWAY, PARKING, ROAD, RAIL, YARD = 1, 2, 3, 4, 5, 6, 7
CTX = {WATER: 'water', AEROWAY: 'aeroway', RUNWAY: 'runway', PARKING: 'parking', ROAD: 'road', RAIL: 'rail', YARD: 'paved_yard'}
# Object body size priors (metres): length / width = extents along / across the principal axis, aspect = L / W.
# Ranges cover real fleets (smallest city car .. articulated bus; GA aircraft .. A380 span; dinghy .. ULCV).
# T = thickness: side of the largest square that fits inside the body (fuselage / wing root, beam, vehicle width; for packed
# vehicle rows one car length). The surface model's element only has to exceed T, not the object's length or span.
CLASSES = {
    'car':           dict(code=1, T=2.2, L=(3.0, 6.4), W=(1.4, 2.7), aspect=(1.3, 3.8), fill=.45),
    'van_truck_bus': dict(code=2, T=2.9, L=(5.5, 24.), W=(2.0, 3.6), aspect=(2.0, 9.5), fill=.5),
    'vehicle_group': dict(code=3, T=5.2, L=(6.0, 250.), W=(1.4, 6.8), aspect=(1.5, 200.), fill=.4),   # packed rows
    'train':         dict(code=4, T=3.4, L=(14., 900.), W=(2.4, 4.4), aspect=(4.0, 400.), fill=.5),
    'aircraft':      dict(code=5, T=12., L=(9.0, 90.), W=(6.5, 90.), aspect=(1.0, 2.8), fill=.12),
    'boat':          dict(code=6, T=8., L=(2.5, 60.), W=(1.2, 18.), aspect=(1.3, 8.5), fill=.35),
    'ship':          dict(code=7, T=60., L=(60., 480.), W=(9.0, 75.), aspect=(2.5, 13.), fill=.62),
    'vessel_group':  dict(code=8, T=10., L=(8., 500.), W=(3., 36.), aspect=(1.0, 80.), fill=.3),    # moored rows / rafts
    'vehicle_lot':   dict(code=9, T=0., L=(0., 0.), W=(0., 0.), aspect=(0., 0.), fill=0.),           # packed storage area (area-level)
}
CODE_CLASS = {v['code']: k for k, v in CLASSES.items()}
ALLOWED = {WATER: ('ship', 'boat', 'vessel_group'), AEROWAY: ('aircraft', 'van_truck_bus', 'car', 'vehicle_group'), RUNWAY: ('aircraft',),
           PARKING: ('van_truck_bus', 'car', 'vehicle_group'), ROAD: ('van_truck_bus', 'car', 'vehicle_group'),
           RAIL: ('train', 'van_truck_bus'), YARD: ('van_truck_bus', 'car', 'vehicle_group')}
DRIVABLE = {'motorway': 11., 'trunk': 10., 'primary': 9., 'secondary': 8., 'tertiary': 7., 'unclassified': 6., 'residential': 6.,
            'motorway_link': 5., 'trunk_link': 5., 'primary_link': 5., 'secondary_link': 5., 'tertiary_link': 5.,
            'living_street': 5., 'service': 4.5, 'road': 6., 'busway': 4., 'bus_guideway': 4.}
RAIL_TYPES = {'rail', 'light_rail', 'narrow_gauge', 'subway', 'preserved', 'monorail', 'funicular', 'tram'}
PROC_GSD_M = 0.35           # detection grid: finest useful spacing (a car is >= 4 px wide at 0.35 m)
THIN_M = 0.9                # structures narrower than this are lines / joints / kerbs, never objects
DEBUG = os.environ.get('TT_DEGHOST_DEBUG') == '1'
MIN_PX_WIDTH = 1.5          # a class is detectable when its narrowest body is >= 1.5 detection pixels


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


TINT_MARK = '# ' + '-' * 96 + ' tint patch'


def generator_sha():
    """sha256 of the code that determines the result (everything above the tint-patch section): editing the tint
    patch, previews or the CLI does not invalidate cached results."""
    text = Path(__file__).read_bytes()
    cut = text.find(TINT_MARK.encode())
    return sha_bytes(text[:cut] if cut > 0 else text)


def log(*a):
    print('[deghost]', *a, flush=True)


# ------------------------------------------------------------------------------------------------ reader helper
def core_imagery_path(scene, verify=False):
    """Path (project-relative) of the imagery a colour reader should sample: the de-ghosted core imagery when the scene's
    imagery_deghost_v1 key is bound to the scene's CURRENT terrain.imagery_file, else terrain.imagery_file itself."""
    t = scene.get('terrain') or {}
    src = t.get('imagery_file')
    k = scene.get(KEY) or {}
    core = k.get('core') or {}
    if src and core.get('file') and k.get('source', {}).get('file') == src and (ROOT / core['file']).is_file():
        if not verify or sha_file(ROOT / core['file']) == core.get('sha256'):
            return core['file']
    return src


# ------------------------------------------------------------------------------------------------ OSM
def osm_source_paths(scene):
    """Every OSM extract the scene already references (own extract first), else a cached Overpass deghost extract."""
    out = []
    s = scene.get('source') or {}
    for k in ('preserved_file', 'raw_file'):
        p = s.get(k)
        if p:
            q = Path(p) if Path(p).is_absolute() else ROOT / p
            if q.is_file():
                out.append(q); break
    if not out and s.get('raw_sha256'):
        for q in (ROOT / 'data/osm_sources' / f"{s['raw_sha256']}.xml", ROOT / 'data/cache/http/blobs' / s['raw_sha256']):
            if q.is_file():
                out.append(q); break
    if not out:
        q = overpass_extract(scene)
        if q:
            out.append(q)
    return out


OVERPASS = ('https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter')


def overpass_extract(scene, radius=None, ring=False):
    """Deghost-domain OSM extract of the scene square (+80 m) when the scene's own extract is not kept (older scenes);
    ring=True: a lighter extract (aeroways, water, rail, piers, bridges, port land) for the surroundings imagery, whose
    resolution only admits aircraft, trains and vessels."""
    from download_cache import DownloadCache
    import urllib.parse
    import urllib.request
    lat, lon = float(scene['origin']['latitude']), float(scene['origin']['longitude'])
    t = scene['terrain']
    R = (radius or max(abs(t['west_m']), abs(t['east_m']), abs(t['south_m']), abs(t['north_m']))) + 80
    dy = R / 110540.; dx = R / (111320. * math.cos(math.radians(lat)))
    bb = '%.7f,%.7f,%.7f,%.7f' % (lat - dy, lon - dx, lat + dy, lon + dx)
    sel = ['way["highway"]', 'nwr["aeroway"]', 'nwr["amenity"~"^(parking|parking_space|bus_station|ferry_terminal)$"]',
           'nwr["railway"]', 'nwr["natural"~"^(water|bay|coastline)$"]', 'nwr["waterway"]', 'nwr["water"]',
           'nwr["leisure"="marina"]', 'nwr["landuse"~"^(basin|reservoir|harbour|port|railway)$"]',
           'nwr["man_made"~"^(pier|breakwater|groyne|quay|bridge|jetty|dyke)$"]', 'nwr["building"]']
    if ring:
        sel = ['nwr["aeroway"~"^(aerodrome|apron|taxiway|runway|helipad|parking_position|stand|gate|taxilane|jet_bridge)$"]',
               'way["railway"~"^(rail|light_rail|narrow_gauge|subway|preserved|tram)$"]', 'nwr["natural"~"^(water|bay)$"]',
               'nwr["waterway"~"^(riverbank|dock|canal|river|basin|fairway)$"]', 'nwr["water"]', 'nwr["leisure"="marina"]',
               'nwr["landuse"~"^(basin|reservoir|harbour|port|railway|industrial|military|construction)$"]',
               'nwr["man_made"~"^(pier|breakwater|groyne|quay|bridge|jetty|dyke)$"]', 'way["bridge"]']
    q = '[out:xml][timeout:300][maxsize:536870912];(' + ''.join(f'{x}({bb});' for x in sel) + ');(._;>;);out body;'
    cache = DownloadCache(ROOT / 'data/cache/http', 2 * 1024 ** 3)
    for ep in OVERPASS:
        url = ep + '?' + urllib.parse.urlencode({'data': q})
        hit = cache.get(url)
        if hit:
            return Path(hit[0])
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'TruthTracks/0.1 bounded geospatial acquisition'})
            with urllib.request.urlopen(req, timeout=180) as r:
                payload = r.read(64 * 1024 ** 2 + 1)
            if len(payload) > 64 * 1024 ** 2 or b'<osm' not in payload[:400] or b'runtime error' in payload[-2000:]:
                raise ValueError('incomplete Overpass response')
            path, _ = cache.put(url, payload, {'fetched_unix_s': time.time(), 'purpose': 'imagery_deghost_v1 extract'})
            return Path(path)
        except Exception as e:  # next endpoint
            log('overpass', ep, type(e).__name__, str(e)[:120])
    return None


def parse_osm(paths, origin):
    """Merge OSM XML extracts into {ways: id -> (tags, [(e, n)]), rels: [(tags, [(way id, role)])]} in local ENU."""
    from prepare_scene import local_point
    lat0, lon0 = origin['latitude'], origin['longitude']
    nodes, ways, rels, seen_rel, tagged = {}, {}, [], set(), []
    for p in paths:
        root = ET.fromstring(Path(p).read_bytes())
        for n in root.iter('node'):
            if n.get('id') not in nodes:
                e, nn, _ = local_point(float(n.get('lat')), float(n.get('lon')), lat0, lon0, None)
                nodes[n.get('id')] = (e, nn)
                t = {x.get('k'): x.get('v') for x in n.iter('tag')}
                if t.get('aeroway'):
                    tagged.append(((e, nn), t))
        for w in root.iter('way'):
            if w.get('id') in ways:
                continue
            t = {x.get('k'): x.get('v') for x in w.iter('tag')}
            ways[w.get('id')] = (t, [x.get('ref') for x in w.iter('nd')])
        for r in root.iter('relation'):
            if r.get('id') in seen_rel:
                continue
            seen_rel.add(r.get('id'))
            t = {x.get('k'): x.get('v') for x in r.iter('tag')}
            if t.get('type') in ('multipolygon', 'boundary') or 'area' in t:
                rels.append((t, [(m.get('ref'), m.get('role')) for m in r.iter('member') if m.get('type') == 'way']))
    out = {}
    for wid, (t, refs) in ways.items():
        c = [nodes[r] for r in refs if r in nodes]
        if len(c) >= 2:
            out[wid] = (t, c, refs[0] == refs[-1] and len(refs) >= 4)
    return dict(ways=out, rels=rels, nodes_tagged=tagged)


def _polys_of(osm, pred):
    """Closed ways and multipolygon relations whose tags satisfy pred -> shapely geometries."""
    import shapely
    from shapely.geometry import LineString, Polygon
    from shapely.ops import linemerge, polygonize
    geoms = []
    for wid, (t, c, closed) in osm['ways'].items():
        if closed and pred(t):
            p = shapely.make_valid(Polygon(c))
            if not p.is_empty and p.area > 1:
                geoms.append(p)
    for t, members in osm['rels']:
        if not pred(t):
            continue
        outer, inner = [], []
        for ref, role in members:
            w = osm['ways'].get(ref)
            if w:
                (inner if role == 'inner' else outer).append(LineString(w[1]))
        if not outer:
            continue
        polys = list(polygonize(linemerge(outer)))
        if not polys:
            continue
        g = shapely.union_all(polys)
        if inner:
            holes = list(polygonize(linemerge(inner)))
            if holes:
                g = g.difference(shapely.union_all(holes))
        g = shapely.make_valid(g)
        if not g.is_empty:
            geoms.append(g)
    return geoms


def _lines_of(osm, pred, width_fn):
    from shapely.geometry import LineString
    out = []
    for wid, (t, c, closed) in osm['ways'].items():
        if pred(t):
            w = width_fn(t)
            if w and w > 0:
                out.append(LineString(c).buffer(w / 2., cap_style='flat' if not closed else 'round'))
    return out


def _num(v, default=None):
    try:
        s = str(v).strip().lower().replace(',', '.')
        f = float(s.split()[0].rstrip('m'))
        return f * .3048 if 'ft' in s or "'" in s else f
    except Exception:
        return default


def context_geometry(scene, osm):
    """Per-context shapely geometries + exclusions, all from tags (no names / coordinates)."""
    import shapely
    from shapely.geometry import Point, Polygon
    yes = lambda t, k: str(t.get(k, '')).lower() not in ('', 'no', 'false', '0')
    water_tags = lambda t: (t.get('natural') in ('water', 'bay') or t.get('waterway') in ('riverbank', 'dock', 'canal', 'river', 'basin', 'fairway')
                            or t.get('leisure') == 'marina' or t.get('landuse') in ('basin', 'reservoir') or t.get('water') is not None)
    g = {}
    water = _polys_of(osm, lambda t: water_tags(t) and t.get('natural') != 'coastline' and not t.get('building'))
    ws = scene.get('water_surfaces') or {}
    if ws.get('vertices') and ws.get('triangles'):     # the scene's own sea surface (directed OSM coastline)
        v = np.asarray(ws['vertices'], float)[:, :2]; tr = np.asarray(ws['triangles'], int).reshape(-1, 3)
        water.append(('triangles', v, tr))
    for b in (scene.get('inland_water') or {}).get('bodies') or []:
        for r in b.get('regions') or []:
            try:
                water.append(shapely.make_valid(Polygon(r['exterior'], r.get('holes') or [])))
            except Exception:
                pass
    g[WATER] = water
    g[AEROWAY] = _polys_of(osm, lambda t: t.get('aeroway') in ('apron', 'taxiway', 'helipad', 'holding_position', 'taxilane')) + \
        _lines_of(osm, lambda t: t.get('aeroway') in ('taxiway', 'taxilane') and not t.get('area') == 'yes',
                  lambda t: _num(t.get('width'), 23. if t.get('aeroway') == 'taxiway' else 15.))
    # aircraft stands (parking_position lines / nodes, gates) often lie on aprons that are not mapped as polygons
    g[AEROWAY] += _lines_of(osm, lambda t: t.get('aeroway') in ('parking_position', 'stand'), lambda t: 70.)
    g[AEROWAY] += [Point(*xy).buffer(35.) for xy, t in osm.get('nodes_tagged', []) if t.get('aeroway') in ('parking_position', 'stand', 'gate')]
    g['aerodrome'] = _polys_of(osm, lambda t: t.get('aeroway') == 'aerodrome')
    g['no_yard'] = _polys_of(osm, lambda t: t.get('landuse') in ('port', 'industrial', 'railway', 'military', 'construction', 'brownfield', 'landfill', 'quarry')
                             or t.get('military') or t.get('man_made') in ('works', 'wastewater_plant'))
    g[RUNWAY] = _polys_of(osm, lambda t: t.get('aeroway') == 'runway') + \
        _lines_of(osm, lambda t: t.get('aeroway') == 'runway' and not t.get('area') == 'yes', lambda t: _num(t.get('width'), 45.))
    g[PARKING] = _polys_of(osm, lambda t: t.get('amenity') in ('parking', 'parking_space', 'bus_station') and t.get('parking') not in ('underground', 'multi-storey', 'rooftop')
                           and not t.get('building')) + \
        _lines_of(osm, lambda t: t.get('highway') == 'service' and t.get('service') == 'parking_aisle' and not yes(t, 'tunnel'),
                  lambda t: (_num(t.get('width'), 6.) or 6.) + 2 * 5.5)      # an aisle serves a row of stalls on each side

    def road_w(t):
        w = _num(t.get('width'))
        if w:
            return w + 1.
        lanes = _num(t.get('lanes'))
        if lanes:
            return lanes * 3.3 + 1.
        return DRIVABLE[t['highway']] * (1. if yes(t, 'oneway') or t['highway'] in ('service', 'living_street') else 1.2) + 1.
    # + a 2.5 m kerbside band on each side (parking lanes / shoulders, where most parked vehicles are)
    road_w0 = road_w
    road_w = lambda t: road_w0(t) + (5. if t.get('highway') not in ('motorway', 'motorway_link', 'trunk_link') else 0.)
    g[ROAD] = _lines_of(osm, lambda t: t.get('highway') in DRIVABLE and not yes(t, 'tunnel') and t.get('covered') != 'yes'
                        and t.get('service') != 'parking_aisle' and t.get('area') != 'yes', road_w) + \
        _polys_of(osm, lambda t: t.get('area:highway') in DRIVABLE or (t.get('highway') in DRIVABLE and t.get('area') == 'yes'))
    g[RAIL] = _lines_of(osm, lambda t: t.get('railway') in RAIL_TYPES and not yes(t, 'tunnel') and t.get('covered') != 'yes',
                        lambda t: 4.4 if t.get('railway') not in ('narrow_gauge', 'tram', 'funicular') else 3.6)
    # never removed: buildings, piers / quays / breakwaters, jet bridges; bridges are excluded from WATER only
    excl = []
    for b in scene.get('buildings') or []:
        fp = b.get('footprint')
        if fp and len(fp) >= 3:
            try:
                p = shapely.make_valid(Polygon([q[:2] for q in fp]))
                if not p.is_empty:
                    excl.append(p.buffer(.6))
            except Exception:
                pass
    bl = _polys_of(osm, lambda t: t.get('building') and t.get('building') not in ('no', 'roof', 'carport', 'canopy'))
    g['buildings'] = bl
    excl += [p.buffer(.6) for p in bl]
    excl += [p.buffer(1.) for p in _polys_of(osm, lambda t: t.get('man_made') in ('pier', 'breakwater', 'groyne', 'quay', 'jetty', 'dyke') or t.get('aeroway') == 'jet_bridge')]
    excl += _lines_of(osm, lambda t: t.get('man_made') in ('pier', 'breakwater', 'groyne', 'quay', 'jetty') or t.get('aeroway') == 'jet_bridge',
                      lambda t: (_num(t.get('width'), 3.) or 3.) + 2.)
    # construction sites: the surface itself is in flux (pits, piles, rubble); objects cannot be told from it -> untouched
    excl += _polys_of(osm, lambda t: t.get('landuse') in ('construction', 'brownfield') or t.get('building') == 'construction')
    g['exclude'] = excl
    g['bridge'] = _lines_of(osm, lambda t: (yes(t, 'bridge') and (t.get('highway') or t.get('railway'))) or t.get('man_made') == 'bridge',
                            lambda t: (_num(t.get('width'), 0) or (road_w(t) if t.get('highway') in DRIVABLE else 8.)) + 2.)
    return g


def rasterize(geoms, shape, transform):
    from rasterio import features
    out = np.zeros(shape, np.uint8)
    shapes = []
    for geom in geoms:
        if isinstance(geom, tuple) and geom[0] == 'triangles':
            import shapely
            v, tr = geom[1], geom[2]
            p = v[tr]                                         # T x 3 x 2
            area = np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]))
            shapes += [(g, 1) for g in shapely.polygons(p[area > 1e-6])]
        elif geom is not None and not geom.is_empty:
            shapes.append((geom, 1))
    if shapes:
        features.rasterize(shapes, out=out, transform=transform, all_touched=False)
    return out.astype(bool)


# ------------------------------------------------------------------------------------------------ detection
def srgb_to_linear(a):
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def linear_to_srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)


def disk(r):
    return np.add.outer(np.arange(-r, r + 1) ** 2, np.arange(-r, r + 1) ** 2) <= r * r


def asf(x, k):
    """Grey alternating sequential filter (flat k x k square): mean of close(open) and open(close)."""
    k = max(1, int(k))
    if k <= 1:
        return x
    a = ndimage.grey_closing(ndimage.grey_opening(x, size=(k, k)), size=(k, k))
    b = ndimage.grey_opening(ndimage.grey_closing(x, size=(k, k)), size=(k, k))
    return .5 * (a + b)


MAX_GSD_M = 4.0     # coarser imagery (Sentinel-2 10 m): measured precision ~0 (shore strips, berthed hulls fused with quays),
                    # and the learned refiner cannot see objects -> nothing is removed (documented gap)


def resolvable(cls, gsd):
    # the widest member must span >= 2.4 px, the narrowest >= 0.85 px (coarse rings: no boats / rows of boats at 10 m)
    return gsd <= MAX_GSD_M and CLASSES[cls]['W'][1] / gsd >= MIN_PX_WIDTH * 1.6 and CLASSES[cls]['L'][1] / gsd >= 3 and CLASSES[cls]['W'][0] / gsd >= .85


def classify(L, W, fill, area_m2, allowed, gsd):
    """First admitted class whose body priors hold (tolerances widen by one detection pixel for blur)."""
    tol = 1.5 * gsd
    for cls in allowed:
        p = CLASSES[cls]
        if not resolvable(cls, gsd):
            continue
        if not (p['L'][0] - tol <= L <= p['L'][1] + tol and p['W'][0] - tol <= W <= p['W'][1] + tol):
            continue
        asp = L / max(W, 1e-6)
        lo_asp = p['aspect'][0] * (.7 if W / gsd < 6 else 1.)       # aspect is unreliable for few-pixel bodies
        if not (lo_asp <= asp <= p['aspect'][1] * 1.15):
            continue
        if W / gsd >= 6 and fill < p['fill']:
            continue
        if cls == 'aircraft' and W / gsd >= 10 and fill > .82:       # solid rectangles (paint, sheds) are not aircraft
            continue
        return cls
    return None


def local_scale(vals, mm, B, shape, q=30):
    """Per-pixel (context pixels `mm`) q-th percentile of `vals` in B x B blocks, bilinear between block centres."""
    H, W = shape
    full = np.full((H, W), np.nan, np.float32); full[mm] = vals
    nby, nbx = -(-H // B), -(-W // B)
    pad = np.full((nby * B, nbx * B), np.nan, np.float32); pad[:H, :W] = full
    blk = pad.reshape(nby, B, nbx, B).transpose(0, 2, 1, 3).reshape(nby, nbx, B * B)
    cnt = np.sum(~np.isnan(blk), -1)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            q = np.nanpercentile(blk, q, axis=-1)
    q[cnt < B * B * .1] = np.nan
    if np.isnan(q).all():
        return np.zeros(int(mm.sum()), np.float32)
    _, (iy, ix) = ndimage.distance_transform_edt(np.isnan(q), return_indices=True)
    q = q[iy, ix]
    zy = (np.arange(H) + .5) / B - .5; zx = (np.arange(W) + .5) / B - .5
    up = ndimage.map_coordinates(q, np.meshgrid(np.clip(zy, 0, nby - 1), np.clip(zx, 0, nbx - 1), indexing='ij'), order=1, mode='nearest')
    return up[mm]


def line_residuals(f, length_px, n_angles=24):
    """Bright residual f - sup_theta open_theta(f) and dark residual inf_theta close_theta(f) - f, with flat line elements
    of length_px at n_angles orientations (rotation + separable 1-D min / max filters)."""
    H, W = f.shape
    op = np.full(f.shape, -np.inf, np.float32); cl = np.full(f.shape, np.inf, np.float32)
    L = max(3, int(length_px))
    for k in range(n_angles):
        ang = 180. * k / n_angles
        r = ndimage.rotate(f, ang, order=0, reshape=True, mode='nearest') if ang else f
        o = ndimage.maximum_filter1d(ndimage.minimum_filter1d(r, L, axis=1, mode='nearest'), L, axis=1, mode='nearest')
        c = ndimage.minimum_filter1d(ndimage.maximum_filter1d(r, L, axis=1, mode='nearest'), L, axis=1, mode='nearest')
        if ang:
            o = ndimage.rotate(o, -ang, order=0, reshape=True, mode='nearest'); c = ndimage.rotate(c, -ang, order=0, reshape=True, mode='nearest')
            y0 = (o.shape[0] - H) // 2; x0 = (o.shape[1] - W) // 2
            o = o[y0:y0 + H, x0:x0 + W]; c = c[y0:y0 + H, x0:x0 + W]
        np.maximum(op, o, out=op); np.minimum(cl, c, out=cl)
    return np.maximum(f - op, 0), np.maximum(cl - f, 0)


def linear_structures(mask, length_px, n_angles=24):
    """Pixels of `mask` covered by a straight segment of >= length_px lying wholly inside it at some orientation (binary
    opening by rotated line elements): strips, bands, kerbs, sidewalks, slab edges - surface structure longer than any
    admitted single object, so never an object seed."""
    if length_px < 3 or not mask.any():
        return np.zeros_like(mask)
    H, W = mask.shape
    out = np.zeros_like(mask)
    m8 = mask.astype(np.uint8)
    for k in range(n_angles):
        ang = 180. * k / n_angles
        r = ndimage.rotate(m8, ang, order=0, reshape=True, mode='constant', cval=0) if ang else m8
        o = ndimage.maximum_filter1d(ndimage.minimum_filter1d(r, int(length_px), axis=1), int(length_px), axis=1)
        if not o.any():
            continue
        back = ndimage.rotate(o, -ang, order=0, reshape=True, mode='constant', cval=0) if ang else o
        y0 = (back.shape[0] - H) // 2; x0 = (back.shape[1] - W) // 2
        out |= back[y0:y0 + H, x0:x0 + W].astype(bool)
    return out & mask


def mirror_score(ys, xs, ang):
    """Mirror symmetry of a body about its principal axes: share of the reflected pixels that land on the body (+-1 px),
    best of the two axes. Vehicles, aircraft and hulls are mirror-symmetric; rubble, piles and surface patches are not."""
    if len(ys) < 12:
        return 1.
    a = math.radians(ang); ux, uy = math.cos(a), -math.sin(a)
    x = xs - xs.mean(); y = ys - ys.mean()
    u = x * ux + y * uy; v = -x * uy + y * ux
    best = 0.
    for ru, rv in ((u, -v), (-u, v)):
        # reflect, rotate back to image axes, rasterize, compare with a 1-px dilated body
        rx = ru * ux - rv * uy; ry = ru * uy + rv * ux
        X0, Y0 = int(min(x.min(), rx.min())) - 2, int(min(y.min(), ry.min())) - 2
        Wd, Hd = int(max(x.max(), rx.max())) - X0 + 3, int(max(y.max(), ry.max())) - Y0 + 3
        g = np.zeros((Hd, Wd), bool); g[np.rint(y - Y0).astype(int), np.rint(x - X0).astype(int)] = True
        g = ndimage.binary_dilation(g)
        best = max(best, float(g[np.rint(ry - Y0).astype(int), np.rint(rx - X0).astype(int)].mean()))
    return best


def planform_ratio(ys, xs, ang):
    """Aircraft planform: a thin fuselage crossed by thin wings. Along each principal axis, median / max of the body's
    cross-section width; returns the larger of the two (cross / T shapes ~0.15-0.45, blobs and rectangles >= 0.6)."""
    if len(ys) < 20:
        return 0.
    a = math.radians(ang); ux, uy = math.cos(a), -math.sin(a)
    x = xs - xs.mean(); y = ys - ys.mean()
    out = []
    for u in (x * ux + y * uy, -x * uy + y * ux):
        b = np.rint(u - u.min()).astype(int)
        w = np.bincount(b)
        w = w[w > 0]
        out.append(float(np.median(w)) / max(float(w.max()), 1.))
    return max(out)


def hull_mask(mask):
    """Filled convex hull of a boolean mask (same shape)."""
    from PIL import ImageDraw
    from scipy.spatial import ConvexHull, QhullError
    ys, xs = np.nonzero(mask)
    if len(ys) < 4:
        return mask.copy()
    pts = np.stack([xs, ys], 1).astype(float)
    try:
        h = ConvexHull(pts)
    except QhullError:
        return mask.copy()
    im = Image.new('L', (mask.shape[1], mask.shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(pts[i]) for i in h.vertices], fill=1, outline=1)
    return np.asarray(im, bool) | mask


def principal_dims(ys, xs, gsd):
    """Length / width (extents along / across the principal axis, metres), heading (deg from east, CCW), centroid."""
    pts = np.stack([xs, ys], 1).astype(float)
    c = pts.mean(0)
    if len(pts) < 3:
        return gsd, gsd, 0., c
    cov = np.cov((pts - c).T)
    ev, evec = np.linalg.eigh(cov)
    ax = evec[:, 1]
    u = (pts - c) @ ax; v = (pts - c) @ np.array([-ax[1], ax[0]])
    L = (u.max() - u.min() + 1) * gsd; W = (v.max() - v.min() + 1) * gsd
    ang = math.degrees(math.atan2(-ax[1], ax[0]))   # image rows grow southward -> negate for ENU
    return L, W, ang, c


def detect(rgb_u8, ctx, gsd, report, water_any=None, buildings=None):
    """rgb_u8 HxWx3 at the detection grid, ctx uint8 context ids (0 = none). Returns (labels int32, objects list)."""
    t0 = time.time()
    lin = srgb_to_linear(rgb_u8.astype(np.float32) / 255.)
    eps = .004
    Y = lin @ np.array([.2126, .7152, .0722], np.float32)
    logY = np.log(Y + eps)
    ca = np.log((lin[..., 0] + eps) / (lin[..., 1] + eps)); cb = np.log((lin[..., 2] + eps) / (lin[..., 1] + eps))
    s = rgb_u8.astype(np.float32).sum(-1) + 1
    gfrac = rgb_u8[..., 1] / s
    veg = (gfrac > .37) & (rgb_u8[..., 1] > rgb_u8[..., 0] * 1.04) & (rgb_u8[..., 1] > rgb_u8[..., 2] * 1.04)
    zmap = np.zeros(Y.shape, np.float32); sign = np.zeros(Y.shape, np.int8); colourful = np.zeros(Y.shape, bool)
    stats = {}
    line_cache = {}

    def ls_of(c):
        al = [q for q in ALLOWED.get(c, ()) if resolvable(q, gsd) and q != 'vehicle_group']
        # as short as possible: everything shorter than the segment becomes residual and raises the noise scale
        # (a 60 m element for vehicle contexts halved the detections); bumper-to-bumper kerb rows are a known gap
        return int(round(1.25 * max(CLASSES[q]['L'][1] for q in al) / gsd)) if al else 0

    for c in np.unique(ctx):
        if c == 0:
            continue
        m = ctx == c
        if m.sum() < 400:
            continue
        allowed = [k for k in ALLOWED[c] if resolvable(k, gsd)]
        if not allowed:
            continue
        tmax = max(CLASSES[k]['T'] for k in allowed)
        k = int(round(1.5 * tmax / gsd)) | 1
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = max(0, ys.min() - k), min(Y.shape[0], ys.max() + k + 1), max(0, xs.min() - k), min(Y.shape[1], xs.max() + k + 1)
        mm = m[y0:y1, x0:x1]
        shp = (y1 - y0, x1 - x0)
        out = {}
        if c == WATER:
            # water colour model: objects on water are a minority of any block >= 2 beams wide; the water surface is
            # the lower part of the luminance / red-green distribution (white hulls, decks, containers lie above it)
            Bw = max(32, int(round(max(60., 2. * tmax) / gsd)))
            for name, ch, q in (('L', logY, 25), ('a', ca, 25), ('b', cb, 50)):
                v = ch[y0:y1, x0:x1][mm]
                out[name] = v - local_scale(v, mm, Bw, shp, q)
            k = Bw
        else:
            # directional (line) morphology: the surface model at a pixel is the brightest / darkest value a straight
            # segment of Ls (> the longest admitted object) through it can keep; lanes, strips, markings and kerbs
            # contain such segments and stay in the model, compact objects (vehicles, aircraft) cannot and stand out
            Ls = ls_of(c)
            if Ls not in line_cache:      # one pass per element length over all contexts sharing it
                gmask = np.isin(ctx, [q for q in CTX if q != WATER and ls_of(q) == Ls])
                gy, gx = np.nonzero(gmask)
                Y0, Y1, X0, X1 = max(0, gy.min() - Ls), min(Y.shape[0], gy.max() + Ls + 1), max(0, gx.min() - Ls), min(Y.shape[1], gx.max() + Ls + 1)
                _, (iy, ix) = ndimage.distance_transform_edt(~gmask[Y0:Y1, X0:X1], return_indices=True)
                res = {}
                for name, ch, na in (('L', logY, 24), ('a', ca, 12), ('b', cb, 12)):
                    full = np.zeros(Y.shape, np.float32)
                    br, dk = line_residuals(ch[Y0:Y1, X0:X1][iy, ix], Ls, na)
                    full[Y0:Y1, X0:X1] = br - dk
                    res[name] = full
                line_cache[Ls] = res
            for name in ('L', 'a', 'b'):
                out[name] = line_cache[Ls][name][y0:y1, x0:x1][mm]
            k = Ls
        dL, da, db = out['L'], out['a'], out['b']
        sL = max(1.4826 * float(np.median(np.abs(dL - np.median(dL)))), .02)
        dC = np.sqrt(da ** 2 + db ** 2)
        sC = max(1.4826 * float(np.median(dC)), .015)
        # local texture scale (rubble, construction, wave fields): low quantile of |residual| in blocks of ~2 elements,
        # so packed objects (up to ~70-80 % of a block) do not raise it but genuinely busy surfaces do
        lmax = max((CLASSES[q]['L'][1] for q in allowed if q not in ('train', 'vehicle_group')), default=CLASSES[allowed[0]]['L'][0] * 4)
        B = max(16, 2 * k, int(round(min(1.5 * lmax, 300.) / gsd)))
        qn, qs = (20, .253) if c == WATER else (30, .385)
        lL = local_scale(np.abs(dL), mm, B, shp, qn) / qs
        lC = local_scale(dC, mm, B, shp, qn) / qs
        sLp = np.maximum(sL, lL); sCp = np.maximum(sC, lC)
        floorL, floorC = (.12, .10) if c == WATER else (.09, .08)
        zL = np.where(np.abs(dL) > floorL, np.abs(dL) / sLp, 0); zC = np.where(dC > floorC, dC / sCp, 0)
        z = np.maximum(zL, zC)
        sub = zmap[y0:y1, x0:x1]; sub[mm] = z
        sg = sign[y0:y1, x0:x1]; sg[mm] = np.where(zC > zL, 2, np.where(dL > 0, 1, -1))
        stats[CTX[c]] = dict(pixels=int(m.sum()), element_px=k, sigma_logY=round(sL, 4), sigma_chroma=round(sC, 4), classes=allowed,
                             model='local lower-quantile water colour' if c == WATER else 'directional line morphology (24 orientations)')
    # vegetation (lawns, verges, tree crowns >= 30 m2) and a 1.5 m border around it never seed an object: the
    # grass / pavement edge is a residual of its own; small green blobs (green cars) are kept
    vl, nv = ndimage.label(veg)
    if nv:
        va = ndimage.sum(veg, vl, np.arange(1, nv + 1)) * gsd * gsd
        vbig = np.isin(vl, np.arange(1, nv + 1)[va >= 30.])
        zmap[ndimage.binary_dilation(vbig, structure=disk(max(1, int(round(1.5 / gsd)))))] = 0
    zmap[veg] = 0
    report['_z'] = zmap; report['_sign'] = sign
    weak = zmap > 2.5; strong = zmap > 5.
    support = (zmap > 1.8) & (ctx > 0)
    ko = max(1, int(round(THIN_M / gsd)))
    if ko > 1:
        weak = ndimage.binary_opening(weak, structure=np.ones((ko, ko), bool))
    # long straight residual structures (concrete strips beside dark lead-in lanes, sidewalks inside a road buffer, slab
    # bands) are surface, not objects: anything containing a straight run longer than 1.25 x the longest admitted single
    # object of its context is removed from seeds and support (water / rail admit long objects and are not filtered)
    linear = np.zeros_like(weak)
    for group in ():          # intrinsic in the line-morphology surface model (kept for reference / shadows)
        gm = np.isin(ctx, group)
        if not gm.any():
            continue
        cl = [k for c in group for k in ALLOWED[c] if resolvable(k, gsd) and k != 'vehicle_group']
        if not cl:
            continue
        Ls = 1.25 * max(CLASSES[k]['L'][1] for k in cl) / gsd
        ys_, xs_ = np.nonzero(gm)
        y0, y1, x0, x1 = ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1
        sup_g = (zmap[y0:y1, x0:x1] > 1.8) & gm[y0:y1, x0:x1]
        linear[y0:y1, x0:x1] |= linear_structures(sup_g, Ls)
    if water_any is not None and water_any.any():
        # water polygons and imagery are registered to a few metres: seeds within ~8 m of the shore are shore residue
        # (rip-rap, beach, quay faces); objects found further out may still grow into that band
        band = water_any & ~ndimage.binary_erosion(water_any, structure=disk(max(1, int(round(max(8., 2. * gsd) / gsd)))), border_value=1)
        weak &= ~band; strong &= ~band
    support_raw = support.copy()
    weak &= ~linear; strong &= ~linear; support &= ~linear
    report['_linear'] = linear
    lab, n = ndimage.label(weak)
    keep = np.zeros(n + 1, bool)
    if n:
        keep[np.unique(lab[strong & (lab > 0)])] = True
    lab = np.where(keep[lab], lab, 0)
    objs = []
    out = np.zeros(Y.shape, np.int32)
    HH, WW = Y.shape
    sl = ndimage.find_objects(lab)
    nid = 0

    def body_of(sub, sgn):
        b = sub & (sgn != -1)
        return (b, False) if b.sum() >= .25 * sub.sum() else (sub, True)

    def complete(part, body, Y0, X0, L, W, ang, cen, cls):
        """Accepted component -> removal mask: grow the body into nearby residual support (wings, low-contrast parts),
        close, fill small holes, clip to the body's oriented box (+ margin), then attach cast shadows: dark residual blobs
        lying wholly within reach of the body (1.5 L for raised bodies) and no larger than 1.2 x the body. Surface
        patches (dark lead-in strips, slab fields) are larger / farther and stay. Never takes other objects' pixels."""
        raised = cls in ('aircraft', 'ship', 'boat', 'van_truck_bus', 'train', 'vessel_group')
        reach = (1.5 if raised else .6) * L + 2.
        pad = int(math.ceil((reach + 3.) / gsd))
        ya, xa = max(0, Y0 - pad), max(0, X0 - pad)
        yb, xb = min(HH, Y0 + part.shape[0] + pad), min(WW, X0 + part.shape[1] + pad)
        P = np.zeros((yb - ya, xb - xa), bool); P[Y0 - ya:Y0 - ya + part.shape[0], X0 - xa:X0 - xa + part.shape[1]] = part
        Bd = np.zeros_like(P); Bd[Y0 - ya:Y0 - ya + part.shape[0], X0 - xa:X0 - xa + part.shape[1]] = body
        free = (out[ya:yb, xa:xb] == 0) & (ctx[ya:yb, xa:xb] > 0)
        sup = support[ya:yb, xa:xb] & free
        sup_all = free
        # oriented box of the body, + margin
        gy, gx = np.mgrid[0:P.shape[0], 0:P.shape[1]]
        cx, cy = cen[0] + X0 - xa, cen[1] + Y0 - ya
        a = math.radians(ang); ux, uy = math.cos(a), -math.sin(a)
        u = (gx - cx) * ux + (gy - cy) * uy; v = -(gx - cx) * uy + (gy - cy) * ux
        mg = max(2., .12 * L) / gsd
        box = (np.abs(u) <= L / gsd / 2 + mg) & (np.abs(v) <= W / gsd / 2 + mg)
        r = max(1, int(round(max(1., .05 * L) / gsd)))
        grown = Bd | (ndimage.binary_dilation(Bd, structure=disk(r)) & sup & box)
        rc = max(1, int(round(min(2., .05 * L + .5) / gsd)))
        grown = (ndimage.binary_closing(grown, structure=disk(rc)) & box) | grown
        if cls == 'aircraft':     # low-contrast fuselage / wing roots between the detected parts: take the planform hull
            grown |= hull_mask(grown) & sup_all
        holes = ndimage.binary_fill_holes(grown) & ~grown
        if holes.any():
            hl, nh = ndimage.label(holes)
            ha = ndimage.sum(holes, hl, np.arange(1, nh + 1))
            grown |= np.isin(hl, np.arange(1, nh + 1)[ha <= .25 * max(Bd.sum(), 1)])
        # cast shadows: whole dark residual blobs (taken before the linear-structure filter, so a dark lane cut into pieces
        # is still one blob) that start within 0.5 L of the body, stay inside the body box grown by 0.6 L, do not run
        # along linear surface structure and together are no larger than the body (a shadow is the body's projection)
        dark = support_raw[ya:yb, xa:xb] & free & (sign[ya:yb, xa:xb] == -1) & ~grown
        dl, nd = ndimage.label(dark)
        if nd:
            dist = ndimage.distance_transform_edt(~grown) * gsd
            mg2 = (.6 * L) / gsd
            wide = (np.abs(u) <= L / gsd / 2 + mg2) & (np.abs(v) <= W / gsd / 2 + mg2)
            idx = np.arange(1, nd + 1)
            dmin = ndimage.minimum(dist, dl, idx); area = ndimage.sum(dark, dl, idx)
            inside = ndimage.minimum(wide.astype(np.uint8), dl, idx) > 0
            linf = ndimage.mean(linear[ya:yb, xa:xb].astype(np.float32), dl, idx)
            ok = (dmin <= (.5 * L + 1. if raised else 1.)) & inside & (linf < .1)
            budget = 1.0 * max(Bd.sum(), 1); used = 0.
            for j in np.argsort(dmin):
                if ok[j] and used + area[j] <= budget:
                    grown |= dl == idx[j]; used += area[j]
        grown &= free
        return grown, ya, xa

    def accept(sub_mask, body, Y0, X0, cls, L, W, ang, cen, fill, area, ctxc, zmean, depth, ms=None, bright=None):
        nonlocal nid
        nid += 1
        g, ya, xa = complete(sub_mask, body, Y0, X0, L, W, ang, cen, cls)
        o = out[ya:ya + g.shape[0], xa:xa + g.shape[1]]
        o[g] = nid
        objs.append(dict(id=nid, cls=cls, context=CTX.get(ctxc, 'none'), L=L, W=W, heading=ang, fill=fill, area_m2=area,
                         cy=Y0 + cen[1], cx=X0 + cen[0], z=zmean, removed_px=int(g.sum()), depth=depth, mirror=ms, bright=bright))

    def test(sub_mask, Y0, X0, depth):
        yy, xx = np.nonzero(sub_mask)
        if len(yy) < 3:
            return
        cvals = ctx[Y0 + yy, X0 + xx]
        cvals = cvals[cvals > 0]
        if not len(cvals):
            return
        counts = np.bincount(cvals, minlength=8)
        allowed = []
        for c in np.argsort(-counts):
            if counts[c] >= .2 * len(cvals):
                allowed += [k for k in ALLOWED[int(c)] if k not in allowed]
        sgn = sign[Y0:Y0 + sub_mask.shape[0], X0:X0 + sub_mask.shape[1]]
        body, dark = body_of(sub_mask, sgn)
        air_shadow = dark and 'aircraft' in allowed
        if dark:     # dark-only residual: a dark car / hull / wagon, or plain shadow / stain / lane; never an aircraft, a ship
            # or a group (rows of vehicles or boats always show bright or coloured bodies)
            allowed = [k for k in allowed if k not in ('aircraft', 'ship', 'vehicle_group', 'vessel_group')]
        by, bx = np.nonzero(body)
        if air_shadow and len(by) * gsd * gsd >= 60:
            # the shadow of an aircraft whose body is elsewhere (just airborne, or a white airframe lost on white
            # concrete): an aircraft planform in dark residual on an aeroway is itself a ghost
            L_, W_, ang_, cen_ = principal_dims(by, bx, gsd)
            ar_ = len(by) * gsd * gsd; fl_ = ar_ / max(L_ * W_, 1e-6)
            if classify(L_, W_, fl_, ar_, ['aircraft'], gsd) == 'aircraft' and W_ / gsd >= 6 and                     mirror_score(by.astype(float), bx.astype(float), ang_) >= .6 and planform_ratio(by.astype(float), bx.astype(float), ang_) <= .55:
                zsub_ = zmap[Y0:Y0 + sub_mask.shape[0], X0:X0 + sub_mask.shape[1]]
                accept(sub_mask, body, Y0, X0, 'aircraft', L_, W_, ang_, cen_, fl_, ar_, int(np.argmax(counts)), float(zsub_[sub_mask].mean()), depth)
                objs[-1]['via'] = 'aircraft_shadow'
                return
        L, W, ang, cen = principal_dims(by, bx, gsd)
        area = len(by) * gsd * gsd
        fill = area / max(L * W, 1e-6)
        cls = classify(L, W, fill, area, allowed, gsd)
        edge = Y0 + by.min() <= 1 or X0 + bx.min() <= 1 or Y0 + by.max() >= HH - 2 or X0 + bx.max() >= WW - 2
        if cls is None and edge:     # cut by the imagery border: only the upper size bounds and the width can be judged
            for k_ in allowed:
                p_ = CLASSES[k_]
                if resolvable(k_, gsd) and L <= p_['L'][1] and p_['W'][0] - 1.5 * gsd <= W <= p_['W'][1] + 1.5 * gsd and k_ not in ('vehicle_group', 'vessel_group'):
                    cls = k_; break
        ms = bright = None
        if cls in ('aircraft', 'ship', 'boat', 'car', 'van_truck_bus') and W / gsd >= 6 and not edge:
            ms = mirror_score(by.astype(float), bx.astype(float), ang)
            bright = float((sgn[body] != -1).mean())
            need = .6
            pf = planform_ratio(by.astype(float), bx.astype(float), ang) if cls == 'aircraft' else 0.
            if ms < need or (cls in ('aircraft', 'ship') and bright < .6) or pf > .55:
                allowed = [k for k in allowed if k != cls and k not in ('aircraft', 'ship', 'boat', 'car', 'van_truck_bus')]
                cls = classify(L, W, fill, area, allowed, gsd)
        if cls and water_any is not None and int(np.argmax(counts)) == WATER:
            # shore residue (beach, rip-rap, mis-registered polygon edge) is half land; a vessel is surrounded by water,
            # piers or other vessels
            rg = max(2, int(round(2. / gsd)))
            ya, xa = max(0, Y0 - rg), max(0, X0 - rg)
            P = np.zeros((min(HH, Y0 + sub_mask.shape[0] + rg) - ya, min(WW, X0 + sub_mask.shape[1] + rg) - xa), bool)
            P[Y0 - ya:Y0 - ya + sub_mask.shape[0], X0 - xa:X0 - xa + sub_mask.shape[1]] = sub_mask
            ring = ndimage.binary_dilation(P, structure=disk(rg)) & ~P
            wa = water_any[ya:ya + P.shape[0], xa:xa + P.shape[1]]
            if ring.any() and (~wa[ring]).mean() > .4:
                cls = None
            elif W / gsd < 8 and ring.any() and (ring & wa & (zmap[ya:ya + P.shape[0], xa:xa + P.shape[1]] < 1.8)).sum() >= 8:
                # only bodies a few pixels wide (coarse imagery) can be confused with shallows / plumes / shore bands
                # a hull stands out from the water on every side; shallows, plumes and wave bands grade into brighter
                # water (or shore) on one side: >= 75 % of the surrounding water must be clearly darker than the body
                ly = logY[ya:ya + P.shape[0], xa:xa + P.shape[1]]
                bmed = float(np.median(ly[P]))
                open_w = ring & wa & (zmap[ya:ya + P.shape[0], xa:xa + P.shape[1]] < 1.8)   # plain water only (neighbours, docks excluded)
                if dark or float((ly[open_w] < bmed - .06).mean()) < .75:
                    cls = None if not dark else cls
        zsub = zmap[Y0:Y0 + sub_mask.shape[0], X0:X0 + sub_mask.shape[1]]
        zmean = float(zsub[sub_mask].mean())
        if DEBUG and area > 150 and 'aircraft' in ALLOWED.get(int(np.argmax(counts)), ()):
            log('dbg', dict(at=[int(Y0 + cen[1]), int(X0 + cen[0])], depth=depth, L=round(L, 1), W=round(W, 1), fill=round(fill, 2), area=round(area),
                            dark=dark, ms=ms, bright=bright, cls=cls, z=round(zmean, 2)))
        if cls and zmean >= 3.:
            accept(sub_mask, body, Y0, X0, cls, L, W, ang, cen, fill, area, int(np.argmax(counts)), zmean, depth, ms, bright)
            return
        if depth >= 1:
            return
        # bright / coloured bodies joined to dark residue (shadows, lanes, stains): test the large bright parts alone
        free_sub = out[Y0:Y0 + sub_mask.shape[0], X0:X0 + sub_mask.shape[1]] == 0
        bsub = sub_mask & (sgn != -1)
        if ko > 1:
            bsub = ndimage.binary_opening(bsub, structure=np.ones((ko, ko), bool))
        lb, nb = ndimage.label(bsub)
        if nb:
            sizes = ndimage.sum(bsub, lb, np.arange(1, nb + 1))
            for j in np.argsort(-sizes)[:8]:
                if sizes[j] >= max(.15 * bsub.sum(), 12) and sizes[j] < .95 * sub_mask.sum():
                    test((lb == j + 1) & free_sub, Y0, X0, 1)
        sub_mask = sub_mask & (out[Y0:Y0 + sub_mask.shape[0], X0:X0 + sub_mask.shape[1]] == 0)
        if sub_mask.sum() < 3:
            return
        # packed lots / marinas / objects joined to surface residue: watershed split of the residual relief, seeds = cores
        # clearly above the component's own level; parts are re-tested once
        zz = np.where(sub_mask, zsub, 0)
        t2 = max(5., .55 * float(np.percentile(zsub[sub_mask], 90)))
        core = sub_mask & (zsub > t2)
        ke = max(1, int(round(.25 * min(CLASSES[k]['T'] for k in (allowed or ['car'])) / gsd)))
        if ke > 1:
            core = ndimage.binary_erosion(core, structure=disk(ke))
        mk, n2 = ndimage.label(core)
        if n2 == 0 or (n2 == 1 and core.sum() > .8 * sub_mask.sum()):
            return
        mk = mk.astype(np.int32); mk[~sub_mask] = n2 + 1
        cost = (255 - np.clip(zz * 20, 0, 255)).astype(np.uint8)
        ws = ndimage.watershed_ift(cost, mk)
        for j in range(1, n2 + 1):
            part = (ws == j) & sub_mask & (out[Y0:Y0 + sub_mask.shape[0], X0:X0 + sub_mask.shape[1]] == 0)
            if part.sum() >= 3:
                test(part, Y0, X0, depth + 1)

    for i, s_ in enumerate(sl, 1):
        if s_ is None:
            continue
        test(lab[s_] == i, s_[0].start, s_[1].start, 0)
    # aircraft reassembly: a white fuselage over light concrete leaves wings, engines, tail and nose as separate
    # fragments (often accepted as vehicles). Fragments in aircraft-admitting contexts that lie within ~3 m of each other
    # are re-tested as ONE body; if the union passes the aircraft tests it replaces the fragments.
    merged = 0
    if resolvable('aircraft', gsd):
        air_ctx = np.isin(ctx, [c for c in ALLOWED if 'aircraft' in ALLOWED[c]])
        frag = (out > 0) & air_ctx
        if frag.any():
            gap = max(1, int(round(6.5 / gsd)))     # widest fuselage
            cl, ncl = ndimage.label(ndimage.binary_closing(frag, structure=disk(gap)) | frag)
            byid = {o['id']: o for o in objs}
            for j, s2 in enumerate(ndimage.find_objects(cl), 1):
                if s2 is None:
                    continue
                reg = cl[s2] == j
                ids = np.unique(out[s2][reg & (out[s2] > 0)])
                ids = [int(q) for q in ids if q in byid]
                if len(ids) < 2 or all(byid[q]['cls'] == 'aircraft' for q in ids) and len(ids) == 1:
                    continue
                Y0, X0 = s2[0].start, s2[1].start
                union = np.isin(out[s2], ids) & reg
                sg2 = sign[s2]
                body = union & (sg2 != -1)
                if body.sum() < .25 * union.sum():
                    continue
                # close the gaps between the fragments (low-contrast fuselage) inside the union's own extent
                bodyc = ndimage.binary_closing(body, structure=disk(gap)) | body
                by, bx = np.nonzero(bodyc)
                L, W, ang, cen = principal_dims(by, bx, gsd)
                area = len(by) * gsd * gsd; fill = area / max(L * W, 1e-6)
                edge = Y0 + by.min() <= 1 or X0 + bx.min() <= 1 or Y0 + by.max() >= HH - 2 or X0 + bx.max() >= WW - 2
                if classify(L, W, fill, area, ['aircraft'], gsd) != 'aircraft' and not (edge and L <= CLASSES['aircraft']['L'][1] and W >= CLASSES['aircraft']['W'][0]):
                    continue
                ms = mirror_score(by.astype(float), bx.astype(float), ang)
                pf = planform_ratio(by.astype(float), bx.astype(float), ang)
                if not edge and (ms < .7 or pf > .6 or not .15 <= fill <= .65) or float((sg2[bodyc] != -1).mean()) < .6:
                    continue
                for q in ids:
                    out[out == q] = 0
                objs[:] = [o for o in objs if o['id'] not in ids]
                accept(bodyc, bodyc, Y0, X0, 'aircraft', L, W, ang, cen, fill, area,
                       int(np.bincount(ctx[s2][bodyc], minlength=8).argmax()), float(zmap[s2][bodyc].mean()), 2, ms, None)
                merged += 1
    stats['aircraft_reassembled'] = merged
    # shadow-guided aircraft: white airframes over light concrete can sit below the residual floor while their cast
    # shadow is the strongest feature on the apron. The image's shadow direction is measured on mapped buildings
    # (darkest offset ring around their footprints); an aircraft-shaped dark blob then marks the airframe, displaced
    # toward the sun by the offset that puts the most bright residual under the shadow's own planform.
    found = 0
    sun = None
    if resolvable('aircraft', gsd) and buildings is not None and buildings.sum() > 200:
        best = None
        d = max(1, int(round(4. / gsd)))
        for k in range(16):
            a = 2 * math.pi * k / 16
            dy, dx = int(round(-math.sin(a) * d)), int(round(math.cos(a) * d))   # image rows grow south
            sh = np.roll(np.roll(buildings, dy, 0), dx, 1) & ~buildings
            if sh.sum() < 50:
                continue
            v = float(np.median(logY[sh]))
            if best is None or v < best[0]:
                best = (v, a)
        if best is not None:
            sun = best[1] + math.pi           # toward the sun = opposite of the shadow direction
            stats['shadow_azimuth_deg_enu'] = round(math.degrees(best[1]) % 360, 1)
    if sun is not None:
        air_ctx = np.isin(ctx, [c for c in ALLOWED if 'aircraft' in ALLOWED[c]])
        darkm = (zmap > 2.5) & (sign == -1) & air_ctx & (out == 0)
        if ko > 1:
            darkm = ndimage.binary_opening(darkm, structure=np.ones((ko, ko), bool))
        dl, nd = ndimage.label(darkm)
        ux, uy = math.cos(sun), -math.sin(sun)
        brightz = np.where((sign != -1) & (out == 0), zmap, 0.)
        for j, s2 in enumerate(ndimage.find_objects(dl), 1):
            if s2 is None:
                continue
            sh = dl[s2] == j
            if sh.sum() * gsd * gsd < 25:
                continue
            by, bx = np.nonzero(sh)
            L, W, ang, cen = principal_dims(by, bx, gsd)
            area = len(by) * gsd * gsd; fill = area / max(L * W, 1e-6)
            if classify(L, W, fill, area, ['aircraft'], gsd) != 'aircraft':
                continue
            if planform_ratio(by.astype(float), bx.astype(float), ang) > .6 or mirror_score(by.astype(float), bx.astype(float), ang) < .6:
                continue
            Y0, X0 = s2[0].start, s2[1].start
            gy, gx = by + Y0, bx + X0
            bestd = None
            for dm in np.arange(0., .9 * L + gsd, max(gsd, .5)):
                yy = np.rint(gy + uy * dm / gsd).astype(int); xx = np.rint(gx + ux * dm / gsd).astype(int)
                ok = (yy >= 0) & (yy < HH) & (xx >= 0) & (xx < WW)
                if ok.mean() < .8:
                    break
                v = float(brightz[yy[ok], xx[ok]].mean())
                if bestd is None or v > bestd[0]:
                    bestd = (v, dm)
            if bestd is None or bestd[0] < 1.5 or bestd[1] < 1.:
                continue
            dm = bestd[1]
            pad = int(math.ceil((dm + 4.) / gsd)) + 2
            ya, xa = max(0, Y0 - pad), max(0, X0 - pad)
            yb, xb = min(HH, s2[0].stop + pad), min(WW, s2[1].stop + pad)
            body = np.zeros((yb - ya, xb - xa), bool)
            yy = np.clip(np.rint(gy + uy * dm / gsd).astype(int) - ya, 0, yb - ya - 1); xx = np.clip(np.rint(gx + ux * dm / gsd).astype(int) - xa, 0, xb - xa - 1)
            body[yy, xx] = True
            body = ndimage.binary_closing(body, structure=disk(1)) | body
            rr = max(1, int(round(max(1., .05 * L) / gsd)))
            free = (out[ya:yb, xa:xb] == 0) & (ctx[ya:yb, xa:xb] > 0)
            body = (ndimage.binary_dilation(body, structure=disk(rr)) & free)
            body |= ndimage.binary_dilation(body, structure=disk(rr)) & (zmap[ya:yb, xa:xb] > 1.8) & (sign[ya:yb, xa:xb] != -1) & free
            shadow = np.zeros_like(body); shadow[Y0 - ya:Y0 - ya + sh.shape[0], X0 - xa:X0 - xa + sh.shape[1]] = sh
            g = (body | shadow) & free
            nid += 1
            out[ya:yb, xa:xb][g] = nid
            bb, bxx = np.nonzero(body)
            L2, W2, ang2, cen2 = principal_dims(bb, bxx, gsd)
            objs.append(dict(id=nid, cls='aircraft', context=CTX.get(int(np.bincount(ctx[ya:yb, xa:xb][g], minlength=8).argmax()), 'none'),
                             L=L2, W=W2, heading=ang2, fill=fill, area_m2=float(body.sum() * gsd * gsd), cy=ya + cen2[1], cx=xa + cen2[0],
                             z=bestd[0], removed_px=int(g.sum()), depth=3, mirror=None, bright=None, via='shadow'))
            found += 1
    stats['aircraft_from_shadow'] = found
    report['detection'] = dict(seconds=round(time.time() - t0, 1), contexts=stats, element='line length 1.25 x longest admitted single object (land); 60 m+ quantile blocks (water)',
                               thresholds=dict(weak_z=2.5, strong_z=5., floors_log_lum=(.09, .12), floors_chroma=(.08, .10), thin_m=THIN_M))
    return out, objs


# ------------------------------------------------------------------------------------------------ v2: learned refiner + shadows
ML_PYTHON = Path(os.environ.get('TT_DEGHOST_ML_PYTHON', str(WORK_ROOT / 'venv_deghost_ml/Scripts/python.exe')))            # CPU torch
ML_PYTHON_CUDA = Path(os.environ.get('TT_DEGHOST_ML_PYTHON_CUDA', str(WORK_ROOT / 'venv_deghost_ml_cuda/Scripts/python.exe')))  # CUDA torch


def gpu_free():
    # use the GPU only while no Unreal job (render / build / commandlet) is running and >= 4 GB VRAM is free
    if os.environ.get('TT_DEGHOST_DEVICE') == 'cpu' or not ML_PYTHON_CUDA.is_file():
        return False
    if os.environ.get('TT_DEGHOST_DEVICE') == 'cuda':     # caller holds the ue_lock (tools/ue_lock.py): GPU is exclusive
        return True
    try:
        import subprocess
        tl = subprocess.run(['tasklist'], capture_output=True, text=True, timeout=30).stdout
        if 'UnrealEditor' in tl or 'UnrealBuildTool' in tl:
            return False
        q = subprocess.run(['nvidia-smi', '--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30).stdout
        tot, used = (float(v) for v in q.strip().splitlines()[0].split(','))
        return tot - used >= 4096
    except Exception:
        return False
OWL_SCRIPT = ROOT / 'tools/deghost_owlv2_v1.py'
# per-class OWLv2 score floors (generic; the same for every scene) and the size window of the axis-aligned box
# (long side, metres) that a detection of that class may have
OWL_MIN = {'aircraft': .18, 'ship': .16, 'boat': .14, 'train': .2, 'car': .14, 'van_truck_bus': .14}
LOT_MIN = .2       # OWLv2 score for a "parking lot full of cars" box
OPEN_MIN = .25      # OWLv2 score for a road vehicle outside any mapped vehicle context (port / industrial / unmapped ground)
OWL_BOX = {'aircraft': (8., 95.), 'ship': (45., 500.), 'boat': (2.5, 70.), 'train': (10., 60.), 'car': (2.4, 7.5),
           'van_truck_bus': (4.5, 26.)}
# shadow casters: height prior (m) per class (fuselage / tail mix, hull + superstructure, ...)
HEIGHT = {'car': 1.5, 'van_truck_bus': 3.3, 'vehicle_group': 1.8, 'train': 4.2, 'aircraft': 9., 'boat': 3., 'ship': 25.,
          'vessel_group': 3.5}
OWL_CTX = {'aircraft': (AEROWAY, RUNWAY, YARD), 'ship': (WATER,), 'boat': (WATER,), 'train': (RAIL,),
           'car': (PARKING, ROAD, YARD, AEROWAY), 'van_truck_bus': (PARKING, ROAD, YARD, AEROWAY, RAIL)}


def owl_detections(image_path, gsd, report):
    """OWLv2 boxes for an image (source pixels), cached by image + script hash. None when the ML venv is missing."""
    if not ML_PYTHON.is_file():
        report['refiner'] = 'unavailable (no ML venv); v1 classical detection only'
        return None
    key = sha_bytes((sha_file(image_path) + sha_file(OWL_SCRIPT) + '%.4f' % gsd).encode())[:24]
    out = OUT_DIR / 'owl' / f'owl_{key}.json'
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ); env.setdefault('HF_HOME', str(WORK_ROOT / 'hf_cache'))
        import subprocess
        t0 = time.time()
        cuda = gpu_free()
        p = subprocess.run([str(ML_PYTHON_CUDA if cuda else ML_PYTHON), str(OWL_SCRIPT), str(image_path), str(out) + '.tmp', '--gsd', '%.5f' % gsd,
                            '--device', 'cuda' if cuda else 'cpu'],
                           cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if p.returncode or not Path(str(out) + '.tmp').is_file():
            report['refiner'] = 'failed: ' + (p.stdout + p.stderr)[-400:]
            return None
        os.replace(str(out) + '.tmp', out)
        log('owlv2', 'cuda' if cuda else 'cpu', round(time.time() - t0), 's')
    d = json.loads(out.read_text(encoding='utf-8'))
    report['refiner'] = dict(model=d['model'], file=out.relative_to(ROOT).as_posix(), seconds=d.get('seconds'),
                             passes={k: dict(tiles=v['tiles'], raw=len(v['detections'])) for k, v in d['passes'].items()})
    return [x for p in d['passes'].values() for x in p['detections']]


def sun_shadow_direction(logY, buildings, gsd):
    """Unit shadow direction (image x, y) measured on mapped buildings: the offset ring that is darkest. None if unknown."""
    if buildings is None or buildings.sum() < 200:
        return None
    # darkness of the ground ring shifted by 4 / 8 / 16 m in each of 32 directions (summed over the distances, so a
    # lean / registration offset of the footprints at one distance does not decide); circular-smoothed, darkest wins
    vals = np.zeros(32)
    for dm in (4., 8., 16.):
        d = max(1, int(round(dm / gsd)))
        for k in range(32):
            a = 2 * math.pi * k / 32
            dy, dx = int(round(-math.sin(a) * d)), int(round(math.cos(a) * d))
            sh = np.roll(np.roll(buildings, dy, 0), dx, 1) & ~buildings
            vals[k] += float(np.median(logY[sh])) if sh.sum() >= 50 else 0.
    sm = (np.roll(vals, 1) + 2 * vals + np.roll(vals, -1)) / 4
    k = int(np.argmin(sm))
    a = 2 * math.pi * k / 32
    return (math.cos(a), -math.sin(a))


def segment_in_box(lin, logY, zmap, ctx, taken, box, cls, gsd):
    """Object pixels inside an OWL box: colour distance from the surrounding ring's robust surface colour, united with
    the classical residual support; components reaching the box centre; holes filled; aircraft take their hull."""
    H, W = logY.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    pad = max(2., .45 * max(bw, bh))
    X1, Y1, X2, Y2 = int(max(0, x1 - pad)), int(max(0, y1 - pad)), int(min(W, x2 + pad + 1)), int(min(H, y2 + pad + 1))
    if X2 - X1 < 3 or Y2 - Y1 < 3:
        return None, None
    gy, gx = np.mgrid[Y1:Y2, X1:X2]
    inner = (gx >= x1 - .1 * bw) & (gx <= x2 + .1 * bw) & (gy >= y1 - .1 * bh) & (gy <= y2 + .1 * bh)
    core = (gx >= x1 + .3 * bw) & (gx <= x2 - .3 * bw) & (gy >= y1 + .3 * bh) & (gy <= y2 - .3 * bh)
    c = ctx[Y1:Y2, X1:X2]
    ring = ~inner & (c > 0) & ~taken[Y1:Y2, X1:X2]
    if ring.sum() < 12:
        ring = ~inner & ~taken[Y1:Y2, X1:X2]
    if ring.sum() < 12:
        return None, None
    L = np.log(lin[Y1:Y2, X1:X2] + .004)
    m = np.median(L[ring], axis=0)
    dist = np.sqrt(((L - m) ** 2).sum(-1))
    s = 1.4826 * float(np.median(dist[ring]))
    obj = inner & (dist > max(3. * s, .10))
    obj |= inner & (zmap[Y1:Y2, X1:X2] > 1.8)
    rgbb = lin[Y1:Y2, X1:X2]
    veg = (rgbb[..., 1] > rgbb[..., 0] * 1.08) & (rgbb[..., 1] > rgbb[..., 2] * 1.08)     # grass / trees under wings
    obj &= ~taken[Y1:Y2, X1:X2] & (c > 0) & ~veg     # never piers, quays, buildings, other excluded structure, vegetation
    if gsd < .5 and obj.sum() > 30:
        obj = ndimage.binary_opening(obj)
    lab, n = ndimage.label(obj)
    if not n:
        return None, None
    ids = np.unique(lab[core & obj]); ids = ids[ids > 0]
    if not len(ids):
        sizes = ndimage.sum(obj, lab, np.arange(1, n + 1)); ids = [int(np.argmax(sizes)) + 1]
    obj = np.isin(lab, ids)
    obj = ndimage.binary_closing(obj, structure=disk(max(1, int(round(.6 / gsd))))) & inner | obj
    obj = ndimage.binary_fill_holes(obj)
    if cls == 'aircraft':
        obj |= hull_mask(obj) & inner & ~taken[Y1:Y2, X1:X2] & (c > 0) & ~veg
    if obj.sum() < .12 * bw * bh and cls == 'car' and max(bw, bh) * gsd <= 7.5:
        # low contrast (grey car on grey asphalt): the box itself, shrunk to an inscribed ellipse
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        obj |= (((gx - cx) / max(bw / 2, .5)) ** 2 + ((gy - cy) / max(bh / 2, .5)) ** 2 <= 1.) & ~taken[Y1:Y2, X1:X2]
    return obj, (Y1, X1)


def refine_with_owl(dets, small, ctx, dg, f, lab, objs, zmap, sign, buildings, report, water=None, excl=None):
    """Fuse OWLv2 boxes with the v1 detections on the detection grid. Returns (lab, objs) where objects are
    (a) OWL detections that pass the class score floor, the class size window and the context gate, segmented in their
    box and merged with the v1 objects they overlap; (b) v1 objects confirmed by any OWL box of an admitted class
    (score >= 0.6 x floor) or, where OWL cannot see a class (no small pass / class not resolvable), v1 objects as before.
    Unconfirmed v1 single objects are dropped (rooftop plant, pipe racks, signs, tree shadows were v1's false removals)."""
    H, W = lab.shape
    lin = srgb_to_linear(small.astype(np.float32) / 255.)
    logY = np.log(lin @ np.array([.2126, .7152, .0722], np.float32) + .004)
    gsd_src = dg / f
    small_pass = gsd_src <= 1.0
    boxes = []
    for d in dets:
        x1, y1, x2, y2 = (v / f for v in d['box'])
        cls = d['cls']
        if cls not in OWL_MIN:
            continue
        lm = max(x2 - x1, y2 - y1) * dg
        if not (OWL_BOX[cls][0] <= lm <= OWL_BOX[cls][1]):
            continue
        cx, cy = int(np.clip((x1 + x2) / 2, 0, W - 1)), int(np.clip((y1 + y2) / 2, 0, H - 1))
        r = max(1, int(round(.25 * min(x2 - x1, y2 - y1))))
        cc = ctx[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
        okc = np.isin(cc, OWL_CTX[cls]).mean() if cc.size else 0
        if okc < .3 and cls in ('car', 'van_truck_bus') and d['score'] >= OPEN_MIN and excl is not None:
            # confident road vehicle on unmapped / port / industrial ground (vehicle terminals, depots, yards on
            # port land): admitted where the ground is neither excluded structure, water nor vegetation
            ee = excl[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
            ww = water[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] if water is not None else np.zeros_like(ee)
            if cc.size and ((cc == 0) & ~ee & ~ww).mean() >= .5:
                okc = 1.; d = dict(d, open_ground=True)
        boxes.append(dict(box=(x1, y1, x2, y2), cls=cls, score=d['score'], ctx_ok=okc >= .3, lm=lm, open_ground=d.get('open_ground', False)))
    strong = sorted([b for b in boxes if b['ctx_ok'] and b['score'] >= OWL_MIN[b['cls']]], key=lambda b: -b['score'])
    weak = [b for b in boxes if b['ctx_ok'] and b['score'] >= .6 * OWL_MIN[b['cls']]]
    # confirmation: a v1 object is confirmed when weak OWL boxes of a size compatible with it (box long side 0.4-2.5x
    # the object's length; for rows, boxes of single members) cover >= 30 % of it
    keep_v1 = set()
    dropped = 0
    wb = np.array([b['box'] for b in weak]).reshape(-1, 4)
    wl = np.array([b['lm'] for b in weak])
    sl_ = ndimage.find_objects(lab)
    for o in objs:
        s_ = sl_[o['id'] - 1] if o['id'] - 1 < len(sl_) else None
        if s_ is None:
            continue
        m = lab[s_] == o['id']
        # can OWLv2 have seen this class here? large pass: source <= 4 m; small pass: source <= 1 m
        see = small_pass or (o['cls'] in ('aircraft', 'ship', 'train') and gsd_src <= 4.)
        y0, x0 = s_[0].start, s_[1].start
        hit = (wb[:, 2] >= x0) & (wb[:, 0] <= s_[1].stop) & (wb[:, 3] >= y0) & (wb[:, 1] <= s_[0].stop) if len(wb) else np.zeros(0, bool)
        if o['cls'] in ('vehicle_group', 'vessel_group'):
            hit &= wl <= OWL_BOX['van_truck_bus'][1] if o['cls'] == 'vehicle_group' else wl <= 70.
            need = max(.3, min(.6, 2 * 9.5 / max(o['area_m2'], 1)))
        else:
            hit &= (wl >= .4 * o['L']) & (wl <= 2.5 * o['L'])
            need = .3
        cov = np.zeros_like(m)
        for x1, y1, x2, y2 in wb[hit]:
            cov[int(max(0, y1 - y0)):int(max(0, y2 - y0 + 1)), int(max(0, x1 - x0)):int(max(0, x2 - x0 + 1))] = True
        confirmed = float(cov[m].mean()) >= need if m.any() else False
        # inside parking lots (mapped, or learned "lot full of cars" boxes) packed rows defeat the tile detector, while
        # the classical size / symmetry tests are reliable there: unconfirmed v1 vehicles are kept
        in_lot = o['context'] == 'parking' and o['cls'] in ('car', 'van_truck_bus', 'vehicle_group')
        if confirmed or not see or in_lot:
            keep_v1.add(o['id'])
        else:
            dropped += 1
    new = np.where(np.isin(lab, list(keep_v1)), lab, 0)
    objs2 = [o for o in objs if o['id'] in keep_v1]
    nid = max([o['id'] for o in objs] or [0])
    taken = new > 0
    added = merged = 0
    opened = 0
    for b in strong:
        if b.get('open_ground'):
            # give the vehicle and an 8 m ring of open ground a paved-yard context (segmentation + inpaint sources)
            x1, y1, x2, y2 = b['box']; rr = int(round(8. / dg))
            Ya, Yb, Xa, Xb = int(max(0, y1 - rr)), int(min(H, y2 + rr + 1)), int(max(0, x1 - rr)), int(min(W, x2 + rr + 1))
            sub = ctx[Ya:Yb, Xa:Xb]; ok_ = (sub == 0) & ~excl[Ya:Yb, Xa:Xb] & (~water[Ya:Yb, Xa:Xb] if water is not None else True)
            rg = lin[Ya:Yb, Xa:Xb]; vg = (rg[..., 1] > rg[..., 0] * 1.08) & (rg[..., 1] > rg[..., 2] * 1.08)
            sub[ok_ & ~vg] = YARD; opened += 1
    wide = 0
    for b in strong:
        seg, off = segment_in_box(lin, logY, zmap, ctx, np.zeros_like(taken), b['box'], b['cls'], dg)
        if seg is None:
            continue
        Y1, X1 = off
        if b['cls'] == 'train' and seg.sum() >= 3:
            # a rail-vehicle segment much wider than a wagon has absorbed a structure next to it (a loading canopy over
            # the wagons, a roof): drop its bright, smooth part (canopy / roof sheeting) and give up on the object if it
            # is still too wide (road vehicles merge into packed neighbours instead; their width is not tested)
            wmax = 1.5 * CLASSES[b['cls']]['W'][1] + 2 * dg
            by, bx = np.nonzero(seg)
            if principal_dims(by, bx, dg)[1] > wmax:
                sY, sX = slice(Y1, Y1 + seg.shape[0]), slice(X1, X1 + seg.shape[1])
                k3 = max(3, int(round(1.5 / dg)))
                mu_ = ndimage.uniform_filter(logY[sY, sX], k3); sd_ = np.sqrt(np.maximum(ndimage.uniform_filter(logY[sY, sX] ** 2, k3) - mu_ ** 2, 0))
                ring_ = ndimage.binary_dilation(seg, iterations=max(2, int(round(2. / dg)))) & ~seg
                ref_ = float(np.median(logY[sY, sX][ring_])) if ring_.any() else float(np.median(logY[sY, sX]))
                seg = seg & ~((logY[sY, sX] > ref_ + .35) & (sd_ < .08))
                seg = ndimage.binary_opening(seg) if seg.sum() > 30 else seg
                by, bx = np.nonzero(seg)
                if len(by) < 3 or principal_dims(by, bx, dg)[1] > wmax:
                    wide += 1
                    continue
        sub = new[Y1:Y1 + seg.shape[0], X1:X1 + seg.shape[1]]
        over = np.unique(sub[seg & (sub > 0)])
        free = seg & (sub == 0)
        if len(over) and free.sum() < .3 * seg.sum():
            # already covered by kept v1 objects: extend the largest of them to the segmented outline
            tgt = int(over[np.argmax([np.sum(sub[seg] == q) for q in over])])
            sub[free] = tgt
            merged += 1
            continue
        if free.sum() < 3:
            continue
        nid += 1
        sub[free] = nid
        by, bx = np.nonzero(free)
        L, Wd, ang, cen = principal_dims(by, bx, dg)
        area = len(by) * dg * dg
        objs2.append(dict(id=nid, cls=b['cls'], context=CTX.get(int(np.bincount(ctx[Y1:Y1 + seg.shape[0], X1:X1 + seg.shape[1]][free], minlength=8).argmax()), 'none'),
                          L=L, W=Wd, heading=ang, fill=area / max(L * Wd, 1e-6), area_m2=area, cy=Y1 + cen[1], cx=X1 + cen[0],
                          z=float(b['score']), removed_px=int(free.sum()), depth=4, mirror=None, bright=None, via='owlv2', score=b['score']))
        added += 1
    # aircraft shadows without a visible body (aircraft just airborne, or a white airframe lost on white concrete):
    # aircraft planforms that are clearly darker (> 20 %) than the local aeroway surface
    shadows = 0
    if resolvable('aircraft', dg):
        air = np.isin(ctx, (AEROWAY, RUNWAY)) & (new == 0)
        if air.sum() > 400:
            Bp = max(32, int(round(60. / dg)))
            med = np.zeros_like(logY); med[air] = local_scale(logY[air], air, Bp, logY.shape, 50)
            dark = air & (logY < med - .22)
            dark = ndimage.binary_closing(ndimage.binary_opening(dark), structure=disk(max(1, int(round(1. / dg))))) & air
            dl, nd = ndimage.label(dark)
            for j, s2 in enumerate(ndimage.find_objects(dl), 1):
                if s2 is None:
                    continue
                part = dl[s2] == j
                by, bx = np.nonzero(part)
                if len(by) * dg * dg < 60:
                    continue
                L, Wd, ang, cen = principal_dims(by, bx, dg)
                area = len(by) * dg * dg; fl = area / max(L * Wd, 1e-6)
                if classify(L, Wd, fl, area, ['aircraft'], dg) != 'aircraft' or Wd / dg < 6:
                    continue
                if mirror_score(by.astype(float), bx.astype(float), ang) < .7 or planform_ratio(by.astype(float), bx.astype(float), ang) > .5:
                    continue
                # isolated on clean surface (not a corner of a dark apron section / shoulder / stained area)
                Yb, Xb = max(0, s2[0].start - 8), max(0, s2[1].start - 8)
                pm = np.zeros((min(H, s2[0].stop + 8) - Yb, min(W, s2[1].stop + 8) - Xb), bool)
                pm[s2[0].start - Yb:s2[0].start - Yb + part.shape[0], s2[1].start - Xb:s2[1].start - Xb + part.shape[1]] = part
                rg = ndimage.binary_dilation(pm, structure=disk(max(2, int(round(3. / dg))))) & ~pm
                rl = logY[Yb:Yb + pm.shape[0], Xb:Xb + pm.shape[1]][rg]; rmed = med[Yb:Yb + pm.shape[0], Xb:Xb + pm.shape[1]][rg]
                if not len(rl) or float((rl > rmed - .1).mean()) < .8:
                    continue
                part = ndimage.binary_fill_holes(part) | (hull_mask(part) & air[s2] & (logY[s2] < med[s2] - .1))
                nid += 1
                sub = new[s2]; sub[part & (sub == 0)] = nid
                objs2.append(dict(id=nid, cls='aircraft', context='aeroway', L=L, W=Wd, heading=ang, fill=fl, area_m2=area,
                                  cy=s2[0].start + cen[1], cx=s2[1].start + cen[0], z=0., removed_px=int(part.sum()), depth=5,
                                  mirror=None, bright=None, via='aircraft_shadow'))
                shadows += 1
    # deep shadow (building / tank / pipe-rack shadows): contrast is low and the shadow edges of linear structures look
    # like vehicles; an object whose surroundings are >= 60 % deep shadow (2.7 x darker than the bright 60 m context)
    # needs a confident detector box (>= 0.35) over it, else it stays in the imagery
    deep_drop = 0
    kb = max(1, int(round(8. / dg)))
    Hc_, Wc_ = -(-H // kb), -(-W // kb)
    pad_ = np.pad(logY, ((0, Hc_ * kb - H), (0, Wc_ * kb - W)), mode='edge').reshape(Hc_, kb, Wc_, kb).mean((1, 3))
    refc = ndimage.percentile_filter(pad_, 75, size=max(3, int(round(60. / 8.))))
    ref_full = np.repeat(np.repeat(refc, kb, 0), kb, 1)[:H, :W]
    deep = ndimage.uniform_filter(logY, max(3, int(round(1.5 / dg)))) < ref_full - 1.0
    conf = [b for b in boxes if b['score'] >= .35 and b['ctx_ok']]
    cb = np.array([b['box'] for b in conf]).reshape(-1, 4)
    keep_ids = []
    sl3 = ndimage.find_objects(new)
    for o in objs2:
        s3 = sl3[o['id'] - 1] if o['id'] - 1 < len(sl3) else None
        if s3 is None or o['cls'] not in ('car', 'van_truck_bus', 'vehicle_group', 'train'):
            keep_ids.append(o['id']); continue
        pad3 = max(2, int(round(2. / dg)))
        Ya, Yb, Xa, Xb = max(0, s3[0].start - pad3), min(H, s3[0].stop + pad3), max(0, s3[1].start - pad3), min(W, s3[1].stop + pad3)
        mo = new[Ya:Yb, Xa:Xb] == o['id']
        ringm = ndimage.binary_dilation(mo, iterations=pad3) & ~mo & (new[Ya:Yb, Xa:Xb] == 0)
        if ringm.sum() < 6 or float(deep[Ya:Yb, Xa:Xb][ringm].mean()) < .6:
            keep_ids.append(o['id']); continue
        cy_, cx_ = o['cy'], o['cx']
        if len(cb) and bool(((cb[:, 0] <= cx_) & (cb[:, 2] >= cx_) & (cb[:, 1] <= cy_) & (cb[:, 3] >= cy_)).any()):
            keep_ids.append(o['id']); continue
        deep_drop += 1
    if deep_drop:
        new = np.where(np.isin(new, keep_ids), new, 0)
        objs2 = [o for o in objs2 if o['id'] in set(keep_ids)]
    report['fusion'] = dict(owl_boxes=len(boxes), owl_strong=len(strong), v1_kept=len(keep_v1), v1_dropped=dropped,
                            owl_added=added, owl_merged=merged, aircraft_shadows=shadows, open_ground_vehicles=opened, open_min=OPEN_MIN, floors=OWL_MIN, size_windows_m=OWL_BOX,
                            too_wide=wide, deep_shadow_dropped=deep_drop)
    return new, objs2


def packed_regions(dets, small, ctx, dg, f, lab, objs, zmap, excl, water, report):
    """Area-level removal for packed storage (vehicle import terminals, rental / long-stay lots, bus depots, GSE / ULD
    fields): where members touch, neither the classical split nor the tile detector separates them. A region is packed
    when, inside a vehicle-admitting context (lots, yards, aprons, or a learned "lot full of cars" box on open ground),
    the detector finds >= 1 vehicle per 120 m2 (box centres, any score >= 0.08, + classical vehicles) in 30 m windows,
    and residual / objects / vehicle boxes cover >= 45 % of the region after an 8 m closing; >= 600 m2. Residual texture
    alone never makes a region (textured aprons / infields, construction). The whole region (minus excluded structure,
    buildings, water, vegetation) becomes one 'vehicle_lot' object (filled with clean paving, re-populated in 3D later);
    individual objects inside it are merged into it. Row direction = dominant gradient orientation inside the region."""
    H, W = lab.shape
    vctx = np.isin(ctx, (PARKING, YARD))      # lots and paved yards; aprons / open ground only with storage texture
    lot_box = np.zeros_like(vctx)
    for d in dets or []:
        if d['cls'] == 'vehicle_lot' and d['score'] >= LOT_MIN:
            x1, y1, x2, y2 = (v / f for v in d['box'])
            lot_box[int(max(0, y1)):int(min(H, y2 + 1)), int(max(0, x1)):int(min(W, x2 + 1))] = True
    # learned evidence of individual vehicles: union of all car / van / truck / bus boxes the detector emitted (even weak
    # ones: packed members score low individually but tile the lot)
    vbox = np.zeros_like(vctx)
    for d in dets or []:
        if d['cls'] in ('car', 'van_truck_bus') and d['score'] >= .08:
            x1, y1, x2, y2 = (v / f for v in d['box'])
            if OWL_BOX[d['cls']][0] <= max(x2 - x1, y2 - y1) * dg <= OWL_BOX[d['cls']][1]:
                vbox[int(max(0, y1)):int(min(H, y2 + 1)), int(max(0, x1)):int(min(W, x2 + 1))] = True
    lin = srgb_to_linear(small.astype(np.float32) / 255.)
    veg = (lin[..., 1] > lin[..., 0] * 1.04) & (lin[..., 1] > lin[..., 2] * 1.04)
    veg = ndimage.binary_dilation(veg & ndimage.binary_opening(veg), iterations=max(1, int(round(1. / dg))))   # crowns + their edge
    excl = excl | (ctx == ROAD) | (ctx == RUNWAY) | (ctx == RAIL)
    # unpaved ground (dormant / dry grass, soil, mulch verges): yellower than this scene's own road paving (yellowness =
    # mean of log(R/B) and log(G/B), > median + 0.15) and textured like vegetation / soil (log-luminance std over 1.5 m
    # > 0.08; smooth beige concrete stays paving), as areas wider than a vehicle (opening 1.5 m: painted cars inside a
    # lot stay members)
    unpaved = np.zeros_like(vctx)
    pav = (ctx == ROAD) & ~veg
    if pav.sum() > 500:
        rb = .5 * (np.log((lin[..., 0] + .004) / (lin[..., 2] + .004)) + np.log((lin[..., 1] + .004) / (lin[..., 2] + .004)))
        med = float(np.median(rb[pav]))
        Yl = np.log(lin @ np.array([.2126, .7152, .0722], np.float32) + .004); k15 = max(3, int(round(1.5 / dg)))
        m15 = ndimage.uniform_filter(Yl, k15); s15 = np.sqrt(np.maximum(ndimage.uniform_filter(Yl * Yl, k15) - m15 * m15, 0))
        warm = (ndimage.uniform_filter(rb, 3) > med + .15) & (s15 > .08)
        unpaved = ndimage.binary_opening(warm, structure=disk(max(1, int(round(1.5 / dg)))))
        unpaved = ndimage.binary_dilation(unpaved, iterations=max(1, int(round(.6 / dg))))
    excl = excl | unpaved
    allowed = (vctx | (lot_box & (ctx == 0))) & ~excl & ~veg & (~water if water is not None else True)
    # density of individually detected vehicles (detector box centres + classical vehicle objects) per m2 of allowed
    # ground in 30 m windows; a packed lot holds ~1 vehicle / 13 m2 and even a partial detector still finds >= 1 / 90 m2
    # only vehicles standing on the candidate ground count (a traffic queue on the road next to a verge is not storage)
    onground = ~excl & ~veg & (~water if water is not None else True)
    cen = np.zeros(vctx.shape, np.float32)
    pts = []        # (row, col, long side m) of every counted detector vehicle (region validation below)
    for d in dets or []:
        if d['cls'] in ('car', 'van_truck_bus') and d['score'] >= .08:
            x1, y1, x2, y2 = (v / f for v in d['box'])
            lm = max(x2 - x1, y2 - y1) * dg
            if OWL_BOX[d['cls']][0] <= lm <= 12.:
                yy, xx = int(np.clip((y1 + y2) / 2, 0, H - 1)), int(np.clip((x1 + x2) / 2, 0, W - 1))
                if onground[yy, xx]:
                    cen[yy, xx] += 1; pts.append((yy, xx, lm))
    for o in objs:
        if o['cls'] in ('car', 'van_truck_bus'):
            yy, xx = int(np.clip(o['cy'], 0, H - 1)), int(np.clip(o['cx'], 0, W - 1))
            if onground[yy, xx]:
                cen[yy, xx] += .5
    cen = ndimage.maximum_filter(cen, 1)
    P = np.array(pts, np.float64).reshape(-1, 3)
    win = max(3, int(round(30. / dg)))
    per_m2 = ndimage.uniform_filter(cen, win) / np.maximum(ndimage.uniform_filter(allowed.astype(np.float32), win), .2) / (dg * dg)
    # unmapped / port / industrial ground with a very high detected-vehicle density (vehicle terminals, depots) joins
    ground = (ctx == 0) & ~excl & ~veg & (~water if water is not None else True)
    dense0 = ndimage.uniform_filter(cen, win) / np.maximum(ndimage.uniform_filter(ground.astype(np.float32), win), .2) / (dg * dg)
    dense_ground = ground & (dense0 >= 1. / 45.)
    per_m2 = np.maximum(per_m2, np.where(ground, dense0, 0))
    # bumper-to-bumper storage: nothing separates the members (no residual against a surface that is all vehicles, few
    # detector hits); its signature is extreme local texture (alternating roofs / windscreens / gaps at 0.5-2 m) where
    # the detector still reports vehicles (any score, including boxes spanning several of them)
    Ylog = np.log(lin @ np.array([.2126, .7152, .0722], np.float32) + .004)
    kt = max(3, int(round(5. / dg)))
    mu = ndimage.uniform_filter(Ylog, kt); sdv = np.sqrt(np.maximum(ndimage.uniform_filter(Ylog * Ylog, kt) - mu * mu, 0))
    anyveh = np.zeros_like(vctx)
    for d in dets or []:
        if d['cls'] in ('car', 'van_truck_bus') and d['score'] >= .08:
            x1, y1, x2, y2 = (v / f for v in d['box'])
            anyveh[int(max(0, y1)):int(min(H, y2 + 1)), int(max(0, x1)):int(min(W, x2 + 1))] = True
    stor_allowed = (np.isin(ctx, (PARKING, YARD, AEROWAY)) | lot_box | dense_ground) & ~excl & ~veg & (~water if water is not None else True)
    storage = stor_allowed & (sdv >= .35) & ndimage.binary_dilation(anyveh, iterations=max(1, int(round(10. / dg))))
    allowed = allowed | storage
    occ = ((zmap > 1.8) | (lab > 0) | vbox | storage) & allowed
    seed = ((per_m2 >= 1. / 120.) & allowed) | storage
    r8 = max(1, int(round(4. / dg)))
    reg = ndimage.binary_opening(ndimage.binary_closing(seed, structure=disk(r8)), structure=disk(max(1, r8 // 2))) & allowed
    rl, n = ndimage.label(reg)
    out = []
    rejected = dict(sparse=0, mixed_sizes=0)
    if n:
        idx = np.arange(1, n + 1)
        area = ndimage.sum(reg, rl, idx) * dg * dg
        cover = ndimage.mean(occ, rl, idx)
        nid = int(lab.max())
        prl = rl[P[:, 0].astype(int), P[:, 1].astype(int)] if len(P) else np.zeros(0, int)
        gy, gx = np.gradient(np.log(lin @ np.array([.2126, .7152, .0722], np.float32) + .004))
        for j, a_, c_ in zip(idx, area, cover):
            if a_ < 600. or c_ < .45:
                continue
            # evidence inside the region itself: >= 0.75 detector vehicles per 100 m2 (packed storage holds ~7; partial
            # detection still finds >= 1); on yards / open ground (not mapped lots or aprons) the members must be
            # vehicles of one kind: median long side <= 5.6 m (cars) or a uniform fleet (size CV <= 0.2: buses, trucks).
            # A plant yard's mix of trucks, containers and equipment is not storage
            sz = P[prl == j, 2] if len(P) else np.zeros(0)
            if len(sz) / a_ * 100. < .75:
                rejected['sparse'] += 1; continue
            cls_ctx = int(np.bincount(ctx[rl == j], minlength=8).argmax())
            if cls_ctx not in (PARKING, AEROWAY) and not (np.median(sz) <= 5.6 or sz.std() / max(sz.mean(), 1e-6) <= .2):
                rejected['mixed_sizes'] += 1; continue
            m = ndimage.binary_fill_holes(rl == j) & ~excl & (~water if water is not None else True)
            nid += 1
            merged = np.unique(lab[m & (lab > 0)])
            lab[np.isin(lab, merged) & ndimage.binary_dilation(m, iterations=2)] = nid
            lab[m] = nid
            objs[:] = [o for o in objs if o['id'] not in set(merged.tolist())]
            # structure tensor orientation (rows of parked vehicles / stall lines)
            jxx, jyy, jxy = float((gx[m] ** 2).sum()), float((gy[m] ** 2).sum()), float((gx[m] * gy[m]).sum())
            theta = .5 * math.degrees(math.atan2(2 * jxy, jxx - jyy))       # dominant gradient direction (image frame)
            row = (theta + 90.) % 180.                                       # rows run across the dominant gradient
            ys, xs = np.nonzero(m)
            L, Wd, ang, cen = principal_dims(ys, xs, dg)
            objs.append(dict(id=nid, cls='vehicle_lot', context=CTX.get(cls_ctx, 'open_ground'), L=L, W=Wd, heading=-row, fill=float(c_),
                             area_m2=float(a_), cy=float(cen[1]), cx=float(cen[0]), z=float(c_), removed_px=int(m.sum()), depth=6,
                             merged_objects=int(len(merged)), polygon_px=_poly_px(m)))
            out.append(dict(area_m2=round(float(a_), 1), cover=round(float(c_), 3), merged=int(len(merged)), context=CTX.get(cls_ctx, 'open_ground')))
    report['packed_regions'] = dict(regions=len(out), area_m2=round(sum(o['area_m2'] for o in out), 1), items=out[:50], rejected=rejected,
                                    unpaved_px=int(unpaved.sum()),
                                    rule='>= 1 detected vehicle per 120 m2 in 30 m windows (vehicles on the candidate ground only), >= 45 % residual / object / box cover, '
                                         '>= 600 m2, vehicle contexts or learned lot boxes, unpaved ground excluded; >= 0.75 vehicles / 100 m2 inside; '
                                         'yards: car-sized or uniform members')
    return lab


def _poly_px(m):
    """Simplified outer boundary of a region mask (image px, x / y), for the object record."""
    import shapely
    from rasterio import features
    shapes = [shapely.geometry.shape(g) for g, v in features.shapes(m.astype(np.uint8), mask=m) if v == 1]
    if not shapes:
        return []
    g = max(shapes, key=lambda s: s.area).simplify(1.5)
    return [[round(x, 1), round(y, 1)] for x, y in g.exterior.coords]


def add_shadows(lab, objs, small, ctx, dg, shadow_dir, report):
    """Extend every object by its cast shadow: pixels within height x 3 (sun >= ~18 deg) along the measured shadow
    direction that are clearly darker (< 0.72 x) than the surrounding surface and connected to the object."""
    if shadow_dir is None:
        report['shadows'] = 'no shadow direction (no mapped buildings)'
        return lab
    H, W = lab.shape
    lin = srgb_to_linear(small.astype(np.float32) / 255.)
    Y = lin @ np.array([.2126, .7152, .0722], np.float32)
    ux, uy = shadow_dir
    added = 0
    sl = ndimage.find_objects(lab)
    for o in objs:
        s = sl[o['id'] - 1] if o['id'] - 1 < len(sl) else None
        if s is None:
            continue
        reach = HEIGHT.get(o['cls'], 2.) * 3. / dg
        pad = int(reach) + 3
        Y1, X1 = max(0, s[0].start - pad), max(0, s[1].start - pad)
        Y2, X2 = min(H, s[0].stop + pad), min(W, s[1].stop + pad)
        m = lab[Y1:Y2, X1:X2] == o['id']
        if not m.any():
            continue
        sweep = m.copy()
        steps = int(math.ceil(reach))
        for k in range(1, steps + 1):
            dy, dx = int(round(uy * k)), int(round(ux * k))
            sh = np.zeros_like(m)
            ys, xs = np.nonzero(m)
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < m.shape[0]) & (xx >= 0) & (xx < m.shape[1])
            sh[yy[ok], xx[ok]] = True
            sweep |= sh
        sweep = ndimage.binary_dilation(sweep) & ~m
        c = ctx[Y1:Y2, X1:X2]
        free = (lab[Y1:Y2, X1:X2] == 0) & (c > 0)
        ringm = ndimage.binary_dilation(m | sweep, iterations=3) & ~(m | sweep) & free
        if ringm.sum() < 8:
            continue
        ref = float(np.median(Y[Y1:Y2, X1:X2][ringm]))
        dark = sweep & free & (Y[Y1:Y2, X1:X2] < .72 * ref)
        if not dark.any():
            continue
        # attached or detached (raised wings / hulls cast shadows apart from the body) dark blobs inside the swept
        # projection; blobs that leave the sweep (a building's or tree's shadow passing through) are not this object's
        dl, nd = ndimage.label(dark)
        if not nd:
            continue
        idx = np.arange(1, nd + 1)
        ar = ndimage.sum(dark, dl, idx)
        edge = ndimage.binary_dilation(sweep | m) & ~(sweep | m)
        dark_all = (Y[Y1:Y2, X1:X2] < .72 * ref)
        leaks = ndimage.sum(ndimage.binary_dilation(dl > 0) & edge & dark_all, ndimage.grey_dilation(dl, size=3), idx)
        ok = (ar <= 2. * m.sum() + 10) & (leaks <= .15 * ar + 2)
        cand = np.isin(dl, idx[ok])
        if cand.sum() > 2.5 * m.sum() + 20:      # a whole shaded area, not this object's shadow
            continue
        sub = lab[Y1:Y2, X1:X2]
        sub[cand] = o['id']
        o['shadow_px'] = int(cand.sum())
        added += int(cand.sum())
    report['shadows'] = dict(direction_xy=[round(ux, 3), round(uy, 3)], pixels=added, rule='height prior x 3 along the building-measured shadow azimuth, < 0.72 x surface luminance, dark blobs contained in the swept projection')
    return lab


# ------------------------------------------------------------------------------------------------ inpainting
def harmonic_correction(diff_on_boundary, hole, fixed=None):
    """Harmonic function on `hole` (bool HxW): Dirichlet values diff (HxWxC) on outside 4-neighbours that are `fixed`
    (default: all), Neumann (no flux) across the others and the crop border."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    H, W = hole.shape
    idx = -np.ones(hole.shape, np.int64)
    ys, xs = np.nonzero(hole)
    n = len(ys)
    idx[ys, xs] = np.arange(n)
    C = diff_on_boundary.shape[2]
    rows, cols, vals = [], [], []
    rhs = np.zeros((n, C))
    diag = np.zeros(n)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ny, nx = ys + dy, xs + dx
        inside = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        nyc, nxc = np.clip(ny, 0, H - 1), np.clip(nx, 0, W - 1)
        nb = np.where(inside, idx[nyc, nxc], -1)
        isvar = nb >= 0
        bnd = inside & ~isvar
        if fixed is not None:
            bnd &= fixed[nyc, nxc]
        rows.append(np.nonzero(isvar)[0]); cols.append(nb[isvar]); vals.append(-np.ones(isvar.sum()))
        rhs[bnd] += diff_on_boundary[nyc[bnd], nxc[bnd]]
        diag += isvar | bnd
    diag = diag + 1e-4       # weak pull to zero correction: regions with no clean anchor stay solvable (no change)
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()
    sol = spsolve(A, rhs)
    out = np.zeros(hole.shape + (C,))
    out[ys, xs] = np.nan_to_num(np.asarray(sol).reshape(n, C))
    return out


def fill_region(img, hole, known, same_ctx, gsd, rng_m, report_list, min_src=.995, rmin_m=20., guide=None, blur=None):
    """Exemplar + Poisson fill of `hole` inside crop arrays. img float32 HxWx3 linear (modified in place). known: clean
    pixels usable as source / ring (no object, no residual anomaly). same_ctx: the hole's context (sources stay in it).
    The offset whose ring best matches the surroundings is copied (lines / joints / slab edges continue), then the
    ring mismatch is removed by a harmonic correction anchored on clean boundary pixels only."""
    H, W = hole.shape
    known = known & same_ctx          # ring and Poisson anchors: clean pixels of the hole's own surface only (a pier,
    ring_w = max(3, int(round(1.2 / gsd)))   # kerb or apron edge next to the hole must not bleed into the fill)
    ring = ndimage.binary_dilation(hole, iterations=ring_w) & ~hole & known
    ys, xs = np.nonzero(hole)
    ry, rx = np.nonzero(ring)
    if len(ry) < 8:
        return False
    size = max(int(np.ptp(ys)), int(np.ptp(xs))) + 1
    R = int(min(max(2.5 * size, rmin_m / gsd), rng_m / gsd))
    step = max(1, size // 6, R // 40)
    ok_src = known & same_ctx
    best = None
    allp_y = np.concatenate([ys, ry]); allp_x = np.concatenate([xs, rx])
    nh = len(ys)
    ringvals = img[ry, rx]
    ring_mean = float(ringvals.mean())
    ref_mean = float(guide[ys, xs].mean()) if guide is not None else ring_mean

    def score(dy, dx):
        sy, sx = allp_y + dy, allp_x + dx
        if sy.min() < 0 or sx.min() < 0 or sy.max() >= H or sx.max() >= W:
            return None
        if ok_src[sy[:nh], sx[:nh]].mean() < min_src:
            return None
        rk = ok_src[sy[nh:], sx[nh:]]
        if rk.mean() < .95:
            return None
        d = img[sy[nh:], sx[nh:]][rk] - ringvals[rk]
        # the copied surface must have the brightness of the surroundings (no shadowed or sunlit patch from elsewhere)
        sm = float(img[sy[:nh:7], sx[:nh:7]].mean())
        if abs(sm - ref_mean) > .2 * ref_mean + .005:
            return None
        sc = float((d * d).mean())
        if guide is not None:     # multi-scale: the source's low-pass must follow the coarse fill of the whole region
            g = blur[sy[:nh:5], sx[:nh:5]] - guide[ys[::5], xs[::5]]
            sc += 2. * float((g * g).mean())
        return sc * (1 + .15 * math.hypot(dy, dx) / max(R, 1))

    for dy in range(-R, R + 1, step):
        for dx in range(-R, R + 1, step):
            if abs(dy) < size * .5 and abs(dx) < size * .5:
                continue
            s = score(dy, dx)
            if s is not None and (best is None or s < best[0]):
                best = (s, dy, dx)
    if best is not None and step > 1:
        _, by, bx = best
        for dy in range(by - step + 1, by + step):
            for dx in range(bx - step + 1, bx + step):
                if abs(dy) < size * .5 and abs(dx) < size * .5:
                    continue
                s = score(dy, dx)
                if s is not None and s < best[0]:
                    best = (s, dy, dx)
    if best is None:
        return False
    _, dy, dx = best
    src = img[ys + dy, xs + dx].copy()
    bd = ndimage.binary_dilation(hole) & ~hole
    by_, bx_ = np.nonzero(bd)
    sy, sx = np.clip(by_ + dy, 0, H - 1), np.clip(bx_ + dx, 0, W - 1)
    diff = np.zeros_like(img)
    diff[by_, bx_] = img[by_, bx_] - img[sy, sx]
    corr = harmonic_correction(diff, hole, fixed=known)
    img[ys, xs] = src + corr[ys, xs]
    report_list.append(dict(offset_px=[int(dy), int(dx)], ring_rmse=round(math.sqrt(best[0]), 4)))
    return True


def coarse_guide(lin, hole, anchor, gsd, coarse_m=2.):
    """Multi-scale fill, coarse level: the hole's smooth (harmonic) colour field from clean same-surface pixels around
    it, solved on a ~2 m grid and upsampled; plus the image low-passed at the same scale (to compare exemplars with)."""
    k = max(1, int(round(coarse_m / gsd)))
    H, W = hole.shape
    Hc, Wc = -(-H // k), -(-W // k)
    pad = lambda a, v: np.pad(a, ((0, Hc * k - H), (0, Wc * k - W)) + ((0, 0),) * (a.ndim - 2), constant_values=v)
    hc = pad(hole, True).reshape(Hc, k, Wc, k).mean((1, 3)) > .2
    an = pad(anchor & ~hole, False).reshape(Hc, k, Wc, k)
    cnt = an.sum((1, 3))
    lc = (pad(lin, 0).reshape(Hc, k, Wc, k, 3) * an[..., None]).sum((1, 3)) / np.maximum(cnt, 1)[..., None]
    fixed = (cnt > 0) & ~hc
    hc_solve = hc | (~fixed)
    hc_solve &= ndimage.binary_dilation(hc, iterations=4)     # only near the hole
    base = np.median(lin[anchor & ~hole], axis=0) if (anchor & ~hole).any() else np.median(lin[~hole], axis=0) if (~hole).any() else lin.mean((0, 1))
    # solve for the deviation from the local clean median: cells cut off from every anchor relax to the median, not to 0
    diff = np.where(fixed[..., None], lc - base, 0.)
    g = base + (harmonic_correction(diff, hc_solve, fixed=fixed) if hc_solve.any() else diff)
    g = np.where(hc_solve[..., None], g, np.where(fixed[..., None], lc, base))
    gu = np.repeat(np.repeat(g, k, 0), k, 1)[:H, :W]
    gu = ndimage.uniform_filter(gu, size=(k, k, 1))
    blur = ndimage.uniform_filter(lin, size=(k, k, 1))
    return gu.astype(np.float32), blur.astype(np.float32)


def lin_of(out, y0, y1, x0, x1):
    return srgb_to_linear(out[y0:y1, x0:x1].astype(np.float32) / 255.)


def lane_fill(lin, hole, known, same, gsd, seed):
    """Removed traffic queue on a road (an elongated hole): fill along its long axis - each cross-section blends linearly
    between the clean road just beyond the two ends (lane markings parallel to the queue continue through it), plus the
    road's own fine texture. False (other fills apply) when the hole is not elongated or an end has no clean road."""
    ys, xs = np.nonzero(hole)
    if len(ys) * gsd * gsd < 20:
        return False
    cy, cx = ys.mean(), xs.mean(); C = np.cov(np.stack([ys - cy, xs - cx]))
    w, v = np.linalg.eigh(C); u = v[:, 1]; n = v[:, 0]          # u: long axis (row, col), n: across
    if w[1] < 6.25 * max(w[0], 1e-6):                            # length / width < 2.5: not a queue
        return False
    s = (ys - cy) * u[0] + (xs - cx) * u[1]; t = (ys - cy) * n[0] + (xs - cx) * n[1]
    tb = np.round(t).astype(int); lo = np.full(tb.max() - tb.min() + 1, np.inf); hi = np.full_like(lo, -np.inf)
    np.minimum.at(lo, tb - tb.min(), s); np.maximum.at(hi, tb - tb.min(), s)
    gap = max(2., 1. / gsd)
    sl, sh = lo[tb - tb.min()] - gap, hi[tb - tb.min()] + gap
    H, W = hole.shape
    def at(sv):
        r, c = cy + sv * u[0] + t * n[0], cx + sv * u[1] + t * n[1]
        ok = (r >= 0) & (r <= H - 1) & (c >= 0) & (c <= W - 1)
        ri, ci = np.clip(np.round(r).astype(int), 0, H - 1), np.clip(np.round(c).astype(int), 0, W - 1)
        ok &= known[ri, ci] & same[ri, ci]
        vals = np.stack([ndimage.map_coordinates(lin[..., k], [np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)], order=1) for k in range(lin.shape[2])], -1)
        return vals, ok
    A, okA = at(sl); B, okB = at(sh)
    if okA.mean() < .8 or okB.mean() < .8:
        return False
    wgt = np.clip((s - sl) / np.maximum(sh - sl, 1e-6), 0, 1)[:, None]
    A[~okA] = B[~okA]; B[~okB] = A[~okB]
    fill = (1 - wgt) * A + wgt * B
    ref = known & same
    if ref.sum() > 30:
        hp = lin - ndimage.uniform_filter(lin, size=(max(3, int(round(1.5 / gsd))),) * 2 + (1,))
        sd = np.minimum(np.std(hp[ref], axis=0), .03)
        rng = np.random.default_rng(seed)
        fill = fill + rng.standard_normal(fill.shape).astype(np.float32) * sd * .8
    lin[ys, xs] = np.clip(fill, 0, 1)
    return True


def inpaint(native, obj_mask, ctx_native, anomaly, objects, gsd, label_of, report):
    lot_ids = {o['id'] for o in objects if o['cls'] == 'vehicle_lot'} or None
    """Fill every removed region at native resolution. Objects whose margins touch are filled together (packed lots,
    rafted boats); each region absorbs the residual halo (blur, shadow remnants) within 2 m of it. Sources and the
    Poisson anchor ring are clean pixels only (no object, no residual anomaly; already-filled pixels count as clean)."""
    t0 = time.time()
    out = native.copy()
    H, W = obj_mask.shape
    margin = max(1, int(round(.8 / gsd)))
    halo = max(1, int(round(2. / gsd)))
    region, nreg = ndimage.label(ndimage.binary_dilation(obj_mask > 0, iterations=margin))
    dirty = ndimage.binary_dilation(anomaly, iterations=1) | (region > 0)
    single, blockwise, membrane, guarded = 0, 0, 0, 0
    fills = []
    sl = ndimage.find_objects(region)
    order = sorted(range(1, nreg + 1), key=lambda j: -0 if sl[j - 1] is None else -((sl[j - 1][0].stop - sl[j - 1][0].start) * (sl[j - 1][1].stop - sl[j - 1][1].start)))
    for j in order:
        s = sl[j - 1]
        if s is None:
            continue
        size = max(s[0].stop - s[0].start, s[1].stop - s[1].start)
        R = int(min(max(3.5 * size, 30. / gsd), 150. / gsd)) + halo + 4
        y0, y1, x0, x1 = max(0, s[0].start - R), min(H, s[0].stop + R), max(0, s[1].start - R), min(W, s[1].stop + R)
        reg = region[y0:y1, x0:x1] == j
        ctx_c = ctx_native[y0:y1, x0:x1]
        hole = reg | (anomaly[y0:y1, x0:x1] & ndimage.binary_dilation(reg, iterations=halo) & (region[y0:y1, x0:x1] == 0) & (ctx_c > 0))
        hv = ctx_c[reg]
        hc = int(np.bincount(hv[hv > 0], minlength=8).argmax()) if (hv > 0).any() else 0
        same = (ctx_c == hc) if hc else (ctx_c >= 0)
        if hc in (AEROWAY, RUNWAY):
            same = np.isin(ctx_c, (AEROWAY, RUNWAY))
        if hc in (PARKING, ROAD, YARD):
            same = np.isin(ctx_c, (PARKING, ROAD, YARD, AEROWAY))
        known = (~dirty[y0:y1, x0:x1] | (label_of[y0:y1, x0:x1] > 0)) & ~hole
        lin = srgb_to_linear(out[y0:y1, x0:x1].astype(np.float32) / 255.)
        lot = lot_ids is not None and bool(np.isin(obj_mask[y0:y1, x0:x1][reg], list(lot_ids)).mean() > .3)
        if lot:
            # packed storage area: only the vehicle pixels inside it are replaced (residual anomaly + 0.6 m); clean aisle /
            # stall pixels stay and anchor the fill (lot colour, stall lines). Fill = coarse 6 m field of the clean
            # paving + its own fine texture statistics; copying exemplars would copy other members of the packed area
            # vehicle pixels = residual anomaly, or (bumper-to-bumper storage, where nothing is residual) the high local
            # texture of packed roofs / windscreens (log-luminance std over 3 m > 0.22; clean paving incl. stall lines ~0.1)
            Lg = np.log(lin_of(out, y0, y1, x0, x1) @ np.array([.2126, .7152, .0722], np.float32) + .004)
            kk = max(3, int(round(3. / gsd)))
            mu_ = ndimage.uniform_filter(Lg, kk); sd_ = np.sqrt(np.maximum(ndimage.uniform_filter(Lg * Lg, kk) - mu_ * mu_, 0))
            an = anomaly[y0:y1, x0:x1] | (sd_ > .22)
            veh = reg & ndimage.binary_dilation(an, iterations=max(1, int(round(.6 / gsd))))
            hole = veh if veh.sum() > .2 * reg.sum() else hole
            known = (known | (reg & ~hole)) & ~hole
            ref = known & (same | reg)
            guide, _ = coarse_guide(lin_of(out, y0, y1, x0, x1), hole, ref, gsd, coarse_m=6.)
            lin = lin_of(out, y0, y1, x0, x1)
            if ref.sum() > 30:
                hp = lin - ndimage.uniform_filter(lin, size=(max(3, int(round(1.5 / gsd))),) * 2 + (1,))
                sd = np.minimum(np.std(hp[ref], axis=0), .03)
                rng = np.random.default_rng(int(hole.sum()) + j)
                noise = ndimage.gaussian_filter(rng.standard_normal(lin.shape[:2]).astype(np.float32), .8)[..., None] * sd * 1.6
                lin[hole] = np.clip(guide[hole] + noise[hole], 0, 1)
            else:
                lin[hole] = guide[hole]
            membrane += 1
            out[y0:y1, x0:x1][hole] = np.clip(np.rint(linear_to_srgb(lin)[hole] * 255), 0, 255).astype(np.uint8)
            lo = label_of[y0:y1, x0:x1]; ob = obj_mask[y0:y1, x0:x1]
            _, (iy, ix) = ndimage.distance_transform_edt(~((ob > 0) & reg), return_indices=True)
            lo[hole] = ob[iy[hole], ix[hole]]
            continue
        land_part = hole & (ctx_c != WATER) if hc == WATER else None
        if hc == WATER and land_part.any():      # boats on trailers / slipways: their land part is filled as land
            lsame = (ctx_c != WATER) & (ctx_c > 0)
            if not fill_region(lin, land_part, known & lsame, lsame, gsd, 150., fills, min_src=.95, rmin_m=40.):
                g_, _ = coarse_guide(lin, land_part, known & lsame, gsd)
                lin[land_part] = g_[land_part]
            hole_w = hole & ~land_part
        if hc == WATER:
            hole_all, hole = hole, (hole_w if land_part.any() else hole)
            # water colour model: the smooth field of the surrounding clean water (coarse harmonic fill, ~4 m) plus
            # fine texture with the clean water's own high-frequency statistics; copied exemplars from a marina carry
            # hull remnants, wakes and glitter patches into the fill
            ref = known & same
            guide, _ = coarse_guide(lin, hole, ref, gsd, coarse_m=4.)
            area_m2 = float(hole.sum()) * gsd * gsd
            if area_m2 > 300.:
                # large hulls (tankers, barges): the water right at the hull is its wake, prop wash and shadow; seeded
                # only from there the smooth fill drags that pink / grey plume across the channel. Inside the hole the
                # colour goes from the edge-seeded field at the boundary (no seam) to a field seeded from clean water
                # beyond a band scaled to the hull (6-25 m) over the same width.
                bw_m = min(25., max(6., .25 * math.sqrt(area_m2))); bw = int(round(bw_m / gsd))
                far = ref & ~ndimage.binary_dilation(hole, iterations=max(1, bw))
                if far.sum() > 200:
                    guide_far, _ = coarse_guide(lin, hole, far, gsd, coarse_m=4.)
                    wf = np.clip(ndimage.distance_transform_edt(hole) * gsd / 3., 0, 1)[..., None]  # 3 m feather: no seam, no plume
                    guide = np.where(hole[..., None], (1 - wf) * guide + wf * guide_far, guide)
                    ref = far
            if ref.sum() > 30:
                hp = lin - ndimage.uniform_filter(lin, size=(max(3, int(round(2. / gsd))),) * 2 + (1,))
                sd = np.std(hp[ref], axis=0)
                rng = np.random.default_rng(int(hole.sum()) + j)
                noise = ndimage.gaussian_filter(rng.standard_normal(lin.shape).astype(np.float32), (.7, .7, 0)) * sd * 1.6
                lin[hole] = np.clip(guide[hole] + noise[hole], 0, 1)
            else:
                lin[hole] = guide[hole]
            membrane += 1
            hole = hole_all
        elif hc == ROAD and lane_fill(lin, hole, known, same, gsd, int(hole.sum()) + j):
            single += 1
        elif fill_region(lin, hole, known, same, gsd, 150., fills):
            single += 1
        else:
            # block-wise onion fill (tiles ~8 m): each tile from clean or already-filled pixels of the same context
            blockwise += 1
            guide, blur = coarse_guide(lin, hole, known & same, gsd)
            blk = max(6, int(round(8. / gsd)))
            dist = ndimage.distance_transform_edt(hole)
            ty, tx = np.nonzero(hole)
            keys = (ty // blk) * 100000 + (tx // blk)
            uk = np.unique(keys)
            kd = {k: float(dist[ty[keys == k], tx[keys == k]].min()) for k in uk}
            kn = known.copy()
            for k in sorted(uk, key=lambda k: kd[k]):
                sub = np.zeros_like(hole); sel = keys == k; sub[ty[sel], tx[sel]] = True
                if not (fill_region(lin, sub, kn, same, gsd, 150., fills, min_src=.97, rmin_m=40., guide=guide, blur=blur) or
                        fill_region(lin, sub, kn, same, gsd, 150., fills, min_src=.9, rmin_m=150., guide=guide, blur=blur)):
                    # no exemplar: the coarse guide itself plus clean texture noise is better than a flat membrane
                    lin[sub] = guide[sub]
                    membrane += 1
                kn |= sub
        if hc != WATER:
            # colour guard: a fill whose mean differs from its own clean surroundings by > 20 % in luminance (dark /
            # blue blobs copied from a shadowed or differently lit exemplar) is rescaled per channel to the ring mean
            ringc = ndimage.binary_dilation(hole, iterations=max(3, int(round(1.5 / gsd)))) & ~hole & known & same
            if ringc.sum() >= 12:
                rm, hm = lin[ringc].mean(0), lin[hole].mean(0)
                lum = lambda v: float(v @ np.array([.2126, .7152, .0722]))
                if not .8 <= lum(hm) / max(lum(rm), 1e-5) <= 1.25:
                    lin[hole] = np.clip(lin[hole] * np.clip(rm / np.maximum(hm, 1e-5), .5, 2.), 0, 1)
                    guarded += 1
        out[y0:y1, x0:x1][hole] = np.clip(np.rint(linear_to_srgb(lin)[hole] * 255), 0, 255).astype(np.uint8)
        lo = label_of[y0:y1, x0:x1]
        ob = obj_mask[y0:y1, x0:x1]
        # label each filled pixel with its object (nearest object pixel for the margin / halo)
        if (ob[hole] > 0).all():
            lo[hole] = ob[hole]
        else:
            _, (iy, ix) = ndimage.distance_transform_edt(~((ob > 0) & reg), return_indices=True)
            lo[hole] = ob[iy[hole], ix[hole]]
    report['inpaint'] = dict(seconds=round(time.time() - t0, 1), regions=int(nreg), single_exemplar=single, blockwise=blockwise,
                             membrane_tiles=membrane, colour_guarded=guarded, margin_px=margin, halo_px=halo,
                             median_ring_rmse_linear=round(float(np.median([f['ring_rmse'] for f in fills])), 4) if fills else None)
    return out


# ------------------------------------------------------------------------------------------------ pipeline
def grid_of(scene, img_size):
    t = scene['terrain']
    e = t.get('imagery_extent_m') or {k: t[k] for k in ('west_m', 'east_m', 'south_m', 'north_m')}
    W, H = img_size
    return e, (e['east_m'] - e['west_m']) / W, (e['north_m'] - e['south_m']) / H


def process(scene, scene_path=None, report=None, do_inpaint=True, use_refiner=True, src=None, ext=None, osm_paths=None, landcover=None):
    """Returns (cleaned uint8, mask uint8 class codes, objects list, report) at the source imagery resolution.
    Default: the core imagery (terrain.imagery_file). Ring / collar images pass src + ext (+ their own OSM extract and
    WorldCover raster)."""
    from rasterio.transform import Affine
    report = report if report is not None else {}
    t = scene['terrain']
    src = src or t['imagery_file']
    im = Image.open(ROOT / src)
    mode = im.mode
    native = np.asarray(im.convert('RGB'))
    H, W = native.shape[:2]
    if ext is None:
        ext, px, py = grid_of(scene, (W, H))
    else:
        px, py = (ext['east_m'] - ext['west_m']) / W, (ext['north_m'] - ext['south_m']) / H
    gsd = (px + py) / 2
    f = max(1, int(round(PROC_GSD_M / gsd)))
    dg = gsd * f
    log(f'{src} {W}x{H} gsd {gsd:.3f} m, detection grid x{f} ({dg:.3f} m)')
    if f > 1:
        Hc, Wc = H // f, W // f
        small = np.asarray(Image.fromarray(native[:Hc * f, :Wc * f]).reduce(f))
    else:
        Hc, Wc, small = H, W, native
    osm_paths = osm_paths or osm_source_paths(scene)
    osm = parse_osm(osm_paths, scene['origin'])
    geo = context_geometry(scene, osm)
    tr_d = Affine(px * f, 0, ext['west_m'], 0, -py * f, ext['north_m'])
    ctx = np.zeros((Hc, Wc), np.uint8)
    masks = {c: rasterize(geo[c], (Hc, Wc), tr_d) for c in (WATER, AEROWAY, RUNWAY, PARKING, ROAD, RAIL)}
    osm_water = masks[WATER].copy()
    wc = worldcover_water(scene, (Hc, Wc), ext, px * f, py * f, lc=landcover)
    if wc is not None:
        # ESA WorldCover permanent water (class 80) as independent evidence: closes OSM multipolygons cut by the extract
        # (rivers, harbour basins) and drops OSM 'water' patches > 4 ha lying > 15 m from any observed water (islands lost
        # by a missing inner ring). Enclosed non-water patches up to 4 ha (ships, pontoons classified as built-up) count as water.
        ww, = wc
        near = ndimage.binary_dilation(ww, structure=disk(max(1, int(round(15. / dg)))))
        far, nfar = ndimage.label(masks[WATER] & ~near)     # OSM water far from observed water
        if nfar and ww.sum() > 100:
            # a patch is land (an island lost by a missing inner ring) when almost none of it looks like the observed
            # water; a marina between rows of moored boats and pontoons still shows open water between them
            lab3 = np.log(srgb_to_linear(small.astype(np.float32) / 255.) + .004)
            mu, sd = lab3[ww].mean(0), lab3[ww].std(0) + 1e-3
            waterlike = (np.abs((lab3 - mu) / sd) < 2.5).all(-1)
            idx = np.arange(1, nfar + 1)
            fa = ndimage.sum(far > 0, far, idx) * dg * dg
            wl = ndimage.mean(waterlike, far, idx)
            masks[WATER] &= ~np.isin(far, idx[(fa > 40000.) & (wl < .15)])
        masks[WATER] |= ww
        report['water_evidence'] = 'OSM water polygons constrained by + united with ESA WorldCover class 80 (CC-BY-4.0)'
    bridge = rasterize(geo['bridge'], (Hc, Wc), tr_d)
    excl = rasterize(geo['exclude'], (Hc, Wc), tr_d)
    # unmapped aprons / lots / yards: grey (low-saturation), non-vegetated, unbuilt ground forming large contiguous areas
    # (after a 4 m opening and an 8 m closing that bridges parked vehicles; >= 1500 m2). Inside an aerodrome it is apron;
    # elsewhere (outside port / industrial / rail / military / construction land, whose stacked goods are not vehicles)
    # it is a paved yard admitting vehicles only.
    aer = rasterize(geo['aerodrome'], (Hc, Wc), tr_d)
    sm = small.astype(np.float32)
    mx, mn = sm.max(-1), sm.min(-1)
    grey = ((mx - mn) / np.maximum(mx, 1) < .16) & (mx > 40) & (mx < 245) & ~masks[WATER]
    r4 = max(1, int(round(2. / dg)))
    grey = ndimage.binary_closing(ndimage.binary_opening(grey, iterations=r4), iterations=2 * r4)
    grey &= ~rasterize(geo['exclude'], (Hc, Wc), tr_d)
    lg, ng = ndimage.label(grey)
    if ng:
        ar = ndimage.sum(grey, lg, np.arange(1, ng + 1)) * dg * dg
        big = np.isin(lg, np.arange(1, ng + 1)[ar >= 1500.])
        masks[AEROWAY] = masks[AEROWAY] | (big & aer)
        ctx[big & ~aer & ~rasterize(geo['no_yard'], (Hc, Wc), tr_d) & ~osm_water] = YARD
    for c in (WATER, AEROWAY, RUNWAY, PARKING, ROAD, RAIL):     # later wins
        ctx[masks[c]] = c
    ctx[bridge & (ctx == WATER)] = 0
    ctx[excl] = 0
    report['inputs'] = dict(imagery=dict(file=src, sha256=sha_file(ROOT / src), size=[W, H], gsd_m=round(gsd, 4), mode=mode),
                            osm=[dict(file=str(p.relative_to(ROOT)).replace('\\', '/') if str(p).startswith(str(ROOT)) else str(p), sha256=sha_file(p)) for p in osm_paths],
                            detection_gsd_m=round(dg, 4),
                            context_fraction={CTX[c]: round(float((ctx == c).mean()), 4) for c in CTX})
    bmask = rasterize(geo['buildings'], (Hc, Wc), tr_d)
    dets = owl_detections(ROOT / src if not Path(src).is_absolute() else Path(src), gsd, report) if use_refiner else None
    if dets is not None:
        # learned lot evidence: "parking lot full of cars" boxes on open (unmapped / port / industrial) ground become
        # parking context, so vehicle terminals and unmapped lots get the classical vehicle detection too
        lots = 0
        exc = rasterize(geo['exclude'], (Hc, Wc), tr_d)
        lin_ = srgb_to_linear(small.astype(np.float32) / 255.)
        vg = (lin_[..., 1] > lin_[..., 0] * 1.08) & (lin_[..., 1] > lin_[..., 2] * 1.08)
        for d_ in dets:
            if d_['cls'] != 'vehicle_lot' or d_['score'] < LOT_MIN:
                continue
            x1, y1, x2, y2 = (v / f for v in d_['box'])
            if not 15. <= max(x2 - x1, y2 - y1) * dg <= 400.:
                continue
            Ya, Yb, Xa, Xb = int(max(0, y1)), int(min(Hc, y2 + 1)), int(max(0, x1)), int(min(Wc, x2 + 1))
            sub = ctx[Ya:Yb, Xa:Xb]
            ok_ = (sub == 0) & ~exc[Ya:Yb, Xa:Xb] & ~masks[WATER][Ya:Yb, Xa:Xb] & ~vg[Ya:Yb, Xa:Xb]
            sub[ok_] = PARKING; lots += int(ok_.any())
        report['learned_lots'] = dict(boxes=lots, min_score=LOT_MIN)
    lab, objs = detect(small, ctx, dg, report, water_any=masks[WATER], buildings=bmask)
    if use_refiner:
        if dets is not None:
            lab, objs = refine_with_owl(dets, small, ctx, dg, f, lab, objs, report['_z'], report['_sign'], bmask, report, masks[WATER],
                                        excl=excl | rasterize(geo['exclude'], (Hc, Wc), tr_d))
    lin_s = srgb_to_linear(small.astype(np.float32) / 255.)
    sdir = sun_shadow_direction(np.log(lin_s @ np.array([.2126, .7152, .0722], np.float32) + .004), bmask, dg)
    lab = add_shadows(lab, objs, small, ctx, dg, sdir, report)
    if gsd <= 1.0:      # packed members are only separable / countable on sub-metre imagery
        lab = packed_regions(dets, small, ctx, dg, f, lab, objs, report['_z'], excl | rasterize(geo['exclude'], (Hc, Wc), tr_d) | bmask,
                             masks[WATER], report)
    # native-resolution label + context rasters
    anom = (report['_z'] > 2.0) & (ctx > 0)
    if f > 1:
        up = lambda a, dt: (lambda o: (o.__setitem__((slice(0, Hc * f), slice(0, Wc * f)), np.repeat(np.repeat(a, f, 0), f, 1)), o)[1])(np.zeros((H, W), dt))
        lab_n, ctx_n, anom_n = up(lab, np.int32), up(ctx, np.uint8), up(anom, bool)
    else:
        lab_n, ctx_n, anom_n = lab, ctx, anom
    filled_by = np.zeros((H, W), np.int32)
    if do_inpaint:
        cleaned = inpaint(native, lab_n, ctx_n, anom_n, objs, gsd, filled_by, report)
    else:
        cleaned = native.copy(); filled_by = lab_n.copy()
    report['_ctx_native'] = ctx_n
    mask = np.zeros((H, W), np.uint8)
    code = {o['id']: CLASSES[o['cls']]['code'] for o in objs}
    lut = np.zeros(max(code, default=0) + 1, np.uint8)
    for k, v in code.items():
        lut[k] = v
    mask = lut[filled_by]
    # object records in local ENU metres (footprint = oriented body rectangle)
    recs = []
    for o in objs:
        cx = ext['west_m'] + (o['cx'] + .5) * px * f
        cy = ext['north_m'] - (o['cy'] + .5) * py * f
        a = math.radians(o['heading'])
        ux, uy = math.cos(a), math.sin(a)
        hl, hw = o['L'] / 2, o['W'] / 2
        fp = [[round(cx + sx * hl * ux - sy * hw * uy, 2), round(cy + sx * hl * uy + sy * hw * ux, 2)] for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        bearing = (90. - o['heading']) % 180.
        recs.append(dict(id=o['id'], cls=o['cls'], context=o['context'], center_m=[round(cx, 2), round(cy, 2)],
                         length_m=round(o['L'], 2), width_m=round(o['W'], 2), heading_deg=round(bearing, 1), heading_ambiguous_180=True,
                         area_m2=round(o['area_m2'], 1), footprint_m=fp, residual_z=round(o['z'], 2),
                         mirror=None if o.get('mirror') is None else round(o['mirror'], 2), fill=round(o['fill'], 2),
                         est_count=max(1, int(round(o['area_m2'] / {'vehicle_group': 9.5, 'vessel_group': 45., 'vehicle_lot': 28.}[o['cls']])))
                         if o['cls'] in ('vehicle_group', 'vessel_group', 'vehicle_lot') else 1))
        if o.get('polygon_px'):
            recs[-1]['polygon_m'] = [[round(ext['west_m'] + (x + .5) * px * f, 2), round(ext['north_m'] - (y + .5) * py * f, 2)] for x, y in o['polygon_px']]
            recs[-1]['row_heading_deg'] = round((90. - o['heading']) % 180., 1)
    report['objects'] = {c: sum(1 for r in recs if r['cls'] == c) for c in CLASSES}
    report['removed_fraction'] = round(float((mask > 0).mean()), 5)
    # colour consistency: per context, mean linear colour of the cleaned context vs the original's object-free pixels
    cons = {}
    for c in CTX:
        m = ctx_n == c
        if m.sum() < 1000:
            continue
        a = srgb_to_linear(native[m].astype(np.float32) / 255.); b = srgb_to_linear(cleaned[m].astype(np.float32) / 255.)
        clean = (mask[m] == 0)
        cons[CTX[c]] = dict(orig_clean_mean=[round(float(v), 4) for v in a[clean].mean(0)], cleaned_mean=[round(float(v), 4) for v in b.mean(0)],
                            orig_mean=[round(float(v), 4) for v in a.mean(0)], removed_fraction=round(float(1 - clean.mean()), 4))
    report['colour_consistency'] = cons
    return cleaned, mask, recs, report, mode


def worldcover_water(scene, shape, ext, sx, sy, lc=None):
    """WorldCover class-80 water on the detection grid (nearest), small enclosed land patches filled; None without it."""
    lc = lc or scene.get('landcover_raster') or {}
    if not lc.get('file') or not (ROOT / lc['file']).is_file():
        return None
    a = np.asarray(Image.open(ROOT / lc['file']))
    if a.ndim != 2:
        return None
    H, W = shape
    xs = ext['west_m'] + (np.arange(W) + .5) * sx; ys = ext['north_m'] - (np.arange(H) + .5) * sy
    ci = np.clip(((xs - lc['west_m']) / (lc['east_m'] - lc['west_m']) * a.shape[1]).astype(int), 0, a.shape[1] - 1)
    ri = np.clip(((lc['north_m'] - ys) / (lc['north_m'] - lc['south_m']) * a.shape[0]).astype(int), 0, a.shape[0] - 1)
    w = a[np.ix_(ri, ci)] == 80
    if not w.any():
        return (w,)
    holes = ndimage.binary_fill_holes(w) & ~w
    if holes.any():
        hl, nh = ndimage.label(holes)
        ar = ndimage.sum(holes, hl, np.arange(1, nh + 1)) * sx * sy
        w |= np.isin(hl, np.arange(1, nh + 1)[ar <= 40000.])
    return (w,)


def png_bytes(arr, mode=None):
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buf, format='PNG', compress_level=6)
    return buf.getvalue()


def write_hashed(data, kind, ext='png'):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = sha_bytes(data)
    p = OUT_DIR / f'{kind}_{d[:16]}.{ext}'
    if p.exists() and sha_file(p) != d:
        raise ValueError(f'hash-named collision: {p}')
    if not p.exists():
        tmp = p.with_name(p.name + f'.{os.getpid()}.tmp'); tmp.write_bytes(data); os.replace(tmp, p)
    return p.relative_to(ROOT).as_posix(), d


def build_key(scene, cleaned, mask, recs, report, ctx_native=None):
    t = scene['terrain']
    cfile, csha = write_hashed(png_bytes(cleaned), 'core')
    mfile, msha = write_hashed(png_bytes(mask), 'mask')
    xfile, xsha = write_hashed(png_bytes(ctx_native), 'contexts') if ctx_native is not None else (None, None)
    ext, px, py = grid_of(scene, (cleaned.shape[1], cleaned.shape[0]))
    objs = dict(schema_version=SCHEMA, frame='local ENU metres (scene origin)', classes={k: v['code'] for k, v in CLASSES.items()},
                note='Objects photographed into the imagery and removed from it; footprint = oriented body rectangle; heading is the '
                     'major-axis compass bearing (0-180, nose / bow direction unresolved). For a later step that may place labelled 3D '
                     'models (static scenes); nothing is placed by v1.', objects=recs)
    ob = json.dumps(objs, separators=(',', ':')).encode()
    ofile, osha = write_hashed(ob, 'objects', 'json')
    return dict(schema_version=SCHEMA, generator='tools/imagery_deghost_v1.py', generator_sha256=generator_sha(),
                prepared_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
                source=dict(file=t['imagery_file'], sha256=report['inputs']['imagery']['sha256']),
                core=dict(file=cfile, sha256=csha, width=int(cleaned.shape[1]), height=int(cleaned.shape[0]), extent_m=ext),
                mask=dict(file=mfile, sha256=msha, encoding='uint8 class code of the removed object per pixel (0 = untouched)', classes={k: v['code'] for k, v in CLASSES.items()}),
                objects=dict(file=ofile, sha256=osha, count=len(recs), by_class=report['objects']),
                contexts=dict(file=xfile, sha256=xsha, encoding='uint8 detection context per source pixel', ids={v: k for k, v in CTX.items()}) if xfile else None,
                osm=report['inputs']['osm'], detection_gsd_m=report['inputs']['detection_gsd_m'],
                removed_fraction=report['removed_fraction'],
                method='OSM-context-constrained ASF residual detection + size/shape priors; exemplar copy + Poisson (harmonic) correction. '
                       'No learned model.',
                limitations=['core imagery only (context ring / collars untouched)',
                             'objects without OSM context (unmapped lots, yards, open water outside mapped polygons) are kept',
                             'low-contrast vehicles (grey on grey) and objects narrower than 1.5 detection px are kept',
                             'stall / joint lines hidden under removed objects are continued only as far as the exemplar ring aligns them'])


# ------------------------------------------------------------------------------------------------ tint patch
TINT_CLASSES = ('aircraft', 'boat', 'ship', 'vessel_group', 'train', 'vehicle_group')


def patch_tint(scene, mask_native, report, mask_sha=None):
    """Existing derived scene: fill the GroundClassV3 tint under removed footprints (dilated by the tint's low-pass
    radius) from surrounding clean tint of the same dominant class (push-pull). Returns the new ground_materials dict."""
    import copy
    import surface_classes as sc
    gm = copy.deepcopy(scene['ground_materials'])
    s3 = gm.get('surface_classes_v3')
    if not s3 or not s3.get('tint'):
        return None
    tint = dict(s3['tint'])
    prev = s3.get('tint_deghost_v1') or {}
    if prev.get('original_file'):          # re-patch from the unpatched tint, never on top of an older patch
        tint['file'], tint['sha256'] = prev['original_file'], prev.get('original_sha256')
    timg = np.asarray(Image.open(ROOT / tint['file']).convert('RGBA'))
    th, tw = timg.shape[:2]
    ext = s3.get('extent_m') or gm['extent_m']
    # removed mask resampled onto the tint grid (nearest through ENU)
    t = scene['terrain']
    e_img, px, py = grid_of(scene, (mask_native.shape[1], mask_native.shape[0]))
    xs = ext['west_m'] + (np.arange(tw) + .5) * (ext['east_m'] - ext['west_m']) / tw
    ys = ext['north_m'] - (np.arange(th) + .5) * (ext['north_m'] - ext['south_m']) / th
    ci = np.clip(((xs - e_img['west_m']) / px).astype(int), 0, mask_native.shape[1] - 1)
    ri = np.clip(((e_img['north_m'] - ys) / py).astype(int), 0, mask_native.shape[0] - 1)
    tsp = (ext['east_m'] - ext['west_m']) / tw
    # max-pool the native mask to the tint grid so small objects are not skipped
    fpool = max(1, int(round(tsp / px)))
    # the tint already excludes vehicle-sized transients (prepare_surface_classes: compact saturated blobs, shadows);
    # only objects it cannot exclude - aircraft, boats, ships, trains, packed rows - leave colour in the low-pass
    big = np.isin(mask_native, [CLASSES[k]['code'] for k in TINT_CLASSES])
    m = ndimage.maximum_filter(big, size=fpool) if fpool > 1 else big
    hit = m[np.ix_(ri, ci)]
    fwhm = float((s3.get('tint_model') or {}).get('lowpass_fwhm_m', 12.))
    hole = ndimage.binary_dilation(hit, iterations=max(1, int(round(.5 * fwhm / tsp)))) if hit.any() else hit
    if not hole.any():
        return None
    # dominant class per tint pixel from the weight textures (nearest)
    cls = None
    try:
        wts = []
        for wspec in s3['weights']:
            wa = np.asarray(Image.open(ROOT / wspec['file']).convert('RGBA'))
            wh, ww = wa.shape[:2]
            wa = wa[np.ix_(np.clip((np.arange(th) * wh / th).astype(int), 0, wh - 1), np.clip((np.arange(tw) * ww / tw).astype(int), 0, ww - 1))]
            wts.append(wa)
        cls = np.concatenate(wts, -1).argmax(-1)
    except Exception as e:
        report['tint_patch_class_warning'] = str(e)[:200]
    lin = srgb_to_linear(timg[..., :3].astype(np.float32) / 255.)
    new = lin.copy()
    groups = np.unique(cls[hole]) if cls is not None else [None]
    for g in groups:
        tgt = hole & (cls == g) if g is not None else hole
        src = ~hole & ((cls == g) if g is not None else True)
        if src.sum() < 16:
            src = ~hole
        filled = sc.push_pull_fill(np.where(src[..., None], lin, 0), src)
        new[tgt] = filled[tgt]
    out = timg.copy()
    out[..., :3] = np.clip(np.rint(linear_to_srgb(new) * 255), 0, 255).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(out, 'RGBA').save(buf, format='PNG', compress_level=6)
    data = buf.getvalue(); d = sha_bytes(data)
    rd = ROOT / 'data/rasters/surface_classes_v3'
    p = rd / f'tint_{d[:16]}.png'
    if not p.exists():
        tmp = p.with_name(p.name + f'.{os.getpid()}.tmp'); tmp.write_bytes(data); os.replace(tmp, p)
    new_t = dict(tint); new_t['file'] = p.relative_to(ROOT).as_posix(); new_t['sha256'] = d
    s3['tint'] = new_t
    s3['tint_deghost_v1'] = dict(original_file=tint['file'], original_sha256=tint.get('sha256'), mask_sha256=mask_sha, patched_fraction=round(float(hole.mean()), 5),
                                 rule='tint under removed aircraft / vessels / trains / vehicle rows (+ half the %.0f m low-pass FWHM) = push-pull of surrounding clean tint of the same dominant class' % fwhm, rule_version=2)
    report['tint_patch'] = dict(file=new_t['file'], patched_fraction=round(float(hole.mean()), 5),
                                mean_shift_linear=[round(float(v), 5) for v in (new - lin).reshape(-1, 3).mean(0)])
    return gm


# ------------------------------------------------------------------------------------------------ preview
def preview(scene, native, cleaned, mask, recs, out_dir, tag, n=4, win_m=120.):
    """Auto-selected crops (no hand-chosen coordinates): per object class family, the window with the most removed
    objects; before | after | overlay strips, JPEG."""
    from PIL import ImageDraw
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    H, W = mask.shape
    ext, px, py = grid_of(scene, (W, H))
    fams = {'aircraft': ('aircraft',), 'vessels': ('boat', 'ship', 'vessel_group'), 'vehicles': ('car', 'van_truck_bus', 'vehicle_group'), 'trains': ('train',)}
    written = []
    for fam, cl in fams.items():
        pts = [r for r in recs if r['cls'] in cl]
        if not pts:
            continue
        wm = max(win_m, 2.2 * max(r['length_m'] for r in pts)) if fam != 'vehicles' else win_m
        wm = min(wm, 600.)
        best = max(pts, key=lambda r: sum(1 for q in pts if abs(q['center_m'][0] - r['center_m'][0]) < wm / 2 and abs(q['center_m'][1] - r['center_m'][1]) < wm / 2))
        cx = (best['center_m'][0] - ext['west_m']) / px; cy = (ext['north_m'] - best['center_m'][1]) / py
        hw = int(wm / px / 2)
        x0, y0 = int(max(0, cx - hw)), int(max(0, cy - hw)); x1, y1 = int(min(W, cx + hw)), int(min(H, cy + hw))
        a = Image.fromarray(native[y0:y1, x0:x1]); b = Image.fromarray(cleaned[y0:y1, x0:x1])
        ov = a.copy(); d = ImageDraw.Draw(ov)
        mm = mask[y0:y1, x0:x1] > 0
        edge = mm & ~ndimage.binary_erosion(mm)
        arr = np.asarray(ov).copy(); arr[edge] = (255, 40, 40); ov = Image.fromarray(arr)
        scale = 640 / max(a.size)
        size = (int(a.size[0] * scale), int(a.size[1] * scale))
        strip = Image.new('RGB', (size[0] * 3 + 8, size[1]), (20, 20, 20))
        for k, im in enumerate((a, b, ov)):
            strip.paste(im.resize(size, Image.LANCZOS), (k * (size[0] + 4), 0))
        p = out_dir / f'deghost_{tag}_{fam}.jpg'
        strip.save(p, quality=90)
        written.append(dict(family=fam, file=str(p), window_m=round(wm, 1), center_m=best['center_m'],
                            objects_in_window=sum(1 for q in pts if abs(q['center_m'][0] - best['center_m'][0]) < wm / 2 and abs(q['center_m'][1] - best['center_m'][1]) < wm / 2)))
    return written


def cache_key(scene):
    """Everything the result depends on: generator, source imagery bytes, OSM extracts and the scene geometry it reads."""
    from scene_io_v1 import key_hashes
    t = scene['terrain']
    parts = dict(generator=generator_sha(), imagery=sha_file(ROOT / t['imagery_file']),
                 osm=[sha_file(q) for q in osm_source_paths(scene)],
                 scene=key_hashes(scene, [k for k in ('buildings', 'water_surfaces', 'inland_water', 'origin') if k in scene]),
                 extent=t.get('imagery_extent_m'))
    return sha_bytes(json.dumps(parts, sort_keys=True).encode())


def rebuild_surface_classes(scene_path, report):
    """Existing derived scene: rebuild GroundClassV3 surface classes (core + context ring) from the de-ghosted imagery
    (tools/prepare_surface_classes.prepare reads it through core_imagery_path / ring_imagery_path) into a temporary
    scene, then transplant only ground_materials.surface_classes_v3 and surroundings.surface_classes_v3 (keeping the
    scene's terrain and its flatten record, so no hash-bound terrain dependent changes). Other keys stay untouched."""
    import copy
    import tempfile
    import prepare_surface_classes as psc
    from scene_io_v1 import update_scene_keys
    cur = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as td:
        out = Path(td) / 'rebuilt.json'
        psc.prepare(Path(scene_path), output=out)
        new = json.loads(out.read_text(encoding='utf-8'))
    gm = copy.deepcopy(cur['ground_materials']); s3 = new['ground_materials']['surface_classes_v3']
    if 'flatten' in (gm.get('surface_classes_v3') or {}):
        s3['flatten'] = gm['surface_classes_v3']['flatten']
    s3['rebuilt_from_deghost_v1'] = dict(imagery=s3.get('inputs_used', {}).get('imagery', {}).get('file'),
                                         note='transplanted by tools/imagery_deghost_v1.py --rebuild-classes; terrain / flatten kept')
    gm['surface_classes_v3'] = s3
    values = {'ground_materials': gm}
    expect = {'ground_materials': cur['ground_materials']}
    if (new.get('surroundings') or {}).get('surface_classes_v3') and cur.get('surroundings'):
        su = copy.deepcopy(cur['surroundings']); su['surface_classes_v3'] = new['surroundings']['surface_classes_v3']
        values['surroundings'] = su; expect['surroundings'] = cur['surroundings']
    update_scene_keys(scene_path, values, expect=expect)
    # dependents keyed by / sampling the tint: paving orientation sidecar (by tint sha256) and aeroway colour medians
    try:
        import ground_paving_v1
        ground_paving_v1.main([str(scene_path)])
    except Exception as e:
        report['ground_paving_warning'] = repr(e)[:200]
    if 'aeroway_surfaces_v1' in cur:
        import subprocess
        p = subprocess.run([sys.executable, str(ROOT / 'tools/prepare_aeroway_surfaces_v1.py'), str(scene_path)], cwd=ROOT,
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
        report['aeroway_refresh'] = dict(exit=p.returncode, tail=(p.stdout + p.stderr)[-300:])
    report['surface_classes_rebuilt'] = dict(core_imagery=s3.get('rebuilt_from_deghost_v1', {}).get('imagery'),
                                             context=bool(values.get('surroundings')))


RING_SOURCES = (('imagery', ('surroundings',), 'imagery_file', 'imagery_sha256', 'imagery_extent_m'),
                ('collar', ('surroundings',), 'collar_imagery_file', 'collar_imagery_sha256', 'collar_imagery_extent_m'),
                ('features_collar', ('surroundings', 'features'), 'collar_imagery_file', 'collar_imagery_sha256', 'collar_imagery_extent_m'))


def ring_specs(scene):
    out = {}
    for name, path, fk, hk, ek in RING_SOURCES:
        o = scene
        for k in path:
            o = (o or {}).get(k) or {}
        if o.get(fk) and o.get(ek) and (ROOT / o[fk]).is_file():
            out[name] = dict(file=o[fk], sha256=o.get(hk), extent_m=o[ek], path='.'.join(path) + '.' + fk)
    return out


def ring_imagery_path(scene, name):
    """Cleaned surroundings image ('imagery', 'collar', 'features_collar') when bound to the current source, else the source."""
    spec = ring_specs(scene).get(name)
    if not spec:
        return None
    r = ((scene.get(KEY) or {}).get('rings') or {}).get(name) or {}
    if r.get('source', {}).get('file') == spec['file'] and r.get('source', {}).get('sha256') == spec['sha256'] and (ROOT / r.get('file', '_')).is_file():
        return r['file']
    return spec['file']


def _ring_job(scene, name, sp, osm_p, lc):
    """One ring / collar image (runs in a worker process; the images are independent)."""
    rep = {}
    t0 = time.time()
    try:
        cleaned, mask, recs, rep, _ = process(scene, None, rep, src=sp['file'], ext=sp['extent_m'], osm_paths=[osm_p] if osm_p else [],
                                              landcover=lc, use_refiner=True)
    except Exception as e:     # a ring that cannot be processed keeps its original image
        return name, None, repr(e)[:300]
    cf, cs = write_hashed(png_bytes(cleaned), 'ring_' + name)
    mf, ms = write_hashed(png_bytes(mask), 'ringmask_' + name)
    entry = dict(source=dict(file=sp['file'], sha256=sp['sha256'], path=sp['path']), file=cf, sha256=cs, mask=dict(file=mf, sha256=ms),
                 objects=rep.get('objects'), removed_fraction=rep.get('removed_fraction'), gsd_m=rep.get('inputs', {}).get('imagery', {}).get('gsd_m'),
                 refiner=rep.get('refiner'), seconds=round(time.time() - t0, 1))
    log('ring', name, json.dumps(entry['objects']), entry['removed_fraction'])
    return name, entry, None


def start_rings(scene):
    """Launch the ring / collar images in worker processes (concurrently with the core image); finish_rings collects
    them in ring order. Same per-image computation as before, so the same results."""
    from concurrent.futures import ProcessPoolExecutor
    import imagery_deghost_v1 as module  # importable name for the worker processes (this file may run as __main__)
    specs = ring_specs(scene)
    if not specs:
        return None
    R = max(max(abs(v) for v in sp['extent_m'].values()) for sp in specs.values())
    osm_p = overpass_extract(scene, radius=R, ring=True)
    lc = (((scene.get('surroundings') or {}).get('source') or {}).get('coastline') or {}).get('raster')
    pool = ProcessPoolExecutor(len(specs), initializer=module._worker_init)
    return pool, [pool.submit(module._ring_job, scene, name, sp, osm_p, lc) for name, sp in specs.items()]


def _worker_init():
    """Ring workers import this module afresh: apply the same in-process performance substitutes as the parent
    (tools/perf_patches_v1.py; identical results), when available."""
    try:
        import perf_patches_v1
        perf_patches_v1.patch_libraries(); perf_patches_v1.patch_deghost_module()
    except ImportError:
        pass


def finish_rings(job, report):
    out = {}
    if job is None:
        return out
    pool, futures = job
    try:
        for f in futures:
            name, entry, error = f.result()
            if error:
                report.setdefault('ring_errors', {})[name] = error
            else:
                out[name] = entry
    finally:
        pool.shutdown()
    return out


def process_rings(scene, report):
    """De-ghost the surroundings ring / collar images (aircraft, trains, vessels at their resolution; vehicles are
    below it). Own OSM extract (ring selection) over the largest image; WorldCover from the ring's coastline raster."""
    return finish_rings(start_rings(scene), report)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument('scenes', nargs='+', type=Path)
    ap.add_argument('--write', action='store_true', help='write the imagery_deghost_v1 key into each scene (scene_io_v1)')
    ap.add_argument('--patch-tint', action='store_true', help='existing derived scenes: also patch the GroundClassV3 tint')
    ap.add_argument('--preview', type=Path, help='directory for before / after crops')
    ap.add_argument('--report', type=Path)
    ap.add_argument('--force', action='store_true', help='recompute even when the cache holds this exact input set')
    ap.add_argument('--rings', action='store_true', help='also de-ghost the surroundings ring / collar images')
    ap.add_argument('--rebuild-classes', action='store_true', help='after --write: rebuild GroundClassV3 surface classes from the cleaned imagery (transplant)')
    a = ap.parse_args()
    from scene_io_v1 import update_scene_keys
    index_path = OUT_DIR / 'index.json'
    allrep = []
    for sp in a.scenes:
        sp = sp if sp.suffix == '.json' else ROOT / 'data/scenes' / f'{sp}.json'
        scene = json.loads(Path(sp).read_text(encoding='utf-8'))
        rep = dict(scene=Path(sp).name)
        t0 = time.time()
        if not (scene.get('terrain') or {}).get('imagery_file'):
            log(sp.name, 'no core imagery; nothing to do'); continue
        ck = cache_key(scene)
        index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.is_file() else {}
        hit = index.get(ck)
        ring_job = None  # rings run in worker processes while the core image is processed below
        if a.rings:
            rk = sha_bytes(json.dumps([generator_sha(), [(v['file'], v['sha256']) for v in ring_specs(scene).values()]], sort_keys=True).encode())
            if not index.get('rings_' + rk) or a.force:
                ring_job = start_rings(scene)
        if hit and not a.force and all((ROOT / hit[k]['file']).is_file() for k in ('core', 'mask', 'objects')):
            key = dict(hit)
            mask = np.asarray(Image.open(ROOT / key['mask']['file']))
            cleaned = np.asarray(Image.open(ROOT / key['core']['file']).convert('RGB')) if a.preview else None
            recs = json.loads((ROOT / key['objects']['file']).read_text())['objects']
            rep.update(cached=True, objects=key['objects']['by_class'], removed_fraction=key['removed_fraction'])
        else:
            cleaned, mask, recs, rep, _ = process(scene, sp, rep)
            key = build_key(scene, cleaned, mask, recs, rep, rep.get('_ctx_native'))
            key['cache_key'] = ck
            index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.is_file() else {}
            index[ck] = key
            tmp = index_path.with_name(f'index.json.{os.getpid()}.tmp'); tmp.write_text(json.dumps(index, indent=1), encoding='utf-8'); os.replace(tmp, index_path)
        for k in [k for k in rep if k.startswith('_')]:
            rep.pop(k)
        rep['seconds'] = round(time.time() - t0, 1)
        rep['key'] = {k: key[k] for k in ('core', 'mask', 'objects')}
        if a.preview:
            native = np.asarray(Image.open(ROOT / scene['terrain']['imagery_file']).convert('RGB'))
            rep['previews'] = preview(scene, native, cleaned, mask, recs, a.preview, Path(sp).stem.replace('_classes_v3', '').replace('_lanes_v1', ''))
        if a.rings:
            index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.is_file() else {}
            rings = index.get('rings_' + rk)
            if not rings or a.force:
                rings = finish_rings(ring_job, rep)
                index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.is_file() else {}
                index['rings_' + rk] = rings
                tmp = index_path.with_name(f'index.json.{os.getpid()}.tmp'); tmp.write_text(json.dumps(index, indent=1), encoding='utf-8'); os.replace(tmp, index_path)
            key = dict(key); key['rings'] = rings
            rep['rings'] = {k: dict(objects=v['objects'], removed_fraction=v['removed_fraction']) for k, v in rings.items()}
        if a.write:
            values = {KEY: key}
            s3 = (scene.get('ground_materials') or {}).get('surface_classes_v3') or {}
            from_clean = ((s3.get('inputs_used') or {}).get('imagery') or {}).get('file') == key['core']['file']
            gm = None
            done = s3.get('tint_deghost_v1') or {}
            if a.patch_tint and s3 and not from_clean and (done.get('mask_sha256'), done.get('rule_version')) != (key['mask']['sha256'], 2):
                gm = patch_tint(scene, mask, rep, key['mask']['sha256'])
            if gm is not None:
                values['ground_materials'] = gm
                update_scene_keys(sp, values, expect={'ground_materials': scene['ground_materials']})
            else:
                update_scene_keys(sp, values)
            rep['written'] = list(values)
            if a.rebuild_classes:
                rebuild_surface_classes(sp, rep)
        log(json.dumps({k: rep.get(k) for k in ('scene', 'objects', 'removed_fraction', 'seconds', 'written')}))
        allrep.append(rep)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(allrep, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
