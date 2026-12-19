"""MIT. Aeroway surfaces v1: airfield pavement layer (runways, taxiways, taxilanes, aprons) from OSM aeroway=* with
procedural slab joints, tyre rubber and painted markings drawn by M_AerowaySurfaceV1 (tools/author_aeroway_surfaces_v1.py,
Source/TruthTracks/TruthAerowaySurfaces.cpp). Generic: OSM tags + imagery + ICAO Annex 14 / FAA AC 150/5340-1 marking
geometry; nothing location-specific.

    prepare_aeroway_surfaces_v1.py data/scenes/<scene>.json [...] [--dry-run] [--preview out.jpg]

Writes only the scene key aeroway_surfaces_v1 (tools/scene_io_v1.py) and hash-bound layer meshes
data/aeroway_surfaces_v1/<scene>_<layer>_<sha12>.bin. Scenes without mapped paved aeroways get no key (nothing drawn).

Features (OSM preserved source of the scene, full way geometry):
  runway    aeroway=runway ways chained by shared end nodes (same ref); straight frame from the chain ends; width tag
            (m / ft) else an ICAO code prior from the length; ends inside the OSM request bbox are thresholds (end markings),
            others are not marked. Unpaved surface tags (grass, dirt, gravel ...) -> left to the ground classes.
  taxiway   aeroway=taxiway / taxilane ways buffered by width tag or a prior scaled to the aerodrome's widest runway;
            the union is split between the ways by nearest centreline (Voronoi of densified lines) so every piece has
            one centreline. Pieces inside an apron keep the apron surface and only the centre line (no edge lines).
  apron     aeroway=apron areas (ways / multipolygons) minus runways and taxiways; slab grid along the apron's dominant
            edge direction. Regions where the imagery clearly shows bare soil (warm chroma, >= 300 m2) are not paved.
  overlays  aeroway=parking_position lines -> 1.5 m ribbons carved from aprons (yellow stand lead-in line);
            aeroway=holding_position nodes on taxiways -> 3 m bands (runway holding position marking, solid on the
            holding side, dashed toward the runway).
Surface: OSM surface tag (concrete* / asphalt); paved / untagged -> imagery luminance of the feature (calibrated
surface_classes_v3 tint: >= 0.17 linear -> concrete, else asphalt).
Colour (rgb = sqrt of linear albedo): robust (median) local colour of the calibrated imagery tint over the same feature
group's own pavement (11 m windows on a 5.4 m grid), so painted lines, parked aircraft and rubber streaks in the photo do
not print into the base colour and nothing bleeds across runway / taxiway / apron edges. Imagery decides colour; scans,
slab joints and rubber streaks are mean-preserving detail. Far away (footprint ~ the photo GSD) the material returns to
the photo detail (vertex colour x photo / its 12 m mean), as GroundClassV3 does, so the look is consistent eye level -> 1.5 km.

Layer binary TAS1 (little endian): magic, uint32 vertices, uint32 triangles, per vertex float32 x y (ENU m; height is the
rendered terrain, natively), uv0 (slab axis: UE-frame unit vector), uv1 (slab joint offsets mod joint spacing, m),
uv2 (signed distance to the piece's marking line, distance to the pavement edge; m), uv3 (half width, overlay coordinate;
m), uint8 r g b a (rgb = sqrt linear albedo, a = code = kind + 8 * overlay), then uint32 indices (CCW in ENU).
UV values stay small (procedural-mesh UVs are half floats); along-runway quantities come from full-precision material
parameters (one material instance per runway).
"""
import argparse
import hashlib
import json
import math
import re
import struct
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

VERSION = 'aeroway_surfaces_v1'
OUT_DIR = ROOT / 'data' / VERSION
MAGIC = b'TAS1'
VERTEX = struct.Struct('<10f4B')
CELL_M = 2.5                     # triangulation grid (the native layer drapes each vertex on the rendered terrain)
KIND = {'apron': 0, 'runway': 1, 'taxiway': 2, 'taxiway_apron': 3, 'unpainted': 4}
OVERLAY = {'none': 0, 'hold': 1, 'stand': 2}
UNPAVED = {'grass', 'dirt', 'gravel', 'fine_gravel', 'ground', 'earth', 'sand', 'unpaved', 'compacted', 'mud', 'clay', 'grass_paver',
           'pebblestone', 'snow', 'ice', 'salt', 'water'}
# CC0 Poly Haven scans already imported by the surface library v3 (/Game/Materials/SurfacesV3/T_<scan>_*).
SURFACES = {
    # PCC: transverse joints every ~6 m along, longitudinal (paving lane) joints every 7.5 m with one on the centreline
    # (FAA AC 150/5320-6 typical 6.1 x 7.6 m strips); aprons ~5 m square slabs.
    'concrete': dict(scan='concrete_floor_03', tile_m=2.5, strip_joints=(6.0, 7.5), apron_joints=(5.0, 5.0), joint_w=.016,
                     slab_var=.035, lane_seam_m=0., hue_keep=.12, rough=1.0),
    # asphalt: no slabs; paving-lane seams every 7.5 m (subtle), slightly smoother where trafficked
    'asphalt': dict(scan='asphalt_02', tile_m=3.0, strip_joints=(0., 7.5), apron_joints=(0., 7.5), joint_w=.0, slab_var=.0,
                    lane_seam_m=7.5, hue_keep=.1, rough=.95),
}


def log(*a):
    print('[aeroway_surfaces_v1]', *a, flush=True)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(p):
    return sha_bytes(Path(p).read_bytes())


def parse_len(v):
    """OSM width / length: '45', '45 m', '200 ft', "150'" -> metres (None when unparsable)."""
    if v is None:
        return None
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*(m|ft|'|feet)?\s*", str(v))
    if not m:
        return None
    x = float(m[1])
    return x * .3048 if m[2] in ('ft', "'", 'feet') else x


def norm_surface(tags):
    s = str(tags.get('surface') or '').strip().lower()
    if not s:
        return None
    if s in UNPAVED:
        return 'unpaved'
    if s.startswith('concrete') or s in ('cement', 'concrete_plates'):
        return 'concrete'
    if s in ('asphalt', 'bitumen', 'tarmac', 'chipseal', 'asphalt_concrete'):
        return 'asphalt'
    return None   # paved / paving_stones / unknown -> imagery


# ------------------------------------------------------------------------------------------------- OSM
def load_osm(scene):
    from prepare_scene import local_point
    src = scene.get('source') or {}
    rel = src.get('preserved_file') or ((scene.get('ground_surface_evidence') or {}).get('source') or {}).get('file')
    if not rel or not (ROOT / rel).is_file():
        return None
    data = (ROOT / rel).read_bytes()
    root = ET.fromstring(data)
    o = scene['origin']; lat0, lon0 = o['latitude'], o['longitude']
    nodes, ntags = {}, {}
    for n in root.iter('node'):
        e, nn, _ = local_point(float(n.get('lat')), float(n.get('lon')), lat0, lon0, None)
        nodes[n.get('id')] = (e, nn)
        t = {x.get('k'): x.get('v') for x in n.iter('tag')}
        if t.get('aeroway'):
            ntags[n.get('id')] = t
    ways = {}
    for w in root.iter('way'):
        t = {x.get('k'): x.get('v') for x in w.iter('tag')}
        refs = [x.get('ref') for x in w.iter('nd')]
        ways[w.get('id')] = dict(id=w.get('id'), tags=t, refs=refs)
    rels = []
    for r in root.iter('relation'):
        t = {x.get('k'): x.get('v') for x in r.iter('tag')}
        if t.get('aeroway') and t.get('type') == 'multipolygon':
            rels.append(dict(id=r.get('id'), tags=t, members=[(m.get('ref'), m.get('role')) for m in r.iter('member') if m.get('type') == 'way']))
    bbox = None
    q = parse_qs(urlparse(src.get('request_url') or '').query).get('bbox')
    if q:
        w_, s_, e_, n_ = (float(x) for x in q[0].split(','))
        corners = [local_point(la, lo, lat0, lon0, None)[:2] for la, lo in ((s_, w_), (s_, e_), (n_, e_), (n_, w_))]
        bbox = Polygon(corners)
    return dict(nodes=nodes, ntags=ntags, ways=ways, rels=rels, bbox=bbox, file=rel, sha256=sha_bytes(data))


def way_coords(osm, w):
    return [osm['nodes'][r] for r in w['refs'] if r in osm['nodes']]


def ring_polys(osm, w):
    c = way_coords(osm, w)
    if len(c) < 4 or w['refs'][0] != w['refs'][-1]:
        return None
    p = shapely.make_valid(Polygon(c))
    return p if not p.is_empty and p.area > 1 else None


def multipolygon(osm, rel):
    from shapely.ops import linemerge, polygonize
    outer, inner = [], []
    for ref, role in rel['members']:
        w = osm['ways'].get(ref)
        if not w:
            continue
        c = way_coords(osm, w)
        if len(c) >= 2:
            (inner if role == 'inner' else outer).append(LineString(c))
    if not outer:
        return None
    polys = list(polygonize(linemerge(outer)))
    if not polys:
        return None
    p = shapely.union_all(polys)
    holes = list(polygonize(linemerge(inner))) if inner else []
    if holes:
        p = p.difference(shapely.union_all(holes))
    p = shapely.make_valid(p)
    return p if not p.is_empty else None


# ------------------------------------------------------------------------------------------------- imagery
class TintField:
    """Calibrated surface_classes_v3 tint (linear) or, without it, the scene imagery; robust per-group colour fields."""

    def __init__(self, scene):
        import street_ground_v1 as SG
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        sc = ((scene.get('ground_materials') or {}).get('surface_classes_v3') or {})
        t = sc.get('tint') or {}
        if t.get('file') and (ROOT / t['file']).is_file():
            a = np.asarray(Image.open(ROOT / t['file']).convert('RGB'), np.float64) / 255.
            self.ext = sc['extent_m']; self.source = dict(kind='surface_classes_v3.tint', file=t['file'], sha256=t.get('sha256'))
        else:
            tr = scene['terrain']
            from imagery_deghost_v1 import core_imagery_path   # de-ghosted core when bound: parked aircraft never colour pavement
            a = np.asarray(Image.open(ROOT / core_imagery_path(scene)).convert('RGB'), np.float64) / 255.
            self.ext = tr.get('imagery_extent_m') or tr; self.source = dict(kind='terrain.imagery_file', file=core_imagery_path(scene))
            step = max(1, int(round(1.8 / ((self.ext['east_m'] - self.ext['west_m']) / a.shape[1]))))
            a = a[::step, ::step]
        self.rgb = SG.srgb_to_linear(a); self.H, self.W = self.rgb.shape[:2]
        e = self.ext
        self.px = ((e['east_m'] - e['west_m']) / self.W, (e['north_m'] - e['south_m']) / self.H)

    def rc(self, xy):
        e = self.ext; xy = np.asarray(xy, float).reshape(-1, 2)
        return ((xy[:, 0] - e['west_m']) / (e['east_m'] - e['west_m']) * self.W - .5, (e['north_m'] - xy[:, 1]) / (e['north_m'] - e['south_m']) * self.H - .5)

    def mask(self, geom, erode_px=1):
        from rasterio import features
        from rasterio.transform import from_bounds
        from scipy import ndimage as ndi
        e = self.ext
        tr = from_bounds(e['west_m'], e['south_m'], e['east_m'], e['north_m'], self.W, self.H)
        m = features.rasterize([(geom, 1)], out_shape=(self.H, self.W), transform=tr, fill=0, dtype='uint8') > 0
        return ndi.binary_erosion(m, iterations=erode_px) if erode_px else m

    def field(self, geom, step=3, radius=3):
        """Local median colour over the geometry's own pixels on a coarse grid (step px, window radius px); holes filled
        from the nearest valid cell. Returns (grid (h, w, 3), x0 offset px, step)."""
        from numpy.lib.stride_tricks import sliding_window_view
        from scipy import ndimage as ndi
        m = self.mask(geom)
        if m.sum() < 9:
            m = self.mask(geom, 0)
        k = 2 * radius + 1
        out = []
        for ch in range(3):
            a = np.where(m, self.rgb[:, :, ch], np.nan).astype(np.float32)
            a = np.pad(a, radius, constant_values=np.nan)
            win = sliding_window_view(a, (k, k))[::step, ::step]
            with np.errstate(all='ignore'):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    out.append(np.nanmedian(win.reshape(win.shape[0], win.shape[1], -1), axis=2))
        g = np.stack(out, -1)
        bad = ~np.isfinite(g[:, :, 0])
        if bad.all():
            g[:] = .2
        elif bad.any():
            idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
            g = g[idx[0], idx[1]]
        return g, step

    def sample(self, field, xy):
        g, step = field
        c, r = self.rc(xy)
        fx = c / step; fy = r / step
        h, w = g.shape[:2]
        x0 = np.clip(np.floor(fx).astype(int), 0, max(w - 2, 0)); y0 = np.clip(np.floor(fy).astype(int), 0, max(h - 2, 0))
        u = np.clip(fx - x0, 0, 1)[:, None]; v = np.clip(fy - y0, 0, 1)[:, None]
        x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
        return g[y0, x0] * (1 - u) * (1 - v) + g[y0, x1] * u * (1 - v) + g[y1, x0] * (1 - u) * v + g[y1, x1] * u * v

    def luminance(self, geom):
        m = self.mask(geom, 0)
        if m.sum() < 4:
            return None
        y = self.rgb[m] @ np.array([.2126, .7152, .0722])
        return float(np.median(y))


def bare_ground(scene, region, min_area=300.):
    """Polygons (ENU) inside `region` where the imagery clearly shows bare soil / vegetation, not pavement: smoothed warm
    chroma (R - B) / (R + G + B) > 0.11 (dry soil, sand; pavement and paint stay below) or NDVI > 0.3, >= min_area m2."""
    from PIL import Image
    from rasterio import features
    from rasterio.transform import from_bounds
    from scipy import ndimage as ndi
    import street_ground_v1 as SG
    from imagery_deghost_v1 import core_imagery_path
    tr = scene['terrain']; f = core_imagery_path(scene); e = tr.get('imagery_extent_m') or tr
    if not f or not (ROOT / f).is_file():
        return None
    Image.MAX_IMAGE_PIXELS = None
    im = np.asarray(Image.open(ROOT / f).convert('RGB'), np.float32) / 255.
    H, W = im.shape[:2]; px = (e['east_m'] - e['west_m']) / W
    lin = SG.srgb_to_linear(im).astype(np.float32)
    warm = (lin[..., 0] - lin[..., 2]) / (lin.sum(2) + 1e-4)
    bad = ndi.gaussian_filter(warm, 4. / px) > .11
    ve = scene.get('vegetation_evidence') or {}
    if ve.get('file') and (ROOT / ve['file']).is_file():
        z = np.load(ROOT / ve['file'])
        if z['red'].shape == (H, W):
            r = z['red'].astype(np.float32); n = z['nir'].astype(np.float32)
            nd = np.where(z['valid'], (n - r) / np.maximum(n + r, 1.), 0.)
            bad |= ndi.gaussian_filter(nd, 3. / px) > .3
    t = from_bounds(e['west_m'], e['south_m'], e['east_m'], e['north_m'], W, H)
    inside = features.rasterize([(region, 1)], out_shape=(H, W), transform=t, fill=0, dtype='uint8') > 0
    bad &= inside
    bad = ndi.binary_opening(bad, iterations=2)
    polys = [shapely.geometry.shape(g) for g, v in features.shapes(bad.astype(np.uint8), mask=bad, transform=t) if v == 1]
    polys = [p.buffer(px).buffer(-px).simplify(px) for p in polys]
    polys = [p for p in polys if p.area >= min_area]
    return shapely.union_all(polys) if polys else None


# ------------------------------------------------------------------------------------------------- features
def chain_runways(osm):
    """Linear runway ways grouped by shared end nodes with a compatible ref -> list of dict(points, tags, end_nodes)."""
    ways = [w for w in osm['ways'].values() if w['tags'].get('aeroway') == 'runway' and len(w['refs']) >= 2
            and not (w['refs'][0] == w['refs'][-1] and w['tags'].get('area') != 'no')]
    parent = list(range(len(ways)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    ends = {}
    for i, w in enumerate(ways):
        for r in (w['refs'][0], w['refs'][-1]):
            for j in ends.get(r, []):
                a, b = ways[i]['tags'].get('ref'), ways[j]['tags'].get('ref')
                if not a or not b or a == b:
                    parent[find(i)] = find(j)
            ends.setdefault(r, []).append(i)
    groups = {}
    for i in range(len(ways)):
        groups.setdefault(find(i), []).append(ways[i])
    out = []
    for g in groups.values():
        pts = [osm['nodes'][r] for w in g for r in w['refs'] if r in osm['nodes']]
        refs = [r for w in g for r in w['refs'] if r in osm['nodes']]
        if len(pts) < 2:
            continue
        tags = {}
        for w in g:
            for k, v in w['tags'].items():
                tags.setdefault(k, v)
        out.append(dict(ids=[w['id'] for w in g], points=np.asarray(pts, float), refs=refs, tags=tags))
    return out


def runway_frame(rw, osm, aerodrome_bbox):
    P = rw['points']; c = P.mean(0)
    u, s, vt = np.linalg.svd(P - c)
    t = vt[0] / np.linalg.norm(vt[0])
    proj = (P - c) @ t
    i0, i1 = int(np.argmin(proj)), int(np.argmax(proj))
    a, b = P[i0], P[i1]
    t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    right = np.array([t[1], -t[0]])
    L = float(np.linalg.norm(b - a))
    tagged_len = parse_len(rw['tags'].get('length'))
    w = parse_len(rw['tags'].get('width'))
    ref_len = tagged_len or L
    if not w or not (10 <= w <= 100):
        w = 45. if ref_len >= 1800 else 30. if ref_len >= 1200 else 23. if ref_len >= 800 else 18.
    valid = [bool(aerodrome_bbox is not None and aerodrome_bbox.buffer(-1).contains(Point(p))) for p in (a, b)]
    return dict(start=a, end=b, t=t, right=right, length=L, width=w, ends_valid=valid,
                width_source='osm' if parse_len(rw['tags'].get('width')) else 'icao_prior')


def taxiway_width(tags, runway_w):
    w = parse_len(tags.get('width'))
    if w and 3 <= w <= 60:
        return w, 'osm'
    if tags.get('aeroway') == 'taxilane':
        return (15. if runway_w >= 45 else 12. if runway_w >= 30 else 7.5), 'prior'
    return (23. if runway_w >= 45 else 18. if runway_w >= 30 else 10.5), 'prior'    # ICAO code E/D, C, A/B taxiway widths


def dominant_angle(poly):
    """Length-weighted dominant edge direction (mod 90 deg) of a polygon -> angle in radians (ENU)."""
    angs, wts = [], []
    for p in getattr(poly, 'geoms', [poly]):
        if p.geom_type != 'Polygon':
            continue
        c = np.asarray(p.exterior.coords)
        d = np.diff(c, axis=0); l = np.hypot(d[:, 0], d[:, 1])
        angs.append(np.arctan2(d[:, 1], d[:, 0]) % (math.pi / 2)); wts.append(l)
    if not angs:
        return 0.
    a = np.concatenate(angs); w = np.concatenate(wts)
    z = (w * np.exp(4j * a)).sum()          # 4x angle: period 90 deg
    return float(np.angle(z) / 4.)


def f16(x):
    return float(np.float16(x))


def slab_frame(theta, origin_xy, joints):
    """Per-piece slab frame for the shader: UE-frame axis (te, -tn) quantised to half floats, joint offsets so that a
    longitudinal joint passes through origin_xy (strips: a centreline point)."""
    te, tn = f16(math.cos(theta)), f16(math.sin(theta))
    ju, jv = joints
    u0 = origin_xy[0] * te + origin_xy[1] * tn            # = dot(P_ue, (te, -tn))
    v0 = origin_xy[0] * tn - origin_xy[1] * te            # = dot(P_ue, (tn, te)) = shader v axis (-uv0.y, uv0.x)
    cu = f16(u0 % ju) if ju > 0 else 0.
    cv = f16(v0 % jv) if jv > 0 else 0.
    return (te, -tn), (cu, cv)


# ------------------------------------------------------------------------------------------------- triangulation
def triangulate(geom, cell=CELL_M):
    """Grid-clipped triangulation (global grid, so neighbouring pieces share cut vertices) -> (n, 3, 2) CCW triangles."""
    if geom is None or geom.is_empty:
        return np.zeros((0, 3, 2))
    shapely.prepare(geom)
    minx, miny, maxx, maxy = geom.bounds
    xs = np.arange(math.floor(minx / cell), math.ceil(maxx / cell)) * cell
    ys = np.arange(math.floor(miny / cell), math.ceil(maxy / cell)) * cell
    X, Y = np.meshgrid(xs, ys)
    X = X.ravel(); Y = Y.ravel()
    cells = shapely.box(X, Y, X + cell, Y + cell)
    hit = shapely.intersects(geom, cells)
    cells = cells[hit]; X = X[hit]; Y = Y[hit]
    full = shapely.contains(geom, cells)
    tris = []
    if full.any():
        x0 = X[full]; y0 = Y[full]; x1 = x0 + cell; y1 = y0 + cell
        a = np.stack([np.stack([x0, y0], 1), np.stack([x1, y0], 1), np.stack([x1, y1], 1)], 1)
        b = np.stack([np.stack([x0, y0], 1), np.stack([x1, y1], 1), np.stack([x0, y1], 1)], 1)
        tris += [a, b]
    part = cells[~full]
    if len(part):
        inter = shapely.intersection(part, geom)
        inter = inter[~shapely.is_empty(inter)]
        cdt = shapely.constrained_delaunay_triangles(inter)
        parts = shapely.get_parts(cdt)
        parts = parts[shapely.get_type_id(parts) == 3]
        if len(parts):
            parts = parts[shapely.area(parts) > 1e-6]
            coords = shapely.get_coordinates(shapely.get_exterior_ring(parts)).reshape(-1, 4, 2)[:, :3]
            tris.append(coords)
    if not tris:
        return np.zeros((0, 3, 2))
    T = np.concatenate(tris)
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    T[cross < 0] = T[cross < 0][:, [0, 2, 1]]
    return T


def index_mesh(T):
    pts = T.reshape(-1, 2)
    key = np.round(pts * 1000).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    V = np.zeros((len(uniq), 2)); V[inv.ravel()] = pts
    return V, inv.reshape(-1, 3)


def line_frame(line, xy):
    """Signed distance (right of the line positive, ENU) of points to a polyline."""
    pts = shapely.points(xy)
    s = shapely.line_locate_point(line, pts)
    foot = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(s + .5, line.length)))
    back = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(s - .5, 0.)))
    t = ahead - back; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    v = xy - foot
    side = -(t[:, 0] * v[:, 1] - t[:, 1] * v[:, 0])     # >0 right of the direction of travel
    d = np.linalg.norm(v, axis=1)
    return np.where(side >= 0, d, -d), s


# ------------------------------------------------------------------------------------------------- main build
def build(scene_path, dry_run=False, preview=None):
    t0 = time.time()
    scene_path = Path(scene_path)
    scene = json.loads(scene_path.read_text(encoding='utf-8'))
    osm = load_osm(scene)
    if osm is None:
        log(f'{scene_path.name}: no preserved OSM source (source.preserved_file); skipped')
        return None
    ter = scene['terrain']
    core = shapely.box(ter['west_m'] + 2, ter['south_m'] + 2, ter['east_m'] - 2, ter['north_m'] - 2)
    tint = TintField(scene)

    # ---- runways
    runways = []
    for rw in chain_runways(osm):
        surf = norm_surface(rw['tags'])
        if surf == 'unpaved':
            continue
        f = runway_frame(rw, osm, osm['bbox'])
        hw = f['width'] / 2
        a, b, t, r = f['start'], f['end'], f['t'], f['right']
        poly = Polygon([a + r * hw, b + r * hw, b - r * hw, a - r * hw])
        if not poly.intersects(core):
            continue
        runways.append(dict(rw, frame=f, poly=poly, surface=surf, name='runway_' + re.sub(r'[^0-9A-Za-z]+', '_', rw['tags'].get('ref') or rw['ids'][0])))
    for w in osm['ways'].values():           # runway areas (area=yes / closed ways)
        if w['tags'].get('aeroway') == 'runway' and len(w['refs']) >= 4 and w['refs'][0] == w['refs'][-1] and w['tags'].get('area') != 'no':
            p = ring_polys(osm, w)
            if p is not None and norm_surface(w['tags']) != 'unpaved' and p.intersects(core) and not any(p.within(x['poly'].buffer(5)) for x in runways):
                rr = p.minimum_rotated_rectangle; c = np.asarray(rr.exterior.coords)[:4]
                e0, e1 = c[1] - c[0], c[2] - c[1]
                if np.linalg.norm(e0) < np.linalg.norm(e1):
                    c = np.roll(c, -1, axis=0); e0, e1 = e1, e0
                mid_a = (c[0] + c[3]) / 2; mid_b = (c[1] + c[2]) / 2
                tt = (mid_b - mid_a) / np.linalg.norm(mid_b - mid_a)
                fr = dict(start=mid_a, end=mid_b, t=tt, right=np.array([tt[1], -tt[0]]), length=float(np.linalg.norm(mid_b - mid_a)),
                          width=float(np.linalg.norm(e1)), ends_valid=[False, False], width_source='area')
                runways.append(dict(ids=[w['id']], tags=w['tags'], frame=fr, poly=p, surface=norm_surface(w['tags']),
                                    name='runway_' + re.sub(r'[^0-9A-Za-z]+', '_', w['tags'].get('ref') or w['id'])))
    runways.sort(key=lambda x: -x['frame']['length'])
    max_rw = max([x['frame']['width'] for x in runways], default=30.)

    # ---- aprons
    aprons = []
    for w in osm['ways'].values():
        if w['tags'].get('aeroway') == 'apron':
            p = ring_polys(osm, w)
            if p is not None and norm_surface(w['tags']) != 'unpaved':
                aprons.append(dict(ids=[w['id']], tags=w['tags'], poly=p))
    for rel in osm['rels']:
        if rel['tags'].get('aeroway') == 'apron':
            p = multipolygon(osm, rel)
            if p is not None and norm_surface(rel['tags']) != 'unpaved':
                aprons.append(dict(ids=['r' + rel['id']], tags=rel['tags'], poly=p))
    aprons = [a for a in aprons if a['poly'].intersects(core)]

    # ---- taxiways
    taxis = []
    for w in osm['ways'].values():
        tg = w['tags']
        if tg.get('aeroway') in ('taxiway', 'taxilane') and len(w['refs']) >= 2 and w['refs'][0] != w['refs'][-1]:
            c = way_coords(osm, w)
            if len(c) < 2 or norm_surface(tg) == 'unpaved':
                continue
            line = LineString(c)
            if line.length < 1 or not line.intersects(core.buffer(60)):
                continue
            width, wsrc = taxiway_width(tg, max_rw)
            disused = tg.get('disused') == 'yes' or tg.get('abandoned') == 'yes' or 'disused:aeroway' in tg
            taxis.append(dict(ids=[w['id']], tags=tg, refs=w['refs'], line=line, hw=width / 2, width_source=wsrc, disused=disused,
                              strip=line.buffer(width / 2, quad_segs=6)))
    if not runways and not taxis and not aprons:
        log(f'{scene_path.name}: no paved aeroways mapped; nothing to do')
        return None

    rw_union = shapely.union_all([r['poly'] for r in runways]) if runways else Polygon()
    ap_union = shapely.union_all([a['poly'] for a in aprons]) if aprons else Polygon()
    tx_union = shapely.union_all([t['strip'] for t in taxis]) if taxis else Polygon()
    total = shapely.union_all([rw_union, ap_union, tx_union]).intersection(core)
    # imagery influence: bare soil / vegetation inside mapped aprons (outdated OSM, construction) stays ground
    bare = bare_ground(scene, ap_union.intersection(core)) if aprons else None
    if bare is not None:
        bare = bare.difference(rw_union.buffer(1)).difference(tx_union.buffer(1))
        ap_union = ap_union.difference(bare)
        total = total.difference(bare)
    # buildings: no pavement drawn under footprints
    bpolys = []
    for b in scene.get('buildings') or []:
        fp = b.get('footprint')
        if fp and len(fp) >= 3:
            try:
                bp = shapely.make_valid(Polygon([p[:2] for p in fp]))
                if bp.intersects(total):
                    bpolys.append(bp)
            except Exception:
                pass
    bld = shapely.union_all(bpolys) if bpolys else None
    if bld is not None:
        total = total.difference(bld)
    shapely.prepare(total)
    boundary = total.boundary

    # ---- surfaces
    def decide(tags, geom):
        s = norm_surface(tags)
        if s in ('concrete', 'asphalt'):
            return s, 'osm'
        y = tint.luminance(geom.intersection(core)) if not geom.intersection(core).is_empty else None
        return ('concrete' if (y is not None and y >= .17) else 'asphalt'), ('imagery_luminance=%.3f' % y if y is not None else 'default')
    for r in runways:
        r['surface'], r['surface_source'] = decide(r['tags'], r['poly'])
    for a in aprons:
        a['surface'], a['surface_source'] = decide(a['tags'], a['poly'])
        a['theta'] = dominant_angle(a['poly']); a['origin'] = np.asarray(a['poly'].representative_point().coords[0])
    for t in taxis:
        t['surface'], t['surface_source'] = decide(t['tags'], t['strip'])

    # ---- pieces: runway > taxiway (Voronoi between centrelines) > apron
    pieces = []      # dict(geom, group, layer, kind, surface, theta, origin, line, hw, overlay...)
    taken = Polygon()
    for r in runways:
        g = r['poly'].difference(taken).intersection(total)
        taken = taken.union(r['poly'])
        if g.is_empty:
            continue
        f = r['frame']
        theta = math.atan2(f['t'][1], f['t'][0])
        pieces.append(dict(geom=g, group='runway', layer=r['name'], kind=KIND['runway'], surface=r['surface'], theta=theta,
                           origin=(f['start'] + f['end']) / 2, joints=SURFACES[r['surface']]['strip_joints'], line=None, hw=f['width'] / 2))
    if taxis:
        tx_area = tx_union.difference(taken).intersection(total)
        seeds, owner = [], []
        for i, t in enumerate(taxis):
            n = max(2, int(t['line'].length / 1.0) + 1)
            p = shapely.get_coordinates(shapely.line_interpolate_point(t['line'], np.linspace(0, t['line'].length, n)))
            seeds.append(p); owner.append(np.full(len(p), i))
        seeds = np.concatenate(seeds); owner = np.concatenate(owner)
        seeds, ui = np.unique(np.round(seeds, 3), axis=0, return_index=True); owner = owner[ui]
        vor = shapely.voronoi_polygons(shapely.multipoints(seeds), extend_to=tx_area.envelope.buffer(50))
        cells = shapely.get_parts(vor)
        tree = shapely.STRtree(shapely.points(seeds))
        cell_owner = np.full(len(cells), -1)
        ci, si = tree.query(cells, predicate='contains')
        cell_owner[ci] = owner[si]
        for i, t in enumerate(taxis):
            region = shapely.union_all(cells[cell_owner == i]) if (cell_owner == i).any() else Polygon()
            g = tx_area.intersection(region)
            if g.is_empty:
                continue
            c0 = np.asarray(t['line'].coords)
            theta = math.atan2(c0[-1, 1] - c0[0, 1], c0[-1, 0] - c0[0, 0])
            for sub, inside in ((g.difference(ap_union), False), (g.intersection(ap_union), True)):
                sub = shapely.make_valid(sub)
                if sub.is_empty or sub.area < .5:
                    continue
                surf, th, org = t['surface'], theta, c0[0]
                if inside and aprons:      # on an apron: the apron's surface and its continuous slab grid, only the paint differs
                    cen = sub.representative_point()
                    best = max(aprons, key=lambda a: a['poly'].intersection(sub.buffer(1)).area if a['poly'].distance(cen) < 50 else -1)
                    surf, th, org = best['surface'], best['theta'], best['origin']
                kind = KIND['unpainted'] if t['disused'] else (KIND['taxiway_apron'] if inside else KIND['taxiway'])
                pieces.append(dict(geom=sub, group='apron' if inside else 'taxiway', layer=surf, kind=kind, surface=surf, theta=th,
                                   origin=org, joints=SURFACES[surf]['apron_joints' if inside else 'strip_joints'], line=t['line'], hw=t['hw'], taxi=i))
        taken = taken.union(tx_union)
    for a in aprons:
        g = a['poly'].intersection(ap_union).difference(taken).intersection(total)
        taken = taken.union(a['poly'])
        g = shapely.make_valid(g)
        if g.is_empty or g.area < 1:
            continue
        pieces.append(dict(geom=g, group='apron', layer=a['surface'], kind=KIND['apron'], surface=a['surface'], theta=a['theta'],
                           origin=a['origin'], joints=SURFACES[a['surface']]['apron_joints'], line=None, hw=0.))

    # ---- overlays: stand lead-in lines (parking_position ways) carved from apron pieces, holding positions from taxiways
    stands = []
    for w in osm['ways'].values():
        if w['tags'].get('aeroway') == 'parking_position' and len(w['refs']) >= 2:
            c = way_coords(osm, w)
            if len(c) >= 2 and LineString(c).length > 2:
                stands.append(LineString(c))
    holds = []
    for nid, tg in osm['ntags'].items():
        if tg.get('aeroway') != 'holding_position':
            continue
        for i, t in enumerate(taxis):
            if nid in t['refs'] and not t['disused']:
                p = np.asarray(osm['nodes'][nid]); s = t['line'].project(Point(p))
                a_ = np.asarray(t['line'].interpolate(max(s - 2, 0)).coords[0]); b_ = np.asarray(t['line'].interpolate(min(s + 2, t['line'].length)).coords[0])
                tt = (b_ - a_) / max(np.linalg.norm(b_ - a_), 1e-6)
                # toward the runway: the direction along the taxiway whose point 25 m away is nearer the runway area
                if not rw_union.is_empty:
                    da = rw_union.distance(Point(p + 25 * tt)); db = rw_union.distance(Point(p - 25 * tt))
                    if db < da:
                        tt = -tt
                holds.append(dict(p=p, t=tt, taxi=i, hw=t['hw']))
                break
    new = []
    for pc in pieces:
        if pc['group'] == 'runway':
            new.append(pc); continue
        g = pc['geom']
        if pc['kind'] in (KIND['taxiway'], KIND['taxiway_apron']):
            for h in holds:       # the band spans the holding taxiway's full width, whichever Voronoi pieces it crosses
                r_ = np.array([h['t'][1], -h['t'][0]])
                band = Polygon([h['p'] - 1.5 * h['t'] - r_ * (h['hw'] + 1), h['p'] + 1.5 * h['t'] - r_ * (h['hw'] + 1),
                                h['p'] + 1.5 * h['t'] + r_ * (h['hw'] + 1), h['p'] - 1.5 * h['t'] + r_ * (h['hw'] + 1)])
                cut = g.intersection(band)
                if not cut.is_empty and cut.area > .5:
                    new.append(dict(pc, geom=cut, overlay=OVERLAY['hold'], hold=h, line=taxis[h['taxi']]['line'], hw=h['hw'])); g = g.difference(band)
        if pc['kind'] == KIND['apron'] and stands:
            for sl in stands:
                rib = sl.buffer(.75, cap_style='flat')
                cut = g.intersection(rib)
                if not cut.is_empty and cut.area > .2:
                    new.append(dict(pc, geom=cut, overlay=OVERLAY['stand'], stand=sl)); g = g.difference(rib)
        if not g.is_empty and g.area > .2:
            new.append(dict(pc, geom=g))
    pieces = new

    # ---- colour fields per group (runway / taxiway / apron pavement only)
    fields = {}
    for grp in ('runway', 'taxiway', 'apron'):
        gg = [p['geom'] for p in pieces if p['group'] == grp]
        if gg:
            fields[grp] = tint.field(shapely.union_all(gg))

    # ---- triangulate + attributes, grouped into layers
    layers = {}
    for pc in pieces:
        T = triangulate(pc['geom'])
        if not len(T):
            continue
        V, F = index_mesh(T)
        n = len(V)
        (ax, ay), (cu, cv) = slab_frame(pc['theta'], pc['origin'], pc['joints'])
        uv0 = np.tile([ax, ay], (n, 1)); uv1 = np.tile([cu, cv], (n, 1))
        dline = np.full(n, 99.)
        if pc['line'] is not None:
            dline, _ = line_frame(pc['line'], V)
        dedge = np.minimum(shapely.distance(shapely.points(V), boundary), 30.)
        ov = pc.get('overlay', 0); oc = np.full(n, 99.)
        if ov == OVERLAY['hold']:
            h = pc['hold']; oc = (V - h['p']) @ h['t']
        elif ov == OVERLAY['stand']:
            oc, _ = line_frame(pc['stand'], V)
        uv2 = np.stack([np.clip(dline, -99, 99), dedge], 1)
        uv3 = np.stack([np.full(n, pc['hw']), np.clip(oc, -99, 99)], 1)
        col = np.clip(tint.sample(fields[pc['group']], V), .01, .9)
        rgb = np.round(np.sqrt(col) * 255).astype(np.uint8)
        code = pc['kind'] + 8 * ov
        L = layers.setdefault(pc['layer'], dict(V=[], F=[], A=[], C=[], n=0, surface=pc['surface'], group=pc['group'], area=0.))
        L['V'].append(V); L['F'].append(F + L['n']); L['n'] += n; L['area'] += pc['geom'].area
        L['A'].append(np.concatenate([uv0, uv1, uv2, uv3], 1)); L['C'].append(np.concatenate([rgb, np.full((n, 1), code, np.uint8)], 1))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = scene_path.stem
    records = []
    for name, L in layers.items():
        V = np.concatenate(L['V']); F = np.concatenate(L['F']); A = np.concatenate(L['A']); C = np.concatenate(L['C'])
        A16 = A.astype(np.float16).astype(np.float32)        # exactly what the GPU sees (half-float UVs)
        buf = bytearray(MAGIC + struct.pack('<II', len(V), len(F)))
        rec = np.zeros(len(V), dtype=[('xy', '<f4', 2), ('a', '<f4', 8), ('c', 'u1', 4)])
        rec['xy'] = V; rec['a'] = A16; rec['c'] = C
        buf += rec.tobytes() + F.astype('<u4').tobytes()
        digest = sha_bytes(bytes(buf))
        rel = f'data/{VERSION}/{stem}_{name}_{digest[:12]}.bin'
        if not dry_run:
            (ROOT / rel).write_bytes(bytes(buf))
        s = SURFACES[L['surface']]
        mat = dict(scan=s['scan'], tile_m=s['tile_m'], joint_w=s['joint_w'], slab_var=s['slab_var'], lane_seam_m=s['lane_seam_m'],
                   hue_keep=s['hue_keep'], rough=s['rough'], strip_joints=list(s['strip_joints']), apron_joints=list(s['apron_joints']))
        lib = json.loads((ROOT / 'data/assets/surfaces_v3/library_v3.json').read_text())['assets'].get(s['scan'], {})
        mat['scan_mean'] = [round(float(x), 5) for x in (lib.get('mean_linear_rgb') or (.2, .2, .2))]
        r = dict(name=name, group=L['group'], surface=L['surface'], file=rel, sha256=digest, vertices=int(len(V)), triangles=int(len(F)),
                 area_m2=round(L['area'], 1), material=mat)
        rw = next((x for x in runways if x['name'] == name), None)
        if rw is not None:
            f = rw['frame']; t = f['t']; rt = f['right']
            r['runway'] = dict(osm_ways=rw['ids'], ref=rw['tags'].get('ref'), dir_ue=[float(t[0]), float(-t[1])],
                               s0=float(f['start'] @ t), c0=float(((f['start'] + f['end']) / 2) @ rt), length_m=round(f['length'], 2),
                               half_width_m=round(f['width'] / 2, 3), width_source=f['width_source'], ends_valid=f['ends_valid'],
                               start_enu=[round(float(x), 2) for x in f['start']], end_enu=[round(float(x), 2) for x in f['end']],
                               surface_source=rw['surface_source'])
        records.append(r)
    records.sort(key=lambda r: (r['group'] != 'runway', r['name']))
    gen_sha = file_sha(Path(__file__))
    key = dict(schema_version=1, generator='tools/prepare_aeroway_surfaces_v1.py', generator_sha256=gen_sha,
               prepared_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               source=dict(provider='OpenStreetMap contributors', license='ODbL-1.0', attribution_url='https://www.openstreetmap.org/copyright',
                           file=osm['file'], sha256=osm['sha256']),
               colour_source=tint.source, cell_m=CELL_M, height='rendered terrain (native RenderedTerrainHeight) + offset_m', offset_m=.025,
               layers=records,
               features=dict(runways=[dict(name=r['name'], ref=r['tags'].get('ref'), surface=r['surface'], surface_source=r['surface_source'],
                                           width_m=round(r['frame']['width'], 2), length_m=round(r['frame']['length'], 1), ends_valid=r['frame']['ends_valid'])
                                      for r in runways],
                             taxiways=len(taxis), aprons=len(aprons), stand_lines=len(stands), holding_positions=len(holds),
                             bare_ground_removed_m2=round(bare.area, 1) if bare is not None else 0.,
                             surfaces={k: sum(1 for t in taxis if t['surface'] == k) for k in ('concrete', 'asphalt')}),
               markings=dict(runway='ICAO Annex 14 ch.5: threshold stripes (count by width), aiming point, touchdown zone pairs, '
                                    'centreline 30 m / 20 m gaps, side stripes; only at ends inside the OSM request bbox',
                             taxiway='continuous yellow centreline 0.15 m; single edge line 0.15 m where the taxiway edge is a pavement edge; '
                                     'runway holding position (2 solid + 2 dashed) at OSM holding_position nodes',
                             apron='yellow stand lead-in lines from OSM parking_position ways (none invented)',
                             rubber='tyre deposits in runway touchdown zones (mean-preserving streak detail)'),
               limitations=['Runway designation numbers / letters, taxiway guidance signs, enhanced centrelines, ILS critical-area '
                            'and apron safety lines are not drawn',
                            'Displaced thresholds, blast pads and runway shoulders are not modelled; widths default to ICAO priors',
                            'Pavement under parked aircraft keeps the median pavement colour (aircraft are dynamic fleet actors)',
                            'Marking geometry is generic ICAO/FAA practice, not surveyed paint'])
    log(f'{scene_path.name}: runways={len(runways)} taxiways={len(taxis)} aprons={len(aprons)} stands={len(stands)} holds={len(holds)} '
        f'layers={len(records)} triangles={sum(r["triangles"] for r in records)} area={sum(r["area_m2"] for r in records):.0f} m2 '
        f'bare_removed={key["features"]["bare_ground_removed_m2"]} m2 ({time.time() - t0:.1f}s)')
    for r in records:
        log(f'  {r["name"]:18s} {r["group"]:8s} {r["surface"]:9s} tris={r["triangles"]:7d} area={r["area_m2"]:9.0f}')
    if preview:
        write_preview(scene, pieces, runways, preview)
    if not dry_run:
        from scene_io_v1 import update_scene_keys
        update_scene_keys(scene_path, {VERSION: key})
        log('wrote', scene_path)
    return key


def write_preview(scene, pieces, runways, out):
    """Top-down QA image: imagery with pieces outlined by kind (red runway, yellow taxiway, cyan taxiway-in-apron, blue
    apron, magenta overlays)."""
    from PIL import Image, ImageDraw
    Image.MAX_IMAGE_PIXELS = None
    tr = scene['terrain']; e = tr.get('imagery_extent_m') or tr
    im = Image.open(ROOT / tr['imagery_file']).convert('RGB')
    W, H = im.size
    d = ImageDraw.Draw(im)

    def px(c):
        return [((x - e['west_m']) / (e['east_m'] - e['west_m']) * W, (e['north_m'] - y) / (e['north_m'] - e['south_m']) * H) for x, y in c]
    colours = {0: (40, 90, 255), 1: (255, 40, 40), 2: (255, 230, 0), 3: (0, 230, 230), 4: (150, 150, 150)}
    for pc in pieces:
        col = (255, 0, 255) if pc.get('overlay') else colours[pc['kind']]
        for p in getattr(pc['geom'], 'geoms', [pc['geom']]):
            if p.geom_type == 'Polygon':
                d.line(px(p.exterior.coords), fill=col, width=2)
    for r in runways:
        f = r['frame']
        for ok, p in zip(f['ends_valid'], (f['start'], f['end'])):
            q = px([p])[0]
            d.ellipse([q[0] - 9, q[1] - 9, q[0] + 9, q[1] + 9], outline=(0, 255, 0) if ok else (255, 0, 0), width=3)
    im.resize((W // 2, H // 2)).save(out, quality=88)
    log('preview', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--preview', help='write a top-down QA JPEG (single scene)')
    a = ap.parse_args()
    for s in a.scenes:
        build(s, a.dry_run, a.preview)


if __name__ == '__main__':
    main()
