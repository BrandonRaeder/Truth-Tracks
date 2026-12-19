"""MIT. Street-level ground detail v1: kerbs, drop kerbs, gutters, regional sidewalk paving, carriageway surfaces from OSM
(setts / cobbles / pavers / concrete / gravel / dirt), asphalt-to-verge shoulders. Generic and data-driven (OSM + imagery +
regional priors from tools/street_ground_v1.py); nothing location-specific.

    prepare_street_ground_v1.py data/scenes/<scene>.json [...] [--dry-run]
    prepare_street_ground_v1.py views data/scenes/<scene>.json [...] [--out reports/benchmark/kerbs_views_v1.json]

Writes only the scene key street_ground_v1 (tools/scene_io_v1.py; inputs road_surfaces / roads / road_wear_v2 re-checked) and
hash-bound layer meshes data/street_ground_v1/<scene>_<layer>_<sha12>.bin. road_surfaces is never modified (hash-bound by
lake-bed / ground-role proofs): natively the layer replaces the drawn road_surfaces.sidewalk + curbs, hides the asphalt
triangles it resurfaces and the paint / wear triangles on unpaved carriageways (TruthStreetGround.cpp; TT_STREET_GROUND=0 or
-TTNoStreetGround draws the previous surfaces).

Geometry (ENU m, z = absolute rendered height; asphalt top = baked z + 4 cm stays the vehicle contact surface):
  sidewalk   road_surfaces.sidewalk re-drawn at top = baked z + 4 cm + kerb reveal R (regional / road class prior, OSM
             kerb:height; smoothed over the mesh so corners have no steps), lowered to R_low at drop kerbs. Drop kerbs:
             crowd walk-graph crossing ends (the same ends street furniture puts tactile pads on), OSM barrier=kerb
             kerb=lowered|flush|no nodes, OSM highway=crossing nodes, driveway / service-road mouths; OSM kerb=raised vetoes.
             Each has a flat 0.8 m landing at the kerb (tactile pads lie flat) and 1:12 ramps / flares (the whole width of a
             narrow sidewalk dips). Triangles near ramps are re-meshed at 0.45 m. Paving class per triangle: OSM footway /
             sidewalk surface within 3 m, road sidewalk:surface tags, old-fabric roads (sett / cobble / paving-stone streets),
             else the regional default for the street class. UV = (along, from-kerb) of the nearest street (slab joints and
             paver courses follow the kerb). Colour: lit-pixel median of the scene imagery when <= 0.6 m/px, else the class
             prior with the imagery tint hue.
  kerb       carriageway-facing sidewalk boundary: top band (stone width), 12 mm chamfer, battered face embedded 1 cm below
             the asphalt; follows the ramps; regional stone (granite / concrete / blocks) and optional painted stripes.
  edging     back edges of raised sidewalks: vertical face + a 0.25-0.6 m verge berm fading into the terrain (imagery tint).
  gutter     regional concrete pan / sett channel conformed to the asphalt beside kerbs (+3 mm).
  carriageway  asphalt triangles of roads whose OSM surface (or <= 0.6 m imagery: bright, grey roads) is not asphalt.
  edge       asphalt edges without kerb / sidewalk / building / water: gravel shoulder (rural) or dust edge (built-up), or the
             unpaved road's own material, fading (dithered) into the terrain coloured by the imagery tint.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import street_ground_v1 as SG  # noqa: E402

LANDING_M = .8          # flat lowered landing behind a drop kerb (tactile pads 0.15-0.75 m behind the kerb)
RAMP_SLOPE = 1 / 12.    # ADA / BS 8300 maximum ramp gradient
STEP_ZONE = .45         # re-mesh resolution near ramps
LOWERED = {'crossing': .015, 'lowered': .02, 'flush': .005, 'no': .005, 'driveway': .03}


def log(*a):
    print('[street_ground_v1]', *a, flush=True)


def sha_json(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def smooth01(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------------------------------------- mesh helpers

def _cover_union(polys):
    """Fast coverage union of mesh triangles; falls back to a robust union when the triangles are not cleanly noded."""
    try:
        return shapely.coverage_union_all(polys)
    except shapely.errors.GEOSException:
        return shapely.union_all(shapely.make_valid(polys)).buffer(0)

class TriField:
    """Point location + barycentric interpolation on a triangle mesh (ENU x, y)."""

    def __init__(self, V, F):
        self.V = np.asarray(V, float); self.F = np.asarray(F, np.int64).reshape(-1, 3)
        t = self.V[self.F]
        a = t[:, 1, :2] - t[:, 0, :2]; b = t[:, 2, :2] - t[:, 0, :2]
        self.ok = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-10
        rings = np.concatenate([t[:, :, :2], t[:, :1, :2]], 1)
        self.polys = np.full(len(self.F), None, object)
        self.polys[self.ok] = shapely.polygons(rings[self.ok])
        self.idx = np.flatnonzero(self.ok)
        self.tree = shapely.STRtree(self.polys[self.ok]) if self.ok.any() else None

    def locate(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        tri = np.full(len(xy), -1, np.int64)
        if self.tree is None or not len(xy):
            return tri
        pi, ti = self.tree.query(shapely.points(xy), predicate='intersects')
        if len(pi):
            first = np.unique(pi, return_index=True)[1]
            tri[pi[first]] = self.idx[ti[first]]
        return tri

    def bary(self, xy, tri):
        xy = np.asarray(xy, float).reshape(-1, 2)
        t = self.V[self.F[np.maximum(tri, 0)]]
        a, b, c = t[:, 0, :2], t[:, 1, :2], t[:, 2, :2]
        v0 = b - a; v1 = c - a; v2 = xy - a
        d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1); d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        den = np.where(np.abs(den) < 1e-18, 1e-18, den)
        v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
        return np.column_stack((1 - v - w, v, w))

    def eval(self, xy, values, tri=None):
        """values: per-vertex (N,) or (N, k); returns (interpolated, found)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        if tri is None:
            tri = self.locate(xy)
        found = tri >= 0
        vals = np.asarray(values, float)
        w = self.bary(xy, tri)
        f = self.F[np.maximum(tri, 0)]
        if vals.ndim == 1:
            out = (vals[f] * w).sum(1)
        else:
            out = (vals[f] * w[:, :, None]).sum(1)
        return out, found


def boundary_loops(V, F):
    """Oriented boundary loops of a CCW triangle mesh (interior on the left); tolerant of non-manifold input."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    tri = np.concatenate([np.arange(len(F))] * 3)
    key = np.minimum(e[:, 0], e[:, 1]) * (len(V) + 1) + np.maximum(e[:, 0], e[:, 1])
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bmask = cnt[inv] == 1
    be = e[bmask]; bt = tri[bmask]
    nxt = defaultdict(list)
    for k, (a, b) in enumerate(be):
        nxt[int(a)].append(k)
    used = np.zeros(len(be), bool); loops = []
    for start in range(len(be)):
        if used[start]:
            continue
        loop = []; k = start
        while k is not None and not used[k]:
            used[k] = True; loop.append(k)
            cand = [j for j in nxt[int(be[k][1])] if not used[j]]
            k = cand[0] if cand else None
        loops.append([(int(be[j][0]), int(be[j][1]), int(bt[j])) for j in loop])
    return loops


def grid_mesh(poly, step):
    """CCW triangles (list of (3,2) arrays) of a polygon split into step x step boxes (constrained Delaunay per piece)."""
    out = []
    if poly.is_empty:
        return out
    xmin, ymin, xmax, ymax = poly.bounds
    for x in range(math.floor(xmin / step), math.ceil(xmax / step)):
        for y in range(math.floor(ymin / step), math.ceil(ymax / step)):
            piece = poly.intersection(shapely.box(x * step, y * step, (x + 1) * step, (y + 1) * step))
            out += cdt(piece)
    return out


def cdt(geom):
    out = []
    for p in getattr(geom, 'geoms', [geom]):
        if p.geom_type == 'Polygon' and p.area > 1e-8:
            for t in shapely.constrained_delaunay_triangles(p).geoms:
                c = np.asarray(shapely.geometry.polygon.orient(t, 1).exterior.coords)[:3]
                out.append(c)
        elif p.geom_type in ('MultiPolygon', 'GeometryCollection'):
            out += cdt(p)
    return out


class MeshOut:
    """Accumulates un-welded per-group vertices / triangles for one layer."""

    def __init__(self):
        self.p = []; self.uv = []; self.uv1 = []; self.c = []; self.t = []; self.n = 0

    def add(self, p, uv, uv1, c, tris):
        p = np.asarray(p, float).reshape(-1, 3)
        k = len(p)
        self.p.append(p); self.uv.append(np.asarray(uv, float).reshape(-1, 2))
        self.uv1.append(np.broadcast_to(np.asarray(uv1, float), (k, 2)).copy() if np.ndim(uv1) == 1 else np.asarray(uv1, float).reshape(-1, 2))
        self.c.append(np.broadcast_to(np.asarray(c, np.uint8), (k, 4)).copy() if np.ndim(c) == 1 else np.asarray(c, np.uint8).reshape(-1, 4))
        self.t.append(np.asarray(tris, np.int64).reshape(-1, 3) + self.n)
        self.n += k

    def arrays(self):
        if not self.n:
            return None
        return (np.concatenate(self.p), np.concatenate(self.uv), np.concatenate(self.uv1), np.concatenate(self.c), np.concatenate(self.t))


def orient_tris(P, T, desired):
    """Flip triangles whose ENU normal points away from desired (per-triangle (M,3) or (3,))."""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    n = np.cross(b - a, c - a)
    d = np.asarray(desired, float)
    dot = (n * d).sum(1) if d.ndim == 2 else n @ d
    T = T.copy(); flip = dot < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return T


def strip_quads(nrows, ncols, closed=False):
    """Triangles of a (ncols x nrows) vertex lattice stored column-major (col * nrows + row)."""
    tris = []
    cols = ncols if closed else ncols - 1
    for i in range(cols):
        j = (i + 1) % ncols
        for r in range(nrows - 1):
            a = i * nrows + r; b = j * nrows + r; c = j * nrows + r + 1; d = i * nrows + r + 1
            tris += [(a, b, c), (a, c, d)]
    return np.asarray(tris, np.int64).reshape(-1, 3)


# ------------------------------------------------------------------------------------------------- evidence
def osm_evidence(scene):
    """Kerb / crossing nodes and footway / pedestrian ways with tags, in scene ENU (preserved extract or cached Overpass)."""
    from prepare_scene import local_point
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']
    nodes, ways, source = [], [], None
    try:
        from osm_street_furniture_v2 import _local_source
        payload, path = _local_source(scene)
    except Exception:  # noqa: BLE001
        payload, path = None, None
    if payload is not None:
        import xml.etree.ElementTree as ET
        root = ET.fromstring(payload); coords = {}
        for n in root.iter('node'):
            lat, lon = float(n.get('lat')), float(n.get('lon')); coords[n.get('id')] = (lat, lon)
            tags = {t.get('k'): t.get('v') for t in n.findall('tag')}
            if tags.get('barrier') == 'kerb' or 'kerb' in tags or tags.get('highway') == 'crossing' or 'crossing' in tags:
                nodes.append(dict(id=n.get('id'), xy=local_point(lat, lon, lat0, lon0, None)[:2], tags=tags))
        for w in root.iter('way'):
            tags = {t.get('k'): t.get('v') for t in w.findall('tag')}
            if tags.get('highway') in ('footway', 'pedestrian', 'path', 'cycleway', 'steps') or tags.get('area:highway'):
                g = [coords[nd.get('ref')] for nd in w.findall('nd') if nd.get('ref') in coords]
                if len(g) >= 2:
                    ways.append(dict(id=w.get('id'), tags=tags, xy=[local_point(a, b, lat0, lon0, None)[:2] for a, b in g]))
        source = dict(kind='scene_osm_extract', file=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                      sha256=hashlib.sha256(payload).hexdigest())
    else:
        try:
            from prepare_crowd_v1 import cached_overpass
            data, src = cached_overpass(scene)
        except Exception:  # noqa: BLE001
            data, src = None, None
        if data:
            for e in data.get('elements', []):
                tags = e.get('tags', {})
                if e.get('type') == 'way' and 'geometry' in e and (tags.get('highway') in ('footway', 'pedestrian', 'path', 'cycleway', 'steps')):
                    ways.append(dict(id=str(e['id']), tags=tags, xy=[local_point(p['lat'], p['lon'], lat0, lon0, None)[:2] for p in e['geometry']]))
            source = dict(kind='overpass_cache', request_url=src.get('request_url'), sha256=src.get('sha256'))
        try:
            import osm_street_furniture_v2 as osm2
            rec = osm2.load(scene, False, False)
            if rec:
                for n in rec['nodes']:
                    tags = n['tags']
                    if tags.get('barrier') == 'kerb' or 'kerb' in tags or tags.get('highway') == 'crossing' or 'crossing' in tags:
                        nodes.append(dict(id=n['id'], xy=local_point(n['lat'], n['lon'], lat0, lon0, None)[:2], tags=tags))
                source = dict(source or {}, nodes=osm2.path_for(scene).relative_to(ROOT).as_posix())
        except Exception:  # noqa: BLE001
            pass
    return nodes, ways, source


class Imagery:
    """Scene imagery (terrain.imagery_file) lit-pixel colour sampler; None when coarser than 0.6 m/px."""

    def __init__(self, scene):
        self.ok = False
        t = scene.get('terrain') or {}
        f, ext = t.get('imagery_file'), t.get('imagery_extent_m')
        if not f or not ext or not (ROOT / f).is_file():
            return
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(ROOT / f)
        self.px = (ext['east_m'] - ext['west_m']) / im.size[0]
        if self.px > .6:
            return
        self.img = np.asarray(im.convert('RGB')); self.ext = ext; self.h, self.w = self.img.shape[:2]; self.ok = True

    def colour(self, poly, min_px=60):
        if not self.ok or poly is None or poly.is_empty:
            return None
        from PIL import Image, ImageDraw
        e = self.ext; px = self.px; minx, miny, maxx, maxy = poly.bounds
        c0 = int(math.floor((minx - e['west_m']) / px)) - 1; c1 = int(math.ceil((maxx - e['west_m']) / px)) + 1
        r0 = int(math.floor((e['north_m'] - maxy) / px)) - 1; r1 = int(math.ceil((e['north_m'] - miny) / px)) + 1
        if c0 < 0 or r0 < 0 or c1 > self.w or r1 > self.h or c1 - c0 < 2 or r1 - r0 < 2 or (c1 - c0) * (r1 - r0) > 6e6:
            return None
        mask = Image.new('L', (c1 - c0, r1 - r0), 0); d = ImageDraw.Draw(mask)
        for p in getattr(poly, 'geoms', [poly]):
            if p.geom_type != 'Polygon':
                continue
            d.polygon([((x - e['west_m']) / px - c0, (e['north_m'] - y) / px - r0) for x, y in p.exterior.coords], fill=255)
            for hole in p.interiors:
                d.polygon([((x - e['west_m']) / px - c0, (e['north_m'] - y) / px - r0) for x, y in hole.coords], fill=0)
        m = np.asarray(mask) > 127
        if m.sum() < min_px:
            return None
        c = SG.srgb_to_linear(self.img[r0:r1, c0:c1][m].astype(np.float64) / 255.)
        y = SG.lum(c); p80 = float(np.percentile(y, 80))
        blue = (c[:, 2] > 1.2 * np.maximum(c[:, 0], 1e-4)) & (y < .12)
        lit = (y >= max(.03, .5 * p80)) & ~blue & (y < .85)
        if lit.sum() < max(20, .25 * len(y)):
            return None
        return np.median(c[lit], axis=0)


class Tint:
    """surface_classes_v3 calibrated far-field albedo (sRGB RGBA8, 2 m) sampled bilinearly; None when absent."""

    def __init__(self, scene):
        self.ok = False
        sc = ((scene.get('ground_materials') or {}).get('surface_classes_v3') or {})
        t = sc.get('tint') or {}
        if not t.get('file') or not (ROOT / t['file']).is_file():
            return
        from PIL import Image
        a = np.asarray(Image.open(ROOT / t['file']).convert('RGBA'), np.float64) / 255.
        self.rgb = SG.srgb_to_linear(a[:, :, :3]); self.alpha = a[:, :, 3]
        self.ext = sc['extent_m']; self.H, self.W = a.shape[:2]; self.ok = True

    def at(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        if not self.ok:
            return None
        e = self.ext
        fx = (xy[:, 0] - e['west_m']) / (e['east_m'] - e['west_m']) * self.W - .5
        fy = (e['north_m'] - xy[:, 1]) / (e['north_m'] - e['south_m']) * self.H - .5
        x0 = np.clip(np.floor(fx).astype(int), 0, self.W - 2); y0 = np.clip(np.floor(fy).astype(int), 0, self.H - 2)
        u = np.clip(fx - x0, 0, 1)[:, None]; v = np.clip(fy - y0, 0, 1)[:, None]
        r = self.rgb
        return (r[y0, x0] * (1 - u) * (1 - v) + r[y0, x0 + 1] * u * (1 - v) + r[y0 + 1, x0] * (1 - u) * v + r[y0 + 1, x0 + 1] * u * v)


# ------------------------------------------------------------------------------------------------- context
class Context:
    def __init__(self, path):
        t0 = time.time()
        self.path = Path(path); self.stem = self.path.stem
        self.scene = scene = json.loads(self.path.read_text(encoding='utf-8'))
        o = scene['origin']
        import street_furniture_v1 as SF
        self.style = SF.region_style(o['latitude'], o['longitude'])
        self.prof = SG.profile(self.style)
        import scene_qa_v1
        self.qa = scene_qa_v1.SceneModel(scene, self.path)
        rs = scene['road_surfaces']
        self.Va = np.asarray(rs['asphalt']['vertices'], float).reshape(-1, 3); self.Fa = np.asarray(rs['asphalt']['triangles'], np.int64).reshape(-1, 3)
        self.Vs = np.asarray(rs['sidewalk']['vertices'], float).reshape(-1, 3); self.Fs = np.asarray(rs['sidewalk']['triangles'], np.int64).reshape(-1, 3)
        for nm, V in (('asphalt', self.Va), ('sidewalk', self.Vs)):
            if len(V) and not rs[nm].get('baked_terrain_height'):  # scenes without mapped sidewalks have an empty mesh
                V[:, 2] = self.qa.bilinear(V[:, :2])
        self.asph = TriField(self.Va, self.Fa); self.side = TriField(self.Vs, self.Fs)
        t = scene['terrain']
        self.core = shapely.box(t['west_m'] + 4, t['south_m'] + 4, t['east_m'] - 4, t['north_m'] - 4)
        self._roads()
        self.osm_nodes, self.osm_ways, self.osm_source = osm_evidence(scene)
        self.imagery = Imagery(scene); self.tint = Tint(scene)
        self.lib = json.loads((ROOT / 'data/assets/surfaces_v3/library_v3.json').read_text())['assets']
        # imagery -> albedo with the ground's own per-class calibration (surface_classes_v3 tint gains, compressed ^0.6 like
        # the GroundClassV3 tint), so a sidewalk and the paved ground beside it take the same colour
        self.gain = {}
        for c in ((scene.get('ground_materials') or {}).get('surface_classes_v3') or {}).get('classes') or []:
            g = (c.get('tint_calibration') or {}).get('gain')
            if g:
                self.gain[c['name']] = float(np.clip(float(g) ** .6, .4, 2.))
        # building coverage (rural / built-up) on the QA 1 m grid
        from scipy.ndimage import uniform_filter
        cell = self.qa.g.cell
        self.bcov = uniform_filter((self.qa.bld_id > 0).astype(np.float32), size=max(3, int(round(60 / cell))), mode='constant')
        log(f'{self.stem}: region={self.prof["region"]} country={self.style.get("country")} roads={len(self.roads)} '
            f'asphalt={len(self.Fa)} sidewalk={len(self.Fs)} osm nodes={len(self.osm_nodes)} ways={len(self.osm_ways)} '
            f'imagery={"%.2f m" % self.imagery.px if self.imagery.ok else "coarse/absent"} {time.time() - t0:.1f}s')

    def _roads(self):
        self.roads = []
        for k, r in enumerate(self.scene['roads']):
            pts = [p[:2] for p in r.get('points') or []]
            if len(pts) < 2:
                continue
            line = LineString(pts)
            if line.length < .5:
                continue
            tags = r.get('tags') or {}
            a = np.asarray(pts, float)
            d0 = a[0] - a[1]; d0 /= max(np.linalg.norm(d0), 1e-9); d1 = a[-1] - a[-2]; d1 /= max(np.linalg.norm(d1), 1e-9)
            ext = LineString(np.vstack([a[0] + d0 * 40, a, a[-1] + d1 * 40]))
            surface = (tags.get('surface') or '').lower()
            self.roads.append(dict(k=k, id=r.get('id'), line=line, ext=ext, w=float(r.get('width_m') or 6.), tags=tags,
                                   highway=tags.get('highway'), group=SG.rank_group(tags.get('highway')),
                                   rank=SG.ROAD_RANK.get((tags.get('highway') or '').replace('_link', ''), 0),
                                   reveal=SG.reveal_for(self.prof, tags), surface=surface,
                                   cw=SG.ROAD_SURFACE.get(surface), cw_source='osm_surface' if surface in SG.ROAD_SURFACE else None))
        self.road_tree = shapely.STRtree([r['line'] for r in self.roads])

    def nearest_road(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        idx, dist = self.road_tree.query_nearest(shapely.points(xy), return_distance=True, all_matches=False)
        out = np.zeros(len(xy), np.int64); dd = np.full(len(xy), np.inf)
        out[idx[0]] = idx[1]; dd[idx[0]] = dist
        return out, dd

    def road_frame(self, ri, xy):
        """(along s, signed lateral d (+left)) of points on road ri's extended centreline."""
        r = self.roads[ri]; ext = r['ext']
        pts = shapely.points(np.asarray(xy, float).reshape(-1, 2))
        s = shapely.line_locate_point(ext, pts)
        foot = shapely.get_coordinates(shapely.line_interpolate_point(ext, s))
        ahead = shapely.get_coordinates(shapely.line_interpolate_point(ext, s + .5))
        back = shapely.get_coordinates(shapely.line_interpolate_point(ext, s - .5))
        t = ahead - back; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        v = np.asarray(xy, float).reshape(-1, 2) - foot
        d = t[:, 0] * v[:, 1] - t[:, 1] * v[:, 0]
        return s - 40., d

    def material(self, cls):
        c = SG.CLASSES[cls]
        a = self.lib.get(c['scan'], {})
        m = dict(master='edge' if c.get('masked') else 'surface', scan=c['scan'], tile_m=c['tile'], pattern=c['pattern'],
                 joint_u=c.get('ju', 0.), joint_v=c.get('jv', 0.), joint_w=c.get('jw', 0.), slab_var=c.get('var', 0.),
                 scan_mean=[round(float(x), 5) for x in (a.get('mean_linear_rgb') or (.2, .2, .2))], hue_keep=.15, rough=c.get('rough', 1.))
        if cls.startswith('kerb') and self.prof.get('paint'):
            pa, pb = SG.PAINT[self.prof['paint']]
            m.update(paint_a=list(pa), paint_b=list(pb), stripe_m=.5)
        return m

    def class_colour(self, cls, poly=None, tint_xy=None):
        """Imagery lit median (fine imagery) -> clamped albedo; else prior luminance with the imagery tint hue."""
        if poly is not None and self.imagery.ok:
            c = self.imagery.colour(poly)
            if c is not None:
                return SG.clamp_albedo(self.calibrate(c, cls), cls), 'imagery'
        prior = np.asarray(SG.CLASSES[cls]['albedo'], float)
        if tint_xy is not None and self.tint.ok and len(tint_xy):
            t = np.median(self.tint.at(tint_xy), axis=0)
            y = float(SG.lum(t))
            if y > 1e-4:
                chroma = t / y
                return SG.clamp_albedo(prior * (.6 + .4 * chroma), cls), 'prior_tint_hue'
        return prior, 'prior'

    def calibrate(self, c, cls):
        ground = SG.GROUND_CLASS.get(cls, 'concrete')
        return np.asarray(c, float) * self.gain.get(ground, 1.)

    def terrain(self, xy):
        return self.qa.rendered(np.asarray(xy, float).reshape(-1, 2))


# ------------------------------------------------------------------------------------------------- stages
def classify_sidewalk(ctx):
    """Per sidewalk triangle: nearest road index and paving class; returns (road, cls, evidence counts)."""
    cen = ctx.Vs[ctx.Fs].mean(1)[:, :2]
    road, _ = ctx.nearest_road(cen)
    cls = np.empty(len(cen), object); ev = defaultdict(int)
    # mapped footways with a surface tag (not crossings / steps)
    lines, lcls = [], []
    for w in ctx.osm_ways:
        tg = w['tags']
        if tg.get('footway') == 'crossing' or tg.get('highway') == 'steps':
            continue
        c = SG.footway_class(tg.get('surface'), ctx.prof)
        if c:
            lines.append(LineString(w['xy'])); lcls.append(c)
    if lines:
        tree = shapely.STRtree(lines)
        idx, dist = tree.query_nearest(shapely.points(cen), max_distance=3., return_distance=True, all_matches=False)
        for i, j in zip(idx[0], idx[1]):
            cls[i] = lcls[j]
        ev['osm_footway_surface'] = int(len(idx[0]))
    for i in np.flatnonzero(cls == None):  # noqa: E711
        r = ctx.roads[road[i]]; tg = r['tags']
        s = tg.get('sidewalk:surface') or tg.get('sidewalk:both:surface') or tg.get('sidewalk:left:surface') or tg.get('sidewalk:right:surface')
        c = SG.footway_class(s, ctx.prof) if s else None
        if c:
            cls[i] = c; ev['osm_road_sidewalk_surface'] += 1; continue
        if r['surface'] in ('sett', 'unhewn_cobblestone', 'cobblestone', 'cobblestone:flattened', 'stone'):
            cls[i] = ctx.prof['old_sidewalk']; ev['old_fabric_road'] += 1; continue
        if r['surface'] in ('paving_stones', 'bricks'):
            cls[i] = 'brick' if r['surface'] == 'bricks' else ctx.prof['sidewalk_pavers']; ev['paved_road'] += 1; continue
        cls[i] = ctx.prof['sidewalk'][r['group']]; ev['regional_prior'] += 1
    return road, cls, dict(ev)


def kerb_edges(ctx):
    """Boundary edges of the original sidewalk mesh, classified kerb (carriageway) / back (verge) / wall (building)."""
    loops = boundary_loops(ctx.Vs, ctx.Fs)
    V = ctx.Vs
    junc = []
    for js in ctx.scene.get('connected_junction_surfaces') or []:
        ex = js.get('exterior') if isinstance(js, dict) else None
        if ex and len(ex) >= 3:
            try:
                junc.append(shapely.make_valid(Polygon([q[:2] for q in ex])))
            except Exception:  # noqa: BLE001
                pass
    jtree = shapely.STRtree(junc) if junc else None
    out = []
    for li, loop in enumerate(loops):
        a = np.asarray([V[e[0], :2] for e in loop]); b = np.asarray([V[e[1], :2] for e in loop])
        d = b - a; L = np.linalg.norm(d, axis=1); ok = L > 1e-6
        n = np.column_stack((d[:, 1], -d[:, 0])) / np.maximum(L, 1e-9)[:, None]     # outward (interior on the left)
        mid = (a + b) / 2
        probe = mid + n * .1
        on_asph = ctx.asph.locate(probe) >= 0
        if jtree is not None:
            pi, _ = jtree.query(shapely.points(probe), predicate='intersects'); on_asph[pi] = True
        wall = ctx.qa.in_building(mid + n * .3, 0.) >= 0
        kind = np.where(on_asph, 'kerb', np.where(wall, 'wall', 'back'))
        out.append(dict(loop=loop, a=a, b=b, n=n, L=L, ok=ok, kind=kind, li=li))
    return out


def reveal_field(ctx, road_of_vertex):
    """Per original sidewalk vertex kerb reveal, Laplacian-smoothed over the mesh (no steps where street classes meet)."""
    R = np.asarray([ctx.roads[i]['reveal'] for i in road_of_vertex], float)
    F = ctx.Fs
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    # weld by position (the mesh may duplicate coincident vertices)
    key = np.round(ctx.Vs[:, :2] * 1e5).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    n = inv.max() + 1
    Rw = np.zeros(n); cnt = np.zeros(n); np.add.at(Rw, inv, R); np.add.at(cnt, inv, 1); Rw /= np.maximum(cnt, 1)
    ea, eb = inv[e[:, 0]], inv[e[:, 1]]
    for _ in range(25):
        s = np.zeros(n); c = np.zeros(n)
        np.add.at(s, ea, Rw[eb]); np.add.at(c, ea, 1); np.add.at(s, eb, Rw[ea]); np.add.at(c, eb, 1)
        Rw = .5 * Rw + .5 * s / np.maximum(c, 1)
    return Rw[inv]


def ramp_zones(ctx, edges, R_vertex):
    """Drop-kerb zones: core polygon (lowered landing), transition length T, lowered reveal; with provenance."""
    kerb_lines, kerb_meta = [], []
    for E in edges:
        for k in np.flatnonzero((E['kind'] == 'kerb') & E['ok']):
            kerb_lines.append(LineString([E['a'][k], E['b'][k]])); kerb_meta.append((E['li'], k))
    if not kerb_lines:
        return [], dict(crossing_ends=0)
    ktree = shapely.STRtree(kerb_lines)
    loops = {E['li']: E for E in edges}
    loop_line = {}
    sidewalk_poly = _cover_union(ctx.side.polys[ctx.side.ok]).buffer(0)
    shapely.prepare(sidewalk_poly)

    def loop_geom(li):
        if li not in loop_line:
            E = loops[li]
            pts = np.vstack([E['a'], E['b'][-1:]])
            loop_line[li] = LineString(pts)
        return loop_line[li]

    raised = np.asarray([n['xy'] for n in ctx.osm_nodes if n['tags'].get('kerb') == 'raised'], float).reshape(-1, 2)
    zones, audit = [], defaultdict(int)

    def kerb_point(xy, maxd):
        idx, dist = ktree.query_nearest(Point(xy), max_distance=maxd, return_distance=True, all_matches=False)
        if not len(idx):
            return None
        j = int(idx[0]); li, k = kerb_meta[j]
        line = loop_geom(li); s = line.project(Point(xy))
        return li, k, s, float(dist[0])

    def add(xy, width, kind, source, maxd=3.):
        kp = kerb_point(xy, maxd)
        if kp is None:
            audit[f'{source}_no_kerb'] += 1; return False
        li, k, s, dist = kp
        line = loop_geom(li); q = line.interpolate(s)
        if len(raised) and np.min(np.hypot(*(raised - (q.x, q.y)).T)) < 1.5 and kind != 'flush':
            audit[f'{source}_mapped_raised'] += 1; return False
        for z in zones:
            if z['li'] == li and abs(z['s'] - s) < max(z['width'], width) / 2 + .5:
                audit[f'{source}_merged'] += 1; return False
        L = line.length; a, b = s - width / 2, s + width / 2
        if line.is_closed and (a < 0 or b > L):
            parts = [shapely.ops.substring(line, a % L, L), shapely.ops.substring(line, 0, b % L)]
            seg = shapely.union_all([p for p in parts if not p.is_empty])
        else:
            seg = shapely.ops.substring(line, max(0, a), min(L, b))
        core = seg.buffer(LANDING_M, cap_style='flat').intersection(sidewalk_poly)
        if core.is_empty or core.area < .05:
            audit[f'{source}_empty'] += 1; return False
        # transition length from the local reveal (1:12)
        E = loops[li]; va = E['loop'][k][0]
        R = float(R_vertex[va]); low = LOWERED[kind]
        T = float(np.clip((R - low) / RAMP_SLOPE, .8, 2.2))
        zones.append(dict(li=li, s=s, width=width, kind=kind, source=source, core=core, T=T, low=low, R=R,
                          kerb_xy=[round(q.x, 3), round(q.y, 3)], query_xy=[round(float(xy[0]), 3), round(float(xy[1]), 3)]))
        audit[source] += 1
        return True

    # 1. crowd walk-graph crossings (furniture tactile pads use the same ends)
    cp = ROOT / 'data/crowds' / f'{ctx.stem}_crowd_v1.json'
    ends = []
    if cp.is_file():
        c = json.loads(cp.read_text(encoding='utf-8'))
        nodes = np.asarray(c['nodes'], float); kc = (c.get('kinds') or {}).get('crossing', 4)
        cross = [e for e in c['edges'] if int(e[2]) == kc]
        deg = defaultdict(int)                  # crossings are split into <= 10 m edges: use the chain ends (kerbs)
        for e in cross:
            deg[int(e[0])] += 1; deg[int(e[1])] += 1
        for e in cross:
            w = float(np.clip(float(e[3]) + float(e[4]), 1.8, 4.0)) if len(e) > 4 else 2.4
            ends += [(nodes[int(v)], w) for v in (e[0], e[1]) if deg[int(v)] == 1]
        audit['crowd_file'] = cp.relative_to(ROOT).as_posix(); audit['crowd_sha256'] = hashlib.sha256(cp.read_bytes()).hexdigest()
    for xy, w in ends:
        add(xy, w, 'crossing', 'crowd_crossing', 2.5)
    # 2. mapped kerb nodes
    for n in ctx.osm_nodes:
        kv = n['tags'].get('kerb')
        if kv in ('lowered', 'flush', 'no') and (n['tags'].get('barrier') == 'kerb' or 'kerb' in n['tags']):
            add(n['xy'], 1.8, kv if kv != 'no' else 'flush', 'osm_kerb', 2.5)
    # 3. mapped crossing nodes on carriageways: both kerbs across the road
    for n in ctx.osm_nodes:
        if n['tags'].get('highway') != 'crossing' and 'crossing' not in n['tags']:
            continue
        if n['tags'].get('crossing') in ('no', 'impossible'):
            continue
        ri, dist = ctx.nearest_road([n['xy']])
        r = ctx.roads[int(ri[0])]
        if dist[0] > max(2., r['w'] / 2):
            continue
        s, _ = ctx.road_frame(int(ri[0]), [n['xy']])
        p0 = shapely.get_coordinates(r['ext'].interpolate(s[0] + 40 - .5))[0]; p1 = shapely.get_coordinates(r['ext'].interpolate(s[0] + 40 + .5))[0]
        t = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9); nn = np.array([-t[1], t[0]])
        foot = shapely.get_coordinates(r['ext'].interpolate(s[0] + 40))[0]
        for sign in (1, -1):
            add(foot + nn * sign * (r['w'] / 2 + .4), 2.4, 'crossing', 'osm_crossing_node', 1.5)
    # 4. driveway / service-road mouths through the sidewalk
    for r in ctx.roads:
        if r['highway'] != 'service' or r['w'] > 6.5 or r['tags'].get('bridge') not in (None, 'no'):
            continue
        hit = r['line'].intersection(sidewalk_poly.buffer(.3))
        if hit.is_empty:
            continue
        for g in getattr(hit, 'geoms', [hit]):
            c = g.centroid
            mouth = r['line'].buffer(r['w'] / 2 + .8, cap_style='flat').intersection(sidewalk_poly).intersection(c.buffer(r['w'] / 2 + 2.5))
            if mouth.is_empty or mouth.area < .1:
                continue
            kp = kerb_point((c.x, c.y), 4.)
            if any(z['core'].distance(c) < .5 for z in zones):
                audit['driveway_merged'] += 1; continue
            R = ctx.roads[int(ctx.nearest_road([(c.x, c.y)])[0][0])]['reveal']
            zones.append(dict(li=kp[0] if kp else -1, s=kp[2] if kp else 0., width=r['w'], kind='driveway', source='service_road_mouth',
                              core=mouth, T=1.0, low=LOWERED['driveway'], R=R, kerb_xy=[round(c.x, 3), round(c.y, 3)],
                              query_xy=[round(c.x, 3), round(c.y, 3)], road=r['id']))
            audit['service_road_mouth'] += 1
    return zones, dict(audit)


class Lowering:
    """L(p) = max_z (R(p) - R_low_z) * (1 - smoothstep(dist(p, core_z) / T_z))."""

    def __init__(self, zones):
        self.z = zones
        self.bounds = np.asarray([z['core'].bounds for z in zones], float).reshape(-1, 4)
        self.T = np.asarray([z['T'] for z in zones], float)
        for z in zones:
            shapely.prepare(z['core'])

    def __call__(self, xy, R):
        xy = np.asarray(xy, float).reshape(-1, 2); R = np.broadcast_to(np.asarray(R, float), (len(xy),))
        L = np.zeros(len(xy))
        if not len(self.z):
            return L
        for k, z in enumerate(self.z):
            b = self.bounds[k]; T = self.T[k]
            m = (xy[:, 0] > b[0] - T) & (xy[:, 0] < b[2] + T) & (xy[:, 1] > b[1] - T) & (xy[:, 1] < b[3] + T)
            if not m.any():
                continue
            idx = np.flatnonzero(m)
            d = shapely.distance(z['core'], shapely.points(xy[idx]))
            f = 1 - smooth01(d / T)
            L[idx] = np.maximum(L[idx], np.maximum(R[idx] - z['low'], 0) * f)
        return L


def build_sidewalk(ctx, tri_road, tri_cls, R_vertex, lower, zones):
    """Sidewalk top layers per paving class (re-meshed near ramps)."""
    side = ctx.side
    infl = shapely.union_all([z['core'].buffer(z['T'] + .15) for z in zones]) if zones else Polygon()
    refine = np.zeros(len(ctx.Fs), bool)
    if not infl.is_empty:
        pi, ti = side.tree.query(list(getattr(infl, 'geoms', [infl])), predicate='intersects')
        refine[side.idx[ti]] = True
    pieces = []      # (tri index, (k,3,2) array of triangles)
    for i in np.flatnonzero(refine & side.ok):
        poly = side.polys[i]
        inside = poly.intersection(infl); outside = poly.difference(infl)
        tr = grid_mesh(inside, STEP_ZONE) + cdt(outside)
        if tr:
            pieces.append((i, np.asarray(tr)))
    keep = np.flatnonzero(~refine & side.ok)
    # triangles: original (unrefined) ones + pieces
    tri_xy = [ctx.Vs[ctx.Fs[keep]][:, :, :2]] + [p for _, p in pieces]
    parent = np.concatenate([keep] + [np.full(len(p), i) for i, p in pieces])
    T = np.concatenate(tri_xy)
    log(f'sidewalk: {len(keep)} kept + {sum(len(p) for _, p in pieces)} refined triangles from {int(refine.sum())} near {len(zones)} ramps')
    # per-corner field values from the parent triangle
    P = T.reshape(-1, 2); par = np.repeat(parent, 3)
    w = side.bary(P, par)
    f = ctx.Fs[par]
    base = (ctx.Vs[f, 2] * w).sum(1); R = (R_vertex[f] * w).sum(1)
    Lw = lower(P, R)
    top = base + SG.ASPHALT_OFFSET_M + R - Lw
    Z = top.reshape(-1, 3)
    # group by (road, class): un-welded vertices, road-aligned UV, imagery colour
    layers = {}
    groups = defaultdict(list)
    cls_par = tri_cls[parent]; road_par = tri_road[parent]
    for k in range(len(T)):
        groups[(int(road_par[k]), cls_par[k])].append(k)
    # class colours: per class (scene) + per (class, road) when the imagery resolves it
    class_col = {}
    for cls in sorted(set(cls_par)):
        sel = np.flatnonzero(tri_cls == cls)
        poly = _cover_union(side.polys[sel[side.ok[sel]]]).buffer(-.25) if ctx.imagery.ok else None
        class_col[cls] = ctx.class_colour(cls, poly, ctx.Vs[ctx.Fs[sel]].mean(1)[:, :2][::7])
    colour_src = defaultdict(int)
    for (ri, cls), ks in groups.items():
        ks = np.asarray(ks)
        tris = T[ks]; z = Z[ks]
        pts = tris.reshape(-1, 2)
        key = np.round(pts * 1e6).astype(np.int64)
        uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        up = pts[first]; uz = z.reshape(-1)[first]
        s, d = ctx.road_frame(ri, up)
        r = ctx.roads[ri]
        uv = np.column_stack((s, np.abs(d) - r['w'] / 2))
        col, src = class_col[cls]
        if ctx.imagery.ok and len(ks) > 20:
            par = np.unique(parent[ks]); par = par[side.ok[par]]
            poly = _cover_union(side.polys[par]).buffer(-.25)
            c = ctx.imagery.colour(poly, min_px=150)
            if c is not None:
                col, src = SG.clamp_albedo(.5 * ctx.calibrate(c, cls) + .5 * np.asarray(class_col[cls][0]), cls), 'imagery_local'
        colour_src[src] += len(ks)
        rgba = np.append(SG.encode_rgb(col), 255).astype(np.uint8)
        seed = SG.h01('sw', ri) * 100
        out = layers.setdefault(cls, MeshOut())
        out.add(np.column_stack((up, uz)), uv, (0., seed), rgba, inv.reshape(-1, 3))
    return layers, dict(colour_src), Z, T


def kerb_runs(edges, kinds):
    """Consecutive runs of boundary edges of the given kinds per loop: list of (E, [edge indices])."""
    runs = []
    for E in edges:
        m = np.isin(E['kind'], kinds) & E['ok']
        n = len(m)
        if not m.any():
            continue
        if m.all():
            runs.append((E, list(range(n)), True)); continue
        start = int(np.flatnonzero(~m)[0])
        cur = []
        for j in range(1, n + 1):
            k = (start + j) % n
            if m[k]:
                cur.append(k)
            elif cur:
                runs.append((E, cur, False)); cur = []
        if cur:
            runs.append((E, cur, False))
    return runs


def densify_run(ctx, E, ks, closed, R_vertex, infl_tree):
    """Points along a boundary run with per-point outward normal, base z and reveal (linear along each edge)."""
    pts, nrm, base, R = [], [], [], []
    V = ctx.Vs
    for j, k in enumerate(ks):
        a, b = E['a'][k], E['b'][k]; va, vb, _ = E['loop'][k]
        L = E['L'][k]
        fine = infl_tree is not None and len(infl_tree.query(LineString([a, b]), predicate='intersects'))
        step = .25 if fine else 1.5
        n = max(1, int(math.ceil(L / step)))
        last = (j == len(ks) - 1) and not closed
        ts = np.linspace(0, 1, n + 1)[:(n + 1 if last else n)]
        prev = ks[j - 1] if (j > 0 or closed) else None
        for t in ts:
            pts.append(a + (b - a) * t)
            nn = E['n'][k]
            if t == 0 and prev is not None:          # corner shared with the previous edge: mitre by the average normal
                nn = E['n'][k] + E['n'][prev]; nn = nn / max(np.linalg.norm(nn), 1e-9)
            nrm.append(nn)
            base.append(V[va, 2] * (1 - t) + V[vb, 2] * t); R.append(R_vertex[va] * (1 - t) + R_vertex[vb] * t)
    return np.asarray(pts), np.asarray(nrm), np.asarray(base), np.asarray(R)


def build_kerbs(ctx, edges, R_vertex, lower, zones, tri_road):
    prof = ctx.prof
    infl = [z['core'].buffer(z['T'] + .15) for z in zones]
    infl_tree = shapely.STRtree(infl) if infl else None
    kerb = MeshOut(); edging = MeshOut(); verge = MeshOut(); gutters = defaultdict(MeshOut)
    junction_pts = road_junctions(ctx)
    stats = defaultdict(float)
    kerb_cls = prof['kerb']; wk = prof['kerb_w']
    verge_prior = np.asarray(SG.CLASSES['verge']['albedo'])
    kerb_col, _ = ctx.class_colour(kerb_cls)
    for E, ks, closed in kerb_runs(edges, ['kerb']):
        p, n, base, R = densify_run(ctx, E, ks, closed, R_vertex, infl_tree)
        if len(p) < 2:
            continue
        top0 = base + SG.ASPHALT_OFFSET_M + R
        top = top0 - lower(p, R)
        q = p - n * wk
        tq_tri = ctx.side.locate(q)
        bq, okq = ctx.side.eval(q, ctx.Vs[:, 2], tq_tri); Rq, _ = ctx.side.eval(q, R_vertex, tq_tri)
        topq = np.where(okq, bq + SG.ASPHALT_OFFSET_M + Rq - lower(q, Rq), top)
        topq = np.maximum(topq, top - .03)
        ax = p + n * .06
        az, oka = ctx.asph.eval(ax, ctx.Va[:, 2])
        asph = np.where(oka, az + SG.ASPHALT_OFFSET_M, ctx.terrain(ax) + .02)
        drop = np.clip(top - asph - .002, 0, .012)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        ri, _ = ctx.nearest_road(p[len(p) // 2:len(p) // 2 + 1])
        r = ctx.roads[int(ri[0])]
        painted = 0.
        if prof.get('paint') and len(junction_pts):
            dj = np.min(np.hypot(*(junction_pts - p[len(p) // 2]).T))
            if dj < 25 and SG.h01('paint', ctx.stem, E['li'], ks[0]) < prof['paint_share']:
                painted = 1.
        rows = [(q, topq + .004), (p - n * .015, top + .004), (p, top - drop), (p + n * .01, asph - .01)]
        # facets band / chamfer / face: separate vertex rows (sharp edges)
        for (A, za, va_), (B, zb, vb_), desired in (((rows[0][0], rows[0][1], 0.), (rows[1][0], rows[1][1], wk - .015), 'up'),
                                                     ((rows[1][0], rows[1][1], wk - .015), (rows[2][0], rows[2][1], wk + .005), 'out'),
                                                     ((rows[2][0], rows[2][1], wk + .005), (rows[3][0], rows[3][1], None), 'out')):
            vb_arr = (wk + .005 + (rows[2][1] - rows[3][1])) if vb_ is None else np.full(len(p), vb_)
            P = np.empty((len(p) * 2, 3)); P[0::2, :2] = A; P[0::2, 2] = za; P[1::2, :2] = B; P[1::2, 2] = zb
            UV = np.empty((len(p) * 2, 2)); UV[0::2, 0] = s; UV[1::2, 0] = s; UV[0::2, 1] = va_; UV[1::2, 1] = vb_arr
            Tq = strip_quads(2, len(p), closed)
            des = np.array([0, 0, 1.]) if desired == 'up' else np.column_stack((n, np.full(len(n), .3)))
            if desired == 'out':
                des_t = des[Tq[:, 0] // 2]
                Tq = orient_tris(P, Tq, des_t)
            else:
                Tq = orient_tris(P, Tq, des)
            kerb.add(P, UV, (painted, SG.h01('kerb', E['li']) * 100), np.append(SG.encode_rgb(kerb_col), 255).astype(np.uint8), Tq)
        stats['kerb_m'] += float(s[-1]); stats['kerb_painted_m'] += float(s[-1]) * painted
        reveal = top - asph
        stats['reveal_sum'] += float((reveal * np.gradient(s)).sum()) if len(s) > 1 else 0.
        # gutter strip on the asphalt
        gcls = prof['gutter'] if r['group'] in prof['gutter_groups'] else None
        if r['surface'] in SG.OLD_FABRIC_SURFACES:
            gcls = prof.get('old_gutter')
        if r['cw'] not in (None, 'concrete_road'):
            gcls = None
        if gcls:
            gw = prof['gutter_w']
            g0 = p + n * .01; g1 = p + n * (.01 + gw)
            z0, o0 = ctx.asph.eval(g0, ctx.Va[:, 2]); z1, o1 = ctx.asph.eval(g1, ctx.Va[:, 2])
            ok = o0 & o1
            if ok.sum() >= 2:
                P = np.empty((len(p) * 2, 3)); P[0::2, :2] = g0; P[1::2, :2] = g1
                P[0::2, 2] = z0 + SG.ASPHALT_OFFSET_M + .003; P[1::2, 2] = z1 + SG.ASPHALT_OFFSET_M + .003
                UV = np.empty((len(p) * 2, 2)); UV[0::2, 0] = s; UV[1::2, 0] = s; UV[0::2, 1] = 0; UV[1::2, 1] = gw
                Tq = strip_quads(2, len(p), closed)
                good = ok[Tq[:, 0] // 2] & ok[(Tq[:, 1] // 2) % len(p)] & ok[(Tq[:, 2] // 2) % len(p)]
                Tq = orient_tris(P, Tq[good], np.array([0, 0, 1.]))
                gcol, _ = ctx.class_colour(gcls)
                gutters[gcls].add(P, UV, (0., SG.h01('gut', E['li']) * 100), np.append(SG.encode_rgb(gcol), 255).astype(np.uint8), Tq)
                stats['gutter_m'] += float(s[-1])
    # back edges: short face + verge berm
    for E, ks, closed in kerb_runs(edges, ['back']):
        p, n, base, R = densify_run(ctx, E, ks, closed, R_vertex, infl_tree)
        if len(p) < 2:
            continue
        top = base + SG.ASPHALT_OFFSET_M + R - lower(p, R)
        terr = ctx.terrain(p)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        P = np.empty((len(p) * 2, 3)); P[0::2, :2] = p; P[1::2, :2] = p; P[0::2, 2] = top; P[1::2, 2] = np.minimum(terr - .03, top - .02)
        UV = np.empty((len(p) * 2, 2)); UV[0::2, 0] = s; UV[1::2, 0] = s; UV[0::2, 1] = 0; UV[1::2, 1] = top - P[1::2, 2]
        Tq = strip_quads(2, len(p), closed)
        Tq = orient_tris(P, Tq, np.column_stack((n, np.zeros(len(n))))[Tq[:, 0] // 2])
        edging.add(P, UV, (0., 0.), np.append(SG.encode_rgb(kerb_col), 255).astype(np.uint8), Tq)
        stats['edging_m'] += float(s[-1])
        # berm: sidewalk top -> terrain over 0.25-0.6 m, dithered fade, imagery-tinted
        # opaque slope down to the terrain, then a dithered fade lying ON the terrain (a fade over a floating slope reads as
        # dark screen-space occlusion through the dither holes)
        bw = np.clip((top - terr) * 4, .25, .6)
        midp = p + n * bw[:, None]; outer = p + n * (bw + .35)[:, None]
        tmid = ctx.terrain(midp); tout = ctx.terrain(outer)
        valid = (top - terr > .03) & (ctx.qa.in_building(outer, 0.) < 0) & (ctx.asph.locate(outer) < 0) & (ctx.side.locate(outer) < 0)
        if valid.sum() < 2:
            continue
        P = np.empty((len(p) * 3, 3)); P[0::3, :2] = p + n * .005; P[0::3, 2] = top - .02
        P[1::3, :2] = midp; P[1::3, 2] = tmid + .004; P[2::3, :2] = outer; P[2::3, 2] = tout + .004
        UV = np.empty((len(p) * 3, 2)); UV[:, 0] = np.repeat(s, 3); UV[0::3, 1] = 0; UV[1::3, 1] = bw; UV[2::3, 1] = bw + .35
        vc = ctx.tint.at(outer) if ctx.tint.ok else np.tile(verge_prior, (len(p), 1))
        vc = np.asarray([SG.clamp_albedo(c, 'verge') for c in vc])
        C = np.empty((len(p) * 3, 4), np.uint8); C[0::3, :3] = SG.encode_rgb(.5 * vc + .5 * verge_prior)
        C[1::3, :3] = SG.encode_rgb(.25 * verge_prior + .75 * vc); C[2::3, :3] = SG.encode_rgb(vc)
        C[0::3, 3] = 255; C[1::3, 3] = 255; C[2::3, 3] = 0
        Tq = strip_quads(3, len(p), closed)
        good = valid[Tq[:, 0] // 3] & valid[(Tq[:, 2] // 3) % len(p)]
        Tq = orient_tris(P, Tq[good], np.array([0, 0, 1.]))
        verge.add(P, UV, (0., 0.), C, Tq)
        stats['berm_m'] += float(s[-1])
    stats['mean_reveal_m'] = stats.pop('reveal_sum') / max(stats['kerb_m'], 1e-9)
    return kerb, edging, verge, gutters, {k: round(v, 3) for k, v in stats.items()}


def road_junctions(ctx):
    ends = defaultdict(int)
    for r in ctx.roads:
        c = list(r['line'].coords)
        for q in (c[0], c[-1]):
            ends[(round(q[0], 1), round(q[1], 1))] += 1
    return np.asarray([k for k, v in ends.items() if v >= 2], float).reshape(-1, 2)


def build_carriageway(ctx):
    """Non-asphalt carriageway overlays (exact asphalt triangles, road-aligned UV) + hidden index lists."""
    cen = ctx.Va[ctx.Fa].mean(1)[:, :2]
    road, _ = ctx.nearest_road(cen)
    # imagery inference: untagged bright grey roads are concrete (fine imagery only)
    inferred = 0
    if ctx.imagery.ok:
        # relative to this image's own asphalt (tagged asphalt roads; imagery is not radiometrically calibrated)
        samples = {}
        for ri, r in enumerate(ctx.roads):
            if r['highway'] in ('service', 'track', 'path', 'footway') or r['line'].length < 25 or r['tags'].get('tunnel') not in (None, 'no'):
                continue
            if r['surface'] in ('asphalt', '', 'paved'):
                c = ctx.imagery.colour(r['line'].buffer(max(.6, r['w'] / 2 - .8), cap_style='flat'), min_px=400)
                if c is not None:
                    samples[ri] = c
        ref = [float(SG.lum(c)) for ri, c in samples.items() if ctx.roads[ri]['surface'] == 'asphalt']
        ref = float(np.median(ref)) if len(ref) >= 5 else (float(np.median([SG.lum(c) for c in samples.values()])) if len(samples) >= 8 else None)
        for ri, c in samples.items():
            r = ctx.roads[ri]
            if ref and not r['cw_source'] and r['surface'] in ('', 'paved') and SG.lum(c) > 1.35 * ref and c.max() / max(c.min(), 1e-4) < 1.3:
                r['cw'] = 'concrete_road'; r['cw_source'] = 'imagery_bright_grey'; inferred += 1
    # junction areas: one surface for the whole junction (the highest-rank road crossing it continues through),
    # not a nearest-centreline patchwork along triangle edges
    junc = []
    for js in ctx.scene.get('connected_junction_surfaces') or []:
        ex = js.get('exterior') if isinstance(js, dict) else None
        if ex and len(ex) >= 3:
            try:
                junc.append(shapely.make_valid(Polygon([q[:2] for q in ex], [h for h in js.get('holes', []) if len(h) >= 3])))
            except Exception:  # noqa: BLE001
                pass
    if junc:
        jt = shapely.STRtree(junc)
        pi, ji = jt.query(shapely.points(cen), predicate='intersects')
        best = {}
        for j in np.unique(ji):
            cand = [k for k in ctx.road_tree.query(junc[j], predicate='intersects')]
            if cand:
                best[j] = max(cand, key=lambda k: (ctx.roads[k]['rank'], ctx.roads[k]['line'].intersection(junc[j]).length))
        for p_, j in zip(pi, ji):
            if j in best:
                road[p_] = best[j]
    cls = np.asarray([ctx.roads[i]['cw'] for i in road], object)
    hidden = np.flatnonzero(cls != None)  # noqa: E711
    layers = {}; colour_src = defaultdict(int)
    by = defaultdict(list)
    for k in hidden:
        by[(int(road[k]), cls[k])].append(k)
    for (ri, c), ks in by.items():
        ks = np.asarray(ks); r = ctx.roads[ri]
        f = ctx.Fa[ks]
        uniq, inv = np.unique(f.ravel(), return_inverse=True)
        P = ctx.Va[uniq].copy(); P[:, 2] += SG.ASPHALT_OFFSET_M
        s, d = ctx.road_frame(ri, P[:, :2])
        uv = np.column_stack((s, d + r['w'] / 2))
        poly = r['line'].buffer(max(.5, r['w'] / 2 - .6), cap_style='flat') if ctx.imagery.ok else None
        col, src = ctx.class_colour(c, poly, P[::5, :2])
        colour_src[src] += len(ks)
        out = layers.setdefault(c, MeshOut())
        out.add(P, uv, (0., SG.h01('cw', ri) * 100), np.append(SG.encode_rgb(col), 255).astype(np.uint8), inv.reshape(-1, 3))
    counts = defaultdict(int)
    for c in cls[hidden]:
        counts[c] += 1
    return layers, hidden, cls, road, dict(counts), inferred, dict(colour_src)


def hidden_overlays(ctx, cls):
    """Paint (unpaved only) and wear (all non-asphalt) triangles over resurfaced carriageway: indices per mesh."""
    out = {}
    non = np.flatnonzero(cls != None)  # noqa: E711
    unp = np.flatnonzero(np.isin(cls, SG.UNPAVED))
    if not len(non):
        return out
    tree_non = shapely.STRtree(ctx.asph.polys[non[ctx.asph.ok[non]]])
    tree_unp = shapely.STRtree(ctx.asph.polys[unp[ctx.asph.ok[unp]]]) if len(unp) else None
    rs = ctx.scene['road_surfaces']

    def hits(tree, V, F):
        if tree is None or not len(F):
            return np.zeros(0, np.int64)
        c = V[F].mean(1)[:, :2]
        pi, _ = tree.query(shapely.points(c), predicate='intersects')
        return np.unique(pi)
    for key in ('markings', 'markings_white'):
        m = rs.get(key) or {}
        if m.get('vertices'):
            V = np.asarray(m['vertices'], float); F = np.asarray(m['triangles'], np.int64).reshape(-1, 3)
            h = hits(tree_unp, V, F)
            if len(h):
                out[key] = h
    for key, L in (((ctx.scene.get('road_wear_v2') or {}).get('layers')) or {}).items():
        if key == 'manholes' or not L.get('vertices'):
            continue
        V = np.asarray(L['vertices'], float); F = np.asarray(L['triangles'], np.int64).reshape(-1, 3)
        h = hits(tree_non, V, F)
        if len(h):
            out['wear:' + key] = h
    return out


def build_edges(ctx, cw_cls, cw_road):
    """Asphalt edges with no kerb / sidewalk / building / water: shoulder or dust edge fading into the terrain."""
    ok = ctx.asph.ok
    union = _cover_union(ctx.asph.polys[ok])
    polys = [shapely.geometry.polygon.orient(p, 1) for p in getattr(union, 'geoms', [union]) if p.geom_type == 'Polygon']
    out = defaultdict(MeshOut); stats = defaultdict(float)
    cell = ctx.qa.g.cell
    unpaved_tree = None
    un = np.flatnonzero(np.isin(cw_cls, SG.UNPAVED))
    if len(un):
        unpaved_tree = shapely.STRtree(ctx.asph.polys[un[ok[un]]])
    for poly in polys:
        for ring in [poly.exterior] + list(poly.interiors):
            c = np.asarray(ring.coords)[:, :2]
            if len(c) < 4:
                continue
            line = LineString(c)
            n_s = max(3, int(math.ceil(line.length / 1.0)))
            p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, line.length, n_s + 1)[:-1]))
            nxt = np.roll(p, -1, 0)
            d = nxt - p; L = np.linalg.norm(d, axis=1)
            segn = np.column_stack((d[:, 1], -d[:, 0])) / np.maximum(L, 1e-9)[:, None]
            nrm = segn + np.roll(segn, 1, 0); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
            mid = (p + nxt) / 2
            probe = mid + segn * .3
            valid = (ctx.side.locate(probe) < 0) & (ctx.asph.locate(probe) < 0) & (ctx.qa.in_building(probe, 0.) < 0)
            valid &= ~ctx.qa.g.at(ctx.qa.wet, probe).astype(bool) & shapely.contains_xy(ctx.core, probe[:, 0], probe[:, 1])
            valid &= L > .05
            if valid.sum() < 2:
                continue
            ri, _ = ctx.nearest_road(mid)
            hw = [ctx.roads[i]['highway'] for i in ri]
            br = np.asarray([ctx.roads[i]['tags'].get('bridge') not in (None, 'no') or ctx.roads[i]['tags'].get('tunnel') not in (None, 'no') for i in ri])
            valid &= ~br
            gi, gj, _ = ctx.qa.g.ij(mid)
            rural = ctx.bcov[gi, gj] < .03
            unpaved = np.zeros(len(p), bool)
            if unpaved_tree is not None:
                pi, _ = unpaved_tree.query(shapely.points(mid - segn * .3), predicate='intersects'); unpaved[pi] = True
            ws_seg = np.asarray([SG.shoulder_width(h, ru, ctx.prof) for h, ru in zip(hw, rural)])
            ws_seg = np.where(unpaved, np.maximum(ws_seg, .9), ws_seg)
            # per-vertex values from adjacent segments
            ws = np.maximum(ws_seg, np.roll(ws_seg, 1))
            inner = p - nrm * .02
            az, oka = ctx.asph.eval(p - nrm * .05, ctx.Va[:, 2])
            zin = az + SG.ASPHALT_OFFSET_M - .002
            # opaque shoulder slope from the asphalt edge down onto the terrain (mid row), then a dithered fade lying on the terrain
            outer = p + nrm * ws[:, None]; midp = p + nrm * (ws * .45)[:, None]
            zout = ctx.terrain(outer) + .006
            zmid = ctx.terrain(midp) + .006
            vok = oka & np.isfinite(zout)
            n = len(p)
            P = np.empty((n * 3, 3)); P[0::3, :2] = inner; P[1::3, :2] = midp; P[2::3, :2] = outer
            P[0::3, 2] = zin; P[1::3, 2] = zmid; P[2::3, 2] = zout
            s = np.concatenate([[0], np.cumsum(L[:-1])])
            UV = np.empty((n * 3, 2)); UV[:, 0] = np.repeat(s, 3); UV[0::3, 1] = 0; UV[1::3, 1] = ws * .45; UV[2::3, 1] = ws
            vtint = ctx.tint.at(outer) if ctx.tint.ok else None
            for kind in ('shoulder', 'verge', 'gravel', 'dirt'):
                if kind in ('gravel', 'dirt'):
                    sel = valid & unpaved
                    if not sel.any():
                        continue
                    # which unpaved class: the class of the asphalt triangle inside
                    tri = ctx.asph.locate(mid - segn * .3)
                    cl = np.asarray([cw_cls[t] if t >= 0 else None for t in tri], object)
                    sel &= cl == kind
                else:
                    sel = valid & ~unpaved & (rural if kind == 'shoulder' else ~rural)
                if sel.sum() < 1:
                    continue
                base_col, _ = ctx.class_colour(kind, None, outer[sel][::3])
                vc = np.asarray([SG.clamp_albedo(c, 'verge') for c in vtint]) if vtint is not None else np.tile(base_col, (n, 1))
                C = np.empty((n * 3, 4), np.uint8)
                C[0::3, :3] = SG.encode_rgb(base_col); C[1::3, :3] = SG.encode_rgb(.65 * base_col + .35 * vc); C[2::3, :3] = SG.encode_rgb(vc)
                C[0::3, 3] = 255; C[1::3, 3] = 255; C[2::3, 3] = 0
                Tq = strip_quads(3, n, True)
                segi = Tq[:, 0] // 3
                good = sel[segi] & vok[segi] & vok[(segi + 1) % n]
                Tq = orient_tris(P, Tq[good], np.array([0, 0, 1.]))
                if len(Tq):
                    out[kind].add(P, UV, (0., 0.), C, Tq)
                    stats[kind + '_m'] += float(L[sel].sum())
    return out, {k: round(v, 1) for k, v in stats.items()}


# ------------------------------------------------------------------------------------------------- main
def prepare(path, dry_run=False):
    from scene_io_v1 import key_hashes, write_changed_keys
    t0 = time.time()
    ctx = Context(path)
    scene = ctx.scene
    before = key_hashes(scene, [k for k in scene.keys()])
    if not ctx.Fa.size:
        log(f'{ctx.stem}: no asphalt; nothing to do'); return None
    has_sidewalk = bool(len(ctx.Fs) and ctx.side.ok.any())
    if has_sidewalk:
        vroad, _ = ctx.nearest_road(ctx.Vs[:, :2])
        R_vertex = reveal_field(ctx, vroad)
        tri_road, tri_cls, cls_ev = classify_sidewalk(ctx)
        edges = kerb_edges(ctx)
        zones, zaudit = ramp_zones(ctx, edges, R_vertex)
        lower = Lowering(zones)
        log(f'ramps {len(zones)} {json.dumps(zaudit)} {time.time() - t0:.1f}s')
        sw_layers, sw_col, _, _ = build_sidewalk(ctx, tri_road, tri_cls, R_vertex, lower, zones)
        log(f'sidewalk classes {json.dumps({k: v.n for k, v in sw_layers.items()})} {time.time() - t0:.1f}s')
        kerb, edging, verge, gutters, kstats = build_kerbs(ctx, edges, R_vertex, lower, zones, tri_road)
        log(f'kerbs {json.dumps(kstats)} {time.time() - t0:.1f}s')
    else:   # no raised sidewalk strips (e.g. OSM sidewalk=separate): carriageway surfaces and edges only
        zones, zaudit, sw_layers, sw_col, cls_ev, kstats = [], {}, {}, {}, {}, {}
        kerb = edging = verge = None; gutters = {}
        log(f'{ctx.stem}: no rendered sidewalk mesh; carriageway surfaces and edges only')
    cw_layers, hidden, cw_cls, cw_road, cw_counts, inferred, cw_col = build_carriageway(ctx)
    hide = hidden_overlays(ctx, cw_cls)
    log(f'carriageway {json.dumps(cw_counts)} inferred_concrete={inferred} hide={ {k: len(v) for k, v in hide.items()} } {time.time() - t0:.1f}s')
    edge_layers, estats = build_edges(ctx, cw_cls, cw_road)
    log(f'edges {json.dumps(estats)} {time.time() - t0:.1f}s')
    # ---- write layers
    stem = ctx.stem
    layers = []

    def emit(kind, cls, mo, shadow, collision):
        arr = mo.arrays() if mo is not None else None
        if arr is None or not len(arr[4]):
            return
        P, UV, UV1, C, Tt = arr
        used = np.unique(Tt)
        remap = np.full(len(P), -1, np.int64); remap[used] = np.arange(len(used))
        rel, sha = SG.write_layer(SG.OUT_DIR / f'{stem}_{kind}_{cls}.bin', P[used], UV[used], UV1[used], C[used], remap[Tt])
        mat = ctx.material(cls)
        if kind in ('edge', 'verge'):
            mat['master'] = 'edge'               # dithered fade into the terrain (vertex alpha)
        layers.append(dict(kind=kind, cls=cls, file=rel, sha256=sha, vertices=int(len(used)), triangles=int(len(Tt)),
                           material=mat, shadow=shadow, collision=collision))
    for cls, mo in sorted(sw_layers.items()):
        emit('sidewalk', cls, mo, True, True)
    emit('kerb', ctx.prof['kerb'], kerb, True, True)
    emit('edging', ctx.prof['kerb'], edging, True, False)
    emit('verge', 'verge', verge, False, False)
    for cls, mo in sorted(gutters.items()):
        emit('gutter', cls, mo, False, False)
    for cls, mo in sorted(cw_layers.items()):
        emit('carriageway', cls, mo, False, False)
    for cls, mo in sorted(edge_layers.items()):
        emit('edge', cls, mo, False, False)
    # hidden index lists (one binary: name count indices ...)
    import struct
    blob = b'TSH1' + struct.pack('<I', 1 + len(hide))
    for name, idx in [('asphalt', hidden)] + sorted(hide.items()):
        nb = name.encode(); idx = np.asarray(idx, '<u4')
        blob += struct.pack('<I', len(nb)) + nb + struct.pack('<I', len(idx)) + idx.tobytes()
    hsha = hashlib.sha256(blob).hexdigest()
    hpath = SG.OUT_DIR / f'{stem}_hide_{hsha[:12]}.bin'; hpath.parent.mkdir(parents=True, exist_ok=True)
    if not hpath.exists():
        tmp = hpath.with_suffix('.tmp'); tmp.write_bytes(blob); tmp.replace(hpath)
    rs = scene['road_surfaces']
    record = dict(
        schema_version=1, generator='tools/prepare_street_ground_v1.py',
        generator_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ('tools/prepare_street_ground_v1.py', 'tools/street_ground_v1.py')},
        inputs_sha256=dict(asphalt=sha_json([rs['asphalt']['vertices'], rs['asphalt']['triangles']]),
                           sidewalk=sha_json([rs['sidewalk']['vertices'], rs['sidewalk']['triangles']]),
                           roads=sha_json(scene['roads']), road_wear_v2=sha_json(scene.get('road_wear_v2')),
                           markings=sha_json([(rs.get(k) or {}).get('triangles') for k in ('markings', 'markings_white')]),
                           crowd=zaudit.get('crowd_sha256')),
        replaces=['sidewalk', 'curbs'] if has_sidewalk else [], region=ctx.prof, style=dict(country=ctx.style.get('country'), subregion=ctx.style.get('subregion')),
        osm=ctx.osm_source, imagery_m_per_px=round(ctx.imagery.px, 3) if ctx.imagery.ok else None,
        layers=layers, hide=dict(file=hpath.relative_to(ROOT).as_posix(), sha256=hsha,
                                 counts={'asphalt': int(len(hidden)), **{k: int(len(v)) for k, v in hide.items()}}),
        ramps=[dict(kerb_xy=z['kerb_xy'], query_xy=z['query_xy'], width_m=round(z['width'], 2), kind=z['kind'], source=z['source'],
                    reveal_m=round(z['R'], 3), lowered_m=z['low'], transition_m=round(z['T'], 2)) for z in zones],
        audit=dict(ramps=zaudit, sidewalk_classes=cls_ev, sidewalk_colour=sw_col, kerbs=kstats, carriageway=cw_counts,
                   carriageway_colour=cw_col, inferred_concrete_roads=inferred, edges=estats,
                   roads_by_carriageway_class={c: sorted({r['id'] for r in ctx.roads if r['cw'] == c})[:200] for c in set(r['cw'] for r in ctx.roads) if c}),
        contract=('Drawn sidewalk top = street_ground_v1 sidewalk layers (absolute z), replacing road_surfaces.sidewalk + 0.18 m and '
                  'road_surfaces.curbs; asphalt top (baked + 0.04 m) and the vehicle contact road are unchanged; consumers read '
                  'tools/street_ground_v1.drawn_sidewalk_triangles'),
        limitations=['Kerb reveal, stone, gutter and paving are regional priors unless OSM tags say otherwise; not surveyed',
                     'Ramp geometry is a generic 1:12 landing + flare model, not an engineered curb ramp; tactile pads remain street furniture',
                     'Paving class changes along mesh triangle edges (5 m tiles); colours from imagery only at <= 0.6 m/px',
                     'Driveways are lowered sidewalk edges beside service-road mouths (the sidewalk is not continued across the mouth)',
                     'Shoulders fade into the runtime terrain; no surveyed shoulder widths, ditches or embankment design'])
    record['stats'] = dict(layers=len(layers), vertices=sum(l['vertices'] for l in layers), triangles=sum(l['triangles'] for l in layers),
                           seconds=round(time.time() - t0, 1))
    rep = ROOT / 'reports' / 'street_ground_v1' / f'{stem}.json'; rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps({k: v for k, v in record.items() if k != 'layers'} | dict(layers=[{k: v for k, v in l.items() if k != 'material'} for l in layers]), indent=1))
    if dry_run:
        log(f'{stem}: dry run, scene not written ({record["stats"]})'); return record
    missing = [m for m in ('M_StreetSurfaceV1', 'M_StreetEdgeV1') if not (ROOT / 'Content/Materials/StreetGroundV1' / f'{m}.uasset').is_file()]
    if missing:   # never publish a key whose assets do not exist yet (author with tools/run_author_street_ground_v1.py)
        raise SystemExit(f'{stem}: street ground materials missing {missing}; scene not written')
    scene['street_ground_v1'] = record
    changed = write_changed_keys(path, scene, before, inputs=('road_surfaces', 'roads', 'road_wear_v2'))
    # superseded layer files of this scene (exact stem + layer kind; derived scenes have their own stems)
    keep = {Path(l['file']).name for l in layers} | {hpath.name}
    kinds = ('sidewalk_', 'kerb_', 'edging_', 'verge_', 'gutter_', 'carriageway_', 'edge_', 'hide_')
    for f in SG.OUT_DIR.glob(f'{stem}_*.bin'):
        if f.name not in keep and f.name[len(stem) + 1:].startswith(kinds):
            f.unlink()
    log(f'{stem}: wrote {changed} {record["stats"]} report {rep.relative_to(ROOT).as_posix()}')
    return record


# ------------------------------------------------------------------------------------------------- views
def plan_views(paths, out):
    """Eye-level check cameras: the street-furniture camera for kerbed scenes, a road-edge camera on rural shoulders."""
    cases = []
    sv = ROOT / 'reports/benchmark/street_views_v1.json'
    known = {c['scene']: c for c in json.loads(sv.read_text())['cases']} if sv.is_file() else {}
    for p in paths:
        p = Path(p); stem = p.stem
        scene = json.loads(p.read_text(encoding='utf-8'))
        sg = scene.get('street_ground_v1') or {}
        edge = [l for l in sg.get('layers', []) if l['kind'] == 'edge' and l['cls'] in ('shoulder', 'gravel', 'dirt')]
        if stem in known:
            cases.append(known[stem]); continue
        if not edge:
            continue
        import scene_qa_v1
        qa = scene_qa_v1.SceneModel(scene, p)
        best = None
        roads = [r for r in scene['roads'] if (r.get('tags') or {}).get('highway') in ('trunk', 'primary', 'secondary', 'tertiary', 'unclassified')]
        for r in roads:
            line = LineString([q[:2] for q in r['points']])
            if line.length < 80:
                continue
            for f in np.linspace(.2, .8, 5):
                s = f * line.length
                a = np.asarray(line.interpolate(s - 15).coords[0]); b = np.asarray(line.interpolate(s + 15).coords[0])
                t = (b - a) / max(np.linalg.norm(b - a), 1e-9); nrm = np.array([t[1], -t[0]])
                mid = np.asarray(line.interpolate(s).coords[0])
                cam = mid + nrm * (r['width_m'] / 2 + 1.6)
                if qa.in_building(cam[None], 0.)[0] >= 0 or qa.on_asphalt(cam[None], .3)[0]:
                    continue
                ring = cam + np.array([[dx, dy] for dx in (-3, 0, 3) for dy in (-3, 0, 3)], float)
                if qa.g.at(qa.sidewalk, ring).any():                 # a rural edge: no sidewalk / kerb beside the camera
                    continue
                gi, gj, _ = qa.g.ij(cam[None])
                i0, j0 = int(gi[0]), int(gj[0])
                built = float((qa.bld_id[max(0, i0 - 40):i0 + 40, max(0, j0 - 40):j0 + 40] > 0).mean())
                ahead = [mid + t * k + nrm * (r['width_m'] / 2 + 3) for k in range(5, 40, 5)]
                if (qa.in_building(np.asarray(ahead), 2.) >= 0).any():
                    continue
                straight = float(np.dot((np.asarray(line.interpolate(s + 40).coords[0]) - mid) / 40., t))
                score = straight + .002 * line.length + (.5 if (r.get('tags') or {}).get('highway') in ('primary', 'secondary', 'tertiary') else 0) - 6 * built
                if best is None or score > best[0]:
                    best = (score, cam, t, nrm, r)
        if best is None:
            continue
        _, cam, t, nrm, r = best
        z = float(qa.rendered(cam[None])[0])
        look = cam + t * 30 - nrm * (r['width_m'] / 2 + 1.0)
        cases.append(dict(scene=stem, latitude=scene['origin']['latitude'], longitude=scene['origin']['longitude'],
                          utc='2026-06-21T05:30:00Z' if scene['origin']['longitude'] > 30 else '2026-06-21T17:30:00Z',
                          views=dict(near=dict(camera=[round(float(cam[0]), 3), round(float(cam[1]), 3), round(z + 1.6, 3)],
                                               look_at=[round(float(look[0]), 3), round(float(look[1]), 3), round(z + .9, 3)], focus_m=12.0,
                                               road=r.get('id')))))
    (ROOT / out).write_text(json.dumps(dict(version='kerbs_v1', tool='tools/prepare_street_ground_v1.py views', cases=cases), indent=1))
    print(json.dumps(cases, indent=1))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'views':
        ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('scenes', nargs='+'); ap.add_argument('--out', default='reports/benchmark/kerbs_views_v1.json')
        a = ap.parse_args(); plan_views(a.scenes, a.out); return
    ap = argparse.ArgumentParser(); ap.add_argument('scenes', nargs='+', type=Path); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    for p in a.scenes:
        prepare(p, a.dry_run)
        if not a.dry_run:   # street surfaces v2 sidecar: lane-centre drips clipped off the resurfaced carriageways
            try:
                import road_wear_v3
                road_wear_v3.main([p])
            except Exception as error:  # optional layer: never blocks street ground
                log(f'road_wear_v3 skipped: {error!r}')


if __name__ == '__main__':
    main()
