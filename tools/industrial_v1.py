"""MIT. Industrial v1: generative industrial / commercial / utility built features from OSM tags + geometry, scene
imagery and DEM (scene key `industrial_v1`, runtime Source/TruthTracks/TruthIndustrial.cpp, docs/INDUSTRIAL_V1.md).

Everything is derived from the scene's own OSM extract (scene.source), its buildings, its imagery and its terrain; nothing
is tuned to a location. Type comes from OSM tags, shape from OSM geometry (+ tag dimensions, else priors), colour from the
scene imagery where the imagery resolves the object (else documented palettes), row / tooth orientation from imagery
texture where the imagery resolves it (else the climate-optimal default).

Features (see FEATURES):
  tanks       man_made / building = storage_tank, silo, tank, gasometer, digester, slurry_tank, water_tower, bunker_silo:
              cylinder shells (smooth / corrugated / concrete), cone / dome roofs, rails, ladders; replaces the generic
              building prism of the same OSM element
  chimneys    man_made=chimney (height tag, else prior), aviation bands when >= 100 m; cooling towers (tower:type=cooling
              / man_made=cooling_tower)
  power       power=substation (mapped transformers / portals / switches, else an inferred bay layout + control kiosk),
              power=plant / generator (solar farms + rooftop arrays, rows from imagery), small kiosks
  fuel        amenity=fuel (canopy from a mapped building=roof, else a synthesized canopy; islands, dispensers, price
              pylon, downlights), amenity=charging_station (chargers)
  parking     amenity=parking surface lots: stall markings along mapped parking aisles (else inferred double-loaded
              modules), lot lights; free stall slots exported for parked-vehicle placement
  pipelines   man_made=pipeline above ground, man_made=goods_conveyor galleries, supports
  cranes      man_made=crane (crane:type: tower / portal / gantry / container), container terminal blocks + RTGs
  buildings   industrial / warehouse / retail big boxes: loading docks (doors, shelters, bumpers, trailers), drive-in
              roll-up doors, sawtooth (north-light) roofs from roof:shape or imagery periodicity, barrel roofs (hangars /
              roof:shape=round) with hangar doors, roof exhaust fans, ridge vents on pitched sheds
  greenhouses building=greenhouse: glass walls + Venlo ridge-and-furrow roofs (replaces the opaque prism)
  yards       landuse=industrial / port / man_made=works open ground: pallets, IBCs, skips, storage containers by back
              walls, kept off vegetation (imagery), roads and buildings

Object record (runtime contract, ENU metres, degrees):
  {id, cls, kind, osm, xy:[x, y], yaw, sup, bld?, r?, parts:[[mesh, dx, dy, dz, yaw, pitch, roll, sx, sy, sz, r, g, b, r2, g2, b2, w], ...]}
  sup: 'ground' (base = lowest rendered terrain at the anchor and at radius r), 'ground_each' (each part on the terrain
  under its own xy), 'building' (base = the building's rendered wall base). Parts: local offset rotated by the object yaw;
  part yaw about Z, pitch = nose-up about the part's Y, roll lifts the part's +Y edge; scale per mesh conventions
  (tools/industrial_v1_blender.py); r..b2 = main / trim linear colours (CD 0-5), w = weathering / haze (CD 6).
"""
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'industrial_v1'
SCHEMA = 1

# --------------------------------------------------------------------------------------------- deterministic helpers


def unit(*key):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, (VERSION,) + key)).encode()).digest()[:8], 'big') / 2 ** 64


def pick(seq, *key):
    return seq[min(len(seq) - 1, int(unit(*key) * len(seq)))]


def srgb(h):
    h = h.lstrip('#'); v = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [round(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4, 4) for x in v]


def lum(c):
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def num(v, default=None):
    """OSM numeric value in metres ('12', '12 m', '40 ft', '12.5')."""
    if v is None:
        return default
    s = str(v).strip().lower().replace(',', '.')
    try:
        if s.endswith('ft') or s.endswith("'"):
            return float(s.rstrip("ft' ").strip()) * .3048
        return float(s.split()[0].rstrip('m'))
    except (ValueError, IndexError):
        return default


def r3(v):
    return round(float(v), 3)


def part(mesh, dx=0., dy=0., dz=0., yaw=0., pitch=0., roll=0., sx=1., sy=1., sz=1., main=(.5, .5, .5), trim=(.2, .2, .2), w=.3):
    return [mesh, r3(dx), r3(dy), r3(dz), r3(yaw), r3(pitch), r3(roll), r3(sx), r3(sy), r3(sz),
            *[round(float(x), 4) for x in main], *[round(float(x), 4) for x in trim], round(float(w), 3)]


def obb(poly):
    """(centre, long axis angle rad, long length, short length) of the minimum rotated rectangle."""
    r = poly.minimum_rotated_rectangle
    if r.geom_type != 'Polygon':
        c = poly.centroid
        return (c.x, c.y), 0., 0., 0.
    p = list(r.exterior.coords)[:4]
    e = [(p[i], p[(i + 1) % 4]) for i in range(4)]
    a, b = max(e, key=lambda ab: math.dist(*ab))
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    L = math.dist(a, b); W = min(math.dist(*x) for x in e)
    c = r.centroid
    return (c.x, c.y), ang, L, W


def to_local(x, y, cx, cy, ang):
    c, s = math.cos(ang), math.sin(ang); dx, dy = x - cx, y - cy
    return dx * c + dy * s, -dx * s + dy * c


def from_local(u, v, cx, cy, ang):
    c, s = math.cos(ang), math.sin(ang)
    return cx + u * c - v * s, cy + u * s + v * c


def rect(cx, cy, ang, L, W):
    return affinity.translate(affinity.rotate(box(-L / 2, -W / 2, L / 2, W / 2), ang, use_radians=True, origin=(0, 0)), cx, cy)


def circularity(poly):
    return 4 * math.pi * poly.area / max(poly.length ** 2, 1e-9)


# --------------------------------------------------------------------------------------------- OSM


class Osm:
    """Nodes / ways / multipolygon relations of the scene extract in scene-local ENU metres."""

    def __init__(self, path, lat0, lon0):
        from prepare_scene import local_point
        root = ET.parse(path).getroot()
        self.nodes, self.tags, self.ways, self.rels = {}, {}, {}, {}
        for n in root.iter('node'):
            x, y, _ = local_point(float(n.get('lat')), float(n.get('lon')), lat0, lon0, None)
            self.nodes[n.get('id')] = (x, y)
            t = {k.get('k'): k.get('v') for k in n.findall('tag')}
            if t:
                self.tags[n.get('id')] = t
        for w in root.iter('way'):
            refs = [r.get('ref') for r in w.findall('nd')]
            pts = [self.nodes[r] for r in refs if r in self.nodes]
            self.ways[w.get('id')] = dict(refs=refs, pts=pts, tags={k.get('k'): k.get('v') for k in w.findall('tag')},
                                          closed=len(refs) > 3 and refs[0] == refs[-1] and len(pts) == len(refs))
        for r in root.iter('relation'):
            t = {k.get('k'): k.get('v') for k in r.findall('tag')}
            if t.get('type') != 'multipolygon':
                continue
            outer = [m.get('ref') for m in r.findall('member') if m.get('type') == 'way' and m.get('role') in ('outer', '')]
            inner = [m.get('ref') for m in r.findall('member') if m.get('type') == 'way' and m.get('role') == 'inner']
            self.rels[r.get('id')] = dict(tags=t, outer=outer, inner=inner)

    def node_features(self, pred):
        for nid, t in self.tags.items():
            if pred(t):
                yield 'node/' + nid, Point(self.nodes[nid]), t

    def area_features(self, pred):
        """(key, Polygon, tags) of closed ways and multipolygon relations whose tags satisfy pred."""
        for wid, w in self.ways.items():
            if w['closed'] and pred(w['tags']):
                p = Polygon(w['pts']).buffer(0)
                if not p.is_empty and p.area > .5:
                    yield 'way/' + wid, (max(p.geoms, key=lambda g: g.area) if p.geom_type == 'MultiPolygon' else p), w['tags']
        for rid, r in self.rels.items():
            if not pred(r['tags']):
                continue
            lines = [LineString(self.ways[w]['pts']) for w in r['outer'] if w in self.ways and len(self.ways[w]['pts']) >= 2]
            holes = [LineString(self.ways[w]['pts']) for w in r['inner'] if w in self.ways and len(self.ways[w]['pts']) >= 2]
            if not lines:
                continue
            polys = list(polygonize(linemerge(lines)))
            hp = list(polygonize(linemerge(holes))) if holes else []
            if not polys:
                continue
            p = unary_union(polys).difference(unary_union(hp)) if hp else unary_union(polys)
            p = p.buffer(0)
            if not p.is_empty:
                yield 'relation/' + rid, p, r['tags']

    def line_features(self, pred):
        for wid, w in self.ways.items():
            if len(w['pts']) >= 2 and pred(w['tags']):
                yield 'way/' + wid, LineString(w['pts']), w['tags']


# --------------------------------------------------------------------------------------------- scene context


class Imagery:
    """Scene imagery (terrain.imagery_file, or an explicit file + extent such as the context collar) sampled in linear RGB;
    px = metres per pixel."""

    def __init__(self, scene, file=None, extent=None):
        import roof_imagery_v1 as ri
        t = scene.get('terrain') or {}
        file, extent = file or t.get('imagery_file'), extent or t.get('imagery_extent_m')
        self.ok = bool(file and extent and (ROOT / file).exists())
        if self.ok:
            self.im = ri.Imagery(ROOT / file, extent)
            self.px = self.im.px
            self.lin = None
        else:
            self.px = 1e9

    def linear(self):
        if self.lin is None:
            a = self.im.img.astype(np.float32) / 255.0
            self.lin = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4).astype(np.float32)
        return self.lin

    def window(self, poly):
        if not self.ok:
            return None
        w = self.im.window(poly)
        if w is None:
            return None
        rgb, mask = w
        if mask.sum() < 4:
            return None
        lin = np.where(rgb / 255.0 <= .04045, rgb / 255.0 / 12.92, ((rgb / 255.0 + .055) / 1.055) ** 2.4)
        return lin, mask

    def median(self, poly, lit=True):
        """Median linear colour of the lit pixels inside poly, or None when the imagery cannot resolve it."""
        if not self.ok or poly.area < 9 * self.px * self.px:
            return None
        w = self.window(poly)
        if w is None:
            return None
        lin, mask = w; c = lin[mask]
        if lit:
            y = c @ np.array([.2126, .7152, .0722])
            keep = y >= max(.02, .45 * np.percentile(y, 85))
            if keep.sum() >= 4:
                c = c[keep]
        return [float(v) for v in np.median(c, axis=0)]

    def at(self, x, y):
        if not self.ok:
            return None
        e = self.im.ext; c = int((x - e['west_m']) / self.px); r = int((e['north_m'] - y) / self.px)
        if 0 <= r < self.im.h and 0 <= c < self.im.w:
            v = self.im.img[r, c] / 255.0
            return [float(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4) for x in v]
        return None

    def vegetated(self, x, y, rad=1.5):
        """True when the imagery shows vegetation at (x, y) (green excess on a small window)."""
        if not self.ok or self.px > 3:
            return False
        w = self.window(Point(x, y).buffer(max(rad, self.px)))
        if w is None:
            return False
        lin, mask = w; c = np.median(lin[mask], axis=0)
        return bool(c[1] > 1.08 * c[0] and c[1] > 1.04 * c[2] and c[1] > .03)

    def orientation(self, poly, min_period=2.5, max_period=20.):
        """Dominant stripe orientation (rad, direction of the stripes) and period (m) inside poly from the imagery
        texture: structure tensor for the orientation, 1D autocorrelation across the stripes for the period. None when
        the imagery is too coarse or the texture is not anisotropic."""
        if not self.ok or self.px > max(.75, min_period / 3):
            return None
        w = self.window(poly.buffer(-max(1.0, 2 * self.px)))
        if w is None:
            return None
        lin, mask = w
        y = lin @ np.array([.2126, .7152, .0722])
        if mask.sum() < 400:
            return None
        gy, gx = np.gradient(y)
        gx, gy = gx[mask], -gy[mask]          # image rows grow southward
        jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
        tr = jxx + jyy
        if tr <= 1e-9:
            return None
        coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy) / tr
        theta = .5 * math.atan2(2 * jxy, jxx - jyy)        # dominant gradient direction
        if coh < .25:
            return None
        stripe = theta + math.pi / 2
        # period: profile of y along the gradient direction
        ys, xs = np.nonzero(mask)
        e = self.im.ext
        X = xs * self.px; Y = -ys * self.px
        s = X * math.cos(theta) + Y * math.sin(theta)
        bins = np.floor((s - s.min()) / (self.px * .5)).astype(int)
        prof = np.bincount(bins, weights=y[mask]) / np.maximum(np.bincount(bins), 1)
        prof = prof - prof.mean()
        if len(prof) < 3 * max_period / (self.px * .5) * .5:
            return dict(stripe=stripe, coherence=coh, period=None)
        ac = np.correlate(prof, prof, 'full')[len(prof) - 1:]
        ac /= max(ac[0], 1e-12)
        lo, hi = int(min_period / (self.px * .5)), min(len(ac) - 1, int(max_period / (self.px * .5)))
        if hi <= lo + 2:
            return dict(stripe=stripe, coherence=coh, period=None)
        k = lo + int(np.argmax(ac[lo:hi]))
        period = k * self.px * .5 if ac[k] > .2 else None
        return dict(stripe=stripe, coherence=coh, period=period, peak=float(ac[k]))


class Ndsm:
    """Measured height above ground (elevation_ndsm_v1: DSM - DTM on the terrain grid) where the scene's elevation provider
    has a DSM (AHN, LINZ, IGN...). Used for tank / silo / chimney / tower heights; None elsewhere."""

    def __init__(self, scene):
        self.ok = False
        rec = scene.get('elevation_ndsm_v1') or {}
        f = (rec.get('ndsm') or {}).get('file')
        if not f or not (ROOT / f).exists():
            return
        from PIL import Image
        a = np.asarray(Image.open(ROOT / f), np.float32)
        self.z = np.where(a <= float(rec.get('nodata', -9999)) + .5, np.nan, a)
        self.h, self.w = self.z.shape
        self.west, self.north = float(rec['west_m']), float(rec['north_m'])
        self.sx, self.sy = (float(v) for v in rec['sample_spacing_m'])
        self.provider = rec.get('provider_id')
        self.ok = True

    def stat(self, poly, q=90, min_px=4):
        if not self.ok:
            return None
        x0, y0, x1, y1 = poly.bounds
        c0 = max(0, int((x0 - self.west) / self.sx) - 1); c1 = min(self.w, int((x1 - self.west) / self.sx) + 2)
        r0 = max(0, int((self.north - y1) / self.sy) - 1); r1 = min(self.h, int((self.north - y0) / self.sy) + 2)
        if c1 <= c0 or r1 <= r0:
            return None
        cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        xs = self.west + (cc + .5) * self.sx; ys = self.north - (rr + .5) * self.sy
        m = shapely.contains_xy(poly, xs, ys)
        v = self.z[r0:r1, c0:c1][m]
        v = v[np.isfinite(v)]
        if v.size < min_px:
            return None
        return float(np.percentile(v, q))


class Ctx:
    def __init__(self, scene, osm, imagery):
        self.scene, self.osm, self.img = scene, osm, imagery
        self.R = float(scene.get('radius_m') or 600)
        self.lat = float(scene['origin']['latitude'])
        self.bounds = box(-self.R, -self.R, self.R, self.R)
        self.inner_bounds = self.bounds.buffer(-2, join_style='mitre')
        self.objects, self.replaced, self.roof_overrides, self.slots, self.wall_overrides = [], [], [], [], []
        self.stats = defaultdict(int); self.notes = []
        self.blds = {}
        for b in scene.get('buildings') or []:
            try:
                p = Polygon([q[:2] for q in b['footprint']]).buffer(0)
            except (KeyError, ValueError, TypeError):
                continue
            if not p.is_empty:
                self.blds[b['id']] = (p if p.geom_type == 'Polygon' else max(p.geoms, key=lambda g: g.area), b)
        self.bld_ids = list(self.blds)
        self.bld_tree = shapely.STRtree([self.blds[i][0] for i in self.bld_ids]) if self.bld_ids else None
        roads = []
        for r in scene.get('roads') or []:
            try:
                ln = LineString([q[:2] for q in r['points']])
            except (KeyError, ValueError):
                continue
            roads.append(ln.buffer(max(1.5, float(r.get('width_m') or 6) / 2 + .5)))
        self.roads = unary_union(roads) if roads else Polygon()
        self.taken = []          # footprints of placed ground objects
        t = scene.get('terrain') or {}
        self.terrain = t if t.get('heights_m') else None
        self.ndsm = Ndsm(scene)

    # -- queries
    def buildings_near(self, geom):
        if not self.bld_tree:
            return []
        return [self.bld_ids[i] for i in self.bld_tree.query(geom)]

    def building_for(self, key, poly=None):
        """Scene building record generated from the OSM element `key` (or overlapping poly by > 60 %)."""
        kind, oid = key.split('/')
        bid = f'osm_{kind}_{oid}'
        if bid in self.blds and self.blds[bid][1].get('id') == bid:
            return bid
        if poly is not None:
            for i in self.buildings_near(poly):
                p = self.blds[i][0]
                if p.intersection(poly).area > .6 * min(p.area, poly.area):
                    return i
        return None

    def free(self, geom, allow_buildings=(), roads=True):
        if not geom.within(self.inner_bounds):
            return False
        if roads and geom.intersects(self.roads):
            return False
        for i in self.buildings_near(geom):
            if i not in allow_buildings and i not in self.replaced and self.blds[i][0].intersects(geom):
                return False
        return not any(geom.intersects(t) for t in self.taken[-4000:])

    def dem(self, x, y):
        if not self.terrain:
            return 0.
        from refine_terrain_surface import terrain_heights
        return float(terrain_heights(self.terrain, np.array([[x, y]], float))[0])

    def add(self, obj, footprint=None):
        self.objects.append(obj); self.stats[obj['cls']] += 1
        if footprint is not None:
            self.taken.append(footprint)
        return obj


def obj(cls, kind, osm, x, y, yaw=0., sup='ground', r=0., bld=None, ident=None):
    o = dict(id=ident or f'{kind}/{osm}', cls=cls, kind=kind, osm=osm, xy=[r3(x), r3(y)], yaw=r3(yaw), sup=sup, parts=[])
    if r:
        o['r'] = r3(r)
    if bld:
        o['bld'] = bld
    return o


# --------------------------------------------------------------------------------------------- palettes (linear RGB)

TANK_PAINT = [srgb(h) for h in ('#e8e8e2', '#d9d9d2', '#c9cbc6', '#b9bdb8', '#dcd6c4')]
WATER_TANK_PAINT = [srgb(h) for h in ('#9fb2a0', '#c8cfc4', '#8fa6b4', '#d8d5c8', '#7f9b85')]
CONCRETE = [srgb(h) for h in ('#a7a49c', '#b4b0a6', '#9b988f', '#bdb7aa')]
BRICK = [srgb(h) for h in ('#8a4a36', '#7a3f2e', '#94573f')]
GRAIN_BIN = [srgb(h) for h in ('#c3c7c6', '#b3b8b8', '#cfd2d0')]
CRANE = [srgb(h) for h in ('#e0b81c', '#d93f2b', '#e8e6e0', '#3d6fb0', '#e07a1f')]
# weathered container paints with a fleet-like weighting (grey / white / blue / red-brown dominate; strong colours rarer)
CONTAINER = [srgb(h) for h in ('#8e3a2f', '#3f6187', '#6d7275', '#c9c6bd', '#a24a2e', '#565b60', '#2f4a6e', '#b5b2aa', '#7d3a33', '#4a6f5a',
                                '#9a7a3a', '#c2742f', '#3d5a80', '#8a8f91')]
CANOPY = [srgb(h) for h in ('#c8202a', '#1e7d3a', '#1f4f9c', '#f2c31b', '#e2601b', '#2a2d33', '#0f8a8a')]
TRANSFORMER = [srgb(h) for h in ('#8f9a92', '#9aa29f', '#7d8780')]
METAL_WALL = [srgb(h) for h in ('#c9ccca', '#aeb4b4', '#d8d6cf', '#8e9a9c', '#b8b2a2')]
SKIP = [srgb(h) for h in ('#d0a020', '#2c6aa6', '#3d7a3d', '#a83228', '#6a6a6a')]
TRAILER = [srgb(h) for h in ('#e9e9e6', '#d5d5d2', '#9aa0a6', '#2f5f9e', '#b33a2e', '#3e3e40')]
GOODS = [srgb(h) for h in ('#b08a5a', '#c8a978', '#d8d8d0', '#3a6aa0', '#8a8f86')]
GREY = srgb('#8c8f90'); DARK = srgb('#2a2b2c'); WHITE = srgb('#ececea'); YELLOW = srgb('#e8c21a')


def clamp_albedo(c, lo=.04, hi=.75):
    if c is None:
        return None
    y = lum(c)
    k = 1.0 if lo <= y <= hi else (lo / max(y, 1e-6) if y < lo else hi / y)
    return [min(1., max(0., v * k)) for v in c]


def imagery_colour(ctx, poly, fallback, min_px=6):
    """Imagery median colour when the imagery resolves the object (>= min_px pixels across), else fallback."""
    if ctx.img.ok and math.sqrt(poly.area) >= min_px * ctx.img.px:
        c = clamp_albedo(ctx.img.median(poly.buffer(-max(.3, ctx.img.px))))
        if c is not None:
            ctx.stats['colour_from_imagery'] += 1
            return c
    ctx.stats['colour_from_palette'] += 1
    return fallback


# --------------------------------------------------------------------------------------------- tanks / silos / towers

TANK_MM = {'storage_tank', 'silo', 'tank', 'gasometer', 'digester', 'water_tower', 'bunker_silo', 'slurry_tank', 'reservoir_covered'}
TANK_B = {'storage_tank', 'silo', 'tank', 'gasometer', 'digester', 'slurry_tank', 'water_tower', 'bunker_silo'}


def _tank_kind(t):
    mm, b = t.get('man_made'), t.get('building')
    k = mm if mm in TANK_MM else b if b in TANK_B else None
    if k == 'tank':
        k = 'storage_tank'
    return k


def in_landuse(ctx, p, values):
    return any(poly.intersects(p) for poly in ctx.landuse.get(values, []))


def tanks(ctx):
    feats = list(ctx.osm.area_features(lambda t: _tank_kind(t) is not None))
    feats += [(k, g, t) for k, g, t in ctx.osm.node_features(lambda t: _tank_kind(t) is not None)]
    farm = ctx.landuse_union(('farmyard', 'farmland', 'agricultural'))
    for key, g, t in feats:
        kind = _tank_kind(t)
        if kind == 'reservoir_covered':
            continue
        if not g.within(ctx.bounds.buffer(-1)):
            continue
        is_node = g.geom_type == 'Point'
        if is_node:
            d = num(t.get('diameter'), None) or num(t.get('width'), None) or {'silo': 6., 'water_tower': 10., 'gasometer': 30.}.get(kind, 8.)
            c = g; poly = g.buffer(d / 2, 32)
        else:
            poly = g
            if kind == 'bunker_silo':
                bunker(ctx, key, poly, t); continue
            if circularity(poly) < .72:
                # rectangular "tanks" (basins, bunkers, slurry stores) stay generic buildings
                ctx.stats['tank_skipped_not_round'] += 1
                continue
            d = 2 * math.sqrt(poly.area / math.pi); c = poly.centroid
        bid = ctx.building_for(key, None if is_node else poly)
        b = ctx.blds[bid][1] if bid else None
        h_tag = num(t.get('height'), None) or (num(b['tags'].get('height'), None) if b else None)
        levels = num(t.get('building:levels'), None)
        content = (t.get('content') or t.get('substance') or '').lower()
        farmy = bool(farm and farm.intersects(poly)) or content in ('grain', 'feed', 'corn', 'wheat', 'manure', 'silage')
        if kind == 'water_tower':
            water_tower(ctx, key, c, d, h_tag, t, bid); continue
        if kind == 'silo':
            h = h_tag or (levels * 3. if levels else (min(max(1.1 * d, 6.), 16.) if farmy else min(max(3. * d, 12.), 45.)))
        elif kind == 'gasometer':
            h = h_tag or min(max(.9 * d, 20.), 90.)
        elif kind in ('digester', 'slurry_tank'):
            h = h_tag or min(max(.35 * d, 4.), 12.)
        else:
            h = h_tag or (levels * 3. if levels else min(max(.55 * d + 4., 4.), 22.))
        measured = ctx.ndsm.stat(poly.buffer(-max(.5, .15 * d)), 90) if not is_node and not h_tag else None
        if measured is not None and measured > 2.5:
            # nDSM p90 inside the eroded outline ~ the shell top (roof cone / dome adds a little)
            h = measured * (.93 if kind != 'gasometer' else .9); ctx.stats['height_from_ndsm'] += 1
        h = float(min(max(h, 2.5), 120.))
        style = ('bin' if (kind == 'silo' and farmy) else 'concrete_silo' if kind == 'silo' else
                 'gasometer' if kind == 'gasometer' else 'digester' if kind in ('digester', 'slurry_tank') else 'tank')
        fallback = (pick(GRAIN_BIN, key) if style == 'bin' else pick(CONCRETE, key) if style == 'concrete_silo' else
                    pick(WATER_TANK_PAINT, key) if 'water' in content else pick(TANK_PAINT, key))
        floating = style == 'tank' and (t.get('storage_tank:roof') or t.get('roof') or '').lower() in ('floating', 'external_floating')
        if style == 'tank' and not floating and not is_node and d >= 14:
            floating = floating_roof(ctx, poly)
        col = top_colour(ctx, poly, floating) if not is_node else None
        if col is not None:
            ctx.stats['colour_from_imagery_top'] += 1
        else:
            col = imagery_colour(ctx, poly, fallback)
        if style == 'concrete_silo':     # imagery sees the roof; walls keep concrete tones close to it
            col = [(a + b2) / 2 for a, b2 in zip(col, fallback)]
        trim = [v * .7 for v in col]
        if floating:
            style = 'floating'
            ctx.stats['floating_roof_from_imagery'] += 1
        o = obj({'bin': 'silo', 'concrete_silo': 'silo'}.get(style, 'storage_tank'), style, key, c.x, c.y, 0., 'ground', d / 2)
        shell = {'bin': 'cyl', 'concrete_silo': 'cyl_concrete', 'tank': 'cyl_plain', 'gasometer': 'cyl_plain', 'digester': 'cyl_concrete',
                 'floating': 'tank_open'}[style]
        o['parts'].append(part(shell, dz=-.6, sx=d, sy=d, sz=h + .6, main=col, trim=trim, w=.35))
        if style != 'bin':
            o['parts'].append(part('cyl_concrete', dz=-.5, sx=d + .8, sy=d + .8, sz=.75, main=pick(CONCRETE, key, 'pad'), w=.5))
        if style == 'bin':
            rise = .29 * d / 2 * 2 * .5   # ~30 deg roof
            o['parts'].append(part('cone_roof', dz=h, sx=d, sy=d, sz=.29 * d, main=col, trim=trim))
        elif style == 'gasometer':
            o['parts'].append(part('dome_roof', dz=h, sx=d, sy=d, sz=.12 * d, main=col, trim=trim))
            n = max(8, int(math.pi * d / 9))
            for k in range(n):
                a = 2 * math.pi * k / n
                o['parts'].append(part('lattice_column', dx=(d / 2 + .8) * math.cos(a), dy=(d / 2 + .8) * math.sin(a), sx=1, sy=1, sz=(h + .12 * d + 4) / 10,
                                       main=GREY))
        elif style == 'digester':
            o['parts'].append(part('dome_roof', dz=h, sx=d, sy=d, sz=.22 * d, main=pick(GRAIN_BIN, key, 'membrane'), trim=trim))
        elif style == 'concrete_silo':
            o['parts'].append(part('cone_roof', dz=h, sx=d, sy=d, sz=min(.08 * d, 1.2), main=col, trim=trim))
        elif style == 'floating':
            # pontoon deck floating ~2-5 m below the rim (fill level unknown: seeded), seal ring as a darker rim
            deck = h - 1.8 - 3.0 * unit(key, 'fill')
            o['parts'].append(part('cyl_plain', dz=deck - .4, sx=d - .6, sy=d - .6, sz=.4, main=[v * .82 for v in col], trim=trim, w=.6))
            o['parts'].append(part('cyl_lo', dz=deck - .2, sx=1.2, sy=1.2, sz=.5, main=GREY))
        else:
            rise = max(.3, .07 * d)
            o['parts'].append(part('cone_roof', dz=h, sx=d, sy=d, sz=rise, main=col, trim=trim))
        if d >= 5 and style in ('tank', 'gasometer', 'concrete_silo', 'floating'):
            ring_rail(o, d / 2 - .15, h + (min(.08 * d, 1.2) if style == 'concrete_silo' else 0.) * .1, GREY)
        a0 = unit(key, 'ladder') * 2 * math.pi
        if style in ('tank', 'floating') and d >= 8 and h >= 6:
            spiral_stair(o, d / 2, h, a0, GREY)
        elif h >= 4 and style != 'digester':
            o['parts'].append(part('ladder', dx=(d / 2 - .17) * math.cos(a0), dy=(d / 2 - .17) * math.sin(a0), yaw=math.degrees(a0), sz=h, main=GREY))
        ctx.add(o, poly.buffer(.5))
        if bid:
            ctx.replaced.append(bid)


def locate_top(ctx, poly):
    """The tank / silo top in the imagery: aerial imagery is not a true ortho for tall objects, so the mapped circle is
    shifted (<= 0.35 R) to the position that maximises the brightness of the shell-rim annulus (0.9-1.0 R).
    Returns (lin rgb HxWx3, luminance, radius map rr in R units) or None when the imagery cannot resolve the top."""
    if not ctx.img.ok or ctx.img.px > max(.6, math.sqrt(poly.area / math.pi) / 6):
        return None
    c = poly.centroid; R = math.sqrt(poly.area / math.pi)
    area = c.buffer(1.5 * R, 48)
    w = ctx.img.window(area)
    if w is None:
        return None
    lin, _ = w
    y = lin @ np.array([.2126, .7152, .0722])
    e = ctx.img.im.ext; px = ctx.img.px
    minx, miny, maxx, maxy = area.bounds
    c0 = int(math.floor((minx - e['west_m']) / px)) - 1; r0 = int(math.floor((e['north_m'] - maxy) / px)) - 1
    rows, cols = np.indices(y.shape)
    X = e['west_m'] + (cols + c0 + .5) * px - c.x; Y = e['north_m'] - (rows + r0 + .5) * px - c.y
    best = None
    for dx in np.linspace(-.35, .35, 11) * R:
        for dy in np.linspace(-.35, .35, 11) * R:
            rr = np.hypot(X - dx, Y - dy) / R
            rim = (rr > .9) & (rr < 1.0)
            if rim.sum() < 12:
                continue
            v = float(np.percentile(y[rim], 60))
            if best is None or v > best[0]:
                best = (v, dx, dy)
    if best is None:
        return None
    return lin, y, np.hypot(X - best[1], Y - best[2]) / R, best[0]


def top_colour(ctx, poly, floating=False):
    """Paint colour of a tank / silo from its imagery top: mean linear RGB of the lit (55-92 % luminance) pixels of the
    located top disc (the rim annulus for open floating-roof tanks), so cast / rim shadows and specular glints do not
    grey it. None when unresolved."""
    t = locate_top(ctx, poly)
    if t is None:
        return None
    lin, y, rr, _ = t
    m = (rr > .88) & (rr < 1.0) if floating else rr < .92
    if m.sum() < 12:
        return None
    v = y[m]; lo, hi = np.percentile(v, 55), np.percentile(v, 92)
    sel = m & (y >= lo) & (y <= hi)
    if sel.sum() < 6:
        return None
    return clamp_albedo([float(x) for x in lin[sel].mean(axis=0)], .04, .78)


def floating_roof(ctx, poly):
    """Open-top floating-roof tank from the imagery (<= 0.5 m): on the located top (locate_top) a fixed cone / dome roof
    is bright up to the rim; a floating deck sits metres below the rim and shows a large shaded / dark part of the
    interior (rim shadow, darker pontoon deck). Floating = on average >= 40 % of three concentric zones (< 0.3, 0.3-0.55,
    0.55-0.85 R) and >= 40 % of the middle zone darker than 45 % of the rim brightness."""
    if not ctx.img.ok or ctx.img.px > .5:
        return False
    t = locate_top(ctx, poly)
    if t is None:
        return False
    lin, y, rr, v = t
    fr = []
    for a, b in ((0., .3), (.3, .55), (.55, .85)):
        m = (rr >= a) & (rr < b)
        if m.sum() < 12:
            return False
        fr.append(float((y[m] < .45 * v).mean()))
    # walkways, vents and stains darken a part of a fixed roof; a sunken deck darkens most of the disc
    return sum(fr) / 3 >= .4 and fr[1] >= .4


def ring_rail(o, r, z, col, seg_len=2.5):
    """Roof-edge guard rail of radius r at height z as straight rail segments (posts keep their size at any diameter)."""
    n = max(8, int(math.ceil(2 * math.pi * r / seg_len)))
    for k in range(n):
        a, b = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        xa, ya, xb, yb = r * math.cos(a), r * math.sin(a), r * math.cos(b), r * math.sin(b)
        o['parts'].append(part('rail_segment', xa, ya, z, math.degrees(math.atan2(yb - ya, xb - xa)), sx=math.dist((xa, ya), (xb, yb)), main=col))


def spiral_stair(o, r, h, a0, col, slope_deg=38.):
    """Spiral stair climbing the shell of a vertical tank (outside the shell, counter-clockwise from angle a0), in straight
    flights of <= 12 deg of arc with a landing at the roof edge."""
    run = h / math.tan(math.radians(slope_deg))
    arc = run / r
    n = max(2, int(math.ceil(math.degrees(arc) / 12.)))
    rr = r + .05
    for k in range(n):
        a, b = a0 - arc * k / n, a0 - arc * (k + 1) / n      # clockwise: the flight's +Y (left) side faces away from the shell
        xa, ya, xb, yb = rr * math.cos(a), rr * math.sin(a), rr * math.cos(b), rr * math.sin(b)
        za, zb = h * k / n, h * (k + 1) / n
        L = math.dist((xa, ya), (xb, yb))
        # flight local +X along the arc chord, +Y outward from the shell
        o['parts'].append(part('stair_flight', xa, ya, za, math.degrees(math.atan2(yb - ya, xb - xa)), sx=L, sy=1., sz=zb - za, main=col))
    b = a0 - arc
    o['parts'].append(part('box_steel', (rr + .4) * math.cos(b), (rr + .4) * math.sin(b), h - .05, math.degrees(b), sx=.9, sy=1.6, sz=.06, main=col))


def bunker(ctx, key, poly, t):
    """Bunker silo (clamp): three concrete walls open at one short end, 3 m high."""
    (cx, cy), ang, L, W = obb(poly)
    if L < 6 or W < 3:
        return
    h = num(t.get('height'), 3.) or 3.
    o = obj('silo', 'bunker_silo', key, cx, cy, math.degrees(ang), 'ground', max(L, W) / 2)
    col = pick(CONCRETE, key)
    for side in (-1, 1):
        o['parts'].append(part('box_concrete', dy=side * (W / 2 - .15), dz=-.3, sx=L, sy=.3, sz=h + .3, main=col))
    o['parts'].append(part('box_concrete', dx=L / 2 - .15, dz=-.3, sx=.3, sy=W, sz=h + .3, main=col))
    ctx.add(o, poly)
    bid = ctx.building_for(key, poly)
    if bid:
        ctx.replaced.append(bid)


def water_tower(ctx, key, c, d, h_tag, t, bid):
    h = float(h_tag or 30.)
    d = float(min(max(d, 6.), 30.))
    bowl_h = min(.75 * d, .45 * h)
    col = imagery_colour(ctx, c.buffer(d / 2), pick(WATER_TANK_PAINT, key))
    o = obj('water_tower', 'water_tower', key, c.x, c.y, 0., 'ground', d / 2)
    top = h - bowl_h
    if d >= 12 or unit(key, 'pedestal') < .5:
        o['parts'].append(part('cyl_plain', dz=-.5, sx=d * .32, sy=d * .32, sz=top + .6, main=col))
        o['parts'].append(part('hopper', dz=top - .25 * d, sx=d, sy=d, sz=.25 * d + .01, main=col))
    else:
        r = d * .42
        for k in range(4):
            a = math.pi / 4 + k * math.pi / 2
            o['parts'].append(part('cyl_lo', dx=r * math.cos(a), dy=r * math.sin(a), dz=-.3, sx=.7, sy=.7, sz=top + .6, main=GREY))
        o['parts'].append(part('cyl_lo', dz=-.3, sx=.9, sy=.9, sz=top + .3, main=GREY))
    o['parts'].append(part('water_tower_bowl', dz=top, sx=d, sy=d, sz=bowl_h, main=col))
    ring_rail(o, d * .5, top + bowl_h * .5, GREY)
    ctx.add(o, c.buffer(d / 2))
    if bid:
        ctx.replaced.append(bid)


def chimneys(ctx):
    feats = list(ctx.osm.node_features(lambda t: t.get('man_made') == 'chimney'))
    feats += list(ctx.osm.area_features(lambda t: t.get('man_made') == 'chimney' or t.get('building') == 'chimney'))
    seen = []
    for key, g, t in feats:
        if not g.within(ctx.bounds.buffer(-1)):
            continue
        c = g.centroid if g.geom_type != 'Point' else g
        if any(c.distance(s) < 1 for s in seen):
            continue
        seen.append(c)
        h = num(t.get('height'), None)
        bid = ctx.building_for(key, None if g.geom_type == 'Point' else g)
        on_roof = None
        if g.geom_type == 'Point' and not bid:
            for i in ctx.buildings_near(g):
                if ctx.blds[i][0].contains(g):
                    on_roof = i
        if h is None and not on_roof:
            m = ctx.ndsm.stat(c.buffer(3. if g.geom_type == 'Point' else max(2., math.sqrt(g.area) / 2)), 99, 2)
            if m is not None and m > 8:
                h = m; ctx.stats['height_from_ndsm'] += 1
        if h is None:
            h = 12. if on_roof else (45. if in_landuse(ctx, g, 'industrial_like') else 25.)
        h = float(min(max(h, 4.), 420.))
        d = (2 * math.sqrt(g.area / math.pi) if g.geom_type != 'Point' and g.area > 1 else
             num(t.get('diameter'), None) or min(max(.075 * h, 1.2), 25.))
        mat = (t.get('building:material') or t.get('material') or '').lower()
        col = pick(BRICK, key) if mat in ('brick', 'bricks') or (h < 60 and unit(key, 'brick') < .35 and mat != 'concrete') else pick(CONCRETE, key)
        o = obj('chimney', 'chimney', key, c.x, c.y, 0., 'building' if on_roof else 'ground', d / 2, bld=on_roof)
        base = 0.
        if on_roof:
            b = ctx.blds[on_roof][1]
            base = roof_height_at(b, c.x, c.y) or 0.
        o['parts'].append(part('chimney', dz=base - (0 if on_roof else .5), sx=d, sy=d, sz=h + (0 if on_roof else .5), main=col,
                               trim=[v * .55 for v in col], w=.6))
        if h >= 100:     # aviation obstacle marking: alternating red / white bands on the upper third (ICAO Annex 14 style)
            nb = 7
            for k in range(nb):
                z0 = h * (2 / 3) + k * h / 3 / nb
                rr = d * (1 - .38 * (z0 + h / 6 / nb) / h)
                o['parts'].append(part('cyl_plain', dz=z0, sx=rr * 1.012, sy=rr * 1.012, sz=h / 3 / nb, main=srgb('#c0392b') if k % 2 == 0 else WHITE))
        ctx.add(o, c.buffer(d / 2))
        if bid:
            ctx.replaced.append(bid)
    # cooling towers (power plants): tower:type=cooling / man_made=cooling_tower
    for key, g, t in list(ctx.osm.area_features(lambda t: t.get('tower:type') == 'cooling' or t.get('man_made') == 'cooling_tower')) + \
            list(ctx.osm.node_features(lambda t: t.get('tower:type') == 'cooling' or t.get('man_made') == 'cooling_tower')):
        if not g.within(ctx.bounds.buffer(-1)):
            continue
        c = g.centroid if g.geom_type != 'Point' else g
        d = 2 * math.sqrt(g.area / math.pi) if g.geom_type != 'Point' else (num(t.get('diameter'), None) or 60.)
        h = num(t.get('height'), None) or ctx.ndsm.stat(c.buffer(d / 2), 99, 4) or 1.35 * d
        if d < 25 and h < 30:     # mechanical-draught cell blocks are generic buildings
            continue
        o = obj('cooling_tower', 'cooling_tower', key, c.x, c.y, 0., 'ground', d / 2)
        o['parts'].append(part('cooling_tower', dz=-.3, sx=d, sy=d, sz=h + .3, main=pick(CONCRETE, key), w=.6))
        ctx.add(o, c.buffer(d / 2))
        bid = ctx.building_for(key, None if g.geom_type == 'Point' else g)
        if bid:
            ctx.replaced.append(bid)


def roof_height_at(b, x, y):
    """Height (m above the building base) of the roof surface over (x, y) from roof_detail triangles."""
    rd = b.get('roof_detail') or {}
    V, T = rd.get('vertices'), rd.get('triangles')
    if not V or not T:
        return num(b.get('height_m'), None)
    best = None
    for i in range(0, len(T) - 2, 3):
        a, bb, c = V[T[i]], V[T[i + 1]], V[T[i + 2]]
        det = (bb[0] - a[0]) * (c[1] - a[1]) - (bb[1] - a[1]) * (c[0] - a[0])
        if abs(det) < 1e-9:
            continue
        u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / det
        v = ((bb[0] - a[0]) * (y - a[1]) - (bb[1] - a[1]) * (x - a[0])) / det
        if u >= -1e-6 and v >= -1e-6 and u + v <= 1 + 1e-6:
            z = a[2] + u * (bb[2] - a[2]) + v * (c[2] - a[2])
            best = z if best is None else max(best, z)
    return best


def roof_plane_at(b, x, y):
    """(height, unit normal) of the roof triangle over (x, y)."""
    rd = b.get('roof_detail') or {}
    V, T = rd.get('vertices'), rd.get('triangles')
    if not V or not T:
        return None
    for i in range(0, len(T) - 2, 3):
        a, bb, c = (np.array(V[T[i + k]], float) for k in range(3))
        det = (bb[0] - a[0]) * (c[1] - a[1]) - (bb[1] - a[1]) * (c[0] - a[0])
        if abs(det) < 1e-9:
            continue
        u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / det
        v = ((bb[0] - a[0]) * (y - a[1]) - (bb[1] - a[1]) * (x - a[0])) / det
        if u >= -1e-6 and v >= -1e-6 and u + v <= 1 + 1e-6:
            n = np.cross(bb - a, c - a); n = n / max(np.linalg.norm(n), 1e-9)
            if n[2] < 0:
                n = -n
            return float(a[2] + u * (bb[2] - a[2]) + v * (c[2] - a[2])), n
    return None


# --------------------------------------------------------------------------------------------- power


def power(ctx):
    subs = list(ctx.osm.area_features(lambda t: t.get('power') == 'substation'))
    mapped_tr = [(k, g, t) for k, g, t in ctx.osm.node_features(lambda t: t.get('power') == 'transformer')]
    mapped_sw = [(k, g, t) for k, g, t in ctx.osm.node_features(lambda t: t.get('power') in ('switch', 'circuit_breaker', 'busbar', 'insulator'))]
    portals = list(ctx.osm.line_features(lambda t: t.get('power') == 'portal')) + \
        [(k, g, t) for k, g, t in ctx.osm.node_features(lambda t: t.get('power') == 'portal')]
    used_tr = set()
    for key, poly, t in subs:
        if not poly.within(ctx.bounds.buffer(-1)) or (t.get('location') or '').lower() in ('indoor', 'underground', 'roof'):
            continue
        bid = ctx.building_for(key, poly)
        if bid and ctx.blds[bid][0].area > .6 * poly.area:
            continue      # substation housed in a mapped building
        (cx, cy), ang, L, W = obb(poly)
        volt = max([num(v, 0) or 0 for v in str(t.get('voltage') or '0').split(';')] + [0])
        kind = (t.get('substation') or '').lower()
        o = obj('power_equipment', 'substation', key, cx, cy, math.degrees(ang), 'ground_each')
        trs = [(k, g) for k, g, _ in mapped_tr if poly.buffer(1).contains(g)]
        sws = [(k, g) for k, g, _ in mapped_sw if poly.buffer(1).contains(g)]
        pts = [(k, g) for k, g, _ in portals if g.intersects(poly)]
        inner = poly.buffer(-2.5)
        if poly.area < 120 or kind in ('minor_distribution',) or volt and volt < 30000 and poly.area < 600:
            # distribution kiosk / small fenced transformer yard
            u, v = 0., 0.
            o['parts'].append(part('switchgear_kiosk', u, v, -.2, 0., sx=min(1., L / 5), sy=min(1., W / 3), sz=1., main=pick(TRANSFORMER, key), trim=GREY))
            ctx.add(o, poly); continue
        tr_pts = [g for _, g in trs] if trs else []
        if not tr_pts:
            n = int(min(max(round(poly.area / 2500), 1), 6))
            for k in range(n):
                u = -L / 2 + 6 + (L - 12) * (k + .5) / n if L > 14 else 0.
                x, y = from_local(u, -W / 4 if W > 14 else 0., cx, cy, ang)
                if inner.contains(Point(x, y)):
                    tr_pts.append(Point(x, y))
        for g in tr_pts:
            u, v = to_local(g.x, g.y, cx, cy, ang)
            s = 1.25 if volt >= 100000 else 1.0
            o['parts'].append(part('transformer', u, v, -.1, 90. if W > L else 0., sx=s, sy=s, sz=s, main=pick(TRANSFORMER, key), trim=GREY))
        # bays: portal rows across the short axis, HV equipment between (mapped elements first)
        if pts:
            for _, g in pts:
                if g.geom_type == 'Point':
                    u, v = to_local(g.x, g.y, cx, cy, ang)
                    _portal(o, u, v, 0., 12., 14. if volt >= 100000 else 10.)
                else:
                    a, b = g.coords[0], g.coords[-1]
                    ua, va = to_local(*a, cx, cy, ang); ub, vb = to_local(*b, cx, cy, ang)
                    span = math.dist((ua, va), (ub, vb))
                    _portal(o, (ua + ub) / 2, (va + vb) / 2, math.degrees(math.atan2(vb - va, ub - ua)) - 90, span, 14. if volt >= 100000 else 10.)
        elif L >= 20 and W >= 14:
            h = 15. if volt >= 200000 else 12. if volt >= 100000 else 9.
            nb = int(min(max((L - 10) // 14, 1), 8))
            for k in range(nb):
                u = -L / 2 + 8 + k * (L - 16) / max(nb - 1, 1) if nb > 1 else 0.
                if not inner.contains(Point(*from_local(u, 0., cx, cy, ang))):
                    continue
                _portal(o, u, W / 4, 0., min(W / 2 - 3, 16.), h)
                for j, v in enumerate((W / 4 - 4.5, W / 4 + 4.5)):
                    if inner.contains(Point(*from_local(u + 3, v, cx, cy, ang))):
                        o['parts'].append(part('hv_equipment', u + 3, v, 0., 90., main=GREY, trim=GREY))
        for _, g in sws:
            u, v = to_local(g.x, g.y, cx, cy, ang)
            o['parts'].append(part('hv_equipment', u, v, 0., 0., main=GREY, trim=GREY))
        # control building near the gate (nearest road)
        if poly.area > 1500:
            best = None
            for s in (-1, 1):
                for axis in (0, 1):
                    u, v = ((s * (L / 2 - 4), 0.) if axis == 0 else (0., s * (W / 2 - 3)))
                    x, y = from_local(u, v, cx, cy, ang)
                    d = ctx.roads.distance(Point(x, y)) if not ctx.roads.is_empty else 0
                    if inner.contains(Point(x, y)) and (best is None or d < best[0]):
                        best = (d, u, v)
            if best:
                o['parts'].append(part('switchgear_kiosk', best[1], best[2], -.2, 0., sx=1.6, sy=1.4, sz=1.15, main=pick(METAL_WALL, key, 'ctl'), trim=GREY))
        # keep equipment off mapped buildings inside the compound (control rooms, switch halls)
        inside_b = [ctx.blds[i][0].buffer(.8) for i in ctx.buildings_near(poly)]
        if inside_b:
            o['parts'] = [p for p in o['parts'] if not any(b.contains(Point(*from_local(p[1], p[2], cx, cy, ang))) for b in inside_b)]
        if o['parts']:
            ctx.add(o, poly)
    # stand-alone transformers outside substations (pad-mounted / plant)
    for key, g, t in mapped_tr:
        if any(poly.buffer(1).contains(g) for _, poly, _ in subs) or not g.within(ctx.bounds.buffer(-2)):
            continue
        if any(ctx.blds[i][0].contains(g) for i in ctx.buildings_near(g)) or (t.get('location') or '') in ('indoor', 'pole', 'underground'):
            continue
        o = obj('power_equipment', 'transformer', key, g.x, g.y, unit(key) * 360, 'ground', 2.)
        o['parts'].append(part('switchgear_kiosk', sx=.45, sy=.6, sz=.55, main=pick(TRANSFORMER, key), trim=GREY))
        ctx.add(o, g.buffer(1.5))


def _portal(o, u, v, yaw, span, h):
    """Substation portal (two lattice columns + beam) centred at (u, v), beam along local Y rotated by yaw."""
    a = math.radians(yaw)
    for s in (-1, 1):
        x, y = u - s * span / 2 * math.sin(a), v + s * span / 2 * math.cos(a)
        o['parts'].append(part('lattice_column', x, y, 0., yaw, sz=h / 10, main=GREY))
    o['parts'].append(part('lattice_beam', u, v, h - .4, yaw + 90., sx=span / 10, main=GREY))


def solar(ctx):
    pred = lambda t: (t.get('generator:source') == 'solar' or t.get('plant:source') == 'solar' or
                      (t.get('power') == 'generator' and t.get('generator:method') == 'photovoltaic'))
    areas = list(ctx.osm.area_features(pred))
    gens = [poly for key, poly, t in areas if t.get('power') != 'plant']
    for key, poly, t in areas:
        if not poly.intersects(ctx.bounds):
            continue
        if t.get('power') == 'plant' and any(g.intersects(poly) for g in gens):
            continue      # the plant outline contains mapped generator areas: those carry the panels
        poly = poly.intersection(ctx.bounds.buffer(-2))
        if poly.is_empty or poly.area < 4:
            continue
        roof = (t.get('location') or t.get('generator:place') or '').lower() in ('roof', 'rooftop')
        host = None
        for i in ctx.buildings_near(poly):
            if ctx.blds[i][0].intersection(poly).area > .5 * poly.area:
                host = i
        if roof or host:
            if host:
                rooftop_array(ctx, key, ctx.blds[host][1], ctx.blds[host][0].intersection(poly.buffer(0)))
            continue
        solar_farm(ctx, key, poly, t)
    for key, g, t in list(ctx.osm.node_features(pred)):
        if not g.within(ctx.bounds.buffer(-2)):
            continue
        host = next((i for i in ctx.buildings_near(g) if ctx.blds[i][0].contains(g)), None)
        if not host:
            continue
        kw = num((t.get('generator:output:electricity') or '').lower().replace('kw', '').replace('kwp', ''), None)
        area = min(max((kw or 5.) * 6., 12.), .6 * ctx.blds[host][0].area)
        rooftop_array(ctx, key, ctx.blds[host][1], ctx.blds[host][0].intersection(g.buffer(math.sqrt(area / math.pi) * 1.2)))


def solar_farm(ctx, key, poly, t):
    """Ground-mounted rows. Row axis + spacing from imagery texture when resolved; else equator-facing fixed tilt."""
    lat = ctx.lat
    tilt = float(min(max(abs(lat) * .76 + 3.1, 10.), 35.))
    o_img = ctx.img.orientation(poly, 3., 16.) if poly.area > 400 else None
    tracker = False
    if o_img:
        ang = o_img['stripe']
        # rows running ~north-south are single-axis trackers (panels face east / west)
        tracker = abs(math.cos(ang)) < .5
        pitch = o_img.get('period')
        src = 'imagery'
    else:
        ang, pitch, src = 0., None, 'equator_facing_default'
    depth = 2.2 if tracker else 4.0
    if not pitch or not (depth * 1.25 <= pitch <= depth * 4):
        pitch = depth * (2.4 if not tracker else 2.6)
    if tracker:
        tilt = 15. * (1 if unit(key, 'track') < .5 else -1)
    if not tracker and math.cos(ang) < 0:
        ang += math.pi                       # local +Y points north: lifting it faces the panels south (northern hemisphere)
    face = 1. if lat >= 0 else -1.          # +Y local lifted = faces -Y (equator in the northern hemisphere)
    # local frame: X along rows; the equator side is -Y for ang = 0
    (cx, cy) = poly.centroid.x, poly.centroid.y
    inner = poly.buffer(-1.5)
    if inner.is_empty:
        return
    obstacles = unary_union([ctx.blds[i][0].buffer(2) for i in ctx.buildings_near(poly)] + ([ctx.roads] if not ctx.roads.is_empty else []))
    inner = inner.difference(obstacles)
    minx, miny, maxx, maxy = affinity.rotate(poly, -ang, origin=(cx, cy), use_radians=True).bounds
    n_rows = 0; parts = 0
    k0 = int(math.floor((miny - cy) / pitch)); k1 = int(math.ceil((maxy - cy) / pitch))
    for k in range(k0, k1 + 1):
        v = k * pitch
        if n_rows > 2500:
            break
        lines = []
        for dv in (-depth / 2, depth / 2):
            a = from_local(minx - cx - 5, v + dv, cx, cy, ang); b = from_local(maxx - cx + 5, v + dv, cx, cy, ang)
            lines.append(LineString([a, b]).intersection(inner))
        if lines[0].is_empty or lines[1].is_empty:
            continue
        segs = []
        ga = [lines[0]] if lines[0].geom_type == 'LineString' else list(getattr(lines[0], 'geoms', []))
        gb = [lines[1]] if lines[1].geom_type == 'LineString' else list(getattr(lines[1], 'geoms', []))
        for s1 in ga:
            for s2 in gb:
                u1 = sorted(to_local(*p, cx, cy, ang)[0] for p in s1.coords); u2 = sorted(to_local(*p, cx, cy, ang)[0] for p in s2.coords)
                lo, hi = max(u1[0], u2[0]), min(u1[-1], u2[-1])
                if hi - lo >= 4:
                    segs.append((lo, hi))
        if not segs:
            continue
        x0, y0 = from_local(0., v, cx, cy, ang)
        o = obj('solar_panel', 'solar_row', key, x0, y0, math.degrees(ang), 'ground_each', ident=f'solar_row/{key}/{k}')
        for lo, hi in segs:
            # tables of <= 40 m with 1 m gaps
            n = max(1, int(math.ceil((hi - lo) / 40.)))
            tl = (hi - lo - (n - 1) * 1.) / n
            for j in range(n):
                u = lo + j * (tl + 1.) + tl / 2
                zc = .7 + depth / 2 * math.sin(math.radians(abs(tilt)))
                o['parts'].append(part('solar_panel', u, 0., zc, 0., 0., tilt * face if not tracker else tilt, sx=tl, sy=depth, sz=1.,
                                       main=(.018, .026, .05)))
                for p in np.arange(-tl / 2 + 1, tl / 2, 6.):
                    o['parts'].append(part('solar_post', u + p, 0., -.4, sz=zc + .35, main=GREY))
                parts += 1
        if o['parts']:
            ctx.add(o); n_rows += 1
    ctx.notes.append(dict(feature='solar_farm', osm=key, rows=n_rows, tables=parts, orientation_source=src, tracker=tracker,
                          pitch_m=round(pitch, 2), tilt_deg=round(tilt, 1)))


def rooftop_array(ctx, key, b, area_poly):
    """Panels on a mapped roof area: tilted rows on flat roofs, flush on pitched roof planes."""
    if area_poly.is_empty or area_poly.area < 4:
        return
    if area_poly.geom_type != 'Polygon':
        area_poly = max(area_poly.geoms, key=lambda g: g.area)
    fp = ctx.blds[b['id']][0]
    inner = area_poly.intersection(fp.buffer(-.8))
    if inner.is_empty:
        return
    shape = (b.get('roof_detail') or {}).get('shape', 'flat')
    canopy = (b.get('tags') or {}).get('building') in ('roof', 'carport', 'canopy')
    c = inner.centroid
    o = obj('solar_panel', 'solar_roof', key, c.x, c.y, 0., 'building', bld=b['id'], ident=f'solar_roof/{key}/{b["id"]}')
    if shape == 'flat':
        (ox, oy), ang, L, W = obb(fp)
        # rows parallel to the roof edge nearest east-west
        if abs(math.sin(ang)) > .7:
            ang += math.pi / 2
        tilt = 10.; depth = 2.0; pitch = 3.2; face = 1. if ctx.lat >= 0 else -1.
        if canopy:      # solar carport / canopy: the panels form the canopy surface (near-flat, closely spaced)
            tilt, depth, pitch = 5., 3.4, 3.45
            inner = area_poly.intersection(fp.buffer(-.1))
            if inner.is_empty:
                return
        minx, miny, maxx, maxy = affinity.rotate(inner, -ang, origin=(c.x, c.y), use_radians=True).bounds
        for k in range(int((miny - c.y) // pitch), int((maxy - c.y) // pitch) + 1):
            v = k * pitch
            a = from_local(minx - c.x - 1, v, c.x, c.y, ang); bb = from_local(maxx - c.x + 1, v, c.x, c.y, ang)
            seg = LineString([a, bb]).intersection(inner.buffer(-depth / 2))
            for s in ([seg] if seg.geom_type == 'LineString' else list(getattr(seg, 'geoms', []))):
                if s.length < 2:
                    continue
                m = s.interpolate(.5, normalized=True)
                z = roof_height_at(b, m.x, m.y)
                if z is None:
                    continue
                u, vv = to_local(m.x, m.y, c.x, c.y, 0.)
                o['parts'].append(part('solar_panel', u, vv, z + (.12 if canopy else .45), math.degrees(ang), 0., tilt * face, sx=s.length, sy=depth,
                                       main=(.018, .026, .05)))
    else:
        # flush panels on the roof plane under each 1.7 x 1.0 module grid cell
        (ox, oy), ang, L, W = obb(inner)
        for i in range(-12, 13):
            for j in range(-12, 13):
                x, y = from_local(i * 1.05, j * 1.75, c.x, c.y, ang)
                cell = rect(x, y, ang, 1.0, 1.7)
                if not inner.buffer(-.1).contains(cell):
                    continue
                pl = roof_plane_at(b, x, y)
                if pl is None:
                    continue
                z, n = pl
                slope = math.degrees(math.acos(min(1., n[2])))
                down = math.atan2(n[1], n[0])           # downslope azimuth
                yaw = math.degrees(down) + 90            # panel X along the contour, +Y up-slope
                u, vv = to_local(x, y, c.x, c.y, 0.)
                o['parts'].append(part('solar_panel', u, vv, z + .12, yaw, 0., slope, sx=1.0, sy=1.7, main=(.018, .026, .05)))
                if len(o['parts']) > 400:
                    break
    if o['parts']:
        ctx.add(o)


# --------------------------------------------------------------------------------------------- fuel / charging


def nearest_road_dir(ctx, p, maxd=60.):
    best = None
    for r in ctx.scene.get('roads') or []:
        try:
            ln = LineString([q[:2] for q in r['points']])
        except (KeyError, ValueError):
            continue
        d = ln.distance(p)
        if d < maxd and (best is None or d < best[0]):
            s = ln.project(p); a = ln.interpolate(max(0, s - 2)); b = ln.interpolate(min(ln.length, s + 2))
            best = (d, math.atan2(b.y - a.y, b.x - a.x), ln.interpolate(s), r)
    return best


def fuel(ctx):
    roofs = {bid: (p, b) for bid, (p, b) in ctx.blds.items() if (b.get('tags') or {}).get('building') in ('roof', 'canopy')}
    feats = list(ctx.osm.area_features(lambda t: t.get('amenity') == 'fuel')) + list(ctx.osm.node_features(lambda t: t.get('amenity') == 'fuel'))
    done = []
    for key, g, t in feats:
        if not g.within(ctx.bounds.buffer(-5)) or any(g.distance(d) < 15 for d in done):
            continue
        done.append(g)
        brand = t.get('brand') or t.get('operator') or t.get('name') or key
        fascia = pick(CANOPY, 'brand', brand.lower())
        zone = g.buffer(45) if g.geom_type == 'Point' else g.buffer(5)
        canopy = None
        for bid, (p, b) in roofs.items():
            if p.intersects(zone) and (canopy is None or p.area > canopy[0].area):
                canopy = (p, b, bid)
        if canopy:
            p, b, bid = canopy
            (cx, cy), ang, L, W = obb(p)
            h = float(b.get('height_m') or 5.)
            synth = False
        else:
            c = g.centroid if g.geom_type != 'Point' else g
            nr = nearest_road_dir(ctx, c, 80.)
            ang = nr[1] if nr else 0.
            L, W, h = 24., 12., 5.4
            cx, cy = c.x, c.y
            if nr:     # set the canopy back ~14 m from the road centreline, on the station side
                n = (-math.sin(ang), math.cos(ang)); q = nr[2]
                side = 1 if (c.x - q.x) * n[0] + (c.y - q.y) * n[1] >= 0 else -1
                cx, cy = q.x + side * n[0] * (14 + W / 2), q.y + side * n[1] * (14 + W / 2)
            p = rect(cx, cy, ang, L, W)
            if not ctx.free(p.buffer(-.5)):
                ctx.stats['fuel_canopy_no_space'] += 1
                p = None
            synth = True
        if p is None:
            continue
        o = obj('fuel_station', 'fuel', key, cx, cy, math.degrees(ang), 'ground', min(L, W) / 2)
        if synth:
            o['parts'].append(part('box', 0, 0, h - .25, sx=L, sy=W, sz=.25, main=WHITE, trim=fascia))
            o['parts'].append(part('box', 0, 0, h - .95, sx=L + .2, sy=W + .2, sz=.9, main=fascia, trim=WHITE))
            # columns: one per island end
        n_isl = int(min(max(round(L / 7.5), 1), 5))
        for k in range(n_isl):
            u = -L / 2 + L * (k + .5) / n_isl
            o['parts'].append(part('box_concrete', u, 0., -.2, 0., sx=1.3, sy=6.5 if W >= 9 else W * .6, sz=.38, main=pick(CONCRETE, key)))
            for v in ((-1.6, 1.6) if W >= 9 else (0.,)):
                o['parts'].append(part('fuel_dispenser', u, v, .18, 90., main=WHITE, trim=fascia))
            if synth:
                o['parts'].append(part('box_steel', u, 3.0 if W >= 9 else 0., -.1, sx=.4, sy=.4, sz=h - .9 + .1, main=GREY))
            for v in (-W / 3, 0., W / 3):
                o['parts'].append(part('canopy_lamp', u, v, h - .95, sx=1.2, sy=.6, sz=1.))
        # price pylon near the road
        nr = nearest_road_dir(ctx, Point(cx, cy), 60.)
        if nr:
            q = nr[2]; d = nr[0]
            if d > 6:
                ux, uy = (q.x - cx) / d, (q.y - cy) / d
                px, py = q.x - ux * (float(nr[3].get('width_m') or 7) / 2 + 3), q.y - uy * (float(nr[3].get('width_m') or 7) / 2 + 3)
                if ctx.free(Point(px, py).buffer(1.2)):
                    u, v = to_local(px, py, cx, cy, ang)
                    o['parts'].append(part('price_sign', u, v, -.3, math.degrees(nr[1] - ang) + 90, main=GREY, trim=fascia))
        ctx.add(o, p)
    for key, g, t in ctx.osm.node_features(lambda t: t.get('amenity') == 'charging_station'):
        if not g.within(ctx.bounds.buffer(-3)) or any(ctx.blds[i][0].contains(g) for i in ctx.buildings_near(g)):
            continue
        n = int(min(max(num(t.get('capacity'), 2) or 2, 1), 8))
        nr = nearest_road_dir(ctx, g, 40.)
        ang = nr[1] if nr else 0.
        o = obj('fuel_station', 'charging_station', key, g.x, g.y, math.degrees(ang), 'ground', 1.5)
        for k in range(int(math.ceil(n / 2))):
            o['parts'].append(part('ev_charger', (k - (math.ceil(n / 2) - 1) / 2) * 2.7, 0., 0., 90., main=WHITE, trim=pick(CANOPY, 'ev', key)))
        fp = rect(g.x, g.y, ang, 2.7 * math.ceil(n / 2), .6)
        if ctx.free(fp, roads=False):
            ctx.add(o, fp)


# --------------------------------------------------------------------------------------------- parking

STALL_W, STALL_D, AISLE = 2.6, 5.0, 6.5


def parking(ctx):
    lots = list(ctx.osm.area_features(lambda t: t.get('amenity') == 'parking'))
    aisles = [(k, g) for k, g, t in ctx.osm.line_features(lambda t: t.get('highway') == 'service' and t.get('service') == 'parking_aisle')]
    for key, poly, t in lots:
        kind = (t.get('parking') or 'surface').lower()
        surf = (t.get('surface') or t.get('parking:surface') or '').lower()
        if kind not in ('surface', '') or surf in ('grass', 'gravel', 'unpaved', 'dirt', 'ground', 'grass_paver', 'sand', 'earth', 'pebblestone'):
            continue
        if (t.get('location') or '') in ('underground', 'roof', 'rooftop', 'indoor') or 'building' in t:
            continue
        poly = poly.intersection(ctx.bounds.buffer(-3))
        if poly.is_empty or poly.area < 120:
            continue
        if poly.geom_type == 'MultiPolygon':
            poly = max(poly.geoms, key=lambda g: g.area)
        if ctx.img.ok and ctx.img.px <= 3:
            c = ctx.img.median(poly, lit=False)
            if c and c[1] > 1.1 * c[0] and c[1] > 1.06 * c[2]:
                ctx.stats['parking_skipped_vegetated'] += 1
                continue
        blocked = unary_union([ctx.blds[i][0].buffer(.6) for i in ctx.buildings_near(poly)]) if ctx.buildings_near(poly) else Polygon()
        usable = poly.buffer(-.4).difference(blocked)
        roads_out = ctx.roads.difference(poly.buffer(-.2)) if not ctx.roads.is_empty else Polygon()
        mine = [(k, g.intersection(poly.buffer(1))) for k, g in aisles if g.intersects(poly)]
        mine = [(k, g) for k, g in mine if not g.is_empty and g.length > 8]
        lines = []
        if mine:
            for k, g in mine:
                for s in ([g] if g.geom_type == 'LineString' else list(getattr(g, 'geoms', []))):
                    if s.geom_type == 'LineString' and s.length > 8:
                        lines.append(s)
            src = 'osm_parking_aisles'
        else:
            (cx, cy), ang, L, W = obb(poly)
            if W < STALL_D + AISLE:
                # a single row along the long side facing the nearest road / access
                lines.append(LineString([from_local(-L / 2, -W / 2 + STALL_D + AISLE / 2, cx, cy, ang), from_local(L / 2, -W / 2 + STALL_D + AISLE / 2, cx, cy, ang)]))
            else:
                module = 2 * STALL_D + AISLE
                n = max(1, int(W // module))
                off = (W - n * module) / 2
                for k in range(n):
                    v = -W / 2 + off + k * module + module / 2
                    lines.append(LineString([from_local(-L / 2, v, cx, cy, ang), from_local(L / 2, v, cx, cy, ang)]))
            src = 'inferred_modules'
        o = obj('road_marking', 'parking_lot', key, poly.centroid.x, poly.centroid.y, 0., 'ground_each')
        lights = obj('street_light', 'parking_lot_lights', key, poly.centroid.x, poly.centroid.y, 0., 'ground_each', ident=f'parking_lot_lights/{key}')
        stalls = []
        placed = []
        colour = YELLOW if unit('paint', ctx.scene.get('name', ''), key) < (.4 if _yellow_region(ctx) else .08) else WHITE
        for li, ln in enumerate(lines):
            ln = ln.simplify(.5)
            coords = list(ln.coords)
            for a, b in zip(coords, coords[1:]):
                seg = LineString([a, b]); L = seg.length
                if L < STALL_W * 2:
                    continue
                ang = math.atan2(b[1] - a[1], b[0] - a[0])
                tx, ty = math.cos(ang), math.sin(ang); nx, ny = -ty, tx
                for side in (-1, 1):
                    s = 1.0
                    run = []
                    while s + STALL_W <= L - 1.0:
                        mx, my = a[0] + tx * (s + STALL_W / 2), a[1] + ty * (s + STALL_W / 2)
                        sx, sy = mx + side * nx * (AISLE / 2 + STALL_D / 2), my + side * ny * (AISLE / 2 + STALL_D / 2)
                        st = rect(sx, sy, ang, STALL_W, STALL_D)
                        if usable.contains(st) and not st.intersects(roads_out) and \
                                not any(st.intersects(p2) for p2 in placed[-60:]) and not ctx.img.vegetated(sx, sy, 1.2):
                            run.append((s, sx, sy, st))
                        s += STALL_W
                    for j, (s0, sx, sy, st) in enumerate(run):
                        placed.append(st.buffer(-.05))
                        stalls.append(dict(xy=[r3(sx), r3(sy)], heading=r3(math.degrees(ang + side * math.pi / 2)), w=STALL_W, d=STALL_D))
                        u, v = sx - o['xy'][0], sy - o['xy'][1]
                        # both side lines of the stall (shared lines drawn once: the left line of each stall + the
                        # right line of the last stall in a run)
                        for edge in ((-1,) if j < len(run) - 1 and abs(run[j + 1][0] - s0 - STALL_W) < 1e-6 else (-1, 1)):
                            lx, ly = u + tx * edge * STALL_W / 2, v + ty * edge * STALL_W / 2
                            o['parts'].append(part('marking', lx, ly, .012, math.degrees(ang + math.pi / 2), sx=STALL_D, sy=.11, sz=1., main=colour, w=.4))
                    if len(run) >= 6 and side == 1 and li % 2 == 0:
                        # lot lights on the back line of every other row, every ~35 m
                        for j in range(0, len(run), 13):
                            s0, sx, sy, st = run[j]
                            lx, ly = sx + side * nx * (STALL_D / 2 + .3), sy + side * ny * (STALL_D / 2 + .3)
                            if usable.buffer(.3).contains(Point(lx, ly)):
                                lights['parts'].append(part('lot_light', lx - lights['xy'][0], ly - lights['xy'][1], 0., math.degrees(ang - math.pi / 2), main=GREY))
        if o['parts']:
            if len(o['parts']) > 6000:
                o['parts'] = o['parts'][:6000]
            ctx.add(o)
            ctx.slots.append(dict(osm=key, source=src, stalls=stalls))
            nv = parked_vehicles(ctx, key, stalls)
            ctx.notes.append(dict(feature='parking', osm=key, stalls=len(stalls), parked=nv, aisle_source=src, paint='yellow' if colour == YELLOW else 'white'))
        if lights['parts']:
            ctx.add(lights)


PAINTS = [((.78, .79, .78), 35), ((.012, .013, .015), 19), ((.16, .17, .18), 19), ((.50, .51, .52), 8), ((.025, .07, .24), 8),
          ((.38, .018, .014), 7), ((.42, .33, .21), 2), ((.03, .11, .05), 1), ((.66, .42, .02), 1)]   # = TruthGroundVehicles GroundPaintsV2
PARK_BODIES = ('sedan', 'hatchback', 'suv', 'pickup')     # label class car (wheels attach to the nearest car)


def _weighted(items, u):
    tot = sum(w for _, w in items); u *= tot
    for it, w in items:
        u -= w
        if u <= 0:
            return it
    return items[-1][0]


def vehicle_pool(ctx):
    """Regional parked-car pool from the scene's lane traffic catalogue (traffic v2 mix priors, tools/vehicle_mix_v2.py):
    body types that fit a 2.6 x 5.0 m stall, models with their wheel rigs."""
    if hasattr(ctx, '_pool'):
        return ctx._pool
    ctx._pool = None
    try:
        import vehicle_mix_v2 as vm
        lt = ctx.scene.get('lane_traffic_v1') or {}
        cat = ROOT / (lt.get('ground_catalog') or 'data/assets/vehicles/ground_catalog_v2.json')
        side = ((ctx.scene.get('lanes_v1') or {}).get('driving_side') or (lt.get('vehicle_mix') or {}).get('driving_side') or 'right')
        mix = vm.mix(ctx.lat, float(ctx.scene['origin']['longitude']), side, 2.3, path=cat)
        rows = json.loads(cat.read_text(encoding='utf-8'))['models']
        light = lambda m: rows[m['id']].get('rig') == 'vehicles_v2'      # separated-wheel low-poly rigs (instanced by the thousand)
        bodies = {b: [m for m in ms if m['length'] <= 5.4 and m['id'] in rows and light(m)] for b, ms in mix['by_body'].items() if b in PARK_BODIES}
        bodies = {b: ms for b, ms in bodies.items() if ms}
        if bodies:
            share = [(b, mix['body_share'].get(b, .01)) for b in sorted(bodies)]
            ctx._pool = dict(share=share, bodies=bodies, rows={m['id']: rows[m['id']] for ms in bodies.values() for m in ms},
                             catalog=cat.relative_to(ROOT).as_posix(), catalog_sha256=hashlib.sha256(cat.read_bytes()).hexdigest(),
                             region=mix['region'])
    except Exception as error:  # parked cars are optional dressing
        ctx.notes.append(dict(feature='parked_vehicles', error=f'{type(error).__name__}: {str(error)[:160]}'))
    return ctx._pool


def parked_vehicles(ctx, key, stalls, occupancy=None):
    pool = vehicle_pool(ctx)
    if not pool or not stalls:
        return 0
    occ = occupancy if occupancy is not None else .35 + .5 * unit(key, 'occupancy')
    n = 0
    for i, st in enumerate(stalls):
        if unit(key, i, 'occ') > occ:
            continue
        body = _weighted(pool['share'], unit(key, i, 'body'))
        m = _weighted([(x, x['weight']) for x in pool['bodies'][body]], unit(key, i, 'model'))
        row = pool['rows'][m['id']]
        paint = _weighted(PAINTS, unit(key, i, 'paint'))
        back_in = unit(key, i, 'reverse') < .2
        h = math.radians(st['heading'])
        shift = (st['d'] - m['length']) / 2 - .35          # nose (or tail) ~0.35 m short of the stall end
        x = st['xy'][0] + math.cos(h) * shift + (unit(key, i, 'jx') - .5) * .3 * -math.sin(h)
        y = st['xy'][1] + math.sin(h) * shift + (unit(key, i, 'jx') - .5) * .3 * math.cos(h)
        yaw = math.degrees(h) + (180. if back_in else 0.) + (unit(key, i, 'jyaw') - .5) * 4
        o = obj('car' if m['class'] == 'car' else 'van', 'parked_vehicle', key, x, y, yaw, 'ground', 0., ident=f'parked/{key}/{i}')
        o['model'] = m['id']
        o['parts'].append(part('veh:' + m['id'], main=paint, trim=paint, w=.2))
        for k, w in enumerate(row.get('wheels') or []):
            c = w['centre_m']
            o['parts'].append(part(f'vehw:{m["id"]}:{k}', c[0], -c[1], c[2], sy=-1. if w.get('mirror') else 1., main=paint, w=.2))
        ctx.add(o); n += 1
    return n


def _yellow_region(ctx):
    """Parking bay lines are commonly yellow in North America; white elsewhere (generic regional prior)."""
    lat, lon = ctx.lat, float(ctx.scene['origin']['longitude'])
    return 15 < lat < 72 and -170 < lon < -50


# --------------------------------------------------------------------------------------------- pipelines / conveyors


def pipelines(ctx):
    ind = ctx.landuse_union(('industrial', 'port', 'works', 'quarry', 'landfill'))
    for key, ln, t in ctx.osm.line_features(lambda t: t.get('man_made') == 'pipeline'):
        loc = (t.get('location') or '').lower()
        layer = num(t.get('layer'), 0) or 0
        if loc in ('underground', 'underwater') or layer < 0:
            continue
        above = loc in ('overground', 'overhead', 'above_ground', 'aboveground', 'outdoor', 'surface') or (ind and ind.intersects(ln) and not loc)
        if not above:
            ctx.stats['pipeline_assumed_underground'] += 1
            continue
        ln = ln.intersection(ctx.bounds.buffer(-2))
        for s in ([ln] if ln.geom_type == 'LineString' else list(getattr(ln, 'geoms', []))):
            if s.length < 4:
                continue
            d = (num(t.get('diameter'), None) or 500) / 1000. if (num(t.get('diameter'), 0) or 0) > 20 else (num(t.get('diameter'), None) or .5)
            d = float(min(max(d, .1), 2.5))
            col = pick([GREY, srgb('#b9b39a'), srgb('#d6d1c4'), srgb('#7e8a72')], key)
            _linear(ctx, key, s, 'pipeline', 'pipe', d, .9 + d / 2, col, support='pipe_support', every=8.)
    for key, ln, t in ctx.osm.line_features(lambda t: t.get('man_made') == 'goods_conveyor'):
        if (t.get('location') or '') == 'underground':
            continue
        ln = ln.intersection(ctx.bounds.buffer(-2))
        elev = 8. if (num(t.get('layer'), 0) or 0) >= 1 or t.get('bridge') == 'yes' else 1.0
        for s in ([ln] if ln.geom_type == 'LineString' else list(getattr(ln, 'geoms', []))):
            if s.length >= 4:
                _linear(ctx, key, s, 'pipeline', 'conveyor', 2.2, elev, pick(METAL_WALL, key), support='lattice_column' if elev > 2 else None, every=18.)


def _linear(ctx, key, s, cls, mesh, d, elev, col, support=None, every=8.):
    coords = list(s.coords)
    o = obj(cls, mesh + '_line', key, coords[0][0], coords[0][1], 0., 'ground', 0., ident=f'{mesh}/{key}/{coords[0][0]:.1f}')
    z0 = ctx.dem(coords[0][0], coords[0][1])
    acc = 0.
    for a, b in zip(coords, coords[1:]):
        L = math.dist(a, b)
        if L < .2:
            continue
        n = max(1, int(math.ceil(L / 12.)))
        for k in range(n):
            pa = (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
            pb = (a[0] + (b[0] - a[0]) * (k + 1) / n, a[1] + (b[1] - a[1]) * (k + 1) / n)
            za, zb = ctx.dem(*pa) - z0, ctx.dem(*pb) - z0
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            seg = L / n; yaw = math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0]))
            pitch = math.degrees(math.atan2(zb - za, seg))
            if mesh == 'pipe':
                o['parts'].append(part('pipe', mx - coords[0][0], my - coords[0][1], (za + zb) / 2 + elev, yaw, pitch, 0., sx=seg + .05, sy=d, sz=d, main=col))
            else:
                o['parts'].append(part('conveyor', mx - coords[0][0], my - coords[0][1], (za + zb) / 2 + elev - (1.1 if elev > 2 else .4), yaw, pitch, 0.,
                                       sx=seg + .05, sy=1., sz=1. if elev > 2 else .5, main=col))
            acc += seg
            if support and acc >= every:
                acc = 0.
                h = (za + zb) / 2 + elev - d / 2 - (.9 if support == 'pipe_support' else 1.1)
                if support == 'pipe_support':
                    o['parts'].append(part('pipe_support', mx - coords[0][0], my - coords[0][1], (za + zb) / 2 - .2, yaw + 90, sz=max(.3, elev - d / 2 + .2) / .9 * .9 / 1.0, main=GREY))
                else:
                    o['parts'].append(part('lattice_column', mx - coords[0][0], my - coords[0][1], (za + zb) / 2 - .2, yaw, sz=max(.2, h + .2) / 10, main=GREY))
    if o['parts']:
        o['sup'] = 'ground'
        o['r'] = 0.
        ctx.add(o)


# --------------------------------------------------------------------------------------------- cranes / ports


QUAY = ('portal_crane', 'container_crane', 'sts', 'ship_to_shore', 'level_luffing_crane', 'harbour_crane')


def _rails(ctx):
    if not hasattr(ctx, '_rails'):
        ctx._rails = [g for _, g, t in ctx.osm.line_features(lambda t: t.get('man_made') == 'crane_rail' or t.get('railway') == 'crane')]
    return ctx._rails


def _rail_dir(ctx, p, maxd=40.):
    best = None
    for g in _rails(ctx):
        d = g.distance(p)
        if d < maxd and (best is None or d < best[0]):
            s = g.project(p); a = g.interpolate(max(0, s - 3)); b = g.interpolate(min(g.length, s + 3))
            best = (d, math.atan2(b.y - a.y, b.x - a.x))
    return best[1] if best else None


def cranes(ctx):
    feats = list(ctx.osm.node_features(lambda t: t.get('man_made') == 'crane')) + list(ctx.osm.line_features(lambda t: t.get('man_made') == 'crane'))
    for key, g, t in feats:
        if not g.intersects(ctx.bounds.buffer(-5)):
            continue
        ct = (t.get('crane:type') or '').lower()
        cat = (t.get('seamark:crane:category') or '').lower()
        h = num(t.get('height'), None)
        col = pick(CRANE, ctx.scene.get('name', ''), ct, t.get('operator', ''), t.get('crane:mobile', ''))   # one fleet colour per operator / type
        if g.geom_type == 'Point':
            quay = ct in QUAY or cat == 'container' or (ct == 'gantry_crane' and t.get('seamark:type') == 'crane')
            if not quay and ct not in ('gantry_crane',):
                if any(ctx.blds[i][0].contains(g) for i in ctx.buildings_near(g)) and ct != 'tower_crane':
                    continue
                if h is None:
                    m = ctx.ndsm.stat(g.buffer(2.), 99, 2)
                    h = m if m and m > 15 else None
                h = float(min(max(h or 40., 12.), 90.))
                o = obj('crane', 'tower_crane', key, g.x, g.y, 0., 'ground', 2.)
                o['parts'].append(part('box_concrete', dz=-.8, sx=6, sy=6, sz=1.2, main=pick(CONCRETE, key)))
                o['parts'].append(part('tower_crane_mast', dz=.3, sz=(h - .3) / 10, main=col))
                o['parts'].append(part('tower_crane_top', dz=h, yaw=unit(key, 'slew') * 360, main=col, trim=WHITE))
                ctx.add(o, g.buffer(3))
                continue
            ang = _rail_dir(ctx, g)
            if ang is None:
                nr = nearest_road_dir(ctx, g, 200.)
                ang = nr[1] if nr else 0.
            places = [(g.x, g.y, ang, 'sts' if quay else 'gantry', None)]
        else:
            closed = g.is_ring or (len(g.coords) > 3 and g.coords[0] == g.coords[-1])
            if closed:
                (cx, cy), a0, L, W = obb(Polygon(g.coords))
            else:
                cx, cy = g.interpolate(.5, normalized=True).coords[0]
                a0 = math.atan2(g.coords[-1][1] - g.coords[0][1], g.coords[-1][0] - g.coords[0][0])
                L, W = g.length, 0.
            places = []
            axis = LineString([from_local(-L / 2, 0, cx, cy, a0), from_local(L / 2, 0, cx, cy, a0)]) if closed else None
            water = _water(ctx)
            near_water = closed and water is not None and axis.distance(water) < 130
            if closed and (ct in QUAY or (L >= 300 and near_water)) and L > 4 * W:
                # quay crane operating area along a berth: STS cranes every ~75 m along it, boom over the water
                places = [(*axis.interpolate(s0).coords[0], a0, 'sts', None) for s0 in np.arange(40., L - 30., 75.)]
            elif closed and L >= 600 and L > 8 * W:
                # long rail-crane track away from the water (rail / barge transfer): gantries every ~120 m
                places = [(*axis.interpolate(s0).coords[0], a0, 'gantry', max(W, 20.)) for s0 in np.arange(60., L - 40., 120.)]
            elif closed and L > 100 and L > 3 * W and (t.get('crane:mobile') == 'rail' or ct == 'gantry_crane'):
                # outline of a stacking-crane runway (block): containers under it, two gantries spanning its width
                places = [(*axis.interpolate(f, normalized=True).coords[0], a0, 'gantry', W) for f in (.25, .7)]
                runway_block(ctx, key, axis, W)
            elif not closed and (t.get('crane:mobile') == 'rail' or L > 80):
                # crane runway (rail-mounted stacking crane): the mapped line is the travel track, not the span. A stack
                # block of containers lies under it; two cranes per block. Span from crane:span / width, else 40 m.
                span = num(t.get('crane:span'), None) or num(t.get('width'), None) or 40.
                if ct in QUAY:
                    places = [(*g.interpolate(s0).coords[0], a0, 'sts', None) for s0 in np.arange(40., L - 30., 75.)]
                else:
                    places = [(*g.interpolate(f, normalized=True).coords[0], a0, 'gantry', span) for f in (.3, .7)]
                    runway_block(ctx, key, g, span)
            elif closed:
                places = [(cx, cy, a0 + math.pi / 2 if L >= W else a0, 'gantry', max(L, W))]
            else:
                places = [(cx, cy, a0 + math.pi / 2, 'gantry', L)]
            places = [p for p in places if ctx.inner_bounds.contains(Point(p[0], p[1]))]
        for i, (x, y, ang, kind, span) in enumerate(places):
            if kind == 'sts':
                fp = rect(x, y, ang, 20, 34)
                if any(fp.intersects(q) for q in ctx.taken[-400:]):
                    continue      # the same berth mapped twice (crane area + rail area)
                side = _water_side(ctx, x, y, ang)
                yaw = math.degrees(ang) + (0. if side < 0 else 180.)
                o = obj('crane', 'sts_crane', key, x, y, yaw, 'ground', 16., ident=f'crane/{key}/{i}')
                sc = float(min(max((h or 75.) / 75., .6), 1.4))
                o['parts'].append(part('crane_sts', sx=sc, sy=sc, sz=sc, main=col, trim=WHITE))
                ctx.add(o, fp)
            else:
                # rail-mounted / rubber-tyred gantry over a stack: crane_rtg mesh (span 23.5 m) scaled to the mapped span
                sp = float(min(max(span or 23.5, 12.), 60.))
                sh = float(min(max((h or (18. + .25 * sp)) / 26., .7), 1.6))
                o = obj('crane', 'gantry_crane', key, x, y, math.degrees(ang), 'ground', 4., ident=f'gantry/{key}/{i}')
                o['parts'].append(part('crane_rtg', sx=1., sy=sp / 23.5, sz=sh, main=col, trim=WHITE))
                ctx.add(o)


def _water(ctx):
    """Union of mapped water areas of the extract (natural=water, riverbanks, basins, harbour / dock water), cached."""
    if not hasattr(ctx, '_water_u'):
        polys = [g for _, g, t in ctx.osm.area_features(lambda t: t.get('natural') in ('water', 'bay', 'strait') or t.get('waterway') in ('riverbank', 'dock')
                                                         or t.get('water') in ('river', 'harbour', 'basin', 'canal', 'dock') or t.get('landuse') == 'basin')]
        # the scene's own rendered water: inland water regions and coastal water polygons
        for body in (ctx.scene.get('inland_water') or {}).get('bodies') or []:
            for r in body.get('regions') or []:
                try:
                    polys.append(Polygon(r['exterior'], r.get('holes') or []).buffer(0))
                except Exception:
                    pass
        for w in (ctx.scene.get('coast') or {}).get('water_polygons') or []:
            try:
                polys.append(Polygon([q[:2] for q in w]).buffer(0))
            except Exception:
                pass
        ctx._water_u = unary_union(polys) if polys else None
    return ctx._water_u


def runway_block(ctx, key, line, span):
    """Container stack block under a stacking-crane runway: rows of 40 ft containers across the span (2.6 m pitch, 3 m
    clear at each rail), bays every 12.6 m along the runway (25 m clear at the ends), 1-5 tiers, ~25 % empty slots,
    seeded colours. One object per block (instances = containers)."""
    L = line.length
    rows = max(1, int((span - 6.) // 2.6))
    if L < 70:
        return
    o = obj('shipping_container', 'container_block', key, *line.coords[0], 0., 'ground_each', ident=f'runway_block/{key}')
    for s0 in np.arange(25., L - 25., 12.6):
        p = line.interpolate(s0); a = line.interpolate(max(0., s0 - 3)); b = line.interpolate(min(L, s0 + 3))
        ang = math.atan2(b.y - a.y, b.x - a.x); nx, ny = -math.sin(ang), math.cos(ang)
        for r in range(rows):
            off = -(rows - 1) * 1.3 + r * 2.6
            u = unit(key, round(s0, 1), r)
            if u < .12 or unit(key, round(s0 / 50.), 'bay_gap') < .08:
                continue
            # stacks are filled to a block working height with occasional lower stacks (not random 1-5 everywhere)
            base = 3 + int(2 * unit(key, 'tier_height'))
            tiers = base if unit(key, round(s0, 1), r, 'tiers') > .3 else max(1, base - 1 - int(2 * unit(key, round(s0, 1), r, 'drop')))
            x, y = p.x + nx * off, p.y + ny * off
            for tr in range(tiers):
                c = pick(CONTAINER, key, round(s0, 1), r, tr)
                o['parts'].append(part('container_40', x - o['xy'][0], y - o['xy'][1], tr * 2.9, math.degrees(ang), main=c, trim=[.6 * v for v in c]))
    if o['parts']:
        ctx.add(o)


def _water_side(ctx, x, y, ang):
    """-1 when the water is on the local -Y side, +1 otherwise: mapped / rendered water first, else imagery
    luminance / blueness."""
    w = _water(ctx)
    if w is not None:
        nx, ny = -math.sin(ang), math.cos(ang)
        dm, dp = Point(x - nx * 60, y - ny * 60).distance(w), Point(x + nx * 60, y + ny * 60).distance(w)
        if abs(dm - dp) > 5:
            return -1 if dm < dp else 1
    if not ctx.img.ok:
        return -1
    nx, ny = -math.sin(ang), math.cos(ang)
    score = []
    for s in (-1, 1):
        c = ctx.img.at(x + s * nx * 40, y + s * ny * 40)
        score.append((lum(c) - .5 * max(0., c[2] - c[0])) if c else 1.)
    return -1 if score[0] <= score[1] else 1


def container_terminals(ctx):
    """Container blocks inside mapped container terminals (industrial=container_terminal / port with containers)."""
    def term(t):
        ind = (t.get('industrial') or '').lower()
        return (ind in ('container_terminal', 'port_container_terminal', 'container_stacking', 'container_yard') or
                t.get('man_made') == 'container_terminal' or
                (ind == 'port' and ('container' in (t.get('cargo', '') + t.get('name', '') + t.get('port', '') + t.get('harbour', '')).lower())))
    for key, poly, t in ctx.osm.area_features(term):
        poly = poly.intersection(ctx.bounds.buffer(-5))
        if poly.is_empty or poly.area < 4000:
            continue
        if poly.geom_type == 'MultiPolygon':
            poly = max(poly.geoms, key=lambda g: g.area)
        (cx, cy), ang, L, W = obb(poly)
        rails = [r for r in _rails(ctx) if r.intersects(poly)]
        if rails:      # stacks run along the stacking-crane rails
            vx = sum(math.cos(2 * math.atan2(r.coords[-1][1] - r.coords[0][1], r.coords[-1][0] - r.coords[0][0])) * r.length for r in rails)
            vy = sum(math.sin(2 * math.atan2(r.coords[-1][1] - r.coords[0][1], r.coords[-1][0] - r.coords[0][0])) * r.length for r in rails)
            ang = .5 * math.atan2(vy, vx)
            rot = affinity.rotate(poly, -ang, origin=(cx, cy), use_radians=True).bounds
            L, W = rot[2] - rot[0], rot[3] - rot[1]
        free = poly.buffer(-8)
        blk_L, blk_W = 12.2 * 6 + 5 * .4, 6 * 2.44 + 5 * .3       # 6 x 40 ft long, 6 rows wide
        lane = 18.
        nblocks = 0
        for i in range(-20, 21):
            for j in range(-20, 21):
                u, v = i * (blk_L + 8.), j * (blk_W + lane)
                if abs(u) > L / 2 or abs(v) > W / 2:
                    continue
                x, y = from_local(u, v, cx, cy, ang)
                fp = rect(x, y, ang, blk_L, blk_W + 2)
                if not free.contains(fp) or not ctx.free(fp, roads=True):
                    continue
                o = obj('shipping_container', 'container_block', key, x, y, math.degrees(ang), 'ground', blk_L / 2, ident=f'container_block/{key}/{i}/{j}')
                for bay in range(6):
                    for row in range(6):
                        tiers = int(1 + 4 * unit(key, i, j, bay, row))
                        for tr in range(tiers):
                            o['parts'].append(part('container_40', -blk_L / 2 + 6.1 + bay * 12.6, -blk_W / 2 + 1.22 + row * 2.74, tr * 2.9,
                                                   main=pick(CONTAINER, key, i, j, bay, row, tr), trim=[.6 * c for c in pick(CONTAINER, key, i, j, bay, row, tr)]))
                ctx.add(o, fp); nblocks += 1
                if unit(key, 'rtg', i, j) < .35:
                    r = obj('crane', 'rtg_crane', key, x + math.cos(ang) * (blk_L / 2 - 8), y + math.sin(ang) * (blk_L / 2 - 8),
                            math.degrees(ang), 'ground', 12., ident=f'rtg/{key}/{i}/{j}')
                    r['parts'].append(part('crane_rtg', main=pick(CRANE, key, 'rtg'), trim=WHITE))
                    ctx.add(r)
        ctx.notes.append(dict(feature='container_terminal', osm=key, blocks=nblocks))


# --------------------------------------------------------------------------------------------- industrial buildings

BIG_BOX = {'industrial', 'warehouse', 'factory', 'manufacture', 'hangar', 'depot', 'service', 'storage', 'logistics'}
RETAIL_BOX = {'retail', 'supermarket', 'commercial', 'wholesale'}


def walls_uniform(b):
    edges = (b.get('facade_detail') or {}).get('edges') or []
    tops = [round(e.get('top_a_m', 0), 2) for e in edges] + [round(e.get('top_b_m', 0), 2) for e in edges]
    return bool(tops) and max(tops) - min(tops) < .05, (tops[0] if tops else None)


def eaves(b):
    u, top = walls_uniform(b)
    if top:
        return top
    return float((b.get('roof_detail') or {}).get('eaves_height_m') or b.get('height_m') or 6.)


def industrial_buildings(ctx):
    service = [g for _, g, t in ctx.osm.line_features(lambda t: t.get('highway') == 'service' and t.get('service') not in ('parking_aisle', 'drive-through', 'alley'))]
    service_u = unary_union([g.buffer(4) for g in service]) if service else Polygon()
    streets = [LineString([q[:2] for q in r['points']]) for r in ctx.scene.get('roads') or []
               if (r.get('tags') or {}).get('highway') in ('primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'trunk')]
    streets_u = unary_union([s.buffer(3) for s in streets]) if streets else Polygon()
    for bid, (poly, b) in ctx.blds.items():
        if bid in ctx.replaced or (b.get('massing_v1') or {}).get('replaces_outline'):
            continue
        tags = b.get('tags') or {}
        kind = tags.get('building')
        typ = ((b.get('facade_detail') or {}).get('typology_v1') or {}).get('typology')
        area = poly.area
        H = float(b.get('height_m') or 0)
        big = (kind in BIG_BOX or typ == 'warehouse') and area >= 400 and H <= 25
        retail = kind in RETAIL_BOX and area >= 1500 and H <= 16
        if kind == 'hangar' or (tags.get('roof:shape') in ('round', 'barrel', 'arched') and area >= 300):
            if barrel_roof(ctx, bid, poly, b):
                continue
        if not (big or retail):
            continue
        rs = (tags.get('roof:shape') or '').lower()
        shape = (b.get('roof_detail') or {}).get('shape', 'flat')
        if rs == 'sawtooth' or (shape == 'flat' and kind in ('factory', 'manufacture', 'industrial') and area >= 1500):
            sawtooth_roof(ctx, bid, poly, b, tagged=rs == 'sawtooth')
        if big:
            cladding(ctx, bid, poly, b)
        loading_docks(ctx, bid, poly, b, service_u, streets_u, retail)
        if shape == 'flat' and bid not in ctx.roof_overrides:
            roof_fans(ctx, bid, poly, b)
        elif shape in ('gabled', 'hipped') and big:
            ridge_vents(ctx, bid, poly, b)


def _edges(poly):
    p = poly.exterior
    if not p.is_ccw:
        p = LineString(list(p.coords)[::-1])
    c = list(p.coords)
    return [(c[i], c[i + 1]) for i in range(len(c) - 1)]


def _edge_openings(b, a, bb):
    """Openings (x0, x1, z0, z1) of the facade edge that matches the footprint segment a-b."""
    fd = b.get('facade_detail') or {}; edges = fd.get('edges') or []
    fp = [q[:2] for q in ((b.get('roof_detail') or {}).get('wall_ring') or b['footprint'])]
    for i in range(len(edges)):
        if i + 1 >= len(fp) + 1:
            break
        p0, p1 = fp[i % len(fp)], fp[(i + 1) % len(fp)]
        if math.dist(p0, a) < .3 and math.dist(p1, bb) < .3:
            return [(o['x0'], o['x1'], o['z0'], o['z1']) for o in edges[i].get('openings') or []], False
        if math.dist(p1, a) < .3 and math.dist(p0, bb) < .3:
            L = math.dist(p0, p1)
            return [(L - o['x1'], L - o['x0'], o['z0'], o['z1']) for o in edges[i].get('openings') or []], True
    return None, False


CLAD_PALETTE = {
    'tilt_up': [srgb(h) for h in ('#dcd7cb', '#cdc6b5', '#e6e4de', '#bdb8ad', '#d3c9b2', '#c4c7c6')],
    'imp': [srgb(h) for h in ('#e7e8e6', '#cdd1d3', '#aeb7bc', '#dfe0dc', '#8494a0', '#d9dad5')],
    'trapezoid': [srgb(h) for h in ('#c9ccca', '#aeb4b4', '#d8d6cf', '#8e9a9c', '#b8b2a2', '#6f8090')],
    'corrugated': [srgb(h) for h in ('#a7aaa8', '#9a9c96', '#b5b2a8', '#8c8f8c', '#a19a8a')]}
BAND = [srgb(h) for h in ('#2f4f6f', '#7a2e2a', '#3a5a40', '#4a4f55', '#b08a2a', '#1f3f7a')]
CLAD_SHARE = {   # cladding of big industrial boxes by coarse region (documented priors, not surveyed)
    'north_america': [('tilt_up', .55), ('imp', .2), ('trapezoid', .2), ('corrugated', .05)],
    'oceania': [('tilt_up', .35), ('imp', .15), ('trapezoid', .35), ('corrugated', .15)],
    'europe': [('imp', .6), ('trapezoid', .25), ('tilt_up', .1), ('corrugated', .05)],
    'east_asia': [('imp', .35), ('trapezoid', .4), ('tilt_up', .15), ('corrugated', .1)],
    'default': [('trapezoid', .45), ('corrugated', .3), ('tilt_up', .15), ('imp', .1)]}


def _region(ctx):
    if not hasattr(ctx, '_region'):
        try:
            import vehicle_mix_v2 as vm
            ctx._region = vm.region_of(ctx.lat, float(ctx.scene['origin']['longitude']))
        except Exception:
            ctx._region = 'default'
    return ctx._region


def cladding(ctx, bid, poly, b):
    """Industrial wall cladding replacing the generic facade material of a big box: tilt-up concrete panels (joints +
    reveals), insulated metal panels (horizontal joints), trapezoidal / corrugated steel; by region, size and mapped
    material / colour; plus painted bands (base and accent) as thin strips proud of the wall. Old masonry
    (start_date < 1960 or a mapped brick / stone material) keeps its facade."""
    tags = b.get('tags') or {}
    mat = (tags.get('building:material') or '').lower()
    try:
        year = int(str(tags.get('start_date') or tags.get('building:start_date') or '0')[:4])
    except ValueError:
        year = 0
    if mat in ('brick', 'stone', 'sandstone', 'limestone', 'wood', 'timber') or 0 < year < 1960:
        return
    uni, top = walls_uniform(b)
    if not top:
        return
    if mat in ('concrete', 'reinforced_concrete', 'cement_block'):
        kind = 'tilt_up'
    elif mat in ('metal', 'steel', 'metal_plates', 'aluminium', 'aluminum'):
        kind = 'trapezoid'
    else:
        share = CLAD_SHARE.get(_region(ctx), CLAD_SHARE['default'])
        if poly.area < 1500:      # small sheds: sheet metal everywhere
            share = [('trapezoid', .5), ('corrugated', .4), ('imp', .1)]
        kind = _weighted(share, unit(bid, 'cladding'))
    import roof_imagery_v1 as ri
    col = ri.mapped_colour(tags.get('building:colour')) or pick(CLAD_PALETTE[kind], bid, 'clad')
    ctx.wall_overrides.append(dict(id=bid, cladding=kind, colour=[round(v, 4) for v in col], doors='steel'))
    # painted bands: a dark base band (40 %) and / or an accent stripe below the eaves (45 %)
    bands = []
    if unit(bid, 'base_band') < .4:
        bands.append((0., .9 if kind == 'tilt_up' else 1.2, [v * .45 for v in col] if unit(bid, 'bb') < .5 else pick(BAND, bid, 'b0')))
    if top >= 6 and unit(bid, 'accent') < .45:
        bands.append((top - 1.6, top - 1.0, pick(BAND, bid, 'b1')))
    if not bands:
        return
    ring = (b.get('roof_detail') or {}).get('wall_ring') or b['footprint']
    pts = [q[:2] for q in ring]
    if pts[0] == pts[-1]:
        pts = pts[:-1]
    area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    o = obj('building', 'paint_bands', bid, pts[0][0], pts[0][1], 0., 'building', bld=bid, ident=f'bands/{bid}')
    for i in range(len(pts)):
        a, c = pts[i], pts[(i + 1) % len(pts)]
        L = math.dist(a, c)
        if L < 1.:
            continue
        ang = math.atan2(c[1] - a[1], c[0] - a[0])
        nx, ny = (math.sin(ang), -math.cos(ang)) if area2 > 0 else (-math.sin(ang), math.cos(ang))      # outward
        mx, my = (a[0] + c[0]) / 2 + nx * .03, (a[1] + c[1]) / 2 + ny * .03
        for z0, z1, bc in bands:
            o['parts'].append(part('box', mx - o['xy'][0], my - o['xy'][1], z0, math.degrees(ang), sx=L + .06, sy=.04, sz=z1 - z0, main=bc, w=.3))
    ctx.add(o)


def loading_docks(ctx, bid, poly, b, service_u, streets_u, retail):
    E = eaves(b)
    if E < 4.5:
        return
    cands = []
    for a, bb in _edges(poly):
        L = math.dist(a, bb)
        if L < 14:
            continue
        ang = math.atan2(bb[1] - a[1], bb[0] - a[0])
        nx, ny = math.sin(ang), -math.cos(ang)       # outward normal of a CCW ring
        mx, my = (a[0] + bb[0]) / 2, (a[1] + bb[1]) / 2
        apron = rect(mx + nx * 12, my + ny * 12, ang, L * .8, 22)
        if not apron.within(ctx.bounds):
            continue
        blocked = sum(ctx.blds[i][0].intersection(apron).area for i in ctx.buildings_near(apron) if i != bid)
        if blocked > .15 * apron.area:
            continue
        front = streets_u.intersection(apron).area / apron.area if not streets_u.is_empty else 0
        svc = service_u.intersection(apron).area / apron.area if not service_u.is_empty else 0
        score = svc * 3 - front * 4 + L / 100 + (0.5 if not retail else 0)
        if front > .25:
            continue
        cands.append((score, a, bb, ang, L, nx, ny))
    if not cands:
        return
    cands.sort(key=lambda c: -c[0])
    n_walls = 1 if poly.area < 6000 or retail else 2
    trailers = 0
    for score, a, bb, ang, L, nx, ny in cands[:n_walls]:
        openings, _ = _edge_openings(b, a, bb)
        if openings is None:
            openings = []
        o = obj('building', 'loading_docks', bid, a[0], a[1], math.degrees(ang), 'building', bld=bid, ident=f'docks/{bid}/{a[0]:.1f}/{a[1]:.1f}')
        tr = obj('trailer', 'dock_trailers', bid, a[0], a[1], math.degrees(ang), 'ground', 0., ident=f'trailers/{bid}/{a[0]:.1f}/{a[1]:.1f}')
        n_docks = int(min(max((L - 8) // 4.3, 1), 14 if not retail else 3))
        start = (L - n_docks * 4.3) / 2
        door_w, door_h, dock_z = 3.0, 3.1, 1.2
        drive_in = unit(bid, 'drivein') < (.5 if (b.get('tags') or {}).get('building') in ('industrial', 'manufacture', 'factory') else .2)
        wall = pick(METAL_WALL, bid)
        placed = 0
        for k in range(n_docks):
            x = start + k * 4.3 + 2.15
            if drive_in and k == n_docks - 1 and L > 25:
                w, h, z0 = 4.2, min(4.8, E - .6), 0.0
            else:
                w, h, z0 = door_w, min(door_h, E - dock_z - .4), dock_z
            if h < 2.2 or any(not (x + w / 2 + .3 < o0 or x - w / 2 - .3 > o1 or z0 + h < q0 or z0 > q1) for o0, o1, q0, q1 in openings):
                continue
            px, py = x, 0.
            o['parts'].append(part('dock_door', px, -.02, z0, -90., sx=1., sy=w, sz=h, main=srgb('#b9bcbc') if unit(bid, 'door') < .6 else wall))
            if z0 > 0:
                o['parts'].append(part('dock_shelter', px, -.02, z0, -90., sx=1., sy=w, sz=h, main=DARK))
                o['parts'].append(part('dock_bumper', px, -.02, z0, -90., main=DARK))
                if unit(bid, 'trailer', k) < .4 and trailers < 8:
                    # trailer backed onto the dock (rear doors at the wall), body 13.6 m long
                    tx, ty = a[0] + math.cos(ang) * x + nx * 7.2, a[1] + math.sin(ang) * x + ny * 7.2
                    fp = rect(tx, ty, ang + math.pi / 2, 13.6, 2.6)
                    if ctx.free(fp, allow_buildings=(), roads=False) and not fp.intersects(ctx.roads):
                        lu, lv = to_local(tx, ty, a[0], a[1], ang)
                        tr['parts'].append(part('trailer', lu, lv, 0., math.degrees(math.atan2(-ny, -nx)) - math.degrees(ang),
                                                main=pick(TRAILER, bid, k), trim=GREY))
                        ctx.taken.append(fp); trailers += 1
            placed += 1
        if o['parts']:
            ctx.add(o)
        if tr['parts']:
            tr['r'] = 0.
            ctx.add(tr)


def sawtooth_roof(ctx, bid, poly, b, tagged):
    uni, top = walls_uniform(b)
    if not uni or not top:
        return False
    o_img = ctx.img.orientation(poly, 5., 16.) if poly.area >= 1500 else None
    if not tagged and not (o_img and o_img.get('period') and o_img.get('peak', 0) > .3 and o_img['coherence'] > .35):
        return False
    pitch = (o_img or {}).get('period') or 8.
    pitch = float(min(max(pitch, 5.), 15.))
    ang = (o_img['stripe'] if o_img else obb(poly)[1])
    # glazed (vertical) faces toward the pole: local -Y faces north in the northern hemisphere when ang is ~east
    nyx, nyy = -math.sin(ang), math.cos(ang)        # local +Y in ENU
    pole = 1. if ctx.lat >= 0 else -1.
    flip = (nyy * pole) > 0                            # local -Y must point poleward
    if flip:
        ang += math.pi
    h = .45 * pitch
    inner = poly.buffer(-.5)
    c = poly.centroid
    o = obj('building', 'sawtooth_roof', bid, c.x, c.y, math.degrees(ang), 'building', bld=bid, ident=f'sawtooth/{bid}')
    minx, miny, maxx, maxy = affinity.rotate(poly, -ang, origin=(c.x, c.y), use_radians=True).bounds
    col = ((b.get('roof_detail') or {}).get('roof_imagery_v1') or {}).get('albedo_linear') or pick(METAL_WALL, bid, 'roof')
    k = 0
    v = miny - c.y + .5
    while v + pitch <= maxy - c.y - .5:
        ivals = None
        for dv in (.05, pitch - .05):
            a = from_local(minx - c.x - 1, v + dv, c.x, c.y, ang); bb = from_local(maxx - c.x + 1, v + dv, c.x, c.y, ang)
            seg = LineString([a, bb]).intersection(inner)
            iv = []
            for s in ([seg] if seg.geom_type == 'LineString' else list(getattr(seg, 'geoms', []))):
                if s.geom_type == 'LineString' and s.length > 0:
                    us = sorted(to_local(*q, c.x, c.y, ang)[0] for q in s.coords)
                    iv.append((us[0], us[-1]))
            ivals = iv if ivals is None else [(max(p[0], q[0]), min(p[1], q[1])) for p in ivals for q in iv if min(p[1], q[1]) - max(p[0], q[0]) > 0]
        for lo, hi in ivals or []:
            if hi - lo >= 3:
                o['parts'].append(part('sawtooth', (lo + hi) / 2, v, top, 0., sx=hi - lo, sy=pitch, sz=h, main=col, trim=[.8 * x for x in col]))
        v += pitch; k += 1
    if len(o['parts']) >= 2:
        ctx.add(o)
        ctx.roof_overrides.append(dict(id=bid, hide_roof=False, remove_roof_modules=True, kind='sawtooth'))
        ctx.notes.append(dict(feature='sawtooth', building=bid, pitch_m=round(pitch, 2), source='osm_roof_shape' if tagged else 'imagery_periodicity'))
        return True
    return False


def barrel_roof(ctx, bid, poly, b):
    uni, top = walls_uniform(b)
    if not uni or not top:
        return False
    (cx, cy), ang, L, W = obb(poly)
    if poly.area / max(L * W, 1e-9) < .93 or W < 8:
        return False
    rise = float(min(max(.2 * W, 2.), 14.))
    col = ((b.get('roof_detail') or {}).get('roof_imagery_v1') or {}).get('albedo_linear') or pick(METAL_WALL, bid, 'roof')
    o = obj('building', 'barrel_roof', bid, cx, cy, math.degrees(ang), 'building', bld=bid, ident=f'barrel/{bid}')
    o['parts'].append(part('barrel', 0., 0., top, 0., sx=L + .3, sy=W + .3, sz=rise, main=col, trim=pick(METAL_WALL, bid)))
    if (b.get('tags') or {}).get('building') == 'hangar':
        # hangar door on the gable end facing the most open ground
        best = None
        for s in (-1, 1):
            x, y = from_local(s * (L / 2 + 25), 0., cx, cy, ang)
            zone = rect(x, y, ang, 40, W)
            occ = sum(ctx.blds[i][0].intersection(zone).area for i in ctx.buildings_near(zone) if i != bid)
            if best is None or occ < best[0]:
                best = (occ, s)
        s = best[1]
        o['parts'].append(part('hangar_door', s * (L / 2 + .02), 0., 0., 0. if s > 0 else 180., sx=1., sy=W * .86, sz=max(3., top * .92), main=pick(METAL_WALL, bid, 'door')))
    ctx.add(o)
    ctx.roof_overrides.append(dict(id=bid, hide_roof=True, remove_roof_modules=True, kind='barrel'))
    return True


def roof_fans(ctx, bid, poly, b):
    if poly.area < 1200:
        return
    top = roof_height_at(b, poly.centroid.x, poly.centroid.y)
    if top is None:
        return
    mods = []
    for m in ((b.get('roof_furnishings') or {}).get('modules') or []) + (((b.get('facade_detail') or {}).get('typology_v1') or {}).get('modules') or []):
        try:
            x, y = m['position_m'][:2]; w, d = m['scale'][:2]
            mods.append(rect(x, y, math.radians(m.get('yaw_degrees', 0)), w, d).buffer(1.0))
        except (KeyError, TypeError, ValueError):
            pass
    taken = unary_union(mods) if mods else Polygon()
    (cx, cy), ang, L, W = obb(poly)
    inner = poly.buffer(-3)
    n = int(min(max(poly.area / 600, 2), 30))
    o = obj('building', 'roof_fans', bid, cx, cy, math.degrees(ang), 'building', bld=bid, ident=f'roof_fans/{bid}')
    rows = max(1, int(round(math.sqrt(n * W / max(L, 1)))))
    cols = max(1, int(math.ceil(n / rows)))
    for i in range(cols):
        for j in range(rows):
            u = -L / 2 + L * (i + .5) / cols; v = -W / 2 + W * (j + .5) / rows
            x, y = from_local(u, v, cx, cy, ang)
            fp = Point(x, y).buffer(.8)
            if inner.contains(fp) and not taken.intersects(fp):
                o['parts'].append(part('roof_fan', u, v, top, 0., main=pick(METAL_WALL, bid, 'fan'), trim=GREY))
    if o['parts']:
        ctx.add(o)


def ridge_vents(ctx, bid, poly, b):
    rd = b.get('roof_detail') or {}
    V = rd.get('vertices') or []
    if len(V) < 3:
        return
    zmax = max(v[2] for v in V)
    top = [v for v in V if v[2] > zmax - .05]
    if len(top) < 2:
        return
    a, bb = max(((p, q) for p in top for q in top), key=lambda pq: math.dist(pq[0][:2], pq[1][:2]))
    L = math.dist(a[:2], bb[:2])
    if L < 12:
        return
    ang = math.atan2(bb[1] - a[1], bb[0] - a[0])
    mx, my = (a[0] + bb[0]) / 2, (a[1] + bb[1]) / 2
    o = obj('building', 'ridge_vent', bid, mx, my, math.degrees(ang), 'building', bld=bid, ident=f'ridge_vent/{bid}')
    o['parts'].append(part('ridge_vent', 0., 0., zmax - .1, 0., sx=L * .8, main=pick(METAL_WALL, bid, 'vent'), trim=GREY))
    ctx.add(o)


# --------------------------------------------------------------------------------------------- greenhouses


def greenhouses(ctx):
    for bid, (poly, b) in ctx.blds.items():
        tags = b.get('tags') or {}
        if tags.get('building') not in ('greenhouse', 'glasshouse') or bid in ctx.replaced:
            continue
        if (b.get('massing_v1') or {}).get('replaces_outline'):
            continue
        (cx, cy), ang, L, W = obb(poly)
        if W < 2:
            continue
        small = poly.area < 80
        eav = num(tags.get('height'), None)
        eav = float(eav * .8 if eav else (2.2 if small else 4.5 if poly.area > 2000 else 3.2))
        lumv = None
        if ctx.img.ok and math.sqrt(poly.area) > 6 * ctx.img.px:
            m = ctx.img.median(poly.buffer(-.5), lit=False)
            lumv = lum(m) if m else None
        haze = .75 if (lumv or 0) > .35 else .45 if (lumv or 0) > .2 else .25
        frame = WHITE if unit(bid, 'frame') < .6 else GREY
        o = obj('greenhouse', 'greenhouse', bid, cx, cy, math.degrees(ang), 'ground', min(L, W) / 2, ident=f'greenhouse/{bid}')
        for a, bb in _edges(poly):
            Le = math.dist(a, bb)
            if Le < .3:
                continue
            e = math.atan2(bb[1] - a[1], bb[0] - a[0])
            mx, my = (a[0] + bb[0]) / 2, (a[1] + bb[1]) / 2
            u, v = to_local(mx, my, cx, cy, ang)
            o['parts'].append(part('glass_box', u, v, -.2, math.degrees(e - ang), sx=Le + .04, sy=.06, sz=eav + .2, main=WHITE, trim=frame, w=haze))
        span = W if small or W < 6 else (3.2 if poly.area < 3000 else 4.0)
        nsp = max(1, int(round(W / span)))
        span = W / nsp
        rise = min(.42 * span, 2.0) if not small else .45 * W
        inner = poly.buffer(-.05)
        for k in range(nsp):
            v = -W / 2 + span * (k + .5)
            ivals = None
            for dv in (-span / 2 + .02, span / 2 - .02):
                aa = from_local(-L, v + dv, cx, cy, ang); b2 = from_local(L, v + dv, cx, cy, ang)
                seg = LineString([aa, b2]).intersection(inner)
                iv = []
                for s in ([seg] if seg.geom_type == 'LineString' else list(getattr(seg, 'geoms', []))):
                    if s.geom_type == 'LineString' and s.length > 0:
                        us = sorted(to_local(*q, cx, cy, ang)[0] for q in s.coords)
                        iv.append((us[0], us[-1]))
                ivals = iv if ivals is None else [(max(p[0], q[0]), min(p[1], q[1])) for p in ivals for q in iv if min(p[1], q[1]) - max(p[0], q[0]) > 0]
            for lo, hi in ivals or []:
                if hi - lo > .5:
                    o['parts'].append(part('greenhouse_roof', (lo + hi) / 2, v, eav, 0., sx=hi - lo, sy=span, sz=rise, main=WHITE, trim=frame, w=haze))
        if len(o['parts']) > 3:
            ctx.add(o, poly)
            ctx.replaced.append(bid)


# --------------------------------------------------------------------------------------------- yards


def yards(ctx):
    zones = ctx.landuse_union(('industrial', 'port', 'works'))
    if not zones or zones.is_empty:
        return
    count = 0
    for bid, (poly, b) in ctx.blds.items():
        if bid in ctx.replaced or not poly.intersects(zones):
            continue
        kind = (b.get('tags') or {}).get('building')
        typ = ((b.get('facade_detail') or {}).get('typology_v1') or {}).get('typology')
        if not (kind in BIG_BOX or typ == 'warehouse' or kind in ('yes', 'shed', 'commercial', 'retail')):
            continue
        if poly.area < 150:
            continue
        for a, bb in _edges(poly):
            L = math.dist(a, bb)
            if L < 8 or unit(bid, a[0], a[1], 'yard') > .45:
                continue
            ang = math.atan2(bb[1] - a[1], bb[0] - a[0])
            nx, ny = math.sin(ang), -math.cos(ang)
            # a small cluster along the wall, 1-6 m out
            n = int(2 + 5 * unit(bid, a[0], 'n'))
            s0 = L * (.15 + .5 * unit(bid, a[0], 's0'))
            o = obj('industrial_equipment', 'yard_cluster', bid, a[0] + math.cos(ang) * s0, a[1] + math.sin(ang) * s0, math.degrees(ang), 'ground_each',
                    ident=f'yard/{bid}/{a[0]:.1f}/{a[1]:.1f}')
            occupied = []
            for k in range(n):
                kind_k = pick(['pallet_stack', 'pallet_stack', 'pallet_stack', 'ibc_tote', 'ibc_tote', 'skip_bin', 'container_20'], bid, a[0], k)
                size = {'pallet_stack': (1.2, 1.0), 'ibc_tote': (1.2, 1.0), 'skip_bin': (3.0, 2.1), 'container_20': (6.06, 2.44)}[kind_k]
                u = k * 1.6 + (0 if kind_k in ('pallet_stack', 'ibc_tote') else 1.5) + unit(bid, a[0], k, 'u') * .4
                v = 1.0 + size[1] / 2 + (1.0 if kind_k == 'container_20' else 0.) + unit(bid, a[0], k, 'v') * .6
                if u + size[0] > L - s0:
                    break
                x = o['xy'][0] + math.cos(ang) * u + nx * v; y = o['xy'][1] + math.sin(ang) * u + ny * v
                fp = rect(x, y, ang, size[0] + .3, size[1] + .3)
                if not zones.contains(fp) or not ctx.free(fp) or any(fp.intersects(q) for q in occupied) or ctx.img.vegetated(x, y, 1.5):
                    continue
                occupied.append(fp)
                yaw = (unit(bid, k, 'yaw') - .5) * 12
                if kind_k == 'container_20':
                    yaw = 0.
                col = pick(GOODS if kind_k == 'pallet_stack' else SKIP if kind_k == 'skip_bin' else CONTAINER if kind_k == 'container_20' else [WHITE], bid, a[0], k)
                cls_k = 'shipping_container' if kind_k == 'container_20' else 'industrial_equipment'
                if cls_k != 'industrial_equipment':
                    c2 = obj(cls_k, 'yard_container', bid, x, y, math.degrees(ang) + yaw, 'ground', 3.1, ident=f'yard_container/{bid}/{a[0]:.1f}/{k}')
                    c2['parts'].append(part('container_20', main=col, trim=[.6 * q for q in col], w=.6))
                    ctx.add(c2, fp); continue
                o['parts'].append(part(kind_k, u, -v, 0., yaw, main=col, trim=srgb('#9a8060') if kind_k == 'pallet_stack' else GREY, w=.5))
                ctx.taken.append(fp)
            if o['parts']:
                ctx.add(o); count += 1
    ctx.notes.append(dict(feature='yards', clusters=count))


# --------------------------------------------------------------------------------------------- context ring

RING_TANK = ('storage_tank', 'silo', 'tank', 'gasometer', 'digester', 'water_tower', 'chimney', 'cooling_tower', 'slurry_tank')


def context_ring(ctx):
    """Cheap industrial geometry in the context ring (scene core square .. context feature radius, typically 2 km) so
    altitude views match the core: tanks / silos / gasometers (shell + roof only), chimneys, cooling and water towers, and
    industrial big boxes as a clad box + imagery-coloured roof cap over their context prism. Two instances per object, no
    rails / stairs / docks. Objects sit on the stored context geometry (sup 'abs': the context building base, else the
    context land mesh height). Needs surroundings.features."""
    feat = (ctx.scene.get('surroundings') or {}).get('features') or {}
    if not feat.get('file') or not (ROOT / feat['file']).exists():
        return
    R2 = float(feat.get('radius_m') or 2000.)
    cb = (ctx.scene.get('surroundings') or {}).get('core_bounds_m') or [-ctx.R, -ctx.R, ctx.R, ctx.R]
    core = box(*cb)
    data = json.loads((ROOT / feat['file']).read_text(encoding='utf-8'))
    cbs = {}
    for b in data.get('buildings') or []:
        if b.get('is_part'):
            continue
        rings = b.get('wall_rings') or []
        if not rings or len(rings[0]) < 3:
            continue
        try:
            p = Polygon([q[:2] for q in rings[0]]).buffer(0)
        except Exception:
            continue
        if p.is_empty or p.within(core):
            continue
        cbs[b['id']] = (p, float(b.get('base_m') or min(q[2] for q in rings[0])), max(q[3] for q in rings[0]))
    src, _ = overpass_extract(ctx.scene, None, radius=R2, ring=True)
    if src is None:
        ctx.notes.append(dict(feature='context_ring', error='no Overpass ring extract'))
        return
    osm = Osm(src, ctx.lat, float(ctx.scene['origin']['longitude']))
    collar = Imagery(ctx.scene, feat.get('collar_imagery_file'), feat.get('collar_imagery_extent_m'))
    state = {'sampler': None}
    n = dict(tanks=0, boxes=0)
    outer = Point(0, 0).buffer(R2 - 20, 64)

    def colour(poly, fallback):
        for im in (ctx.img, collar):
            if im.ok and math.sqrt(poly.area) >= 4 * im.px:
                c = clamp_albedo(im.median(poly.buffer(-max(.3, im.px))), .04, .78)
                if c:
                    return c
        return fallback

    def ground(x, y):
        if state['sampler'] is None:
            import context_features as cf
            state['sampler'] = cf.SurfaceSampler(ctx.scene)
        return float(state['sampler'].sample([[x, y]])[0])

    for key, g, t in osm.area_features(lambda t: t.get('man_made') in RING_TANK or t.get('building') in RING_TANK or t.get('tower:type') == 'cooling'):
        if g.within(core) or not g.within(outer) or g.area < 4:
            continue
        kind = t.get('man_made') if t.get('man_made') in RING_TANK else t.get('building')
        if t.get('tower:type') == 'cooling':
            kind = 'cooling_tower'
        if kind != 'chimney' and circularity(g) < .72:
            continue
        c = g.centroid; d = 2 * math.sqrt(g.area / math.pi)
        bid = 'osm_' + key.replace('/', '_')
        prism = cbs.get(bid)
        if prism:
            z0, hp = prism[1], prism[2] - prism[1]
        else:
            z0, hp = ground(c.x, c.y), 0.
            if not math.isfinite(z0):
                continue
        prior = {'chimney': 40., 'cooling_tower': 1.35 * d, 'water_tower': 30., 'silo': min(max(3 * d, 12.), 40.)}.get(kind, min(max(.55 * d + 4, 4.), 22.))
        h = num(t.get('height'), None) or (hp if hp > 2.5 else None) or prior
        h = max(float(h), hp + .05)
        grow = .3 if prism else 0.
        cls = {'silo': 'silo', 'chimney': 'chimney', 'cooling_tower': 'cooling_tower', 'water_tower': 'water_tower'}.get(kind, 'storage_tank')
        o = obj(cls, 'ring_' + kind, key, c.x, c.y, 0., 'abs', ident=f'ring/{key}')
        o['z'] = r3(z0)
        col = colour(g, pick(CONCRETE if kind in ('silo', 'chimney', 'cooling_tower') else TANK_PAINT, key))
        dd = max(d, 1.5) + grow
        if kind == 'chimney':
            o['parts'].append(part('chimney', dz=-.3, sx=dd, sy=dd, sz=h + .3, main=col, trim=[v * .55 for v in col]))
        elif kind == 'cooling_tower':
            o['parts'].append(part('cooling_tower', dz=-.3, sx=dd, sy=dd, sz=h + .3, main=col))
        else:
            o['parts'].append(part('cyl_concrete' if kind == 'silo' else 'cyl_plain', dz=-.3, sx=dd, sy=dd, sz=h + .3, main=col, trim=[v * .7 for v in col]))
            o['parts'].append(part('cone_roof', dz=h, sx=dd, sy=dd, sz=max(.3, .07 * d), main=col, trim=[v * .7 for v in col]))
        ctx.add(o); n['tanks'] += 1
    for key, g, t in osm.area_features(lambda t: t.get('building') in BIG_BOX):
        if g.within(core) or not g.within(outer) or g.area < 600:
            continue
        prism = cbs.get('osm_' + key.replace('/', '_'))
        if not prism or prism[2] - prism[1] > 25:
            continue
        (cx, cy), ang, L, W = obb(g)
        if g.area / max(L * W, 1e-9) < .85:
            continue
        z0, hp = prism[1], prism[2] - prism[1]
        kind = _weighted(CLAD_SHARE.get(_region(ctx), CLAD_SHARE['default']), unit(key, 'cladding'))
        wall = pick(CLAD_PALETTE[kind], key, 'clad')
        roof = colour(g, pick(METAL_WALL, key, 'roof'))
        o = obj('building', 'ring_big_box', key, cx, cy, math.degrees(ang), 'abs', ident=f'ring/{key}')
        o['z'] = r3(z0)
        o['parts'].append(part('box_concrete' if kind == 'tilt_up' else 'box_clad', dz=-.3, sx=L + .3, sy=W + .3, sz=hp + .35, main=wall))
        o['parts'].append(part('box', dz=hp + .05, sx=L + .2, sy=W + .2, sz=.06, main=roof, w=.2))
        ctx.add(o); n['boxes'] += 1
    ctx.notes.append(dict(feature='context_ring', radius_m=R2, **n))


# --------------------------------------------------------------------------------------------- driver

FEATURES = [('tanks', tanks), ('chimneys', chimneys), ('greenhouses', greenhouses), ('power', power), ('solar', solar), ('fuel', fuel),
            ('cranes', cranes), ('container_terminals', container_terminals), ('pipelines', pipelines),
            ('industrial_buildings', industrial_buildings), ('parking', parking), ('yards', yards), ('context_ring', context_ring)]


def _landuse(ctx):
    lu = defaultdict(list)
    for key, poly, t in ctx.osm.area_features(lambda t: 'landuse' in t or 'man_made' in t or 'industrial' in t or 'power' in t):
        v = t.get('landuse')
        if v:
            lu[v].append(poly)
        if t.get('man_made') == 'works' or 'industrial' in t or t.get('power') in ('plant',):
            lu['works'].append(poly)
    ctx.landuse = lu
    lu['industrial_like'] = lu.get('industrial', []) + lu.get('works', []) + lu.get('port', [])

    def union(values):
        polys = [p for v in values for p in lu.get(v, [])]
        return unary_union(polys) if polys else None
    ctx.landuse_union = union


def source_path(scene):
    s = scene.get('source') or {}
    for k in ('preserved_file', 'raw_file'):
        p = s.get(k)
        if p:
            q = Path(p) if Path(p).is_absolute() else ROOT / p
            if q.exists():
                return q
    sha = s.get('raw_sha256')
    if sha:
        for q in (ROOT / 'data/osm_sources' / f'{sha}.xml', ROOT / 'data/cache/http/blobs' / sha):
            if q.exists():
                return q
    return None


OVERPASS = ('https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter')


def overpass_extract(scene, log=None, radius=None, ring=False):
    """Industrial-domain OSM extract of the scene square (+60 m) from Overpass when the scene's own extract is not kept
    (older scenes). Cached in the bounded http cache (data/cache/http); standard OSM XML (way nodes resolved)."""
    from download_cache import DownloadCache
    import urllib.parse
    import urllib.request
    lat, lon = float(scene['origin']['latitude']), float(scene['origin']['longitude'])
    R = float(radius or scene.get('radius_m') or 600) + 60
    dy = R / 110540.; dx = R / (111320. * math.cos(math.radians(lat)))
    bb = '%.7f,%.7f,%.7f,%.7f' % (lat - dy, lon - dx, lat + dy, lon + dx)
    sel = ['nwr["man_made"~"^(storage_tank|silo|tank|gasometer|digester|water_tower|bunker_silo|chimney|cooling_tower|pipeline|goods_conveyor|crane|works|reservoir_covered)$"]',
           'nwr["building"~"^(storage_tank|silo|tank|gasometer|digester|slurry_tank|water_tower|bunker_silo|chimney|greenhouse|glasshouse|roof|carport|canopy)$"]',
           'nwr["power"~"^(substation|plant|generator|transformer|portal|switch|circuit_breaker|busbar)$"]', 'nwr["generator:source"]', 'nwr["plant:source"]',
           'nwr["tower:type"="cooling"]', 'nwr["amenity"~"^(parking|fuel|charging_station)$"]', 'way["highway"="service"]',
           'nwr["landuse"~"^(industrial|port|farmyard|farmland|depot|quarry|landfill|greenhouse_horticulture)$"]', 'nwr["industrial"]']
    if ring:     # context ring: only what industrial_v1.context_ring draws
        sel = ['nwr["man_made"~"^(storage_tank|silo|tank|gasometer|digester|water_tower|chimney|cooling_tower)$"]',
               'nwr["building"~"^(storage_tank|silo|tank|gasometer|digester|slurry_tank|water_tower|chimney|industrial|warehouse|factory|manufacture|hangar|depot|logistics|service|storage)$"]',
               'nwr["tower:type"="cooling"]']
    q = '[out:xml][timeout:120];(' + ''.join(f'{x}({bb});' for x in sel) + ');(._;>;);out body;'
    cache = DownloadCache(ROOT / 'data/cache/http', 2 * 1024 ** 3)
    for ep in OVERPASS:
        url = ep + '?' + urllib.parse.urlencode({'data': q})
        hit = cache.get(url)
        if hit:
            return Path(hit[0]), url
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'TruthTracks/0.1 bounded geospatial acquisition'})
            with urllib.request.urlopen(req, timeout=180) as r:
                payload = r.read(64 * 1024 ** 2 + 1)
            if len(payload) > 64 * 1024 ** 2 or b'<osm' not in payload[:400] or b'runtime error' in payload[-2000:]:
                raise ValueError('incomplete Overpass response')
            path, meta = cache.put(url, payload, {'fetched_unix_s': __import__('time').time(), 'purpose': 'industrial_v1 extract'})
            return Path(path), url
        except Exception as error:  # try the next endpoint
            if log is not None:
                log.append(f'{ep}: {type(error).__name__}: {str(error)[:160]}')
    return None, None


def assets():
    p = ROOT / 'data/assets/industrial_v1/industrial_assets_v1.json'
    if not p.exists():
        raise FileNotFoundError('industrial v1 assets are not authored (tools/run_author_industrial_v1.py)')
    a = json.loads(p.read_text(encoding='utf-8'))
    return {k: v['mesh'] for k, v in a['meshes'].items()}, hashlib.sha256(p.read_bytes()).hexdigest()


def generate(scene, only=None):
    src = source_path(scene); src_kind = 'scene_extract'; errors = []
    if src is None:
        src, url = overpass_extract(scene, errors); src_kind = 'overpass_industrial_extract'
    if src is None:
        return None, 'no OSM source extract for this scene and Overpass unavailable: %s' % errors
    osm = Osm(src, float(scene['origin']['latitude']), float(scene['origin']['longitude']))
    ctx = Ctx(scene, osm, Imagery(scene))
    _landuse(ctx)
    timings = {}
    import time
    for name, fn in FEATURES:
        if only and name not in only:
            continue
        t0 = time.time()
        fn(ctx)
        timings[name] = round(time.time() - t0, 2)
    meshes, asset_sha = assets()
    used = sorted({p[0] for o in ctx.objects for p in o['parts'] if not p[0].startswith('veh')} | ({'box', 'dock_door'} if ctx.wall_overrides else set()))
    missing = [m for m in used if m not in meshes]
    if missing:
        raise ValueError('industrial v1 meshes missing from the asset manifest: %s' % missing)
    gen = Path(__file__).read_bytes()
    out = dict(
        schema_version=SCHEMA, version=VERSION, generator='tools/prepare_industrial_v1.py', library='tools/industrial_v1.py',
        library_sha256=hashlib.sha256(gen).hexdigest(), assets='data/assets/industrial_v1/industrial_assets_v1.json', assets_sha256=asset_sha,
        osm_source=str(src.relative_to(ROOT)).replace('\\', '/') if str(src).startswith(str(ROOT)) else str(src),
        osm_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), osm_source_kind=src_kind,
        imagery=dict(used=ctx.img.ok, pixel_m=round(ctx.img.px, 3) if ctx.img.ok else None),
        meshes={m: meshes[m] for m in used},
        vehicle_catalog=({k: ctx._pool[k] for k in ('catalog', 'catalog_sha256', 'region')} if getattr(ctx, '_pool', None) else None),
        part_layout=['mesh', 'dx', 'dy', 'dz', 'yaw', 'pitch', 'roll', 'sx', 'sy', 'sz', 'r', 'g', 'b', 'r2', 'g2', 'b2', 'w'],
        objects=ctx.objects,
        replaced_buildings=sorted(set(ctx.replaced)),
        roof_overrides=ctx.roof_overrides,
        wall_overrides=ctx.wall_overrides,
        parking_slots=ctx.slots,
        counts=dict(objects=len(ctx.objects), parts=sum(len(o['parts']) for o in ctx.objects), **{f'class_{k}': v for k, v in sorted(ctx.stats.items())}),
        notes=ctx.notes, timings_s=timings,
        limitations=['Heights / diameters without OSM tags are priors (documented per feature in docs/INDUSTRIAL_V1.md), not measurements.',
                     'Colours come from the scene imagery only where it resolves the object (>= 6 px across); else documented palettes.',
                     'Loading docks, yards, roof fans, substation bays and fuel islands are plausible inferred layouts, not surveyed.',
                     'Parking stall slots are exported (parking_slots) but parked lot vehicles are not yet placed (native vehicle support is road-asphalt only).',
                     'Context ring (beyond the scene core) is not covered: context buildings keep their generic prisms.'],
        license='Geometry derived from OpenStreetMap (ODbL-1.0, OpenStreetMap contributors); meshes/materials original MIT procedural work.')
    return out, None
