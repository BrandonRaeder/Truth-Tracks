"""MIT. Port v1: generative cargo-port terminals for any location (docs/PORT_V1.md).

Inputs are generic and exist worldwide; nothing is placed per location:
  * OSM: landuse=port, industrial=port / container_terminal / ..., harbour=*, cargo=*, man_made=crane (+ crane:type,
    crane:mobile, height), railway=crane / man_made=crane_rail, mooring=*, seamark:*, man_made=pier / quay /
    breakwater, man_made=storage_tank / silo, landuse=industrial next to deep water, bridges (road tags), parking.
  * Water: the scene's water union (mapped water areas + rendered coastal / inland water polygons) and its surface level;
    bathymetry / DEM under the water (terrain heights) for the berth depth.
  * Optional: nDSM (measured stack heights where the elevation provider has a DSM), imagery (yard colourfulness).

Pipeline (each step a pure function over a PortCtx, see tests/test_port_v1.py):
  1 terminals()     candidate polygons: tagged port areas, else landuse=industrial / mapped STS crane clusters next to deep
                    water; merged; land part only.
  2 quay_runs()     straight water-facing edges (>= 100 m) of each terminal with the water side, depth (DEM below the water
                    level 15-45 m offshore) and bridge-free extent.
  3 classify()      container / dry_bulk / liquid_bulk / general / none from mapped cranes, tags, tanks / silos, geometry,
                    nDSM stack texture and imagery colourfulness (scores recorded per terminal).
  4 berths()        berth segments along deep quay runs (container ~330 m, bulk 250 m, liquid 260 m, general 140 m).
  5 ships()         seeded occupancy; vessel from the commercial fleet sized to the berth length and depth (uniform scale,
                    keel clearance 1 m), hull parallel to the quay with a 2.4 m fender gap, at the water level (tide follow);
                    rejected when it would leave the water or touch bridges, piers or other ships.
  6 sts_cranes()    mapped quay cranes (nodes / crane areas / berth-long crane outlines), else one per 80-120 m of container
                    quay; boom lowered over a docked ship (working), else raised.
  7 yard()          container stacks parallel to the quay: RTG (6 rows), RMG (9 rows) or straddle-carrier (single rows)
                    layout chosen from mapped yard-crane rails / nDSM / regional priors; ISO boxes (20 ft 6.058 x 2.438 x
                    2.591 m, 40 ft 12.192 m, high cube 2.896 m), 1-6 tiers from the nDSM where available else a seeded
                    block-height distribution, seeded colour mix and empty slots; yard cranes, light masts.

Output (scene key port_v1, drawn by Source/TruthTracks/TruthPorts.cpp): industrial-v1-style objects
{id, cls, kind, xy, yaw, sup, r?, z?, tide_follow?, attr?, parts[]} with the same 17-value part layout, plus terminals,
quay runs and berths for inspection / dataset metadata.
"""
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge, substring, unary_union

import industrial_v1 as ind
from industrial_v1 import from_local, part, r3, rect, srgb, to_local

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'port_v1'
SCHEMA = 1
FLEET = ROOT / 'data/assets/vehicles/commercial_fleet_v1/runtime_catalog.json'
ASSETS = ROOT / 'data/assets/port_v1/port_assets_v1.json'

# ISO 668 outer dimensions (m)
L20, L40, W_ISO, H_STD, H_HC = 6.058, 12.192, 2.438, 2.591, 2.896
BAY = L40 + .45            # 40 ft slot pitch along a block
ROW = W_ISO + .30          # row pitch across a block
G_STS = 15.24              # STS half rail gauge (port_v1_blender)
STS_RAISED_H = 116.2       # boom-up height of the sts_raised mesh
FENDER_GAP = 2.4           # quay face -> hull (fenders 1.8 m + 0.6 m)
# dredged berth depth priors (m below the water level) where the scene has no bathymetry under its water
DEPTH_PRIOR = dict(container=14.5, dry_bulk=13.0, liquid_bulk=13.0, general=7.0, none=5.0)


def unit(*key):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, (VERSION,) + key)).encode()).digest()[:8], 'big') / 2 ** 64


def pick(seq, *key):
    return seq[min(len(seq) - 1, int(unit(*key) * len(seq)))]


def weighted(items, *key):
    """items: [(value, weight)]"""
    u = unit(*key) * sum(w for _, w in items)
    for v, w in items:
        u -= w
        if u <= 0:
            return v
    return items[-1][0]


# weathered container paints, weighted like a mixed fleet (leased greys / whites / browns, carrier blues, greens, reds,
# oranges, light blue, magenta). Generic colours only, no logos.
CONTAINER_PAINT = [(srgb(h), w) for h, w in (
    ('#7f3a2c', 9), ('#9c4a33', 6), ('#6f7477', 8), ('#c9c7bf', 8), ('#e3e1da', 4), ('#2f4f7c', 8), ('#3a6ea5', 6),
    ('#5fa3cf', 5), ('#2e6a4a', 5), ('#1f5c45', 3), ('#c8692a', 4), ('#d98c2b', 3), ('#b3322b', 4), ('#8a2f3a', 3),
    ('#a8346e', 2), ('#d6c36a', 2), ('#4c4f52', 4), ('#99a0a3', 4), ('#5a3d2e', 3), ('#284060', 3))]
CRANE_PAINT = [srgb(h) for h in ('#e2b81e', '#c93a2a', '#e9e7e1', '#3b6db0', '#e0791f', '#3c8f5a')]
WHITE = srgb('#ececea'); GREY = srgb('#8c8f90')

# yard-equipment priors by region (share of terminals), documented in docs/PORT_V1.md
YARD_PRIOR = {
    'europe': [('rtg', 30), ('straddle', 40), ('rmg', 30)],
    'north_america': [('rtg', 55), ('straddle', 25), ('rmg', 20)],
    'asia': [('rtg', 75), ('rmg', 25)],
    'oceania': [('straddle', 60), ('rtg', 25), ('rmg', 15)],
    'other': [('rtg', 80), ('straddle', 10), ('rmg', 10)],
}

PORT_INDUSTRIAL = ('port', 'container_terminal', 'port_container_terminal', 'container_stacking', 'container_yard', 'harbour', 'port_terminal')
QUAY_CRANE_TYPES = ('portal_crane', 'container_crane', 'sts', 'ship_to_shore', 'harbour_crane', 'gantry_crane', 'floor-mounted_crane', 'quay_crane')


def region(lat, lon):
    if 34 <= lat <= 72 and -25 <= lon <= 45:
        return 'europe'
    if 7 <= lat <= 72 and -170 <= lon <= -50:
        return 'north_america'
    if -50 <= lat <= -8 and 110 <= lon <= 180:
        return 'oceania'
    if -11 <= lat <= 60 and 45 < lon <= 150:
        return 'asia'
    return 'other'


def tag_text(t):
    return ' '.join(str(t.get(k, '')) for k in ('name', 'cargo', 'port', 'harbour', 'description', 'operator', 'industrial',
                                                    'harbour:category', 'seamark:harbour:category', 'usage', 'product')).lower()


# --------------------------------------------------------------------------------------------- context


class PortCtx:
    """Scene context: industrial_v1.Ctx (OSM, buildings, roads, terrain, imagery, nDSM) + water, levels, bridges."""

    def __init__(self, scene, osm, imagery, seed=0):
        self.c = ind.Ctx(scene, osm, imagery)
        ind._landuse(self.c)
        self.scene, self.osm, self.seed = scene, osm, int(seed)
        o = scene['origin']
        self.lat, self.lon = float(o['latitude']), float(o['longitude'])
        self.region = region(self.lat, self.lon)
        self.bounds = self.c.bounds.buffer(-5, join_style='mitre')
        w = ind._water(self.c)
        # large fixed piers / quays over the water are berth structures: land for the quay detection, not water
        self.berth_piers = unary_union([g for _, g, t in osm.area_features(lambda t: t.get('man_made') in ('pier', 'quay')
                                        and t.get('floating') != 'yes' and t.get('mooring') != 'yes' and t.get('seamark:type') != 'mooring'
                                        and 'ruined' not in t and 'abandoned' not in t) if g.area >= 1500] or [Polygon()])
        if w is not None and not w.is_empty:
            w = w.buffer(0).difference(self.berth_piers)
        self.water = w if w is not None and not w.is_empty else None
        self._levels()
        # bridges / elevated decks: ships never under them, berths not along them
        br = []
        for r in scene.get('roads') or []:
            t = r.get('tags') or {}
            if t.get('bridge') not in (None, 'no') or str(t.get('layer', '0')) not in ('0', '', '-1', '-2'):
                try:
                    br.append(LineString([q[:2] for q in r['points']]).buffer(max(4., float(r.get('width_m') or 8) / 2 + 3)))
                except (KeyError, ValueError):
                    pass
        for _, g, t in osm.line_features(lambda t: t.get('bridge') not in (None, 'no') and ('railway' in t or 'highway' in t)):
            br.append(g.buffer(8.))
        for _, g, t in osm.area_features(lambda t: t.get('man_made') == 'bridge'):
            br.append(g.buffer(3.))
        self.bridges = unary_union(br) if br else Polygon()
        # piers / breakwaters are obstacles; mooring dolphins (small, seamark mooring) are what ships lie against
        piers = [g.buffer(1.) for _, g, t in osm.area_features(lambda t: t.get('man_made') in ('pier', 'breakwater', 'groyne', 'quay')
                                                                          and t.get('seamark:type') != 'mooring' and t.get('mooring') != 'yes') if g.area > 400
                 and not g.buffer(-1).within(self.berth_piers)]
        piers += [g.buffer(2.) for _, g, t in osm.line_features(lambda t: t.get('man_made') in ('pier', 'breakwater', 'groyne'))]
        self.piers = unary_union(piers) if piers else Polygon()
        self.objects, self.notes = [], []
        self.ships_fp = []
        # vessels already placed by removed_objects_3d_v1 (imagery de-ghosting) are obstacles
        for ro in (scene.get('removed_objects_3d_v1') or {}).get('objects') or []:
            if ro.get('cls') == 'boat' and ro.get('length_m'):
                self.ships_fp.append(rect(ro['xy'][0], ro['xy'][1], math.radians(ro.get('yaw', 0.)), ro['length_m'] + 6, (ro.get('width_m') or 6) + 6))
        self.fleet = json.loads(FLEET.read_text(encoding='utf-8'))['models'] if FLEET.exists() else {}

    def u(self, *key):
        return unit(self.seed, *key)

    def _levels(self):
        """Rendered water-surface levels (local m): sea surface mesh vertices + inland bodies (place_removed_objects_v1)."""
        xy, z = [], []
        ws = self.scene.get('water_surfaces') or {}
        v = np.asarray(ws.get('vertices') or [], float).reshape(-1, 3)
        if len(v):
            step = max(1, len(v) // 6000); xy.append(v[::step, :2]); z.append(v[::step, 2])
        self.n_coastal = sum(len(a) for a in xy)
        for b in (self.scene.get('inland_water') or {}).get('bodies') or []:
            lvl = b.get('level_m', b.get('surface_m'))
            for r in b.get('regions') or []:
                ex = np.asarray(r.get('exterior') or [], float).reshape(-1, 2)
                if len(ex) and lvl is not None:
                    xy.append(ex); z.append(np.full(len(ex), float(lvl)))
        self.level_tree = None
        if xy:
            from scipy.spatial import cKDTree
            self.level_xy = np.concatenate(xy); self.level_z = np.concatenate(z); self.level_tree = cKDTree(self.level_xy)
        c = self.scene.get('coast') or {}
        self.sea_level = float(c['water_surface_local_m']) if c.get('water_surface_local_m') is not None else None
        self.tides = (self.scene.get('coastal_tides') or {}).get('status') == 'ready'

    def water_level(self, x, y):
        """(level, tidal) of the rendered water at (x, y), or (None, False)."""
        if self.level_tree is not None:
            d, i = self.level_tree.query([x, y])
            if d < 500:
                return float(self.level_z[i]), bool(i < self.n_coastal) and self.tides
        if self.sea_level is not None:
            return self.sea_level, self.tides
        return None, False

    def dem(self, xy):
        """Rendered terrain heights at points (N, 2): the scene DEM with the bathymetry / inland bathymetry / grading
        vertex overrides (buildings_v5.render_terrain = TruthRenderTerrain)."""
        if not self.c.terrain:
            return np.zeros(len(xy))
        if not hasattr(self, '_rt'):
            from buildings_v5 import render_terrain
            self._rt = render_terrain(self.scene)
        from refine_terrain_surface import terrain_heights
        return np.asarray(terrain_heights(self._rt, np.asarray(xy, float)), float)

    @property
    def measured_depth(self):
        """True when the scene has a seabed under its water (bathymetry vertex overrides)."""
        return any((self.scene.get(k) or {}).get('vertex_overrides') for k in ('terrain_bathymetry', 'inland_bathymetry'))

    def depth(self, pts):
        """Median water depth (m) at sample points that are in the water; nan when none or unmeasured."""
        if self.water is None or not len(pts) or not self.measured_depth:
            return float('nan')
        pts = np.asarray(pts, float)
        inw = shapely.contains_xy(self.water, pts[:, 0], pts[:, 1])
        if inw.sum() < max(2, .4 * len(pts)):
            return float('nan')
        lv, _ = self.water_level(*pts[inw][0])
        if lv is None:
            return float('nan')
        return float(np.median(lv - self.dem(pts[inw])))

    def add(self, o, fp=None):
        self.objects.append(o)
        return o


def obj(cls, kind, x, y, yaw=0., sup='ground', r=0., ident=None, **extra):
    o = dict(id=ident, cls=cls, kind=kind, xy=[r3(x), r3(y)], yaw=r3(yaw), sup=sup, parts=[])
    if r:
        o['r'] = r3(r)
    o.update(extra)
    return o


# --------------------------------------------------------------------------------------------- 1 terminals


def mapped_cranes(ctx):
    """[(key, Point, tags, kind)] of mapped cranes: kind sts (quay crane), berth (crane area along a berth), yard, other."""
    out = []
    feats = list(ctx.osm.node_features(lambda t: t.get('man_made') == 'crane'))
    feats += [(k, g, t) for k, g, t in ctx.osm.line_features(lambda t: t.get('man_made') == 'crane' or t.get('railway') == 'crane')]
    for key, g, t in feats:
        ct = (t.get('crane:type') or '').lower(); txt = tag_text(t)
        h = ind.num(t.get('height'), None)
        closed = g.geom_type == 'LineString' and len(g.coords) > 3 and g.coords[0] == g.coords[-1]
        if g.geom_type == 'Point':
            quay = ct in QUAY_CRANE_TYPES or (t.get('seamark:crane:category') or '') == 'container' or 'container' in txt or (h or 0) >= 45
            out.append((key, g, t, 'sts' if quay and ct != 'tower_crane' else 'other'))
            continue
        if closed:
            poly = Polygon(g.coords).buffer(0)
            (cx, cy), ang, L, W = ind.obb(poly)
            if L >= 200 and L > 4 * max(W, 1):
                # a long crane outline is a berth (STS operating area) next to the water, else a stacking-crane runway
                axis = LineString([from_local(-L / 2, 0, cx, cy, ang), from_local(L / 2, 0, cx, cy, ang)])
                near_water = ctx.water is not None and axis.distance(ctx.water) < 130
                out.append((key, axis, dict(t, _W=W), 'berth' if near_water else 'yard'))
            elif 12 <= L <= 60 and (ct in QUAY_CRANE_TYPES or (h or 0) >= 45 or 'container' in txt or 'panamax' in txt or t.get('crane:mobile') == 'rail'):
                out.append((key, Point(cx, cy), dict(t, _ang=ang, _L=L, _W=W), 'sts' if (h or 0) >= 40 or 'container' in txt or 'panamax' in txt or ct in QUAY_CRANE_TYPES else 'yard'))
            else:
                out.append((key, poly.centroid, dict(t, _ang=ang, _L=L, _W=W), 'yard'))
        else:
            # an open crane rail / runway line: along the waterfront it carries the quay cranes (STS rails, orientation
            # only); inland it is a stacking-crane runway (yard)
            near_water = ctx.water is not None and g.distance(ctx.water) < 70
            out.append((key, g, t, 'quay_rail' if near_water else 'yard'))
    return out


def complete_relations(osm, lat0, lon0, log=None, max_rel=12):
    """Large port / industrial multipolygons are truncated by a bbox extract (the API returns the relation but not its
    members outside the box). Fetch each such relation in full (OSM API relation/<id>/full, bounded http cache) and merge
    its member ways / nodes into the extract. Returns the relation ids completed."""
    import urllib.request
    import xml.etree.ElementTree as ET
    from download_cache import DownloadCache
    from prepare_scene import local_point
    want = []
    for rid, r in osm.rels.items():
        t = r['tags']
        if not (t.get('landuse') in ('industrial', 'port') or (t.get('industrial') or '') in PORT_INDUSTRIAL or 'harbour' in t):
            continue
        members = r['outer'] + r['inner']
        if members and sum(m in osm.ways and len(osm.ways[m]['pts']) == len(osm.ways[m]['refs']) for m in members) < len(members):
            want.append(rid)
    done = []
    cache = DownloadCache(ROOT / 'data/cache/http', 2 * 1024 ** 3)
    for rid in want[:max_rel]:
        url = f'https://api.openstreetmap.org/api/0.6/relation/{rid}/full'
        hit = cache.get(url)
        try:
            if hit:
                payload = Path(hit[0]).read_bytes()
            else:
                req = urllib.request.Request(url, headers={'User-Agent': 'TruthTracks/0.1 bounded geospatial acquisition'})
                with urllib.request.urlopen(req, timeout=90) as resp:
                    payload = resp.read(32 * 1024 ** 2 + 1)
                if len(payload) > 32 * 1024 ** 2 or b'<osm' not in payload[:400]:
                    raise ValueError('bad relation payload')
                cache.put(url, payload, {'purpose': 'port_v1 relation completion'})
            root = ET.fromstring(payload)
        except Exception as error:
            if log is not None:
                log.append(f'relation {rid}: {type(error).__name__}: {str(error)[:120]}')
            continue
        for n in root.iter('node'):
            if n.get('id') not in osm.nodes:
                x, y, _ = local_point(float(n.get('lat')), float(n.get('lon')), lat0, lon0, None)
                osm.nodes[n.get('id')] = (x, y)
        for w in root.iter('way'):
            refs = [q.get('ref') for q in w.findall('nd')]
            pts = [osm.nodes[q] for q in refs if q in osm.nodes]
            old = osm.ways.get(w.get('id'))
            osm.ways[w.get('id')] = dict(refs=refs, pts=pts, tags=old['tags'] if old else {k.get('k'): k.get('v') for k in w.findall('tag')},
                                         closed=len(refs) > 3 and refs[0] == refs[-1] and len(pts) == len(refs))
        done.append(rid)
    return done


def terminals(ctx):
    """Candidate terminal land polygons [(key, Polygon, tags, evidence)]: tagged port areas; landuse=industrial next to
    deep water; clusters of mapped quay cranes. Overlapping candidates are merged."""
    if ctx.water is None:
        return []
    cands = []

    def tagged(t):
        ind_t = (t.get('industrial') or '').lower()
        return (t.get('landuse') == 'port' or ind_t in PORT_INDUSTRIAL or t.get('man_made') == 'container_terminal'
                or (t.get('harbour') in ('yes', 'port', 'terminal') and t.get('landuse') in ('industrial', 'port', None)))
    for key, poly, t in ctx.osm.area_features(tagged):
        cands.append([poly, dict(t), {'tagged': key}])
    near = ctx.water.buffer(40)
    for key, poly, t in ctx.osm.area_features(lambda t: t.get('landuse') == 'industrial' and not tagged(t)):
        if poly.area < 30000 or not poly.intersects(near):
            continue
        edge = poly.exterior.intersection(ctx.water.buffer(30))
        if edge.length >= 150:
            cands.append([poly, dict(t), {'industrial_waterfront': key}])
    sts = [g for _, g, _, kind in ctx.cranes if kind in ('sts', 'berth')]
    if len(sts) >= 2:
        hull = unary_union([g.buffer(260) for g in sts])
        for part_ in getattr(hull, 'geoms', [hull]):
            if not any(c[0].intersects(part_) for c in cands):
                cands.append([part_, {}, {'crane_cluster': len([g for g in sts if g.intersects(part_)])}])
    # merge overlapping candidates
    merged = []
    for poly, t, ev in sorted(cands, key=lambda c: -c[0].area):
        for m in merged:
            if m[0].intersection(poly).area > .3 * min(m[0].area, poly.area):
                m[0] = m[0].union(poly); m[2].update(ev); m[1] = {**t, **m[1]}
                break
        else:
            merged.append([poly, t, dict(ev)])
    out = []
    for i, (poly, t, ev) in enumerate(merged):
        land = poly.union(unary_union([g for g in getattr(ctx.berth_piers, 'geoms', [ctx.berth_piers]) if g.intersects(poly.buffer(15))] or [Polygon()]))
        land = land.intersection(ctx.bounds).difference(ctx.water).buffer(0)
        if land.is_empty or land.area < 8000:
            continue
        if land.geom_type == 'MultiPolygon':
            land = unary_union([g for g in land.geoms if g.area > 2000])
        key = ev.get('tagged') or ev.get('industrial_waterfront') or f'cluster/{i}'
        out.append((key, land, t, ev))
    return out


# --------------------------------------------------------------------------------------------- 2 quay runs


def straight_runs(line, max_turn_deg=10., max_dev=4., min_len=100.):
    """Split a polyline into straight runs: a run grows while every vertex stays within max_dev of its chord and the
    chord direction changes less than max_turn_deg. Returns [LineString] of runs >= min_len."""
    pts = list(line.coords)
    runs, i = [], 0
    while i < len(pts) - 1:
        j = i + 1
        while j + 1 < len(pts):
            a, b = np.array(pts[i]), np.array(pts[j + 1])
            d = b - a; L = np.linalg.norm(d)
            if L < 1e-6:
                j += 1; continue
            n = np.array([-d[1], d[0]]) / L
            dev = max(abs(float(np.dot(np.array(p) - a, n))) for p in pts[i:j + 2])
            a0 = math.atan2(pts[j][1] - pts[i][1], pts[j][0] - pts[i][0]); a1 = math.atan2(d[1], d[0])
            turn = abs((math.degrees(a1 - a0) + 180) % 360 - 180)
            if dev > max_dev or turn > max_turn_deg:
                break
            j += 1
        seg = LineString([pts[i], pts[j]])
        if seg.length >= min_len:
            runs.append(seg)
        i = j
    return runs


def quay_runs(ctx, key, land):
    """Water-facing straight edges of a terminal: [{line, ang, side, depth, length}] (side = +1 when the water is on
    the left of the run direction)."""
    edge = ctx.water.boundary.intersection(land.buffer(35))
    # water polygons clipped at the scene square are not quays; neither are edges under bridges
    edge = edge.difference(ctx.c.bounds.exterior.buffer(15)).difference(ctx.bridges)
    lines = [g for g in getattr(edge, 'geoms', [edge]) if g.geom_type in ('LineString', 'MultiLineString')]
    flat = []
    for g in lines:
        flat += list(getattr(g, 'geoms', [g]))
    if not flat:
        return []
    merged = linemerge(MultiLineString(flat)) if len(flat) > 1 else flat[0]
    out = []
    for ln in getattr(merged, 'geoms', [merged]):
        ln = ln.simplify(2.0)
        for run in straight_runs(ln):
            (x0, y0), (x1, y1) = run.coords[0], run.coords[-1]
            ang = math.atan2(y1 - y0, x1 - x0); nx, ny = -math.sin(ang), math.cos(ang)
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            left = ctx.water.contains(Point(mx + nx * 20, my + ny * 20)); right = ctx.water.contains(Point(mx - nx * 20, my - ny * 20))
            if left == right:
                continue
            side = 1 if left else -1
            # trim to the stretch backed by terminal land (the search buffer reaches 35 m past the terminal ends)
            ss = np.arange(0., run.length + .1, 5.)
            q = np.array([run.interpolate(v).coords[0] for v in ss])
            back = shapely.contains_xy(land.buffer(3), q[:, 0] - side * nx * 25, q[:, 1] - side * ny * 25)
            if not back.any():
                continue
            best, cur = (0, -1), None
            for k, ok in enumerate(back):
                if ok and cur is None:
                    cur = k
                if (not ok or k == len(back) - 1) and cur is not None:
                    end = k if ok else k - 1
                    if end - cur > best[1] - best[0]:
                        best = (cur, end)
                    cur = None
            run = substring(run, ss[best[0]], ss[best[1]])
            if run.length < 100:
                continue
            (x0, y0), (x1, y1) = run.coords[0], run.coords[-1]
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            s = np.linspace(10, run.length - 10, max(3, int(run.length // 20)))
            pts = np.array([run.interpolate(v).coords[0] for v in s])
            probe = np.concatenate([pts + side * np.array([nx, ny]) * d for d in (15, 30, 45)])
            dep = ctx.depth(probe)
            inw = shapely.contains_xy(ctx.water, probe[:, 0], probe[:, 1]).mean()
            if inw < .4:
                continue            # not open water in front (narrow slip / mapped water sliver)
            # the land behind must be the terminal (not a thin breakwater / pier finger)
            behind = np.array([[p[0] - side * nx * 40, p[1] - side * ny * 40] for p in pts])
            if shapely.contains_xy(land.buffer(5), behind[:, 0], behind[:, 1]).mean() < .5:
                continue
            out.append(dict(line=run, ang=ang, side=side, depth=None if not np.isfinite(dep) else round(dep, 1),
                            depth_source='bathymetry' if np.isfinite(dep) else 'prior', length=round(run.length, 1)))
    return out


# --------------------------------------------------------------------------------------------- 3 classify


def classify(ctx, key, land, tags, ev, runs):
    txt = tag_text(tags)
    sts = [g for _, g, _, k in ctx.cranes if k in ('sts', 'berth') and g.distance(land) < 80]
    quay_len = sum(r['length'] for r in runs if r['depth'] is None or r['depth'] >= 4)
    measured = [r['depth'] for r in runs if r['depth'] is not None]
    deep = max(measured) if measured else None     # None: no bathymetry (depth priors apply)
    tanks = sum(1 for _, g, t in ctx.osm.area_features(lambda t: t.get('man_made') in ('storage_tank', 'tank') or t.get('building') in ('storage_tank', 'tank'))
                if land.buffer(5).contains(g.centroid))
    silos = sum(1 for _, g, t in ctx.osm.area_features(lambda t: t.get('man_made') in ('silo', 'bunker_silo') or t.get('building') == 'silo')
                if land.buffer(30).contains(g.centroid))
    bcov = sum(ctx.c.blds[i][0].intersection(land).area for i in ctx.c.buildings_near(land)) / max(land.area, 1)
    stack = None
    if ctx.c.ndsm.ok:
        v = []
        free = land.difference(unary_union([ctx.c.blds[i][0].buffer(3) for i in ctx.c.buildings_near(land)] or [Polygon()]))
        for q in (25, 50, 75):
            v.append(ctx.c.ndsm.stat(free, q, 50))
        if v[1] is not None:
            stack = dict(p25=round(v[0], 2), p50=round(v[1], 2), p75=round(v[2], 2))
    colour = None
    if ctx.c.img.ok and ctx.c.img.px <= 2.5 and land.area < 4e6:
        w = ctx.c.img.window(land.buffer(-10))
        if w is not None:
            lin, mask = w; c = lin[mask]
            if len(c) > 400:
                sat = (c.max(1) - c.min(1)) / np.maximum(c.max(1), 1e-3)
                colour = round(float(np.percentile(sat, 90)), 3)
    s = dict(container=0., dry_bulk=0., liquid_bulk=0., general=0.)
    s['container'] += 3 * min(len(sts), 3) + (4 if 'container' in txt else 0) + (1 if 'tagged' in ev else 0)
    if stack and stack['p75'] and 2.2 <= stack['p75'] <= 16 and bcov < .25:
        s['container'] += 2
    if colour is not None and colour > .38:
        s['container'] += 1
    if land.area >= 8e4 and quay_len >= 250 and (deep is None or deep >= 10) and bcov < .15:
        s['container'] += 1.5
    s['liquid_bulk'] += .8 * min(tanks, 5) + (4 if (tags.get('industrial') == 'oil' or any(w in txt for w in ('oil', 'petrol', 'tanker', 'lng', 'fuel'))) else 0)
    s['dry_bulk'] += 1.5 * min(silos, 4) + (4 if any(w in txt for w in ('bulk', 'grain', 'cement', 'concrete', 'coal', ' ore', 'aggregate', 'gravel',
                                                                          'sand', 'scrap', 'steel', 'salt', 'potash', 'fertili')) else 0)
    s['general'] += 1.5 + (2 if quay_len >= 80 and (deep is None or deep >= 4) else 0)
    if any(w in txt for w in ('cruise', 'ferry', 'marina', 'yacht', 'fish')) or tags.get('leisure') == 'marina':
        for k in s:
            s[k] -= 3
    # specific cargo types need positive evidence; general cargo (barges, coasters, supply vessels) is the fallback
    bulk = max(('dry_bulk', 'liquid_bulk'), key=s.get)
    if s['container'] >= 2.5 and s['container'] >= s[bulk]:
        kind = 'container'
    elif s[bulk] >= 3:
        kind = bulk
    else:
        kind = 'general'
    if quay_len < 80 or (deep is not None and deep < 3):
        kind = 'none'
    return kind, dict(scores={k: round(v, 2) for k, v in s.items()}, mapped_quay_cranes=len(sts), quay_m=round(quay_len), max_depth_m=deep,
                      tanks=tanks, silos=silos, building_cover=round(bcov, 3), ndsm_stack=stack, imagery_colourfulness=colour)


# --------------------------------------------------------------------------------------------- 4 berths


BERTH_M = dict(container=330., dry_bulk=250., liquid_bulk=260., general=140.)


def run_depth(run, kind):
    return run['depth'] if run['depth'] is not None else DEPTH_PRIOR.get(kind, 5.)


def berths(run, kind):
    L = run['length']; nominal = BERTH_M.get(kind, 150.)
    n = max(1, int(round(L / nominal))) if L >= .55 * nominal else 0
    if n == 0:
        return []
    bl = L / n
    return [(i * bl, (i + 1) * bl) for i in range(n)]


# --------------------------------------------------------------------------------------------- 5 ships


SHIP_FOR = {
    'container': [('CommercialContainerShip', 1.0)],
    'dry_bulk': [('CommercialBulkCarrier', .8), ('CommercialCoaster', .2)],
    'liquid_bulk': [('CommercialTanker', .85), ('CommercialCoaster', .15)],
    'general': [('CommercialBarge', .45), ('CommercialCoaster', .3), ('CommercialSupplyVessel', .25)],
}
OCCUPANCY = dict(container=.62, dry_bulk=.5, liquid_bulk=.45, general=.5)
SHIP_SUBTYPE = {'CommercialContainerShip': 'container_ship', 'CommercialBulkCarrier': 'bulk_carrier', 'CommercialTanker': 'tanker',
                'CommercialCoaster': 'general_cargo', 'CommercialBarge': 'barge', 'CommercialTug': 'tug', 'CommercialSupplyVessel': 'supply_vessel'}


def ship_fits(ctx, fp, clear=8.):
    if not fp.within(ctx.bounds) or fp.difference(ctx.water).area > .004 * fp.area + 2.:
        return False
    if fp.intersects(ctx.bridges) or fp.buffer(-1.).intersects(ctx.piers):
        return False
    return not any(fp.intersects(q.buffer(clear)) for q in ctx.ships_fp)


def place_vessel(ctx, model, run, s_mid, scale, key, ident, bow_flip, gap=FENDER_GAP, outboard=0.):
    """Vessel along a quay run at arc length s_mid (centre), scale s; returns the object or None."""
    m = ctx.fleet[model]; Lh, B = m['length_m'] * scale, m['beam_m'] * scale
    line, ang, side = run['line'], run['ang'], run['side']
    nx, ny = -math.sin(ang) * side, math.cos(ang) * side
    p = line.interpolate(s_mid)
    off = gap + B / 2 + outboard
    x, y = p.x + nx * off, p.y + ny * off
    fp = rect(x, y, ang, Lh, B)
    if not ship_fits(ctx, fp, clear=2.5 if outboard else 8.):
        return None
    lv, tidal = ctx.water_level(x, y)
    if lv is None:
        return None
    # keel clearance against the DEM / bathymetry under the hull
    depth = None
    if ctx.measured_depth:
        hull = np.array([from_local(u, v, x, y, ang) for u in np.linspace(-Lh * .4, Lh * .4, 7) for v in (-B * .3, 0, B * .3)])
        depth = float(np.percentile(lv - ctx.dem(hull), 10))
        if depth < m['draft_m'] * scale + 1.0:
            return None
    yaw = math.degrees(ang) + (180. if bow_flip else 0.)
    path = m['parts']['Body']['path']; name = path.rsplit('/', 1)[1]
    o = obj('ship', SHIP_SUBTYPE.get(model, 'ship'), x, y, yaw, 'abs', ident=ident, z=r3(lv), attr=f'subtype={SHIP_SUBTYPE.get(model, "ship")}',
            model=model, length_m=r3(Lh), beam_m=r3(B), draft_m=r3(m['draft_m'] * scale), scale=r3(scale),
            depth_m=r3(depth) if depth is not None else None, depth_source='bathymetry' if depth is not None else 'prior')
    if tidal:
        o['tide_follow'] = True
    o['parts'].append(part(f'ship:{model}', sx=scale, sy=scale, sz=scale))
    ctx.ships_fp.append(fp); ctx.add(o)
    return o


def ships(ctx, term):
    kind, key = term['kind'], term['key']
    out = []
    for ri, run in enumerate(term['runs']):
        D = run_depth(run, kind)
        if D < 3:
            continue
        for bi, (s0, s1) in enumerate(berths(run, kind)):
            bk = (key, ri, bi)
            if ctx.u(*bk, 'occupied') > OCCUPANCY.get(kind, .5):
                continue
            model = weighted(SHIP_FOR[kind], ctx.seed, *bk, 'model')
            if model not in ctx.fleet:
                continue
            m = ctx.fleet[model]; bl = s1 - s0
            smax = min(1.45, (bl - 30) / m['length_m'], (D - 1.0) / m['draft_m'])
            if model == 'CommercialContainerShip':
                smax = min(smax, 1.25)     # STS boom (48 m) clears the superstructure
            if smax < .5:
                if kind != 'general' and 'CommercialCoaster' in ctx.fleet:
                    model, m = 'CommercialCoaster', ctx.fleet['CommercialCoaster']
                    smax = min(1.2, (bl - 20) / m['length_m'], (D - 1.0) / m['draft_m'])
                if smax < .5:
                    continue
            scale = max(.5, smax * (.72 + .28 * ctx.u(*bk, 'size')))
            flip = ctx.u(*bk, 'bow') < .5
            o = None
            for k, shift in enumerate((0, 20, -20, 45, -45, 70, -70)):
                sc = scale * (.92 ** (k // 2))
                if sc < .5:
                    break
                half = m['length_m'] * sc / 2
                sm = (s0 + s1) / 2 + shift + (ctx.u(*bk, 'jit') - .5) * max(0., bl - 2 * half - 20) * .5
                if sm - half < s0 - 5 or sm + half > s1 + 5:
                    continue
                o = place_vessel(ctx, model, run, sm, sc, key, f'ship/{key}/{ri}/{bi}', flip)
                if o:
                    o['berth'] = [ri, bi]; o['s_range'] = [r3(sm - half), r3(sm + half)]; out.append(o)
                    break
            # a tug alongside the bow or stern of some large ships (outboard side)
            if o and kind != 'general' and 'CommercialTug' in ctx.fleet and ctx.u(*bk, 'tug') < .3:
                end = 1 if ctx.u(*bk, 'tug_end') < .5 else -1
                s_tug = (o['s_range'][0] + o['s_range'][1]) / 2 + end * (o['length_m'] / 2 - 20)
                place_vessel(ctx, 'CommercialTug', run, s_tug, 1.0, key, f'tug/{key}/{ri}/{bi}', ctx.u(*bk, 'tug_bow') < .5,
                             outboard=o['beam_m'] + 6.)
    return out


# --------------------------------------------------------------------------------------------- 6 STS cranes


def sts_cranes(ctx, term, docked):
    """Quay cranes along the container quay runs. Mapped cranes first (position kept, orientation from the run), else
    one per 80-120 m of quay. Pose: working (boom lowered) over a docked container ship, else raised (80 %)."""
    key = term['key']
    idx = [i for i, r in enumerate(term['runs']) if run_depth(r, 'container') >= 8]
    runs = [term['runs'][i] for i in idx]
    if not runs:
        return 0
    colour = pick(CRANE_PAINT, ctx.seed, key, 'fleet')
    hscale_default = .9 + .12 * ctx.u(key, 'fleet_h')
    sites = []                      # (run index, arc length s, inland offset, height scale, mapped key)
    for ck, g, t, kind in ctx.cranes:
        if kind not in ('sts', 'berth'):
            continue
        for ri, run in enumerate(runs):
            if g.distance(run['line']) > 70:
                continue
            h = ind.num(t.get('height'), None)
            hs = float(np.clip(h / STS_RAISED_H, .7, 1.15)) if h else hscale_default
            if kind == 'sts':
                s = run['line'].project(g if g.geom_type == 'Point' else g.centroid)
                inland = max(G_STS + 2., g.distance(run['line']))
                sites.append((ri, s, inland, hs, ck))
            else:          # berth-long crane outline: cranes every ~ 95 m along it
                a = run['line'].project(Point(g.coords[0])); b = run['line'].project(Point(g.coords[-1]))
                for s in np.arange(min(a, b) + 30, max(a, b) - 25, 95.):
                    sites.append((ri, float(s), G_STS + 3., hs, ck))
            break
    mapped = bool(sites)
    if not mapped:
        for ri, run in enumerate(runs):
            spacing = 80 + 40 * ctx.u(key, ri, 'spacing')
            n = int((run['length'] - 60) // spacing) + 1
            if n < 1:
                continue
            start = (run['length'] - (n - 1) * spacing) / 2
            for k in range(n):
                if ctx.u(key, ri, k, 'present') < .1:
                    continue       # one crane away for maintenance / at another berth
                sites.append((ri, start + k * spacing + (ctx.u(key, ri, k, 'pos') - .5) * 12, G_STS + 3., hscale_default, None))
    sites.sort(key=lambda s: (s[0], s[1]))
    kept = []
    for st in sites:                # drop duplicates (crane area + node of the same crane)
        if kept and kept[-1][0] == st[0] and abs(kept[-1][1] - st[1]) < 24:
            continue
        kept.append(st)
    n = 0
    for i, (ri, s, inland, hs, ck) in enumerate(kept):
        run = runs[ri]; ang, side = run['ang'], run['side']
        p = run['line'].interpolate(min(max(s, 0), run['line'].length))
        nx, ny = -math.sin(ang) * side, math.cos(ang) * side          # toward the water
        x, y = p.x - nx * inland, p.y - ny * inland
        if not ctx.bounds.contains(Point(x, y)):
            continue
        # working when a docked container ship covers this position along the run
        ri_full = idx[ri]
        ship = next((o for o in docked if o.get('berth', [None])[0] == ri_full and o['kind'] == 'container_ship'
                     and o['s_range'][0] - 5 <= s <= o['s_range'][1] + 5), None)
        working = ship is not None and ctx.u(key, i, 'busy') < .85 or (ship is None and ctx.u(key, i, 'idle_down') < .2)
        # local -Y of the mesh is the water side: yaw so that local -Y points along (nx, ny)
        yaw = math.degrees(math.atan2(ny, nx)) + 90.
        o = obj('gantry_crane', 'sts_crane', x, y, yaw, 'ground', ident=f'sts/{key}/{i}', pose='working' if working else 'raised',
                mapped=ck, height_m=r3(STS_RAISED_H * hs))
        o['parts'].append(part('sts_working' if working else 'sts_raised', sx=hs, sy=hs, sz=hs, main=colour, trim=WHITE, w=.35))
        ctx.add(o); n += 1
    return n


# --------------------------------------------------------------------------------------------- 7 yard


def yard_system(ctx, term, free):
    """rtg / rmg / straddle: mapped yard-crane rails or gantry outlines -> rmg; nDSM stacks <= 8.5 m p75 -> straddle;
    else the regional prior (seeded per terminal)."""
    yard_cranes = [g for _, g, t, k in ctx.cranes if k == 'yard' and g.distance(term['land']) < 10]
    if any(g.geom_type == 'LineString' and g.length > 80 for g in yard_cranes):
        return 'rmg', 'mapped_yard_crane_rails'
    st = term['info'].get('ndsm_stack')
    if st and st['p75'] and st['p75'] <= 8.5:
        return 'straddle', 'ndsm_low_stacks'
    return weighted(YARD_PRIOR[ctx.region], ctx.seed, term['key'], 'yard_system'), f'regional_prior_{ctx.region}'


YARD = {   # rows per block, row pitch, block-to-block pitch across, max bays per block, cross aisle, tier range
    'rtg': dict(rows=6, across=25.9, bays=20, aisle=18., tiers=(3, 5)),
    'rmg': dict(rows=9, across=37.0, bays=24, aisle=20., tiers=(4, 5)),
    'straddle': dict(rows=1, across=4.25, bays=16, aisle=16., tiers=(1, 3)),
}


def yard_free(ctx, term):
    land = term['land']
    cut = []
    for run in term['runs']:      # quay apron: crane rails, under-crane lanes, hatch-cover stowage (to 62 m inland)
        ln, side = run['line'], run['side']
        nx, ny = -math.sin(run['ang']) * side, math.cos(run['ang']) * side
        a, b = ln.coords[0], ln.coords[-1]
        cut.append(Polygon([(a[0] + nx * 5, a[1] + ny * 5), (b[0] + nx * 5, b[1] + ny * 5), (b[0] - nx * 62, b[1] - ny * 62), (a[0] - nx * 62, a[1] - ny * 62)]).buffer(15))
    cut += [ctx.c.blds[i][0].buffer(7) for i in ctx.c.buildings_near(land)]
    for r in ctx.scene.get('roads') or []:
        t = r.get('tags') or {}
        try:
            ln = LineString([q[:2] for q in r['points']])
        except (KeyError, ValueError):
            continue
        if not ln.intersects(land.buffer(20)):
            continue
        w = float(r.get('width_m') or 6)
        cut.append(ln.buffer(w / 2 + (1.0 if t.get('highway') == 'service' else 3.0)))
    for _, g, t in ctx.osm.line_features(lambda t: t.get('railway') in ('rail', 'light_rail', 'tram', 'narrow_gauge', 'disused', 'preserved')):
        if g.intersects(land.buffer(10)):
            cut.append(g.buffer(3.5))
    for _, g, t in ctx.osm.area_features(lambda t: t.get('amenity') == 'parking' or t.get('man_made') in ('storage_tank', 'silo') or
                                         t.get('landuse') in ('grass', 'forest') or t.get('natural') in ('wood', 'scrub', 'water')):
        if g.intersects(land):
            cut.append(g.buffer(3))
    free = land.buffer(-8, join_style='mitre')
    if cut:
        free = free.difference(unary_union(cut))
    return free.buffer(0)


def container_paint(ctx, *key):
    c = weighted(CONTAINER_PAINT, ctx.seed, *key)
    k = .85 + .3 * ctx.u(*key, 'fade')      # sun fade / dirt per box
    return [min(1., v * k) for v in c]


def yard(ctx, term):
    """Container stack blocks + yard cranes + light masts inside the terminal's free yard."""
    key = term['key']
    free = yard_free(ctx, term)
    if free.is_empty or free.area < 3000:
        return dict(containers=0, yard_cranes=0, system=None)
    system, why = yard_system(ctx, term, free)
    cfg = YARD[system]
    runs = [r for r in term['runs'] if run_depth(r, 'container') >= 4] or term['runs']
    vx = sum(r['length'] * math.cos(2 * r['ang']) for r in runs); vy = sum(r['length'] * math.sin(2 * r['ang']) for r in runs)
    ang = .5 * math.atan2(vy, vx)
    c = free.centroid; cx, cy = c.x, c.y
    ring = np.array([to_local(x, y, cx, cy, ang) for x, y in (free.exterior.coords if free.geom_type == 'Polygon' else unary_union(free).convex_hull.exterior.coords)])
    u0, v0, u1, v1 = ring[:, 0].min(), ring[:, 1].min(), ring[:, 0].max(), ring[:, 1].max()
    fin = free.buffer(-.2)
    shapely.prepare(fin)
    rows = cfg['rows']; blk_len = cfg['bays'] * BAY
    t_lo, t_hi = cfg['tiers']
    nd = ctx.c.ndsm if ctx.c.ndsm.ok else None
    blocks = []      # (corner u, corner v, frame cx, cy, ang, bays, rows)
    # mapped stacking-crane runways (outline axis + width, or a track with crane:span / width): one block under each
    runway_cut = []
    if system == 'rmg':
        for ck, g, t, kind in ctx.cranes:
            if kind != 'yard' or g.geom_type != 'LineString' or g.length < 80 or g.distance(term['land']) > 10:
                continue
            span = t.get('_W') or ind.num(t.get('crane:span'), None) or ind.num(t.get('width'), None) or 40.
            nr = int((span - 6.) // ROW)
            if nr < 2:
                continue
            (ax, ay), (bx, by) = g.coords[0], g.coords[-1]
            ra = math.atan2(by - ay, bx - ax); rcx, rcy = (ax + bx) / 2, (ay + by) / 2
            nb = int((g.length - 50.) // BAY)
            if nb >= 3:
                blocks.append((-nb * BAY / 2, -nr * ROW / 2, rcx, rcy, ra, nb, nr))
                runway_cut.append(rect(rcx, rcy, ra, g.length + 10, span + 8))
    gcx, gcy, gang = cx, cy, ang
    if runway_cut:
        fin = fin.difference(unary_union(runway_cut)).buffer(0)
        shapely.prepare(fin)
    v = v0 + 6
    lane_i = 0
    while v + rows * ROW < v1:
        u = u0 + 4
        while u + 3 * BAY < u1:
            blocks.append((u, v, cx, cy, ang, cfg['bays'], rows))
            u += blk_len + cfg['aisle']
        v += cfg['across'] if system != 'straddle' else ROW + 1.8
        lane_i += 1
        if system == 'straddle' and lane_i % 12 == 0:
            v += 18.            # driving lane after every 12 rows
        elif system != 'straddle' and lane_i % 4 == 0:
            v += 10.            # wider transfer road after every 4 blocks
    containers = 0; ycranes = 0
    fin_grid = fin
    fin_all = free.buffer(-.2); shapely.prepare(fin_all)
    for bi, (bu, bv, cx, cy, ang, nbays, rows) in enumerate(blocks):
        fin = fin_all if bi < len(runway_cut) else fin_grid
        bk = (key, 'blk', bi)
        target = t_lo + int((t_hi - t_lo + 1) * ctx.u(*bk, 'target'))
        empty_block = ctx.u(*bk, 'empty') < .06
        if empty_block:
            continue
        o = obj('shipping_container', 'container_block', *from_local(bu, bv, cx, cy, ang), math.degrees(ang), 'ground_each', ident=f'yard/{key}/{bi}')
        bays_used = []
        for bay in range(nbays):
            uc = bu + (bay + .5) * BAY
            if ctx.u(*bk, bay, 'baygap') < .04:
                continue
            for row in range(rows):
                vc = bv + (row + .5) * ROW
                corners = np.array([from_local(uc + du, vc + dv, cx, cy, ang) for du in (-BAY / 2, BAY / 2) for dv in (-ROW / 2, ROW / 2)])
                if not shapely.contains_xy(fin, corners[:, 0], corners[:, 1]).all():
                    continue
                sk = (*bk, bay, row)
                if nd is not None:
                    h = nd.stat(rect(*from_local(uc, vc, cx, cy, ang), ang, L40 - 1, W_ISO - .6), 75, 3)
                    tiers = int(np.clip(round((h or 0) / 2.7), 0, 6)) if h is not None else target
                else:
                    if ctx.u(*sk, 'empty') < .09:
                        continue
                    r = ctx.u(*sk, 'tiers')
                    tiers = target if r > .35 else max(1, target - 1 - int(2.2 * ctx.u(*sk, 'drop')))
                    tiers = min(6, tiers + (1 if ctx.u(*sk, 'extra') < .04 else 0))
                if tiers <= 0:
                    continue
                twenty = ctx.u(*sk, 'len') < .36
                hc = ctx.u(*sk, 'hc') < .55
                z = 0.
                for tr in range(tiers):
                    col = container_paint(ctx, *sk, tr)
                    trim = [.62 * q for q in col]
                    if twenty:
                        for half in (-1, 1):
                            o['parts'].append(part('container_20', uc + half * (L20 / 2 + .04) - bu, vc - bv, z, 0., main=col, trim=trim, w=.25 + .3 * ctx.u(*sk, tr, half, 'w')))
                        z += H_STD
                    else:
                        hh = H_HC if hc else H_STD
                        o['parts'].append(part('container_40', uc - bu, vc - bv, z, 0., sz=hh / H_HC, main=col, trim=trim, w=.25 + .3 * ctx.u(*sk, tr, 'w')))
                        z += hh
                containers += 2 * tiers if twenty else tiers
                bays_used.append(bay)
        if not o['parts']:
            continue
        # parts were laid out relative to the block corner (bu, bv): object xy is that corner
        ctx.add(o)
        # yard cranes over the block
        bays_used = sorted(set(bays_used))
        if system in ('rtg', 'rmg') and len(bays_used) >= 4:
            ncr = 1 + (1 if ctx.u(*bk, 'ncr') < (.35 if system == 'rtg' else .3) else 0)
            for k in range(ncr):
                bay = bays_used[int(ctx.u(*bk, 'crpos', k) * len(bays_used))]
                uc = bu + (bay + .5) * BAY; vc = bv + rows * ROW / 2 + (2.6 if system == 'rtg' else 0.)
                x, y = from_local(uc, vc, cx, cy, ang)
                yaw = math.degrees(ang)
                kind = 'rtg_crane' if system == 'rtg' else 'rmg_crane'
                yo = obj('yard_crane', kind, x, y, yaw, 'ground', ident=f'{kind}/{key}/{bi}/{k}')
                if system == 'rtg':
                    yo['parts'].append(part('crane_rtg', main=pick(CRANE_PAINT, ctx.seed, key, 'rtg'), trim=WHITE, w=.35))
                else:
                    yo['parts'].append(part('rmg', sy=(rows * ROW + 6) / 31., main=pick(CRANE_PAINT, ctx.seed, key, 'rmg'), trim=WHITE, w=.3))
                ctx.add(yo); ycranes += 1
        elif system == 'straddle' and len(bays_used) >= 3 and ctx.u(*bk, 'sc') < .22:
            bay = bays_used[int(ctx.u(*bk, 'scpos') * len(bays_used))]
            uc = bu + (bay + .5) * BAY; vc = bv + ROW / 2
            x, y = from_local(uc, vc, cx, cy, ang)
            yo = obj('yard_crane', 'straddle_carrier', x, y, math.degrees(ang), 'ground', ident=f'straddle/{key}/{bi}')
            yo['parts'].append(part('straddle', main=pick(CRANE_PAINT, ctx.seed, key, 'straddle'), trim=WHITE, w=.3))
            ctx.add(yo); ycranes += 1
    # high-mast lights on a ~110 m grid over the yard (on free ground between blocks)
    masts = 0
    taken = unary_union([rect(*from_local(bu + nb * BAY / 2, bv + nr * ROW / 2, fx, fy, fa), fa, nb * BAY + 2, nr * ROW + 2)
                         for bu, bv, fx, fy, fa, nb, nr in blocks]) if blocks else Polygon()
    cx, cy, ang = gcx, gcy, gang
    for uu in np.arange(u0 + 40, u1, 110.):
        for vv in np.arange(v0 + 30, v1, 110.):
            x, y = from_local(uu, vv, cx, cy, ang)
            for dx in (0, 8, -8, 16, -16):
                xx, yy = from_local(uu + dx, vv + dx * .5, cx, cy, ang)
                pt = Point(xx, yy)
                if term['land'].buffer(-6).contains(pt) and not taken.contains(pt) and not any(ctx.c.blds[i][0].contains(pt) for i in ctx.c.buildings_near(pt)):
                    lo = obj('street_light', 'yard_light_mast', xx, yy, 0., 'ground', ident=f'mast/{key}/{masts}')
                    lo['parts'].append(part('light_mast', main=GREY, trim=GREY, w=.2))
                    ctx.add(lo); masts += 1
                    break
    return dict(containers=containers, yard_cranes=ycranes, system=system, system_source=why, blocks=len(blocks), light_masts=masts,
                yard_m2=round(free.area))


# --------------------------------------------------------------------------------------------- generate


def industrial_suppress(scene, terms):
    """industrial_v1 crane / container objects inside a port_v1 terminal (they are drawn by port_v1 instead)."""
    iv = scene.get('industrial_v1') or {}
    if not iv or not terms:
        return []
    u = unary_union([t['land'].buffer(60) for t in terms if t['kind'] != 'none'])
    out = []
    for o in iv.get('objects') or []:
        if o.get('cls') not in ('crane', 'shipping_container'):
            continue
        a = math.radians(o.get('yaw', 0.))
        pts = [from_local(q[1], q[2], o['xy'][0], o['xy'][1], a) for q in o['parts']] or [o['xy']]
        if np.mean(shapely.contains_xy(u, [x for x, _ in pts], [y for _, y in pts])) >= .3:   # any object mostly in a terminal
            out.append(o['id'])
    return out


def meshes():
    if not ASSETS.exists():
        raise FileNotFoundError('port v1 assets are not authored (tools/run_author_port_v1.py)')
    a = json.loads(ASSETS.read_text(encoding='utf-8'))
    out = {k: v['mesh'] for k, v in a['meshes'].items()}
    ia, _ = ind.assets()
    for k in ('container_20', 'container_40', 'crane_rtg'):
        out[k] = ia[k]
    if FLEET.exists():
        for k, m in json.loads(FLEET.read_text(encoding='utf-8'))['models'].items():
            p = m['parts']['Body']['path']
            out[f'ship:{k}'] = f'{p}.{p.rsplit("/", 1)[1]}'
    return out, hashlib.sha256(ASSETS.read_bytes()).hexdigest()


def build(ctx):
    """Run the pipeline on a PortCtx: (terminals, counts); objects accumulate in ctx.objects."""
    ctx.cranes = mapped_cranes(ctx)
    terms = []
    for key, land, tags, ev in terminals(ctx):
        runs = quay_runs(ctx, key, land)
        kind, info = classify(ctx, key, land, tags, ev, runs)
        terms.append(dict(key=key, land=land, tags=tags, evidence=ev, runs=runs, kind=kind, info=info))
    counts = defaultdict(int)
    for t in terms:
        if t['kind'] == 'none':
            continue
        docked = ships(ctx, t)
        t['ships'] = len(docked)
        t['sts'] = sts_cranes(ctx, t, docked) if t['kind'] == 'container' else 0
        t['yard'] = yard(ctx, t) if t['kind'] == 'container' else None
        counts['terminals_' + t['kind']] += 1
    return terms, counts


def outline(g, n=200):
    ring = list((g if g.geom_type == 'Polygon' else g.convex_hull).exterior.coords)
    return [[r3(x), r3(y)] for x, y in ring[::max(1, len(ring) // n)]]


def generate(scene, seed=0):
    src = ind.source_path(scene); src_kind = 'scene_extract'; errors = []
    if src is None:
        src, _ = ind.overpass_extract(scene, errors); src_kind = 'overpass_industrial_extract'
    if src is None:
        return None, 'no OSM source extract for this scene and Overpass unavailable: %s' % errors
    osm = ind.Osm(src, float(scene['origin']['latitude']), float(scene['origin']['longitude']))
    completed = complete_relations(osm, float(scene['origin']['latitude']), float(scene['origin']['longitude']), errors)
    ctx = PortCtx(scene, osm, ind.Imagery(scene), seed)
    ctx.notes.append(dict(completed_relations=completed, errors=errors))
    if ctx.water is None:
        return None, 'no water in the scene'
    terms, counts = build(ctx)
    for o in ctx.objects:
        counts['class_' + o['cls']] += 1
        if o['cls'] == 'ship':
            counts['ship_' + o['kind']] += 1
        if o['cls'] in ('gantry_crane', 'yard_crane'):
            counts['crane_' + o['kind']] += 1
    counts['containers'] = sum((t.get('yard') or {}).get('containers', 0) for t in terms)
    counts['objects'] = len(ctx.objects); counts['parts'] = sum(len(o['parts']) for o in ctx.objects)
    mesh_map, asset_sha = meshes()
    used = sorted({p[0] for o in ctx.objects for p in o['parts']})
    missing = [m for m in used if m not in mesh_map]
    if missing:
        raise ValueError('port v1 meshes missing from the asset manifests: %s' % missing)
    out = dict(
        schema_version=SCHEMA, version=VERSION, generator='tools/prepare_port_v1.py', library='tools/port_v1.py',
        library_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seed=ctx.seed, region=ctx.region,
        assets='data/assets/port_v1/port_assets_v1.json', assets_sha256=asset_sha,
        osm_source=str(src.relative_to(ROOT)).replace('\\', '/') if str(src).startswith(str(ROOT)) else str(src),
        osm_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), osm_source_kind=src_kind,
        meshes={m: mesh_map[m] for m in used},
        part_layout=['mesh', 'dx', 'dy', 'dz', 'yaw', 'pitch', 'roll', 'sx', 'sy', 'sz', 'r', 'g', 'b', 'r2', 'g2', 'b2', 'w'],
        objects=ctx.objects,
        terminals=[dict(key=t['key'], kind=t['kind'], area_m2=round(t['land'].area), evidence=t['evidence'], info=t['info'],
                        ships=t.get('ships', 0), sts_cranes=t.get('sts', 0), yard=t.get('yard'),
                        outline=outline(t['land']),
                        quay_runs=[dict(a=[r3(v) for v in r['line'].coords[0]], b=[r3(v) for v in r['line'].coords[-1]], side=r['side'],
                                        depth_m=r['depth'], length_m=r['length'], berths=[[r3(a), r3(b)] for a, b in berths(r, t['kind'])] if t['kind'] != 'none' else [])
                                   for r in t['runs']]) for t in terms],
        industrial_suppress=industrial_suppress(scene, terms), notes=ctx.notes,
        counts=dict(sorted(counts.items())),
        limitations=['Terminal type, yard system, stack heights (without an nDSM), ship occupancy and vessel sizes are seeded priors from '
                     'generic evidence (tags, geometry, depth), not observations of the scene date.',
                     'Docked vessels are the generic commercial fleet hulls scaled uniformly to the berth (0.5-1.45 x); their deck '
                     'containers are part of the hull mesh.',
                     'Quay faces come from the water polygons; quays mapped only as land edges without water polygons are not detected.',
                     'Mooring lines, fenders, hatch covers, reefer racks, truck traffic and container handling motion are not modelled.'],
        license='Geometry derived from OpenStreetMap (ODbL-1.0, OpenStreetMap contributors); meshes original MIT procedural work.')
    return out, None
