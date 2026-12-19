"""MIT. Put real, labelled 3D objects back where imagery de-ghosting removed photographed ones (docs/IMAGERY_DEGHOST_V1.md).

    .venv/Scripts/python.exe tools/place_removed_objects_v1.py <scene> [...] [--dry-run] [--preview out.jpg]

Reads the scene's imagery_deghost_v1 object list (class, oriented footprint, major-axis bearing, context; groups with
an estimated member count; packed storage areas with their polygon and row direction) and writes scene key
`removed_objects_3d_v1` (scene_io_v1, key-scoped): static, deterministic placements of existing assets, drawn natively
by Source/TruthTracks/TruthRemovedObjects.cpp (instanced, tagged tt_label:<class>; labels_v1 gives each one a stable
instance / track id `static_<n>`; TT_EXPORT_STATIONARY=1 exports them as stationary tracks). Nothing is location
specific: models, sizes and orientations come from the removed object's own measurements, OSM geometry and catalogues.

  car / van / truck / bus   regional mix (tools/vehicle_mix_v2.py priors, data/assets/vehicles/ground_catalog_v2.json),
                            matched by length; seeded paint from the traffic v2 paint table; groups split into rows
                            along their axis; packed areas re-populated on a stall grid along the measured row direction.
                            Road context: only kerbside (outer band of the carriageway), never in driving lanes.
  aircraft                  data/assets/vehicles/fleet_catalog.json models of the civil airport-ops categories, matched
                            by max(span, length); nose direction from the nearest aeroway=parking_position / stand line
                            (nose at the terminal end), else nose toward the nearest building (nose-in stand).
  boat / ship / rows        fleet catalog boats (length match) and civilian large ships; moored rows split into berths
                            perpendicular to the row (pontoon) axis; placed at the local water level. Sailing hulls only
                            inside mapped marinas / mooring zones, no military boats; rows > 10 m deep outside marinas
                            (barge tiers) are left as water.
  train                     rolling stock v1 car meshes spaced along the removed train's axis.
Skips: footprints on buildings, within 3 m of industrial_v1 parked vehicles, outside the core terrain.
Road vehicles (parking fix, 2026-11-16): one body per place (whole-car detections first, then group members, lot
stalls, fragments; a body touching a kept one +0.3 m is dropped), never touching poles / lamps / furniture discs or the
parked cars of other layers (traffic v2 kerb parking, industrial lots), never on a path simulated traffic drives, never
in a travel lane (road surface on both flanks), never on a footway / plaza beside a street, kerbside cars parallel to the
street; sub-3 m blobs off-street are dropped; lot stalls need a vehicle body in the source photo (ASF residual), not
just the removal mask. `--check` verifies stored keys (no overlaps, key built by this generator).
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
KEY = 'removed_objects_3d_v1'
VERSION = 'removed_objects_3d_v1'
GROUND = ROOT / 'data/assets/vehicles/ground_catalog_v2.json'
FLEET = ROOT / 'data/assets/vehicles/fleet_catalog.json'
ROLLING = ROOT / 'data/assets/rolling_stock_v1/rolling_stock_assets_v1.json'
OPS = ROOT / 'data/airport_ops/airport_ops_v1.json'
PAINTS = [((.78, .79, .78), 35), ((.012, .013, .015), 19), ((.16, .17, .18), 19), ((.50, .51, .52), 8), ((.025, .07, .24), 8),
          ((.38, .018, .014), 7), ((.42, .33, .21), 2), ((.03, .11, .05), 1), ((.66, .42, .02), 1)]
CIVIL_SHIPS = ('CargoShip', 'Ship_CargoLoopo', 'Ship_Sundew', 'Ship_Roussen')     # merchant / civil service hulls
SAIL_BOATS = ('Ship_Tartane', 'Ship_Yacht')          # sailing hulls: marinas / mooring fields only
NO_BOATS = ('Ship_Swiftboat',)                       # military patrol boat: never as civil content
BODY_CLASS = {'sedan': 'car', 'hatchback': 'car', 'suv': 'car', 'pickup': 'car', 'taxi': 'car', 'van': 'van', 'minibus': 'van',
              'truck': 'truck', 'bus': 'bus', 'auto_rickshaw': 'car'}
STALL_W, STALL_L, AISLE = 2.6, 5.4, 6.5
STALL_W_CAR, STALL_L_CAR, AISLE_CAR = STALL_W, STALL_L, AISLE


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unit(*key):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, (VERSION,) + key)).encode()).digest()[:8], 'big') / 2 ** 64


def weighted(items, u):
    tot = sum(w for _, w in items) or 1.
    u *= tot
    for it, w in items:
        u -= w
        if u <= 0:
            return it
    return items[-1][0]


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


class Ctx:
    def __init__(self, scene):
        import shapely
        from shapely.geometry import LineString, Polygon
        self.scene = scene
        self.ground = json.loads(GROUND.read_text(encoding='utf-8'))['models']
        self.fleet = json.loads(FLEET.read_text(encoding='utf-8'))['models']
        self.rolling = json.loads(ROLLING.read_text(encoding='utf-8')) if ROLLING.exists() else None
        lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
        side = (scene.get('lanes_v1') or {}).get('driving_side') or 'right'
        import vehicle_mix_v2 as vm
        self.mix = vm.mix(lat, lon, side, 3.6)
        ops = json.loads(OPS.read_text(encoding='utf-8'))['categories']
        self.aircraft = sorted({m for c in ('airliner', 'regional', 'business', 'general_aviation') for m in ops[c]['models'] if m in self.fleet},
                               key=lambda m: max(self.fleet[m]['length_m'], self.fleet[m]['beam_m']))
        self.gear = {m: ops[c].get('gear_clearance_m', .5) for c in ops for m in ops[c]['models']}
        # buildings, stands, roads, industrial parked vehicles
        polys = []
        for b in scene.get('buildings') or []:
            fp = b.get('footprint')
            if fp and len(fp) >= 3:
                try:
                    g = shapely.make_valid(Polygon([p[:2] for p in fp]))
                    if not g.is_empty:
                        polys.append(g)
                except Exception:
                    pass
        self.bld = shapely.STRtree(polys) if polys else None
        self.bld_geoms = polys
        self.bld_cent = np.array([[g.centroid.x, g.centroid.y] for g in polys]) if polys else np.zeros((0, 2))
        self.roads = []
        for r in scene.get('roads') or []:
            pts = [p[:2] for p in r.get('points') or []]
            if len(pts) >= 2:
                self.roads.append((LineString(pts), float(r.get('width_m') or 6.)))
        self.road_tree = shapely.STRtree([r[0] for r in self.roads]) if self.roads else None
        self.parked = np.array([o['xy'] for o in (scene.get('industrial_v1') or {}).get('objects') or [] if o.get('kind') == 'parked_vehicle']).reshape(-1, 2)
        self.stands = self._stands()
        self.marina = self._marinas()
        t = scene['terrain']
        self.bounds = (t['west_m'] + 2, t['east_m'] - 2, t['south_m'] + 2, t['north_m'] - 2)
        self.water = self._water_levels()
        self._soft_surfaces(scene)
        self._kerb_obstacles(scene)
        self.ctxr = None
        dg = scene.get('imagery_deghost_v1') or {}
        if (dg.get('contexts') or {}).get('file') and (ROOT / dg['contexts']['file']).is_file():
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None
            self.ctxr = np.asarray(Image.open(ROOT / dg['contexts']['file']))
            e = dg['core']['extent_m']; H, W = self.ctxr.shape
            self.ctx_t = (e['west_m'], e['north_m'], (e['east_m'] - e['west_m']) / W, (e['north_m'] - e['south_m']) / H)
            self.maskr = np.asarray(Image.open(ROOT / dg['mask']['file']))

    def vehicle_evidence(self, poly, size_m=3.0, thr=.09):
        """Sampler (X, Y) -> 1 / 0 over a lot polygon: 1 where the source imagery (before de-ghosting) holds a compact body
        narrower than `size_m` that stands out from the paving - the grey alternating-sequential-filter residual the
        de-ghost detector uses (tools/imagery_deghost_v1.asf), max over the RGB channels. Cars in stalls light up; empty
        stalls, wide wall shadows, plaza paving do not (stall lines are thin and fall outside the stall core). None when
        the source imagery is not available (callers then use the removal mask)."""
        if not hasattr(self, '_src'):
            self._src = None
            dg = self.scene.get('imagery_deghost_v1') or {}
            src = (dg.get('source') or {}).get('file')
            if src and (ROOT / src).is_file():
                from PIL import Image
                Image.MAX_IMAGE_PIXELS = None
                A = np.asarray(Image.open(ROOT / src).convert('RGB'))
                e = dg['core']['extent_m']; H, W = A.shape[:2]
                self._src = (A, (e['west_m'], e['north_m'], (e['east_m'] - e['west_m']) / W, (e['north_m'] - e['south_m']) / H))
        if self._src is None:
            return None
        from imagery_deghost_v1 import asf
        A, (w, n, sx, sy) = self._src
        x0, y0, x1, y1 = poly.buffer(6.).bounds
        c0, c1 = max(0, int((x0 - w) / sx)), min(A.shape[1], int((x1 - w) / sx) + 1)
        r0, r1 = max(0, int((n - y1) / sy)), min(A.shape[0], int((n - y0) / sy) + 1)
        if c1 - c0 < 4 or r1 - r0 < 4:
            return None
        crop = A[r0:r1, c0:c1].astype(np.float32) / 255.
        k = max(3, int(round(size_m / sx)))
        res = np.max([np.abs(crop[..., i] - asf(crop[..., i], k)) for i in range(3)], axis=0)
        hit = res > thr

        def at(X, Y):
            c = np.clip(((np.asarray(X) - w) / sx).astype(int) - c0, 0, hit.shape[1] - 1)
            r = np.clip(((n - np.asarray(Y)) / sy).astype(int) - r0, 0, hit.shape[0] - 1)
            return hit[r, c].astype(float)
        return at

    def removed_at(self, X, Y):
        """1 where the imagery had a removed object at local (X, Y) arrays, else 0."""
        if self.ctxr is None:
            return np.ones(np.shape(X))
        w, n, sx, sy = self.ctx_t
        c = np.clip(((np.asarray(X) - w) / sx).astype(int), 0, self.maskr.shape[1] - 1); r = np.clip(((n - np.asarray(Y)) / sy).astype(int), 0, self.maskr.shape[0] - 1)
        return (self.maskr[r, c] > 0).astype(float)

    def ctx_share(self, poly, ids):
        """Share of a footprint's sample points on the given detection contexts (1 water, 2 aeroway, 3 runway, 4 parking,
        5 road, 6 rail, 7 paved yard)."""
        if self.ctxr is None:
            return 1.
        x0, y0, x1, y1 = poly.bounds
        xs = np.linspace(x0, x1, 7); ys = np.linspace(y0, y1, 7)
        from shapely import contains_xy
        X, Y = np.meshgrid(xs, ys); ins = contains_xy(poly, X, Y)
        if not ins.any():
            return 0.
        w, n, sx, sy = self.ctx_t
        c = np.clip(((X[ins] - w) / sx).astype(int), 0, self.ctxr.shape[1] - 1); r = np.clip(((n - Y[ins]) / sy).astype(int), 0, self.ctxr.shape[0] - 1)
        return float(np.isin(self.ctxr[r, c], ids).mean())

    def _osm(self):
        if not hasattr(self, '_osm_cache'):
            try:
                import imagery_deghost_v1 as dg
                self._osm_cache = dg.parse_osm(dg.osm_source_paths(self.scene), self.scene['origin'])
            except Exception:
                self._osm_cache = None
        return self._osm_cache

    def _marinas(self):
        """Union of mapped marina / mooring areas (leisure=marina, closed ways) and 25 m buffers of mapped piers / floating
        pontoons: where a removed 'ship' is almost always a moored row or a pier block of small boats."""
        import shapely
        from shapely.geometry import LineString, Polygon
        osm = self._osm(); gs = []
        ways = list((osm or {}).get('ways', {}).values())
        # Oil / chemical / cargo jetties are piers too: a pier inside industrial or port land use is a mooring zone only
        # when a mapped marina is within 150 m (a sailing hull at a tanker jetty was the visible error, Botlek v4b)
        marinas, industrial = [], []
        for t, c, closed in ways:
            try:
                if closed and len(c) >= 4 and t.get('leisure') == 'marina':
                    marinas.append(shapely.make_valid(Polygon(c)))
                elif closed and len(c) >= 4 and (t.get('landuse') in ('industrial', 'port', 'harbour') or t.get('industrial')):
                    industrial.append(shapely.make_valid(Polygon(c)))
            except Exception:
                pass
        near_marina = shapely.union_all(marinas).buffer(150.) if marinas else None
        industrial = shapely.union_all(industrial) if industrial else None
        for t, c, closed in ways:
            try:
                if t.get('leisure') == 'marina' and closed and len(c) >= 4:
                    gs.append(shapely.make_valid(Polygon(c)))
                elif t.get('man_made') == 'pier' or t.get('floating') == 'yes' or t.get('mooring'):
                    g = Polygon(c) if closed and len(c) >= 4 else LineString(c)
                    if (t.get('man_made') == 'pier' and not t.get('floating') and not t.get('mooring') and industrial is not None
                            and industrial.intersects(g) and not (near_marina is not None and near_marina.intersects(g))):
                        continue
                    gs.append(g.buffer(25.))
            except Exception:
                pass
        return shapely.union_all(gs) if gs else None

    def lot_kind(self, poly):
        """bus / truck / apron / car for a packed lot polygon from mapped context (OSM of the de-ghost extract)."""
        import shapely
        from shapely.geometry import Polygon, Point
        osm = self._osm() or {}
        for t, c, closed in osm.get('ways', {}).values():
            try:
                g = Polygon(c) if closed and len(c) >= 4 else None
                if g is None:
                    continue
                if t.get('amenity') == 'bus_station' and g.buffer(60.).intersects(poly):
                    return 'bus'
                if t.get('landuse') in ('port', 'harbour') and g.intersects(poly.centroid):
                    return 'truck'
                if t.get('aeroway') == 'apron' and g.intersects(poly.centroid):
                    return 'apron'
            except Exception:
                pass
        for xy, t in osm.get('nodes_tagged', []) if isinstance(osm.get('nodes_tagged'), list) else []:
            if t.get('amenity') == 'bus_station' and poly.distance(Point(xy[:2])) < 60:
                return 'bus'
        return 'car'

    def taxi_lines(self):
        """aeroway=taxiway / taxilane / runway centrelines (open ways) as point arrays (scene-local metres)."""
        if not hasattr(self, '_taxi'):
            osm = self._osm()
            self._taxi = [np.array(c, float)[:, :2] for t, c, closed in (osm or {}).get('ways', {}).values()
                          if t.get('aeroway') in ('taxiway', 'taxilane', 'runway') and not closed and len(c) >= 2]
        return self._taxi

    def _stands(self):
        """aeroway=parking_position / stand lines (nose end = the end nearer a building) as (point array, nose unit vec)."""
        out = []
        osm = self._osm()
        if osm is None:
            return out
        for wid, (t, c, closed) in osm['ways'].items():
            if t.get('aeroway') in ('parking_position', 'stand') and len(c) >= 2 and not closed:
                a, b = np.array(c[0]), np.array(c[-1])
                if len(self.bld_cent):
                    da = np.min(np.linalg.norm(self.bld_cent - a, axis=1)); db = np.min(np.linalg.norm(self.bld_cent - b, axis=1))
                    nose, tail = (a, b) if da < db else (b, a)
                else:
                    nose, tail = b, a
                v = nose - tail; n = np.linalg.norm(v)
                if n > 1:
                    out.append((np.array(c), v / n))
        return out

    SOFT_TAGS = {'natural': ('beach', 'sand', 'scrub', 'wood', 'grassland', 'heath', 'wetland', 'water', 'shingle'),
                 'landuse': ('grass', 'flowerbed', 'forest', 'meadow', 'village_green', 'recreation_ground', 'cemetery', 'allotments'),
                 'leisure': ('park', 'garden', 'pitch', 'playground', 'nature_reserve', 'golf_course', 'dog_park')}

    def _soft_surfaces(self, scene):
        """Where a parked road vehicle cannot stand: the rendered ground cover (ground_materials mask: grass / soil / sand
        weights, the same layer the Unreal ground shader draws) and mapped soft land cover (beach, lawns, parks, pitches...)."""
        import shapely
        from shapely.geometry import Polygon
        polys = []
        for l in scene.get('landcover') or []:
            t = l.get('tags') or {}; fp = l.get('footprint')
            if fp and len(fp) >= 3 and any(t.get(k) in v for k, v in self.SOFT_TAGS.items()):
                try:
                    g = shapely.make_valid(Polygon([q[:2] for q in fp]))
                    if not g.is_empty:
                        polys.append(g)
                except Exception:
                    pass
        self.soft = polys; self.soft_tree = shapely.STRtree(polys) if polys else None
        self.gm = None
        gm = scene.get('ground_materials') or {}
        if gm.get('mask_file') and (ROOT / gm['mask_file']).is_file():
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None
            self.gm = np.asarray(Image.open(ROOT / gm['mask_file'])).astype(np.float32) / 255.
            e = gm['extent_m']; H, W = self.gm.shape[:2]
            self.gm_t = (e['west_m'], e['north_m'], (e['east_m'] - e['west_m']) / W, (e['north_m'] - e['south_m']) / H)

    def _kerb_obstacles(self, scene):
        """What a re-populated road vehicle must not touch besides other re-populated vehicles: poles / furniture discs
        (street_furniture_v1 obstacles, street_lighting fixtures, utility poles) as (x, y, r) and the bodies of other
        parked vehicles drawn by other layers (traffic v2 OSM kerb parking = parked lane_traffic_v1 trips, industrial_v1
        lot cars) as polygons."""
        import struct
        import shapely
        from shapely.geometry import Polygon
        disc = []
        sf = scene.get('street_furniture_v1') or {}
        fields = sf.get('obstacle_fields') or ['x', 'y', 'r']
        for o in sf.get('obstacles') or []:
            d = dict(zip(fields, o))
            disc.append((float(d.get('x', 0.)), float(d.get('y', 0.)), max(.15, float(d.get('r', .2)))))
        for f in (scene.get('street_lighting') or {}).get('fixtures') or []:
            p = f.get('position') or []
            if len(p) >= 2:
                disc.append((float(p[0]), float(p[1]), .2))
        for p in (scene.get('utilities') or {}).get('poles') or []:
            q = p.get('position') if isinstance(p, dict) else p
            if q is not None and len(q) >= 2:
                disc.append((float(q[0]), float(q[1]), .25))
        self.obst = np.array(disc, float).reshape(-1, 3)
        self.obst_tree = None
        if len(self.obst):
            from scipy.spatial import cKDTree
            self.obst_tree = cKDTree(self.obst[:, :2])

        def rect(x, y, yaw, L, W):
            c, s = math.cos(yaw), math.sin(yaw)
            return Polygon([(x + a * L / 2 * c - b * W / 2 * s, y + a * L / 2 * s + b * W / 2 * c) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
        bodies, lanes = [], []
        from shapely.geometry import LineString
        for o in (scene.get('industrial_v1') or {}).get('objects') or []:
            if o.get('kind') == 'parked_vehicle' and o.get('xy'):
                L, W = float(o.get('length_m') or 4.8), float(o.get('width_m') or 2.0)
                bodies.append(rect(o['xy'][0], o['xy'][1], math.radians(float(o.get('yaw') or 0.)), L, W))
        lt = scene.get('lane_traffic_v1') or {}
        rows = lt.get('vehicles') or []
        if rows and lt.get('file') and (ROOT / lt['file']).is_file():   # parked bodies + moving paths
            b = (ROOT / lt['file']).read_bytes(); off = 0
            magic, ver, n, ticks, dt = struct.unpack_from('<4sIIId', b, off); off += struct.calcsize('<4sIIId')
            if magic == b'TTL1' and n == len(rows):
                for r in rows:
                    m, = struct.unpack_from('<I', b, off); off += 4
                    P = np.frombuffer(b, '<f8', m * 3, off).reshape(m, 3); off += m * 24
                    SV = np.frombuffer(b, '<f8', ticks * 2, off).reshape(ticks, 2); off += ticks * 16
                    if not r.get('parked'):
                        if m > 1:
                            lanes.append(LineString(P[:, :2]))
                        continue
                    if m < 1:
                        continue
                    s0 = float(SV[:, 0][SV[:, 0] >= 0][0]) if (SV[:, 0] >= 0).any() else 0.
                    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))] if m > 1 else np.zeros(1)
                    x, y = np.interp(s0, S, P[:, 0]), np.interp(s0, S, P[:, 1])
                    yaw = math.atan2(P[-1, 1] - P[0, 1], P[-1, 0] - P[0, 0]) if m > 1 else 0.
                    bodies.append(rect(x, y, yaw, float(r.get('length_m') or 4.7), float(r.get('width_m') or 1.9)))
        self.other_bodies = bodies
        self.other_tree = shapely.STRtree(bodies) if bodies else None
        # where simulated traffic drives: the paths of the moving lane_traffic_v1 trips (lanes and junction connectors)
        self.lanes = lanes
        self.lane_tree = shapely.STRtree(lanes) if lanes else None

    def kerb_edge(self, x, y, yaw_deg, width):
        """True when a vehicle on the carriageway stands at its edge: on one side, 0.6-2.4 m beyond its flank, the detection
        context (imagery-aligned road surface) ends - a parking lane / kerb. A vehicle with road on both sides stands in a
        travel lane (queued or moving traffic in the photo), which lane traffic owns. None without a context raster."""
        if self.ctxr is None:
            return None
        a = math.radians(yaw_deg); nx, ny = -math.sin(a), math.cos(a)
        w, n, sx, sy = self.ctx_t
        for side in (1, -1):
            d = width / 2 + np.array([.6, 1.2, 1.8, 2.4])
            for along in (-1.2, 0., 1.2):
                X = x + side * nx * d + math.cos(a) * along; Y = y + side * ny * d + math.sin(a) * along
                c = np.clip(((X - w) / sx).astype(int), 0, self.ctxr.shape[1] - 1); r = np.clip(((n - Y) / sy).astype(int), 0, self.ctxr.shape[0] - 1)
                if (self.ctxr[r, c] != 5).sum() >= 2:
                    return True
        return False

    def on_asphalt(self, x, y, yaw_deg, L, W):
        """True when the body footprint (corners at 0.45 L / 0.45 W and edge mid-points) lies on the rendered carriageway
        (road_surfaces asphalt mesh - the same surface the native vehicle support samples). The rendered road is built
        from mapped widths and can be narrower than the photographed street, so a car at the photographed kerb can stand
        on the rendered footway. None without a road mesh."""
        if not hasattr(self, '_asph'):
            self._asph = None
            mesh = (self.scene.get('road_surfaces') or {}).get('asphalt')
            if mesh and mesh.get('vertices'):
                from lane_traffic_v1 import AsphaltSampler
                self._asph = AsphaltSampler(mesh)
        if self._asph is None:
            return None
        a = math.radians(yaw_deg); f = np.array([math.cos(a), math.sin(a)]); n = np.array([-f[1], f[0]])
        for u, v in ((.45, .45), (.45, -.45), (-.45, .45), (-.45, -.45), (0, .45), (0, -.45), (.45, 0), (-.45, 0)):
            q = np.array([x, y]) + f * u * L + n * v * W
            if self._asph.at(q[0], q[1], 0.) is None:
                return False
        return True

    def in_lane(self, poly, half_width=1.5):
        """True when a footprint reaches into a path that simulated traffic drives (path +- half a lane). None when the
        scene has no lane traffic (the caller falls back to the mapped-road kerb band)."""
        if self.lane_tree is None:
            return None
        return any(self.lanes[i].distance(poly) < half_width for i in self.lane_tree.query(poly.buffer(half_width)))

    def blocked(self, poly, clear=.3):
        """True when a vehicle footprint (plus `clear` m) touches a pole / furniture disc or another layer's parked vehicle."""
        g = poly.buffer(clear)
        if self.obst_tree is not None:
            c = poly.centroid; R = math.sqrt(poly.area) * 2 + 1.
            for i in self.obst_tree.query_ball_point([c.x, c.y], R):
                x, y, r = self.obst[i]
                if g.distance(__import__('shapely').geometry.Point(x, y)) < r:
                    return 'obstacle'
        if self.other_tree is not None and any(self.other_bodies[i].intersects(g) for i in self.other_tree.query(g)):
            return 'other_parked_vehicle'
        return None

    def unpaved_share(self, poly):
        """Share of a footprint on rendered grass / sand (ground_materials), 0..1."""
        if self.gm is None or self.gm.ndim != 3:
            return 0.
        x0, y0, x1, y1 = poly.bounds
        from shapely import contains_xy
        X, Y = np.meshgrid(np.linspace(x0, x1, 7), np.linspace(y0, y1, 7)); ins = contains_xy(poly, X, Y)
        if not ins.any():
            return 0.
        w, n, sx, sy = self.gm_t
        c = np.clip(((X[ins] - w) / sx).astype(int), 0, self.gm.shape[1] - 1); r = np.clip(((n - Y[ins]) / sy).astype(int), 0, self.gm.shape[0] - 1)
        return float(np.clip(self.gm[r, c, 0] + self.gm[r, c, 2], 0, 1).mean())

    def on_soft(self, poly):
        if self.soft_tree is None:
            return False
        return any(self.soft[i].intersection(poly).area > .3 * poly.area for i in self.soft_tree.query(poly))

    def road_yaw(self, x, y):
        """Bearing (deg, our yaw convention: atan2(dy, dx)) of the nearest road centreline at (x, y), or None."""
        if self.road_tree is None:
            return None
        from shapely.geometry import Point
        p = Point(x, y); idx = self.road_tree.query(p.buffer(15.))
        if not len(idx):
            return None
        ln = self.roads[min(idx, key=lambda i: self.roads[i][0].distance(p))][0]
        s = ln.project(p); a = ln.interpolate(max(0., s - 1.)); b = ln.interpolate(min(ln.length, s + 1.))
        return math.degrees(math.atan2(b.y - a.y, b.x - a.x))

    def _water_levels(self):
        """(xy array, z array) samples of rendered water surface levels (local metres): sea surface + inland bodies."""
        xy, z = [], []
        ws = self.scene.get('water_surfaces') or {}
        v = np.asarray(ws.get('vertices') or [], float).reshape(-1, 3)
        if len(v):
            step = max(1, len(v) // 4000); xy.append(v[::step, :2]); z.append(v[::step, 2])
        self.n_coastal = sum(len(a) for a in xy)
        for b in (self.scene.get('inland_water') or {}).get('bodies') or []:
            lvl = b.get('level_m', b.get('surface_m'))
            for r in b.get('regions') or []:
                ex = np.asarray(r.get('exterior') or [], float).reshape(-1, 2) if r.get('exterior') else None
                if ex is not None and len(ex) and lvl is not None:
                    xy.append(ex); z.append(np.full(len(ex), float(lvl)))
        if not xy:
            return None
        from scipy.spatial import cKDTree
        X = np.concatenate(xy); Z = np.concatenate(z)
        return cKDTree(X), Z

    def water_z(self, x, y):
        self.last_tidal = True
        if self.water is not None:
            d, i = self.water[0].query([x, y])
            if d < 400:
                self.last_tidal = i < getattr(self, 'n_coastal', 0)
                return float(self.water[1][i])
        # marine water rendered by the surroundings ring (coast unresolved in the core extract): its mapped level
        c = self.scene.get('coast') or {}
        if c.get('water_surface_local_m') is not None:
            return float(c['water_surface_local_m'])
        return None

    def on_building(self, poly):
        if self.bld is None:
            return False
        for i in self.bld.query(poly):
            if self.bld_geoms[i].intersection(poly).area > .3 * poly.area:
                return True
        return False

    def near_parked(self, x, y, r=3.):
        return len(self.parked) and float(np.min(np.hypot(self.parked[:, 0] - x, self.parked[:, 1] - y))) < r

    def kerbside(self, x, y, length):
        """True when (x, y) lies in the outer 3 m band of the nearest carriageway (parked cars, not driving lanes)."""
        if self.road_tree is None:
            return False
        from shapely.geometry import Point
        p = Point(x, y)
        idx = self.road_tree.query(p.buffer(15.))
        if not len(idx):
            return False
        best = min(idx, key=lambda i: self.roads[i][0].distance(p))
        ln, w = self.roads[best]
        d = ln.distance(p)
        # parking lane, not driving lanes or sidewalk: detections cluster 0..2 m beyond the mapped edge (OSM widths are
        # often the 7.4 m default, narrower than real streets), lane centres sit ~w/2 inside it, sidewalks beyond +3 m
        return w / 2 - 1.8 <= d <= w / 2 + 2.8

    def inside(self, x, y):
        return self.bounds[0] < x < self.bounds[1] and self.bounds[2] < y < self.bounds[3]


# ------------------------------------------------------------------------------------------------- object builders
def vehicle(ctx, key, x, y, yaw, length_hint=None, bodies=None):
    """One road vehicle from the regional mix whose length fits the hint (+-25 %); deterministic paint."""
    mix = ctx.mix
    shares = [(b, s) for b, s in mix['body_share'].items() if (bodies is None or b in bodies) and b in mix['by_body']]
    if not shares:
        return None
    if length_hint:
        cand = [(b, s) for b, s in shares if any(abs(m['length'] - length_hint) <= .25 * length_hint + .8 for m in mix['by_body'][b])]
        shares = cand or shares
    body = weighted(shares, unit(key, 'body'))
    models = [m for m in mix['by_body'][body] if not length_hint or abs(m['length'] - length_hint) <= .25 * length_hint + .8] or mix['by_body'][body]
    m = weighted([(mm, mm['weight']) for mm in models], unit(key, 'model'))
    row = ctx.ground[m['id']]
    paint = weighted(PAINTS, unit(key, 'paint')) if row.get('paint_slots') else None
    parts = [[row['mesh_path'], 0., 0., 0., 0., 0., 0., 1., 1., 1.]]
    for w in row.get('wheels') or []:
        c = w['centre_m']
        parts.append([w['mesh_path'], c[0], -c[1], c[2], 0., 0., 0., 1., -1. if w.get('mirror') else 1., 1.])
    return dict(cls=BODY_CLASS.get(body, 'car'), model=m['id'], catalog='ground', xy=[round(x, 2), round(y, 2)], yaw=round(yaw, 2),
                sup='ground', z=0., length_m=round(m['length'], 2), width_m=round(m['width'], 2), parts=parts,
                paint=[round(c, 4) for c in paint] if paint else None,
                paint_slots=[int(s['slot']) for s in row.get('paint_slots') or []])


def fleet_obj(ctx, model, cls, x, y, yaw, sup, z):
    m = ctx.fleet[model]
    parts = [[p['path'], *(p.get('position_flu_m') or [0, 0, 0]), 0., 0., 0., 1., 1., 1.] for name, p in m['parts'].items()]
    for p in parts:
        p[2] = -p[2] if False else p[2]
    return dict(cls=cls, model=model, catalog='fleet', xy=[round(x, 2), round(y, 2)], yaw=round(yaw, 2), sup=sup, z=round(z, 3),
                length_m=round(m['length_m'], 2), width_m=round(m['beam_m'], 2), parts=parts, paint=None, paint_slots=[])


def heading_of(rec):
    """Major-axis bearing (deg, compass) -> ENU yaw (deg CCW from east), 180-deg ambiguous."""
    return (90. - rec['heading_deg']) % 360.


def aircraft(ctx, rec, key):
    x, y = rec['center_m']
    size = max(rec['length_m'], rec['width_m'])
    model = min(ctx.aircraft, key=lambda m: abs(max(ctx.fleet[m]['length_m'], ctx.fleet[m]['beam_m']) - size))
    # nose direction: nearest stand line within 45 m, else toward the nearest building (nose-in), else major axis
    yaw = None
    best = None
    for pts, nose in ctx.stands:
        d = float(np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))
        if d < 45 and (best is None or d < best):
            best, yaw = d, math.degrees(math.atan2(nose[1], nose[0]))
    taxi = None
    if yaw is None:  # on a taxiway / taxilane / runway: along its centreline (nose either way, seeded), not toward a building
        for pts in ctx.taxi_lines():
            seg_a, seg_b = pts[:-1], pts[1:]; ab = seg_b - seg_a; L2 = np.maximum((ab ** 2).sum(1), 1e-9)
            t = np.clip(((np.array([x, y]) - seg_a) * ab).sum(1) / L2, 0, 1); q = seg_a + ab * t[:, None]
            dd = np.hypot(q[:, 0] - x, q[:, 1] - y); i = int(np.argmin(dd))
            if dd[i] < 30 and (taxi is None or dd[i] < taxi[0]):
                taxi = (float(dd[i]), math.degrees(math.atan2(ab[i, 1], ab[i, 0])))
        if taxi is not None:
            yaw = taxi[1] + (180. if unit(key, 'flip') < .5 else 0.)
    if yaw is None and len(ctx.bld_cent):
        d = np.hypot(ctx.bld_cent[:, 0] - x, ctx.bld_cent[:, 1] - y); i = int(np.argmin(d))
        if d[i] < 150:
            yaw = math.degrees(math.atan2(ctx.bld_cent[i, 1] - y, ctx.bld_cent[i, 0] - x))
    if yaw is None:
        yaw = heading_of(rec) + (180. if unit(key, 'flip') < .5 else 0.)
    m = ctx.fleet[model]
    zmin = min(p['bounds_m'][0][2] for p in m['parts'].values() if p.get('bounds_m'))
    o = fleet_obj(ctx, model, 'aircraft', x, y, yaw, 'ground', -zmin + ctx.gear.get(model, .5))
    o['heading_source'] = 'stand' if best is not None else 'taxiway' if taxi is not None else 'nearest_building' if yaw is not None else 'axis'
    return o


def boats(ctx, rec, key):
    x, y = rec['center_m']
    wz = ctx.water_z(x, y)
    if wz is None:
        return []
    tidal = ctx.last_tidal and ((ctx.scene.get('coastal_tides') or {}).get('status') == 'ready')
    fleet = ctx.fleet
    from shapely.geometry import Point
    in_marina = ctx.marina is not None and ctx.marina.contains(Point(x, y))
    small = sorted([m for m, v in fleet.items() if v['fleet_role'] == 'boat' and m not in NO_BOATS and (in_marina or m not in SAIL_BOATS)],
                   key=lambda m: fleet[m]['length_m'])
    out = []
    def put(model, xx, yy, yaw, k):
        v = fleet[model]
        o = fleet_obj(ctx, model, 'boat', xx, yy, yaw, 'abs', wz)    # model origin at the waterline (draft below 0)
        if tidal:
            o['tide_follow'] = True      # z is the datum water level; the runtime adds the live tide like the water mesh
        o['key'] = k
        out.append(o)
    if rec['cls'] == 'ship':
        cand = [m for m in CIVIL_SHIPS if m in fleet]
        model = min(cand, key=lambda m: abs(fleet[m]['length_m'] - rec['length_m']))
        put(model, x, y, heading_of(rec) + (180. if unit(key, 'flip') < .5 else 0.), key)
    elif rec['cls'] == 'boat':
        model = min(small, key=lambda m: abs(fleet[m]['length_m'] - rec['length_m']))
        put(model, x, y, heading_of(rec) + (180. if unit(key, 'flip') < .5 else 0.), key)
    else:   # moored row: berths along the row axis, boats perpendicular to it
        if not in_marina and rec['width_m'] > 10.:
            return []       # barge tiers / lighters in an industrial port: no barge asset; clean water beats wrong vessels
        ax = math.radians(heading_of(rec)); ux, uy = math.cos(ax), math.sin(ax)
        L = rec['length_m']; W = min(rec['width_m'], 26.)
        model = min(small, key=lambda m: abs(fleet[m]['length_m'] - .9 * W))
        pitch = fleet[model]['beam_m'] + 1.4
        n = max(1, int(L // pitch))
        for i in range(n):
            s = (i + .5) * pitch - n * pitch / 2
            if unit(key, i, 'occ') > .88:
                continue
            put(model, x + ux * s, y + uy * s, math.degrees(ax) + 90. + (180. if unit(key, i, 'flip') < .5 else 0.), f'{key}/{i}')
    return out


def vehicles(ctx, rec, key):
    x, y = rec['center_m']
    ax = math.radians(heading_of(rec)); ux, uy = math.cos(ax), math.sin(ax)
    out = []
    if rec['cls'] in ('car', 'van_truck_bus'):
        bodies = ('sedan', 'hatchback', 'suv', 'pickup', 'taxi') if rec['cls'] == 'car' else None
        v = vehicle(ctx, key, x, y, math.degrees(ax) + (180. if unit(key, 'flip') < .5 else 0.), rec['length_m'], bodies)
        if v:
            v['key'] = key; out.append(v)
    elif rec['cls'] == 'vehicle_group':
        n = max(1, int(rec.get('est_count') or 1)); L = rec['length_m']
        row_along = rec['width_m'] < 3.6      # nose-to-tail queue (kerbside) vs side-by-side row (stalls)
        pitch = (L / n) if n else 5.5
        for i in range(n):
            s = (i + .5) * pitch - L / 2
            yaw = math.degrees(ax) + (0. if row_along else 90.) + (180. if unit(key, i, 'flip') < .5 else 0.)
            v = vehicle(ctx, f'{key}/{i}', x + ux * s, y + uy * s, yaw, 4.6, ('sedan', 'hatchback', 'suv', 'pickup', 'taxi'))
            if v:
                v['key'] = f'{key}/{i}'; out.append(v)
    elif rec['cls'] == 'vehicle_lot' and rec.get('polygon_m'):
        out += lot(ctx, rec, key)
    return out


def lot(ctx, rec, key):
    """Packed storage area: double stall rows (2 x 5.4 m + 6.5 m aisle, 2.6 m stalls) along the measured row direction,
    grid phase chosen to fit where vehicles were removed (mask), a stall is occupied when >= 35 % of it was a removed
    vehicle - so the 3D vehicles stand where the photographed ones stood."""
    import shapely
    from shapely.geometry import Polygon
    from shapely import affinity
    poly = shapely.make_valid(Polygon(rec['polygon_m']))
    if poly.is_empty or poly.area < 100:
        return []
    th = math.radians((90. - rec.get('row_heading_deg', rec['heading_deg'])) % 180.)
    c = poly.centroid
    # what the lot stores, from its mapped context: bus station -> buses, port / harbour land -> trucks, apron -> vans /
    # minibuses (closest available to ground-support equipment), else cars; stall size follows the vehicle
    kind = ctx.lot_kind(poly)
    STALL_W, STALL_L, AISLE, hint, bodies = {
        'bus': (3.6, 13.0, 15.0, 12.0, ('bus', 'school_bus')), 'truck': (3.6, 17.0, 18.0, 9.0, ('truck',)),
        'apron': (3.0, 6.5, 8.0, 5.5, ('van', 'minibus')),
    }.get(kind, (STALL_W_CAR, STALL_L_CAR, AISLE_CAR, 4.7, ('sedan', 'hatchback', 'suv', 'pickup', 'taxi', 'van')))
    ct, st = math.cos(th), math.sin(th)
    rp = affinity.rotate(poly, -th, origin=c, use_radians=True)
    x0, y0, x1, y1 = rp.bounds
    band = 2 * STALL_L + AISLE
    # a stall holds a vehicle when the photo had a vehicle body there: over a car-sized core of the stall (a 5 x 9 sample
    # grid), enough samples were removed AND stand out from the paving in the source imagery (vehicle_evidence). The
    # removal mask alone is not evidence - packed-lot masks cover whole lots, plazas and wall shadows.
    cw, cl = .7 * (STALL_W - .8), .8 * (STALL_L - .9)
    sub = np.array([[u, v] for u in np.linspace(-.5, .5, 5) for v in np.linspace(-.5, .5, 9)]) * np.array([cw, cl])
    need = .5

    def to_world(px, py):
        dx, dy = px - c.x, py - c.y
        return c.x + dx * ct - dy * st, c.y + dx * st + dy * ct

    def cells(ox, oy):
        out = []
        yy = y0 + oy
        while yy + STALL_L <= y1:
            for row in (0, 1):
                ry = yy + row * STALL_L
                xx = x0 + ox
                while xx + STALL_W <= x1:
                    out.append((xx + STALL_W / 2, ry + STALL_L / 2, row))
                    xx += STALL_W
            yy += band
        return out

    ev = ctx.vehicle_evidence(poly, size_m=min(STALL_W, 3.0) if kind == 'car' else STALL_W + .5)
    best = None
    for ox in np.arange(0, STALL_W, .65):
        for oy in np.arange(0, band, 1.1):
            cs = cells(ox, oy)
            if not cs:
                continue
            P = np.array([[cx, cy] for cx, cy, _ in cs])
            W = np.array(to_world(P[:, 0][:, None] + sub[None, :, 0], P[:, 1][:, None] + sub[None, :, 1]))
            occ = (ctx.removed_at(W[0], W[1]) * (ev(W[0], W[1]) if ev else 1.)).mean(1)
            sc = float((occ >= need).sum())
            if best is None or sc > best[0]:
                best = (sc, cs, occ)
    if best is None:
        return []
    out = []
    from shapely import contains_xy
    cap = int(rec.get('est_count') or 0) or len(best[1])
    keep = set(sorted((j for j, oc in enumerate(best[2]) if oc >= need), key=lambda j: -best[2][j])[:cap])
    for j, ((cx, cy, row), oc) in enumerate(zip(best[1], best[2])):
        if j not in keep or not contains_xy(rp, cx, cy):
            continue
        k = f'{key}/{j}'
        wx, wy = to_world(cx, cy)
        yaw = math.degrees(th) + 90. + (180. if (row == 0) != (unit(k, 'rev') < .15) else 0.)
        v = vehicle(ctx, k, wx, wy, yaw, hint, bodies) or (vehicle(ctx, k, wx, wy, yaw, 4.7, ('sedan', 'hatchback', 'suv', 'pickup', 'taxi', 'van')) if kind != 'car' else None)
        if v:
            v['key'] = k; out.append(v)
    return out


def trains(ctx, rec, key):
    if not ctx.rolling:
        return []
    meshes = ctx.rolling['meshes']
    cars = [k for k in ('rs_boxcar', 'rs_hopper', 'rs_tank', 'rs_autorack', 'rs_bilevel') if k in meshes]
    if not cars:
        return []
    x, y = rec['center_m']
    ax = math.radians(heading_of(rec)); ux, uy = math.cos(ax), math.sin(ax)
    name = cars[int(unit(key, 'kind') * len(cars))]
    b = meshes[name]['bounds_cm']; Lc = (b[1][0] - b[0][0]) / 100.
    n = max(1, int(round(rec['length_m'] / Lc)))
    out = []
    for i in range(n):
        s = (i + .5) * Lc - n * Lc / 2
        out.append(dict(cls='train', model=name, catalog='rolling_stock', xy=[round(x + ux * s, 2), round(y + uy * s, 2)],
                        yaw=round(math.degrees(ax), 2), sup='ground', z=0., length_m=round(Lc, 2), width_m=round((b[1][1] - b[0][1]) / 100, 2),
                        parts=[[meshes[name]['mesh'], 0., 0., 0., 0., 0., 0., 1., 1., 1.]], paint=None, paint_slots=[], key=f'{key}/{i}',
                        group=key))
    return out


def mask_parts(ctx, poly, min_area=6.):
    """Oriented rectangles (centre, length, width, ENU major-axis yaw deg) of the removed-mask components inside a footprint."""
    from scipy import ndimage
    if ctx.ctxr is None:
        return []
    w, n, sx, sy = ctx.ctx_t
    x0, y0, x1, y1 = poly.bounds
    c0, c1 = max(0, int((x0 - w) / sx)), min(ctx.maskr.shape[1], int((x1 - w) / sx) + 1)
    r0, r1 = max(0, int((n - y1) / sy)), min(ctx.maskr.shape[0], int((n - y0) / sy) + 1)
    if c1 <= c0 or r1 <= r0:
        return []
    m = ctx.maskr[r0:r1, c0:c1] > 0
    from shapely import contains_xy
    cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    m &= contains_xy(poly, w + (cc + .5) * sx, n - (rr + .5) * sy)
    lab, k = ndimage.label(m)
    out = []
    for i in range(1, k + 1):
        rr_i, cc_i = np.nonzero(lab == i)
        if len(rr_i) * sx * sy < min_area:
            continue
        P = np.c_[w + (cc_i + c0 + .5) * sx, n - (rr_i + r0 + .5) * sy]
        mu = P.mean(0); ev, evec = np.linalg.eigh(np.cov((P - mu).T) + 1e-6 * np.eye(2))
        ax = evec[:, 1]; q = (P - mu) @ np.c_[ax, [-ax[1], ax[0]]]
        L, Wd = np.ptp(q[:, 0]) + sx, np.ptp(q[:, 1]) + sx
        out.append(([float(mu[0]), float(mu[1])], float(L), float(Wd), math.degrees(math.atan2(ax[1], ax[0]))))
    return out


def refine(ctx, recs):
    """Split detector records that cover several objects (generic, measurement-driven):
    * 'ship' inside a mapped marina / pier zone or with a low fill (< 0.5, i.e. not one hull): the removed-mask
      components inside it become moored rows (long, <= 26 m deep) or single boats;
    * 'boat' in a marina zone longer than 16 m and > 2.2 x its width: a box over several berths -> moored row;
    * elongated 'aircraft' (length > 1.8 x width: a line of parked aircraft merged into one box): n = round(L / W)
      aircraft of size W along the axis."""
    from shapely.geometry import Point, Polygon
    out = []
    for r in recs:
        c = r['cls']
        if c == 'ship' and ctx.ctxr is not None:
            fp = r.get('footprint_m') or r.get('polygon_m')
            poly = Polygon(fp) if fp and len(fp) >= 3 else Point(r['center_m']).buffer(max(r['length_m'], r['width_m']) / 2)
            in_marina = ctx.marina is not None and ctx.marina.contains(Point(r['center_m']))
            if in_marina or (r.get('fill') or 1.) < .5:
                for j, (cxy, L, Wd, yaw) in enumerate(mask_parts(ctx, poly)):
                    q = dict(r, id=f"{r['id']}.{j}", center_m=cxy, length_m=L, width_m=Wd, heading_deg=(90. - yaw) % 360.)
                    if L > 2.2 * Wd and Wd <= 26.:
                        q['cls'] = 'vessel_group'
                    elif L <= 40.:
                        q['cls'] = 'boat'
                    else:
                        continue            # an unexplained large blob in a marina: leave it empty rather than guess a ship
                    out.append(q)
                continue
        if c == 'boat' and r['length_m'] > 16. and r['length_m'] > 2.2 * r['width_m'] and ctx.marina is not None                 and ctx.marina.contains(Point(r['center_m'])):
            out.append(dict(r, cls='vessel_group'))     # a box over several berths along a pontoon, not one long hull
            continue
        if c == 'aircraft' and r['length_m'] > 1.8 * r['width_m']:
            n = max(2, int(round(r['length_m'] / r['width_m'])))
            ax = math.radians(heading_of(r)); ux, uy = math.cos(ax), math.sin(ax); pitch = r['length_m'] / n
            for j in range(n):
                s = (j + .5) * pitch - r['length_m'] / 2
                out.append(dict(r, id=f"{r['id']}.{j}", center_m=[r['center_m'][0] + ux * s, r['center_m'][1] + uy * s],
                                length_m=min(pitch, r['width_m']), width_m=min(pitch, r['width_m'])))
            continue
        out.append(r)
    return out


def build(scene_path):
    import shapely
    import shapely.affinity
    from shapely.geometry import Polygon
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    dg = scene.get('imagery_deghost_v1')
    if not dg:
        return None, 'no imagery_deghost_v1 key'
    recs = json.loads((ROOT / dg['objects']['file']).read_text(encoding='utf-8'))['objects']
    ctx = Ctx(scene)
    recs = refine(ctx, recs)
    objs, skipped = [], {}
    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1
    for r in recs:
        key = f"{dg['mask']['sha256'][:8]}/{r['id']}"
        c = r['cls']
        if c == 'aircraft':
            new = [aircraft(ctx, r, key)]
        elif c in ('boat', 'ship', 'vessel_group'):
            new = boats(ctx, r, key)
        elif c == 'train':
            new = trains(ctx, r, key)
        else:
            if r['context'] == 'road' and ctx.lane_tree is None and not ctx.kerbside(*r['center_m'], r['length_m']):
                skip('road_lane_traffic'); continue     # no simulated lanes: the mapped-road kerb band decides
            new = vehicles(ctx, r, key)
        for o in new:
            x, y = o['xy']
            if not ctx.inside(x, y):
                skip('outside_core'); continue
            if o['catalog'] == 'ground' and ctx.near_parked(x, y):
                skip('industrial_parked_vehicle'); continue
            a = math.radians(o['yaw']); hl, hw = o['length_m'] / 2, o['width_m'] / 2
            fp = Polygon([(x + sx * hl * math.cos(a) - sy * hw * math.sin(a), y + sx * hl * math.sin(a) + sy * hw * math.cos(a))
                          for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
            if o['cls'] != 'aircraft' and ctx.on_building(fp):
                skip('on_building'); continue
            if r['cls'] == 'vehicle_lot' and ctx.bld is not None and any(ctx.bld_geoms[i].intersects(fp.buffer(.8)) for i in ctx.bld.query(fp.buffer(.8))):
                skip('lot_stall_at_wall'); continue         # wall foot: edge contrast and shadow, not a parked car
            need = {'boat': ((1,), .75), 'aircraft': ((2, 3, 4, 7), .5), 'train': ((6,), .4)}.get(o['cls'], ((2, 4, 5, 7), .6))
            if ctx.ctx_share(fp, need[0]) < need[1]:          # lots too: their stalls must lie on a parking context
                skip('off_context_' + o['cls']); continue
            if o['catalog'] == 'ground':
                if ctx.on_soft(fp):
                    skip('soft_landcover'); continue            # beach, lawn, park, pitch... (mapped)
                if ctx.unpaved_share(fp) > .4:
                    skip('unpaved_ground'); continue            # rendered grass / sand under the vehicle
                road, park = ctx.ctx_share(fp, (5,)), ctx.ctx_share(fp, (4,))
                if road > .5 and ctx.lane_tree is None and not ctx.kerbside(x, y, o['length_m']):
                    skip('road_not_kerbside'); continue         # on the road: only in the parking lane
                walk = 6. if r['cls'] == 'vehicle_lot' and r.get('context') != 'parking' else 4.   # unmapped yard: wider footway
                if road < .3 and park < .3 and ctx.ctx_share(fp.buffer(walk), (5,)) > .05:
                    skip('sidewalk'); continue                  # paved strip beside a street, not a lot: footway / plaza
                if r['cls'] == 'car' and r['length_m'] < 3. and park < .5 and road < .5:
                    skip('fragment'); continue                  # a sub-car blob (part of a car, shadow, furniture) off-street
                if road >= .3 and park < .5:                    # kerbside: parallel to the street, either direction
                    ry = ctx.road_yaw(x, y)
                    if ry is not None:
                        o['yaw'] = (ry + (180. if unit(o.get('key', key), 'dir') < .5 else 0.)) % 360.
                        fp = Polygon([(x + sx * hl * math.cos(math.radians(o['yaw'])) - sy * hw * math.sin(math.radians(o['yaw'])),
                                       y + sx * hl * math.sin(math.radians(o['yaw'])) + sy * hw * math.cos(math.radians(o['yaw'])))
                                      for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
                if road >= .3 and park < .5 and ctx.kerb_edge(x, y, o['yaw'], o['width_m']) is False:
                    skip('travel_lane'); continue               # road on both flanks: a travel lane, not the kerb
                if road >= .3 and park < .5 and ctx.on_asphalt(x, y, o['yaw'], o['length_m'], o['width_m']) is False:
                    # photographed kerb outside the rendered carriageway: slide toward the street axis onto the rendered
                    # kerb lane (up to 3.5 m); the travel-path test below still decides whether a parking lane is there
                    ry = math.radians(o['yaw']); n = np.array([-math.sin(ry), math.cos(ry)])
                    from shapely.geometry import Point
                    near = ctx.road_tree.query(Point(x, y).buffer(15.)) if ctx.road_tree is not None else []
                    moved = False
                    if len(near):
                        ln = ctx.roads[min(near, key=lambda i: ctx.roads[i][0].distance(Point(x, y)))][0]
                        q = ln.interpolate(ln.project(Point(x, y)))
                        if float(n @ np.array([q.x - x, q.y - y])) < 0:
                            n = -n
                        for d in np.arange(.25, 3.51, .25):
                            if ctx.on_asphalt(x + n[0] * d, y + n[1] * d, o['yaw'], o['length_m'], o['width_m']):
                                x, y = x + n[0] * d, y + n[1] * d; moved = True; break
                    if not moved:
                        skip('off_rendered_road'); continue
                    o['xy'] = [round(x, 2), round(y, 2)]
                    fp = shapely.affinity.translate(fp, x - fp.centroid.x, y - fp.centroid.y)
                if ctx.in_lane(fp):
                    skip('road_lane_traffic'); continue         # where simulated traffic drives (lanes, junctions)
                if road >= .3 and park < .5 and ctx.road_tree is not None:
                    # streets without simulated traffic (service ways, unrouted residential): only along the rendered edge,
                    # never across the middle of the carriageway
                    from shapely.geometry import Point
                    pt = Point(x, y); near = ctx.road_tree.query(pt.buffer(15.))
                    if len(near):
                        ln, rw = ctx.roads[min(near, key=lambda i: ctx.roads[i][0].distance(pt))]
                        if ln.distance(pt) < rw / 2 - o['width_m'] / 2 - .6:
                            skip('mid_road'); continue
                why = ctx.blocked(fp)
                if why:
                    skip(why); continue
                # placement priority for the overlap pass: a whole-car single detection beats a group member, a lot stall
                # and a fragment; ties by detected fill
                full = r['cls'] in ('car', 'van_truck_bus') and 3.5 <= r['length_m'] <= 1.4 * o['length_m'] + 1.
                o['_prio'] = (0 if full else 1 if r['cls'] == 'vehicle_group' else 2 if r['cls'] == 'vehicle_lot' else 3, -(r.get('fill') or 0.))
                o['_fp'] = fp
            o['source_object'] = r['id']; o['kind'] = 'deghost_static'
            o.setdefault('key', key)
            objs.append(o)
    # one body per place: several detections of one photographed car (body, shadow, fragments), a group's split members
    # and lot stalls must not stack. Highest-priority vehicles first; a vehicle whose footprint (+0.3 m) touches one
    # already kept is dropped.
    ground = sorted([o for o in objs if '_fp' in o], key=lambda o: (o['_prio'], o['key']))
    cell = {}          # 10 m grid of kept footprints
    drop = set()
    for o in ground:
        g = o['_fp'].buffer(.3); x0, y0, x1, y1 = g.bounds
        keys = [(i, j) for i in range(int(x0 // 10), int(x1 // 10) + 1) for j in range(int(y0 // 10), int(y1 // 10) + 1)]
        if any(k.intersects(g) for c in keys for k in cell.get(c, ())):
            drop.add(id(o)); skip('overlaps_vehicle'); continue
        for c in keys:
            cell.setdefault(c, []).append(o['_fp'])
    objs = [o for o in objs if id(o) not in drop]
    for o in objs:
        o.pop('_fp', None); o.pop('_prio', None)
    # deterministic ids; drop exact duplicates (same key)
    seen = set(); final = []
    for o in objs:
        if o['key'] in seen:
            continue
        seen.add(o['key'])
        o['id'] = 'static_' + hashlib.sha256(o['key'].encode()).hexdigest()[:12]
        if o.get('group'):
            o['group'] = 'static_' + hashlib.sha256(o['group'].encode()).hexdigest()[:12]
        final.append(o)
    counts = {}
    for o in final:
        counts[o['cls']] = counts.get(o['cls'], 0) + 1
    key = dict(schema_version=1, generator='tools/place_removed_objects_v1.py', generator_sha256=sha(Path(__file__)),
               source=dict(objects=dg['objects']['file'], objects_sha256=dg['objects']['sha256'], mask_sha256=dg['mask']['sha256']),
               catalogs=dict(ground=dict(file=rel(GROUND), sha256=sha(GROUND)), fleet=dict(file=rel(FLEET), sha256=sha(FLEET)),
                             rolling_stock=dict(file=rel(ROLLING), sha256=sha(ROLLING)) if ROLLING.exists() else None),
               vehicle_mix=dict(region=ctx.mix['region'], source=ctx.mix['source']),
               counts=counts, skipped=skipped, objects=final,
               note='static real-world-plausible content at the positions of objects removed from the imagery; deterministic; '
                    'labelled per instance (tt_label:<cls>, track id = id)')
    return key, None


def preview(scene, key, out):
    from PIL import Image, ImageDraw
    t = scene['terrain']; Image.MAX_IMAGE_PIXELS = None
    im = Image.open(ROOT / (scene.get('imagery_deghost_v1') or {}).get('core', {}).get('file', t['imagery_file'])).convert('RGB')
    e = t.get('imagery_extent_m') or t; W, H = im.size
    sx, sy = W / (e['east_m'] - e['west_m']), H / (e['north_m'] - e['south_m'])
    d = ImageDraw.Draw(im)
    col = dict(car=(255, 0, 0), van=(255, 140, 0), truck=(255, 200, 0), bus=(255, 0, 255), aircraft=(255, 255, 0), boat=(0, 255, 0), train=(0, 255, 255))
    for o in key['objects']:
        x, y = o['xy']; a = math.radians(o['yaw']); hl, hw = o['length_m'] / 2, o['width_m'] / 2
        pts = [((x + s1 * hl * math.cos(a) - s2 * hw * math.sin(a) - e['west_m']) * sx, (e['north_m'] - (y + s1 * hl * math.sin(a) + s2 * hw * math.cos(a))) * sy)
               for s1, s2 in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        d.polygon(pts, outline=col.get(o['cls'], (255, 255, 255)))
        nx, ny = x + hl * math.cos(a), y + hl * math.sin(a)
        d.line([((x - e['west_m']) * sx, (e['north_m'] - y) * sy), ((nx - e['west_m']) * sx, (e['north_m'] - ny) * sy)], fill=col.get(o['cls'], (255, 255, 255)))
    im.save(out, quality=90)


def check(scene):
    """Stored-key check: pairs of re-populated road vehicles whose bodies overlap (> 0.3 m2) and the stored generator
    hash vs this file (a stale key = scene not rebuilt after a placement fix)."""
    import shapely
    from shapely.geometry import Polygon
    key = scene.get(KEY) or {}
    P = []
    for o in key.get('objects') or []:
        if o.get('catalog') != 'ground':
            continue
        x, y = o['xy']; a = math.radians(o['yaw']); hl, hw = o['length_m'] / 2, o['width_m'] / 2
        P.append(Polygon([(x + sx * hl * math.cos(a) - sy * hw * math.sin(a), y + sx * hl * math.sin(a) + sy * hw * math.cos(a))
                          for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]))
    T = shapely.STRtree(P) if P else None
    pairs = sum(1 for i, p in enumerate(P) for j in T.query(p) if j > i and P[j].intersection(p).area > .3) if T else 0
    return dict(vehicles=len(P), overlapping_pairs=pairs, stale=bool(key) and key.get('generator_sha256') != sha(Path(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+'); ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--preview')
    ap.add_argument('--check', action='store_true', help='only check the stored keys (overlaps, stale generator); exit 1 on a failure')
    a = ap.parse_args()
    from scene_io_v1 import update_scene_keys
    if a.check:
        bad = 0
        for s in a.scenes:
            sp = Path(s) if s.endswith('.json') else ROOT / 'data/scenes' / f'{s}.json'
            r = check(json.loads(sp.read_text(encoding='utf-8')))
            bad += bool(r['overlapping_pairs'] or r['stale'])
            print(sp.stem, json.dumps(r))
        sys.exit(1 if bad else 0)
    for s in a.scenes:
        sp = Path(s) if s.endswith('.json') else ROOT / 'data/scenes' / f'{s}.json'
        key, err = build(sp)
        if key is None:
            print(sp.stem, 'skipped:', err); continue
        print(sp.stem, json.dumps(dict(counts=key['counts'], skipped=key['skipped'])))
        if a.preview:
            preview(json.loads(sp.read_text(encoding='utf-8')), key, a.preview)
        if not a.dry_run:
            cur = json.loads(sp.read_text(encoding='utf-8'))
            update_scene_keys(sp, {KEY: key}, expect={'imagery_deghost_v1': cur.get('imagery_deghost_v1')})


if __name__ == '__main__':
    main()
