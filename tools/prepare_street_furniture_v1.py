"""MIT. Street furniture v1: data-driven, regionally styled street furniture, signage, street trees and overhead lines.

    prepare_street_furniture_v1.py data/scenes/<scene>.json [...] [--network] [--plot PNG] [--dry-run]

Writes ONLY the scene key `street_furniture_v1` (tools/scene_io_v1.py: re-read, input-key check, atomic replace) plus
hash-bound street-tree records in data/scatter/street_furniture_v1/. Read natively by Source/TruthTracks/TruthStreetFurniture.cpp.

Evidence, in order: OSM nodes / ways (tools/osm_street_furniture_v2.py: traffic signs, stop / give-way, crossings, waste
baskets, bollards, bicycle parking, hydrants, post boxes, vending machines, street cabinets, bus stops + shelters,
trees / tree rows, shops), the scene's lane network (tools/lane_network_v1.py: stop / yield approaches, one-way edges,
mapped maxspeed, setbacks), rendered surfaces (sidewalk / carriageway / buildings / water, as tools/scene_qa_v1.py
mirrors them), the crowd walk graph (data/crowds/<scene>_crowd_v1.json) and regional priors (tools/street_furniture_v1.py).
Nothing is location-specific: every density is a function of street class, commercial frontage (OSM shop / amenity
nodes + building use), building coverage and the country style.

Placement zones (0.25 m raster): kerb zone (0.3-0.6 m behind the kerb), frontage zone (0.35-0.6 m from a wall), gutter
(0.15-0.35 m inside the carriageway, drain grates only). Every non-flat item keeps >= 1.2 m of clear sidewalk, never stands
on the carriageway / in a building / in water, keeps clear of crossings, entrances, driveways, street lights, signal
poles, trees and seating props, and leaves >= 0.6 m of free width on every crowd walk corridor it touches. Each item is
also published as a crowd obstacle disc (`obstacles`: x, y, radius) that tools/prepare_crowd_v1.py adds to its list.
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
import street_furniture_v1 as SF  # noqa: E402

CELL = .25
KEY = 'street_furniture_v1'
TREE_DIR = ROOT / 'data/scatter/street_furniture_v1'
KERB_LO, KERB_HI = .3, .6
SIGN_HI = 1.0
MIN_CLEAR_SIDEWALK = 1.2
MIN_CORRIDOR_FREE = .6
SEED = 'street-furniture-v1'


def h01(*k):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, (SEED,) + k)).encode()).digest()[:8], 'big') / 2 ** 64


def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def parse_speed(v):
    """maxspeed tag -> (kmh, mph) or None."""
    if not v:
        return None
    v = str(v).strip().lower()
    zone = {'urban': 50, 'rural': 90, 'living_street': 10, 'walk': 7, 'zone30': 30, 'zone:30': 30}
    if ':' in v and v.split(':', 1)[1] in zone:
        k = zone[v.split(':', 1)[1]]; return k, k / 1.609
    try:
        if v.endswith('mph'):
            m = float(v[:-3]); return m * 1.609, m
        k = float(v.split()[0].replace('km/h', '')); return k, k / 1.609
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------- rasters
class Fine:
    def __init__(self, t, cell=CELL):
        self.west, self.east, self.south, self.north, self.cell = t['west_m'], t['east_m'], t['south_m'], t['north_m'], cell
        self.W = int(math.ceil((self.east - self.west) / cell)); self.H = int(math.ceil((self.north - self.south) / cell))
        from rasterio.transform import from_origin
        self.transform = from_origin(self.west, self.north, cell, cell)

    def ij(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        j = np.floor((xy[:, 0] - self.west) / self.cell).astype(int); i = np.floor((self.north - xy[:, 1]) / self.cell).astype(int)
        return np.clip(i, 0, self.H - 1), np.clip(j, 0, self.W - 1)

    def at(self, arr, xy):
        i, j = self.ij(xy)
        return arr[i, j]

    def xy(self, i, j):
        return np.column_stack((self.west + (j + .5) * self.cell, self.north - (i + .5) * self.cell))

    def rasterize(self, shapes, fill=0, dtype='uint8'):
        from rasterio.features import rasterize
        shapes = list(shapes)
        if not shapes:
            return np.full((self.H, self.W), fill, dtype)
        return rasterize(shapes, out_shape=(self.H, self.W), transform=self.transform, fill=fill, dtype=dtype)


def tri_polys(mesh):
    v = np.asarray(mesh.get('vertices') or [], float)
    f = np.asarray(mesh.get('triangles') or [], np.int64).reshape(-1, 3)
    if not len(f):
        return np.zeros(0, object), np.zeros(0)
    t = v[f]
    a = t[:, 1, :2] - t[:, 0, :2]; b = t[:, 2, :2] - t[:, 0, :2]
    ok = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-10
    t = t[ok]
    rings = np.concatenate([t[:, :, :2], t[:, :1, :2]], 1)
    return shapely.polygons(rings), t[:, :, 2].mean(1)


class Surfaces:
    """Rendered support surfaces on the fine raster (mirrors TruthRoads.cpp: asphalt +4 cm; the drawn sidewalk top is the
    street_ground_v1 sidewalk layer when present (kerb reveal, drop kerbs), else road_surfaces.sidewalk +18 cm)."""

    def __init__(self, scene, qa, log):
        t0 = time.time()
        self.g = g = Fine(qa.t)
        rs = scene.get('road_surfaces') or {}
        ap, az = tri_polys(rs.get('asphalt') or {})
        import street_ground_v1 as SGv
        tops = SGv.drawn_sidewalk_triangles(scene)
        if len(tops):
            a_ = tops[:, 1, :2] - tops[:, 0, :2]; b_ = tops[:, 2, :2] - tops[:, 0, :2]
            tops = tops[np.abs(a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]) > 1e-10]
        sp = shapely.polygons(np.concatenate([tops[:, :, :2], tops[:, :1, :2]], 1)) if len(tops) else np.zeros(0, object)
        sz = tops[:, :, 2].mean(1) if len(tops) else np.zeros(0)       # drawn top (absolute)
        keep = ~qa.asph_drop if getattr(qa, 'asph_drop', None) is not None and len(qa.asph_drop) == len(ap) else np.ones(len(ap), bool)
        self.asph_z = g.rasterize(((p, float(z)) for p, z in zip(ap[keep], az[keep])), fill=np.nan, dtype='float32')
        junc = []
        for js in scene.get('connected_junction_surfaces') or []:
            ex = js.get('exterior') if isinstance(js, dict) else None
            if ex and len(ex) >= 3:
                try:
                    junc.append(shapely.make_valid(Polygon([q[:2] for q in ex], [[q[:2] for q in hh] for hh in js.get('interiors', []) if len(hh) >= 3])))
                except Exception:
                    pass
        self.carr = np.isfinite(self.asph_z) | (g.rasterize(((p, 1) for p in junc)).astype(bool) if junc else False)
        self.side_z = g.rasterize(((p, float(z)) for p, z in zip(sp, sz)), fill=np.nan, dtype='float32')
        self.side = np.isfinite(self.side_z) & ~self.carr
        self.bld = g.rasterize(((b['poly'], 1) for b in qa.bld)).astype(bool)
        # visible water from the QA 1 m model, nearest-upsampled
        qi = np.clip(((np.arange(g.H) + .5) * g.cell / qa.g.cell).astype(int), 0, qa.g.H - 1)
        qj = np.clip(((np.arange(g.W) + .5) * g.cell / qa.g.cell).astype(int), 0, qa.g.W - 1)
        self.wet = qa.wet[np.ix_(qi, qj)]
        from scipy.ndimage import distance_transform_edt, sobel
        self.dC = (distance_transform_edt(~self.carr) * g.cell).astype(np.float32)        # outside: distance to carriageway
        self.dCin = (distance_transform_edt(self.carr) * g.cell).astype(np.float32)       # inside: distance to its edge
        self.dB = (distance_transform_edt(~self.bld) * g.cell).astype(np.float32)
        gx = sobel(self.dC, axis=1); gy = -sobel(self.dC, axis=0)                          # east / north gradient
        n = np.hypot(gx, gy) + 1e-9
        self.nx = (gx / n).astype(np.float32); self.ny = (gy / n).astype(np.float32)       # away from the carriageway
        bx = sobel(self.dB, axis=1); by = -sobel(self.dB, axis=0); bn = np.hypot(bx, by) + 1e-9
        self.bx = (bx / bn).astype(np.float32); self.by = (by / bn).astype(np.float32)   # away from walls
        self.qa = qa
        log(f'rasters {g.W}x{g.H} carriageway={self.carr.sum() * g.cell ** 2:.0f} m2 sidewalk={self.side.sum() * g.cell ** 2:.0f} m2 '
            f'{time.time() - t0:.1f}s')

    def z(self, xy, support=None):
        """(z m, support code) of the visible support: 1 sidewalk top, 2 asphalt top, 0 rendered terrain (native resamples)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        sz = self.g.at(self.side_z, xy); az = self.g.at(self.asph_z, xy)
        terr = self.qa.rendered(xy)
        side = np.isfinite(sz) & ~np.isfinite(az)
        out = np.where(side, sz, np.where(np.isfinite(az), np.maximum(az + .04, terr), terr))
        code = np.where(side, 1, np.where(np.isfinite(az), 2, 0))
        return out, code


# ------------------------------------------------------------------------------------------------- context
class Context:
    def __init__(self, path, network_fetch=False, log=print):
        t0 = time.time()
        self.path = Path(path); self.log = log
        self.scene = scene = json.loads(self.path.read_text(encoding='utf-8'))
        self.stem = self.path.stem
        o = scene['origin']
        self.style = SF.region_style(o['latitude'], o['longitude'])
        import scene_qa_v1
        self.qa = scene_qa_v1.SceneModel(scene, self.path)
        log(f'{self.stem}: country={self.style["country"]} convention={self.style["sign_convention"]} scene model {time.time() - t0:.1f}s')
        self.S = Surfaces(scene, self.qa, log)
        import osm_street_furniture_v2 as osm2
        rec = osm2.load(scene, True, network_fetch)
        self.osm_source = dict(rec['source'], license=rec['license'], attribution=rec['attribution'], file=osm2.path_for(scene).relative_to(ROOT).as_posix())
        self.nodes, self.ways = osm2.local(scene, rec)
        t = scene['terrain']
        self.core = shapely.box(t['west_m'] + 6, t['south_m'] + 6, t['east_m'] - 6, t['north_m'] - 6).intersection(Point(0, 0).buffer(float(scene['radius_m']) - 4, 64))
        shapely.prepare(self.core)
        self._roads(); self._network(); self._crowd(); self._existing(); self._frontage()
        self.items = []          # placed items
        self.counts = defaultdict(lambda: defaultdict(int))
        self.occ_pts = []; self.occ_r = []; self._occ_tree = None; self._occ_dirty = True
        for (x, y), r in self.fixed:
            self._occupy((x, y), r)
        log(f'context ready {time.time() - t0:.1f}s roads={len(self.roads)} osm_nodes={len(self.nodes)} walk_edges={len(self.walk_a)}')

    # ---- roads + network
    def _roads(self):
        rows = []
        for k, r in enumerate(self.scene.get('roads') or []):
            pts = [p[:2] for p in r.get('points') or []]
            tg = r.get('tags') or {}
            if len(pts) < 2 or tg.get('tunnel', 'no') not in ('no', None) or tg.get('bridge', 'no') not in ('no', None):
                continue
            hw = tg.get('highway', '')
            if hw in ('footway', 'path', 'steps', 'cycleway', 'pedestrian', 'track', 'bridleway', 'corridor', 'platform', 'construction', 'proposed'):
                continue
            line = LineString(pts)
            if line.length < 2:
                continue
            rows.append(dict(k=k, id=r.get('id'), line=line, w=float(r.get('width_m') or 6), tags=tg, hw=hw, rank=RANK.get(hw, 2)))
        self.roads = rows
        self.road_tree = shapely.STRtree([r['line'] for r in rows]) if rows else None

    def _network(self):
        from lane_network_v1 import Network
        conv = (self.scene.get('lanes_v1') or {}).get('conventions')
        if conv is None:
            from lane_model_v1 import conventions
            o = self.scene['origin']; conv = conventions(o['latitude'], o['longitude'])
        self.conv = conv
        t0 = time.time()
        try:
            self.net = Network(self.scene, conv, seed=1, building_clearance=False)
        except Exception as error:  # a scene without a drivable network still gets kerb furniture
            self.log(f'lane network unavailable: {error!r}'); self.net = None
        self.junctions = np.array([c['position'][:2] for c in (self.net.clusters.values() if self.net else []) if c['kind'] == 'junction']) if self.net else np.zeros((0, 2))
        if not len(self.junctions):
            self.junctions = np.zeros((0, 2))
        from scipy.spatial import cKDTree
        self.junction_tree = cKDTree(self.junctions) if len(self.junctions) else None
        self.log(f'lane network {time.time() - t0:.1f}s edges={len(self.net.edges) if self.net else 0} junctions={len(self.junctions)}')

    def junction_distance(self, xy):
        if self.junction_tree is None:
            return np.full(len(xy), 1e9)
        d, _ = self.junction_tree.query(np.asarray(xy, float).reshape(-1, 2))
        return d

    # ---- crowd walk graph (corridors, crossings, entrances, seating)
    def _crowd(self):
        p = ROOT / 'data/crowds' / f'{self.stem}_crowd_v1.json'
        self.crowd_file = None
        self.walk_a = np.zeros((0, 2)); self.walk_b = np.zeros((0, 2)); self.walk_lw = np.zeros(0); self.walk_rw = np.zeros(0)
        self.crossing_ends = np.zeros((0, 2)); self.crossing_info = []; self.entrances = np.zeros((0, 2)); self.seating = []
        if not p.exists():
            return
        c = json.loads(p.read_text(encoding='utf-8'))
        self.crowd_file = dict(file=p.relative_to(ROOT).as_posix(), scene_sha256=(c.get('scene') or {}).get('sha256'))
        nodes = np.asarray(c['nodes'], float)
        kinds = c.get('kinds') or {}
        kc = kinds.get('crossing', 4)
        A, B, LW, RW, ends, info = [], [], [], [], [], []
        for e in c['edges']:
            a, b, k = nodes[int(e[0])], nodes[int(e[1])], int(e[2])
            if k == kc:
                ends += [a, b]; info.append(dict(a=a, b=b, signal=int(e[5]) >= 0 if len(e) > 5 else False))
                continue
            A.append(a); B.append(b); LW.append(float(e[3])); RW.append(float(e[4]))
        self.walk_a, self.walk_b = np.asarray(A).reshape(-1, 2), np.asarray(B).reshape(-1, 2)
        self.walk_lw, self.walk_rw = np.asarray(LW), np.asarray(RW)
        self.walk_tree = shapely.STRtree(shapely.linestrings(np.stack([self.walk_a, self.walk_b], 1))) if len(A) else None
        self.crossing_ends = np.asarray(ends).reshape(-1, 2); self.crossing_info = info
        self.entrances = np.asarray([d['xy'] for d in c.get('destinations', []) if d.get('kind') == 'entrance']).reshape(-1, 2)
        for pr in ((c.get('crowd_v3') or {}).get('seating') or {}).get('props', []):
            self.seating.append((pr['xy'], 1.1))

    def corridor_free(self, xy, r):
        """Smallest free width (m) left on any walk corridor the disc (xy, r) intersects (inf if none)."""
        if getattr(self, 'walk_tree', None) is None:
            return np.inf
        p = Point(xy)
        idx = self.walk_tree.query(p.buffer(r + 3.2))
        worst = np.inf
        for i in idx:
            a, b = self.walk_a[i], self.walk_b[i]; d = b - a; L = float(np.hypot(*d))
            if L < 1e-6:
                continue
            d /= L; v = np.asarray(xy) - a; t = float(v @ d)
            if t < -r or t > L + r:
                continue
            off = float(d[0] * v[1] - d[1] * v[0])          # + = left of a->b
            lw, rw = self.walk_lw[i], self.walk_rw[i]
            if off - r >= lw or off + r <= -rw:
                continue
            free = max(max(0., lw - (off + r)), max(0., (off - r) + rw))   # wider remaining side of the corridor [-rw, lw]
            worst = min(worst, free)
        return worst

    # ---- existing point objects (kept clear of)
    def _existing(self):
        sc = self.scene; fx = []
        for f in (sc.get('street_lighting') or {}).get('fixtures') or []:
            fx.append((f['position'][:2], .6))
        for p in (sc.get('utilities') or {}).get('poles') or []:
            q = p.get('position') or p.get('position_enu_m')
            if q:
                fx.append((q[:2], .6))
        for s in (sc.get('lane_traffic_v1') or {}).get('signals') or []:
            fx.append((s['position'][:2], .7))
        self.trunks = []
        for v in (sc.get('vegetation') or {}).get('instances') or []:
            fx.append((v['position'][:2], .9)); self.trunks.append(v['position'][:2])
        for g in (sc.get('canopy_trees_v1') or {}).get('groups') or []:
            if g.get('band') != 'core' or not (ROOT / g['file']).exists():
                continue
            a = np.frombuffer((ROOT / g['file']).read_bytes(), '<f4').reshape(-1, int(g['stride']))
            for row in a:
                fx.append(((float(row[0]), float(row[1])), .9)); self.trunks.append((float(row[0]), float(row[1])))
        for (x, y), r in self.seating:
            fx.append(((x, y), r))
        self.fixed = fx
        from scipy.spatial import cKDTree
        self.trunk_tree = cKDTree(np.asarray(self.trunks, float)) if self.trunks else None

    # ---- frontage / commerce evidence
    def _frontage(self):
        com = []
        for n in self.nodes:
            t = n['tags']
            if 'shop' in t or t.get('amenity') in COMMERCE or 'office' in t or 'craft' in t or t.get('tourism') in ('hotel', 'hostel', 'guest_house'):
                com.append(n['xy'])
        for b in self.qa.bld:
            fd = (self.scene['buildings'][b['k']].get('facade_detail') or {})
            if fd.get('use') in ('commercial', 'retail', 'office', 'hotel') or (b['tags'] or {}).get('building') in ('retail', 'commercial', 'office', 'hotel', 'supermarket'):
                c = b['poly'].representative_point(); com.append((c.x, c.y))
        from scipy.spatial import cKDTree
        self.com_tree = cKDTree(np.asarray(com, float)) if com else None
        bc = [((b['poly'].centroid.x, b['poly'].centroid.y), b['poly'].area) for b in self.qa.bld]
        self.bld_c = np.asarray([c for c, _ in bc], float).reshape(-1, 2); self.bld_a = np.asarray([a for _, a in bc], float)
        self.bld_tree = cKDTree(self.bld_c) if len(bc) else None
        self.bld_h = np.asarray([b['top'] - b['base'] for b in self.qa.bld], float)

    def commerce(self, xy, r=30.):
        if self.com_tree is None:
            return np.zeros(len(xy))
        return np.asarray([len(v) for v in self.com_tree.query_ball_point(np.asarray(xy, float).reshape(-1, 2), r)], float)

    def coverage(self, xy, r=40.):
        """Building footprint share within r (centroid approximation)."""
        if self.bld_tree is None:
            return np.zeros(len(xy))
        out = []
        for idx in self.bld_tree.query_ball_point(np.asarray(xy, float).reshape(-1, 2), r):
            out.append(min(1., float(self.bld_a[idx].sum()) / (math.pi * r * r)) if idx else 0.)
        return np.asarray(out)

    # ---- occupancy
    def _occupy(self, xy, r):
        self.occ_pts.append((float(xy[0]), float(xy[1]))); self.occ_r.append(float(r)); self._occ_dirty = True

    def occupied(self, xy, r):
        if not self.occ_pts:
            return False
        if self._occ_dirty:
            from scipy.spatial import cKDTree
            self._occ_tree = cKDTree(np.asarray(self.occ_pts)); self._occ_rr = np.asarray(self.occ_r); self._occ_dirty = False
            self._occ_max = float(self._occ_rr.max())
        idx = self._occ_tree.query_ball_point(xy, r + self._occ_max)
        if not idx:
            return False
        d = np.hypot(*(np.asarray(self._occ_tree.data)[idx] - np.asarray(xy)).T)
        return bool((d < r + self._occ_rr[idx]).any())

    # ---- validity of one footprint disc
    def valid(self, xy, r, need_sidewalk_clear=True, allow_carr=False, crowd=True, clear_crossing=2.2, clear_entrance=1.4, kind=''):
        S = self.S; g = S.g
        xy = (float(xy[0]), float(xy[1]))
        if not shapely.contains_xy(self.core, *xy):
            return 'outside_core'
        pts = [xy] + [(xy[0] + r * math.cos(a), xy[1] + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)] if r > 0 else [xy]
        i, j = g.ij(pts)
        if not allow_carr and (S.carr[i, j].any()):
            return 'carriageway'
        if S.bld[i, j].any():
            return 'building'
        if S.wet[i, j].any():
            return 'water'
        if self.qa.in_building(np.array([xy]), 0.)[0] >= 0:
            return 'building'
        if clear_crossing and len(self.crossing_ends) and np.min(np.hypot(*(self.crossing_ends - xy).T)) < clear_crossing + r:
            return 'crossing'
        if clear_entrance and len(self.entrances) and np.min(np.hypot(*(self.entrances - xy).T)) < clear_entrance + r:
            return 'entrance'
        if self.occupied(xy, r + .15):
            return 'occupied'
        if r >= .05 and not allow_carr:
            zz, _ = S.z(pts)                                   # one level support under the whole footprint (no kerb / grading step)
            if float(np.max(zz) - np.min(zz)) > .22:
                return 'uneven'
        if need_sidewalk_clear and r >= .1:
            # clear walking width on the side away from the kerb / wall
            ii, jj = g.ij([xy])
            if float(S.dB[ii, jj][0]) < 1. and float(S.dC[ii, jj][0]) < 1.:
                return 'narrow'
            across = float(S.dB[ii, jj][0] + S.dC[ii, jj][0])
            if across < 2 * r + MIN_CLEAR_SIDEWALK + .3 and S.side[ii, jj][0]:
                return 'narrow'
        if crowd and r > 0:
            free = self.corridor_free(xy, r)
            if free < MIN_CORRIDOR_FREE:
                return 'corridor'
        return None

    # ---- add an item
    def add(self, kind, mesh, xy, yaw, scale=(1., 1., 1.), main=(.5, .5, .5), trim=(.1, .1, .1), cell=0, source='prior',
            z=None, support=None, osm=None, obstacle=None, extra=None, occupy=None):
        if z is None:
            zz, code = self.S.z([xy]); z = float(zz[0]); support = int(code[0])
        it = dict(kind=kind, mesh=mesh, xy=[round(float(xy[0]), 3), round(float(xy[1]), 3)], z=round(float(z), 3), sup=int(support or 0),
                  yaw=round(float(yaw), 4), s=[round(float(v), 3) for v in scale], c=[round(float(v), 4) for v in (*main, *trim)],
                  f=int(cell), src=source)
        if osm:
            it['osm'] = str(osm)
        if extra:
            it.update(extra)
        self.items.append(it)
        rad = SF.MESHES.get(mesh, (.2,))[0] if obstacle is None else obstacle
        if occupy is None:
            occupy = rad
        if occupy > 0:
            self._occupy(xy, occupy)
        if rad > 0:
            it['ob'] = round(float(rad), 3)
        self.counts[kind][source] += 1
        return it


RANK = {'motorway': 9, 'trunk': 8, 'primary': 7, 'secondary': 6, 'tertiary': 5, 'unclassified': 4, 'residential': 3, 'living_street': 2,
        'service': 1, 'motorway_link': 8, 'trunk_link': 7, 'primary_link': 6, 'secondary_link': 5, 'tertiary_link': 4, 'road': 3}
COMMERCE = {'restaurant', 'cafe', 'bar', 'pub', 'fast_food', 'bank', 'pharmacy', 'ice_cream', 'cinema', 'theatre', 'nightclub',
            'marketplace', 'post_office', 'library', 'clinic', 'doctors', 'dentist', 'bureau_de_change', 'karaoke_box', 'internet_cafe'}


# ------------------------------------------------------------------------------------------------- kerb samples
class Kerb:
    """Kerb-zone / frontage / gutter sample cells associated with the nearest road (road index, side, along-position s)."""

    def __init__(self, ctx, mask, label, step=1):
        S = ctx.S; g = S.g
        i, j = np.nonzero(mask)
        if step > 1:
            keep = ((i + j) % step) == 0; i, j = i[keep], j[keep]
        xy = g.xy(i, j)
        self.label = label
        self.xy = np.zeros((0, 2)); self.road = np.zeros(0, int); self.side = np.zeros(0, int); self.s = np.zeros(0)
        self.n = np.zeros((0, 2)); self.t = np.zeros((0, 2)); self.bn = np.zeros((0, 2)); self.groups = {}
        if ctx.road_tree is None or not len(xy):                 # e.g. no rendered sidewalks (OSM sidewalk=separate)
            return
        inside = shapely.contains_xy(ctx.core, xy[:, 0], xy[:, 1])
        xy, i, j = xy[inside], i[inside], j[inside]
        pts = shapely.points(xy)
        qi, ri = ctx.road_tree.query_nearest(pts, max_distance=18., all_matches=False)
        xy, i, j = xy[qi], i[qi], j[qi]
        lines = np.array([ctx.roads[k]['line'] for k in ri], object)
        s = shapely.line_locate_point(lines, pts[qi])
        L = shapely.length(lines)
        p0 = shapely.get_coordinates(shapely.line_interpolate_point(lines, np.clip(s - .5, 0, L)))
        p1 = shapely.get_coordinates(shapely.line_interpolate_point(lines, np.clip(s + .5, 0, L)))
        t = p1 - p0; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        foot = shapely.get_coordinates(shapely.line_interpolate_point(lines, s))
        v = xy - foot
        side = np.where(t[:, 0] * v[:, 1] - t[:, 1] * v[:, 0] > 0, 1, -1)    # +1 left of the road direction
        # perpendicular distance must be plausible for that road's half width (not the next street's kerb)
        dist = np.hypot(*v.T); hw = np.array([ctx.roads[k]['w'] for k in ri]) / 2
        ok = (dist > hw * .5) & (dist < hw + 7.) & (s > .5) & (s < L - .5)
        self.xy, self.road, self.side, self.s, self.t = xy[ok], np.asarray(ri)[ok], side[ok], s[ok], t[ok]
        self.n = np.column_stack((S.nx[i[ok], j[ok]], S.ny[i[ok], j[ok]]))      # away from the carriageway
        self.bn = np.column_stack((S.bx[i[ok], j[ok]], S.by[i[ok], j[ok]]))    # away from walls
        order = np.lexsort((self.s, self.side, self.road))
        for k in ('xy', 'road', 'side', 's', 't', 'n', 'bn'):
            setattr(self, k, getattr(self, k)[order])
        self.groups = {}
        if len(self.road):
            key = self.road * 2 + (self.side > 0)
            cut = np.flatnonzero(np.diff(key)) + 1
            for a, b in zip(np.r_[0, cut], np.r_[cut, len(key)]):
                self.groups[(int(self.road[a]), int(self.side[a]))] = (a, b)
        from scipy.spatial import cKDTree
        self.tree = cKDTree(self.xy) if len(self.xy) else None

    def nearest(self, xy, rmax):
        if self.tree is None:
            return []
        d, k = self.tree.query(xy, k=24, distance_upper_bound=rmax)
        return [int(q) for q, dd in zip(np.atleast_1d(k), np.atleast_1d(d)) if np.isfinite(dd)]


def kerb_yaw(n):
    """Yaw (ENU, rad) whose local +X faces the carriageway (n points away from it)."""
    return math.atan2(-n[1], -n[0])


# ------------------------------------------------------------------------------------------------- placement passes
def place_along(ctx, kerb, kind, spacing_fn, make, r, phase_key, near_junction=None, max_shift=4., **valid_kw):
    """Walk every (road, side) group of `kerb`; targets every spacing_fn(road) metres (seeded phase); at each target take
    the nearest valid cell within max_shift along the kerb. make(ctx, k_index) places the item. Returns count."""
    placed = 0
    for (ri, side), (a, b) in kerb.groups.items():
        road = ctx.roads[ri]
        sp = spacing_fn(road, kerb.xy[(a + b) // 2])
        if not sp or sp <= 0:
            continue
        L = road['line'].length
        s = kerb.s[a:b]
        phase = h01(phase_key, road['id'], side) * sp
        targets = np.arange(phase, L, sp)
        for tgt in targets:
            lo, hi = np.searchsorted(s, tgt - max_shift), np.searchsorted(s, tgt + max_shift)
            if hi <= lo:
                continue
            cand = np.arange(lo, hi) + a
            cand = cand[np.argsort(np.abs(kerb.s[cand] - tgt))]
            for k in cand[:12]:
                xy = depth_xy(ctx, kerb, k, r)
                if near_junction is not None:
                    dj = ctx.junction_distance([xy])[0]
                    if not (near_junction[0] <= dj <= near_junction[1]):
                        continue
                why = ctx.valid(xy, r, **valid_kw)
                if why:
                    ctx.counts[kind]['rejected_' + why] += 1
                    continue
                if make(ctx, kerb, k, xy):
                    placed += 1
                    break
    return placed


def depth_xy(ctx, kerb, k, r, margin=.28):
    """Zone cell -> footprint centre: pushed away from the kerb face / wall until the disc clears it by `margin`."""
    xy = np.asarray(kerb.xy[k], float)
    if r <= 0 or kerb.label not in ('kerb', 'frontage', 'sign'):
        return xy
    g = ctx.S.g
    if kerb.label == 'frontage':
        d = float(g.at(ctx.S.dB, [xy])[0]); return xy + kerb.bn[k] * max(0., r + margin - d)
    d = float(g.at(ctx.S.dC, [xy])[0]); return xy + kerb.n[k] * max(0., r + margin - d)


def snap_mapped(ctx, kerbs, xy, r, rmax=4., **valid_kw):
    """Nearest valid kerb / frontage cell to a mapped node (or the node itself if valid). Returns (xy, kerb, k) or None."""
    best = None
    if not ctx.valid(xy, r, **valid_kw):
        # keep a mapped position when it is valid: find the zone cell only for orientation
        for kb in kerbs:
            ks = kb.nearest(xy, rmax)
            if ks:
                return np.asarray(xy, float), kb, ks[0]
        return np.asarray(xy, float), None, None
    for kb in kerbs:
        for k in kb.nearest(xy, rmax):
            q = depth_xy(ctx, kb, k, r)
            d = float(np.hypot(*(q - xy)))
            if best is not None and d >= best[0]:
                continue
            if ctx.valid(q, r, **valid_kw) is None:
                best = (d, kb, k, q)
    if best is None:
        return None
    return best[3], best[1], best[2]


def kb_xy(best):
    return np.asarray(best[1].xy[best[2]], float)


# ------------------------------------------------------------------------------------------------- signs
def _edge_frame(e, s):
    p = e['pts']; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = float(np.clip(s, 0, d[-1]))
    x = np.interp(s, d, p[:, 0]); y = np.interp(s, d, p[:, 1])
    s2 = min(d[-1], s + 1.); s1 = max(0., s - 1.)
    t = np.array([np.interp(s2, d, p[:, 0]) - np.interp(s1, d, p[:, 0]), np.interp(s2, d, p[:, 1]) - np.interp(s1, d, p[:, 1])])
    t /= max(np.linalg.norm(t), 1e-9)
    return np.array([x, y]), t, float(d[-1])


def _right(t, rht):
    return np.array([t[1], -t[0]]) if rht else np.array([-t[1], t[0]])


def sign_assembly(ctx, xy, normal, faces, source, osm=None, bottom=None, post=None, kind='sign'):
    """Post + stacked plates. normal: unit ENU vector the faces look along (toward the viewer / approaching traffic).
    faces: [face name] top-down. Returns (post item, top of the plates m)."""
    st = ctx.style; conv = st['sign_convention']
    if bottom is None:
        bottom = {'mutcd': 2.15, 'japan': 1.9}.get(conv, 2.2)
    yaw = math.atan2(normal[1], normal[0])
    sizes = []
    for f in faces:
        shape, (w, hgt) = SF.sign_shape(conv, f)
        sizes.append((f, shape, w, hgt))
    total = sum(hh for _, _, _, hh in sizes) + .06 * (len(sizes) - 1)
    top = bottom + total
    zz, code = ctx.S.z([xy])
    base = ctx.add(kind + '_post', post or st['sign_post'], xy, yaw, scale=(1., 1., top + .05), main=(.42, .43, .44), trim=(.3, .3, .3),
                   source=source, z=float(zz[0]), support=int(code[0]), osm=osm, obstacle=.06, occupy=.3)
    cur = top
    off = np.asarray(normal) * .045
    for f, shape, w, hgt in sizes:
        cz = cur - hgt / 2; cur -= hgt + .06
        ctx.add(kind, shape, np.asarray(xy) + off, yaw, scale=(1., w, hgt), main=(1, 1, 1), trim=(.4, .4, .4), cell=SF.cell(conv, f),
                source=source, z=float(zz[0]), support=int(code[0]), osm=osm, obstacle=0., occupy=0., extra=dict(dz=round(cz, 3), face=f))
    return base, top


def sign_spot(ctx, kerb_sign, target, rmax=3.5):
    """Nearest valid kerb-zone cell for a sign post (pole radius 6 cm)."""
    for k in kerb_sign.nearest(target, rmax):
        xy = kerb_sign.xy[k]
        why = ctx.valid(xy, .06, need_sidewalk_clear=False, clear_crossing=.6, clear_entrance=.9)
        if why is None:
            return xy, k
        ctx.counts['sign']['rejected_' + why] += 1
    return None, None


def place_signs(ctx, kerb_sign):
    net = ctx.net
    ctx.sign_poles = {}
    if net is None:
        return
    st = ctx.style; conv = st['sign_convention']; rht = (ctx.conv or {}).get('driving_side', 'right') == 'right'
    stop_face = st['stop_face']
    placed_speed = []
    for c in net.clusters.values():
        if c['kind'] != 'junction':
            continue
        ctl = c.get('control') or {}
        for e_id, end in c['ends']:
            e = net.edges[e_id]
            v = ctl.get(f'{e_id}{end}', 'priority')
            incoming = e['layout']['forward'] if end == 'b' else e['layout']['backward']
            if v not in ('stop', 'yield') or incoming <= 0:
                continue
            if conv == 'japan' and v == 'yield':
                continue                                   # Japanese priority control is marked on the road, not signed
            L = e['length']; sb = e['setback'][end]
            s = L - sb - 1.2 if end == 'b' else sb + 1.2
            p, t, _ = _edge_frame(e, s)
            if end == 'a':
                t = -t
            right = _right(t, rht)
            xy, k = sign_spot(ctx, kerb_sign, p + right * (e['width'] / 2 + .45))
            if xy is None:
                ctx.counts['sign']['no_spot_' + v] += 1
                continue
            face = stop_face if v == 'stop' else 'yield'
            normal = -t * math.cos(.09) + right * math.sin(.09)   # turned slightly toward the road
            src = 'osm_control' if (c.get('stop_nodes') or c.get('yield_nodes')) else 'lane_network_control'
            base, top = sign_assembly(ctx, xy, normal, [face], src)
            ctx.sign_poles[(c['id'], e_id, end)] = (np.asarray(xy), top, t, base)
    # one-way: 'no entry' facing the junction at the exit end, 'one way' arrow across the mouth at the entry
    for e in net.edges:
        if not e['layout'].get('oneway') or e.get('internal') or e['rank'] < 2 or e['length'] < 18:
            continue
        ca, cb = net.clusters[e['ca']], net.clusters[e['cb']]
        if cb['kind'] == 'junction':
            p, t, L = _edge_frame(e, e['length'] - e['setback']['b'] - 1.)
            xy, _ = sign_spot(ctx, kerb_sign, p + _right(-t, rht) * (e['width'] / 2 + .45))
            if xy is not None:
                sign_assembly(ctx, xy, t, ['no_entry'], 'lane_network_oneway')
        if ca['kind'] == 'junction':
            p, t, L = _edge_frame(e, e['setback']['a'] + 2.)
            xy, k = sign_spot(ctx, kerb_sign, p + _right(t, rht) * (e['width'] / 2 + .45))
            if xy is not None:
                n = -kerb_sign.n[k]                       # faces across the street mouth (toward the centreline)
                f = -n; rgt = np.array([f[1], -f[0]])     # the viewer's right
                face = 'one_way_right' if float(rgt @ t) > 0 else 'one_way_left'
                sign_assembly(ctx, xy, n, [face], 'lane_network_oneway')
    # speed limits: mapped maxspeed after each junction exit (deduplicated per direction within 160 m)
    for e in net.edges:
        if e.get('internal') or e['length'] < 60 or e['rank'] < 3:
            continue
        sp = parse_speed(e['tags'].get('maxspeed'))
        if sp is None:
            continue
        face = SF.speed_face(conv, kmh=sp[0], mph=sp[1])
        if face is None:
            continue
        for end in ('a', 'b'):
            out_lanes = e['layout']['forward'] if end == 'a' else e['layout']['backward']
            cl = net.clusters[e['ca'] if end == 'a' else e['cb']]
            if out_lanes <= 0 or cl['kind'] != 'junction':
                continue
            s = e['setback'][end] + 14. if end == 'a' else e['length'] - e['setback'][end] - 14.
            p, t, L = _edge_frame(e, s)
            if end == 'b':
                t = -t
            if any(f == face and float(np.hypot(*(q - p))) < 160 and float(hh @ t) > .7 for q, hh, f in placed_speed):
                continue
            xy, _ = sign_spot(ctx, kerb_sign, p + _right(t, rht) * (e['width'] / 2 + .45))
            if xy is None:
                continue
            sign_assembly(ctx, xy, -t, [face], 'osm_maxspeed')
            placed_speed.append((p, t, face))
    # priority road (Vienna convention) on major approaches of junctions whose minor approaches yield / stop
    if conv == 'vienna':
        for c in net.clusters.values():
            ctl = c.get('control') or {}
            if c['kind'] != 'junction' or not any(v in ('stop', 'yield') for v in ctl.values()):
                continue
            for e_id, end in c['ends']:
                e = net.edges[e_id]
                if ctl.get(f'{e_id}{end}') != 'priority' or e['rank'] < 4 or e['length'] < 45 or h01('prio', c['id'], e_id) > .5:
                    continue
                incoming = e['layout']['forward'] if end == 'b' else e['layout']['backward']
                if incoming <= 0:
                    continue
                s = e['length'] - e['setback'][end] - 20 if end == 'b' else e['setback'][end] + 20
                p, t, _ = _edge_frame(e, s)
                if end == 'a':
                    t = -t
                xy, _ = sign_spot(ctx, kerb_sign, p + _right(t, rht) * (e['width'] / 2 + .45))
                if xy is not None:
                    sign_assembly(ctx, xy, -t, ['priority_road'], 'lane_network_control')


def place_crossing_signs(ctx, kerb_sign):
    """Unsignalised crossings of the walk graph: pedestrian-crossing sign at each kerb end, facing that side's traffic."""
    rht = (ctx.conv or {}).get('driving_side', 'right') == 'right'
    for k, cr in enumerate(ctx.crossing_info):
        if cr['signal']:
            continue
        a, b = np.asarray(cr['a']), np.asarray(cr['b'])
        L = float(np.hypot(*(b - a)))
        if L < 5 or ctx.road_tree is None:
            continue
        m = (a + b) / 2
        ri = ctx.road_tree.query_nearest(Point(*m), max_distance=8., all_matches=False)
        if not len(ri):
            continue
        road = ctx.roads[int(ri[0])]
        if road['rank'] < 3 or h01('xsign', k) > .75:
            continue
        line = road['line']; s = line.project(Point(*m))
        q0 = np.asarray(line.interpolate(max(0, s - 1)).coords[0]); q1 = np.asarray(line.interpolate(min(line.length, s + 1)).coords[0])
        t = (q1 - q0) / max(np.hypot(*(q1 - q0)), 1e-9)
        for end in (a, b):
            side = float(t[0] * (end - m)[1] - t[1] * (end - m)[0])     # > 0: left of t
            travel = t if (side < 0) == rht else -t                    # traffic running along this kerb
            xy, _ = sign_spot(ctx, kerb_sign, end - travel * 1.8, 2.5)
            if xy is not None:
                sign_assembly(ctx, xy, -travel, ['ped_crossing'], 'crowd_crossing')


# ------------------------------------------------------------------------------------------------- furniture
def _jit(rgb, key, amount=.1):
    return SF.hsv_jitter(rgb, key, amount)


def put(ctx, kerb, k, kind, mesh, r, main, trim, source='prior', face='road', yaw_offset=0., scale=(1., 1., 1.), osm=None,
        cell=0, xy=None, extra=None, occupy=None):
    xy = kerb.xy[k] if xy is None else xy
    if face == 'road':
        yaw = kerb_yaw(kerb.n[k])
    elif face == 'wall':
        yaw = math.atan2(kerb.bn[k][1], kerb.bn[k][0])          # +X away from the wall
    else:                                                       # along the kerb (local +X along the road direction)
        t = kerb.t[k]; yaw = math.atan2(t[1], t[0])
    return ctx.add(kind, mesh, xy, yaw + yaw_offset, scale=scale, main=main, trim=trim, source=source, osm=osm, cell=cell, extra=extra, occupy=occupy)


def urban_density(ctx, xy):
    c = float(ctx.commerce([xy], 30.)[0]); cov = float(ctx.coverage([xy], 45.)[0])
    return c, cov


def mapped_pass(ctx, kerb, front, kerb_sign):
    st = ctx.style; conv = st['sign_convention']
    rack_rows = []
    for n in ctx.nodes:
        t = n['tags']; xy = np.asarray(n['xy'], float)
        if not shapely.contains_xy(ctx.core, *xy):
            continue
        osm = n['id']
        if t.get('amenity') == 'waste_basket':
            r = SF.MESHES[st['bin']['mesh']][0]
            hit = snap_mapped(ctx, [kerb, front], xy, r, 4.)
            if hit is None:
                ctx.counts['bin']['mapped_no_spot'] += 1; continue
            p, kb, k = hit
            if kb is None:
                ctx.add('bin', st['bin']['mesh'], p, h01('by', osm) * 6.28, main=_jit(st['bin']['main'], osm), trim=(.02, .02, .02), source='osm', osm=osm)
            else:
                put(ctx, kb, k, 'bin', st['bin']['mesh'], r, _jit(st['bin']['main'], osm), (.02, .02, .02), 'osm', 'road' if kb is kerb else 'wall', xy=p, osm=osm)
        elif t.get('barrier') == 'bollard':
            mesh = st['bollard']['historic'] if t.get('bollard') in (None, 'fixed') and st['bollard']['historic'] != 'bollard_steel' and h01('bh', osm) < .6 else st['bollard']['ordinary']
            if t.get('bollard') in ('rising', 'removable', 'foldable'):
                mesh = 'bollard_steel'
            r = SF.MESHES[mesh][0]
            why = ctx.valid(xy, r, need_sidewalk_clear=False, allow_carr=True, crowd=False, clear_crossing=0, clear_entrance=0)
            if why or ctx.S.g.at(ctx.S.carr, [xy])[0] and on_lane(ctx, xy):
                ctx.counts['bollard']['mapped_rejected_' + (why or 'lane')] += 1; continue
            if ctx.corridor_free(xy, r) < MIN_CORRIDOR_FREE:     # keep the walk corridor passable: slimmest post, else skip
                mesh = 'bollard_steel'; r = SF.MESHES[mesh][0]
                if ctx.corridor_free(xy, r) < MIN_CORRIDOR_FREE:
                    ctx.counts['bollard']['mapped_rejected_corridor'] += 1; continue
            ctx.add('bollard', mesh, xy, h01('bo', osm) * 6.28, main=bollard_colour(st, mesh, osm), trim=(.55, .5, .3) if mesh == 'bollard_cast' else (.6, .6, .6),
                    source='osm', osm=osm)
        elif t.get('amenity') == 'bicycle_parking' and t.get('bicycle_parking') not in ('building', 'shed', 'lockers', 'floor'):
            try:
                cap = int(float(t.get('capacity', '4')))
            except ValueError:
                cap = 4
            rack_rows.append((xy, max(1, min(10, (cap + 1) // 2)), osm, t.get('bicycle_parking')))
        elif t.get('emergency') == 'fire_hydrant':
            typ = t.get('fire_hydrant:type') or ('pillar' if h01('hy', osm) < st['hydrant']['pillar_share'] else 'underground')
            if typ == 'pillar':
                place_hydrant(ctx, kerb, xy, 'osm', osm)
            elif typ in ('underground', 'wall', 'pipe'):
                place_hydrant_marker(ctx, kerb_sign, front, xy, 'osm', osm)
        elif t.get('amenity') == 'post_box':
            pb = st['postbox']; r = SF.MESHES[pb['mesh']][0]
            hit = snap_mapped(ctx, [kerb, front], xy, r, 5.)
            if hit is None:
                ctx.counts['postbox']['mapped_no_spot'] += 1; continue
            p, kb, k = hit
            if kb is None:
                ctx.add('postbox', pb['mesh'], p, 0., main=pb['main'], trim=pb['trim'], source='osm', osm=osm)
            else:
                put(ctx, kb, k, 'postbox', pb['mesh'], r, pb['main'], pb['trim'], 'osm', 'road' if kb is kerb else 'wall', xy=p, osm=osm)
        elif t.get('vending') == 'parking_tickets' or t.get('amenity') == 'parking_meter':
            mesh = st['parking_meter']; r = SF.MESHES[mesh][0]
            hit = snap_mapped(ctx, [kerb], xy, r, 5.)
            if hit and hit[1] is not None:
                put(ctx, hit[1], hit[2], 'parking_meter', mesh, r, (.2, .22, .24), (.5, .5, .5), 'osm', 'road', xy=hit[0], osm=osm)
        elif t.get('amenity') == 'vending_machine':
            place_vending(ctx, front, xy, 'osm', osm)
        elif t.get('man_made') == 'street_cabinet' or 'street_cabinet' in t:
            hit = snap_mapped(ctx, [front, kerb], xy, .32, 5.)
            if hit and hit[1] is not None:
                put(ctx, hit[1], hit[2], 'cabinet', 'cabinet', .55, _jit(st['cabinet']['main'], osm), (.2, .2, .2), 'osm',
                    'wall' if hit[1] is front else 'road', xy=hit[0], osm=osm)
        elif t.get('highway') == 'bus_stop' or (t.get('public_transport') == 'platform' and t.get('bus') == 'yes'):
            place_bus_stop(ctx, kerb, front, kerb_sign, xy, t, osm)
        elif 'traffic_sign' in t and t.get('highway') not in ('stop', 'give_way'):
            place_mapped_sign(ctx, kerb_sign, xy, t, osm)
        elif t.get('amenity') == 'motorcycle_parking':
            place_two_wheelers(ctx, kerb, xy, osm, scooters=True)
    for xy, racks, osm, kind in rack_rows:
        place_racks(ctx, kerb, front, xy, racks, 'osm', osm, rail=kind in ('rack', 'stands') and st['country'] == 'JP')


def on_lane(ctx, xy):
    """True when a point lies on a drivable lane of the network (vehicles would hit it)."""
    if ctx.net is None:
        return False
    if not hasattr(ctx, '_lane_union'):
        polys = [LineString(l.p).buffer(l.width / 2) for l in ctx.net.links if l.kind == 'lane' and l.length > 1]
        ctx._lane_union = shapely.union_all(polys) if polys else Polygon(); shapely.prepare(ctx._lane_union)
    return bool(shapely.contains_xy(ctx._lane_union, xy[0], xy[1]))


def bollard_colour(st, mesh, key):
    if mesh == 'bollard_stone':
        return _jit((.36, .34, .3), key, .12)
    if mesh == 'bollard_concrete':
        return _jit((.4, .39, .36), key, .08)
    if mesh == 'bollard_cast':
        return (.012, .014, .013) if h01('bc', key) < .7 else (.01, .05, .025)
    return (.03, .03, .032) if st['country'] not in ('JP', 'US') else ((.55, .55, .53) if st['country'] == 'JP' else (.6, .42, .02))


def place_hydrant(ctx, kerb, xy, source, osm=None):
    st = ctx.style; mesh = st['hydrant']['mesh']; r = SF.MESHES[mesh][0]
    cols = st['hydrant']['colours']; key = osm or f'{xy[0]:.1f},{xy[1]:.1f}'
    main = cols[int(h01('hc', key) * len(cols))]
    trim = (.55, .55, .53) if mesh == 'hydrant_us' and h01('ht', key) < .5 else main
    hit = snap_mapped(ctx, [kerb], xy, r, 3.) if source == 'osm' else None
    if source == 'osm':
        if hit is None:
            ctx.counts['hydrant']['mapped_no_spot'] += 1; return None
        p, kb, k = hit
        if kb is None:
            return ctx.add('hydrant', mesh, p, h01('hy', key) * 6.28, main=main, trim=trim, source=source, osm=osm)
        return put(ctx, kb, k, 'hydrant', mesh, r, main, trim, source, 'road', xy=p, osm=osm, yaw_offset=(h01('hr', key) - .5) * .8)
    return None


def place_hydrant_marker(ctx, kerb_sign, front, xy, source, osm=None):
    """Underground hydrant: marker plate on a wall nearby (Vienna-convention countries) or on a short post (Japan)."""
    st = ctx.style; conv = st['sign_convention']
    if conv == 'mutcd':
        return
    if conv == 'vienna':
        ks = front.nearest(xy, 6.)
        for k in ks:
            p = front.xy[k] - front.bn[k] * (float(ctx.S.g.at(ctx.S.dB, [front.xy[k]])[0]) - .02)
            yaw = math.atan2(front.bn[k][1], front.bn[k][0])
            zz, code = ctx.S.z([front.xy[k]])
            ctx.add('hydrant_marker', 'sign_wall_plate', p, yaw, scale=(1., .25, .2), cell=SF.cell(conv, 'hydrant_marker'), source=source, osm=osm,
                    z=float(zz[0]), support=int(code[0]), obstacle=0., occupy=0., extra=dict(dz=1.6, face='hydrant_marker'))
            return
    xy2, k = sign_spot(ctx, kerb_sign, xy, 4.)
    if xy2 is not None:
        sign_assembly(ctx, xy2, -kerb_sign.n[k], ['hydrant_marker'], source, osm=osm, bottom=1.6, kind='hydrant_marker')


def place_vending(ctx, front, xy, source, osm=None):
    st = ctx.style; key = osm or f'{xy[0]:.1f},{xy[1]:.1f}'
    for k in front.nearest(xy, 6.):
        p = depth_xy(ctx, front, k, .42, .2)
        if ctx.valid(p, .42, clear_entrance=1.2) is None:
            body = [(.55, .55, .53), (.45, .03, .02), (.03, .1, .35), (.02, .2, .07), (.5, .32, .02), (.05, .05, .05)][int(h01('vc', key) * 6)]
            it = put(ctx, front, k, 'vending', 'vending', .6, body, (.9, .9, .85), source, 'wall', xy=p, osm=osm)
            if st['country'] == 'JP' and h01('rc', key) < .7:     # recycling boxes beside drink machines
                side = front.t[k] * (.95 if h01('rs', key) < .5 else -.95)
                q = p + side - front.bn[k] * .1
                if ctx.valid(q, .32, clear_entrance=1.) is None:
                    put(ctx, front, k, 'bin', 'recycle_pair', .45, (.5, .52, .5), (.1, .3, .6), source, 'wall', xy=q)
            return it
    ctx.counts['vending']['no_spot'] += 1


def place_racks(ctx, kerb, front, xy, racks, source, osm=None, rail=False):
    """A row of bicycle racks along the kerb (hoops perpendicular to it), with parked bicycles by regional occupancy."""
    st = ctx.style; key = osm or f'{xy[0]:.1f},{xy[1]:.1f}'
    mesh = 'bike_rail' if rail else 'bike_hoop'
    for kb in (kerb, front):
        for k in kb.nearest(xy, 8.):
            t = kb.t[k]; n = kb.n[k] if kb is kerb else kb.bn[k]
            p0 = depth_xy(ctx, kb, k, .5)
            step = .95 if not rail else 1.6
            pos = [p0 + t * (i - (racks - 1) / 2) * step for i in range(racks)]
            if all(ctx.valid(q, .45, clear_entrance=1.2) is None for q in pos):
                face_yaw = math.atan2(n[1], n[0])            # hoop plane perpendicular to the kerb (local XZ plane along n)
                for i, q in enumerate(pos):
                    ctx.add('bike_rack', mesh, q, face_yaw, main=(.42, .43, .44) if h01('rk', key) < .7 else (.02, .02, .02), trim=(.3, .3, .3),
                            source=source, osm=osm if i == 0 else None, obstacle=.4)
                    for sgn in (-1, 1):
                        if h01('bk', key, i, sgn) < st['two_wheel']['rack_occupancy']:
                            b = q + t * sgn * .3 + n * (h01('bo', key, i, sgn) - .5) * .15
                            yaw = kerb_yaw(n) if kb is kerb else math.atan2(n[1], n[0])
                            ctx.add('bicycle', 'bicycle', b, yaw + (math.pi if h01('bf', key, i, sgn) < .5 else 0) + (h01('ba', key, i) - .5) * .12,
                                    main=bike_colour(key, i, sgn), trim=(.02, .02, .02), source=source, obstacle=0., occupy=0.)
                return True
    ctx.counts['bike_rack']['no_spot'] += 1
    return False


def bike_colour(*key):
    pal = [(.02, .02, .02), (.5, .5, .5), (.03, .08, .3), (.4, .03, .02), (.6, .6, .58), (.05, .2, .08), (.55, .38, .03)]
    return pal[int(h01('bcol', *key) * len(pal))]


def place_two_wheelers(ctx, kerb, xy, osm, scooters=False, count=None):
    st = ctx.style; key = osm or f'{xy[0]:.1f},{xy[1]:.1f}'
    n = count or (3 + int(h01('nw', key) * 5))
    for k in kerb.nearest(xy, 8.):
        p0 = kerb.xy[k]; t = kerb.t[k]; nn = kerb.n[k]
        pos = [p0 + t * (i - (n - 1) / 2) * .85 + nn * .35 for i in range(n)]
        if all(ctx.valid(q, .4, clear_entrance=1.2) is None for q in pos):
            for i, q in enumerate(pos):
                scooter = scooters or h01('sc', key, i) < st['two_wheel']['scooter_share']
                yaw = kerb_yaw(nn) + (math.pi if h01('sf', key, i) < .3 else 0) + (h01('sa', key, i) - .5) * .25
                ctx.add('scooter' if scooter else 'bicycle', 'scooter' if scooter else 'bicycle', q, yaw, main=bike_colour(key, i), trim=(.02, .02, .02),
                        source='osm' if osm else 'prior', obstacle=.45 if scooter else .35)
            return True
    return False


def place_bus_stop(ctx, kerb, front, kerb_sign, xy, tags, osm):
    st = ctx.style; conv = st['sign_convention']
    shelter = tags.get('shelter') == 'yes' or (tags.get('shelter') is None and tags.get('bench') == 'yes' and h01('sh', osm) < .5)
    if shelter:
        for kb, face in ((kerb, 'road'), (front, 'wall')):
            for k in kb.nearest(xy, 9.):
                p = kb.xy[k]
                n = kb.n[k] if kb is kerb else kb.bn[k]
                c = p + n * (.95 if kb is kerb else .9)                   # shelter centre: 0.95 m behind the kerb-zone line
                t = kb.t[k]
                ok = all(ctx.valid(c + t * u, .8, clear_entrance=1.5, clear_crossing=2.5) is None for u in (-1.4, 0., 1.4))
                if ok:
                    yaw = kerb_yaw(n) if kb is kerb else math.atan2(n[1], n[0])
                    if kb is kerb:
                        yaw = kerb_yaw(n)                                 # open side toward the road
                    else:
                        yaw = math.atan2(n[1], n[0])
                    it = ctx.add('shelter', 'shelter', c, yaw, main=(.18, .19, .2), trim=(.85, .85, .82), source='osm', osm=osm, obstacle=0., occupy=2.)
                    for u in (-1.4, 0., 1.4):        # crowd obstacles along the back wall
                        ctx._occupy(c + t * u, .8)
                    it['obstacles'] = [[round(float(q[0]), 3), round(float(q[1]), 3), .55] for q in (c + t * -1.4 - n * .45, c - n * .45, c + t * 1.4 - n * .45)]
                    break
            else:
                continue
            break
        else:
            ctx.counts['shelter']['no_spot'] += 1
    xy2, k = sign_spot(ctx, kerb_sign, xy, 6.)
    if xy2 is not None:
        t = kerb_sign.t[k]; rht = (ctx.conv or {}).get('driving_side', 'right') == 'right'
        travel = t if (kerb_sign.side[k] < 0) == rht else -t           # buses running along this kerb
        sign_assembly(ctx, xy2, -travel, ['bus_stop'], 'osm', osm=osm, kind='bus_stop_sign')


def place_mapped_sign(ctx, kerb_sign, xy, tags, osm):
    st = ctx.style; conv = st['sign_convention']
    code = str(tags.get('traffic_sign')).lower()
    face = None
    if 'stop' in code or code.endswith(':206'):
        face = st['stop_face']
    elif 'give_way' in code or 'yield' in code or code.endswith(':205'):
        face = 'yield' if conv != 'japan' else None
    elif 'maxspeed' in code or ':274' in code or 'r2-1' in code:
        val = tags.get('maxspeed') or (code.split('[')[1].split(']')[0] if '[' in code else None)
        sp = parse_speed(val)
        face = SF.speed_face(conv, kmh=sp[0], mph=sp[1]) if sp else None
    elif 'no_entry' in code or ':267' in code:
        face = 'no_entry'
    elif 'parking' in code and 'no' not in code:
        face = 'parking'
    if face is None:
        ctx.counts['sign']['osm_unhandled'] += 1
        return
    xy2, k = sign_spot(ctx, kerb_sign, xy, 6.)
    if xy2 is None:
        ctx.counts['sign']['osm_no_spot'] += 1
        return
    t = kerb_sign.t[k]
    d = tags.get('direction') or tags.get('traffic_sign:direction')
    rht = (ctx.conv or {}).get('driving_side', 'right') == 'right'
    # traffic running along this kerb: kerb on its right (RHT) -> travel = t if the kerb is on the right of t
    on_right = kerb_sign.side[k] < 0
    travel = t if on_right == rht else -t
    if d == 'backward':
        travel = -travel
    sign_assembly(ctx, xy2, -travel, [face], 'osm_traffic_sign', osm=osm)


# ------------------------------------------------------------------------------------------------- priors along kerbs
def prior_pass(ctx, kerb, front, gutter, side_lids):
    st = ctx.style; cc = st['country']
    dens = {}

    def street(road, xy):
        key = (road['id'], round(float(xy[0]) / 25), round(float(xy[1]) / 25))
        if key not in dens:
            dens[key] = urban_density(ctx, xy)
        return dens[key]

    def spacing(per_km_side):
        return (lambda road, xy: 1000. / per_km_side if per_km_side > 0 else None)

    # bins: commercial / ordinary urban streets, corners preferred
    bc, bo = st['bin']['per_km']
    bmesh = st['bin']['mesh']; br = SF.MESHES[bmesh][0]

    def bin_spacing(road, xy):
        c, cov = street(road, xy)
        if road['rank'] < 2 or cov < .08:
            return None
        per = bc if c >= 2 else bo
        return 2000. / per if per > 0 else None

    def make_bin(ctx_, kb, k, xy):
        put(ctx_, kb, k, 'bin', bmesh, br, _jit(st['bin']['main'], k), (.02, .02, .02), xy=xy)
        return True
    if bmesh != 'recycle_pair':
        place_along(ctx, kerb, 'bin', bin_spacing, make_bin, br, 'bin')

    # hydrants (pillar share of the regional prior)
    per = st['hydrant']['per_km'] * st['hydrant']['pillar_share']

    def hyd_spacing(road, xy):
        c, cov = street(road, xy)
        return (2000. / per) if per > 0 and road['rank'] >= 2 and cov >= .05 else None

    def make_hyd(ctx_, kb, k, xy):
        mesh = st['hydrant']['mesh']; cols = st['hydrant']['colours']; key = f'{kb.xy[k][0]:.0f},{kb.xy[k][1]:.0f}'
        main = cols[int(h01('hc', key) * len(cols))]
        trim = (.55, .55, .53) if mesh == 'hydrant_us' and h01('ht', key) < .5 else main
        put(ctx_, kb, k, 'hydrant', mesh, SF.MESHES[mesh][0], main, trim, yaw_offset=(h01('hr', key) - .5) * .8, xy=xy)
        return True
    if per > 0:
        place_along(ctx, kerb, 'hydrant', hyd_spacing, make_hyd, .25, 'hydrant', near_junction=(4., 1e9))

    # post boxes on commercial streets (~ one per 700 m of commercial street side)
    pb = st['postbox']

    def pb_spacing(road, xy):
        c, cov = street(road, xy)
        return 1400. if c >= 3 and road['rank'] >= 3 else None

    def make_pb(ctx_, kb, k, xy):
        put(ctx_, kb, k, 'postbox', pb['mesh'], SF.MESHES[pb['mesh']][0], pb['main'], pb['trim'], xy=xy)
        return True
    place_along(ctx, kerb, 'postbox', pb_spacing, make_pb, SF.MESHES[pb['mesh']][0], 'postbox', near_junction=(6., 25.), max_shift=10.)

    # parking meters / pay stations where OSM maps kerbside parking (fee or commercial street)
    pm = st['parking_meter']

    def pm_spacing(road, xy):
        tg = road['tags']
        lanes = [v for k, v in tg.items() if k.startswith('parking:') and k.count(':') == 1 and v in ('lane', 'street_side', 'half_on_kerb', 'on_kerb', 'parallel', 'diagonal')]
        lanes += [v for k, v in tg.items() if k.startswith('parking:lane:') and v in ('parallel', 'diagonal', 'perpendicular')]
        if not lanes:
            return None
        fee = any(v == 'yes' for k, v in tg.items() if k.startswith('parking:') and k.endswith(':fee')) or \
            any(v in ('ticket', 'disc', 'paid') for k, v in tg.items() if 'condition' in k)
        c, cov = street(road, xy)
        if not fee and c < 3:
            return None
        return 14. if pm == 'meter_single' else 70.

    def make_pm(ctx_, kb, k, xy):
        put(ctx_, kb, k, 'parking_meter', pm, SF.MESHES[pm][0], (.12, .13, .14) if pm == 'meter_single' else (.3, .32, .34), (.55, .55, .55), xy=xy)
        return True
    place_along(ctx, kerb, 'parking_meter', pm_spacing, make_pm, SF.MESHES[pm][0], 'meter')

    # newspaper boxes (US / CA downtown corners)
    if st['newsbox']:
        def nb_spacing(road, xy):
            c, cov = street(road, xy)
            return 220. if c >= 4 and road['rank'] >= 3 else None

        def make_nb(ctx_, kb, k, xy):
            n = 2 + int(h01('nbn', k) * 2); ok = 0
            for i in range(n):
                q = xy + kb.t[k] * (i - (n - 1) / 2) * .6
                if ctx_.valid(q, .3) is None:
                    put(ctx_, kb, k, 'newsbox', 'newsbox', .33, [(.45, .03, .02), (.03, .08, .3), (.55, .55, .53), (.02, .15, .06), (.6, .42, .02)][int(h01('nbc', k, i) * 5)],
                        (.05, .05, .05), xy=q); ok += 1
            return ok > 0
        place_along(ctx, kerb, 'newsbox', nb_spacing, make_nb, .9, 'newsbox', near_junction=(6., 20.), max_shift=8.)

    # bicycle racks near commerce (+ frontage clusters of parked two-wheelers)
    tw = st['two_wheel']

    def rack_spacing(road, xy):
        c, cov = street(road, xy)
        return 2000. / (1.5 + 3 * tw['rack_occupancy']) if c >= 3 and road['rank'] >= 2 else None

    def make_rack(ctx_, kb, k, xy):
        return place_racks(ctx_, kb, front, xy, 2 + int(h01('rn', k) * 3), 'prior')
    place_along(ctx, kerb, 'bike_rack', rack_spacing, make_rack, .45, 'rack', near_junction=(8., 1e9), max_shift=8.)

    def frontage_spacing(road, xy):
        c, cov = street(road, xy)
        per = tw['frontage_clusters_per_km'] * (1. if c >= 1 else .35)
        return 2000. / per if per > .2 and cov > .15 and road['rank'] <= 5 else None

    def make_frontage(ctx_, kb, k, xy):
        n = 2 + int(h01('fbn', k) * 5); p0 = kb.xy[k]; t = kb.t[k]; bn = kb.bn[k]
        pos = [p0 + t * (i - (n - 1) / 2) * .62 + bn * .45 for i in range(n)]
        if not all(ctx_.valid(q, .35, clear_entrance=1.3) is None for q in pos):
            return False
        for i, q in enumerate(pos):
            scooter = h01('fsc', k, i) < tw['scooter_share'] * .6
            yaw = math.atan2(bn[1], bn[0]) + (math.pi if h01('ff', k, i) < .5 else 0) + (h01('fa', k, i) - .5) * .2
            ctx_.add('scooter' if scooter else 'bicycle', 'scooter' if scooter else 'bicycle', q, yaw, main=bike_colour('f', k, i), trim=(.02, .02, .02),
                     obstacle=.4 if scooter else .32)
        return True
    place_along(ctx, front, 'parked_bicycles', frontage_spacing, make_frontage, .35, 'frontbike', max_shift=6.)

    # vending machines against walls (regional prior per km of commercial frontage)
    if st['vending_per_km'] > 0:
        def vend_spacing(road, xy):
            c, cov = street(road, xy)
            per = st['vending_per_km'] * (1. if c >= 1 else .5)
            return 2000. / per if cov > .15 else None

        def make_vend(ctx_, kb, k, xy):
            return place_vending(ctx_, kb, xy, 'prior') is not None
        place_along(ctx, front, 'vending', vend_spacing, make_vend, .42, 'vend', max_shift=6.)

    # planters on commercial / pedestrian streets (Europe, East Asia), against walls between entrances
    if st['continent'] in ('Europe', 'Asia'):
        def pl_spacing(road, xy):
            c, cov = street(road, xy)
            return 2000. / (3. if road['hw'] in ('living_street', 'pedestrian') else 1.2) if c >= 2 else None

        def make_pl(ctx_, kb, k, xy):
            mesh = 'planter_box' if h01('pm', k) < .6 else 'planter_round'
            put(ctx_, kb, k, 'planter', mesh, SF.MESHES[mesh][0], _jit((.36, .35, .32), k, .15) if mesh == 'planter_box' else _jit((.3, .2, .15), k, .2),
                (.08, .2, .05), face='wall', xy=xy)
            return True
        place_along(ctx, front, 'planter', pl_spacing, make_pl, .45, 'planter', max_shift=5.)

    # street cabinets: one per signal controller (near a corner) + telecom / power cabinets on urban streets
    for c in (ctx.scene.get('traffic_signals_v1') or {}).get('controllers') or []:
        p = np.asarray(c['position_enu'][:2], float)
        for kb in (front, kerb):
            done = False
            for k in kb.nearest(p, 22.):
                q = depth_xy(ctx, kb, k, .32)
                if ctx.valid(q, .32) is None:
                    put(ctx, kb, k, 'cabinet', 'cabinet', .32, _jit(st['cabinet']['main'], c['id']), (.2, .2, .2), 'signal_controller',
                        face='wall' if kb is front else 'road', xy=q); done = True; break
            if done:
                break

    def cab_spacing(road, xy):
        c, cov = street(road, xy)
        return 900. if cov > .15 and road['rank'] >= 2 else None

    def make_cab(ctx_, kb, k, xy):
        mesh = 'cabinet' if h01('cm', k) < .5 else 'cabinet_small'
        put(ctx_, kb, k, 'cabinet', mesh, SF.MESHES[mesh][0], _jit(st['cabinet']['main'], k), (.2, .2, .2), face='wall', xy=xy)
        return True
    place_along(ctx, front, 'cabinet', cab_spacing, make_cab, .32, 'cabinet', max_shift=8.)

    # corner bollards (old-fabric / commercial corners where the region protects kerbs)
    cp = st['bollard']['corner_prior']
    for ji, jp in enumerate(ctx.junctions):
        if h01('cb', ji) > cp:
            continue
        c, cov = urban_density(ctx, jp)
        if c < 2 or cov < .25:
            continue
        mesh = st['bollard']['historic'] if cov > .45 else st['bollard']['ordinary']
        for k in kerb.nearest(jp, 14.)[:24:6]:
            p0 = kerb.xy[k]; t = kerb.t[k]
            pos = [p0 + t * u for u in (-1.6, 0., 1.6)]
            if all(ctx.valid(q, SF.MESHES[mesh][0], clear_crossing=1.2) is None for q in pos):
                for q in pos:
                    ctx.add('bollard', mesh, q, h01('bq', q[0]) * 6.28, main=bollard_colour(st, mesh, f'{q[0]:.1f}'), trim=(.55, .5, .3), source='prior')

    # drain grates: gutter of kerbed carriageway, ~every 35 m + upstream of each junction end
    def dr_spacing(road, xy):
        return 35. if road['rank'] >= 2 else None

    def make_dr(ctx_, kb, k, xy):
        xy = kb.xy[k]
        if len(ctx_.crossing_ends) and np.min(np.hypot(*(ctx_.crossing_ends - xy).T)) < 2.:
            return False
        zz = ctx_.S.g.at(ctx_.S.asph_z, [xy])[0]
        if not np.isfinite(zz):
            return False
        t = kb.t[k]
        ctx_.add('drain_grate', 'drain_grate', xy, math.atan2(t[1], t[0]), main=(.03, .03, .03), trim=(.02, .02, .02), z=float(zz) + .04, support=2,
                 obstacle=0., occupy=.4)
        return True
    place_along(ctx, gutter, 'drain_grate', dr_spacing, make_dr, 0., 'drain', max_shift=3., allow_carr=True, crowd=False,
                need_sidewalk_clear=False, clear_crossing=0, clear_entrance=0)

    # utility lids / valve covers on sidewalks
    def lid_spacing(road, xy):
        return 28. if road['rank'] >= 2 else None

    def make_lid(ctx_, kb, k, xy):
        mesh = 'utility_lid' if h01('lm', k) < .55 else 'valve_cover'
        t = kb.t[k]
        ctx_.add('utility_lid', mesh, kb.xy[k], math.atan2(t[1], t[0]), main=(.04, .04, .04) if mesh == 'valve_cover' else (.32, .31, .3),
                 trim=(.05, .05, .05), obstacle=0., occupy=.4)
        return True
    place_along(ctx, side_lids, 'utility_lid', lid_spacing, make_lid, 0., 'lid', max_shift=6., crowd=False, need_sidewalk_clear=False,
                clear_crossing=1., clear_entrance=1.)


def place_tactile(ctx, kerb_t):
    """Tactile warning pads at crossing kerb ends (kerb ramps); East-Asian guide strips along sidewalks."""
    st = ctx.style; col = st['tactile']['colour']
    for end in ctx.crossing_ends:
        ks = kerb_t.nearest(end, 2.)
        if not ks:
            continue
        k = ks[0]; t = kerb_t.t[k]; n = kerb_t.n[k]
        width = 2.4 if st['country'] not in ('JP', 'CN', 'KR') else 1.8
        tiles = max(2, int(round(width / .6)))
        for i in range(tiles):
            q = kerb_t.xy[k] + t * (i - (tiles - 1) / 2) * .6
            if ctx.S.g.at(ctx.S.carr, [q])[0] or ctx.S.g.at(ctx.S.bld, [q])[0]:
                continue
            ctx.add('tactile', 'tactile_warn', q, math.atan2(t[1], t[0]), main=col, trim=col, obstacle=0., occupy=0.)
    if not st['tactile']['guide']:
        return


def guide_strips(ctx, band):
    col = ctx.style['tactile']['colour']; n = 0
    for (ri, side), (a, b) in band.groups.items():
        road = ctx.roads[ri]
        if road['rank'] < 5:                                   # guide lines along arterial / collector sidewalks
            continue
        last = -1e9
        for k in range(a, b):
            if band.s[k] - last < 1.0:
                continue
            xy = band.xy[k]
            if len(ctx.crossing_ends) and np.min(np.hypot(*(ctx.crossing_ends - xy).T)) < 1.5:
                continue
            t = band.t[k]
            ctx.add('tactile', 'tactile_guide', xy, math.atan2(t[1], t[0]), main=col, trim=col, obstacle=0., occupy=0.)
            last = band.s[k]; n += 1
    return n


def tree_grates(ctx, trunks, source):
    S = ctx.S; g = S.g; n = 0
    for xy in trunks:
        xy = np.asarray(xy, float)
        if not g.at(S.side, [xy])[0] or float(g.at(S.dC, [xy])[0]) < .55:
            continue
        i, j = g.ij([xy])
        nx, ny = float(S.nx[i, j][0]), float(S.ny[i, j][0])
        size = 1.2 if float(g.at(S.dC, [xy])[0]) > .75 else .9
        ctx.add('tree_grate', 'tree_grate', xy, math.atan2(-nx, ny), scale=(size, size, 1.), main=(.03, .03, .03), trim=(.12, .09, .06),
                source=source, obstacle=0., occupy=0.)
        n += 1
    return n


# ------------------------------------------------------------------------------------------------- street trees (OSM)
def street_trees(ctx):
    """OSM natural=tree nodes and tree_row ways that no rendered tree represents -> CanopyV1 proxies (canopy_trees_v1 records)."""
    import canopy_trees_v1 as CT
    sc = ctx.scene
    biome = ((sc.get('canopy_trees_v1') or {}).get('biome') or ((sc.get('ground_materials') or {}).get('surface_classes_v3') or {}).get('biome') or 'temperate')
    cand = []
    for n in ctx.nodes:
        if n['tags'].get('natural') == 'tree':
            cand.append((np.asarray(n['xy'], float), n['tags'], n['id']))
    for w in ctx.ways:
        if w['tags'].get('natural') != 'tree_row':
            continue
        line = LineString(w['xy'])
        if line.length < 4:
            continue
        sp = 7. + 3. * h01('rowsp', w['id'])
        for k, s in enumerate(np.arange(sp / 2, line.length, sp)):
            q = line.interpolate(s)
            cand.append((np.array([q.x, q.y]), w['tags'], f"{w['id']}_{k}"))
    S = ctx.S; g = S.g
    kept = []; stats = defaultdict(int)
    existing = ctx.trunk_tree
    from scipy.spatial import cKDTree
    for xy, tags, tid in cand:
        if not shapely.contains_xy(ctx.core, *xy):
            stats['outside_core'] += 1; continue
        i, j = g.ij([xy])
        if S.carr[i, j][0] or float(S.dC[i, j][0]) < .7:
            stats['on_carriageway'] += 1; continue
        if S.bld[i, j][0] or float(S.dB[i, j][0]) < 1.2:
            stats['building'] += 1; continue
        if S.wet[i, j][0]:
            stats['water'] += 1; continue
        if existing is not None and existing.query(xy)[0] < 2.5:
            stats['represented'] += 1; continue
        if ctx.corridor_free(xy, .3) < MIN_CORRIDOR_FREE:
            stats['walk_corridor'] += 1; continue
        if kept and np.min(np.hypot(*(np.asarray([k[0] for k in kept]) - xy).T)) < 2.5:
            stats['duplicate'] += 1; continue
        kept.append((xy, tags, tid))
    if not kept:
        return [], dict(stats), None
    e = np.array([k[0][0] for k in kept]); nn = np.array([k[0][1] for k in kept])
    chm = np.full(len(kept), np.nan)
    if (sc.get('canopy_evidence') or {}).get('status') == 'ready':
        try:
            # tallest CHM value within ~2 m of the trunk (the crown top, not the trunk pixel)
            best = np.full(len(kept), np.nan)
            for dx, dy in ((0, 0), (1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5)):
                v = np.asarray(CT.chm_points(sc, e + dx, nn + dy), float)
                best = np.fmax(best, v)
            chm = best
        except Exception as error:  # noqa: BLE001
            stats['chm_error'] = repr(error)[:120]
    trees = []
    for k, (xy, tags, tid) in enumerate(kept):
        h = None
        try:
            h = float(str(tags.get('height', '')).replace('m', '').strip()) if tags.get('height') else None
        except ValueError:
            h = None
        src = 'osm_height' if h else None
        if h is None and np.isfinite(chm[k]) and chm[k] >= 3.:
            h = float(chm[k]); src = 'chm_v2'
        if h is None:
            h = 5.5 + 4. * h01('th', tid); src = 'street_tree_prior'
        h = float(np.clip(h, 3., 28.))
        leaf = tags.get('leaf_type', '')
        genus = (tags.get('genus') or tags.get('species') or tags.get('taxon') or '').lower()
        if any(p in genus for p in ('phoenix', 'washingtonia', 'cocos', 'palm', 'trachycarpus', 'syagrus', 'roystonea')):
            kind = 'palm'; mesh = CT.palm_mesh(h, tid, 'phoenix' in genus or biome in CT.DATE_PALM_BIOMES)
        elif leaf == 'needleleaved' or any(p in genus for p in ('pinus', 'picea', 'abies', 'cedrus', 'cupressus', 'taxus', 'thuja', 'juniperus')):
            kind = 'conifer'; mesh = CT.conifer_mesh(h, tid, False)
        else:
            kind = 'broadleaf'; mesh = CT.broadleaf_mesh(min(h, 7.9) if h < 8 else h, tid, biome)
        try:
            d = float(str(tags.get('diameter_crown', '')).replace('m', '').strip()) if tags.get('diameter_crown') else None
        except ValueError:
            d = None
        if d is None:
            d = 2 * CT.crown_radius(kind, h, biome) * (.75 if kind == 'broadleaf' else 1.)
        dB = float(g.at(S.dB, [xy])[0])
        d = float(np.clip(d, 2., min(14., 2 * dB + 2.5)))     # pruned clear of facades
        trees.append(dict(e=float(xy[0]), n=float(xy[1]), h=h, d=d, kind=kind, mesh=mesh, yaw=360. * h01('ty', tid),
                          seed=h01('ts', tid), shade=.92 + .1 * h01('tsh', tid), src=src, id=str(tid)))
        stats[src] += 1
    try:
        colours = CT.crown_colours(trees, CT.CanopyImagery(sc), biome)
    except Exception as error:  # noqa: BLE001
        colours = dict(error=repr(error)[:200])
        for t in trees:
            t['rgb'] = [1., 1., 1.]
    groups = defaultdict(list)
    for t in trees:
        groups[t['mesh']].append(t)
    out = []
    TREE_DIR.mkdir(parents=True, exist_ok=True)
    for mesh, rows in sorted(groups.items()):
        arr = np.array([[t['e'], t['n'], np.nan, t['yaw'], t['h'], t['d'], t['seed'], t['shade'], *t['rgb']] for t in rows], '<f4')
        blob = arr.tobytes(); sha = hashlib.sha256(blob).hexdigest()
        f = TREE_DIR / f'{sha[:20]}.bin'
        f.write_bytes(blob)
        nh, nd = CT.NATIVE[mesh]
        out.append(dict(mesh=CT.MESH[mesh], key=mesh, file=f.relative_to(ROOT).as_posix(), sha256=sha, stride=11, count=len(rows),
                        native_height_m=nh, native_crown_m=nd))
    return out, dict(stats, biome=biome, colours={k: v for k, v in colours.items() if k in ('target_chroma', 'crowns_sampled', 'imagery_resolved', 'error')}), trees


# ------------------------------------------------------------------------------------------------- overhead distribution lines
def overhead_lines(ctx, kerb):
    """Region-typical overhead low-voltage / telecom lines on ordinary urban streets: poles in the kerb zone of one side,
    spans between consecutive poles, service drops to adjacent buildings. Skipped where the scene already has utilities."""
    st = ctx.style; share = st['overhead']['share']
    if share <= 0 or (ctx.scene.get('utilities') or {}).get('poles'):
        return dict(poles=[], spans=[], drops=[]), dict(skipped='scene utilities present' if share > 0 else 'regional share 0')
    pole_mesh = st['overhead']['pole']
    spacing = 30. if pole_mesh == 'pole_concrete' else 38.
    poles, spans, drops = [], [], []
    stats = defaultdict(int)
    tall = np.asarray(ctx.bld_h) if len(ctx.bld_h) else np.zeros(0)
    for (ri, side), (a, b) in kerb.groups.items():
        road = ctx.roads[ri]
        if road['rank'] < 1 or road['rank'] > 5 or road['line'].length < 25:
            continue
        if side != (1 if h01('ohside', road['id']) < .5 else -1):
            continue
        mid = kerb.xy[(a + b) // 2]
        c, cov = urban_density(ctx, mid)
        if cov < .1:
            stats['not_urban'] += 1; continue
        # dense high-rise cores carry their lines underground
        near = ctx.bld_tree.query_ball_point(mid, 60.) if ctx.bld_tree is not None else []
        hmed = float(np.median(tall[near])) if len(near) else 0.
        p = share * (1. if hmed < 18 else (.45 if hmed < 30 else .1))
        if road['rank'] >= 6:
            p *= .4
        if h01('oh', road['id']) > p:
            stats['prior_underground'] += 1; continue
        s = kerb.s[a:b]; L = road['line'].length
        prev = None
        for tgt in np.arange(h01('ohph', road['id']) * spacing, L, spacing):
            lo, hi = np.searchsorted(s, tgt - 5), np.searchsorted(s, tgt + 5)
            got = None
            for k in (np.arange(lo, hi) + a)[np.argsort(np.abs(s[lo:hi] - tgt))][:10]:
                if ctx.valid(kerb.xy[k], .2, clear_crossing=1.5, clear_entrance=1.2) is None:
                    got = k; break
            if got is None:
                prev = None; continue
            xy = kerb.xy[got]; hgt = (10.5 if pole_mesh == 'pole_concrete' else 9.5) + 1.5 * h01('ph', xy[0], xy[1])
            pid = len(poles)
            zz, code = ctx.S.z([xy])
            poles.append(dict(id=pid, xy=[round(float(xy[0]), 3), round(float(xy[1]), 3)], z=round(float(zz[0]), 3), sup=int(code[0]), h=round(hgt, 2),
                              t=[round(float(v), 4) for v in kerb.t[got]], n=[round(float(v), 4) for v in kerb.n[got]],
                              transformer=bool(h01('tr', pid, road['id']) < .28)))
            ctx._occupy(xy, .5)
            ctx.items.append(dict(kind='utility_pole', mesh=pole_mesh, xy=poles[-1]['xy'], z=poles[-1]['z'], sup=poles[-1]['sup'],
                                  yaw=round(math.atan2(kerb.t[got][1], kerb.t[got][0]), 4), s=[1., 1., round(hgt, 2)],
                                  c=[.42, .42, .4, .3, .3, .3] if pole_mesh == 'pole_concrete' else [.14, .075, .032, .3, .3, .3],
                                  f=0, src='overhead_prior', ob=.18))
            ctx.counts['utility_pole']['overhead_prior'] += 1
            if prev is not None:
                q = poles[prev]; d = math.dist(q['xy'], poles[-1]['xy'])
                line = LineString([q['xy'], poles[-1]['xy']])
                hit = ctx.qa.bld_tree.query(line.buffer(.4), predicate='intersects') if ctx.qa.bld_tree is not None else []
                if d < 55 and not len(hit):
                    spans.append(dict(a=prev, b=pid, sag_m=round(.012 * d + .15, 3)))
                else:
                    stats['span_blocked'] += 1
            # service drops to buildings within 14 m on either side (one or two per pole)
            for sgn in (1, -1):
                if h01('drop', pid, sgn) > .55:
                    continue
                dirv = kerb.n[got] * sgn
                ray = LineString([xy, xy + dirv * 16])
                if ctx.qa.bld_tree is None:
                    break
                hits = ctx.qa.bld_tree.query(ray, predicate='intersects')
                best = None
                for bi in hits:
                    inter = ray.intersection(ctx.qa.bld_polys[bi].exterior)
                    if inter.is_empty:
                        continue
                    pts = shapely.get_coordinates(inter)
                    dd = np.hypot(*(pts - xy).T); kk = int(np.argmin(dd))
                    if best is None or dd[kk] < best[0]:
                        best = (float(dd[kk]), pts[kk], bi)
                if best and 2.5 < best[0] < 15.:
                    b = ctx.qa.bld[best[2]]
                    if b['top'] - b['base'] >= 5.5:
                        drops.append(dict(pole=pid, xy=[round(float(best[1][0]), 3), round(float(best[1][1]), 3)], z=round(float(b['base']) + 4.6, 3)))
            prev = pid
    return dict(poles=poles, spans=spans, drops=drops), dict(stats, poles=len(poles), spans=len(spans), drops=len(drops), style=pole_mesh)


# ------------------------------------------------------------------------------------------------- shop fronts
PALETTE = {'latin': [(.02, .02, .02), (.6, .6, .58), (.03, .12, .06), (.25, .02, .03), (.02, .04, .15), (.4, .3, .12), (.12, .12, .12),
                     (.5, .05, .03), (.04, .2, .25)],
           'cjk': [(.6, .02, .02), (.02, .05, .4), (.6, .45, .02), (.6, .6, .58), (.02, .3, .08), (.02, .02, .02), (.55, .12, .02),
                   (.3, .02, .3), (.02, .35, .45)]}


def shopfronts(ctx):
    """Fascia boards above storefront openings and projecting blade signs (pseudo-glyph faces, no real text or brands)."""
    st = ctx.style; script = st['fascia_script']; qa = ctx.qa
    rows = SF.ATLAS_GRID
    first = 0 if script == 'latin' else rows * rows // 2
    n_fascia = n_blade = 0
    for b in qa.bld:
        rec = ctx.scene['buildings'][b['k']]
        if ((rec.get('massing_v1') or {}).get('replaces_outline')):
            continue
        fd = rec.get('facade_detail') or {}; ring = (rec.get('roof_detail') or {}).get('wall_ring')
        if not ring or not fd.get('edges') or len(fd['edges']) != len(ring):
            continue
        mods = [m for m in ((fd.get('typology_v1') or {}).get('modules') or []) if m.get('role') == 'awning']
        base = float(b['base'])
        floors = int(fd.get('floors') or 1); fh = float(fd.get('floor_height_m') or 3.2)
        for i, e in enumerate(fd['edges']):
            ops = [o for o in e['openings'] if o.get('storefront') and not o.get('v5_skip')]
            if not ops:
                continue
            a = np.asarray(ring[i][:2], float); c = np.asarray(ring[(i + 1) % len(ring)][:2], float)
            L = float(np.hypot(*(c - a)))
            if L < 2:
                continue
            t = (c - a) / L; n = np.array([t[1], -t[0]])
            mid = a + t * L / 2
            if b['poly'].contains(Point(*(mid + n * .3))):
                n = -n
            above = [o['z0'] for o in e['openings'] if not o.get('storefront') and o['z0'] > 1.5]
            ceiling = min(above) - .12 if above else None
            for o in ops:
                key = f"{b['id']}:{i}:{o['x0']}"
                w = o['x1'] - o['x0'] + .2; cx = (o['x0'] + o['x1']) / 2
                awn = any(abs(m['position_m'][2] - (o['z1'] + .12)) < .05 and np.hypot(*(np.asarray(m['position_m'][:2]) - (a + t * cx + n * .65))) < .5 for m in mods)
                z0 = o['z1'] + (.32 if awn else .08); hgt = .45 + .25 * h01('fh', key)
                if ceiling is not None:
                    hgt = min(hgt, ceiling - z0)
                if hgt < .28:
                    continue
                p = a + t * cx + n * .05
                pal = PALETTE[script]
                bg = pal[int(h01('fb', key) * len(pal))]
                glyph = (.85, .85, .8) if sum(bg) < 1. else (.02, .02, .02)
                if h01('fg', key) < .15:
                    glyph = (.6, .45, .1)
                cell = first + int(h01('fc', key) * (rows * rows // 2))
                ctx.items.append(dict(kind='fascia', mesh='fascia', xy=[round(float(p[0]), 3), round(float(p[1]), 3)], z=round(base, 3), sup=3,
                                      dz=round(z0 + hgt / 2, 3), yaw=round(math.atan2(n[1], n[0]), 4), s=[.1, round(w, 3), round(hgt, 3)],
                                      c=[*bg, *glyph], f=cell, src='storefront', bld=str(b['id'])))
                n_fascia += 1
            # one projecting sign per storefront edge (regional share), at the edge's last storefront
            key = f"{b['id']}:{i}:blade"
            if h01('bl', key) < st['blade_signs']:
                o = ops[-1]
                x = min(L - .35, o['x1'] + .35)
                cjk = script == 'cjk'
                top_cap = float(b['top'] - b['base']) - .6
                hgt = min(max(1.2, (floors - 1) * fh * (.5 + .4 * h01('bh', key))), 6.) if cjk and floors >= 3 else .55
                z0 = max(o['z1'] + .4, 2.8)
                if z0 + hgt > top_cap:
                    hgt = top_cap - z0
                if hgt < .4:
                    continue
                w = (.45 + .2 * h01('bw', key)) if cjk else .6
                p = a + t * x + n * (.12 + w / 2)
                pal = PALETTE[script]; bg = pal[int(h01('bb', key) * len(pal))]
                glyph = (.85, .85, .8) if sum(bg) < 1. else (.02, .02, .02)
                cell = first + int(h01('bc', key) * (rows * rows // 2))
                ctx.items.append(dict(kind='blade_sign', mesh='blade_sign', xy=[round(float(p[0]), 3), round(float(p[1]), 3)], z=round(base, 3), sup=3,
                                      dz=round(z0 + hgt / 2, 3), yaw=round(math.atan2(t[1], t[0]), 4), s=[.1, round(w, 3), round(hgt, 3)],
                                      c=[*bg, *glyph], f=cell, src='storefront', bld=str(b['id']), vertical=bool(cjk and hgt > 1.)))
                n_blade += 1
    ctx.counts['fascia']['storefront'] = n_fascia; ctx.counts['blade_sign']['storefront'] = n_blade


# ------------------------------------------------------------------------------------------------- street names
def street_names(ctx, kerb_sign, front):
    """Street-name signs at junction corners: blades on a post (or on the stop-sign post) or plates on the corner wall."""
    net = ctx.net
    if net is None:
        return
    st = ctx.style; conv = st['sign_convention']; style = st['street_name']; rht = (ctx.conv or {}).get('driving_side', 'right') == 'right'
    done = set()
    for c in net.clusters.values():
        if c['kind'] != 'junction' or len(c['ends']) < 3:
            continue
        names = {}
        for e_id, end in c['ends']:
            nm = net.edges[e_id]['tags'].get('name')
            if nm and net.edges[e_id]['rank'] >= 2:
                names.setdefault(nm, (e_id, end))
        if len(names) < 1:
            continue
        for nm, (e_id, end) in sorted(names.items()):
            if (c['id'], nm) in done or h01('sn', c['id'], nm) > .85 or (st['street_name'] == 'sparse' and net.edges[e_id]['rank'] < 5):
                continue
            e = net.edges[e_id]
            s = e['length'] - e['setback'][end] + 1.5 if end == 'b' else e['setback'][end] - 1.5
            p, t, _ = _edge_frame(e, s)
            if end == 'a':
                t = -t                                     # t: toward the junction
            corner = p + _right(t, rht) * (e['width'] / 2 + .45)
            if style == 'wall':
                for k in front.nearest(corner, 7.):
                    q = front.xy[k]; bn = front.bn[k]
                    if abs(float(bn @ t)) > .5:            # wall must face the street, not the cross street
                        continue
                    dB = float(ctx.S.g.at(ctx.S.dB, [q])[0])
                    wall = q - bn * (dB - .025)
                    zz, code = ctx.S.z([q])
                    ctx.add('street_name', 'sign_wall_plate', wall, math.atan2(bn[1], bn[0]), scale=(1., .7, .26), main=(1, 1, 1), trim=(.4, .4, .4),
                            cell=SF.cell(conv, 'street_name'), source='osm_name', z=float(zz[0]), support=int(code[0]), obstacle=0., occupy=0.,
                            extra=dict(dz=3.2, face='street_name', name=nm))
                    done.add((c['id'], nm)); break
                continue
            pole = ctx.sign_poles.get((c['id'], e_id, end))
            if pole is not None:
                xy, top, tt, base = pole
                base['s'][2] = round(top + .5, 3)
                z0 = top + .25; sup_z = base['z']; sup = base['sup']
            else:
                xy, k = sign_spot(ctx, kerb_sign, corner, 3.)
                if xy is None:
                    continue
                zz, code = ctx.S.z([xy]); sup_z, sup = float(zz[0]), int(code[0])
                z0 = 2.6
                ctx.add('sign_post', st['sign_post'], xy, 0., scale=(1., 1., z0 + .3), main=(.42, .43, .44), trim=(.3, .3, .3), source='osm_name',
                        z=sup_z, support=sup, obstacle=.06, occupy=.3)
            n = np.array([-t[1], t[0]])
            ctx.add('street_name', 'sign_blade', np.asarray(xy), math.atan2(n[1], n[0]), scale=(1., .9 if conv == 'mutcd' else .7, .2), main=(1, 1, 1),
                    trim=(.4, .4, .4), cell=SF.cell(conv, 'street_name'), source='osm_name', z=sup_z, support=sup, obstacle=0., occupy=0.,
                    extra=dict(dz=round(z0, 3), face='street_name', name=nm))
            done.add((c['id'], nm))


# ------------------------------------------------------------------------------------------------- driver
SCOOTERS = ('V3_ScooterVario', 'V3_ScooterVino')


def mesh_table():
    """Mesh name -> list of [asset path, dx, dy, dz (m, local)]: procedural street furniture under /Game/StreetFurnitureV1
    (tools/street_furniture_v1_blender.py + tools/author_street_furniture_v1.py) and catalogue scooters (body + wheels)."""
    out = {m: dict(parts=[[f'/Game/StreetFurnitureV1/SM_SF_{m}.SM_SF_{m}', 0., 0., 0.]], cull_m=v[1], shadow=v[2]) for m, v in SF.MESHES.items()}
    try:
        r = json.loads((ROOT / 'data/assets/vehicles/ground_catalog_v3.json').read_text())['models'][SCOOTERS[0]]
        out['scooter']['parts'] = [[r['mesh_path'], 0., 0., 0.]] + [[w['mesh_path'], *w['centre_m']] for w in r.get('wheels', [])]
    except (OSError, KeyError, ValueError):
        out['scooter']['parts'] = out['bicycle']['parts']
    return out


def prepare(path, network=False, plot=None, dry=False, log=print):
    t0 = time.time()
    ctx = Context(path, network, log)
    S = ctx.S; g = S.g
    near_road = S.dC <= 9.
    open_ = ~S.carr & ~S.bld & ~S.wet
    kerb = Kerb(ctx, open_ & (S.dC >= .35) & (S.dC <= .55), 'kerb')
    kerb_sign = Kerb(ctx, open_ & (S.dC >= .3) & (S.dC <= SIGN_HI), 'sign')
    front = Kerb(ctx, open_ & near_road & (S.dB >= .35) & (S.dB <= .6) & (S.dC >= 1.1), 'frontage')
    from scipy.ndimage import distance_transform_edt
    dS = (distance_transform_edt(~S.side) * g.cell).astype(np.float32)
    gutter = Kerb(ctx, S.carr & (S.dCin >= .18) & (S.dCin <= .32) & (dS <= .5), 'gutter')
    lids = Kerb(ctx, S.side & (S.dC >= .9) & (S.dC <= 1.6) & (S.dB >= .8), 'sidewalk')
    guide = Kerb(ctx, S.side & (S.dC >= 1.05) & (S.dC <= 1.3) & (S.dB >= 1.0) & (S.dC + S.dB >= 2.6), 'guide') if ctx.style['tactile']['guide'] else None
    log(f"zones kerb={len(kerb.xy)} sign={len(kerb_sign.xy)} frontage={len(front.xy)} gutter={len(gutter.xy)} sidewalk={len(lids.xy)} {time.time() - t0:.1f}s")
    # 1. street trees from OSM (their trunks claim space first), tree grates under every sidewalk trunk
    tree_groups, tree_stats, trees = street_trees(ctx)
    for t in trees or []:
        ctx._occupy((t['e'], t['n']), .9)
    tree_grates(ctx, ctx.trunks, 'existing_tree')
    tree_grates(ctx, [(t['e'], t['n']) for t in trees or []], 'osm_tree')
    log(f"street trees {sum(gr['count'] for gr in tree_groups)} {dict((k, v) for k, v in tree_stats.items() if k != 'colours')} {time.time() - t0:.1f}s")
    # 2. regulatory signs from the lane network, crossings, street names
    place_signs(ctx, kerb_sign)
    place_crossing_signs(ctx, kerb_sign)
    street_names(ctx, kerb_sign, front)
    log(f"signs {sum(1 for i in ctx.items if i['kind'] in ('sign', 'street_name'))} {time.time() - t0:.1f}s")
    # 3. tactile paving, mapped furniture, priors
    place_tactile(ctx, kerb)
    if guide is not None:
        guide_strips(ctx, guide)
    mapped_pass(ctx, kerb, front, kerb_sign)
    log(f"mapped pass items={len(ctx.items)} {time.time() - t0:.1f}s")
    prior_pass(ctx, kerb, front, gutter, lids)
    log(f"prior pass items={len(ctx.items)} {time.time() - t0:.1f}s")
    # 4. overhead lines, shop fronts
    overhead, oh_stats = overhead_lines(ctx, kerb)
    shopfronts(ctx)
    obstacles = []
    for it in ctx.items:
        if it.get('obstacles'):
            obstacles += it['obstacles']
        elif it.get('ob', 0) > 0 and it['kind'] not in ('sign', 'fascia', 'blade_sign', 'street_name'):
            obstacles.append([it['xy'][0], it['xy'][1], it['ob']])
    for t in trees or []:
        obstacles.append([round(t['e'], 3), round(t['n'], 3), .3])
    counts = {k: dict(v) for k, v in sorted(ctx.counts.items())}
    totals = defaultdict(int)
    for it in ctx.items:
        totals[it['kind']] += 1
    sc = ctx.scene
    inputs = {k: canonical_sha(sc.get(k)) for k in ('roads', 'buildings', 'road_surfaces', 'connected_junction_surfaces') +
              (('street_ground_v1',) if sc.get('street_ground_v1') else ())}
    gen = Path(__file__)
    key = dict(schema_version=1, generator='tools/prepare_street_furniture_v1.py',
               generator_sha256=hashlib.sha256(gen.read_bytes()).hexdigest(),
               model_sha256=hashlib.sha256((ROOT / 'tools/street_furniture_v1.py').read_bytes()).hexdigest(),
               style={k: v for k, v in ctx.style.items()}, osm=ctx.osm_source, crowd=ctx.crowd_file, inputs_sha256=inputs,
               meshes=mesh_table(), custom_data=SF.CUSTOM_DATA, atlas=dict(grid=SF.ATLAS_GRID, cells=SF.CELLS),
               item_fields=dict(kind='category', mesh='mesh name (meshes)', xy='ENU m', z='support height m', sup='0 rendered terrain (native resamples), 1 sidewalk top, 2 asphalt top, 3 building base',
                                dz='height of the pivot above the support m', yaw='ENU rad (local +X)', s='scale (x, y, z)', c='main rgb + trim rgb (linear)',
                                f='atlas cell', src='evidence', ob='crowd obstacle radius m'),
               items=ctx.items, obstacles=obstacles, obstacle_fields=['x', 'y', 'radius_m'],
               street_trees=dict(groups=tree_groups, stats=tree_stats, leaf_tint=(sc.get('canopy_trees_v1') or {}).get('leaf_tint'),
                                 leaf_area_index=(sc.get('canopy_trees_v1') or {}).get('leaf_area_index'),
                                 record='canopy_trees_v1 stride 11: east, north, NaN, yaw_deg, height, crown_d, seed, shade, r, g, b'),
               overhead=dict(overhead, stats=oh_stats, cables=dict(primary=3, telecom=2 if ctx.style['country'] != 'JP' else 4)),
               counts=dict(totals=dict(sorted(totals.items())), detail=counts),
               limitations=['Positions of unmapped furniture, trees in pits, overhead lines and shop signs are seeded regional priors, not surveyed inventories',
                            'Sign faces are procedural generic legends (no fonts of record, no real street-name text, no logos); regulatory meaning follows the lane-network control inference',
                            'Fascia / blade signs carry pseudo-glyph placeholders, not real shop names or brands',
                            'Kerb ramps: tactile pads only; the kerb is not lowered' if not sc.get('street_ground_v1') else
                            'Kerb ramps are street_ground_v1 drop kerbs (flat 0.8 m landing under the tactile pads)'])
    log(f"items={len(ctx.items)} obstacles={len(obstacles)} totals={dict(totals)} {time.time() - t0:.1f}s")
    if plot:
        debug_plot(ctx, plot, overhead)
    if not dry:
        import scene_io_v1
        cur = json.loads(Path(path).read_text(encoding='utf-8'))
        now = {k: canonical_sha(cur.get(k)) for k in inputs}
        if now != inputs:
            raise scene_io_v1.StaleInputs(f'{Path(path).name}: inputs changed while preparing street furniture; re-run')
        scene_io_v1.update_scene_keys(path, {KEY: key})
        log(f'wrote {KEY} into {path}')
    rep = ROOT / 'reports/street_furniture_v1' / f'{Path(path).stem}.json'
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(dict(scene=Path(path).name, seconds=round(time.time() - t0, 1), style=ctx.style, counts=key['counts'],
                                   street_trees=tree_stats | dict(groups=len(tree_groups), trees=sum(gr['count'] for gr in tree_groups)),
                                   overhead=oh_stats, obstacles=len(obstacles)), indent=1, default=str), encoding='utf-8')
    return key


def debug_plot(ctx, path, overhead):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    S = ctx.S; g = S.g
    fig, ax = plt.subplots(figsize=(16, 16), dpi=110)
    img = np.zeros((g.H, g.W, 3), np.float32) + .95
    img[S.side] = (.75, .75, .72); img[S.carr] = (.35, .35, .37); img[S.bld] = (.85, .7, .55); img[S.wet] = (.5, .65, .9)
    ax.imshow(img[::2, ::2], extent=(g.west, g.west + g.W * g.cell, g.north - g.H * g.cell, g.north), interpolation='nearest')
    col = {'sign': 'red', 'sign_post': 'red', 'bin': 'black', 'bollard': 'purple', 'hydrant': 'orange', 'postbox': 'blue', 'bike_rack': 'cyan',
           'bicycle': 'teal', 'scooter': 'teal', 'shelter': 'magenta', 'cabinet': 'olive', 'vending': 'yellow', 'planter': 'green', 'tree_grate': 'darkgreen',
           'drain_grate': 'grey', 'tactile': 'gold', 'fascia': 'pink', 'blade_sign': 'pink', 'utility_pole': 'brown', 'street_name': 'navy'}
    for it in ctx.items:
        c = col.get(it['kind'], 'k')
        ax.plot(it['xy'][0], it['xy'][1], '.', ms=3, color=c)
    for t in (ctx.scene.get(KEY) or {}).get('street_trees', {}).get('groups', []):
        pass
    for p in overhead['poles']:
        ax.plot(p['xy'][0], p['xy'][1], 's', ms=3, color='brown')
    if len(ctx.walk_a):
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(np.stack([ctx.walk_a, ctx.walk_b], 1), colors='lime', linewidths=.4))
    ax.set_aspect('equal'); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scenes', nargs='+', type=Path)
    ap.add_argument('--network', action='store_true', help='allow an Overpass fetch when the scene has no local OSM extract')
    ap.add_argument('--plot', type=Path, help='debug plot PNG (single scene)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    for s in a.scenes:
        prepare(s, a.network, a.plot if len(a.scenes) == 1 else None, a.dry_run, log=lambda *x: print('[street_furniture]', *x, flush=True))


if __name__ == '__main__':
    main()
