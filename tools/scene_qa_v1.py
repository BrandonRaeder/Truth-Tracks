"""MIT. Scene QA v1: offline spatial / semantic checks of a prepared scene (CPU, scene data only; renders optional).

Mirrors what the native runtime builds from a scene file, then looks for things a viewer would call wrong:

  building_in_water     core building footprints over a rendered water surface (OSM houseboat / pier / floating tags
                        are expected there: severity info; everything else: mapping or water-polygon error)
  building_overlap      core buildings interpenetrating each other (massing parts / relation pieces excluded)
  building_on_carriageway
                        core buildings on the carriageway of a traffic road (lane network roads: centreline through the
                        outline = high; >= 1 m into the carriageway = medium; else low). Open structures a vehicle passes
                        under (tools/building_structures_v1.py) are not obstacles. tools/osm_align_v1.py removes these.
  building_open_structure_solid
                        OSM building=roof / carport / canopy / open shelters drawn as solid prisms (medium); drawn on the
                        legacy canopy path (corner columns, unmapped 6.2 m height: low); open_structure_v1 slab on posts: info
  object_floating / object_buried
                        point objects whose native ground height differs from the rendered surface under them:
                        stored-z layers (rocks, outcrops, deadwood) and TerrainHeight-placed layers (street lights,
                        utility poles, signal heads: bilinear DEM, no v3 bank shaping, no baked road surface)
  object_in_water       trees / shrubs / furniture / rocks standing in rendered water (natively not culled)
  tree_on_road / tree_in_building / shrub_on_road / furniture_in_building
  vehicle_over_water    lane-traffic trips over standing water (OSM ice roads: the paved strip is dropped natively but
                        the contact road is kept, so the vehicle drives on the lake), or over any water off a bridge
  vehicle_in_building / vehicle_off_road
  pedestrian_in_water / pedestrian_in_building / pedestrian_on_carriageway  (crowd_navigation_v1 walk graph, non-crossing
                        edges only)
  camera_*              benchmark / inspection cameras below water, inside buildings, under the terrain, facing a wall
                        within a few metres, frame fraction occluded within 3 m (ray cast against heightfield, building
                        prisms and tree crowns)
  render_*              (--renders) NaN / black / clipped frames, large uniform regions (missing material / default grey)

Every check is generic (scene data only; nothing location-specific). Report: reports/scene_qa_v1/<scene>.json with per
category counts by severity (high / medium / low / info) and up to --max-items located examples (ENU metres).

Usage:
  scene_qa_v1.py data/scenes/<scene>.json [...] [--glob '*_classes_v3.json'] [--renders DIR_OR_GLOB] [--jobs N]
  scene_qa_v1.py --summary          (table of the existing reports)
"""
import argparse
import datetime
import fnmatch
import glob as globmod
import hashlib
import json
import math
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
OUT_DIR = ROOT / 'reports' / 'scene_qa_v1'
SEVERITIES = ('high', 'medium', 'low', 'info')

# Tags that legitimately put a building on / over water (OSM wiki: building=houseboat, floating=yes, man_made=pier ...).
WATER_BUILDING_TAGS = (('building', 'houseboat'), ('floating', 'yes'), ('man_made', 'pier'), ('man_made', 'jetty'),
                       ('man_made', 'breakwater'), ('man_made', 'quay'), ('man_made', 'floating_storage'),
                       ('building', 'boathouse'), ('building', 'pier'), ('building', 'boat'), ('bridge', 'yes'),
                       ('building', 'bridge'), ('location', 'overground'), ('waterway', 'boatyard'),
                       ('leisure', 'marina'), ('man_made', 'pumping_station'))


OPEN_STRUCTURES = {"roof", "carport", "canopy", "grandstand", "fuel_station"}


def water_tagged(tags):
    tags = tags or {}
    if any(tags.get(k) == v for k, v in WATER_BUILDING_TAGS):
        return True
    if 'bridge:support' in tags or tags.get('bridge:structure') or tags.get('building') == 'bridge':
        return True
    return False


# ------------------------------------------------------------------------------------------------------------- loading
def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def read_ttc1(path):
    b = (ROOT / path).read_bytes()
    magic, ver, nv, ni = struct.unpack_from('<4sIII', b, 0)
    if magic != b'TTC1':
        raise ValueError(f'{path}: not TTC1')
    off = 16
    v = np.frombuffer(b, '<f4', nv * 4, off).reshape(nv, 4).astype(float); off += nv * 16
    f = np.frombuffer(b, '<u4', ni, off).astype(np.int64)
    return v[:, :3], f.reshape(-1, 3)


def read_ttb1(path):
    b = (ROOT / path).read_bytes()
    magic, ver, count, n = struct.unpack_from('<4sIII', b, 0)
    if magic != b'TTB1':
        raise ValueError(f'{path}: not TTB1')
    off = 16; per = (n + 1) ** 2; out = {}
    for _ in range(count):
        q, nn, _mask = struct.unpack_from('<III', b, off); off += 12
        out[int(q)] = np.frombuffer(b, '<f4', per, off).reshape(n + 1, n + 1).astype(float); off += per * 4
    return out, n


def read_ttl1(path):
    b = (ROOT / path).read_bytes(); off = 0
    magic, ver, n, ticks, dt = struct.unpack_from('<4sIIId', b, off); off += struct.calcsize('<4sIIId')
    if magic != b'TTL1':
        raise ValueError(f'{path}: not TTL1')
    out = []
    for _ in range(n):
        m, = struct.unpack_from('<I', b, off); off += 4
        P = np.frombuffer(b, '<f8', m * 3, off).reshape(m, 3); off += m * 24
        SV = np.frombuffer(b, '<f8', ticks * 2, off).reshape(ticks, 2); off += ticks * 16
        out.append((P, SV))
    return out


# ------------------------------------------------------------------------------------------------------------- model
class Grid:
    """Raster over the scene terrain extent; row 0 = north."""

    def __init__(self, t, cell):
        self.west, self.east, self.south, self.north = t['west_m'], t['east_m'], t['south_m'], t['north_m']
        self.cell = cell
        self.W = int(math.ceil((self.east - self.west) / cell)); self.H = int(math.ceil((self.north - self.south) / cell))
        from rasterio.transform import from_origin
        self.transform = from_origin(self.west, self.north, cell, cell)

    def centres(self):
        x = self.west + (np.arange(self.W) + .5) * self.cell; y = self.north - (np.arange(self.H) + .5) * self.cell
        return np.meshgrid(x, y)

    def ij(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        j = np.floor((xy[:, 0] - self.west) / self.cell).astype(int); i = np.floor((self.north - xy[:, 1]) / self.cell).astype(int)
        ok = (i >= 0) & (i < self.H) & (j >= 0) & (j < self.W)
        return np.clip(i, 0, self.H - 1), np.clip(j, 0, self.W - 1), ok

    def at(self, arr, xy, fill=np.nan):
        i, j, ok = self.ij(xy)
        out = arr[i, j].astype(float) if arr.dtype != bool else arr[i, j]
        if arr.dtype == bool:
            return np.where(ok, out, False)
        return np.where(ok, out, fill)

    def rasterize(self, shapes, fill=0, dtype='float32', all_touched=False):
        from rasterio.features import rasterize
        shapes = list(shapes)
        if not shapes:
            return np.full((self.H, self.W), fill, dtype)
        return rasterize(shapes, out_shape=(self.H, self.W), transform=self.transform, fill=fill, dtype=dtype,
                         all_touched=all_touched)


def tri_polys(v, f):
    import shapely
    f = np.asarray(f, np.int64).reshape(-1, 3)
    if not len(f):
        return np.zeros(0, object), np.zeros(0)
    rings = np.stack([v[f[:, 0], :2], v[f[:, 1], :2], v[f[:, 2], :2], v[f[:, 0], :2]], 1)
    polys = shapely.polygons(rings)
    z = (v[f[:, 0], 2] + v[f[:, 1], 2] + v[f[:, 2], 2]) / 3
    return polys, z


class SceneModel:
    def __init__(self, scene, path=None, cell=1.0):
        from buildings_v5 import render_terrain
        self.scene = scene; self.path = path
        self.name = scene.get('name') or (Path(path).stem if path else '?')
        self.t = render_terrain(scene)
        self.TW, self.TH = int(self.t['width']), int(self.t['height'])
        self.Z = np.asarray(self.t['heights_m'], float).reshape(self.TH, self.TW)
        self.g = Grid(self.t, cell)
        self._banks()
        gx, gy = self.g.centres(); self.gxy = np.column_stack((gx.ravel(), gy.ravel()))
        self.ground = self.rendered(self.gxy).reshape(self.g.H, self.g.W)
        self._water(); self._roads(); self._buildings()

    # ---- terrain
    def _banks(self):
        self.bank, self.bank_n = {}, 0
        b = ((self.scene.get('inland_water_v3') or {}).get('banks') or {})
        if b.get('file') and (ROOT / b['file']).exists():
            self.bank, self.bank_n = read_ttb1(b['file'])

    def _fxy(self, xy):
        t = self.t
        fx = np.clip((xy[:, 0] - t['west_m']) / (t['east_m'] - t['west_m']), 0, 1) * (self.TW - 1)
        fy = np.clip((t['north_m'] - xy[:, 1]) / (t['north_m'] - t['south_m']), 0, 1) * (self.TH - 1)
        ix = np.minimum(fx.astype(int), self.TW - 2); iy = np.minimum(fy.astype(int), self.TH - 2)
        return fx, fy, ix, iy

    def bilinear(self, xy):
        """ATruthSimulation::TerrainHeight (bilinear, render-terrain overrides, no bank shaping)."""
        xy = np.asarray(xy, float).reshape(-1, 2); fx, fy, ix, iy = self._fxy(xy); u, v = fx - ix, fy - iy; z = self.Z
        top = z[iy, ix] * (1 - u) + z[iy, ix + 1] * u; bot = z[iy + 1, ix] * (1 - u) + z[iy + 1, ix + 1] * u
        return top * (1 - v) + bot * v

    def rendered(self, xy, banks=True):
        """ATruthSimulation::RenderedTerrainHeight (runtime terrain triangles + inland_water_v3 bank sub-grid)."""
        xy = np.asarray(xy, float).reshape(-1, 2); fx, fy, ix, iy = self._fxy(xy); u, v = fx - ix, fy - iy; z = self.Z
        a, b, c, d = z[iy, ix], z[iy, ix + 1], z[iy + 1, ix], z[iy + 1, ix + 1]
        out = np.where(u + v <= 1, a * (1 - u - v) + b * u + c * v, b * (1 - v) + c * (1 - u) + d * (u + v - 1))
        if self.bank and banks:
            q = iy * (self.TW - 1) + ix; n = self.bank_n
            keys = np.fromiter(self.bank.keys(), np.int64)
            hit = np.flatnonzero(np.isin(q, keys))
            for k in hit:
                gq = self.bank[int(q[k])]
                sx, sy = u[k] * n, v[k] * n; jx = min(int(sx), n - 1); jy = min(int(sy), n - 1); a_, b_ = sx - jx, sy - jy
                A, B, C, D = gq[jy, jx], gq[jy, jx + 1], gq[jy + 1, jx], gq[jy + 1, jx + 1]
                out[k] = A * (1 - a_ - b_) + B * a_ + C * b_ if a_ + b_ <= 1 else B * (1 - b_) + C * (1 - a_) + D * (a_ + b_ - 1)
        return out

    # ---- water: level grid (max surface over a cell), standing flag, source id per cell
    def _water(self):
        sc = self.scene; g = self.g
        level = np.full((g.H, g.W), np.nan, np.float32); standing = np.zeros((g.H, g.W), bool)
        self.water_sources = []
        v3 = sc.get('inland_water_v3') or {}
        replaced = set(v3.get('replaces_bodies') or [])
        meshes = []
        for b in (sc.get('inland_water') or {}).get('bodies') or []:
            if b.get('id') in replaced or str(b.get('id', '')).split('#')[0] in replaced:
                continue
            v = np.asarray(b['vertices'], float)
            if not len(v):
                continue
            meshes.append((b.get('id'), v, np.asarray(b['triangles'], np.int64), b.get('water_kind') != 'flowing' and
                           b.get('water_type') not in ('river', 'canal', 'stream')))
        for s in v3.get('surfaces') or []:
            m = s.get('mesh') or {}
            if not m.get('file') or not (ROOT / m['file']).exists():
                continue
            v, f = read_ttc1(m['file'])
            meshes.append((s.get('id'), v, f, s.get('kind') != 'river'))
        ws = sc.get('water_surfaces') or {}
        if ws.get('vertices'):
            meshes.append(('coastal', np.asarray(ws['vertices'], float), np.asarray(ws['triangles'], np.int64), False))
        for ident, v, f, stand in meshes:
            polys, z = tri_polys(v, f)
            if not len(polys):
                continue
            lv = g.rasterize(zip(polys, z), fill=np.nan, dtype='float32')
            new = np.isfinite(lv) & ~(lv <= level)
            level = np.where(new, lv, level)
            standing = np.where(new, stand, standing)
            self.water_sources.append(dict(id=ident, standing=bool(stand), cells=int(np.isfinite(lv).sum())))
        self.level, self.standing = level, standing
        # visible water: surface above the rendered ground (natively the terrain occludes a plane below it)
        self.wet = np.isfinite(level) & (level > self.ground + 0.05)
        self.depth = np.where(self.wet, level - self.ground, 0.0)

    # ---- roads: rasterised baked surfaces; asphalt cells natively dropped on standing water (ice roads, fords)
    def _roads(self):
        g = self.g; rs = self.scene.get('road_surfaces') or {}
        self.asphalt_z = np.full((g.H, g.W), np.nan, np.float32); self.sidewalk = np.zeros((g.H, g.W), bool)
        self.asphalt_dropped = np.zeros((g.H, g.W), bool)
        for sec in ('asphalt', 'sidewalk'):
            d = rs.get(sec) or {}
            if not d.get('vertices'):
                continue
            v = np.asarray(d['vertices'], float)
            if not d.get('baked_terrain_height'):
                v[:, 2] = self.bilinear(v[:, :2])
            polys, z = tri_polys(v, d['triangles'])
            if sec == 'asphalt':
                self.asph_polys = polys
                # DropTrianglesOnWater: centroid z < standing level + 0.3 -> not drawn (ContactRoad still has it)
                import shapely
                c = shapely.get_coordinates(shapely.centroid(polys))
                lv = g.at(self.level, c); st = g.at(self.standing, c)
                drop = st & np.isfinite(lv) & (z < lv + 0.3)
                self.asphalt_z = g.rasterize(zip(polys, z), fill=np.nan)
                self.asph_drop = drop
                if drop.any():
                    self.asphalt_dropped = g.rasterize(((p, 1) for p in polys[drop]), fill=0, dtype='uint8').astype(bool)
            else:
                self.sidewalk = g.rasterize(((p, 1) for p in polys), fill=0, dtype='uint8').astype(bool)
        self.asphalt = np.isfinite(self.asphalt_z) & ~self.asphalt_dropped
        import shapely
        if getattr(self, 'asph_polys', None) is not None and len(self.asph_polys):
            self.asph_tree = shapely.STRtree(self.asph_polys)
        else:
            self.asph_tree = None
        self.bridges = []
        import shapely
        for r in self.scene.get('roads') or []:
            tg = r.get('tags') or {}
            if tg.get('bridge') not in (None, 'no') or tg.get('man_made') == 'bridge' or int(_num(tg.get('layer'), 0)) >= 1:
                self.bridges.append(shapely.LineString([p[:2] for p in r['points']]).buffer(r.get('width_m', 6) / 2 + 2))
        bridge_mask = g.rasterize(((p, 1) for p in self.bridges), fill=0, dtype='uint8').astype(bool)
        self.bridge = bridge_mask

    # ---- buildings (core outlines; native base = max bilinear TerrainHeight over the ring - placement_v5.base_drop_m)
    def _buildings(self):
        import shapely
        import building_structures_v1 as bs
        g = self.g; self.bld = []
        for k, b in enumerate(self.scene.get('buildings') or []):
            fp = np.asarray(b.get('footprint') or [], float)
            if len(fp) < 3:
                continue
            poly = shapely.make_valid(shapely.Polygon(fp[:, :2]))
            if poly.is_empty or poly.area < 1:
                continue
            base = float(self.bilinear(fp[:, :2]).max()) - float((b.get('placement_v5') or {}).get('base_drop_m') or 0)
            self.bld.append(dict(k=k, id=b.get('id'), poly=poly, base=base, top=base + float(b.get('height_m') or 3),
                                 tags=b.get('tags') or {}, rel=(b.get('relation_v5') or {}).get('relation_id'),
                                 open=bs.is_open(b), pass_vehicle=bs.passable(b, 'vehicle'), pass_pedestrian=bs.passable(b, 'pedestrian')))
        self.bld_polys = np.array([b['poly'] for b in self.bld], object)
        self.pass_vehicle = np.array([b['pass_vehicle'] for b in self.bld], bool)
        self.pass_pedestrian = np.array([b['pass_pedestrian'] for b in self.bld], bool)
        self.bld_tree = shapely.STRtree(self.bld_polys) if len(self.bld) else None
        self.bld_id = g.rasterize(((b['poly'], i + 1) for i, b in enumerate(self.bld)), fill=0, dtype='int32')
        self.bld_top = np.where(self.bld_id > 0, np.array([0] + [b['top'] for b in self.bld], np.float32)[self.bld_id], np.nan)
        self.bld_base = np.where(self.bld_id > 0, np.array([0] + [b['base'] for b in self.bld], np.float32)[self.bld_id], np.nan)
        # interior (shrunk 0.4 m) for "inside" tests that tolerate snapping at walls
        inner = [(shapely.buffer(b['poly'], -0.4), i + 1) for i, b in enumerate(self.bld)]
        self.bld_inner = g.rasterize(((p, v) for p, v in inner if not p.is_empty), fill=0, dtype='int32')

    def on_asphalt(self, xy, r=0.0):
        """Exact: xy (and 4 points at radius r around it) on drawn (not dropped) asphalt triangles."""
        import shapely
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = np.ones(len(xy), bool)
        if self.asph_tree is None:
            return ~out
        offs = [(0, 0)] + ([(r, 0), (-r, 0), (0, r), (0, -r)] if r > 0 else [])
        for dx, dy in offs:
            pts = shapely.points(xy + np.array([dx, dy]))
            pi, ti = self.asph_tree.query(pts, predicate='intersects')  # shared triangle edges count
            hit = np.zeros(len(xy), bool); ok = ~self.asph_drop[ti]
            hit[pi[ok]] = True
            out &= hit
        return out

    def in_building(self, xy, r=0.0, who=None):
        """Exact: index of the core building whose outline contains xy at least r inside its walls, else -1.
        who='vehicle' / 'pedestrian': open structures that one passes under (between posts) do not count."""
        import shapely
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = np.full(len(xy), -1)
        if self.bld_tree is None or not len(xy):
            return out
        pts = shapely.points(xy)
        pi, bi = self.bld_tree.query(pts, predicate='within')
        if who in ('vehicle', 'pedestrian') and len(pi):
            keep = ~(self.pass_vehicle if who == 'vehicle' else self.pass_pedestrian)[bi]
            pi, bi = pi[keep], bi[keep]
        if len(pi):
            d = shapely.distance(shapely.boundary(self.bld_polys[bi]), pts[pi])
            ok = d >= r
            out[pi[ok]] = bi[ok]
        return out

    def surface(self, xy):
        """Top visible support under xy: baked asphalt where drawn, else the rendered terrain."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        a = self.g.at(self.asphalt_z, xy); dropped = self.g.at(self.asphalt_dropped, xy)
        t = self.rendered(xy)
        return np.where(np.isfinite(a) & ~dropped, np.maximum(a, t), t)


def travel_blockers(scene, path=None, who='vehicle'):
    """Sampler for travel-network generators (lanes, walk graphs): blocked(xy) -> (in_building, over_water) arrays.

    in_building: >= 0.5 m inside a core building outline (an OSM road drawn through a house / a building drawn over a
    road; covered passages are tunnel=building_passage and never reach the traffic network). over_water: inside a
    rendered water surface whose level is above the ground / baked pavement - 0.3 m and off any mapped bridge (OSM
    winter ice roads on lakes: the paved strip is not drawn there natively)."""
    m = SceneModel(scene, path)

    def blocked(xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        g = m.g
        inside = (xy[:, 0] > g.west) & (xy[:, 0] < g.east) & (xy[:, 1] > g.south) & (xy[:, 1] < g.north)
        bld = inside & (m.in_building(xy, 0.5, who) >= 0)
        lv = g.at(m.level, xy); road = g.at(m.asphalt_z, xy)
        support = np.where(np.isfinite(road), road, m.rendered(xy))
        water = inside & np.isfinite(lv) & (lv > support - 0.3) & ~g.at(m.bridge, xy)
        return bld, water
    return blocked


def _num(v, d):
    try:
        return float(str(v).split(';')[0])
    except (TypeError, ValueError):
        return d


# ------------------------------------------------------------------------------------------------------------- report
class Report:
    def __init__(self, max_items):
        self.cats = {}; self.max_items = max_items; self.notes = {}

    def add(self, cat, sev, xy=None, **kw):
        c = self.cats.setdefault(cat, dict(counts={s: 0 for s in SEVERITIES}, items=[]))
        c['counts'][sev] += 1
        if len(c['items']) < self.max_items or sev == 'high' and sum(1 for it in c['items'] if it['severity'] == 'high') < self.max_items:
            it = dict(severity=sev)
            if xy is not None:
                it['xy'] = [round(float(xy[0]), 2), round(float(xy[1]), 2)]
            for k, v in kw.items():
                it[k] = round(float(v), 3) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, np.integer) else v)
            c['items'].append(it)

    def note(self, cat, **kw):
        self.notes.setdefault(cat, {}).update(kw)

    def json(self):
        out = {}
        for cat, c in sorted(self.cats.items()):
            order = {s: i for i, s in enumerate(SEVERITIES)}
            items = sorted(c['items'], key=lambda it: (order[it['severity']], -abs(it.get('metric', 0))))
            out[cat] = dict(counts=c['counts'], items=items[:self.max_items * 2])
        return out


# ------------------------------------------------------------------------------------------------------------- checks
def check_buildings(m, rep):
    import shapely
    g = m.g
    for i, b in enumerate(m.bld):
        mask = m.bld_id == i + 1
        n = int(mask.sum())
        if not n:
            continue
        wet = m.wet & mask
        frac = float(wet.sum()) / n
        if frac < 0.15:
            continue
        depth = float(np.nanmax(np.where(wet, m.level - m.bld_base[mask].max(), -np.inf))) if wet.any() else 0
        c = b['poly'].representative_point()
        tagged = water_tagged(b['tags'])
        # isolated: the 6 m ring around the outline is water too (houseboat / floating home / pier structure, or a
        # building mapped into open water); otherwise the outline straddles the shore (water polygon or outline error)
        ring = g.rasterize([(shapely.difference(shapely.buffer(b['poly'], 6.0), b['poly']), 1)], fill=0, dtype='uint8').astype(bool)
        ring_wet = float((m.wet & ring).sum()) / max(1, int(ring.sum()))
        floating = (m.scene['buildings'][b['k']].get('placement_v5') or {}).get('water_v5')
        if tagged or floating:
            sev = 'info'
        elif ring_wet >= 0.9:
            sev = 'high'
        else:
            sev = 'high' if depth > 0 else 'medium'   # straddles the shore: high only when the floor is below the water
        rep.add('building_in_water', sev, (c.x, c.y), id=b['id'], wet_fraction=frac, metric=frac,
                ring_wet_fraction=ring_wet, isolated=bool(ring_wet >= 0.9), handled=floating or None,
                water_above_base_m=depth, water_tagged=tagged, building=b['tags'].get('building'),
                area_m2=b['poly'].area)
    # interpenetration between distinct outlines (shared walls of attached buildings overlap by ~0)
    if m.bld_tree is not None:
        a_idx, b_idx = m.bld_tree.query(m.bld_polys, predicate='intersects')
        for a, b in zip(a_idx, b_idx):
            if a >= b:
                continue
            A, B = m.bld[a], m.bld[b]
            if A['rel'] and A['rel'] == B['rel']:
                continue
            inter = shapely.intersection(A['poly'], B['poly']).area
            small = min(A['poly'].area, B['poly'].area)
            if inter < 1.0 or inter / small < 0.02:
                continue
            frac = inter / small
            # vertical overlap of the two prisms
            vz = min(A['top'], B['top']) - max(A['base'], B['base'])
            if vz <= 0:
                continue
            c = shapely.intersection(A['poly'], B['poly']).representative_point()
            small_b, big_b = (A, B) if A['poly'].area <= B['poly'].area else (B, A)
            if frac >= 0.9:
                # one outline inside the other: a taller inner volume is a tower / part rising through (reads fine), a
                # lower one is hidden inside its container (duplicate, harmless unless it is an open structure)
                kind = 'contained_rises_above' if small_b['top'] > big_b['top'] + 0.5 else 'contained_hidden'
                sev = 'low'
            else:
                kind = 'partial'
                sev = 'high' if frac > 0.25 else ('medium' if frac > 0.08 else 'low')
            if any(x['tags'].get('building') in OPEN_STRUCTURES for x in (A, B)):
                kind += '+open_structure'; sev = {'low': 'medium'}.get(sev, sev)
            rep.add('building_overlap', sev, (c.x, c.y), id=A['id'], other=B['id'], overlap_m2=inter, metric=frac,
                    overlap_fraction=frac, kind=kind)
    # open structures (OSM building=roof / carport / canopy / open shelters): natively a slab on posts with
    # open_structure_v1 (tools/building_structures_v1.py), the legacy canopy path (facade use 'canopy': a column at every
    # outline vertex, unmapped default height) or a solid prism (anything else)
    for b in m.bld:
        rec = m.scene['buildings'][b['k']]
        if not (b['open'] or b['tags'].get('building') in OPEN_STRUCTURES):
            continue
        fd = rec.get('facade_detail') or {}
        ring = (rec.get('roof_detail') or {}).get('wall_ring') or rec.get('footprint') or []
        legacy_canopy = fd.get('use') == 'canopy' and len(fd.get('edges') or []) == len(ring)
        drawn = 'open_structure_v1' if isinstance(rec.get('open_structure_v1'), dict) else 'legacy_canopy' if legacy_canopy else 'solid'
        sev = {'open_structure_v1': 'info', 'legacy_canopy': 'low'}.get(drawn, 'medium')
        c = b['poly'].representative_point()
        rep.add('building_open_structure_solid', sev, (c.x, c.y), id=b['id'], building=b['tags'].get('building'), drawn=drawn,
                area_m2=b['poly'].area, height_m=b['top'] - b['base'], min_height=b['tags'].get('min_height'),
                layer=b['tags'].get('layer'), amenity=b['tags'].get('amenity'))
    # hovering: legacy base well above the lowest rendered terrain under the walls (native skirt hides <= 0.1 m)
    for b in m.bld:
        ring = np.asarray(b['poly'].exterior.coords)[:, :2] if b['poly'].geom_type == 'Polygon' else None
        if ring is None:
            continue
        lo = float(m.rendered(_densify(ring, 2.0)).min())
        gap = b['base'] - lo
        rec = m.scene['buildings'][b['k']]
        if gap > 4.0 and not water_tagged(b['tags']) and not rec.get('floating_v1') and not b['open']:
            c = b['poly'].representative_point()
            rep.add('building_tall_skirt', 'low', (c.x, c.y), id=b['id'], skirt_m=gap, metric=gap)


def check_carriageway(m, rep):
    """Core buildings on the carriageway of lane-network (traffic) roads: OSM road / building layers out of register,
    buildings mapped over roads, roads mapped through courtyards. tools/osm_align_v1.py diagnoses and removes them."""
    import shapely
    from lane_model_v1 import traffic_eligible
    if m.bld_tree is None:
        return
    total = 0.0
    for r in m.scene.get('roads') or []:
        if not traffic_eligible(r) or len(r.get('points') or []) < 2:
            continue
        line = shapely.LineString([p[:2] for p in r['points']]); w = float(r.get('width_m') or 6)
        carr = line.buffer(w / 2, cap_style='flat')
        for bi in m.bld_tree.query(carr, predicate='intersects'):
            B = m.bld[bi]
            if B['pass_vehicle']:
                continue
            inter = shapely.intersection(B['poly'], carr).area
            if inter < 2.0:
                continue
            inner = shapely.buffer(B['poly'], -0.5)
            through = 0.0 if inner.is_empty else shapely.intersection(line, inner).length
            depth = w / 2 - float(shapely.distance(line, B['poly'])) if through == 0 else w / 2 + 0.5
            sev = 'high' if through >= 3.0 else ('medium' if depth >= 1.0 else 'low')
            c = shapely.intersection(B['poly'], carr).representative_point()
            total += inter
            rep.add('building_on_carriageway', sev, (c.x, c.y), id=B['id'], road=r.get('id'), highway=(r.get('tags') or {}).get('highway'),
                    overlap_m2=inter, centreline_inside_m=through, intrusion_m=depth, metric=inter,
                    aligned=bool((m.scene['buildings'][B['k']].get('align_v1')) or r.get('align_v1')))
    rep.note('carriageway', building_overlap_m2=round(total, 1))


def _densify(ring, step):
    out = []
    for a, b in zip(ring[:-1], ring[1:]):
        n = max(1, int(math.ceil(math.dist(a, b) / step)))
        s = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(a + (b - a) * s)
    out.append(ring[-1:])
    return np.concatenate(out)


def check_roads(m, rep):
    """Paved strips the runtime drops on standing water (OSM winter ice roads, fords): informational; the lane network
    must not route vehicles there (vehicle_over_water)."""
    import shapely
    if not getattr(m, 'asph_tree', None) or not m.asph_drop.any():
        return
    polys = m.asph_polys[m.asph_drop]
    area = float(shapely.area(polys).sum())
    for r in m.scene.get('roads') or []:
        line = shapely.LineString([p[:2] for p in r['points']])
        hit = shapely.intersects(polys, line)
        if hit.any():
            c = shapely.centroid(shapely.union_all(polys[hit]))
            rep.add('road_dropped_on_water', 'info', (c.x, c.y), id=r['id'], highway=(r.get('tags') or {}).get('highway'),
                    ice_road=(r.get('tags') or {}).get('ice_road'), dropped_m2=float(shapely.area(polys[hit]).sum()))
    rep.note('roads', dropped_on_water_m2=round(area, 1))


def point_layers(m):
    """(layer, kind, xy, stored_z or None, native_ground_rule, radius, ids) for every placed point object."""
    sc = m.scene; out = []

    def arr(rows, key):
        return np.asarray([r[key] for r in rows], float) if rows else np.zeros((0, 3))
    veg = (sc.get('vegetation') or {}).get('instances') or []
    if veg:
        out.append(('vegetation', 'tree', arr(veg, 'position')[:, :2], None, 'rendered', np.full(len(veg), .3),
                    [v.get('id') for v in veg]))
    for g in (sc.get('canopy_trees_v1') or {}).get('groups') or []:
        if g.get('band') != 'core' or not (ROOT / g['file']).exists():
            continue
        a = np.frombuffer((ROOT / g['file']).read_bytes(), '<f4').reshape(-1, int(g['stride'])).astype(float)
        out.append(('canopy_trees_v1', 'tree', a[:, :2], None, 'rendered', np.maximum(.25, .02 * a[:, 4]),
                    [f"{Path(g['file']).stem}#{k}" for k in range(len(a))]))
    sh = (sc.get('shrubs') or {}).get('instances') or []
    if sh:
        out.append(('shrubs', 'shrub', arr(sh, 'position_enu_m')[:, :2], None, 'rendered',
                    np.asarray([s.get('footprint_radius_m') or .5 for s in sh], float), [s.get('id') for s in sh]))
    for layer in ('rocks', 'outcrops', 'deadwood'):
        rows = (sc.get(layer) or {}).get('instances') or []
        if rows:
            p = arr(rows, 'position_enu_m')
            # TruthRocks.cpp (v2 clustered rocks, generator embeds in the bilinear DEM): z + rendered - bilinear,
            # culled on ground under water; outcrops / deadwood: stored z as is
            rule = 'stored_rebased' if layer == 'rocks' and int((sc.get('rocks') or {}).get('version') or 0) == 2 else 'stored'
            if layer == 'deadwood':
                rule = 'stored_bank_rebased'  # TruthDeadwood.cpp: + (shaped bank - triangle), culled under water
            if layer == 'outcrops':
                rule = 'fitted'  # every open edge fitted below both terrain triangulations by the generator (origin is
                #                  not the contact point); its terrain binding is checked by validate_scene_bindings_v1
            out.append((layer, 'ground_object', p[:, :2], p[:, 2], rule,
                        np.asarray([r.get('footprint_radius_m') or 1. for r in rows], float), [r.get('id') for r in rows]))
    fx = (sc.get('street_lighting') or {}).get('fixtures') or []
    if fx:
        out.append(('street_lighting', 'furniture', arr(fx, 'position')[:, :2], None, 'rendered_culled', np.full(len(fx), .15),
                    [f.get('id') for f in fx]))
    po = (sc.get('utilities') or {}).get('poles') or []
    if po:
        out.append(('utilities', 'furniture', arr(po, 'position')[:, :2], None, 'rendered', np.full(len(po), .15),
                    [p.get('id') for p in po]))
    sg = (sc.get('lane_traffic_v1') or {}).get('signals') or []
    if sg:
        out.append(('signal_heads', 'furniture', arr(sg, 'position')[:, :2], None, 'rendered', np.full(len(sg), .15),
                    [f"{s.get('cluster')}:{s.get('group')}" for s in sg]))
    return out


def check_points(m, rep):
    g = m.g
    for layer, kind, xy, zs, rule, rad, ids in point_layers(m):
        if not len(xy):
            continue
        inside = (xy[:, 0] > g.west) & (xy[:, 0] < g.east) & (xy[:, 1] > g.south) & (xy[:, 1] < g.north)
        surf = m.surface(xy)
        # --- vertical contact (only where the native height is not the rendered surface itself)
        if rule in ('stored', 'stored_rebased', 'stored_bank_rebased'):
            dz = zs - surf + ((m.rendered(xy) - m.bilinear(xy)) if rule == 'stored_rebased' else
                              (m.rendered(xy) - m.rendered(xy, banks=False)) if rule == 'stored_bank_rebased' else 0.0)
            base = float(np.median(dz[inside])) if inside.any() else 0.0  # the generator's own embedding
            rel = dz - base
            m_float = inside & (rel > 0.30); m_bury = inside & (rel < -0.6)
        elif rule == 'bilinear':
            native = m.bilinear(xy); rel = native - surf
            m_float = inside & (rel > 0.15); m_bury = inside & (rel < -0.25)
        elif rule.startswith('rendered') and kind == 'furniture':
            rel = m.rendered(xy) - surf     # e.g. a pole base under a raised baked pavement
            m_float = inside & (rel > 0.15); m_bury = inside & (rel < -0.25)
        else:
            rel = np.zeros(len(xy)); m_float = m_bury = np.zeros(len(xy), bool)
        for k in np.flatnonzero(m_float):
            sev = 'high' if rel[k] > 1.0 else ('medium' if rel[k] > 0.4 else 'low')
            rep.add('object_floating', sev, xy[k], layer=layer, id=ids[k], gap_m=rel[k], metric=rel[k])
        for k in np.flatnonzero(m_bury):
            sev = 'high' if rel[k] < -1.5 else ('medium' if rel[k] < -0.8 else 'low')
            rep.add('object_buried', sev, xy[k], layer=layer, id=ids[k], depth_m=-rel[k], metric=rel[k])
        # --- water: natively trees/shrubs on ground > 5 cm below a standing/flowing surface are culled (v4 Submerged);
        #     other layers are not. Ground objects whose ground is under water show as standing in it.
        ground = m.rendered(xy); lv = g.at(m.level, xy)
        under = inside & np.isfinite(lv) & (lv > ground + 0.05)
        culled = inside & np.isfinite(lv) & (ground < lv - 0.05) & ((kind in ('tree', 'shrub')) | (rule in ('rendered_culled', 'stored_rebased', 'stored_bank_rebased')))
        m_float &= ~culled; m_bury &= ~culled
        if kind in ('tree', 'shrub') or rule in ('rendered_culled', 'stored_rebased', 'stored_bank_rebased'):
            under &= ~(ground < lv - 0.05)          # native cull (v4 Submerged)
        if layer == 'deadwood':
            pass
        for k in np.flatnonzero(under):
            d = float(lv[k] - (zs[k] if zs is not None else ground[k]))
            if kind == 'ground_object' and d < 0.15:
                continue
            sev = 'high' if kind == 'furniture' or d > 0.6 else 'medium'
            rep.add('object_in_water', sev, xy[k], layer=layer, id=ids[k], water_depth_m=d, metric=d)
        # --- roads / buildings
        if kind in ('tree', 'shrub', 'ground_object'):
            cand = np.flatnonzero(inside & _dilate(m.asphalt, 1)[g.ij(xy)[0], g.ij(xy)[1]])
            if len(cand):
                # trunk / stem centre at least its radius + 0.2 m inside the drawn carriageway
                rr = np.asarray(rad, float)[cand] if np.ndim(rad) else np.full(len(cand), float(rad))
                hit = np.zeros(len(cand), bool)
                for r_ in np.unique(np.round(np.minimum(rr, 1.5) + .2, 1)):
                    sel = np.round(np.minimum(rr, 1.5) + .2, 1) == r_
                    hit[sel] = m.on_asphalt(xy[cand[sel]], r_)
                for k in cand[hit]:
                    rep.add({'tree': 'tree_on_road', 'shrub': 'shrub_on_road'}.get(kind, 'object_on_road'),
                            'high' if kind == 'tree' else 'medium', xy[k], layer=layer, id=ids[k])
        bidx = np.where(inside, m.in_building(xy, 0.3), -1)
        cat = {'tree': 'tree_in_building', 'shrub': 'shrub_in_building', 'furniture': 'furniture_in_building'}.get(kind, 'object_in_building')
        for k in np.flatnonzero(bidx >= 0):
            rep.add(cat, 'high' if kind in ('tree', 'furniture') else 'medium', xy[k], layer=layer, id=ids[k],
                    building=m.bld[bidx[k]]['id'])
        rep.note('layers', **{layer: int(len(xy))})


def check_vehicles(m, rep):
    lt = m.scene.get('lane_traffic_v1') or {}
    if not lt.get('file') or not (ROOT / lt['file']).exists():
        return
    rows = lt.get('vehicles') or []
    paths = read_ttl1(lt['file'])
    g = m.g
    for vi, (P, SV) in enumerate(paths):
        row = rows[vi] if vi < len(rows) else {}
        s = SV[:, 0]; used = s[s >= 0]
        if not len(used):
            continue
        # sample the travelled part of the path every 1 m
        seg = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
        lo, hi = float(used.min()), float(used.max())
        st = np.arange(lo, max(hi, lo + 1e-3) + 1e-6, 1.0)
        xy = np.column_stack([np.interp(st, cum, P[:, 0]), np.interp(st, cum, P[:, 1])])
        inside = (xy[:, 0] > g.west + 1) & (xy[:, 0] < g.east - 1) & (xy[:, 1] > g.south + 1) & (xy[:, 1] < g.north - 1)
        xy = xy[inside]
        if not len(xy):
            continue
        ident = row.get('id', vi)
        lv = g.at(m.level, xy); stand = g.at(m.standing, xy); bridge = g.at(m.bridge, xy)
        road = g.at(m.asphalt_z, xy); dropped = g.at(m.asphalt_dropped, xy)
        ground = m.rendered(xy)
        support = np.where(np.isfinite(road), road, ground)
        wet = np.isfinite(lv) & (lv > support - 0.3) & ~bridge
        if wet.any():
            n = int(wet.sum()); k = int(np.flatnonzero(wet)[n // 2])
            sev = 'high' if n >= 5 else 'medium'
            rep.add('vehicle_over_water', sev, xy[k], id=ident, metres=n, standing=bool(stand[wet].any()),
                    on_dropped_road=bool(dropped[wet].any()), parked=bool(row.get('parked')), metric=n)
        bix = m.in_building(xy, 0.5, 'vehicle'); inb = bix >= 0
        if inb.sum() >= 2:
            k = int(np.flatnonzero(inb)[0]); bi = int(bix[k])
            rep.add('vehicle_in_building', 'high' if inb.sum() >= 4 else 'medium', xy[k], id=ident, metres=int(inb.sum()), building=m.bld[bi]['id'],
                    parked=bool(row.get('parked')), metric=int(inb.sum()))
        off = ~np.isfinite(road) & ~wet
        if off.any() and not row.get('parked'):
            # tolerate lane centrelines within ~1.5 m of a drawn carriageway edge (junction corners)
            from scipy.ndimage import binary_dilation  # noqa: F401  (lazy import guard)
            near = g.at(m.asphalt_near, xy) if hasattr(m, 'asphalt_near') else np.zeros(len(xy), bool)
            off &= ~near
            n = int(off.sum())
            if n >= 3:
                k = int(np.flatnonzero(off)[n // 2])
                rep.add('vehicle_off_road', 'medium' if n >= 10 else 'low', xy[k], id=ident, metres=n, metric=n)
    rep.note('vehicles', count=len(paths))


def check_pedestrians(m, rep):
    stem = Path(m.path).stem if m.path else m.name
    p = ROOT / 'data' / 'crowds' / f'{stem}_crowd_v1.json'
    if not p.exists():
        return
    c = json.loads(p.read_text(encoding='utf-8'))
    nodes = np.asarray(c.get('nodes') or [], float)
    if not len(nodes):
        return
    bound = (c.get('scene') or {}).get('sha256')
    if bound and m.path and bound != file_sha(m.path):
        rep.add('pedestrian_nav_stale', 'medium', None, crowd_file=p.relative_to(ROOT).as_posix(),
                detail='crowd navigation was prepared from an older state of this scene (scene sha256 differs)')
    fields = c.get('edge_fields') or ['a', 'b', 'kind']
    ia, ib, ik = fields.index('a'), fields.index('b'), fields.index('kind')
    kinds = {v: k for k, v in (c.get('kinds') or {}).items()}
    g = m.g
    for ei, e in enumerate(c.get('edges') or []):
        a, b = nodes[int(e[ia])][:2], nodes[int(e[ib])][:2]; kind = kinds.get(int(e[ik]), str(e[ik]))
        n = max(2, int(math.dist(a, b) / 0.5) + 1)
        xy = a + (b - a) * np.linspace(0, 1, n)[:, None]
        lv = g.at(m.level, xy); sup = m.surface(xy); bridge = g.at(m.bridge, xy)
        wet = np.isfinite(lv) & (lv > sup + 0.05) & ~bridge
        if wet.sum() >= 2:
            k = int(np.flatnonzero(wet)[0])
            rep.add('pedestrian_in_water', 'high', xy[k], edge=ei, kind=kind, metres=float(wet.sum() * 0.5), metric=float(wet.sum()))
        bix = m.in_building(xy, 0.3, 'pedestrian'); inb = bix >= 0
        if inb.sum() >= 2 and kind not in ('link',):
            k = int(np.flatnonzero(inb)[0]); bi = int(bix[k])
            rep.add('pedestrian_in_building', 'high' if inb.sum() >= 4 else 'medium', xy[k], edge=ei, kind=kind,
                    building=m.bld[bi]['id'], metres=float(inb.sum() * 0.5), metric=float(inb.sum()))
        if kind not in ('crossing', 'link'):
            road = g.at(m.asphalt, xy) & ~g.at(m.sidewalk, xy)
            if road.sum() >= 4:
                k = int(np.flatnonzero(road)[0])
                rep.add('pedestrian_on_carriageway', 'medium' if road.sum() >= 8 else 'low', xy[k], edge=ei, kind=kind,
                        metres=float(road.sum() * 0.5), metric=float(road.sum()))
    rep.note('pedestrians', crowd_file=p.relative_to(ROOT).as_posix(), edges=len(c.get('edges') or []))


def drawn_sidewalk_polys(scene):
    """(polygons, mean top z) of the drawn sidewalk top: street_ground_v1 layer (absolute), else road_surfaces.sidewalk + 0.18."""
    import shapely
    import street_ground_v1 as SGv
    t = SGv.drawn_sidewalk_triangles(scene)
    if not len(t):
        return np.zeros(0, object), np.zeros(0)
    a = t[:, 1, :2] - t[:, 0, :2]; b = t[:, 2, :2] - t[:, 0, :2]
    t = t[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-10]
    return shapely.polygons(np.concatenate([t[:, :, :2], t[:, :1, :2]], 1)), t[:, :, 2].mean(1)


def _jsha(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_street_ground(m, rep):
    """street_ground_v1 (tools/prepare_street_ground_v1.py): stale / missing layers, resurfaced carriageway and gutters off the
    asphalt top (the vehicle contact surface: tyres would float / sink), mean kerb reveal outside 8-19 cm, kerb steps at
    walk-graph crossing ends, walk-graph heights that differ from the drawn sidewalk top (stale crowd / offset mismatch)."""
    import shapely
    sg = m.scene.get('street_ground_v1')
    stem = Path(m.path).stem if m.path else m.name
    if sg:
        import street_ground_v1 as SGv
        from prepare_street_ground_v1 import TriField
        rs = m.scene.get('road_surfaces') or {}
        now = dict(asphalt=_jsha([rs.get('asphalt', {}).get('vertices'), rs.get('asphalt', {}).get('triangles')]),
                   sidewalk=_jsha([rs.get('sidewalk', {}).get('vertices'), rs.get('sidewalk', {}).get('triangles')]),
                   roads=_jsha(m.scene.get('roads')), road_wear_v2=_jsha(m.scene.get('road_wear_v2')),
                   markings=_jsha([(rs.get(k) or {}).get('triangles') for k in ('markings', 'markings_white')]))
        old = sg.get('inputs_sha256') or {}
        bad = sorted(k for k in now if old.get(k) != now[k])
        if bad:
            rep.add('street_ground_stale', 'medium', None, keys=bad,
                    detail='roads / road surfaces / wear changed after street ground was prepared: re-run tools/prepare_street_ground_v1.py')
        av = np.asarray(rs['asphalt']['vertices'], float); af = np.asarray(rs['asphalt']['triangles'], np.int64).reshape(-1, 3)
        asph = TriField(av, af)
        for L in sg.get('layers') or []:
            try:
                rec, tris = SGv.read_layer(L['file'], L.get('sha256'))
            except (OSError, ValueError) as e:
                rep.add('street_ground_missing', 'high', None, layer=L.get('file'), detail=str(e)); continue
            if L['kind'] not in ('carriageway', 'gutter'):
                continue
            p = np.asarray(rec['p'], float)[::7]
            z, ok = asph.eval(p[:, :2], av[:, 2])
            dz = p[:, 2] - (z + SGv.ASPHALT_OFFSET_M) - (.003 if L['kind'] == 'gutter' else 0.)
            far = ok & (np.abs(dz) > .01)
            for k in np.flatnonzero(far):
                rep.add('street_ground_wheel_contact', 'medium', p[k, :2], layer=L['kind'] + ':' + L['cls'], dz_m=float(dz[k]), metric=float(dz[k]))
            rep.note('street_ground_contact_' + L['kind'] + '_' + L['cls'], max_abs_dz_m=float(np.abs(dz[ok]).max()) if ok.any() else None,
                     samples=int(ok.sum()), off_surface=int(far.sum()))
        k = (sg.get('audit') or {}).get('kerbs') or {}
        mr = k.get('mean_reveal_m')
        if mr is not None and not (.08 <= mr <= .19):
            rep.add('kerb_reveal_out_of_range', 'low', None, mean_reveal_m=mr)
        rep.note('street_ground_v1', layers=len(sg.get('layers') or []), ramps=len(sg.get('ramps') or []), kerb_m=k.get('kerb_m'), mean_reveal_m=mr)
    # walk-graph crossing ends and node heights against the drawn support
    p = ROOT / 'data' / 'crowds' / f'{stem}_crowd_v1.json'
    if not p.exists():
        return
    c = json.loads(p.read_text(encoding='utf-8'))
    nodes = np.asarray(c.get('nodes') or [], float)
    h = c.get('height') or {}
    if not len(nodes) or not h.get('file') or not (ROOT / h['file']).exists():
        return
    import street_ground_v1 as SGv
    from prepare_street_ground_v1 import TriField
    tris = SGv.drawn_sidewalk_triangles(m.scene)
    field = TriField(tris.reshape(-1, 3), np.arange(len(tris) * 3).reshape(-1, 3)) if len(tris) else None
    g = m.g
    kc = (c.get('kinds') or {}).get('crossing', 4)
    deg = {}
    for e in c['edges']:
        if int(e[2]) == kc:
            for v in (int(e[0]), int(e[1])):
                deg[v] = deg.get(v, 0) + 1
    ends = np.asarray([nodes[v] for v, d in deg.items() if d == 1]).reshape(-1, 2)

    def top_at(xy):
        out = np.full(len(xy), np.nan)
        if field is None or not len(xy):
            return out
        zz, ok = field.eval(xy, field.V[:, 2])       # exact plane height (sloped streets: no triangle-mean error)
        out[ok] = zz[ok]
        return out
    if len(ends):
        st = top_at(ends)
        az = np.full(len(ends), np.nan)
        for d in (.6, 1.2, 2.0):                      # asphalt top just beside the end (towards the carriageway)
            ring = np.stack([ends + np.array([dx, dy]) * d for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))], 1)
            a = g.at(m.asphalt_z, ring.reshape(-1, 2)).reshape(-1, 4) + .04
            a = np.where(np.isfinite(a), a, -np.inf).max(1)
            az = np.where(np.isfinite(az), az, np.where(np.isfinite(a), a, np.nan))
        step = st - az
        bad = np.isfinite(step) & (step > .06)
        for k in np.flatnonzero(bad):
            rep.add('kerb_step_at_crossing', 'low', ends[k], step_m=float(step[k]), metric=float(step[k]))
        rep.note('crossing_kerbs', ends=int(len(ends)), on_sidewalk=int(np.isfinite(step).sum()), raised_over_6cm=int(bad.sum()),
                 median_step_m=float(np.nanmedian(step)) if np.isfinite(step).any() else None)
    hz = np.frombuffer((ROOT / h['file']).read_bytes(), '<f4').reshape(int(h['height']), int(h['width']))
    sel = np.asarray([i for i in range(len(nodes)) if i not in deg], int)[::3]
    if not len(sel):
        return
    xy = nodes[sel]
    i = np.clip(np.floor((xy[:, 0] - h['x0']) / h['cell_m']).astype(int), 0, int(h['width']) - 1)
    j = np.clip(np.floor((xy[:, 1] - h['y0']) / h['cell_m']).astype(int), 0, int(h['height']) - 1)
    cz = hz[j, i].astype(float)
    # the raster stores the drawn support at cell centres: compare there (steep streets), and treat > 0.5 m as a second
    # level (sidewalk on a bridge / retaining wall over another surface), not a height error
    cc = np.column_stack((h['x0'] + (i + .5) * h['cell_m'], h['y0'] + (j + .5) * h['cell_m']))
    st = top_at(cc)
    on = np.isfinite(st)
    dz = cz - st
    badh = on & (np.abs(dz) > .05)
    for k in np.flatnonzero(badh):
        rep.add('pedestrian_height_mismatch', 'medium' if abs(dz[k]) < .5 else 'info', xy[k], walk_z_m=float(cz[k]), drawn_top_m=float(st[k]),
                dz_m=float(dz[k]), metric=float(dz[k]))
    rep.note('pedestrian_heights', sidewalk_nodes=int(on.sum()), mismatched=int(badh.sum()),
             median_dz_m=float(np.median(dz[on])) if on.any() else None)


def check_street_furniture(m, rep):
    """street_furniture_v1 (tools/prepare_street_furniture_v1.py): items on the carriageway / in buildings / in water, stored
    support heights far from the rendered ground, crowd walk corridors narrowed below a passable width, stale inputs."""
    sf = m.scene.get('street_furniture_v1')
    if not sf:
        return
    flat = {'drain_grate', 'tree_grate', 'tactile_warn', 'tactile_guide', 'valve_cover', 'utility_lid'}
    facade = {'fascia', 'blade_sign', 'sign_wall_plate'}
    items = [it for it in sf.get('items') or [] if it.get('mesh') not in flat | facade and it.get('kind') not in ('sign', 'street_name', 'hydrant_marker')]
    if items:
        xy = np.asarray([it['xy'] for it in items], float); ob = np.asarray([min(.3, float(it.get('ob') or .05)) for it in items])
        g = m.g; inside = (xy[:, 0] > g.west) & (xy[:, 0] < g.east) & (xy[:, 1] > g.south) & (xy[:, 1] < g.north)
        side = g.at(m.sidewalk, xy)
        on = m.on_asphalt(xy, 0.0) & ~side & inside
        for k in np.flatnonzero(on):
            # OSM barrier=bollard nodes stand on the way they close (access control): expected, info
            mapped_barrier = items[k]['kind'] == 'bollard' and items[k].get('src') == 'osm'
            rep.add('furniture_on_carriageway', 'info' if mapped_barrier else ('high' if ob[k] >= .1 else 'medium'), xy[k], layer='street_furniture_v1',
                    id=items[k]['kind'], mesh=items[k]['mesh'])
        bidx = np.where(inside, m.in_building(xy, 0.05), -1)
        for k in np.flatnonzero(bidx >= 0):
            rep.add('furniture_in_building', 'high', xy[k], layer='street_furniture_v1', id=items[k]['kind'], building=m.bld[bidx[k]]['id'])
        ground = m.rendered(xy); lv = g.at(m.level, xy)
        for k in np.flatnonzero(inside & np.isfinite(lv) & (lv > ground + .05) & (np.asarray([it['sup'] for it in items]) != 0)):
            rep.add('object_in_water', 'high', xy[k], layer='street_furniture_v1', id=items[k]['kind'], water_depth_m=float(lv[k] - ground[k]))
        zs = np.asarray([it['z'] for it in items], float); sup = np.asarray([it['sup'] for it in items])
        # visible support natively: drawn sidewalk top (street_ground_v1 layer, else baked z + 18 cm), asphalt (baked z + 4 cm),
        # else the rendered terrain
        sw = (m.scene.get('road_surfaces') or {}).get('sidewalk') or {}
        swz = np.full(len(xy), np.nan)
        if (sw.get('vertices') and sw.get('baked_terrain_height')) or m.scene.get('street_ground_v1'):
            polys, z = drawn_sidewalk_polys(m.scene)
            swz = g.at(g.rasterize(zip(polys, z), fill=np.nan, all_touched=True), xy)   # narrow strips: any touched cell
        az = g.at(m.asphalt_z, xy) + .04
        cand = np.stack([swz, np.where(np.isfinite(az), np.maximum(az, ground), np.nan), ground], 1)   # any visible support nearby
        dev = zs[:, None] - cand
        rel = dev[np.arange(len(zs)), np.nanargmin(np.where(np.isfinite(dev), np.abs(dev), np.inf), 1)]
        for k in np.flatnonzero(inside & (sup.astype(int) % 3 != 0) & (rel > .35)):
            rep.add('object_floating', 'high' if rel[k] > .8 else 'medium', xy[k], layer='street_furniture_v1', id=items[k]['kind'], gap_m=float(rel[k]), metric=float(rel[k]))
        for k in np.flatnonzero(inside & (sup.astype(int) % 3 != 0) & (rel < -.4)):
            rep.add('object_buried', 'high' if rel[k] < -1. else 'medium', xy[k], layer='street_furniture_v1', id=items[k]['kind'], depth_m=float(-rel[k]), metric=float(rel[k]))
    stem = Path(m.path).stem if m.path else m.name
    p = ROOT / 'data' / 'crowds' / f'{stem}_crowd_v1.json'
    obs = np.asarray(sf.get('obstacles') or [], float).reshape(-1, 3)
    if p.exists() and len(obs):
        import shapely
        c = json.loads(p.read_text(encoding='utf-8'))
        nodes = np.asarray(c['nodes'], float); kc = (c.get('kinds') or {}).get('crossing', 4)
        E = [e for e in c['edges'] if int(e[2]) != kc]
        A = np.asarray([nodes[int(e[0])] for e in E]).reshape(-1, 2); B = np.asarray([nodes[int(e[1])] for e in E]).reshape(-1, 2)
        LW = np.asarray([float(e[3]) for e in E]); RW = np.asarray([float(e[4]) for e in E])
        tree = shapely.STRtree(shapely.linestrings(np.stack([A, B], 1))) if len(E) else None
        for x, y, r in obs:
            if tree is None or r <= 0:
                continue
            for i in tree.query(shapely.Point(x, y).buffer(r + 3.2)):
                d = B[i] - A[i]; L = float(np.hypot(*d))
                if L < 1e-6:
                    continue
                d = d / L; v = np.array([x, y]) - A[i]; t = float(v @ d)
                if t < -r or t > L + r:
                    continue
                off = float(d[0] * v[1] - d[1] * v[0]); lw, rw = LW[i], RW[i]
                # same rule as tools/prepare_street_furniture_v1.py Context.corridor_free (+ = left of a->b)
                if off - r >= lw or off + r <= -rw:
                    continue
                free = max(max(0., lw - (off + r)), max(0., (off - r) + rw))   # wider remaining side of the corridor [-rw, lw]
                if free < .6:
                    rep.add('pedestrian_blocked_by_furniture', 'high' if free < .4 else 'medium', (x, y), layer='street_furniture_v1', free_width_m=free, metric=free)
                    break
    try:
        now = {k: hashlib.sha256(json.dumps(m.scene.get(k), sort_keys=True, separators=(',', ':')).encode()).hexdigest() for k in (sf.get('inputs_sha256') or {})}
        if now != (sf.get('inputs_sha256') or {}):
            rep.add('street_furniture_stale', 'medium', None, keys=sorted(k for k in now if now[k] != sf['inputs_sha256'].get(k)),
                    detail='roads / buildings / road surfaces changed after street furniture was prepared: re-run tools/prepare_street_furniture_v1.py')
    except (TypeError, ValueError):
        pass
    rep.note('street_furniture_v1', items=len(sf.get('items') or []), obstacles=int(len(obs)))


# ---- cameras
VIEW_FILES = 'reports/benchmark/*views*.json'
FOCAL = {'near': 24, 'far': 35}


def scene_base(name):
    for suf in ('_traffic_v3_nodw', '_traffic_v3', '_lanes_v1', '_classes_v3noctx', '_classes_v3'):
        if name.endswith(suf):
            name = name[:-len(suf)]
    return name


def cameras_for(m):
    base = scene_base(m.name); out = []
    for f in sorted(globmod.glob(str(ROOT / VIEW_FILES))):
        try:
            d = json.loads(Path(f).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        for case in d.get('cases') or [] if isinstance(d, dict) else []:
            if not isinstance(case, dict) or case.get('scene') not in (base, m.name, scene_base(str(case.get('scene')))) \
                    or scene_base(str(case.get('scene'))) != base:
                continue
            for vn, v in (case.get('views') or {}).items():
                if isinstance(v, dict) and 'camera' in v and 'look_at' in v:
                    out.append((Path(f).name, vn, np.asarray(v['camera'], float), np.asarray(v['look_at'], float),
                                float(v.get('focal_length_mm') or FOCAL.get(vn, 24))))
    return out


def superseded_view_files():
    """benchmark_views_vN.json files older than the newest version (immutable plans kept for history)."""
    vers = {}
    for f in globmod.glob(str(ROOT / 'reports/benchmark/benchmark_views_v*.json')):
        mm = re.match(r'benchmark_views_v(\d+)\.json$', Path(f).name)
        if mm:
            vers[Path(f).name] = int(mm.group(1))
    top = max(vers.values()) if vers else 0
    return {f for f, v in vers.items() if v < top}


def crown_grid(m):
    """Per cell: lowest crown base and highest top of tree crowns / trunks (eye-level occluders)."""
    from benchmark_views import vegetation_obstacles
    import shapely
    rows = vegetation_obstacles(m.scene)
    g = m.g
    lo = np.full((g.H, g.W), np.inf, np.float32); hi = np.full((g.H, g.W), -np.inf, np.float32)
    if not len(rows):
        return lo, hi
    ground = m.rendered(rows[:, :2])
    lv = g.at(m.level, rows[:, :2])
    keep = ~(np.isfinite(lv) & (ground < lv - 0.05))   # native: no crowns / shrubs on ground under water (v4 Submerged)
    rows, ground = rows[keep], ground[keep]
    for (e, n, tr, cr, cb, top), z0 in zip(rows, ground):
        # crown: ellipsoid between crown base and top (85 % of the planning radius: foliage is porous at its rim);
        # trunk: cylinder from the ground to the crown base
        cr = .85 * cr; zc = z0 + .5 * (cb + top); hz = max(.1, .5 * (top - cb))
        for rad, trunk in ((cr, False), (max(tr, .15), True)):
            i0, j0, ok = g.ij([[e - rad, n + rad]]); i1, j1, _ = g.ij([[e + rad, n - rad]])
            ii, jj = np.mgrid[i0[0]:i1[0] + 1, j0[0]:j1[0] + 1]
            cx = g.west + (jj + .5) * g.cell; cy = g.north - (ii + .5) * g.cell
            d2 = ((cx - e) ** 2 + (cy - n) ** 2) / max(rad * rad, 1e-6)
            sel = d2 <= 1
            if trunk:
                zl, zh = np.full(sel.sum(), z0), np.full(sel.sum(), z0 + max(cb, .5 * top))
            else:
                half = hz * np.sqrt(1 - d2[sel]); zl, zh = zc - half, zc + half
            lo[ii[sel], jj[sel]] = np.minimum(lo[ii[sel], jj[sel]], zl)
            hi[ii[sel], jj[sel]] = np.maximum(hi[ii[sel], jj[sel]], zh)
    return lo, hi


def check_trails_barriers(m, rep):
    """trails_barriers_v1 (tools/prepare_trails_barriers_v1.py): trail ribbons over the drawn carriageway, fences / hedges /
    furniture standing in buildings (walls and retaining walls touch buildings by design: low), pieces in rendered water
    (boardwalk decks / posts expected: info), missing / changed ribbon files."""
    tb = m.scene.get('trails_barriers_v1')
    if not tb:
        return
    for L in tb.get('layers') or []:
        f = ROOT / str(L.get('file'))
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != L.get('sha256'):
            rep.add('trails_layer_missing', 'high', None, layer='trails_barriers_v1', id=L.get('name'))
    for c in tb.get('clearance') or []:
        p = np.asarray(c['p'], float).reshape(-1, 2)
        on = m.on_asphalt(p, 0.0) & ~m.g.at(m.sidewalk, p).astype(bool)
        if on.mean() > .5 and len(p) > 3:
            rep.add('trail_on_carriageway', 'medium', p[len(p) // 2], layer='trails_barriers_v1')
    g = m.g
    for name, grp in (tb.get('groups') or {}).items():
        a = np.asarray(grp.get('pieces') or [], float).reshape(-1, 10)
        if not len(a):
            continue
        xy = (a[:, 0:2] + a[:, 2:4]) / 2 if grp.get('shape') != 'post' else a[:, 0:2]
        inside = (xy[:, 0] > g.west) & (xy[:, 0] < g.east) & (xy[:, 1] > g.south) & (xy[:, 1] < g.north)
        bidx = np.where(inside, m.in_building(xy, 0.05), -1)
        wall = name.startswith('wall_')
        for k in np.flatnonzero(bidx >= 0):
            rep.add('barrier_in_building', 'low' if wall else 'medium', xy[k], layer='trails_barriers_v1', id=name, building=m.bld[bidx[k]]['id'])
        lv = g.at(m.level, xy); ground = m.rendered(xy)
        for k in np.flatnonzero(inside & np.isfinite(lv) & (lv > ground + .05)):
            rep.add('object_in_water', 'info' if name in ('deck', 'post_wood') else 'medium', xy[k], layer='trails_barriers_v1', id=name,
                    water_depth_m=float(lv[k] - ground[k]))


def check_cameras(m, rep, cams=None):
    cams = cams if cams is not None else cameras_for(m)
    if not cams:
        return
    g = m.g; clo, chi = crown_grid(m)
    for vf, vn, cam, look, focal in cams:
        tag = dict(views=vf, view=vn)
        superseded = vf in superseded_view_files()

        def add(cat, sev, *a, **kw):
            rep.add(cat, 'low' if superseded else sev, *a, superseded=superseded or None, **kw)
        xy = cam[None, :2]
        inside = g.west < cam[0] < g.east and g.south < cam[1] < g.north
        if not inside:
            continue
        ground = float(m.rendered(xy)[0]); lv = float(g.at(m.level, xy)[0]); sup = float(m.surface(xy)[0])
        if math.isfinite(lv) and cam[2] < lv + 0.1:
            add('camera_below_water', 'high', cam[:2], z=cam[2], water_level=lv, metric=lv - cam[2], **tag)
        if cam[2] < sup + 0.2:
            add('camera_under_ground', 'high' if cam[2] < sup else 'medium', cam[:2], clearance_m=cam[2] - sup,
                    metric=sup - cam[2], **tag)
        bi = int(g.at(m.bld_id, xy, 0)[0])
        if bi and m.bld[bi - 1]['base'] - 0.5 < cam[2] < m.bld[bi - 1]['top'] + 0.5:
            add('camera_in_building', 'high', cam[:2], building=m.bld[bi - 1]['id'], **tag)
        # ray cast: 24 x 15 rays over the frame
        fwd = look - cam; fwd /= np.linalg.norm(fwd)
        up0 = np.array([0, 0, 1.]) if abs(fwd[2]) < .99 else np.array([0, 1., 0])
        right = np.cross(fwd, up0); right /= np.linalg.norm(right); up = np.cross(right, fwd)
        tx, ty = 18 / focal, 11.25 / focal
        us = np.linspace(-tx, tx, 24); vs = np.linspace(-ty, ty, 15)
        U, V = np.meshgrid(us, vs)
        dirs = fwd[None, :] + U.reshape(-1, 1) * right[None, :] + V.reshape(-1, 1) * up[None, :]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        steps = np.concatenate([np.arange(0.25, 3.01, 0.25), np.arange(3.5, 12.01, 0.5)])
        pts = cam[None, None, :] + dirs[:, None, :] * steps[None, :, None]
        flat = pts.reshape(-1, 3)
        gz = m.surface(flat[:, :2]); bt = g.at(m.bld_top, flat[:, :2]); bb = g.at(m.bld_base, flat[:, :2])
        cl = g.at(clo, flat[:, :2], np.inf); ch = g.at(chi, flat[:, :2], -np.inf)
        solid = (flat[:, 2] < gz) | (np.isfinite(bt) & (flat[:, 2] <= bt) & (flat[:, 2] >= bb - 1))
        foliage = (flat[:, 2] >= cl) & (flat[:, 2] <= ch)

        def first_hit(h):
            h = h.reshape(len(dirs), len(steps))
            return np.where(h.any(1), steps[np.argmax(h, 1)], np.inf)
        first = first_hit(solid | foliage); first_solid = first_hit(solid)
        occ3 = float((first <= 3.0).mean()); occ3_solid = float((first_solid <= 3.0).mean())
        centre = float(np.median(first.reshape(15, 24)[6:9, 10:14]))
        centre_solid = float(np.median(first_solid.reshape(15, 24)[6:9, 10:14]))
        by = 'terrain/building' if occ3_solid >= 0.5 * occ3 else 'foliage (planning crown model)'
        if occ3 > 0.15:
            # solid occluders are certain; crowns use the planning envelope (benchmark_views) and can over-reach
            sev = ('high' if occ3_solid > 0.4 else 'medium') if occ3_solid > 0.15 else 'medium'
            add('camera_occluded', sev, cam[:2], fraction_within_3m=occ3, solid_fraction_within_3m=occ3_solid, by=by,
                metric=occ3, **tag)
        if centre < 5.0 and vn not in ('nadir120', 'nadir1500'):
            sev = ('high' if centre_solid < 3 else 'medium') if centre_solid < 5 else 'medium'
            add('camera_facing_obstacle', sev, cam[:2], centre_distance_m=centre, solid_centre_distance_m=centre_solid,
                by=by, metric=5 - centre, **tag)
        rep.note('cameras', **{f'{vf}:{vn}': dict(occluded_3m=round(occ3, 3), centre_m=centre)})


# ---- render-side (optional, light)
def check_renders(paths, rep):
    from PIL import Image
    for p in paths:
        try:
            im = Image.open(p)
            a = np.asarray(im.convert('RGB'), np.float32) / 255.0
        except Exception as e:  # noqa: BLE001 - unreadable frame is itself a finding
            rep.add('render_unreadable', 'high', None, file=str(p), error=str(e)[:200]); continue
        lum = a @ np.array([.2126, .7152, .0722], np.float32)
        black = float((lum < 0.004).mean()); clip = float((a.max(2) > 0.995).mean())
        name = Path(p).name
        if not np.isfinite(a).all():
            rep.add('render_nan', 'high', None, file=name)
        if black > 0.5:
            rep.add('render_black', 'high', None, file=name, fraction=black, metric=black)
        if clip > 0.25:
            rep.add('render_overexposed', 'medium', None, file=name, fraction=clip, metric=clip)
        mean = float(lum.mean())
        if mean < 0.03 or mean > 0.85:
            rep.add('render_exposure', 'medium', None, file=name, mean_luma=mean, metric=abs(mean - .3))
        # uniform blocks: 16 px tiles with almost no variation, excluding the sky (top third, bluish / bright)
        H, W = lum.shape; b = 16; h, w = H // b, W // b
        t = a[:h * b, :w * b].reshape(h, b, w, b, 3)
        sd = t.std(axis=(1, 3)).max(-1); mu = t.mean(axis=(1, 3))
        sat = mu.max(-1) - mu.min(-1)
        grey = (sd < 0.004) & (sat < 0.03) & (mu.mean(-1) > 0.05)
        grey[: h // 3] &= False
        from scipy.ndimage import label
        lab, nl = label(grey)
        if nl:
            big = np.bincount(lab.ravel())[1:].max() / float(h * w)
            if big > 0.04:
                rep.add('render_uniform_region', 'high' if big > 0.15 else 'medium', None, file=name, fraction=big, metric=big)


# ------------------------------------------------------------------------------------------------------------- driver
def run_scene(path, max_items=40, renders=None):
    path = Path(path)
    t0 = datetime.datetime.now(datetime.timezone.utc)
    scene = json.loads(path.read_text(encoding='utf-8'))
    m = SceneModel(scene, path)
    m.asphalt_near = _dilate(m.asphalt | m.asphalt_dropped, int(round(1.5 / m.g.cell)))
    rep = Report(max_items)
    check_buildings(m, rep)
    check_carriageway(m, rep)
    check_roads(m, rep)
    check_points(m, rep)
    check_vehicles(m, rep)
    check_pedestrians(m, rep)
    check_street_furniture(m, rep)
    check_trails_barriers(m, rep)
    check_street_ground(m, rep)
    check_cameras(m, rep)
    if renders:
        check_renders(renders, rep)
    cats = rep.json()
    summary = {c: v['counts'] for c, v in cats.items()}
    out = dict(schema_version=1, generator='tools/scene_qa_v1.py', generator_sha256=file_sha(Path(__file__)),
               scene=path.name, scene_sha256=file_sha(path), utc=t0.isoformat(timespec='seconds'),
               grid_m=m.g.cell, water_sources=m.water_sources,
               totals={s: sum(v[s] for v in summary.values()) for s in SEVERITIES},
               summary=summary, notes=rep.notes, categories=cats)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = OUT_DIR / f'{path.stem}.json'
    tmp = dst.with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=1), encoding='utf-8'); tmp.replace(dst)
    return path.stem, out['totals'], {c: v['high'] for c, v in summary.items() if v['high']}


def _dilate(mask, r):
    if r <= 0:
        return mask
    from scipy.ndimage import binary_dilation
    return binary_dilation(mask, iterations=r)


def default_scenes():
    pats = ('*_classes_v3.json', '*_lanes_v1.json', '*_traffic_v3.json')
    return sorted({p for pat in pats for p in (ROOT / 'data' / 'scenes').glob(pat)})


def summary_table():
    rows = []
    for f in sorted(OUT_DIR.glob('*.json')):
        d = json.loads(f.read_text(encoding='utf-8'))
        rows.append((d['scene'], d['totals'], {c: v['high'] for c, v in d['summary'].items() if v['high']}))
    for s, t, h in rows:
        print(f"{s:60s} high={t['high']:5d} med={t['medium']:5d} low={t['low']:5d} info={t['info']:4d}  {h}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scenes', nargs='*')
    ap.add_argument('--glob', help="scene file pattern under data/scenes (default: *_classes_v3, *_lanes_v1, *_traffic_v3)")
    ap.add_argument('--all', action='store_true', help='all default scene patterns')
    ap.add_argument('--renders', help='directory or glob of rendered frames (PNG/JPEG) to check')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--max-items', type=int, default=40)
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if a.summary:
        summary_table(); return
    scenes = [Path(s) for s in a.scenes]
    if a.glob:
        scenes += sorted((ROOT / 'data' / 'scenes').glob(a.glob))
    if a.all or not scenes:
        scenes += default_scenes()
    renders = None
    if a.renders:
        p = Path(a.renders)
        renders = sorted(p.glob('*.png')) + sorted(p.glob('*.jpg')) if p.is_dir() else sorted(Path(x) for x in globmod.glob(a.renders))
    if a.jobs > 1 and len(scenes) > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            for stem, tot, high in ex.map(run_scene, scenes, [a.max_items] * len(scenes), [renders] * len(scenes)):
                print(f'{stem:60s} {tot} high: {high}', flush=True)
    else:
        for s in scenes:
            stem, tot, high = run_scene(s, a.max_items, renders)
            print(f'{stem:60s} {tot} high: {high}', flush=True)


if __name__ == '__main__':
    main()
