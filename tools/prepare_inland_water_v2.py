"""MIT. Mapped inland water v2 for NEW location preparations: clipped huge relations, river areas, small water bodies.

v1 (tools/prepare_inland_water.py, unchanged; its tests and existing scenes keep it) only accepts complete standing-water
polygons whose eroded interior holds >= 32 DEM probes with a flat (p90-p10 <= 0.15 m) DEM level. On a 30 m global
DSM (51 x 51 terrain nodes over 1.5 km) that drops every pond, canal and river < ~3 ha, and a huge lake relation
(only part of whose shoreline members lie in the OSM extract) is skipped as 'Incomplete member geometry'. v2:

1. Relations (multipolygon lakes and river areas) whose members are partly outside the extract are CLIPPED to the
   scene bounds: the available member ways and the bounds polygonize into faces; a face is water when the ESA
   WorldCover 2021 permanent-water class (80) covers the majority of it (orientation-free; the scene bounds are not a
   shore). Complete relations use the v1 ring assembly.
2. River areas (natural=water + water=river/canal/stream/oxbow, waterway=riverbank/canal/dock) and width-tagged
   waterway centre lines (buffered by the tagged width) are supported as well as standing water.
3. Level: the v1 flat-interior DEM estimate when it is supported (unchanged policy). Otherwise the level comes from
   the mapped OSM geometry, not DEM probes: rendered-terrain heights sampled every 3 m along the mapped shore
   (scene-bounds clip edges excluded); standing water = 25th percentile (one flat plane); rivers = a smooth level
   field (30th percentile of shore samples within 80 m, inverse-distance blended), emitted as planar terraces
   (<id>#tNN, 0.25 m steps, <= 16 per body) because the native validator requires one plane per body. Terrain nodes
   inside such water (never on buildings / road corridors) are carved to level - 0.3..1.0 m (unmeasured display bed;
   every change is listed in inland_water.terrain_carve with the original heights sha), so on a 30 m DSM about 3/4 of
   a carved pond is visible; where the DSM rises above the plane it occludes it (a draped surface was tried and looked
   like stairs climbing the banks). Run BEFORE grade_roads so road grading and every later hash binds to the heights.
Body schema = v1 (vertices with per-vertex z, triangles, shore_fade, regions, levels), plus surface_model and
level_evidence. Nothing location-specific.

  python tools/prepare_inland_water_v2.py <scene.json> [--output OUT] [--cache-gib 2]
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from shapely.ops import polygonize, polygonize_full, unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from generate_road_surfaces import mesh  # noqa: E402
from shore_mesh_v1 import shore_mesh  # noqa: E402
from prepare_scene import from_xml, local_point  # noqa: E402
from refine_terrain_surface import terrain_heights  # noqa: E402
from prepare_inland_water import standing, runs  # noqa: E402

RIVER_WATER = {'river', 'canal', 'stream', 'oxbow', 'stream_pool', 'rapids', 'lock'}
RIVER_WAYS = {'riverbank', 'canal', 'dock'}
CLEARANCE_M = 0.05
# Shore-sample percentiles for the level: on a 30 m DSM the mapped shore averages bank and water; p25 (standing) /
# p30 (river) keep ~3/4 of a carved pond visible while the plane floats at most a fraction of the bank relief.
SHORE_PCT_STANDING = 25
SHORE_PCT_RIVER = 30
SCHEMA = 2


def river_area(tags):
    if tags.get('intermittent') == 'yes' or tags.get('tidal') == 'yes':
        return False
    return (tags.get('natural') == 'water' and tags.get('water') in RIVER_WATER) or tags.get('waterway') in RIVER_WAYS


def width_tag(tags):
    try:
        v = float(str(tags.get('width', '')).replace('m', '').strip())
        return v if 3 <= v <= 500 else None
    except ValueError:
        return None


class WaterCover:
    """WorldCover class-80 share of a polygon (scene landcover raster, same extent convention as prepare_landcover)."""

    def __init__(self, raster):
        self.ok = bool(raster and (ROOT / raster['file']).exists())
        if self.ok:
            self.a = np.asarray(Image.open(ROOT / raster['file'])); self.r = raster

    def share(self, polygon):
        if not self.ok or polygon.is_empty:
            return None
        r = self.r; h, w = self.a.shape
        x0, y0, x1, y1 = polygon.bounds; step = max(5.0, math.sqrt(polygon.area / 4000))
        xs = np.arange(x0 + step / 2, x1, step); ys = np.arange(y0 + step / 2, y1, step)
        if not len(xs) or not len(ys):
            p = polygon.representative_point(); xs, ys = np.array([p.x]), np.array([p.y])
        xx, yy = np.meshgrid(xs, ys); xx, yy = xx.ravel(), yy.ravel()
        inside = shapely.contains_xy(polygon, xx, yy)
        if not inside.any():
            p = polygon.representative_point(); xx, yy = np.array([p.x]), np.array([p.y])
        else:
            xx, yy = xx[inside], yy[inside]
        col = np.clip(((xx - r['west_m']) / (r['east_m'] - r['west_m']) * w).astype(int), 0, w - 1)
        row = np.clip(((r['north_m'] - yy) / (r['north_m'] - r['south_m']) * h).astype(int), 0, h - 1)
        v = self.a[row, col]
        return float((v == 80).mean())


def regions_v2(raw, origin, domain, cover):
    ways = {str(e['id']): e for e in raw['elements'] if e['type'] == 'way'}
    out, skipped, claimed = [], [], set()

    def line(geometry):
        return shapely.LineString([local_point(p['lat'], p['lon'], origin['latitude'], origin['longitude'])[:2] for p in geometry])

    for rel in raw['elements']:
        tags = rel.get('tags', {})
        if rel['type'] != 'relation':
            continue
        kind = 'standing' if standing(tags) else 'river' if river_area(tags) else None
        if not kind:
            continue
        ident = f"osm_relation_{rel['id']}"
        members = [m for m in rel.get('members', []) if m.get('type') == 'way']
        claimed.update(str(m['ref']) for m in members)
        lines, missing = {'outer': [], 'inner': []}, 0
        for m in members:
            geom = m.get('geometry') or ways.get(str(m['ref']), {}).get('geometry', [])
            if len(geom) < 2:
                missing += 1; continue
            role = m.get('role') or 'outer'
            lines['inner' if role == 'inner' else 'outer'].append(line(geom))
        try:
            if not missing:
                polys = {}
                for role, ls in lines.items():
                    complete, cuts, dangles, invalid = polygonize_full(ls)
                    if any(not g.is_empty for g in (cuts, dangles, invalid)):
                        raise ValueError('Unclosed or invalid water rings')
                    polys[role] = shapely.union_all(list(complete.geoms))
                if polys['outer'].is_empty:
                    raise ValueError('No outer ring')
                out.append((ident, polys['outer'].difference(polys['inner']), tags, kind, {'assembly': 'complete_rings'}))
                continue
            # Partial relation: clip to the scene bounds and classify the faces by observed permanent water.
            local = [l.intersection(domain) for l in lines['outer'] + lines['inner']]
            local = [l for l in local if not l.is_empty]
            if not local:
                skipped.append({'id': ident, 'reason': 'No available member inside the scene bounds'}); continue
            if not cover.ok:
                raise ValueError('Partial relation needs WorldCover to classify clipped faces')
            faces = list(polygonize(unary_union(local + [domain.boundary])))
            water, votes = [], []
            for f in faces:
                if f.area < 1:
                    continue
                s = cover.share(f); votes.append(round(s, 3) if s is not None else None)
                if s is not None and s >= 0.5:
                    water.append(f)
            if not water:
                skipped.append({'id': ident, 'reason': 'Clipped faces carry no observed permanent water', 'face_water_share': votes[:20]}); continue
            out.append((ident, unary_union(water), tags, kind,
                        {'assembly': 'clipped_to_scene_bounds', 'members': len(members), 'members_missing': missing,
                         'faces': len(faces), 'water_faces': len(water),
                         'face_rule': 'ESA WorldCover 2021 class 80 (permanent water) majority per face; bounds are not a shore'}))
        except (ValueError, shapely.errors.GEOSException) as error:
            skipped.append({'id': ident, 'reason': str(error)})
    for key, way in ways.items():
        tags = way.get('tags', {})
        if key in claimed:
            continue
        geom = way.get('geometry', [])
        kind = 'standing' if standing(tags) else 'river' if river_area(tags) else None
        if kind:
            if len(geom) < 4 or geom[0] != geom[-1]:
                skipped.append({'id': 'osm_way_' + key, 'reason': 'Unclosed water area way'}); continue
            poly = shapely.Polygon(line(geom))
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                skipped.append({'id': 'osm_way_' + key, 'reason': 'Invalid water polygon'}); continue
            out.append(('osm_way_' + key, poly, tags, kind, {'assembly': 'closed_way'}))
        elif tags.get('waterway') in ('river', 'canal', 'stream') and tags.get('intermittent') != 'yes' and len(geom) >= 2:
            width = width_tag(tags)
            if width is None:
                skipped.append({'id': 'osm_way_' + key, 'reason': 'Waterway centre line without a usable width tag (area mapping preferred)'}); continue
            out.append(('osm_way_' + key, line(geom).buffer(width / 2, cap_style='flat'), tags, 'river',
                        {'assembly': 'centre_line_buffer', 'width_m': width}))
    return out, skipped


def triangle_heights(t, xy):
    """Heights of the rendered terrain triangles (TruthTerrain.cpp split: (A, A+W, A+1) and (A+1, A+W, A+W+1))."""
    z = np.asarray(t['heights_m'], float).reshape(t['height'], t['width'])
    x = np.clip((xy[:, 0] - t['west_m']) / (t['east_m'] - t['west_m']) * (t['width'] - 1), 0, t['width'] - 1)
    y = np.clip((t['north_m'] - xy[:, 1]) / (t['north_m'] - t['south_m']) * (t['height'] - 1), 0, t['height'] - 1)
    ix = np.minimum(x.astype(int), t['width'] - 2); iy = np.minimum(y.astype(int), t['height'] - 2); u = x - ix; v = y - iy
    a, b, c, d = z[iy, ix], z[iy, ix + 1], z[iy + 1, ix], z[iy + 1, ix + 1]
    first = u + v <= 1
    return np.where(first, a + u * (b - a) + v * (c - a), d + (1 - u) * (c - d) + (1 - v) * (b - d))


def shore_samples(water, domain, rendered):
    shore = water.boundary.difference(domain.boundary.buffer(0.5))
    if shore.is_empty or shore.length < 3:
        return None, None
    pts = []
    for part in shapely.get_parts(shore):
        n = max(2, int(part.length / 3) + 1)
        pts += [part.interpolate(i / (n - 1), normalized=True).coords[0] for i in range(n)]
    xy = np.asarray(pts)[:, :2]
    return xy, triangle_heights(rendered, xy)


def level_field(xy_shore, z_shore, kind, query_xy):
    if kind == 'standing' or len(z_shore) < 8:
        return np.full(len(query_xy), float(np.percentile(z_shore, SHORE_PCT_STANDING)))
    from scipy.spatial import cKDTree
    tree = cKDTree(xy_shore)
    local = np.array([np.percentile(z_shore[idx], SHORE_PCT_RIVER) for idx in tree.query_ball_point(xy_shore, 80.0)])
    d, idx = tree.query(query_xy, k=min(8, len(xy_shore)))
    wgt = 1.0 / np.maximum(d, 1.0) ** 2
    return (local[idx] * wgt).sum(1) / wgt.sum(1)


def v1_flat_level(water, t, dx, dy):
    interior = water.buffer(-max(2., 2 * max(dx, dy)))
    if interior.is_empty:
        return None, 'No supported interior after shoreline erosion'
    left, bottom, right, top = interior.bounds
    sx = np.linspace(left, right, min(129, max(3, int((right - left) / max(dx, 1)) + 1)))
    sy = np.linspace(bottom, top, min(129, max(3, int((top - bottom) / max(dy, 1)) + 1)))
    xx, yy = np.meshgrid(sx, sy); pts = np.column_stack((xx.ravel(), yy.ravel()))
    pts = pts[shapely.contains_xy(interior, pts[:, 0], pts[:, 1])]
    if len(pts) < 32:
        return None, 'Fewer than 32 interior elevation probes'
    z = terrain_heights(t, pts); low, level, high = np.percentile(z, [10, 50, 90])
    if high - low > .15:
        return None, 'Interior DEM does not support a flat lake level'
    return {'level': float(level), 'samples': len(z), 'p10_m': float(low), 'p90_m': float(high)}, None


TERRACE_STEP_M = 0.25
MAX_TERRACES = 16


def terraces(body, z):
    """The native loader/validator requires every inland body to be one plane (TruthSceneValidation.h). A non-planar
    surface (river level field, drape over coarse terrain) becomes planar terraces: each triangle goes to the plane
    ceil(max vertex z / step) * step (>= its required height, so never below terrain + clearance); step 0.25 m, widened
    so a body has at most 16 terraces. Planar bodies are returned unchanged."""
    z = np.asarray(z, float)
    if np.ptp(z) < 1e-6:
        return [body]
    tri = np.asarray(body['triangles'], int).reshape(-1, 3)
    zt = z[tri].max(1)
    step = TERRACE_STEP_M
    while len(np.unique(np.ceil(zt / step - 1e-9))) > MAX_TERRACES:
        step *= 2
    key = np.ceil(zt / step - 1e-9)
    verts = np.asarray(body['vertices'], float); fade = np.asarray(body['shore_fade'], float)
    out = []
    for i, k in enumerate(np.unique(key)):
        faces = tri[key == k]; used, inverse = np.unique(faces.ravel(), return_inverse=True)
        level = float(k * step)
        part = {**body, 'id': body['id'] + ('#t%02d' % i), 'terrace_of': body['id'], 'terrace_step_m': step,
                'vertices': [[float(verts[j, 0]), float(verts[j, 1]), level] for j in used],
                'triangles': inverse.astype(int).tolist(), 'shore_fade': fade[used].round(6).tolist(),
                'water_level_local_m': level}
        if i:
            part.pop('inspection', None)
        out.append(part)
    return out


def protected_area(scene, cell):
    """Buildings and road corridors (plus a margin) are never carved."""
    shapes = [shapely.Polygon([q[:2] for q in b['footprint']]) for b in scene.get('buildings', []) if len(b.get('footprint', [])) >= 3]
    for r in scene.get('roads', []):
        if len(r.get('points', [])) >= 2:
            shapes.append(shapely.LineString([q[:2] for q in r['points']]).buffer(r.get('width_m', 6) / 2 + 1))
    shapes = [g if g.is_valid else g.buffer(0) for g in shapes]
    return unary_union(shapes).buffer(cell) if shapes else shapely.Polygon()


def shore_of(water, domain):
    shore = water.boundary.difference(domain.boundary.buffer(0.5))
    return shore if not shore.is_empty else water.boundary


def prepare(scene, raw, cover):
    from grade_roads import render_terrain
    t = scene['terrain']; w, h = t['width'], t['height']
    domain = shapely.box(t['west_m'], t['south_m'], t['east_m'], t['north_m'])
    dx = (t['east_m'] - t['west_m']) / (w - 1); dy = (t['north_m'] - t['south_m']) / (h - 1)
    source = np.asarray(t['heights_m'], float).reshape(h, w)
    if not np.isfinite(source).all():
        raise ValueError('Nonfinite source elevation')
    original_sha = hashlib.sha256(source.astype('<f8').tobytes()).hexdigest()
    rendered = render_terrain(scene)
    regions, skipped = regions_v2(raw, scene['origin'], domain, cover)
    specs, accepted, vertex_total = [], shapely.Polygon(), 0
    xs = np.linspace(t['west_m'], t['east_m'], w); ys = np.linspace(t['north_m'], t['south_m'], h)
    gx, gy = np.meshgrid(xs, ys); nodes = np.column_stack((gx.ravel(), gy.ravel()))
    # Pass 1: geometry and level evidence. Larger bodies first (a river area inside a lake relation does not pre-empt it).
    for ident, poly, tags, kind, assembly in sorted(regions, key=lambda r: -r[1].area):
        water = poly.intersection(domain)
        water = shapely.union_all([g for g in shapely.get_parts(water) if g.geom_type == 'Polygon']) if not water.is_empty else water
        if water.is_empty:
            continue
        if water.area < 100:
            skipped.append({'id': ident, 'reason': 'Water area below 100 square metres'}); continue
        overlap = water.intersection(accepted).area
        if overlap > .01:
            if overlap > 0.5 * water.area:
                skipped.append({'id': ident, 'reason': 'Overlapping water definitions (already covered)'}); continue
            water = water.difference(accepted)
            water = shapely.union_all([g for g in shapely.get_parts(water) if g.geom_type == 'Polygon' and g.area > 20])
            if water.is_empty or water.area < 100:
                skipped.append({'id': ident, 'reason': 'Overlapping water definitions (remainder too small)'}); continue
        flat, flat_reason = (v1_flat_level(water, t, dx, dy) if kind == 'standing' else (None, 'river area'))
        sxy = sz = None
        if not flat:
            sxy, sz = shore_samples(water, domain, rendered)
            if sxy is None:
                skipped.append({'id': ident, 'reason': 'No mapped shore inside the scene to constrain a level'}); continue
        step = max(2.0, min(4.0, math.sqrt(water.area / 60000)))
        surface = shore_mesh(water, step=step)  # tools/shore_mesh_v1.py: shoreline rings, no tile staircase in shore_fade
        if vertex_total + len(surface['vertices']) > 1000000:
            skipped.append({'id': ident, 'reason': 'Inland water vertex budget (1 M) reached'}); continue
        vertex_total += len(surface['vertices'])
        specs.append(dict(ident=ident, water=water, tags=tags, kind=kind, assembly=assembly, flat=flat, flat_reason=flat_reason,
                          sxy=sxy, sz=sz, step=step, surface=surface))
        accepted = accepted.union(water)
    # Pass 2: carve terrain nodes inside mapped water that the DEM does not support (a coarse DSM has no channel or
    # basin): node -> min(node, level - depth), depth 0.3 m at the shore to 1.0 m 15 m inside; buildings / road
    # corridors excluded. Every change is listed with the original heights sha (unmeasured display bed).
    carve = {}
    draped = [sp for sp in specs if not sp['flat']]
    if draped:
        protect = protected_area(scene, 0.5 * math.hypot(dx, dy))
        for sp in draped:
            idx = np.flatnonzero(shapely.contains_xy(sp['water'], nodes[:, 0], nodes[:, 1]))
            pts = shapely.points(nodes[idx])
            if len(idx) and not protect.is_empty:
                keep = ~shapely.intersects(pts, protect); idx = idx[keep]; pts = pts[keep]
            sp['carved_nodes'] = 0; sp['max_lowering_m'] = 0.0
            if not len(idx):
                continue
            lv = level_field(sp['sxy'], sp['sz'], sp['kind'], nodes[idx])
            d = shapely.distance(pts, shore_of(sp['water'], domain))
            target = lv - (0.3 + 0.7 * np.clip(d / 15, 0, 1))
            old = source.ravel()[idx]; lower = target < old
            for i, z0, z1 in zip(idx[lower], old[lower], target[lower]):
                carve[int(i)] = (float(z0), round(float(min(z1, carve.get(int(i), (0, z1))[1])), 4))
            sp['carved_nodes'] = int(lower.sum())
            sp['max_lowering_m'] = float((old[lower] - target[lower]).max()) if lower.any() else 0.0
        if carve:
            heights = source.ravel().copy()
            for i, (_, z1) in carve.items():
                heights[i] = z1
            source = heights.reshape(h, w)
            t['heights_m'] = [float(v) for v in heights]
            rendered = render_terrain(scene)
    # Pass 3: surfaces on the final terrain.
    bodies, holes = [], np.zeros((h, w), bool)
    for sp in specs:
        water, surface, kind = sp['water'], sp['surface'], sp['kind']
        xy = np.asarray(surface['vertices'], float)[:, :2]
        fade_line = shore_of(water, domain)
        if sp['flat']:
            flat = sp['flat']; level = flat['level']; rendered_level = level + .04
            z = np.full(len(xy), rendered_level)
            evidence = {'method': 'Median source DEM inside mapped, eroded water polygon (v1 policy)', **flat}
            model = 'dem_flat_interior_v1'
        else:
            lv = level_field(sp['sxy'], sp['sz'], kind, xy)
            terrain_z = triangle_heights(rendered, xy)
            z = lv + CLEARANCE_M  # flat (standing) or slope-terraced (river) plane; terrain above it occludes
            level = float(np.median(lv)); rendered_level = float(np.median(z)); sz = sp['sz']
            evidence = {'method': ('Mapped OSM shore: rendered-terrain heights every 3 m along the shore; ' +
                                   ('25th percentile (one flat level)' if kind == 'standing' else
                                    '30th percentile within 80 m, inverse-distance level field, planar 0.25 m terraces')),
                        'v1_rejection': sp['flat_reason'], 'shore_samples': int(len(sz)),
                        'shore_p10_m': float(np.percentile(sz, 10)), 'shore_p90_m': float(np.percentile(sz, 90)),
                        'level_min_m': float(lv.min()), 'level_max_m': float(lv.max()),
                        'carved_terrain_nodes': sp['carved_nodes'], 'max_node_lowering_m': round(sp['max_lowering_m'], 3),
                        'visible_vertex_share': round(float((terrain_z < lv).mean()), 4), 'surface_offset_m': CLEARANCE_M}
            model = 'osm_shore_level_v2'
        surface['vertices'] = [[float(a), float(b), float(c)] for (a, b), c in zip(xy, z)]
        surface['shore_fade'] = np.clip(shapely.distance(shapely.points(xy), fade_line) / 4, 0, 1).round(6).tolist()
        body = {**surface, 'id': sp['ident'], 'water_type': sp['tags'].get('water') or sp['tags'].get('waterway') or 'reservoir',
                'water_kind': kind, 'water_level_local_m': rendered_level, 'estimated_level_local_m': level,
                'render_surface_offset_m': .04 if sp['flat'] else CLEARANCE_M, 'area_m2': float(water.area), 'mesh_step_m': sp['step'],
                'surface_model': model, 'assembly': sp['assembly'],
                'regions': [{'exterior': [list(p) for p in g.exterior.coords], 'holes': [[list(p) for p in r.coords] for r in g.interiors]}
                            for g in shapely.get_parts(water) if g.geom_type == 'Polygon'],
                'level_evidence': evidence,
                'appearance': 'Generic fresh-water preview; optical coefficients and waves are not measured for this water body'}
        boundary = shapely.line_merge(fade_line) if fade_line.geom_type.startswith('Multi') else fade_line
        boundary = max(shapely.get_parts(boundary), key=lambda g: g.length) if boundary.geom_type.startswith('Multi') else boundary
        station = boundary.project(shapely.Point(0, 0)); anchor = np.asarray(boundary.interpolate(station).coords[0])[:2]
        tangent = np.asarray(boundary.interpolate(min(boundary.length, station + 1)).coords[0])[:2] - np.asarray(boundary.interpolate(max(0, station - 1)).coords[0])[:2]
        if np.linalg.norm(tangent) > 1e-6:
            normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
            if water.contains(shapely.Point(anchor + normal)):
                normal = -normal
            camera = anchor + normal * 6; look = anchor - normal * 35
            if domain.contains(shapely.Point(camera)) and not water.covers(shapely.Point(camera)):
                ch = float(terrain_heights(rendered, camera[None, :])[0]) + 1.8
                body['inspection'] = {'camera_enu_m': [float(camera[0]), float(camera[1]), ch],
                                      'look_at_enu_m': [float(look[0]), float(look[1]), rendered_level]}
        bodies.extend(terraces(body, z))
        if sp['flat']:  # v1 hole policy for DEM-supported flat lakes only
            for row, y in enumerate(ys):
                cand = shapely.contains_xy(water, xs, np.full(w, y))
                holes[row] |= cand & (np.abs(source[row] - level) <= .10)
    payload = runs(holes)
    layer = {'version': 1, 'generator': 'tools/prepare_inland_water_v2.py', 'generator_schema': SCHEMA,
             'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'bodies': bodies, 'skipped': skipped,
             'terrain_node_holes': {'width': w, 'height': h, 'runs': payload, 'sha256': hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()},
             'source_dem_sha256': hashlib.sha256(source.astype('<f8').tobytes()).hexdigest(),
             'terrain_carve': {'policy': 'Terrain nodes inside mapped water without DEM support lowered to level - (0.3..1.0 m); '
                                         'buildings and road corridors (+ half a cell diagonal) excluded. Unmeasured display bed.',
                               'original_heights_sha256': original_sha, 'changed_nodes': len(carve),
                               'nodes': [[i, z0, z1] for i, (z0, z1) in sorted(carve.items())]},
             'source_osm_sha256': scene.get('source', {}).get('raw_sha256'),
             'limitations': ['Flat-interior DEM levels (v1) where supported; otherwise levels from the mapped shore on the rendered '
                             'terrain (no gauge, no OSM ele tags). On a coarse DSM, carved nodes (display bed) let most of the '
                             'plane show; DSM relief above the plane still occludes it near steep or wooded banks.',
                             'Clipped relations: faces of the scene bounds split by the available shoreline ways are water by '
                             'WorldCover 2021 class-80 majority; a recently changed shore or seasonal water may be misclassified.',
                             'Waterway centre lines only with an explicit width tag; intermittent and tidal water omitted.',
                             'Unknown bed and depth; no currents, ice, wakes or vessel buoyancy coupling']}
    scene['inland_water'] = layer
    return layer


def main():
    p = argparse.ArgumentParser(); p.add_argument('scene', type=Path); p.add_argument('--output', type=Path)
    p.add_argument('--cache-gib', type=float, default=2); a = p.parse_args()
    scene = json.loads(a.scene.read_text(encoding='utf-8')); payload = Path(scene['source']['raw_file']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != scene['source']['raw_sha256']:
        raise ValueError('OSM source hash mismatch')
    raw = json.loads(payload) if payload.lstrip().startswith(b'{') else from_xml(payload)
    raster = scene.get('landcover_raster')
    if not raster:
        from location_imagery_v1 import evidence_scene
        raster = evidence_scene(scene, a.cache_gib, landcover=True, ecology=False)[0].get('landcover_raster')
    layer = prepare(scene, raw, WaterCover(raster))
    (a.output or a.scene).write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
    print(json.dumps({'bodies': [{k: v for k, v in b.items() if k not in ('vertices', 'triangles', 'shore_fade', 'regions')} for b in layer['bodies']],
                      'skipped': layer['skipped'], 'hidden_terrain_nodes': sum(n for _, n in layer['terrain_node_holes']['runs'])}, indent=1))


if __name__ == '__main__':
    main()
