"""MIT. V3 step 7b (buildings v5): slope-aware placement, plinths, grade doors, basement windows; roof master v5.

Runs LAST in the building chain (after step 7 roof imagery; tools/buildings_v5.py has the model):
  * placement_v5 {base_drop_m, ...} on every core building (and its building:part records) on sloping ground: the base
    moves from the highest terrain point under the walls to the street grade of its frontage (bounded uphill burial).
    Native (TruthSimulation.cpp Building) subtracts base_drop_m; everything else stays relative to the base.
  * facade_detail.plinth_v5 {band_m, step_m, material_v2, basement[]}: native (TruthBuildings.cpp) draws a stepped
    plinth from its rendered terrain up to grade + band in a regional stone / the darkened masonry of the wall
    (replaces the concrete skirt), with basement windows where the downhill exposure is a storey deep.
  * opening flag v5_skip (buried below the uphill grade, doors floating above the downhill grade, windows into an
    attached neighbour below its eaves) and v5_added doors at the street grade (ground floor, or the floor the grade
    meets on the uphill side). Re-runs first undo their own flags/doors (idempotent, never relabels other keys).
  * roof material_v2 without a master -> /Game/Buildings/RoofV5/M_RoofTileV5 (tools/author_roof_tile_v5.py):
    slope-aligned projection (tile rows parallel to the eaves instead of world X/Y diagonals) and pixel-footprint fade
    to the texture mean (no tile-row moire at distance). MakeFromSpec falls back to M_RoofV2 if the asset is missing.
Writes scene key buildings_v5_placement. Deterministic, data-driven (terrain, footprints, roads, region, OSM tags).

    .venv/Scripts/python.exe tools/prepare_buildings_v5_placement.py data/scenes/newloc_siena_classes_v3.json ...
"""
import collections
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import building_library_v2 as lib2  # noqa: E402
import buildings_v5 as v5  # noqa: E402
import prepare_building_materials_v2 as prep  # noqa: E402

VERSION = 1
ROOF_MASTER = '/Game/Buildings/RoofV5/M_RoofTileV5.M_RoofTileV5'
MASONRY = {'stone', 'brick'}


def lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def plinth_material(library, b, region):
    wall = (b['facade_detail'].get('material_v2') or {})
    if not wall.get('asset'):
        return None
    wmean = (library['assets'].get(wall['asset']) or {}).get('mean_linear_rgb') or [0.3, 0.3, 0.3]
    wl = lum([m * k for m, k in zip(wmean, wall.get('mul') or [1, 1, 1])])
    if wall.get('role') in MASONRY:  # rusticated base of the same masonry, darker (weathering / splash zone)
        spec = {k: copy.deepcopy(v) for k, v in wall.items() if k in ('asset', 'role', 'color_texture', 'normal_texture', 'roughness_texture', 'tile_m', 'mul', 'normal_convention')}
        spec['mul'] = [round(m * 0.78, 5) for m in spec.get('mul') or [1, 1, 1]]
        spec['source'] = 'wall_masonry_darkened'
        return spec
    tags = b.get('tags') or {}
    sel = lib2._surface(library, b['id'], 'wall', region, lib2.use_for(tags, float(b.get('height_m') or 6)), 'stone', None, 'buildings_v5_plinth', None)
    spec = prep.spec(library, sel)
    smean = library['assets'][spec['asset']].get('mean_linear_rgb') or [0.3, 0.3, 0.3]
    target = min(0.42, max(0.12, 0.8 * wl))
    k = target / max(1e-3, lum([m * g for m, g in zip(smean, spec['mul'])]))
    spec['mul'] = [round(min(4.0, max(0.05, m * k)), 5) for m in spec['mul']]
    spec['source'] = 'regional_stone_plinth'
    return spec


class Placer:
    def __init__(self, scene):
        self.scene = scene
        self.terrain = v5.Terrain(scene)
        self.items = [b for b in scene.get('buildings') or [] if 'roof_detail' in b and 'facade_detail' in b]
        self.polys = [Polygon([p[:2] for p in b['footprint']]).buffer(0) for b in self.items]
        self.tree = shapely.STRtree(self.polys) if self.polys else None
        geoms = [LineString([p[:2] for p in r['points']]) for r in scene.get('roads') or [] if len(r.get('points') or []) >= 2]
        self.roads = geoms
        self.roads_tree = shapely.STRtree(geoms) if geoms else None
        self.base = {}; self.top = {}

    def inside_other(self, xy, k):
        pt = Point(xy)
        for j in self.tree.query(pt):
            if j != k and self.polys[j].buffer(0.05).contains(pt):
                return j
        return None

    def edges(self, ring, poly):
        out = []
        for i, a in enumerate(ring):
            b = ring[(i + 1) % len(ring)]
            L = math.dist(a[:2], b[:2])
            if L < 1e-6:
                out.append(None); continue
            along = ((b[0] - a[0]) / L, (b[1] - a[1]) / L); n = (along[1], -along[0])
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if poly.contains(Point(mid[0] + n[0] * 0.3, mid[1] + n[1] * 0.3)):
                n = (-n[0], -n[1])
            out.append(dict(a=a, b=b, L=L, along=along, out=n, mid=mid))
        return out

    def frontage(self, k, eds):
        exposed, street = [], []
        for i, e in enumerate(eds):
            if e is None or e['L'] < 2.0:
                continue
            probe = (e['mid'][0] + e['out'][0] * 1.5, e['mid'][1] + e['out'][1] * 1.5)
            if self.inside_other(probe, k) is not None:
                continue
            exposed.append(i)
            if self.roads_tree is not None:
                mid = Point(e['mid']); r = self.roads[self.roads_tree.nearest(mid)]
                d = mid.distance(r)
                q = r.interpolate(r.project(mid))
                if d <= 25 and ((q.x - mid.x) * e['out'][0] + (q.y - mid.y) * e['out'][1]) > 0:
                    street.append(i)
        return exposed, street

    def place(self, k, b):
        ring = b['roof_detail'].get('wall_ring') or [[*p[:2], b['height_m']] for p in b['footprint']]
        eds = self.edges(ring, self.polys[k])
        legacy = float(np.max(self.terrain.bilinear([p[:2] for p in ring])))
        grades = []
        for e in eds:
            if e is None:
                grades.append(np.array([legacy])); continue
            pts, _ = v5.edge_samples(e['a'], e['b'])
            grades.append(self.terrain.rendered(pts))
        exposed, street = self.frontage(k, eds)
        wall_m = float(b['roof_detail'].get('eaves_height_m') or min(p[2] for p in ring))
        relief = legacy - float(min(g.min() for g in grades))
        front = street or exposed
        base = legacy if relief < v5.MIN_RELIEF_M else v5.choose_base(grades, front, legacy, wall_m)
        return dict(ring=ring, eds=eds, legacy=legacy, base=base, relief=relief, exposed=exposed, street=street, front=front, wall_m=wall_m, grades=grades)


FREEBOARD_M = 0.35        # floor of a floating home above the water (pontoon / hull deck)
FLOAT_WET_SHARE = 0.9     # outline and a 6 m ring around it on rendered standing water


def floating(scene, pl):
    """Core buildings standing in open standing water: OSM building=houseboat / floating=yes (any share >= 0.5) or an
    untagged outline whose footprint AND 6 m surroundings lie on a rendered lake surface (houseboats / floating homes
    mapped as building=yes; tools/scene_qa_v1.py building_in_water). -> {item index: (water level m, source)}.
    Legacy placement stood them on the DSM/bed under the lake with a tall skirt rising out of the water."""
    if not ((scene.get('inland_water') or {}).get('bodies') or (scene.get('inland_water_v3') or {}).get('surfaces')):
        return {}
    from scene_qa_v1 import SceneModel, water_tagged
    m = SceneModel(scene)
    wet = m.wet & m.standing
    out = {}
    for k, poly in enumerate(pl.polys):
        if poly.is_empty or not wet[m.g.ij([poly.representative_point().coords[0]])[:2]][0]:
            continue
        x0, y0, x1, y1 = poly.buffer(6.0).bounds
        gx, gy = np.meshgrid(np.arange(x0, x1, 1.0) + .5, np.arange(y0, y1, 1.0) + .5)
        xy = np.column_stack((gx.ravel(), gy.ravel()))
        inner = shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
        ring = ~inner & shapely.contains_xy(poly.buffer(6.0), xy[:, 0], xy[:, 1])
        w = m.g.at(wet, xy)
        share_in = float(w[inner].mean()) if inner.any() else 0.0
        share_ring = float(w[ring].mean()) if ring.any() else 0.0
        tags = pl.items[k].get('tags') or {}
        tagged = tags.get('building') == 'houseboat' or tags.get('floating') == 'yes'
        if (tagged and share_in >= 0.5) or (not water_tagged(tags) and share_in >= FLOAT_WET_SHARE and share_ring >= FLOAT_WET_SHARE):
            lv = m.g.at(m.level, xy[inner & w])
            out[k] = (float(np.median(lv)), 'osm_tag' if tagged else 'inferred_isolated_in_standing_water')
    return out


def reset(f):
    for e in f.get('edges') or []:
        e['openings'] = [o for o in e['openings'] if not o.get('v5_added')] + [o['v5_replaced'] for o in e['openings'] if o.get('v5_added') and o.get('v5_replaced')]
        e['openings'].sort(key=lambda o: (o['z0'], o['x0']))
        for o in e['openings']:
            o.pop('v5_skip', None)
            r = o.get('room')
            if isinstance(r, dict) and r.pop('v5_owner', None):
                r['owner'] = False
    f.pop('plinth_v5', None)
    ty = f.get('typology_v1')
    if isinstance(ty, dict) and ty.get('modules_v5_hidden'):
        ty['modules'] = (ty.get('modules') or []) + ty.pop('modules_v5_hidden')


ORNAMENT = {'sill', 'shutter', 'balcony', 'rail', 'baluster', 'awning'}


def hide_ornaments(f, eds, gone):
    """Facade ornaments (6b shutters / sills / balconies, step-5 awnings) belong to their nearest opening; those of hidden
    or replaced openings are moved to typology_v1.modules_v5_hidden (restored by reset())."""
    ty = f.get('typology_v1')
    mods = (ty or {}).get('modules') or []
    orn = [m for m in mods if m.get('role') in ORNAMENT]
    if not orn:
        return 0
    cen, dead = [], []
    for i, e in enumerate(f.get('edges') or []):
        ed = eds[i]
        if ed is None:
            continue
        for o, hidden in [(o, bool(o.get('v5_skip'))) for o in e['openings']] + [(o, True) for o in gone.get(i, [])]:
            xm = (o['x0'] + o['x1']) / 2
            cen.append((ed['a'][0] + ed['along'][0] * xm, ed['a'][1] + ed['along'][1] * xm, (o['z0'] + o['z1']) / 2)); dead.append(hidden)
    if not cen or not any(dead):
        return 0
    C = np.array(cen); D = np.array(dead)
    P = np.array([m['position_m'] for m in orn], float)
    near = np.argmin(((P[:, None, :] - C[None, :, :]) ** 2 * np.array([1, 1, 0.6])).sum(-1), axis=1)
    drop = {id(m) for m, k in zip(orn, near) if D[k]}
    ty['modules_v5_hidden'] = [m for m in mods if id(m) in drop]
    ty['modules'] = [m for m in mods if id(m) not in drop]
    return len(drop)


def span_grade(terrain, e, x0, x1, base):
    xs = np.linspace(max(0.0, x0), min(e['L'], x1), 4)
    pts = np.column_stack((e['a'][0] + e['along'][0] * xs, e['a'][1] + e['along'][1] * xs))
    g = terrain.rendered(pts) - base
    return float(g.min()), float(g.max())


def keep_rooms(edges):
    """A room shell is drawn by its owner window: when that window is hidden/replaced, a remaining window takes over."""
    for e in edges:
        owners = {}
        for o in e['openings']:
            r = o.get('room')
            if isinstance(r, dict):
                owners.setdefault((round(r['x0'], 3), round(r['x1'], 3), round(r['z0'], 3)), []).append(o)
        for group in owners.values():
            alive = [o for o in group if not o.get('v5_skip')]
            if alive and not any(o['room'].get('owner', True) for o in alive):
                alive[0]['room']['owner'] = True; alive[0]['room']['v5_owner'] = True


def apply_openings(pl, k, b, info, active, stats):
    """Flags + doors + basement windows for one record (a building or a ground part) placed at info['base']."""
    f = b['facade_detail']; reset(f)
    base, eds, T = info['base'], info['eds'], pl.terrain
    fh = float(f.get('floor_height_m') or 3.1)
    edges = f.get('edges') or []
    if len(edges) != len(eds):
        stats['edge_mismatch'] += 1; return []
    door_ok = False
    gone = {}
    for i, (e, ed) in enumerate(zip(edges, eds)):
        if ed is None:
            continue
        for o in e['openings']:
            gmin, gmax = span_grade(T, ed, o['x0'], o['x1'], base)
            xm = (o['x0'] + o['x1']) / 2
            probe = (ed['a'][0] + ed['along'][0] * xm + ed['out'][0] * 0.4, ed['a'][1] + ed['along'][1] * xm + ed['out'][1] * 0.4)
            j = pl.inside_other(probe, k)
            if j is not None and base + o['z1'] < pl.top.get(j, -1e9) - 0.3:
                o['v5_skip'] = True; stats['skip_party_wall'] += 1; continue
            if not active:
                continue
            if o['kind'] in ('door', 'garage_door'):
                if gmax > 0.3 or gmin < -0.45:
                    o['v5_skip'] = True; stats['skip_door_off_grade'] += 1
                elif i in info['exposed'] and o['z0'] < 0.05:
                    door_ok = True
            elif o['z0'] < gmax + 0.15:
                o['v5_skip'] = True; stats['skip_buried'] += 1
    if not active:
        keep_rooms(edges)
        stats['ornaments_hidden'] += hide_ornaments(f, eds, {})
        return []
    if not door_ok:  # a door where the grade meets a floor on the frontage (ground floor first)
        best = None
        for i in info['front'] or info['exposed']:
            ed = eds[i]
            for o in edges[i]['openings']:
                if o.get('v5_skip') or o['kind'] != 'window':
                    continue
                gmin, gmax = span_grade(T, ed, o['x0'] - 0.1, o['x1'] + 0.1, base)
                fl = int(o['z0'] // fh)
                if fl > 2 or abs(gmin - fl * fh) > 0.35 or abs(gmax - fl * fh) > 0.35 or (fl + 1) * fh - 0.3 < fl * fh + 2.0:
                    continue
                score = (fl, abs((o['x0'] + o['x1']) / 2 - ed['L'] / 2))
                if best is None or score < best[0]:
                    best = (score, i, o, fl)
        if best:
            _, i, o, fl = best
            edges[i]['openings'] = [q for q in edges[i]['openings'] if q is not o]  # replaced (restored by reset())
            gone.setdefault(i, []).append(o)
            xm = (o['x0'] + o['x1']) / 2; w = max(1.0, min(1.3, o['x1'] - o['x0']))
            x0, x1 = max(0.05, xm - w / 2), min(eds[i]['L'] - 0.05, xm + w / 2)
            z1 = min(fl * fh + min(2.4, fh - 0.3), min(eds[i]['a'][2], eds[i]['b'][2]) - 0.1)
            clash = any(q['x0'] < x1 and x0 < q['x1'] and q['z0'] < z1 and fl * fh < q['z1'] for q in edges[i]['openings'])
            if clash:
                x0, x1 = o['x0'], o['x1']
            edges[i]['openings'].append(dict(x0=round(x0, 4), x1=round(x1, 4), z0=round(fl * fh, 4), z1=round(z1, 4), kind='door', v5_added=True, v5_replaced=o))
            stats[f'door_added_floor{fl}'] += 1
        else:
            stats['no_grade_door'] += 1
    keep_rooms(edges)
    stats['ornaments_hidden'] += hide_ornaments(f, eds, gone)
    basement = []
    for i, ed in enumerate(eds):
        if ed is None or i not in info['exposed']:
            continue
        gmin, _ = span_grade(T, ed, 0, ed['L'], base)
        if gmin > -1.2:
            continue
        spans = sorted({(round(o['x0'], 3), round(o['x1'], 3)) for o in edges[i]['openings'] if o['z0'] < fh and not o.get('v5_skip') and o['kind'] != 'curtain'})
        if not spans:
            n = int(ed['L'] // 3.2)
            spans = [((j + 0.5) * ed['L'] / n - 0.5, (j + 0.5) * ed['L'] / n + 0.5) for j in range(n)] if n else []
        for x0, x1 in spans:
            xm = (x0 + x1) / 2; w = min(1.0, x1 - x0)
            _, gmax = span_grade(T, ed, xm - w / 2, xm + w / 2, base)
            for z0, z1 in v5.basement_rows(-gmax, fh):
                if gmax < z0 - 0.25:
                    basement.append(dict(edge=i, x0=round(xm - w / 2, 4), x1=round(xm + w / 2, 4), z0=round(z0, 3), z1=round(z1, 3)))
    stats['basement_windows'] += len(basement)
    return basement


def prepare(scene_path, library):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    import scene_io_v1
    read_hashes = scene_io_v1.key_hashes(scene)   # key-scoped write: only this step's keys, inputs must be unchanged
    region = lib2.region_for_scene(scene)[0]
    pl = Placer(scene)
    if not pl.items:  # nothing to place: the scene file is not touched
        return dict(stats={}, roofs_on_master=0, base_drop_m=None)
    stats = collections.Counter(); drops = []
    infos = []
    for k, b in enumerate(pl.items):
        info = pl.place(k, b); infos.append(info)
        pl.base[k] = info['base']; pl.top[k] = info['base'] + float(b['height_m'])
    groups = collections.defaultdict(list)  # pieces of one relation building (step 3a) share one base
    for k, b in enumerate(pl.items):
        r = b.get('relation_v5')
        if r and int(r.get('pieces') or 1) > 1:
            groups[r['relation_id']].append(k)
    for ks in groups.values():
        legacy = max(infos[k]['legacy'] for k in ks); wall = max(infos[k]['wall_m'] for k in ks)
        pool = [infos[k]['grades'][i] for k in ks for i in (infos[k]['front'] or range(len(infos[k]['grades'])))]
        low = min(float(g.min()) for k in ks for g in infos[k]['grades'])
        base = float(min(legacy, max(np.quantile(np.concatenate(pool), v5.BASE_QUANTILE), legacy - v5.max_bury(wall))))
        for k in ks:
            infos[k]['base'] = base if legacy - low >= v5.MIN_RELIEF_M else infos[k]['legacy']
            infos[k]['relief'] = max(legacy - low, v5.MIN_RELIEF_M) if legacy - low >= v5.MIN_RELIEF_M else infos[k]['relief']
            pl.base[k] = infos[k]['base']; pl.top[k] = infos[k]['base'] + float(pl.items[k]['height_m'])
        stats['relation_groups'] += 1
    floats = floating(scene, pl)
    for k, (level, source) in floats.items():
        info = infos[k]
        info['base'] = level + FREEBOARD_M
        info['grades'] = [np.full(max(1, len(g)), info['base']) for g in info['grades']]  # deck level: doors stay
        info['relief'] = max(info['relief'], v5.MIN_RELIEF_M)
        stats['floating'] += 1
    for k, (b, info) in enumerate(zip(pl.items, infos)):
        active = info['relief'] >= v5.MIN_RELIEF_M
        drop = round(info['legacy'] - info['base'], 3)
        if active:
            b['placement_v5'] = dict(version=VERSION, base_drop_m=drop, base_m=round(info['base'], 3), legacy_base_m=round(info['legacy'], 3),
                                     relief_m=round(info['relief'], 3), frontage_edges=info['front'], street_edges=info['street'],
                                     max_bury_m=round(v5.max_bury(info['wall_m']), 2))
            if k in floats:
                b['placement_v5']['water_v5'] = dict(kind='floating', source=floats[k][1], level_m=round(floats[k][0], 3),
                                                     freeboard_m=FREEBOARD_M)
            stats['placed'] += 1; drops.append(drop)
        else:
            b.pop('placement_v5', None); stats['flat_kept'] += 1
        parts = (b.get('massing_v1') or {}).get('parts') or []
        replaces = bool((b.get('massing_v1') or {}).get('replaces_outline'))
        basement = apply_openings(pl, k, b, info, active, stats)
        if active and not replaces and k not in floats:   # floating homes: hull under water, no masonry plinth
            mat = plinth_material(library, b, region)
            b['facade_detail']['plinth_v5'] = dict(version=VERSION, band_m=v5.BAND_M, step_m=v5.STEP_M, basement=basement,
                                                   **({'material_v2': mat} if mat else {}))
        for p in parts:
            pring = p['roof_detail'].get('wall_ring') or [[*q[:2], p['height_m']] for q in p['footprint']]
            parent = (p.get('massing_part_v1') or {}).get('parent_ring') or [q[:2] for q in b['footprint']]
            plegacy = float(np.max(pl.terrain.bilinear([q[:2] for q in parent])))
            reset(p['facade_detail'])
            if not active:
                p.pop('placement_v5', None); continue
            p['placement_v5'] = dict(version=VERSION, base_drop_m=round(plegacy - info['base'], 3), base_m=round(info['base'], 3))
            if float((p.get('massing_part_v1') or {}).get('min_height_m') or 0) > 0.05:
                continue
            ppoly = Polygon([q[:2] for q in p['footprint']]).buffer(0)
            others = [Polygon([q[:2] for q in o['footprint']]).buffer(0.05) for o in parts if o is not p
                      and float((o.get('massing_part_v1') or {}).get('min_height_m') or 0) <= 0.05]
            pinfo = dict(info, eds=pl.edges(pring, ppoly))
            probe = lambda e: (e['mid'][0] + e['out'][0] * 1.5, e['mid'][1] + e['out'][1] * 1.5)
            pinfo['exposed'] = [i for i, e in enumerate(pinfo['eds']) if e is not None and e['L'] >= 2 and pl.inside_other(probe(e), k) is None
                                and not any(o.contains(Point(probe(e))) for o in others)]
            pinfo['front'] = pinfo['exposed']
            pb = apply_openings(pl, k, p, pinfo, True, stats)
            if replaces:
                mat = plinth_material(library, p, region) or plinth_material(library, b, region)
                p['facade_detail']['plinth_v5'] = dict(version=VERSION, band_m=v5.BAND_M, step_m=v5.STEP_M, basement=pb,
                                                       **({'material_v2': mat} if mat else {}))
    roofs = 0
    for b in pl.items:
        for r in [b] + list((b.get('massing_v1') or {}).get('parts') or []):
            m = (r.get('roof_detail') or {}).get('material_v2')
            if isinstance(m, dict) and m.get('asset') and (not m.get('master') or m.get('master') == ROOF_MASTER):
                m['master'] = ROOF_MASTER; roofs += 1
    d = np.array(drops) if drops else np.zeros(1)
    scene['buildings_v5_placement'] = dict(version=VERSION, scene=scene.get('name'), region=region, buildings=len(pl.items), stats=dict(stats), roof_master=ROOF_MASTER,
                                           roofs_on_master=roofs, base_drop_m=dict(p50=round(float(np.median(d)), 2), p90=round(float(np.quantile(d, 0.9)), 2),
                                                                                    max=round(float(d.max()), 2)),
                                           scope='Display placement on the scene DEM (30 m DSMs are coarse): street-grade bases, plinths, '
                                                 'grade doors and basement windows are inferred, not surveyed.')
    scene_io_v1.write_changed_keys(scene_path, scene, read_hashes, inputs=('terrain', 'roads', 'terrain_grading', 'terrain_bathymetry', 'inland_bathymetry'))   # atomic replace
    return scene['buildings_v5_placement']


if __name__ == '__main__':
    library = lib2.load_library()
    for p in sys.argv[1:]:
        r = prepare(p, library)
        print(p, json.dumps({k: r[k] for k in ('stats', 'roofs_on_master', 'base_drop_m')}), flush=True)
