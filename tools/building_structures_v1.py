"""MIT. Building structures v1: open structures (roof slab on posts) and floating homes (pontoon hull + deck).

Model + V3 step 7c (runs after 7b `prepare_buildings_v5_placement.py`, which decides `placement_v5.water_v5`):

  * open_structure_v1 (building record key) for OSM building=roof / carport / canopy and open amenity=shelter types
    (public_transport, picnic_shelter, gazebo, pavilion, ...): posts (absolute ENU m: corners + every <= SPAN m along free
    edges, inset; no post on an edge shared with an attached building, which carries the roof, nor on a mapped carriageway
    or a lane), slab thickness, clearance under the slab, material family, passable flags (vehicles: clearance >= 2.4 m;
    pedestrians: >= 2.1 m). Unmapped heights (default 6.2 m / v4 storey inference, which treats them like houses) are
    replaced by a type clearance (carport 2.4 m, shelters 2.5-2.7 m, small roofs 3.0 m, large roofs >= 150 m2 4.6 m: fuel
    station / market canopies) + slab; the roof geometry is shifted down by the same delta. Mapped height / min_height /
    building:levels win. Native (TruthBuildings.cpp + TruthOpenStructures.cpp): slab (roof + underside + fascia) on these
    posts instead of a solid prism; no walls, foundation skirt, plinth, rooftop furniture.
  * floating_v1 for buildings with placement_v5.water_v5 (houseboats / floating homes): deck outline (footprint + overhang,
    constrained triangulation), deck thickness, pontoon hull from under the deck to the draft below the water level.
    Native draws hull + deck instead of the foundation skirt down to the lake bed.

Predicates (`is_open`, `passable`) are shared with tools/scene_qa_v1.py (QA + lane/walk blockers) and tools/osm_align_v1.py.
Scene key building_structures_v1 (provenance + stats). Writes only the keys it changed (tools/scene_io_v1.py).

    .venv/Scripts/python.exe tools/building_structures_v1.py data/scenes/<scene>_classes_v3.json [...]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

VERSION = 1
OPEN_BUILDING = {'roof', 'carport', 'canopy'}
OPEN_SHELTER = {'public_transport', 'picnic_shelter', 'gazebo', 'pavilion', 'sun_shelter', 'field_shelter',
                'weather_shelter', 'shopping_cart', 'parking', 'bicycle_parking'}
CLOSED_SHELTER = {'basic_hut', 'lean_to', 'rock_shelter', 'changing_rooms', 'hunting_stand', 'wildlife_hide'}
SPAN_M = 6.0            # max post spacing along a free edge (light steel / timber canopies 4-8 m)
INTERIOR_SPAN_M = 9.0   # interior post grid for deep canopies (> 2 x this deep)
POST_INSET_M = 0.2
VEHICLE_CLEARANCE_M = 2.4
PEDESTRIAN_CLEARANCE_M = 2.1
DECK_OVERHANG_M = 0.6
DECK_THICKNESS_M = 0.25
HULL_DRAFT_M = 0.55


def _num(v):
    try:
        x = float(str(v).split(';')[0].replace('m', '').strip())
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def kind(b):
    """'carport' | 'roof' | 'canopy' | 'shelter' | None (closed building)."""
    t = b.get('tags') or {}
    bt = t.get('building')
    if _num(t.get('building:levels')) and _num(t.get('building:levels')) >= 2 and bt not in OPEN_BUILDING:
        return None
    if t.get('walls') in ('yes', 'brick', 'stone', 'wood', 'concrete'):
        return None
    if t.get('amenity') == 'shelter':
        st = t.get('shelter_type')
        if st in CLOSED_SHELTER:
            return None
        if st in OPEN_SHELTER or bt in OPEN_BUILDING or bt == 'shelter':
            return 'shelter'
        poly = footprint(b)
        return 'shelter' if poly is not None and poly.area <= 60 else None
    if bt in OPEN_BUILDING:
        return bt
    return None


def is_open(b):
    return kind(b) is not None


def footprint(b):
    fp = b.get('footprint') or []
    if len(fp) < 3:
        return None
    p = shapely.make_valid(Polygon([q[:2] for q in fp]))
    if p.geom_type != 'Polygon':
        ps = [g for g in getattr(p, 'geoms', []) if g.geom_type == 'Polygon']
        p = max(ps, key=lambda g: g.area) if ps else None
    return p if p is not None and not p.is_empty else None


def clearance(b):
    """Free height under the slab (m above the structure's base)."""
    o = b.get('open_structure_v1')
    if isinstance(o, dict) and o.get('clearance_m') is not None:
        return float(o['clearance_m'])
    t = b.get('tags') or {}
    mh = _num(t.get('min_height'))
    if mh is not None:
        return mh
    return max(0.0, float(b.get('height_m') or 3.0) - 0.2)


def passable(b, who='vehicle'):
    """Open structure a vehicle / pedestrian can pass under (between its posts)."""
    k = kind(b)
    if k is None or (who == 'vehicle' and k == 'shelter'):
        return False
    need = VEHICLE_CLEARANCE_M if who == 'vehicle' else PEDESTRIAN_CLEARANCE_M
    return clearance(b) >= need


# ------------------------------------------------------------------------------------------------------------ specs
def type_clearance(k, area):
    if k == 'carport':
        return 2.4, 0.15, 'steel'
    if k == 'shelter':
        return (2.5, 0.15, 'steel') if area <= 25 else (2.7, 0.2, 'timber')
    if area >= 150:
        return 4.6, 0.6, 'steel'     # fuel station / market / platform canopies: deep fascia
    return 3.0, 0.2, 'timber' if area <= 60 else 'steel'


def height_source_mapped(b):
    t = b.get('tags') or {}
    return any(_num(t.get(k)) is not None for k in ('height', 'min_height', 'building:levels')) or \
        str(b.get('height_source') or '').startswith('osm')


def _shift_roof_z(b, dz):
    rd = b.get('roof_detail') or {}
    for key in ('vertices', 'wall_ring'):
        for q in rd.get(key) or []:
            if len(q) >= 3:
                q[2] = round(float(q[2]) + dz, 4)
    if 'eaves_height_m' in rd:
        rd['eaves_height_m'] = round(float(rd['eaves_height_m']) + dz, 4)


def open_spec(b, others, carriageways):
    """open_structure_v1 record (posts in absolute ENU m). Mutates height / roof z when the height was not mapped."""
    k = kind(b); poly = footprint(b)
    if poly is None:
        return None
    t = b.get('tags') or {}
    area = poly.area
    clear, slab, family = type_clearance(k, area)
    height = float(b.get('height_m') or 3.0)
    prev = b.get('open_structure_v1') if isinstance(b.get('open_structure_v1'), dict) else None
    source = 'osm'
    if not height_source_mapped(b):
        # eaves (lowest wall-ring height) at clearance + slab; pitched roof forms are kept (shifted as a whole)
        ring_z = [float(q[2]) for q in (b.get('roof_detail') or {}).get('wall_ring') or [] if len(q) >= 3]
        eaves = min(ring_z) if ring_z else height
        delta = round(clear + slab - eaves, 3)
        base_h = prev.get('height_from_m') if prev else height
        if abs(delta) > 0.01:
            _shift_roof_z(b, delta)
            b['height_m'] = round(height + delta, 3)
        height = float(b['height_m']); source = 'type_clearance'
    else:
        base_h = height
        mh = _num(t.get('min_height'))
        clear = mh if mh is not None else max(1.8, height - slab)
        if mh is not None:
            slab = max(0.12, min(1.0, height - mh)) if height > mh else slab
    # an open structure has no walls: its facade openings (shelters prepared as houses) are stashed per edge (the native
    # canopy path never draws them; the scene validator requires openings inside the - now lower - wall)
    for e in (b.get('facade_detail') or {}).get('edges') or []:
        if e.get('openings'):
            e['openings_open_v1'] = (e.get('openings_open_v1') or []) + e['openings']
            e['openings'] = []
    # posts: walk each ring edge; edges shared with an attached building are carried by its wall
    ring = np.asarray(poly.exterior.coords)[:-1]
    if Polygon(ring).exterior.is_ccw is False:
        ring = ring[::-1]
    inner = poly.buffer(-POST_INSET_M, join_style='mitre')
    if inner.is_empty or inner.geom_type != 'Polygon':
        inner = poly
    posts = []
    n = len(ring)
    for i in range(n):
        a, c = ring[i], ring[(i + 1) % n]
        L = float(np.hypot(*(c - a)))
        if L < 0.3:
            continue
        mid = (a + c) / 2; d = (c - a) / L; out = np.array([d[1], -d[0]])  # CCW ring: outward = right normal
        probe = shapely.Point(mid + out * 0.6)
        attached = any(o.contains(probe) for o in others)
        if attached:
            continue
        m = max(1, int(math.ceil(L / SPAN_M)))
        for j in range(m + 1):
            p = a + (c - a) * (j / m)
            q = shapely.ops.nearest_points(inner, shapely.Point(p))[0] if not inner.contains(shapely.Point(p)) else shapely.Point(p)
            posts.append((round(q.x, 3), round(q.y, 3)))
    # interior grid for deep canopies
    minx, miny, maxx, maxy = poly.bounds
    depth = 2 * _inradius(poly)
    if depth > 2 * INTERIOR_SPAN_M:
        xs = np.arange(minx + INTERIOR_SPAN_M, maxx - INTERIOR_SPAN_M / 2, INTERIOR_SPAN_M)
        ys = np.arange(miny + INTERIOR_SPAN_M, maxy - INTERIOR_SPAN_M / 2, INTERIOR_SPAN_M)
        for x in xs:
            for y in ys:
                if inner.buffer(-2.0).contains(shapely.Point(x, y)):
                    posts.append((round(float(x), 3), round(float(y), 3)))
    # de-duplicate, drop posts on carriageways (roads pass under: posts stand beside them)
    uniq = []
    for p in posts:
        if all(math.dist(p, q) > 0.8 for q in uniq):
            uniq.append(p)
    kept = [p for p in uniq if not any(c.contains(shapely.Point(p)) for c in carriageways)]
    on_road = len(uniq) - len(kept)
    if len(kept) < 2 and uniq:      # a roof fully over a road still needs support: keep its corner posts
        kept = uniq; on_road = 0
    size = 0.12 if family == 'steel' and area < 60 else 0.25 if family == 'steel' else 0.16
    return dict(version=VERSION, kind=k, posts=[list(p) for p in kept], post_m=size, slab_m=round(slab, 3),
                clearance_m=round(clear, 3), material=family, height_source=source, height_from_m=round(base_h, 3),
                posts_skipped_on_carriageway=on_road,
                passable=dict(vehicle=k != 'shelter' and clear >= VEHICLE_CLEARANCE_M, pedestrian=clear >= PEDESTRIAN_CLEARANCE_M))


def _inradius(poly):
    lo, hi = 0.0, max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]) / 2
    for _ in range(14):
        mid = (lo + hi) / 2
        if poly.buffer(-mid).is_empty:
            hi = mid
        else:
            lo = mid
    return lo


def floating_spec(b):
    w = (b.get('placement_v5') or {}).get('water_v5')
    poly = footprint(b)
    if not w or poly is None:
        return None
    level = float(w['level_m']); top = level + float(w.get('freeboard_m') or 0.35)
    deck = poly.buffer(DECK_OVERHANG_M, join_style='mitre', mitre_limit=2.0).simplify(0.05)
    if deck.geom_type != 'Polygon':
        return None
    ring = [list(map(lambda v: round(float(v), 3), q)) for q in np.asarray(deck.exterior.coords)[:-1]]
    if not Polygon(ring).exterior.is_ccw:
        ring = ring[::-1]
    tris = shapely.constrained_delaunay_triangles(Polygon(ring))
    index = {tuple(q): i for i, q in enumerate(ring)}
    triangles = []
    for tri in getattr(tris, 'geoms', []):
        c = [tuple(round(float(v), 3) for v in q) for q in np.asarray(tri.exterior.coords)[:3]]
        if all(q in index for q in c):
            i, j, k_ = (index[q] for q in c)
            a, bb, cc = np.array(c[0]), np.array(c[1]), np.array(c[2])
            if (bb - a)[0] * (cc - a)[1] - (bb - a)[1] * (cc - a)[0] < 0:
                j, k_ = k_, j
            triangles += [i, j, k_]
    if not triangles:
        return None
    return dict(version=VERSION, deck_ring=ring, deck_triangles=triangles, deck_top_m=round(top, 3),
                deck_thickness_m=DECK_THICKNESS_M, hull_bottom_m=round(level - HULL_DRAFT_M, 3), water_level_m=round(level, 3),
                overhang_m=DECK_OVERHANG_M, deck_material='timber', hull_material='metal',
                source='placement_v5.water_v5 (%s)' % w.get('source'))


# ------------------------------------------------------------------------------------------------------------- step
def carriageway_polys(scene):
    out = []
    for r in scene.get('roads') or []:
        tg = r.get('tags') or {}
        if tg.get('highway') in (None, 'footway', 'path', 'steps', 'cycleway', 'pedestrian', 'track', 'bridleway', 'corridor'):
            continue
        try:
            out.append(LineString([p[:2] for p in r['points']]).buffer(float(r.get('width_m') or 6) / 2, cap_style='flat'))
        except (ValueError, TypeError):
            pass
    return out


def prepare(scene_path):
    from scene_io_v1 import key_hashes, write_changed_keys
    path = Path(scene_path)
    scene = json.loads(path.read_text(encoding='utf-8'))
    before = key_hashes(scene)
    had = 'building_structures_v1' in scene
    blds = scene.get('buildings') or []
    polys = [footprint(b) for b in blds]
    valid = [i for i, p in enumerate(polys) if p is not None]
    tree = shapely.STRtree([polys[i] for i in valid]) if valid else None
    roads = carriageway_polys(scene)
    rtree = shapely.STRtree(roads) if roads else None
    stats = dict(open=0, open_height_from_type=0, posts=0, posts_skipped_on_carriageway=0, floating=0, removed=0,
                 by_kind={})
    for i, b in enumerate(blds):
        p = polys[i]
        if is_open(b) and p is not None:
            others = [polys[valid[j]] for j in (tree.query(p.buffer(1.0)) if tree is not None else []) if valid[j] != i and not is_open(blds[valid[j]])]
            near = [roads[j] for j in rtree.query(p.buffer(1.0))] if rtree is not None else []
            spec = open_spec(b, others, near)
            if spec:
                b['open_structure_v1'] = spec
                stats['open'] += 1; stats['posts'] += len(spec['posts'])
                stats['posts_skipped_on_carriageway'] += spec['posts_skipped_on_carriageway']
                stats['open_height_from_type'] += spec['height_source'] == 'type_clearance'
                stats['by_kind'][spec['kind']] = stats['by_kind'].get(spec['kind'], 0) + 1
                continue
        if 'open_structure_v1' in b:
            b.pop('open_structure_v1'); stats['removed'] += 1
    for b in blds:
        f = floating_spec(b)
        if f:
            b['floating_v1'] = f; stats['floating'] += 1
        elif 'floating_v1' in b:
            b.pop('floating_v1'); stats['removed'] += 1
    scene['building_structures_v1'] = dict(
        version=VERSION, source='tools/building_structures_v1.py', stats=stats,
        rules=dict(open_building=sorted(OPEN_BUILDING), open_shelter_types=sorted(OPEN_SHELTER), post_span_m=SPAN_M,
                   vehicle_clearance_m=VEHICLE_CLEARANCE_M, pedestrian_clearance_m=PEDESTRIAN_CLEARANCE_M,
                   deck_overhang_m=DECK_OVERHANG_M, hull_draft_m=HULL_DRAFT_M),
        scope='Open structures: posts and clearances inferred from OSM type/size (mapped height/min_height win); floating '
              'homes: generic pontoon hull + timber deck, not the surveyed hull form.')
    if stats['open'] == 0 and stats['floating'] == 0 and not stats['removed'] and not had:
        return None
    # the native loader rejects a scene with facade openings outside a (lowered) wall: same check as TruthSceneValidation.h
    from check_facade_bounds_v1 import problems
    bad = {b.get('id'): problems(b) for b in blds if b.get('open_structure_v1') or b.get('floating_v1')}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        raise SystemExit(f'{path.name}: facade bounds would fail natively: {dict(list(bad.items())[:5])}')
    changed = write_changed_keys(path, scene, before)
    return dict(stats=stats, changed=changed)


if __name__ == '__main__':
    for p in sys.argv[1:]:
        r = prepare(p)
        print(p, json.dumps(r), flush=True)
