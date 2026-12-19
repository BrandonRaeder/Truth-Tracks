"""MIT. V3 step 3a (buildings v5): OSM multipolygon building relations as core buildings.

tools/prepare_scene.py (hash-bound in receipts, never edited) counts `relation[building]` multipolygons as
`unsupported.multipolygon_buildings` and drops them, so courtyard palazzi, cloisters, city gates and large civic blocks
(e.g. a town hall mapped as outer + inner ring) were missing from the core and only showed up as flat context-ring boxes.
This versioned path reads the scene's own preserved OSM source (sha256 = source.raw_sha256; nothing is downloaded),
assembles each relation's outer/inner rings from its member ways and adds it to the DERIVED scene's core building list:

  * ids `osm_relation_<id>` (no courtyard) or `osm_relation_<id>_p<k>` (courtyard buildings are cut into wings through
    each inner ring, so every piece is a simple polygon the existing roof/facade/room generators and the native builder
    accept; cut walls are shared party walls and get no openings, step 6c),
  * heights/tags exactly as prepare_scene.convert treats a building way (height / building:levels / inferred),
  * roof, facade style, openings, rooms and roof furniture from the unchanged legacy generators (same as preparation),
  * skipped when an outer member way is itself a core building way, or the polygon is mostly covered by core buildings.
The context-ring features file is hash-locked: the ring entries that the new core buildings replace (the relation, its
building:part children, ring buildings mostly inside the new footprints) are listed in scene key `context_suppress_v5`
(bound to the features sha256) and skipped natively (TruthContextFeatures.cpp).
Run on a derived *_classes_v3.json scene BEFORE step 3b (then 3b..7). Idempotent: previous relation buildings are
removed and re-derived from the source on every run. Parent scenes are never written. Street lights, utility poles,
lattice trees and shrubs inside the new pieces are removed (`relation_buildings_v5.dependents_cleared`);
`--dependents-only` applies just that to an already prepared scene.

    .venv/Scripts/python.exe tools/prepare_relation_buildings_v5.py data/scenes/newloc_siena_classes_v3.json ...
"""
import collections
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import split, unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import generate_building_details as gbd  # noqa: E402
import generate_facade_interiors as gfi  # noqa: E402
import generate_facades as gf  # noqa: E402
import generate_roof_furnishings as grf  # noqa: E402
from geometry import triangulate  # noqa: E402
from prepare_scene import from_xml, local_point, number  # noqa: E402

VERSION = 1
MAX_PIECES = 48


def source_elements(scene):
    src = scene.get('source') or {}
    want = src.get('raw_sha256')
    for key in ('preserved_file', 'raw_file'):
        if not src.get(key):
            continue
        p = Path(src[key]); p = p if p.is_absolute() else ROOT / p
        if not p.exists():
            continue
        raw = p.read_bytes()
        if want and hashlib.sha256(raw).hexdigest() != want:
            continue
        data = from_xml(raw) if raw.lstrip().startswith(b'<') else json.loads(raw)
        rel = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name
        return data['elements'], dict(file=rel, sha256=hashlib.sha256(raw).hexdigest())
    return None, None


def join_rings(segments):
    """Member ways (lists of (lat, lon)) -> closed rings by endpoint matching; open leftovers are dropped."""
    segs = [list(s) for s in segments if len(s) >= 2]
    rings = []
    while segs:
        cur = segs.pop(0)
        while cur[0] != cur[-1]:
            for i, s in enumerate(segs):
                if s[0] == cur[-1]:
                    cur += s[1:]
                elif s[-1] == cur[-1]:
                    cur += s[::-1][1:]
                elif s[-1] == cur[0]:
                    cur = s + cur[1:]
                elif s[0] == cur[0]:
                    cur = s[::-1] + cur[1:]
                else:
                    continue
                segs.pop(i); break
            else:
                break
        if cur[0] == cur[-1] and len(cur) >= 4:
            rings.append(cur)
    return rings


def relation_polygons(rel, ways, lat0, lon0):
    outer, inner = [], []
    for m in rel.get('members') or []:
        if m.get('type') != 'way':
            continue
        geom = m.get('geometry')
        if not geom:
            w = ways.get(int(m['ref']))
            geom = w.get('geometry') if w else None
        if not geom:
            return None, 'missing_member_geometry'
        pts = [(g['lat'], g['lon']) for g in geom]
        (inner if m.get('role') == 'inner' else outer).append(pts)
    loc = lambda ring: [tuple(local_point(a, b, lat0, lon0)[:2]) for a, b in ring]
    outers = [Polygon(loc(r)).buffer(0) for r in join_rings(outer)]
    holes = [Polygon(loc(r)).buffer(0) for r in join_rings(inner)]
    if not outers:
        return None, 'no_closed_outer_ring'
    polys = []
    for o in outers:
        for g in (o.geoms if hasattr(o, 'geoms') else [o]):
            for h in holes:
                if g.contains(h.representative_point()):
                    g = g.difference(h)
            polys += [q for q in (g.geoms if hasattr(g, 'geoms') else [g]) if q.geom_type == 'Polygon' and q.area >= 4]
    return polys, 'ok'


def decompose(poly):
    """Cut a polygon with holes into simple wings: one straight cut through each hole along the cheaper principal axis."""
    queue, out = [poly], []
    while queue and len(out) + len(queue) <= MAX_PIECES:
        p = queue.pop()
        if not p.interiors:
            out.append(p); continue
        hole = max((Polygon(r) for r in p.interiors), key=lambda h: h.area)
        c = hole.centroid
        rect = list(p.minimum_rotated_rectangle.exterior.coords)
        ang = math.atan2(rect[1][1] - rect[0][1], rect[1][0] - rect[0][0])
        span = 4 * math.sqrt(p.minimum_rotated_rectangle.area) + 4 * max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1])
        best = None
        for a in (ang, ang + math.pi / 2):
            d = (math.cos(a) * span, math.sin(a) * span)
            line = LineString([(c.x - d[0], c.y - d[1]), (c.x + d[0], c.y + d[1])])
            parts = [g for g in split(p, line).geoms if g.geom_type == 'Polygon' and g.area > 0.5]
            if len(parts) < 2:
                continue
            cost = line.intersection(p).length
            if best is None or cost < best[0]:
                best = (cost, parts)
        if best is None:
            out.append(Polygon(p.exterior)); continue  # cannot cut: keep the outline (courtyard lost, wall still right)
        queue += best[1]
    out += [Polygon(q.exterior) for q in queue]
    return out


def footprint(poly):
    poly = orient(poly.simplify(0.03), 1.0)
    pts = []
    for x, y in list(poly.exterior.coords)[:-1]:
        if not pts or math.dist(pts[-1], (x, y)) > 0.05:
            pts.append((x, y))
    if len(pts) > 2 and math.dist(pts[0], pts[-1]) <= 0.05:
        pts.pop()
    return [[round(x, 4), round(y, 4), 0.0] for x, y in pts]


def record(rid, tags, poly, k, n, holes):
    ring = footprint(poly)
    if len(ring) < 3:
        return None
    roof = triangulate([p[:] for p in ring]) if Polygon([p[:2] for p in ring]).exterior.is_ccw else None
    if roof is None:
        return None
    t = {key: v for key, v in tags.items() if key != 'type'}
    default = max(3.0, number(t.get('building:levels'), 2) * 3.1)
    height = max(2.0, min(400.0, number(t.get('height'), default)))
    return {'id': f'osm_relation_{rid}' if n == 1 else f'osm_relation_{rid}_p{k}', 'footprint': ring, 'roof_triangles': roof, 'height_m': height,
            'height_source': 'osm_height' if 'height' in t else 'osm_levels' if 'building:levels' in t else 'inferred', 'tags': t,
            'relation_v5': dict(version=VERSION, relation_id=rid, piece=k, pieces=n, courtyards=holes,
                                source='OSM multipolygon building relation; courtyard buildings cut into wings through each inner ring')}


def detail(b, roads_tree):
    gbd.detail(b)
    b['facade_detail'] = gf.detail(b, roads_tree)
    gfi.enrich(dict(buildings=[b]))
    b['roof_furnishings'] = grf.detail(b)
    return b


def suppress(scene, added, rel_ids):
    feat = (scene.get('surroundings') or {}).get('features') or {}
    path = ROOT / feat['file'] if feat.get('file') else None
    if not added or not path or not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != feat.get('sha256'):
        return None
    union = unary_union([Polygon([p[:2] for p in b['footprint']]).buffer(0) for b in added])
    ids, why = [], collections.Counter()
    names = {f'osm_relation_{r}' for r in rel_ids}
    for c in json.loads(raw).get('buildings') or []:
        if c['id'] in names:
            ids.append(c['id']); why['relation'] += 1; continue
        if c.get('parent_id') in names:
            ids.append(c['id']); why['relation_part'] += 1; continue
        ring = (c.get('wall_rings') or [[]])[0]
        if len(ring) < 3:
            continue
        g = Polygon([p[:2] for p in ring]).buffer(0)
        if g.area > 0 and g.intersects(union) and g.intersection(union).area >= 0.5 * g.area:
            ids.append(c['id']); why['covered'] += 1
    return dict(version=VERSION, features_sha256=feat['sha256'], ids=sorted(ids), reasons=dict(why),
                generator='tools/prepare_relation_buildings_v5.py',
                scope='Context-ring entries rebuilt as core buildings (display only; the features file is unchanged).')


def prepare(scene_path):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    scene['buildings'] = [b for b in scene.get('buildings') or [] if 'relation_v5' not in b]  # idempotent re-derivation
    elements, receipt = source_elements(scene)
    if elements is None:
        scene.pop('context_suppress_v5', None)
        scene['relation_buildings_v5'] = dict(version=VERSION, added=0, note='no preserved OSM source with matching sha256 in this scene')
        write(scene_path, scene); return scene['relation_buildings_v5']
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']
    ways = {e['id']: e for e in elements if e['type'] == 'way'}
    core_ids = {b['id'] for b in scene['buildings']}
    core_polys = [Polygon([p[:2] for p in b['footprint']]).buffer(0) for b in scene['buildings']]
    tree = shapely.STRtree(core_polys) if core_polys else None
    geoms = [LineString([p[:2] for p in r['points']]) for r in scene.get('roads') or [] if len(r.get('points') or []) >= 2]
    roads_tree = shapely.STRtree(geoms) if geoms else None
    stats = collections.Counter(); added = []; rel_ids = []
    for rel in sorted((e for e in elements if e['type'] == 'relation'), key=lambda e: e['id']):
        tags = rel.get('tags') or {}
        if 'building' not in tags or tags.get('building') == 'no' or tags.get('type') != 'multipolygon':
            continue
        stats['relations'] += 1
        if any(m.get('type') == 'way' and m.get('role') != 'inner' and f"osm_way_{m['ref']}" in core_ids for m in rel.get('members') or []):
            stats['skip_outer_way_is_core_building'] += 1; continue
        polys, why = relation_polygons(rel, ways, lat0, lon0)
        if not polys:
            stats['skip_' + why] += 1; continue
        recs = []
        for poly in polys:
            if tree is not None:
                near = [core_polys[i] for i in tree.query(poly)]
                cov = unary_union(near).intersection(poly).area / poly.area if near else 0.0
                if cov > 0.4:
                    stats['skip_covered_by_core'] += 1; continue
                if near and cov > 0.002:  # mapped core ways inside the outline (towers, chapels) keep their own volume
                    rest = poly.difference(unary_union(near).buffer(0.02))
                    subs = [g for g in (rest.geoms if hasattr(rest, 'geoms') else [rest]) if g.geom_type == 'Polygon' and g.area >= 4]
                    stats['clipped_by_core_way'] += 1
                    for g in subs:
                        recs += [(q, len(g.interiors)) for q in decompose(g) if q.area >= 2]
                    continue
            holes = len(poly.interiors)
            pieces = [q for q in decompose(poly) if q.area >= 2]
            recs += [(q, holes) for q in pieces]
        out = []
        for k, (q, holes) in enumerate(recs):
            try:
                r = record(rel["id"], tags, q, k, len(recs), holes)
            except ValueError:
                r = None
            if r is None:
                stats['skip_piece_geometry'] += 1; continue
            try:
                out.append(detail(r, roads_tree))
            except (ValueError, ZeroDivisionError, IndexError) as error:
                stats['skip_piece_generator'] += 1; print('  skip piece', r['id'], error)
        if out:
            added += out; rel_ids.append(rel['id']); stats['added_relations'] += 1; stats['added_pieces'] += len(out)
            stats['with_courtyards'] += int(any(h for _, h in recs))
    # Spread the new (large) records evenly through the list instead of appending them as one block: native components are
    # created in list order and a block of large adjacent non-Nanite meshes overflows the VSM per-group page-marking queue.
    base, out = scene['buildings'], []
    slots = {round((j + 1) * len(base) / (len(added) + 1)): [] for j in range(len(added))}
    for j, r in enumerate(added):
        slots[round((j + 1) * len(base) / (len(added) + 1))].append(r)
    for i, b in enumerate(base):
        out += slots.get(i, []); out.append(b)
    out += slots.get(len(base), [])
    scene['buildings'] = out
    sup = suppress(scene, added, rel_ids)
    if sup:
        scene['context_suppress_v5'] = sup
    else:
        scene.pop('context_suppress_v5', None)
    cleared = clear_dependents(scene)
    scene['relation_buildings_v5'] = dict(version=VERSION, source=receipt, added=len(added), relations=len(rel_ids), stats=dict(stats),
                                          scope='OSM multipolygon building relations added to the derived core (prepare_scene.py omits them).',
                                          **({'dependents_cleared': cleared} if cleared else {}))
    write(scene_path, scene)
    return scene['relation_buildings_v5']


def clear_dependents(scene):
    """Point layers placed before the relation buildings existed (street lights, utility poles, lattice trees, shrubs)
    must not stand inside the new walls (tools/scene_qa_v1.py furniture_in_building / tree_in_building). Removes those
    >= 0.3 m inside a relation piece; utility spans to a removed pole go with it. Returns removed counts per layer."""
    pieces = [Polygon([p[:2] for p in b['footprint']]).buffer(0).buffer(-0.3) for b in scene.get('buildings') or [] if 'relation_v5' in b]
    pieces = [q for q in pieces if not q.is_empty]
    removed = collections.Counter()
    if not pieces:
        return dict(removed)
    zone = unary_union(pieces); shapely.prepare(zone)

    def inside(xy):
        return bool(shapely.contains_xy(zone, float(xy[0]), float(xy[1])))

    def keep(rows, key, layer):
        out = [r for r in rows if not inside(r[key])]
        removed[layer] += len(rows) - len(out)
        return out
    sl = scene.get('street_lighting')
    if sl and sl.get('fixtures'):
        sl['fixtures'] = keep(sl['fixtures'], 'position', 'street_lighting')
    ut = scene.get('utilities')
    if ut and ut.get('poles'):
        ids = {q['id'] for q in ut['poles']}
        ut['poles'] = keep(ut['poles'], 'position', 'utility_poles')
        gone = ids - {q['id'] for q in ut['poles']}
        if gone:
            n = len(ut.get('spans') or [])
            ut['spans'] = [sp for sp in ut.get('spans') or [] if sp.get('a') not in gone and sp.get('b') not in gone]
            removed['utility_spans'] += n - len(ut['spans'])
    veg = scene.get('vegetation')
    if veg and veg.get('instances'):
        veg['instances'] = keep(veg['instances'], 'position', 'trees')
    sh = scene.get('shrubs')
    if sh and sh.get('instances'):
        sh['instances'] = keep(sh['instances'], 'position_enu_m', 'shrubs')
    return {k: v for k, v in removed.items() if v}


def dependents_only(scene_path):
    """Apply clear_dependents to an already prepared scene (only the changed keys are written back, re-read + atomic)."""
    from scene_io_v1 import key_hashes, write_changed_keys
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    before = key_hashes(scene)
    removed = clear_dependents(scene)
    if removed and scene.get('relation_buildings_v5'):
        scene['relation_buildings_v5']['dependents_cleared'] = removed
    return dict(removed=removed, written=write_changed_keys(scene_path, scene, before) if removed else [])


def write(scene_path, scene):
    tmp = Path(str(scene_path) + '.tmp')  # replace, never rewrite in place (scene files may be hard-linked into run snapshots)
    tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); os.replace(tmp, scene_path)


if __name__ == '__main__':
    if '--dependents-only' in sys.argv:  # existing scenes: only remove point layers inside relation pieces
        for p in [a for a in sys.argv[1:] if not a.startswith('--')]:
            print(p, json.dumps(dependents_only(p)), flush=True)
        sys.exit(0)
    for p in sys.argv[1:]:
        r = prepare(p)
        print(p, json.dumps({k: v for k, v in r.items() if k != 'source'}), flush=True)
