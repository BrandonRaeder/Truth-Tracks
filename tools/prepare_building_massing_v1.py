"""MIT. Step 6 of the v3 pipeline: building massing from OSM building:part (setbacks, tower-on-podium).

Fetches building:part ways for the scene core (Overpass, ODbL; snapshot kept in data/building_massing_v1/ so reruns are
deterministic), assigns parts to core buildings (representative point inside the outline) and writes
building.massing_v1 = {parts: [full synthetic building records], replaces_outline, coverage, ...}.
Each part record carries footprint/height relative to its min_height, roof_detail, facade_detail (openings, rooms,
material_v2 from the parent, typology_v1 glazing of the parent, rooftop modules), roof_furnishings and
massing_part_v1 {parent_id, parent_ring, min_height_m}. Native: TruthSimulation.cpp builds every part on the parent's
terrain base + min_height and skips the outline when replaces_outline (OSM Simple 3D Buildings semantics: parts cover
the outline). When parts do not cover the outline, the outline is kept and only parts rising above it are added (on its
roof). Lower parts are inset by a few cm per rank so coincident facades never z-fight.
Outlines without OSM parts whose step-3c nDSM measurement found two roof tiers (height_inference_v4.ndsm.step) get the
upper tier as one part on the measured podium (same code path, massing_v1.source 'nDSM ...'); OSM building:part always wins.
Parent footprints/ids are untouched (ground hashes stay valid); parent scenes are never modified.
Run after step 5 (typology) and before step 7 (tools/prepare_roof_imagery_v1.py).

    .venv/Scripts/python.exe tools/prepare_building_massing_v1.py data/scenes/ecology_denver_classes_v3.json ...
"""
import collections
import copy
import hashlib
import json
import os
import math
import re
import sys
import urllib.parse
from pathlib import Path

import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import building_library_v2 as lib2  # noqa: E402
import building_typology_v1 as typ  # noqa: E402
import generate_building_details as gbd  # noqa: E402
import generate_facade_interiors as gfi  # noqa: E402
import generate_facades as gf  # noqa: E402
import generate_roof_furnishings as grf  # noqa: E402
import prepare_building_materials_v2 as prep  # noqa: E402
from download_cache import DownloadCache  # noqa: E402
from prepare_scene import local_point  # noqa: E402

SNAPSHOTS = ROOT / 'data/building_massing_v1'
LEVEL_M = 3.2
COPY_TAGS = ('building', 'building:use', 'building:colour', 'building:material', 'roof:colour', 'roof:material', 'name', 'shop', 'amenity')


def num(v):
    try:
        m = re.match(r'^\s*(-?\d+(?:\.\d+)?)\s*(m)?\s*$', str(v))
        return float(m.group(1)) if m else None
    except (TypeError, ValueError):
        return None


def fetch(scene, name):
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    snap = SNAPSHOTS / f'{name}_parts.json'
    if snap.exists():
        data = json.loads(snap.read_text(encoding='utf-8'))
        return data, dict(file=snap.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(snap.read_bytes()).hexdigest(), request=data['request'])
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    # query radius from the scene's own core buildings (any location): farthest footprint vertex + margin
    r = max([math.hypot(*q[:2]) for b in scene.get('buildings') or [] for q in b['footprint']] or [100.0]) + 60.0
    dy = r / 111000; dx = dy / math.cos(math.radians(lat)); bbox = ','.join(map(str, [lat - dy, lon - dx, lat + dy, lon + dx]))
    q = f'[out:json][timeout:60];(way["building:part"]({bbox}););out geom;'
    url = 'https://overpass-api.de/api/interpreter?' + urllib.parse.urlencode({'data': q})
    path, _ = DownloadCache(ROOT / 'data/cache/http', 2 * 1024 ** 3).fetch(url)
    raw = json.loads(path.read_bytes())
    if raw.get('remark') or not isinstance(raw.get('elements'), list):
        raise ValueError('Incomplete Overpass response')
    parts = [dict(id=e['id'], tags=e.get('tags', {}), latlon=[[g['lat'], g['lon']] for g in e.get('geometry', [])]) for e in raw['elements'] if e['type'] == 'way']
    data = dict(request=url, provider='OpenStreetMap contributors', license='ODbL-1.0', attribution_url='https://www.openstreetmap.org/copyright',
                origin=[lat, lon], parts=sorted(parts, key=lambda p: p['id']))
    snap.write_text(json.dumps(data, separators=(',', ':')), encoding='utf-8')
    return data, dict(file=snap.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(snap.read_bytes()).hexdigest(), request=url)


def part_heights(tags, parent_h):
    h = num(tags.get('height')); lv = num(tags.get('building:levels'))
    mn = num(tags.get('min_height')); ml = num(tags.get('building:min_level'))
    if mn is None:
        mn = (ml or 0.0) * LEVEL_M
    if h is None and lv is not None:
        h = (lv + (num(tags.get('roof:levels')) or 0)) * LEVEL_M
        if ml is not None and num(tags.get('min_height')) is None and lv < ml + 0.5:  # levels counted from ground vs from min_level
            h = mn + lv * LEVEL_M
    src = 'osm_part_height' if num(tags.get('height')) is not None else ('osm_part_levels' if lv is not None else 'parent_height')
    if h is None:
        h = parent_h
    return float(h), float(mn), src


def polygon(points):
    p = Polygon(points)
    if not p.is_valid:
        p = p.buffer(0)
        if p.geom_type == 'MultiPolygon':
            p = max(p.geoms, key=lambda g: g.area)
    return orient(p, 1.0) if p.geom_type == 'Polygon' and not p.is_empty else None


def ring(poly):
    pts = list(poly.exterior.coords)[:-1]
    out = []
    for x, y in pts:  # drop near-duplicate vertices (degenerate facade edges)
        if not out or math.dist(out[-1], (x, y)) > 0.05:
            out.append((x, y))
    if len(out) > 2 and math.dist(out[0], out[-1]) <= 0.05:
        out.pop()
    return [[round(x, 4), round(y, 4), 0.0] for x, y in out]


def assign(scene, data):
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    blds = [b for b in scene.get('buildings') or [] if 'roof_detail' in b and 'facade_detail' in b]
    polys = [Polygon([p[:2] for p in b['footprint']]).buffer(0) for b in blds]
    tree = shapely.STRtree(polys)
    out = collections.defaultdict(list)
    for p in data['parts']:
        if len(p['latlon']) < 4 or p['latlon'][0] != p['latlon'][-1]:
            continue
        poly = polygon([local_point(a, b, lat, lon)[:2] for a, b in p['latlon']])
        if poly is None or poly.area < 1:
            continue
        c = poly.representative_point()
        hits = [i for i in tree.query(c) if polys[i].buffer(0.5).contains(c)]
        if hits:  # buildings v5: the outline that best matches the part (a tower way inside a palace relation keeps its parts)
            i = max(hits, key=lambda k: polys[k].intersection(poly).area / max(polys[k].union(poly).area, 1e-9))
            out[blds[i]['id']].append((p, poly))
    return {b['id']: (b, polys[k], out[b['id']]) for k, b in enumerate(blds) if out[b['id']]}


def make_part(parent, pid, poly, h, mn, tags, src, roads_tree, roads_geoms, region, library, typology, glass, ground):
    ptags = {k: parent['tags'][k] for k in COPY_TAGS if k in (parent.get('tags') or {})}
    ptags.update({k: v for k, v in tags.items() if k not in ('building:part', 'height', 'min_height', 'building:levels', 'building:min_level')})
    ptags['building'] = (parent.get('tags') or {}).get('building', 'yes')
    lv = num(tags.get('building:levels')); ml = num(tags.get('building:min_level')) or 0
    if lv is not None and lv - ml >= 1 and (h - mn) / max(lv - ml, 1) >= 2.2:
        ptags['building:levels'] = str(int(round(lv - ml)))
    b = dict(id=pid, footprint=ring(poly), height_m=round(h - mn, 3), height_source='osm_height' if src == 'osm_part_height' else 'osm_levels',
             tags=ptags, facade_style=copy.deepcopy(parent.get('facade_style')))
    b['roof_triangles'] = []
    gbd.detail(b)
    if parent.get('facade_style'):
        b['facade_style'] = copy.deepcopy(parent['facade_style'])
    b['roof_triangles'] = b['roof_detail']['triangles']
    f = gf.detail(b, roads_tree)
    b['facade_detail'] = f
    gfi.enrich(dict(buildings=[b]))
    if not ground:  # elevated volume: no doors, no ground-floor glazing logic
        for e in f['edges']:
            e['openings'] = [o for o in e['openings'] if o['kind'] not in ('door', 'garage_door')]
    pf = parent['facade_detail']
    if 'material_v2' in pf:
        f['material_v2'] = copy.deepcopy(pf['material_v2'])
    roof = b['roof_detail']
    sel = lib2.select(library, b, region, height_m=float(b['height_m']), roof_shape=roof.get('shape'))
    roof['material_v2'] = prep.spec(library, sel['roof'])
    b['roof_furnishings'] = grf.detail(b)
    if typology:
        g = copy.deepcopy(glass) if glass else None
        if g and not ground:
            g['reflective_min_z_m'] = 0.0
        style, _ = typ.widen_windows(b, typology) if g else ('keep', 0)
        if g:
            g['window_style'] = style
        modules = []
        if ground and g and roads_tree is not None:
            n = typ.storefronts(b, typology, typ.street_edges(b, roads_tree, roads_geoms))
            modules += typ.awnings(b, typology) if n else []
        top, _ = typ.rooftop(b, typology, g)
        if top:  # rooftop() removed HVAC under the penthouse from roof_furnishings
            modules += top
        f['typology_v1'] = dict(version=1, typology=typology, evidence=dict(pf['typology_v1'].get('evidence') or {}, massing_part=True),
                                glazing=g, modules=modules, source=pf['typology_v1'].get('source'))
    b['massing_part_v1'] = dict(parent_id=parent['id'], parent_ring=[p[:2] for p in parent['footprint']], min_height_m=round(mn, 3),
                                osm_part=tags.get('_osm_id'), height_source=src)
    return b


def merge_stacks(parts):
    """Buildings v5: S3DB towers modelled as a narrow (often black) core part threaded through thin full-size slabs
    (cornices / floor bands; the core stands for the open belfry) rendered as a pagoda of stacked boxes. A core part that
    lies inside >= 1 thin slab (<= 4 m tall, 1.6-5x its area, >= 2 distinct levels, vertically within the core's span) becomes one solid
    shaft with the largest slab's footprint over the core's span; landmark tags (man_made / tower:type) are kept so
    step 6b gives it belfry openings. Generic (no ids); other parts are unchanged."""
    out = list(parts)
    for c in sorted(parts, key=lambda q: q['poly'].area):
        if not any(c is q for q in out):
            continue
        slabs = [s for s in out if s is not c and s['h'] - s['mn'] <= 4.0 and 1.6 * c['poly'].area <= s['poly'].area <= 5.0 * c['poly'].area
                 and s['poly'].buffer(0.5).contains(c['poly']) and s['mn'] >= c['mn'] - 0.5 and s['h'] <= c['h'] + 0.5]
        if len({round(s['mn'], 1) for s in slabs}) < 2:  # a shaft needs >= 2 bands; one ring around a lantern/drum is not a tower
            continue
        big = max(slabs, key=lambda s: s['poly'].area)
        tags = {k: v for k, v in big['tags'].items() if k != '_osm_id'}
        for s in slabs + [c]:
            for k in ('man_made', 'tower:type', 'name', 'wikipedia'):
                if k in s['tags'] and k not in tags:
                    tags[k] = s['tags'][k]
        tags['_osm_id'] = c['tags'].get('_osm_id')
        merged = dict(osm=f"stack{c['osm']}", tags=tags, poly=big['poly'], h=max([c['h']] + [s['h'] for s in slabs]), mn=c['mn'],
                      src=c['src'], merged_stack_v5=sorted(str(q['osm']) for q in slabs + [c]))
        out = [q for q in out if q is not c and not any(q is s for s in slabs)] + [merged]
    return out


def massing(b, outline, found, roads_tree, roads_geoms, region, library):
    H = float(b['height_m'])
    parts = []
    for p, poly in found:
        h, mn, src = part_heights(p['tags'], H)
        if poly.area < 12 or h - mn < 2.0 or h > 900:
            continue
        parts.append(dict(osm=p['id'], tags=dict(p['tags'], _osm_id=p['id']), poly=poly, h=h, mn=mn, src=src))
    if not parts:
        return None, 'no usable parts'
    parts = merge_stacks(parts)
    ground = [q for q in parts if q['mn'] < 0.5]
    cover = unary_union([q['poly'] for q in ground]).intersection(outline).area / outline.area if ground else 0.0
    significant = any(abs(q['h'] - H) > 3 and q['poly'].area > 40 for q in parts) or any(q['mn'] > 2 and q['poly'].area > 60 for q in parts)
    if not significant:
        return None, 'parts match the outline height'
    replaces = cover >= 0.9
    if replaces:
        rest = outline.difference(unary_union([q['poly'] for q in ground]).buffer(0.05))
        pieces = [g for g in (rest.geoms if hasattr(rest, 'geoms') else [rest]) if g.geom_type == 'Polygon' and g.area >= 4 and not g.buffer(-0.3).is_empty]
        for k, g in enumerate(pieces):  # fill uncovered outline pieces at the height of the longest-touching ground part
            best = max(ground, key=lambda q: q['poly'].buffer(0.1).intersection(g.boundary).length)
            parts.append(dict(osm=f'fill{k}', tags=dict(best['tags'], _osm_id=None), poly=orient(g, 1.0), h=best['h'], mn=0.0, src='fill_from_adjacent_part'))
    else:  # keep the outline as the podium; add only volumes rising above it, standing on its roof
        parts = [dict(q, mn=max(q['mn'], H)) for q in parts if q['h'] > H + 2.0]
        if not parts:
            return None, 'parts do not rise above the kept outline'
    parts.sort(key=lambda q: (-q['h'], str(q['osm'])))
    parts = parts[:24]
    t = (b['facade_detail'].get('typology_v1') or {})
    typology, glass = t.get('typology'), t.get('glazing')
    records = []
    for rank, q in enumerate(parts):
        inset = min(0.2, 0.03 * rank)
        poly = q['poly'].buffer(-inset, join_style='mitre') if inset else q['poly']
        if poly.is_empty:
            continue
        if poly.geom_type == 'MultiPolygon':
            poly = max(poly.geoms, key=lambda g: g.area)
        poly = orient(poly.simplify(0.05), 1.0)
        if len(poly.exterior.coords) < 4 or poly.area < 4:
            continue
        try:
            rec = make_part(b, f"{b['id']}/part_{q['osm']}", poly, q['h'], q['mn'], q['tags'], q['src'], roads_tree, roads_geoms,
                            region, library, typology, glass, ground=q['mn'] < 0.5)
        except (ValueError, ZeroDivisionError, IndexError) as error:
            print('  skip part', b['id'], q['osm'], error)
            continue
        records.append(rec)
    if not records:
        return None, 'no part geometry'
    if not replaces:  # remove outline roof equipment / penthouses standing where a part rises
        occupied = unary_union([Polygon([p[:2] for p in r['footprint']]) for r in records]).buffer(0.5)
        rf = b.get('roof_furnishings') or {}
        rf['modules'] = [m for m in rf.get('modules') or [] if not occupied.intersects(Polygon(grf.footprint(m).exterior.coords))]
        if t.get('modules'):
            t['modules'] = [m for m in t['modules'] if not occupied.contains(shapely.geometry.Point(m['position_m'][:2]))]
    return dict(version=1, replaces_outline=replaces, coverage=round(cover, 3), parts=records,
                tallest_m=round(max(q['h'] for q in parts), 2), source='OSM building:part (Simple 3D Buildings); facades/rooms inferred'), 'ok'


NDSM_PART_ROOF = {'flat': 'flat', 'gabled': 'gabled', 'hipped': 'gabled', 'skillion': 'gabled'}   # legacy part generator forms


def ndsm_parts(b):
    """Measured two-tier roofs (step 3c, nDSM): the upper tier as one building:part-like volume (OSM part semantics: height =
    top above ground, roof:shape / roof:height from the measured upper roof); the outline stays the lower podium."""
    st = ((b.get('height_inference_v4') or {}).get('ndsm') or {}).get('step')
    if not st or b.get('height_source') != 'measured_ndsm_v1':
        return []
    poly = polygon([tuple(q) for q in st['ring']])
    if poly is None:
        return []
    shape = NDSM_PART_ROOF.get(st.get('shape') or 'flat', 'flat')
    top = float(st['ridge_m'] if shape != 'flat' else st['eaves_m'])
    tags = {'height': f'{top:.2f}', 'roof:shape': shape}
    if shape != 'flat':
        tags['roof:height'] = f"{max(0.6, float(st['ridge_m']) - float(st['eaves_m'])):.2f}"
    return [(dict(id='ndsm1', tags=tags), poly)]


def prepare(scene_path, library):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    name = str(scene.get('name') or Path(scene_path).stem).split('_classes_v3')[0]
    data, receipt = fetch(scene, name)
    region = lib2.region_for_scene(scene)[0]
    geoms = [LineString([p[:2] for p in r['points']]) for r in scene.get('roads') or [] if len(r.get('points') or []) >= 2
             and str((r.get('tags') or {}).get('highway', '')) not in ('footway', 'path', 'steps', 'cycleway', 'corridor')]
    roads_tree = shapely.STRtree(geoms) if geoms else None
    for b in scene.get('buildings') or []:
        b.pop('massing_v1', None)
    stats = collections.Counter(); n_parts = 0; changed = []
    jobs = assign(scene, data)
    for b in scene.get('buildings') or []:   # nDSM steps (3c) for outlines without OSM parts
        found = ndsm_parts(b) if b['id'] not in jobs and 'roof_detail' in b and 'facade_detail' in b else []
        if found:
            jobs[b['id']] = (b, Polygon([q[:2] for q in b['footprint']]).buffer(0), found)
    for bid, (b, outline, found) in sorted(jobs.items()):
        m, why = massing(b, outline, found, roads_tree, geoms, region, library)
        if found and found[0][0]['id'] == 'ndsm1':
            why = 'ndsm_' + why
            if m:
                m['source'] = 'nDSM upper roof tier (elevation_ndsm_v1, step 3c); facades/rooms inferred'
                for r in m['parts']:
                    r['massing_part_v1']['height_source'] = 'measured_ndsm_v1'
        stats[why] += 1
        if m:
            b['massing_v1'] = m; n_parts += len(m['parts'])
            changed.append(dict(id=bid, name=(b.get('tags') or {}).get('name'), parts=len(m['parts']), replaces=m['replaces_outline'], tallest_m=m['tallest_m'], height_m=b['height_m']))
    scene['building_massing_v1'] = dict(version=1, osm_parts=receipt, buildings=len(changed), parts=n_parts, outcomes=dict(stats),
                                        scope='Massing from OSM building:part; display geometry, outline footprints unchanged.')
    tmp = Path(str(scene_path) + '.tmp')  # replace, never rewrite in place (scene files may be hard-linked into run snapshots)
    tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); os.replace(tmp, scene_path)
    return dict(buildings=len(changed), parts=n_parts, outcomes=dict(stats), changed=changed)


if __name__ == '__main__':
    library = lib2.load_library()
    for p in sys.argv[1:]:
        r = prepare(p, library)
        print(p, json.dumps({k: v for k, v in r.items() if k != 'changed'}), flush=True)
        for c in r['changed']:
            print('  ', json.dumps(c))
