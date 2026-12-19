"""MIT. V3 step 6b (buildings v4): old-fabric facades, landmark openings, curved roofs, regional render colours.

Run AFTER step 6 (massing; parts are processed too) and BEFORE step 7 (roof imagery). Per core building / massing part:
  * landmark towers / minarets / places of worship (facade_detail.landmark_v1, step 3b) always carry belfry / slit / nave
    openings instead of a storey grid (mapped-height towers kept the generic grid before), with arched heads;
  * curved roofs: OSM roof:shape=dome / onion / cone|conical|spire and the landmark heuristics (compact mosques -> dome,
    bell towers whose pyramidal roof fell back to a gable -> radial pyramid) get a radial roof mesh in roof_detail
    (tools/buildings_v4.dome_roof); rooftop furniture/penthouses on them are removed;
  * old fabric (buildings_v4.old_fabric: pre-1945 start_date, historic/heritage tags, or the dense core of a region with
    historic urban fabric; masonry / render walls; punched-window typologies): irregular per-axis window layout (axes drift
    between floors, piano nobile / attic sizes, blind bays), French doors with balconies (iron railings), exterior louvred
    shutters, stone sills, street-face doors / shop openings with arched heads (opening.arch_rise_m, native
    TruthBuildings.cpp) - regional probabilities from buildings_v4.FACADE_STYLES;
  * render colour: stucco/adobe walls get a ColorMul mapping the scan's mean colour onto the regional painted-render palette
    (library tints; mapped building:colour wins) with per-building hue/lightness jitter (material_v2.plaster_v4).
Ornaments are typology_v1 box modules (roles sill/balcony/rail/baluster/shutter) drawn with M_SolidV1 (louvre = slats).
Deterministic per building id; idempotent (previous v4 modules / colours are replaced, not stacked).

    .venv/Scripts/python.exe tools/prepare_buildings_v4_facades.py data/scenes/newloc_siena_classes_v3.json ...
"""
import collections
import json
import math
import os
import sys
from pathlib import Path

import shapely
from shapely.geometry import LineString, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import building_library_v2 as lib2  # noqa: E402
import building_typology_v1 as typ  # noqa: E402
import buildings_v4 as v4  # noqa: E402
import generate_facade_interiors as gfi  # noqa: E402
import prepare_building_materials_v2 as prep  # noqa: E402
import prepare_regional_buildings_v1 as prb  # noqa: E402
import regional_buildings_v1 as rb  # noqa: E402

V4_ROLES = {'sill', 'balcony', 'rail', 'baluster', 'shutter'}
CURVED = {'dome': 'dome', 'onion': 'onion', 'cone': 'spire', 'conical': 'spire', 'spire': 'spire'}


def curved_kind(b, region):
    """(profile, rise_m or None, source) for a curved / radial roof, else None."""
    tags = b.get('tags') or {}
    shape = v4.low(tags, 'roof:shape')
    if shape in CURVED:
        rise = v4.num(tags.get('roof:height'))
        return CURVED[shape], rise, f'osm_roof_shape={shape}'
    lm = ((b.get('facade_detail') or {}).get('landmark_v1') or {}).get('kind')
    rv = (b.get('roof_detail') or {}).get('regional_v1') or {}
    poly = Polygon([p[:2] for p in b['footprint']]).buffer(0)
    if lm == 'religious' and (v4.low(tags, 'building') == 'mosque' or v4.low(tags, 'religion') == 'muslim'):
        rect = poly.minimum_rotated_rectangle; xs = list(rect.exterior.coords)[:4]
        sides = sorted(math.dist(xs[i], xs[i + 1]) for i in range(2))
        if 40 <= poly.area <= 900 and sides[1] <= 1.6 * sides[0] and poly.convex_hull.area <= 1.15 * poly.area:
            return 'dome', None, 'landmark_v4:compact_mosque_dome'
    radial = ((b.get('roof_detail') or {}).get('curved_v4') or {}).get('source') == 'landmark_v4:radial_pyramid'
    if lm in ('tower', 'minaret') and rv.get('decided') == 'pyramidal' and ((b.get('roof_detail') or {}).get('shape') != 'pyramidal' or radial):
        _, angle = rb.landmark_roof(b, lm, region)
        rmean = math.sqrt(poly.area / math.pi)
        return 'spire', round(math.tan(math.radians(angle or 35.0)) * rmean, 3), 'landmark_v4:radial_pyramid'
    return None


def apply_curved(b, kind, rise, source):
    roof = b['roof_detail']
    eaves = float(roof.get('eaves_height_m') or b['height_m'])
    ring = roof['wall_ring']
    out = v4.dome_roof([[p[0], p[1]] for p in ring], eaves, kind, rise)
    if out is None:
        return False
    verts, tris, rise = out
    roof['vertices'] = verts; roof['triangles'] = tris
    roof['shape'] = {'spire': 'pyramidal'}.get(kind, kind) if source == 'landmark_v4:radial_pyramid' else kind
    roof['curved_v4'] = dict(version=1, profile=kind, rise_m=rise, source=source, eaves_m=round(eaves, 3))
    fur = b.get('roof_furnishings')
    if fur:
        fur['modules'] = []
    t = (b.get('facade_detail') or {}).get('typology_v1')
    if t:
        t['modules'] = [m for m in t.get('modules') or [] if m.get('role') not in ('penthouse', 'crown')]
    return True


def landmark_fix(b):
    f = b['facade_detail']; kind = (f.get('landmark_v1') or {}).get('kind')
    if kind not in ('tower', 'minaret', 'religious'):
        return 0
    prb.landmark_openings(b, kind)
    if kind in ('tower', 'minaret'):  # one opening column per side: keep the longest edge of each of the 4 facing sectors
        ring = b['roof_detail']['wall_ring']
        poly = Polygon([q[:2] for q in ring]); rect = list(poly.minimum_rotated_rectangle.exterior.coords)
        axis = math.atan2(rect[1][1] - rect[0][1], rect[1][0] - rect[0][0])
        best = {}
        for i, e in enumerate(f['edges']):
            a, c = ring[i], ring[(i + 1) % len(ring)]
            ang = math.atan2(-(c[0] - a[0]), c[1] - a[1]) - axis   # outward normal (dy, -dx) for CCW rings
            sector = int(round(ang / (math.pi / 2))) % 4
            if e['length_m'] > best.get(sector, (-1, 0))[0]:
                best[sector] = (e['length_m'], i)
        keep = {i for _, i in best.values()}
        for i, e in enumerate(f['edges']):
            if i not in keep:
                e['openings'] = [o for o in e['openings'] if o['kind'] in ('door', 'garage_door')]
    prb._clear_floor_lines(f)
    n = v4.arch_landmark(b)
    gfi.enrich(dict(buildings=[b]))
    return 1


def prepare(scene_path, library, needed):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    region = lib2.region_for_scene(scene)[0]
    geoms = [LineString([p[:2] for p in r['points']]) for r in scene.get('roads') or [] if len(r.get('points') or []) >= 2
             and str((r.get('tags') or {}).get('highway', '')) not in ('path', 'steps', 'corridor')]
    tree = shapely.STRtree(geoms) if geoms else None
    stats = collections.Counter(); evidence = collections.Counter()
    for parent in scene.get('buildings') or []:
        if 'facade_detail' not in parent or 'roof_detail' not in parent:
            continue
        for b in [parent] + list((parent.get('massing_v1') or {}).get('parts') or []):
            f = b.get('facade_detail')
            if not f or 'roof_detail' not in b:
                continue
            if b is not parent:  # building:part volumes: own landmark tags first (e.g. a campanile part), else the parent's kind
                kind = rb.landmark(b.get('tags') or {}) if (b.get('tags') or {}).get('man_made') or (b.get('tags') or {}).get('tower:type') else None
                plm = (parent['facade_detail'].get('landmark_v1') or {})
                if kind or plm:
                    f['landmark_v1'] = dict(plm, kind=kind or plm.get('kind'), inherited_from=parent['id'])
                    if (f.get('typology_v1') or {}).get('typology') not in (None, 'landmark'):
                        f['typology_v1']['typology'] = 'landmark'; f['typology_v1']['glazing'] = None
            t = f.get('typology_v1')
            if t is not None:
                t['modules'] = [m for m in t.get('modules') or [] if m.get('role') not in V4_ROLES]
            if f.get('landmark_v1'):
                stats['landmark_openings'] += landmark_fix(b)
            ck = curved_kind(b, region)
            if ck and apply_curved(b, *ck):
                stats['curved_' + ck[0]] += 1
            old, why = v4.old_fabric(b, region)
            if old and t is not None and (f.get('material_v2') or {}).get('role') not in v4.MASONRY:
                # historic cores are rendered masonry / stone / brick: re-pick the wall from the regional masonry prior
                h = float(b.get('height_m') or 6); use = lib2.use_for(b.get('tags') or {}, h, Polygon([q[:2] for q in b['footprint']]).area)
                region2 = lib2.regional_context(region, use, h, b.get('tags') or {})
                prior = lib2._priors(library, region2, use)[0]['wall']
                roles = {r: w for r, w in prior.items() if r in ('stucco', 'stone', 'brick') and w > 0} or {'stucco': 1.0}
                role = typ.pick(b['id'], 'wall_role_v4', roles)
                new = prep.spec(library, lib2._surface(library, b['id'], 'wall', region2, use, role, None, 'buildings_v4', (b.get('tags') or {}).get('building:colour')))
                new['selected_by'] = 'buildings_v4_old_fabric'
                f['material_v2'] = new; stats['rewalled_masonry'] += 1; needed.add(new['asset'])
            if old and t is not None:
                faces = typ.street_edges(b, tree, geoms) if tree is not None else set()
                mods, st = v4.relayout(b, region, faces)
                prb._clear_floor_lines(f)
                gfi.enrich(dict(buildings=[b]))
                t['modules'] = (t.get('modules') or []) + mods
                f['old_fabric_v4'] = dict(version=1, evidence=why, region=region, **st)
                stats['old_fabric'] += 1; evidence[why] += 1
                for k, v in st.items():
                    stats[k] += v
            else:
                f.pop('old_fabric_v4', None)
            mv = f.get('material_v2')
            if mv:
                if mv.get('plaster_v4'):
                    mv['mul'] = mv['plaster_v4']['base_mul']
                    mv.pop('plaster_v4')
                p = v4.plaster_mul(library, b, region, 0.85 if old else 0.6)
                if p:
                    p['base_mul'] = list(mv.get('mul') or [1, 1, 1])
                    mv['mul'] = p['mul']; mv['plaster_v4'] = p; stats['plaster'] += 1
    st = v4.style_for(region)
    context = dict(RibbonShare=0.06 if region in v4.OLD_CORE_REGIONS else 0.22, ShutterShare=st['shutter'], IrregularShare=st['irregular'])
    scene['buildings_v4_facades'] = dict(version=1, region=region, stats=dict(stats), old_fabric_evidence=dict(evidence),
                                         styles=st, context=context,
                                         scope='Plausible regional facade conventions (window rhythm, shutters, balconies, arches, render '
                                               'colours) and curved landmark roofs from OSM tags/region; not surveyed facades.')
    tmp = Path(str(scene_path) + '.tmp')  # replace, never rewrite in place (scene files may be hard-linked into run snapshots)
    tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); os.replace(tmp, scene_path)
    return scene['buildings_v4_facades']


if __name__ == '__main__':
    library = lib2.load_library()
    needed = set(json.loads(prep.NEEDED.read_text())['assets']) if prep.NEEDED.exists() else set()
    before = set(needed)
    for p in sys.argv[1:]:
        r = prepare(p, library, needed)
        print(p, json.dumps({k: r[k] for k in ('region', 'stats', 'old_fabric_evidence')}), flush=True)
    if needed != before:  # same needed-assets list as steps 4/5 (UE import of any newly used CC0 scan)
        files = {a: {k: library['assets'][a]['files'][k]['path'] for k in ('color', 'normal', 'roughness') if k in library['assets'][a]['files']} for a in sorted(needed)}
        prep.NEEDED.write_text(json.dumps(dict(assets=sorted(needed), files=files,
                                               normal_gl=[a for a in needed if str(library['assets'][a].get('normal_convention', '')).lower().startswith(('gl', 'opengl'))]), indent=2) + '\n')
        print('needed assets', len(needed), 'new', sorted(needed - before))
