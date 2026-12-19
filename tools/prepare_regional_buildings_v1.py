"""MIT. V3 step 3b: regional roof forms, landmark typologies and urban-core evidence (regional buildings v1).

Run on derived scenes (data/scenes/*_classes_v3.json) BEFORE steps 4-7 (building materials, typology, massing, roof
imagery), which must be re-run afterwards. Parents and the hash-locked legacy generators are never modified: roofs are
rebuilt with the existing staged adapter tools/building_roof_forms.py (convex hips/pyramids/skillions, legacy gable/flat)
and facades/rooms/roof furniture are regenerated with the unchanged legacy generators for the buildings whose roof or
landmark height changes.

Per core building (tools/regional_buildings_v1.py):
  * roof form: OSM roof:shape (+aliases) > landmark rule > roof:material implies pitched > regional prior by use, height,
    footprint, urban density, climate aridity and (where the imagery resolves it) terracotta / membrane roof colour;
    regional roof angles (Nordic steep, Mediterranean low tile, Australian low metal...).
  * landmarks (man_made=tower / tower:type / building=church|mosque|temple|... / historic=*): inferred heights from the
    footprint (towers by slenderness, naves by size; mapped heights never change), masonry walls, belfry/slit or tall
    nave openings instead of a storey grid, no office glazing (typology 'landmark' in step 5).
  * flat roofs in parapet regions (Middle East, South/South-East Asia...): raised parapet modules.
  * urban core (building coverage >= 33 % within 100 m): no timber siding / corrugated walls (step 4 hint).
Writes roof_detail.regional_v1, facade_detail.landmark_v1 and scene key regional_buildings_v1. Deterministic per id.

    .venv/Scripts/python.exe tools/prepare_regional_buildings_v1.py data/scenes/newloc_siena_classes_v3.json ...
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
import building_roof_forms as brf  # noqa: E402
import generate_facade_interiors as gfi  # noqa: E402
import generate_facades as gf  # noqa: E402
import generate_roof_furnishings as grf  # noqa: E402
import regional_buildings_v1 as rb  # noqa: E402
import roof_imagery_v1 as ri  # noqa: E402

PITCHED = {'gabled', 'hipped', 'pyramidal', 'skillion'}
URBAN_RADIUS_M, URBAN_COVERAGE, URBAN_MIN_COUNT = 100.0, 0.33, 20
BELL = {'bell_tower', 'clock', 'campanile', 'belfry', 'church', 'minaret'}


def density(buildings):
    polys = [Polygon([p[:2] for p in b['footprint']]).buffer(0) for b in buildings]
    cents = np.array([[p.centroid.x, p.centroid.y] if not p.is_empty else [0, 0] for p in polys])
    areas = np.array([p.area for p in polys])
    tree = shapely.STRtree(shapely.points(cents)) if len(cents) else None
    out = []
    for c in cents:
        idx = tree.query(Point(c).buffer(URBAN_RADIUS_M)) if tree is not None else []
        out.append((float(areas[idx].sum() / (math.pi * URBAN_RADIUS_M ** 2)), len(idx)))
    return out


ROOF_V2 = os.environ.get('TT_ROOF_V2', '1') != '0'   # roof generator v2 (roof7); TT_ROOF_V2=0 = legacy adapter only


def rebuild(b, shape, angle):
    """Roof geometry: hipped / gabled via roof generator v2 (straight skeleton, the regional / mapped pitch without the
    legacy 0.32-0.45 x height cap, concave outlines hip), else the staged adapter; mapped tags restored; returns the shape."""
    real = copy.deepcopy(b.get('tags') or {})
    work = copy.deepcopy(b); t = dict(real); t.pop('roof:shape', None)
    if angle and 'roof:angle' not in real and 'roof:height' not in real:
        t['roof:angle'] = f'{float(angle):.1f}'
    work['tags'] = t; work.pop('roof_detail', None)
    if ROOF_V2 and shape in ('hipped', 'gabled') and not b.get('footprint_holes'):
        import building_roof_forms_v2 as v2
        try:
            rd = v2.regional_detail(dict(work, tags={k: v for k, v in real.items() if k != 'roof:shape'}), shape, angle)
        except (v2.rs.SkeletonError, ValueError, ZeroDivisionError, IndexError, np.linalg.LinAlgError):
            rd = None
        if rd is not None:
            b['roof_detail'] = rd; b['tags'] = real
            return rd['shape']
    out = None
    for s in ([shape, 'gabled', 'flat'] if shape in ('hipped', 'pyramidal', 'skillion') else [shape, 'flat']):
        try:
            cand = brf.detail(work, shape_override=s)
        except (ValueError, ZeroDivisionError, IndexError, AssertionError):
            continue
        if cand['roof_detail']['shape'] == s:
            out = cand; break
    if out is None:
        return None
    b['roof_detail'] = out['roof_detail']; b['facade_style'] = out.get('facade_style', b.get('facade_style'))
    b['tags'] = real
    return out['roof_detail']['shape']


def _fit(edge, x0, x1, z0, z1, kind):
    L = edge['length_m']; top = min(edge['top_a_m'], edge['top_b_m'])
    x0, x1 = max(0.45, x0), min(L - 0.45, x1); z1 = min(z1, top - 0.25)
    if x1 - x0 < 0.3 or z1 - z0 < 0.5 or z0 < 0:
        return None
    return {'x0': round(x0, 4), 'x1': round(x1, 4), 'z0': round(z0, 4), 'z1': round(z1, 4), 'kind': kind}


def landmark_openings(b, kind):
    """Belfry/slit (towers) or tall nave windows (places of worship) instead of a storey grid of windows."""
    f = b['facade_detail']; tags = b.get('tags') or {}
    eaves = float(b['roof_detail'].get('eaves_height_m') or b['height_m'])
    ttype = str(tags.get('tower:type', '')).lower()
    if kind in ('tower', 'minaret'):
        f['floors'] = max(1, int(eaves // 6.5)); f['floor_height_m'] = eaves / f['floors']
        belfry = kind == 'minaret' or ttype in BELL
        for i, e in enumerate(f['edges']):
            L = e['length_m']; door = [o for o in e['openings'] if o['kind'] in ('door', 'garage_door') and o['z0'] < 0.5]
            new = []
            if door:
                d = door[0]; c = (d['x0'] + d['x1']) / 2
                o = _fit(e, c - 0.7, c + 0.7, 0.0, min(3.0, eaves - 1), 'door')
                new += [o] if o else []
            if L >= 1.0:
                c = L / 2
                top_open = eaves - 0.9
                if belfry and eaves >= 10:
                    hb = min(4.0, 0.14 * eaves); w = min(1.8, 0.38 * L)
                    o = _fit(e, c - w / 2, c + w / 2, top_open - hb, top_open, 'window')
                    new += [o] if o else []
                    limit = top_open - hb - 2.0
                else:
                    limit = top_open - 1.0
                z = 4.5 + (i % 2) * 2.0
                while z + 1.1 < limit:
                    o = _fit(e, c - 0.18 + (0.6 if (int(z) // 7) % 2 else -0.6) * (L > 4), c + 0.18 + (0.6 if (int(z) // 7) % 2 else -0.6) * (L > 4),
                             z, z + 1.1, 'window')
                    new += [o] if o else []
                    z += 7.0
            e['openings'] = sorted(new, key=lambda o: (o['z0'], o['x0']))
    elif kind == 'religious':
        f['floors'] = 1; f['floor_height_m'] = eaves
        for i, e in enumerate(f['edges']):
            L = e['length_m']; new = []
            if i == f.get('entry_edge'):
                c = L / 2
                o = _fit(e, c - 0.9, c + 0.9, 0.0, min(3.6, eaves - 0.8), 'door')
                new += [o] if o else []
            n = max(1, int(L // 5.5)) if L >= 3.0 else 0
            if n >= 1 and eaves >= 4:
                z0 = min(2.4, 0.3 * eaves); z1 = min(eaves - 0.9, z0 + max(1.8, 0.45 * eaves))
                sp = L / n
                for j in range(n):
                    c = (j + 0.5) * sp
                    if new and new[0]['kind'] == 'door' and abs(c - L / 2) < 1.6:
                        continue
                    o = _fit(e, c - 0.45, c + 0.45, z0, z1, 'window')
                    new += [o] if o else []
            e['openings'] = sorted(new, key=lambda o: (o['z0'], o['x0']))


def _clear_floor_lines(f):
    """Room compartments start 2.5 cm above a floor line: keep opening sills off the floor lines (native room-bounds check)."""
    fh = float(f['floor_height_m'])
    for e in f['edges']:
        for o in e['openings']:
            r = o['z0'] % fh
            if o['kind'] in ('window', 'curtain') and (r < 0.08 or fh - r < 0.02):
                shift = 0.1 + (0.0 if r < 0.08 else fh - r)
                o['z0'] = round(o['z0'] + shift, 4); o['z1'] = round(o['z1'] + shift, 4)


def set_parapet(b, height):
    rf = b.get('roof_furnishings') or {}
    mods = rf.get('modules') or []
    par = [m for m in mods if m['kind'] == 'RoofParapet']
    if not par:
        return 0
    z = par[0]['position_m'][2]
    for m in mods:
        if m['kind'] == 'RoofParapet':
            m['scale'][2] = height
        elif m['kind'] == 'RoofCoping':
            m['position_m'][2] = round(z + height, 4)
    return len(par)


def prepare(scene_path, library):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    region, country, region_source = lib2.region_for_scene(scene)
    key = (scene.get('ground_materials') or {}).get('surface_classes_v3') or {}
    koppen = str((key.get('biome_detail') or {}).get('koppen') or '')
    arid = koppen.startswith('B')
    t = scene['terrain']
    imagery = None
    try:
        imagery = ri.Imagery(ROOT / t['imagery_file'], t['imagery_extent_m'])
    except Exception as error:  # imagery is optional evidence
        print('  imagery unavailable:', error)
    geoms = [LineString([p[:2] for p in r['points']]) for r in scene.get('roads') or [] if len(r.get('points') or []) >= 2]
    roads_tree = shapely.STRtree(geoms) if geoms else None
    buildings = [b for b in scene.get('buildings') or [] if 'roof_detail' in b and 'facade_detail' in b]
    dens = density(buildings)
    before = collections.Counter(b['roof_detail'].get('shape') for b in buildings)
    stats = collections.Counter(); landmarks = collections.Counter(); sources = collections.Counter()
    import buildings_v5  # relation pieces (buildings v5 step 3a) share the representative piece's height and roof decision
    reps = buildings_v5.relation_reps(buildings)
    for b, (cov, n) in zip(buildings, dens):
        tags = b.get('tags') or {}
        poly = Polygon([p[:2] for p in b['footprint']]).buffer(0)
        kind = rb.landmark(tags)
        h0 = float(b['height_m'])
        rep = reps.get(b['id'], b)
        rep = rep if rep is b else dict(rep, height_source=b.get('height_source'), height_m=h0)
        if kind:
            h, hsrc = rb.landmark_height(rep, kind, region) if b.get('height_source') in ('inferred', 'inferred_landmark_v1', None) else (None, None)
            if h and abs(h - h0) > 0.3:
                b.setdefault('height_inference_regional_v1', dict(original_height_m=h0, original_source=b.get('height_source')))
                b['height_m'] = h; b['height_source'] = 'inferred_landmark_v1'; stats['landmark_heights'] += 1
        use = lib2.use_for(tags, float(b['height_m']), poly.area)
        urban = cov >= URBAN_COVERAGE and n >= URBAN_MIN_COUNT
        sample = None
        if imagery is not None and not kind:
            s = ri.sample(imagery, rep['footprint'])
            if s and s.get('reliable') and (not s.get('coarse') or s.get('pixels', 0) >= 4):
                sample = s
        dec = rb.roof_form(dict(rep, height_m=b['height_m']) if rep is not b else b, region, dict(use=use, urban_core=urban, arid=arid, imagery=sample, landmark=kind))
        roof = b['roof_detail']; prev = roof.get('regional_v1') or {}
        cur_shape = roof.get('shape')
        want = dec['shape']; angle = dec.get('angle_deg')
        height_changed = abs(float(b['height_m']) - h0) > 1e-6
        retune = want in PITCHED and cur_shape == want and roof.get('source') in ('inferred', 'inferred_form_prior') and prev.get('angle_deg') != angle
        # roof generator v2: legacy hips / gables (pitch capped at 0.32-0.45 x height) are rebuilt once; 3c-owned roofs
        # (inferred storeys, nDSM-measured) are rebuilt by step 3c itself
        retune = retune or (ROOF_V2 and want in ('hipped', 'gabled') and cur_shape == want and roof.get('generator') != 'building_roof_forms_v2'
                            and b.get('height_source') not in ('inferred_buildings_v4', 'measured_ndsm_v1') and not prev.get('v2_unsupported'))
        rebuilt = False
        if b.get('footprint_holes'):
            stats['courtyard_kept'] += 1
        elif want != cur_shape or height_changed or retune or (kind and not prev):
            got = rebuild(b, want, angle)
            if got:
                rebuilt = True; stats['rebuilt'] += 1
                if dec['source'] == 'osm_roof_shape':
                    b['roof_detail']['source'] = 'osm_roof_shape'
                if got != want:
                    stats[f'fallback_{want}_to_{got}'] += 1
                b['facade_detail'] = gf.detail(b, roads_tree)
                if got in PITCHED and not tags.get('roof:material'):
                    b['facade_detail']['roof_material'] = 'shingle'
                if kind in ('tower', 'minaret', 'religious'):
                    landmark_openings(b, kind); _clear_floor_lines(b['facade_detail'])
                gfi.enrich(dict(buildings=[b]))
                b['roof_furnishings'] = grf.detail(b)
                roof = b['roof_detail']
        final = roof.get('shape')
        # dense cores: no timber/corrugated walls except on industrial stock and explicitly mapped sheds/garages
        # (tiny untagged footprints in a dense core are kiosks / narrow shops, not garden sheds)
        tagged_shed = str(tags.get('building', '')).lower() in lib2._USE_TAGS['outbuilding']
        excl = ['wood_siding', 'metal_corrugated'] if urban and use != 'industrial' and not tagged_shed and not kind else []
        ph = None
        if final == 'flat' and use not in ('industrial', 'outbuilding') and str(tags.get('building', '')).lower() not in rb.CANOPY:
            ph = rb.parapet_height(b, region, use, True)
            if kind in ('tower', 'minaret') or (kind == 'religious' and dec['source'].startswith('landmark')):
                ph = max(ph or 0.0, 1.1)
            if ph:
                stats['parapets'] += bool(set_parapet(b, ph))
        roof['regional_v1'] = dict(version=1, region=region, shape=final, decided=want, angle_deg=angle if final in PITCHED else None,
                                   source=dec['source'], evidence=dec.get('evidence') or [], pitched_probability=dec.get('p'),
                                   urban_core=urban, coverage_100m=round(cov, 3), exclude_wall_roles=excl, roof_role_hint=dec.get('role_hint'),
                                   parapet_m=ph, rebuilt=rebuilt or bool(prev.get('rebuilt')),
                                   imagery_rgb=[round(v, 4) for v in sample['rgb']] if sample else None)
        if ROOF_V2 and final in ('hipped', 'gabled') and roof.get('generator') != 'building_roof_forms_v2'                 and (rebuilt or prev.get('v2_unsupported')) and b.get('height_source') not in ('inferred_buildings_v4', 'measured_ndsm_v1'):
            roof['regional_v1']['v2_unsupported'] = True   # skeleton refused this outline: legacy roof, not retried every run
        sources[dec['source']] += 1
        if kind:
            landmarks[kind] += 1
            prior = lib2._priors(library, region, use)[0]['wall']
            hint = 'clay_tile' if final in PITCHED and region in ('mediterranean_europe', 'latin_america') else None
            b['facade_detail']['landmark_v1'] = dict(version=1, kind=kind, wall_weights=rb.wall_weights(kind, prior), roof_role_hint=hint,
                                                     height_source=b.get('height_source'),
                                                     source='OSM man_made/tower:type/building/historic/amenity tags; masonry appearance prior')
        else:
            b['facade_detail'].pop('landmark_v1', None)
        stats['urban_core'] += urban
    after = collections.Counter(b['roof_detail'].get('shape') for b in buildings)
    scene['regional_buildings_v1'] = dict(version=1, region=region, country=country, region_source=region_source, koppen=koppen or None,
                                          shapes_before=dict(before), shapes_after=dict(after), decision_sources=dict(sources),
                                          landmarks=dict(landmarks), stats=dict(stats),
                                          scope='Regional roof forms/angles, landmark masonry typologies, parapets and urban-core material hints; '
                                                'plausible priors from OSM tags, region, footprint, density, climate and imagery, not surveyed.')
    tmp = Path(str(scene_path) + '.tmp')  # replace, never rewrite in place (scene files may be hard-linked into run snapshots)
    tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); os.replace(tmp, scene_path)
    return scene['regional_buildings_v1']


if __name__ == '__main__':
    library = lib2.load_library()
    for p in sys.argv[1:]:
        r = prepare(p, library)
        print(p, json.dumps({k: r[k] for k in ('region', 'country', 'shapes_before', 'shapes_after', 'landmarks', 'stats')}), flush=True)
