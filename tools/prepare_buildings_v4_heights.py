"""MIT. V3 step 3c (buildings v4): regional storey / height inference for unmapped core buildings.

Untagged OSM buildings were all 6.2 m (2 storeys x 3.1 m) everywhere. This step infers a storey count per building from
  * the architectural region (building_library_v2.region_for_scene: Natural Earth country + elevation) -> typical storeys
    of ordinary stock in rural / urban / dense-core settings and a regional storey height (tools/buildings_v4.STOREYS),
  * the setting: building coverage within 100 m (continuous rural -> urban -> core), shared walls (attached fabric),
  * the building type (OSM building=*) and footprint (small detached houses, large urban blocks, sheds, halls),
  * the scene's own OSM evidence: mapped building:levels / height of ordinary buildings in the core AND the context ring
    (distance-weighted neighbour median within 350 m, shrunk toward the regional prior by support count; scene-wide median
    when no neighbour is mapped).
Mapped heights/levels, landmark heights (step 3b) and buildings with OSM building:part massing are never changed.
Measured heights (nDSM v1): when the scene has elevation_ndsm_v1 (location_elevation_v1 with a DSM provider: DSM - DTM on the
terrain grid), tools/buildings_ndsm_v1.NdsmEvidence measures each unmapped building inside its eroded footprint (vegetation
masked by an imagery excess-green index and nDSM crown texture; ground / temporal mismatch, tiny footprints and canopy are
rejected). Reliable roofs (status ok) set eaves, ridge, roof form (flat / gabled / hipped / skillion), roof height and the
storey count (eaves / regional storey height); two-tier roofs keep the outline as the lower podium and record the upper
tier for step 6 (building:part-like volume, massing source 'nDSM'). Complex roofs no single model explains
(height_only) set eaves ~ p10 / ridge ~ p90 with the regional roof form. Measured buildings also feed the storey model as
neighbour evidence, so the regional fallback (unreliable / unmeasured buildings) is shrunk toward the measured local stock.
Provenance: height_source 'measured_ndsm_v1', height_inference_v4.ndsm (provider, vintage, sample, fits). Without an
nDSM the scenes' Meta/WRI CHMv2 masks buildings (0 m) and a 30 m DSM resolves no buildings (dsm_evidence records it).

Changed buildings get their roof rebuilt with the same form/angle (building_roof_forms via step 3b's rebuild), facades /
rooms / roof furniture regenerated with the legacy generators at the inferred storey count, landmark openings and parapets
re-applied. Run AFTER step 3b and BEFORE steps 4-7 (re-run 4, 5, 6, 6b, 7 afterwards). Deterministic per building id;
idempotent (re-runs recompute from the original height kept in height_inference_v4).

    .venv/Scripts/python.exe tools/prepare_buildings_v4_heights.py data/scenes/newloc_siena_classes_v3.json ...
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
from shapely.geometry import LineString, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import building_library_v2 as lib2  # noqa: E402
import building_roof_forms_v2 as v2  # noqa: E402
import buildings_ndsm_v1 as ndsm  # noqa: E402
import buildings_v4 as v4  # noqa: E402
import generate_facade_interiors as gfi  # noqa: E402
import generate_facades as gf  # noqa: E402
import generate_roof_furnishings as grf  # noqa: E402
import prepare_regional_buildings_v1 as prb  # noqa: E402
import regional_buildings_v1 as rb  # noqa: E402

PITCHED = {'gabled', 'hipped', 'pyramidal', 'skillion'}
CANDIDATES = ('inferred', 'inferred_buildings_v4', 'measured_ndsm_v1', 'inferred_landmark_v1')
LANDMARK_TOWERS = ('tower', 'minaret')
ROOF7_MAX_MAD_M = 0.85     # skeleton / directional-gable fit residual (as buildings_ndsm_v1.MAX_IRREGULAR_MAD_M)
ROOF7_GROUP_COURTYARD_MAD_M = 1.4


def context_records(scene):
    """Mapped ordinary buildings of the context ring (features file, sha256-checked) as neighbour evidence."""
    feat = (scene.get('surroundings') or {}).get('features') or {}
    path = ROOT / feat['file'] if feat.get('file') else None
    if not path or not path.exists():
        return [], None
    import hashlib
    raw = path.read_bytes()
    if feat.get('sha256') and hashlib.sha256(raw).hexdigest() != feat['sha256']:
        return [], 'context features sha256 mismatch: ignored'
    out = []
    for b in json.loads(raw).get('buildings') or []:
        if b.get('height_source') not in ('osm_height', 'osm_levels') or b.get('is_part') or float(b.get('min_height_m') or 0) > 0.5:
            continue
        h = float(b.get('height_m') or 0)
        if not 2.5 <= h <= 60:
            continue
        ring = (b.get('wall_rings') or [[]])[0]
        if len(ring) < 3:
            continue
        xy = np.mean(np.array([p[:2] for p in ring], float), axis=0)
        out.append(dict(xy=xy.tolist(), storeys=max(1.0, h / 3.3)))
    return out, None


def context_heights(scene, model):
    """Same storey model for the inferred (6.2 m) context-ring buildings: a sha256-bound sidecar of per-id wall-top deltas
    (data/context_features/heights_v4_<sha>.json, scene key context_heights_v4) that TruthContextFeatures.cpp applies to
    the merged ring mesh (walls, roofs). The hash-locked features file itself is never rewritten."""
    import hashlib
    feat = (scene.get('surroundings') or {}).get('features') or {}
    path = ROOT / feat['file'] if feat.get('file') else None
    if not path or not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != feat.get('sha256'):
        return None
    data = json.loads(raw)
    rows = []
    for b in data.get('buildings') or []:
        ring = (b.get('wall_rings') or [[]])[0]
        if len(ring) < 3:
            continue
        rows.append(dict(id=b['id'], footprint=[[p[0], p[1]] for p in ring], tags={}, src=b.get('height_source'), part=b.get('is_part') or float(b.get('min_height_m') or 0) > 0.05,
                         h=float(b.get('height_m') or 0)))
    cov = prb.density(rows)
    touch = touching_counts(rows)
    deltas = {}; hist = collections.Counter()
    for r, (c, n), t in zip(rows, cov, touch):
        if r['src'] != 'inferred' or r['part']:
            continue
        res = model.infer(r, c, n, t)
        if res is None:
            continue
        h = res['storeys'] * res['storey_m'] + res['ground_extra_m']
        d = round(h - r['h'], 2)
        if abs(d) >= 0.3:
            deltas[r['id']] = d; hist[res['storeys']] += 1
    body = json.dumps(dict(version=1, features_sha256=feat['sha256'], generator='tools/prepare_buildings_v4_heights.py',
                           units='metres added to wall tops, roof and underside vertices of inferred context buildings',
                           deltas=deltas), separators=(',', ':'), sort_keys=True).encode('utf-8')
    sha = hashlib.sha256(body).hexdigest()
    out = ROOT / 'data/context_features' / f'heights_v4_{sha[:20]}.json'
    out.write_bytes(body)
    return dict(version=1, file=out.relative_to(ROOT).as_posix(), sha256=sha, features_sha256=feat['sha256'], buildings=len(deltas),
                storeys=dict(sorted(hist.items())))


def touching_counts(buildings):
    polys = [Polygon([p[:2] for p in b['footprint']]).buffer(0) for b in buildings]
    tree = shapely.STRtree(polys)
    out = []
    for i, p in enumerate(polys):
        idx = tree.query(p.buffer(0.6), predicate='intersects')
        out.append(int(sum(1 for j in idx if j != i)))
    return out


def force_storeys(b, storeys, roads_tree):
    """Legacy facade generator at an explicit storey count (its building_height_prior_v1 hook), then restore provenance."""
    src, prior = b.get('height_source'), b.get('height_inference')
    b['height_source'] = 'inferred_building_diversity_v1'
    b['height_inference'] = dict(generator='building_height_prior_v1', prior_storeys=int(storeys), prior_storey_height_m=float(b['height_m']) / int(storeys))
    try:
        return gf.detail(b, roads_tree)
    finally:
        b['height_source'] = src
        if prior is None:
            b.pop('height_inference', None)
        else:
            b['height_inference'] = prior


def residential_style(b):
    tags = b.get('tags') or {}
    kind = v4.low(tags, 'building')
    if any(k in tags for k in ('shop', 'amenity', 'office', 'tourism')) or kind in lib2._USE_TAGS['commercial'] | lib2._USE_TAGS['industrial']:
        return False
    return kind in v4.RESIDENTIAL


MEASURED = 'measured_ndsm_v1'
STEP_SHAPES = {'flat': 'flat', 'gabled': 'gabled', 'hipped': 'gabled', 'skillion': 'gabled'}   # step-6 part roofs (legacy generator)


def measured_rebuild(b, shape, eaves, ridge):
    """Roof geometry for measured eaves / ridge: the staged adapter with total-height semantics (height = ridge, mapped-like
    roof:height = ridge - eaves on a working copy; the building's own tags are never changed)."""
    tags = b.get('tags') or {}
    work = copy.deepcopy(b)
    t = dict(tags); t.pop('roof:shape', None)
    if shape in PITCHED and 'roof:height' not in tags:
        t['roof:height'] = f'{max(0.6, ridge - eaves):.2f}'
        if 'roof:angle' not in tags:
            t.pop('roof:angle', None)
    work['tags'] = t; work['height_m'] = round(ridge if shape in PITCHED else eaves, 2); work['height_source'] = 'osm_height'
    got = prb.rebuild(work, shape, None)
    if not got:
        return None
    b['roof_detail'] = work['roof_detail']; b['facade_style'] = work.get('facade_style', b.get('facade_style'))
    b['roof_detail']['height_semantics'] = 'measured_total_including_roof'
    b['height_m'] = work['height_m']
    return got


def v2_rebuild(b, rd):
    """Install a roof generator v2 record (measured total-height semantics); height_m = the rendered top."""
    rd['height_semantics'] = 'measured_total_including_roof'
    b['roof_detail'] = rd
    b['height_m'] = round(float(rd.get('total_envelope_height_m') or max(v[2] for v in rd['vertices'])), 2)
    return rd['shape']


def roof7_decision(b, m, xy, v):
    """Roof generator v2 (roof7) on the nDSM sample: skeleton hip / gable / truncated hip or directional gable fit.
    Returns (decision record, roof_detail or None, shape, eaves, ridge)."""
    d = v2.fit(b['footprint'], xy, v, m.get('ridge_bearing_deg'), prefer=m.get('shape'))
    if not d:
        return None, None, None, None, None
    rec = {k: d.get(k) for k in ('status', 'model', 'form', 'eaves_m', 'ridge_m', 'ridge_p97_m', 'pitch_deg', 'mad_m', 't_deck_m', 't_max_m',
                                 'inliers', 'samples', 'tried')}
    rec['version'] = 1
    plane = ((m.get('fits') or {}).get('plane') or {}).get('mad_m') or 99.0
    if d['status'] == 'flat':
        rec['use'] = 'flat'
        return rec, None, 'flat', float(d['eaves_m']), float(d['eaves_m'])
    if d['status'] != 'ok' or d['mad_m'] > ROOF7_MAX_MAD_M or (m['status'] == 'height_only' and d['mad_m'] >= 0.8 * plane):
        rec['use'] = 'rejected'
        return rec, None, None, None, None
    try:
        rd = v2.detail(b, d['form'], d['eaves_m'], d['slope'], d['weights'], d['t_deck_m'], source='measured_ndsm_v1+roof7',
                       planar=d.get('planar'), extra=dict(fit_model=d['model'], fit_mad_m=d['mad_m']))
    except (v2.rs.SkeletonError, ValueError, ZeroDivisionError, IndexError, np.linalg.LinAlgError) as error:
        rec['use'] = 'build_failed: ' + str(error)[:80]
        return rec, None, None, None, None
    rec['use'] = 'roof7'
    return rec, rd, rd['shape'], float(d['eaves_m']), float(rd['total_envelope_height_m'])


def landmark_top(ev, footprint):
    """Top of a tower / minaret from the nDSM: p98 of the cells inside the outline (0.3 m in; thin tops are sampled by
    few cells, so the eroded / vegetation-masked roof sample used for ordinary buildings is not required)."""
    import shapely
    poly = Polygon([p[:2] for p in footprint]).buffer(0)
    win = ev._window(poly)
    if win is None or poly.area < 4:
        return None
    (r0, r1, c0, c1), gx, gy = win
    core = poly.buffer(-0.3)
    inside = shapely.contains_xy(core if not core.is_empty else poly, gx, gy)
    z = ev.z[r0:r1, c0:c1][inside]
    if inside.sum() < 4 or np.isfinite(z).mean() < 0.7:
        return None
    z = z[np.isfinite(z)]
    if (z < ndsm.GROUND_M).mean() > 0.5:
        return None
    top = float(np.percentile(z, 98))
    return dict(top_m=round(top, 2), cells=int(inside.sum())) if top >= 4.0 else None


def group_roofs(buildings, meas, samples):
    """Multi-piece relation buildings (buildings v5 step 3a: courtyard blocks cut into wings) with measured pieces: ONE
    skeleton roof over the whole relation outline (courtyards = holes: a ring of pitched roofs), fitted to the nDSM of all
    pieces, clipped to each piece; cut edges carry the roof profile. Returns {piece id: (record, roof_detail, eaves)}."""
    from shapely.ops import unary_union
    groups = collections.defaultdict(list)
    for b in buildings:
        r = b.get('relation_v5')
        if r and int(r.get('pieces') or 1) > 1:
            groups[r['relation_id']].append(b)
    out = {}
    for rid, pcs in sorted(groups.items()):
        if any(p.get('height_source') not in CANDIDATES for p in pcs):
            continue
        if any((p.get('massing_v1') or {}).get('parts') and not str(p['massing_v1'].get('source', '')).startswith('nDSM') for p in pcs):
            continue
        polys = [Polygon([q[:2] for q in p['footprint']]).buffer(0) for p in pcs]
        U = unary_union(polys)
        if U.geom_type != 'Polygon':
            continue
        U = U.simplify(0.01)
        xs, vs = [], []
        for p in pcs:
            m = meas.get(p['id'])
            if m and m['status'] in ('ok', 'height_only') and not m.get('step') and p['id'] in samples:
                xs.append(samples[p['id']][0]); vs.append(samples[p['id']][1])
        if not xs or sum(len(v) for v in vs) < 30:
            continue
        outer = list(U.exterior.coords)[:-1]; holes = [list(i.coords)[:-1] for i in U.interiors]
        xy = np.concatenate(xs); v = np.concatenate(vs)
        d = v2.fit(outer, xy, v, holes=holes)
        rec = dict(version=1, relation_id=rid, pieces=len(pcs), courtyards=len(holes),
                   **{k: (d or {}).get(k) for k in ('status', 'model', 'form', 'eaves_m', 'ridge_m', 'pitch_deg', 'mad_m', 't_deck_m', 'samples', 'tried')})
        # a courtyard ring is a strong structural prior: wings of one block differ by a storey or two, so a single ring
        # roof is accepted up to a looser residual than a single volume (still far better than per-piece gables there)
        limit = ROOF7_GROUP_COURTYARD_MAD_M if holes else ROOF7_MAX_MAD_M
        if not d or d['status'] != 'ok' or d['mad_m'] > limit:
            for p in pcs:
                out[p['id']] = (dict(rec, use='rejected'), None, None)
            continue
        try:
            g = v2.build(outer, d['form'], d['eaves_m'], d['slope'], d['weights'], holes, d['t_deck_m'])
            pieces = []
            for p, poly in zip(pcs, polys):
                V, T = v2.clip_to_piece(g['vertices'], g['triangles'], poly, d['eaves_m'])
                area = sum(abs(v2.rs._area([V[T[i]][:2], V[T[i + 1]][:2], V[T[i + 2]][:2]])) for i in range(0, len(T), 3))
                if not T or abs(area - poly.area) > 0.01 * poly.area + 0.05:
                    raise v2.rs.SkeletonError('clipped roof does not cover piece')
                wall = v2.piece_wall_ring(p['footprint'], V, T, d['eaves_m'], U.boundary)
                if len(wall) < len(p['footprint']):
                    raise v2.rs.SkeletonError('piece wall ring lost vertices')
                rd = dict(shape='gabled' if d['form'] == 'gabled' else 'hipped', source='measured_ndsm_v1+roof7_relation_group', generator=v2.VERSION,
                          eaves_height_m=round(d['eaves_m'], 3), roof_height_m=round(g['top'] - d['eaves_m'], 3),
                          total_envelope_height_m=round(g['top'], 3), pitch_deg=d['pitch_deg'],
                          vertices=[[round(q[0], 4), round(q[1], 4), round(q[2], 4)] for q in V], triangles=T,
                          wall_ring=[[round(q[0], 4), round(q[1], 4), round(q[2], 4)] for q in wall],
                          form_v2=dict(form='relation_group_' + d['model'], relation_id=rid, courtyards=len(holes), skeleton=v2.rs.VERSION,
                                       fit_mad_m=d['mad_m']),
                          limits='One straight-skeleton roof over the relation outline (courtyards as holes) clipped to this piece.')
                pieces.append((p, rd))
        except (v2.rs.SkeletonError, ValueError, ZeroDivisionError, IndexError, np.linalg.LinAlgError) as error:
            for p in pcs:
                out[p['id']] = (dict(rec, use='build_failed: ' + str(error)[:80]), None, None)
            continue
        for p, rd in pieces:
            out[p['id']] = (dict(rec, use='roof7_group'), rd, float(d['eaves_m']))
    return out


MAPPED = ('osm_levels', 'osm_height')


def mapped_roof_candidate(b):
    """Mapped heights / levels without a mapped roof:shape and without OSM building:part massing: the nDSM may still give
    the roof FORM (the mapped height / levels never change)."""
    tags = b.get('tags') or {}
    return b.get('height_source') in MAPPED and not tags.get('roof:shape') and not (b.get('massing_v1') or {}).get('parts') \
        and 'roof_detail' in b and 'facade_detail' in b and not b.get('footprint_holes')


def mapped_roof(b, m, sample, roads_tree):
    """Roof form of a mapped-height building from the nDSM (roof generator v2 fit). Eaves follow the mapped semantics:
    osm_levels = wall height (roof on top, as the legacy generators), osm_height = total height (ridge = mapped height).
    Courtyard / U blocks mapped with levels were flat plateaus where the survey shows a ring of pitched roofs."""
    roof = b['roof_detail']; prev = b.get('roof_form_ndsm_v1') or {}
    if m['status'] not in ('ok', 'height_only') or m.get('step') or sample is None:
        return 'unmeasured'
    if m['status'] == 'ok' and m.get('shape') not in ('gabled', 'hipped'):
        return 'not_pitched'
    built = [roof.get('shape'), round(float(roof.get('eaves_height_m') or 0), 2), roof.get('generator')]
    if prev.get('built') == built and prev.get('height_m') == b['height_m']:
        return 'unchanged_rerun'
    d = v2.fit(b['footprint'], *sample, m.get('ridge_bearing_deg'), prefer=m.get('shape'))
    plane = ((m.get('fits') or {}).get('plane') or {}).get('mad_m') or 99.0
    if not d or d['status'] != 'ok':
        return 'rejected'
    # the mapped height stays, only the FORM is taken from the survey: a pitched model that explains the roof clearly better
    # than a plane is accepted even when wings differ in height (blocks mapped as one outline), with the pitch bounded
    form_only = d['mad_m'] <= 2.5 and d['mad_m'] < 0.7 * plane
    if not (form_only or (d['mad_m'] <= ROOF7_MAX_MAD_M and (m['status'] == 'ok' or d['mad_m'] < 0.8 * plane))):
        return 'rejected'
    H = float(b['height_m']); top_t = d['t_deck_m'] or d['t_max_m']
    slope = min(float(d['slope']), math.tan(math.radians(50)))
    if b.get('height_source') == 'osm_height':
        rise = min(slope * top_t, max(0.0, H - 2.5)); eaves = H - rise
    else:
        rise = min(slope * top_t, max(1.0, 0.9 * H)); eaves = H
    if rise < 0.6 or top_t <= 1e-6:
        return 'rejected'
    try:
        rd = v2.detail(b, d['form'], eaves, rise / top_t, d['weights'], d['t_deck_m'], source='mapped_height+ndsm_roof_form',
                       planar=d.get('planar'), extra=dict(fit_model=d['model'], fit_mad_m=d['mad_m'], measured_eaves_m=d['eaves_m'],
                                                          measured_ridge_m=d['ridge_m']))
    except (v2.rs.SkeletonError, ValueError, ZeroDivisionError, IndexError, np.linalg.LinAlgError):
        return 'build_failed'
    rd['height_semantics'] = 'mapped_total_including_roof' if b.get('height_source') == 'osm_height' else 'wall_height_plus_roof'
    rv = roof.get('regional_v1'); lm = (b.get('facade_detail') or {}).get('landmark_v1')
    b['roof_detail'] = rd
    if rv is not None:
        rd['regional_v1'] = rv
    b['facade_detail'] = gf.detail(b, roads_tree)
    if lm:
        b['facade_detail']['landmark_v1'] = lm
        if lm.get('kind') in ('tower', 'minaret', 'religious'):
            prb.landmark_openings(b, lm['kind']); prb._clear_floor_lines(b['facade_detail'])
    if not (b.get('tags') or {}).get('roof:material'):
        b['facade_detail']['roof_material'] = 'shingle'
    gfi.enrich(dict(buildings=[b]))
    b['roof_furnishings'] = grf.detail(b)
    b['roof_form_ndsm_v1'] = dict(version=1, model=d['model'], mad_m=d['mad_m'], pitch_deg=round(float(np.degrees(np.arctan(rise / top_t))), 1),
                                  measured_eaves_m=d['eaves_m'], measured_ridge_m=d['ridge_m'], height_m=b['height_m'],
                                  built=[rd['shape'], round(float(rd['eaves_height_m']), 2), rd['generator']],
                                  scope='Roof form / pitch from the nDSM (roof generator v2); mapped height / levels unchanged.')
    return 'roof7'


def holdout(model, rows):
    """Leave-one-out check of the regional fallback on measured buildings: predicted wall height (storeys x storey height)
    vs measured eaves, with and without the measured neighbours as evidence."""
    out = {}
    for name, m in model.items():
        err = []
        for b, cov, n, nt, meas in rows:
            res = m.infer(b, cov, n, nt, exclude_self=True)
            if res is None:
                continue
            err.append(res['storeys'] * res['storey_m'] + res['ground_extra_m'] - meas['eaves_m'])
        e = np.array(err) if err else np.zeros(1)
        out[name] = dict(buildings=len(err), wall_err_p50_abs_m=round(float(np.median(np.abs(e))), 2), wall_err_p90_abs_m=round(float(np.quantile(np.abs(e), 0.9)), 2),
                         wall_err_mean_m=round(float(e.mean()), 2))
    return out


def prepare(scene_path):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    import scene_io_v1
    read_hashes = scene_io_v1.key_hashes(scene)   # key-scoped write: only this step's keys, inputs must be unchanged
    region, country, _ = lib2.region_for_scene(scene)
    buildings = [b for b in scene.get('buildings') or [] if 'roof_detail' in b and 'facade_detail' in b]
    # neighbour evidence: mapped ordinary core buildings + mapped context ring buildings
    recs = []
    for b in scene.get('buildings') or []:
        if b.get('height_source') in ('osm_height', 'osm_levels') and v4._ordinary(b.get('tags')):
            s = v4.mapped_storeys(b.get('tags'), None if 'building:levels' in (b.get('tags') or {}) else float(b['height_m']))
            if s is not None and s <= 20:
                c = Polygon([p[:2] for p in b['footprint']]).centroid
                recs.append(dict(xy=[c.x, c.y], storeys=s))
    ctx, ctx_note = context_records(scene)
    dens = prb.density(buildings)
    touch = touching_counts(buildings)
    geoms = [LineString([p[:2] for p in r['points']]) for r in scene.get('roads') or [] if len(r.get('points') or []) >= 2]
    roads_tree = shapely.STRtree(geoms) if geoms else None
    stats = collections.Counter(); hist_before = collections.Counter(); hist_after = collections.Counter()
    import buildings_v5  # relation pieces (buildings v5 step 3a) take the representative piece's storeys
    reps = buildings_v5.relation_reps(buildings)
    ctx_of = {b['id']: (cov, n, nt) for b, (cov, n), nt in zip(buildings, dens, touch)}
    # nDSM evidence (elevation_ndsm_v1): measured roofs of unmapped buildings
    ev = ndsm.NdsmEvidence(scene, ROOT) if scene.get('elevation_ndsm_v1') else None
    meas = {}; mstats = collections.Counter(); samples = {}; tops = {}
    if ev is not None and ev.ok:
        for b in buildings:
            if b.get('height_source') not in CANDIDATES and not mapped_roof_candidate(b):
                continue
            m = ev.measure(b['footprint'], sample=True)
            if '_xy' in m:
                samples[b['id']] = (m.pop('_xy'), m.pop('_v'))
            meas[b['id']] = m; mstats[m['status']] += 1
            if m['status'] == 'ok':
                mstats['shape_' + m['shape']] += 1; mstats['steps'] += bool(m.get('step'))
            kind = ((b.get('facade_detail') or {}).get('landmark_v1') or {}).get('kind')
            if kind in LANDMARK_TOWERS:
                t = landmark_top(ev, b['footprint'])
                if t:
                    tops[b['id']] = t; mstats['landmark_tower_tops'] += 1
    groups = group_roofs(buildings, meas, samples) if meas else {}
    for g in groups.values():
        mstats['relation_group_pieces_' + g[0]['use'].split(':')[0]] += 1
    base_model = v4.StoreyModel(region, recs + ctx)
    storey_m = base_model.table['storey']
    mrecs = []   # measured ordinary buildings as neighbour evidence of the fallback (storeys = eaves / regional storey height)
    for b in buildings:
        m = meas.get(b['id'])
        if m and b.get('height_source') in CANDIDATES and m['status'] in ('ok', 'height_only') and v4._ordinary(b.get('tags')) and m['footprint_m2'] >= 40:
            c = Polygon([p[:2] for p in b['footprint']]).centroid
            mrecs.append(dict(xy=[c.x, c.y], storeys=max(1.0, m['eaves_m'] / storey_m)))
    model = v4.StoreyModel(region, recs + ctx + mrecs)
    eval_rows = []
    for b, (cov, n), nt in zip(buildings, dens, touch):
        prev = b.get('height_inference_v4')
        if b.get('height_source') not in CANDIDATES:
            stats['kept_' + str(b.get('height_source'))] += 1
            if mapped_roof_candidate(b) and b['id'] in meas:
                stats['mapped_roof_' + mapped_roof(b, meas[b['id']], samples.get(b['id']), roads_tree)] += 1
            continue
        if b.get('massing_v1') and (b['massing_v1'].get('parts') or []) and not str(b['massing_v1'].get('source', '')).startswith('nDSM'):
            stats['kept_massing_parts'] += 1; continue
        h0 = float(prev['original_height_m']) if prev else float(b['height_m'])
        hist_before[round(h0)] += 1
        rep = reps.get(b['id'], b)
        m = meas.get(rep['id'])
        roof = b['roof_detail']; rv = roof.get('regional_v1'); f_old = b['facade_detail']; lm = f_old.get('landmark_v1')
        lkind = (lm or {}).get('kind')
        tower = tops.get(b['id']) if lkind in LANDMARK_TOWERS else None
        if tower and not (m and m['status'] == 'ok' and m.get('shape') == 'flat'):
            # landmark tower / minaret: nDSM top, the landmark roof form keeps its proportion (pyramid / spire / flat + parapet)
            top_old = max(v[2] for v in roof['vertices']); eav_old = float(roof.get('eaves_height_m') or b['height_m'])
            ratio = min(1.0, max(0.4, eav_old / max(top_old, 1e-6)))
            m = dict(m or {}, status='landmark_top', shape=roof.get('shape') or 'flat', eaves_m=round(tower['top_m'] * ratio, 2),
                     ridge_m=tower['top_m'], landmark_cells=tower['cells'])
        if m and m['status'] in ('ok', 'height_only', 'landmark_top'):
            if rep is b and m['status'] == 'ok' and not m.get('step') and m['footprint_m2'] >= 40 and v4._ordinary(b.get('tags')):
                eval_rows.append((b, cov, n, nt, m))
            # ---------------------------------------------------------- measured (nDSM)
            shape = m['shape'] if m['status'] in ('ok', 'landmark_top') else ((rv or {}).get('shape') or roof.get('shape') or 'flat')
            eaves, ridge = float(m['eaves_m']), float(m['ridge_m'])
            r7 = None; r7_roof = None
            if b['id'] in groups:                                    # relation group roof (courtyard ring)
                r7, r7_roof, ge = groups[b['id']]
                if r7_roof is not None:
                    shape = r7_roof['shape']; eaves = ge; ridge = float(r7_roof['total_envelope_height_m'])
            elif rep is b and not m.get('step') and b['id'] in samples and (m['status'] == 'height_only' or m.get('shape') in ('gabled', 'hipped')):
                r7, r7_roof, s7, e7, t7 = roof7_decision(b, m, *samples[b['id']])
                if s7:
                    shape, eaves, ridge = s7, e7, t7
            if shape == 'flat' and m['status'] == 'height_only' and not (r7 and r7.get('use') == 'flat'):
                eaves = ridge = float((m.get('p') or {}).get('60', eaves))   # flat: the roof surface (p60), not the lowest decile
            if shape not in PITCHED:
                ridge = eaves
            eaves = max(2.2, eaves); ridge = max(ridge, eaves + (0.6 if shape in PITCHED else 0.0))
            storeys = ndsm.storeys_for(eaves, storey_m * ndsm.STOREY_SCALE, ndsm.WALL_OFFSET_M)
            step = m.get('step') if rep is b else None
            nrec = dict(version=ndsm.VERSION, status=m['status'], provider=ev.provider, eaves_m=round(eaves, 2), ridge_m=round(ridge, 2),
                        shape=m.get('shape'), pitch_deg=m.get('pitch_deg'), ridge_bearing_deg=m.get('ridge_bearing_deg'),
                        sample=dict((k, m.get(k)) for k in ('pixels', 'erode_m', 'valid_fraction', 'vegetation_share', 'roughness_m', 'ground_share',
                                                            'p', 'mad_m', 'spread_m', 'fits')),
                        step=step, relation_rep=rep['id'] if rep is not b else None, roof7=r7,
                        landmark=dict(kind=lkind, cells=m.get('landmark_cells')) if lkind else None)
            record = dict(version=1, original_height_m=h0, original_height_source='inferred', storeys=storeys, storey_m=round(eaves / storeys, 3),
                          ground_extra_m=0.0, height_m=round(ridge, 2), source=MEASURED, ndsm=nrec, region=region,
                          scope='Measured: nDSM (DSM - DTM) of one survey inside the eroded OSM footprint; storeys = eaves / regional storey height.')
            pn = (prev or {}).get('ndsm') or {}
            same = bool(prev) and prev.get('source') == MEASURED and b.get('height_source') == MEASURED \
                and abs(float(b['height_m']) - record['height_m']) < 1e-6 and pn.get('eaves_m') == nrec['eaves_m'] \
                and pn.get('shape') == nrec['shape'] and pn.get('built') == [roof.get('shape'), round(float(roof.get('eaves_height_m') or 0), 2), roof.get('generator')] \
                and (pn.get('roof7') or {}).get('use') == (r7 or {}).get('use') and (pn.get('roof7') or {}).get('model') == (r7 or {}).get('model')
            if same:   # re-run on an unchanged measured building whose roof was not rebuilt by another step
                nrec['built'] = pn['built']
                b['height_inference_v4'] = record; stats['unchanged_rerun'] += 1; stats['measured_' + m['status']] += 1
                hist_after[round(ridge)] += 1; continue
            got = v2_rebuild(b, r7_roof) if r7_roof is not None else measured_rebuild(b, shape, eaves, ridge)
            if got:
                if rv is not None:
                    b['roof_detail']['regional_v1'] = rv
                if residential_style(b) and isinstance(b.get('facade_style'), dict):
                    b['facade_style']['type'] = 'residential'
                if lkind:   # landmarks keep their belfry / slit / nave openings (step 3b rules), not a storey grid
                    b['facade_detail'] = gf.detail(b, roads_tree)
                    if lkind in ('tower', 'minaret', 'religious'):
                        prb.landmark_openings(b, lkind); prb._clear_floor_lines(b['facade_detail'])
                else:
                    b['facade_detail'] = force_storeys(b, storeys, roads_tree)
                if lm:
                    b['facade_detail']['landmark_v1'] = lm
                if got in PITCHED and not (b.get('tags') or {}).get('roof:material'):
                    b['facade_detail']['roof_material'] = 'shingle'
                gfi.enrich(dict(buildings=[b]))
                b['roof_furnishings'] = grf.detail(b)
                if got == 'flat' and rv and rv.get('parapet_m'):
                    prb.set_parapet(b, rv['parapet_m'])
                b['height_source'] = MEASURED
                nrec['built'] = [b['roof_detail'].get('shape'), round(float(b['roof_detail'].get('eaves_height_m') or 0), 2), b['roof_detail'].get('generator')]
                if got != shape:
                    nrec['built_fallback'] = f'{shape}->{got}'
                b['height_inference_v4'] = record
                stats['measured_' + m['status']] += 1; stats[f'storeys_{storeys}'] += 1; stats['measured_shape_' + str(got)] += 1
                stats['roof7_' + str((r7 or {}).get('use', 'none')).split(':')[0]] += 1
                hist_after[round(ridge)] += 1
                continue
            stats['measured_rebuild_failed'] += 1
        # -------------------------------------------------------------- regional storey model (fallback)
        if lkind or b.get('height_source') == 'inferred_landmark_v1':   # landmark heights stay the step-3b rule when unmeasured
            stats['kept_landmark_unmeasured'] += 1; hist_after[round(float(b['height_m']))] += 1; continue
        res = model.infer(b, cov, n, nt) if rep is b else model.infer(dict(rep, height_m=h0), *ctx_of[rep['id']])
        if res is None:
            stats['kept_canopy'] += 1; hist_after[round(h0)] += 1; continue
        h = round(res['storeys'] * res['storey_m'] + res['ground_extra_m'], 2)
        hist_after[round(h)] += 1
        record = dict(version=1, original_height_m=h0, original_height_source='inferred', storeys=res['storeys'],
                      storey_m=res['storey_m'], ground_extra_m=res['ground_extra_m'], height_m=h, source=res['source'],
                      evidence=res['evidence'], region=region,
                      ndsm=dict(status=m['status'], provider=ev.provider) if m else None,
                      scope='Unmeasured storey prior: regional stock x setting x type x footprint x mapped (OSM) / measured (nDSM) neighbours.')
        was_measured = b.get('height_source') == MEASURED
        legacy_pitched = prb.ROOF_V2 and roof.get('shape') in ('hipped', 'gabled') and roof.get('generator') != v2.VERSION             and not (prev or {}).get('roof_v2_unsupported')   # outline the skeleton cannot build: legacy roof kept, no re-run loop
        if not was_measured and not legacy_pitched and prev and abs(prev.get('height_m', -1) - h) < 1e-6 and abs(float(b['height_m']) - h) < 1e-6:
            if prev.get('roof_v2_unsupported'):
                record['roof_v2_unsupported'] = True
            b['height_inference_v4'] = record; stats['unchanged_rerun'] += 1; continue
        shape = ((rv or {}).get('shape') or 'flat') if was_measured else (roof.get('shape') or 'flat')
        angle = (rv or {}).get('angle_deg') if shape in PITCHED else None
        b['height_m'] = h; b['height_source'] = 'inferred_buildings_v4'
        got = prb.rebuild(b, shape, angle)
        if not got:  # geometry adapter refused: keep the old height
            b['height_m'] = h0 if not prev else b['height_m']; stats['rebuild_failed'] += 1; continue
        if rv is not None:
            b['roof_detail']['regional_v1'] = rv
        if residential_style(b) and isinstance(b.get('facade_style'), dict):
            b['facade_style']['type'] = 'residential'
        b['facade_detail'] = force_storeys(b, res['storeys'], roads_tree)
        if lm:
            b['facade_detail']['landmark_v1'] = lm
        if got in PITCHED and not (b.get('tags') or {}).get('roof:material'):
            b['facade_detail']['roof_material'] = 'shingle'
        gfi.enrich(dict(buildings=[b]))
        b['roof_furnishings'] = grf.detail(b)
        if rv and rv.get('parapet_m'):
            prb.set_parapet(b, rv['parapet_m'])
        if prb.ROOF_V2 and got in ('hipped', 'gabled') and b['roof_detail'].get('generator') != v2.VERSION:
            record['roof_v2_unsupported'] = True
        b['height_inference_v4'] = record
        stats['changed'] += 1; stats[f'storeys_{res["storeys"]}'] += 1
        stats['fallback_' + (m['status'] if m else 'no_ndsm')] += 1
    ctx_heights = context_heights(scene, model)
    if ctx_heights:
        scene['context_heights_v4'] = ctx_heights
    else:
        scene.pop('context_heights_v4', None)
    if ev is not None and ev.ok:
        dsm = dict(usable=True, provider=ev.provider, measured=dict(sorted(mstats.items())), measured_neighbour_records=len(mrecs),
                   holdout=holdout(dict(regional_only=base_model, with_measured_neighbours=model), eval_rows),
                   note='Per-building nDSM (elevation_ndsm_v1) inside eroded footprints; crowns, ground, tiny footprints rejected. '
                        'holdout = leave-one-out wall-height error of the regional fallback on measured single-volume buildings.')
    else:
        dsm = dict(canopy_height=(scene.get('canopy_evidence') or {}).get('provider'), dem=((scene.get('terrain') or {}).get('dem_source') or {}).get('provider'),
                   usable=False, note=(ev.reason if ev is not None else 'no elevation_ndsm_v1 in this scene') +
                   '; CHM products mask buildings (0 m) and a 30 m DSM resolves no buildings: regional storey model only.')
    scene['buildings_v4_heights'] = dict(version=1, region=region, country=country, mapped_core_support=len(recs), mapped_context_support=len(ctx),
                                         context_note=ctx_note, scene_median_storeys=model.scene_median, stats=dict(stats),
                                         heights_before=dict(sorted(hist_before.items())), heights_after=dict(sorted(hist_after.items())),
                                         dsm_evidence=dsm, table=v4.STOREYS.get(region, v4.STOREYS['global']),
                                         scope='nDSM-measured heights / roof forms where reliable, plausible storey priors otherwise; mapped OSM heights/levels never change.')
    scene_io_v1.write_changed_keys(scene_path, scene, read_hashes, inputs=('elevation_ndsm_v1', 'terrain', 'roads', 'surroundings'))   # atomic replace
    return scene['buildings_v4_heights']


if __name__ == '__main__':
    for p in sys.argv[1:]:
        r = prepare(p)
        print(p, json.dumps({k: r[k] for k in ('region', 'mapped_core_support', 'mapped_context_support', 'scene_median_storeys', 'stats', 'heights_after')}), flush=True)
