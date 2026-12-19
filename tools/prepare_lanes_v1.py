"""MIT. Derived scene with realistic multi-lane roads, junction surfaces, lane markings and lane-level traffic.

    prepare_lanes_v1.py data/scenes/<parent>.json [--output data/scenes/<parent>_lanes_v1.json] [--seed 7]
                        [--vehicles N | --density-scale 1.0] [--hour 17] [--duration 150] [--no-traffic]

Stages (parent scene is never modified; output is a new scene file):
  0. OSM layer alignment when the parent opted in (tools/osm_align_v1.py: road / building conflicts removed).
  1. Carriageway widths from OSM lanes/turn/parking/cycle tags (3.0-3.65 m lanes), bounded by building and
     neighbouring-road clearance, never narrower than the parent's pavement.
  2. Lane network (tools/lane_network_v1.py): junction clusters, set-backs, lanes, connectors, controls.
  3. Pavement regenerated canonically through grade_roads.prepare (road grade field, asphalt incl. junction
     sweeps/kerb returns, sidewalks, curbs, terrain cut/fill with clearance audits).
  4. Paint: white/yellow lane, centre, edge, stop/yield lines, crosswalks, turn arrows conformed to the asphalt
     (road_surfaces.markings = yellow paint, road_surfaces.markings_white = white paint).
  5. Dependents that would now sit on new pavement: trees removed, street lights moved to the new kerb,
     crop/grass scatter instances under asphalt dropped (new hash-checked files), utility poles dropped.
  6. Lane-level traffic (tools/lane_traffic_v1.py): IDM + MOBIL + fixed-time signals + priority/gap acceptance,
     closed population; per-vehicle driven path + 10 Hz (s, v) schedule in a hash-checked binary.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from lane_model_v1 import conventions, lane_layout, traffic_eligible  # noqa: E402
from lane_network_v1 import Network  # noqa: E402


def log(*a):
    print('[lanes_v1]', *a, flush=True)


def widen_roads(scene, conv):
    """Set realistic carriageway widths in place; returns an audit."""
    roads = scene['roads']
    buildings = []
    for b in scene.get('buildings', []):
        try:
            poly = Polygon([q[:2] for q in b['footprint']])
            if poly.is_valid and poly.area > 1:
                buildings.append(poly)
        except (ValueError, TypeError):
            pass
    btree = shapely.STRtree(buildings) if buildings else None
    traffic = [r for r in roads if traffic_eligible(r)]
    lines = {r['id']: LineString([p[:2] for p in r['points']]) for r in traffic}
    targets, limits = {}, {}
    for r in traffic:
        L = lane_layout(r, conv)
        cur = float(r['width_m'])
        tagged = L['tagged_width_m']
        target = tagged if tagged else max(cur, L['target_width_m'])
        if not tagged and not L['explicit_lanes'] and L['class'] in ('residential', 'living_street', 'unclassified'):
            target = cur     # no lane evidence on minor streets: keep the parent's pavement
        line = lines[r['id']]
        limit = target / 2
        if btree is not None and target > cur:
            near = btree.query(line.buffer(target / 2 + 2.0))
            if len(near):
                d = min(line.distance(buildings[i]) for i in near)
                limit = min(limit, d - 1.6)
        targets[r['id']] = target; limits[r['id']] = limit
    # neighbouring traffic carriageways (dual carriageways, parallel streets) must not overlap
    ids = list(lines)
    tree = shapely.STRtree([lines[i] for i in ids])
    for i, rid in enumerate(ids):
        line = lines[rid]
        if line.length < 60 or targets[rid] <= 0:
            continue
        mid = shapely.ops.substring(line, 25, line.length - 25) if line.length > 60 else line
        for j in tree.query(mid.buffer(targets[rid] / 2 + 15)):
            other = ids[j]
            if other == rid:
                continue
            ol = lines[other]
            # skip roads that merely touch/cross this one (junctions), keep near-parallel neighbours
            if mid.intersects(ol) or mid.distance(ol) < .5:
                continue
            d = mid.distance(ol)
            share = targets[rid] / (targets[rid] + targets[other])
            limits[rid] = min(limits[rid], d * share - .25)
    changes = []
    for r in traffic:
        cur = float(r['width_m'])
        new = max(cur, min(targets[r['id']], 2 * limits[r['id']]))
        new = round(new, 2)
        if abs(new - cur) > .05:
            changes.append({'id': r['id'], 'from_m': cur, 'to_m': new, 'target_m': round(targets[r['id']], 2)})
            r['width_m'] = new
            r['width_source'] = 'lanes_v1: OSM lane/strip tags x regional lane widths, bounded by buildings/neighbours'
    return {'roads_widened': len(changes), 'max_width_m': max([c['to_m'] for c in changes], default=0),
            'limited_by_clearance': sum(1 for c in changes if c['to_m'] + .05 < c['target_m']), 'changes': changes[:400]}


def junction_surface_records(polys):
    out = []
    for p in polys:
        p = p.buffer(0)
        for g in getattr(p, 'geoms', [p]):
            if g.geom_type != 'Polygon' or g.area < 1:
                continue
            g = shapely.geometry.polygon.orient(g, 1)
            rec = {'exterior': [list(map(lambda v: round(v, 4), q)) for q in g.exterior.coords],
                   'holes': [[list(map(lambda v: round(v, 4), q)) for q in h.coords] for h in g.interiors]}
            if not Polygon(rec['exterior'], rec['holes']).is_valid:   # rounding can pinch thin slivers
                rec = {'exterior': [list(q) for q in g.exterior.coords], 'holes': [[list(q) for q in h.coords] for h in g.interiors]}
                if not Polygon(rec['exterior'], rec['holes']).is_valid:
                    continue
            out.append(rec)
    return out


def paint(scene, net, conv):
    from road_markings_v1 import markings
    from generate_road_surfaces import conformed_paint
    white, yellow, audit = markings(net, scene, conv)
    asphalt = scene['road_surfaces']['asphalt']
    v = np.asarray(asphalt['vertices']); f = np.asarray(asphalt['triangles']).reshape(-1, 3)
    footprint = shapely.union_all(shapely.polygons(v[f, :2])).buffer(0)
    white = white.intersection(footprint); yellow = yellow.intersection(footprint)
    rs = scene['road_surfaces']
    rs['markings'] = conformed_paint(yellow, asphalt, scene['terrain'])
    rs['markings']['colour'] = 'yellow'
    rs['markings_white'] = conformed_paint(white, asphalt, scene['terrain'])
    rs['markings_white']['colour'] = 'white'
    rs['markings_v1'] = {'source': 'tools/road_markings_v1.py from the lanes_v1 network', 'conventions': conv, 'audit': audit,
                         'white_area_m2': round(white.area, 2), 'yellow_area_m2': round(yellow.area, 2)}
    return audit


def clean_dependents(scene, out_name):
    """Remove/move objects that the wider pavement now covers. Returns an audit."""
    rs = scene['road_surfaces']
    polys = []
    for key in ('asphalt', 'sidewalk'):
        mesh = rs.get(key) or {}
        if mesh.get('vertices'):
            v = np.asarray(mesh['vertices']); f = np.asarray(mesh['triangles']).reshape(-1, 3)
            polys.append(shapely.union_all(shapely.polygons(v[f, :2])))
    paved = shapely.union_all(polys).buffer(0)
    asphalt_mesh = rs['asphalt']; v = np.asarray(asphalt_mesh['vertices']); f = np.asarray(asphalt_mesh['triangles']).reshape(-1, 3)
    asphalt = shapely.union_all(shapely.polygons(v[f, :2])).buffer(0)
    shapely.prepare(paved); shapely.prepare(asphalt)
    audit = {}
    veg = scene.get('vegetation', {}).get('instances', [])
    keep = [t for t in veg if not asphalt.buffer(.4).contains(Point(t['position'][:2]))]
    audit['trees_removed_on_asphalt'] = len(veg) - len(keep)
    if veg:
        scene['vegetation']['instances'] = keep
    lights = scene.get('street_lighting', {})
    moved = 0
    boundary = asphalt.boundary
    for fx in lights.get('fixtures', []):
        p = Point(fx['position'][:2])
        if asphalt.contains(p) or asphalt.distance(p) < .5:
            q = shapely.ops.nearest_points(boundary, p)[0]
            d = np.array([q.x - p.x, q.y - p.y])
            if np.linalg.norm(d) < 1e-6:
                d = np.array([1., 0.])
            d /= np.linalg.norm(d)
            new = np.array([q.x, q.y]) + d * .8
            fx['position'] = [round(float(new[0]), 4), round(float(new[1]), 4), fx['position'][2] if len(fx['position']) > 2 else 0.]
            fx['position_source'] = fx.get('position_source', '') + '; moved to the lanes_v1 kerb'
            moved += 1
    audit['street_lights_moved_to_kerb'] = moved
    util = scene.get('utilities', {})
    if util.get('poles'):
        bad = {p.get('id') for p in util['poles'] if asphalt.contains(Point(p['position'][:2]))}
        if bad:
            util['poles'] = [p for p in util['poles'] if p.get('id') not in bad]
            util['spans'] = [s for s in util.get('spans', []) if not ({s.get('from'), s.get('to'), s.get('a'), s.get('b')} & bad)]
        audit['utility_poles_removed'] = len(bad)
    crop = scene.get('crop_scatter_v1', {})
    removed = 0
    out_dir = ROOT / 'data/scatter/lanes_v1'
    for g in crop.get('groups', []):
        path = ROOT / g['file']
        stride = int(g.get('stride', 4))      # x, y, yaw, scale[, custom data]
        data = np.frombuffer(path.read_bytes(), dtype=np.float32).reshape(-1, stride)
        inside = shapely.contains_xy(paved, data[:, 0].astype(float), data[:, 1].astype(float))
        if inside.any():
            kept = data[~inside].copy()
            payload = kept.astype(np.float32).tobytes(); digest = hashlib.sha256(payload).hexdigest()
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / f"{out_name}_{Path(g['file']).stem.rsplit('_', 1)[0]}_{digest[:12]}.bin"
            target.write_bytes(payload)
            g['file'] = target.relative_to(ROOT).as_posix(); g['sha256'] = digest; g['count'] = int(len(kept))
            removed += int(inside.sum())
    if crop.get('groups'):
        crop['groups'] = [g for g in crop['groups'] if g['count'] > 0]
    audit['scatter_instances_removed_under_pavement'] = removed
    return audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path); p.add_argument('--output', type=Path)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--vehicles', type=int, help='Exact population (default from density priors)')
    p.add_argument('--density-scale', type=float, default=1.0)
    p.add_argument('--hour', type=float, default=17.0, help='Local hour for the time-of-day demand factor')
    p.add_argument('--duration', type=float, default=150.0)
    p.add_argument('--warmup', type=float, default=None, help='Simulated seconds (default lane_traffic_v1.WARMUP_S) before the recording clock (steady state at t = 0)')
    p.add_argument('--no-traffic', action='store_true')
    p.add_argument('--driving-side', choices=['left', 'right']); p.add_argument('--centre-colour', choices=['white', 'yellow'])
    p.add_argument('--skip-grading', action='store_true', help='Debug: keep the parent pavement (no width change)')
    p.add_argument('--keep-elevated', action='store_true', help='Keep elevated bridge roads in the network (a deck model, tools/prepare_infrastructure_v1.py, '
                   'draws their decks, hides their draped pavement and lifts their lane paths); default omits them')
    p.add_argument('--traffic-only', action='store_true',
                   help='Re-run only the traffic stage on an existing <parent>_lanes_v1.json (pavement/paint unchanged)')
    a = p.parse_args()
    t0 = time.time()
    if a.keep_elevated:
        import os
        os.environ['TT_LANES_BRIDGES'] = '1'      # lane_model_v1.traffic_eligible: bridge roads join the network
    out = a.output or a.scene.with_name(a.scene.stem + '_lanes_v1.json')
    if a.traffic_only:
        return traffic_only(a, out)
    scene = json.loads(a.scene.read_text(encoding='utf-8'))
    conv = conventions(scene['origin']['latitude'], scene['origin']['longitude'],
                       {'driving_side': a.driving_side, 'centre_colour': a.centre_colour})
    log('conventions', conv['region_code'], conv['driving_side'], conv['centre_colour'])
    report = {'schema_version': 1, 'parent_scene': a.scene.name,
              'parent_sha256': hashlib.sha256(a.scene.read_bytes()).hexdigest(), 'conventions': conv}
    # OSM layer alignment (opt-in: parent key osm_align_v1 from tools/osm_align_v1.py --write; TT_OSM_ALIGN=0 disables):
    # roads snapped into their building corridor / narrowed, buildings moved off carriageways, before widths/network/grading
    import osm_align_v1
    align_plan = osm_align_v1.plan_for(scene)
    if align_plan is not None:
        report['osm_align'] = dict(applied=osm_align_v1.apply(scene, align_plan), summary=align_plan.get('summary'),
                                   before=align_plan['diagnosis']['before'], after=align_plan['diagnosis'].get('after'))
        log('osm_align_v1', json.dumps(report['osm_align']['applied']), json.dumps(align_plan.get('summary')))
    if not a.skip_grading:
        # Elevated viaducts (bridge + layer >= 1) have no deck model yet; drawing them as ground pavement and
        # leaving their footprint ungraded creates false roads and surface dips. Omit them from the ground network.
        elevated = [r for r in scene['roads'] if r.get('tags', {}).get('bridge') not in (None, 'no')
                    and str(r.get('tags', {}).get('layer', '0')).lstrip('+').isdigit() and int(str(r['tags'].get('layer', '0')).lstrip('+')) >= 1
                    and LineString([q[:2] for q in r['points']]).length > 40]
        if elevated and not a.keep_elevated:
            ids = {r['id'] for r in elevated}
            scene['roads'] = [r for r in scene['roads'] if r['id'] not in ids]
        report['elevated_roads_omitted'] = [] if a.keep_elevated else sorted(r['id'] for r in elevated)
        report['widths'] = widen_roads(scene, conv)
        log('widened', report['widths']['roads_widened'], 'roads; max', report['widths']['max_width_m'])
    net = Network(scene, conv, seed=a.seed)
    log('network', json.dumps(net.audit))
    if not a.skip_grading:
        scene['connected_junction_surfaces'] = junction_surface_records(net.junction_surfaces())
        import grade_roads
        t = time.time()
        original_field = grade_roads.road_field
        discs = [(np.array(c['position']), max([net.edges[e]['setback'][end] for e, end in c['ends']] + [6.]) + 8.)
                 for c in net.clusters.values() if c['kind'] in ('junction', 'transition')]

        def junction_smoothed_field(scene_):
            # Crowned centrelines meeting at junctions twist the surface; relax the shared C2 grade field inside
            # junction discs (Gaussian, sigma 3 m) so vehicle footprints stay planar. Outside the discs: unchanged.
            field = original_field(scene_)
            from scipy.ndimage import gaussian_filter
            g = np.asarray(field['heights_m'], dtype=float).reshape(field['height'], field['width'])
            dx = (field['east_m'] - field['west_m']) / (field['width'] - 1); dy = (field['north_m'] - field['south_m']) / (field['height'] - 1)
            sm = gaussian_filter(g, sigma=(3. / dy, 3. / dx), mode='nearest')
            xs = np.linspace(field['west_m'], field['east_m'], field['width']); ys = np.linspace(field['north_m'], field['south_m'], field['height'])
            X, Y = np.meshgrid(xs, ys); w = np.zeros_like(g)
            for c, r in discs:
                d = np.hypot(X - c[0], Y - c[1]); w = np.maximum(w, np.clip((r + 4 - d) / 4, 0, 1))
            w = w * w * (3 - 2 * w)
            field['heights_m'] = (g * (1 - w) + sm * w).ravel().tolist()
            field['junction_smoothing'] = {'sigma_m': 3., 'discs': len(discs), 'source': 'tools/prepare_lanes_v1.py'}
            return field
        grade_roads.road_field = junction_smoothed_field
        try:
            report['grading'] = grade_roads.prepare(scene)
        finally:
            grade_roads.road_field = original_field
        log('graded pavement in', round(time.time() - t, 1), 's')
    report['markings'] = paint(scene, net, conv)
    log('markings', json.dumps(report['markings']))
    if not a.skip_grading:
        report['dependents'] = clean_dependents(scene, out.stem)
        if align_plan is not None:  # canopy trees / street lights the aligned roads or moved buildings now stand in
            report['osm_align']['dependents'] = osm_align_v1.clear_dependents(scene)
        log('dependents', json.dumps(report['dependents']))
        # Grading changed the rendered terrain: layers bound to its hash (deadwood, inland_water_v3) are regenerated
        # by their own generators (never relabelled), otherwise the native loader rejects them.
        import terrain_dependents_v1
        try:
            report['terrain_dependents'] = terrain_dependents_v1.regenerate(scene, out.stem)
        except Exception as error:  # keep the lanes output; tools/validate_scene_bindings_v1.py --fix can retry
            report['terrain_dependents'] = {'failed': f'{type(error).__name__}: {error}'}
        log('terrain dependents', json.dumps(report['terrain_dependents']))
    scene['lanes_v1'] = {'version': 1, 'source': 'tools/prepare_lanes_v1.py', 'network_audit': net.audit,
                         'conventions': conv, 'osm_controls': net.osm.get('source'),
                         'elevated_roads_omitted': report.get('elevated_roads_omitted', []),
                         'limitations': ['Elevated viaducts (bridge, layer >= 1) are omitted from ground pavement; no deck model yet',
                                         'Lane geometry, junction set-backs, turn lanes without turn:lanes tags, signal phases and offsets are inferred, not surveyed',
                                         'Bridges/tunnels and service roads carry no simulated traffic',
                                         'Regional marking conventions are coarse country boxes']}
    if not a.no_traffic:
        # traffic v2: steady-state lane traffic, regional mix, parked vehicles, bus stops, road wear overlays
        from prepare_traffic_v2 import apply
        t2 = apply(scene, net, conv, out.stem, a.seed, a.duration, a.warmup, a.vehicles, a.density_scale, a.hour, True, log)
        report['traffic'] = t2['traffic']; report['road_wear'] = t2.get('road_wear')
        log('traffic', json.dumps({k: v for k, v in report['traffic'].items() if k != 'audit'}))
    report['seconds'] = round(time.time() - t0, 1)
    scene['lanes_v1']['report'] = {k: v for k, v in report.items() if k not in ('widths',)}
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
    tmp.replace(out)
    rep = ROOT / 'reports' / f'lanes_v1_{out.stem}.json'
    rep.write_text(json.dumps(report, indent=1))
    log('wrote', out, 'report', rep, 'in', report['seconds'], 's')


def traffic_only(a, out):
    from prepare_traffic_v2 import apply
    from scene_io_v1 import key_hashes, write_changed_keys
    scene = json.loads(out.read_text(encoding='utf-8'))
    before = key_hashes(scene)
    conv = scene['lanes_v1']['conventions']
    net = Network(scene, conv, seed=a.seed)
    if net.audit != scene['lanes_v1']['network_audit']:
        log('note: network audit differs from the stored one (tool revision):', json.dumps(net.audit))
        scene['lanes_v1']['network_audit'] = net.audit
    old = scene.get('lane_traffic_v1', {}).get('file')
    t2 = apply(scene, net, conv, out.stem, a.seed, a.duration, a.warmup, a.vehicles, a.density_scale, a.hour, True, log)
    binary = scene['lane_traffic_v1']
    scene['lanes_v1'].setdefault('report', {})['traffic'] = t2['traffic']
    # only the keys this stage changed, re-read + atomic replace (other tools may edit other keys meanwhile)
    log('changed keys', write_changed_keys(out, scene, before))
    if old and old != binary['file'] and (ROOT / old).is_file():
        (ROOT / old).unlink()       # superseded schedule of this derived scene
    rep = ROOT / 'reports' / f'lanes_v1_{out.stem}.json'
    report = json.loads(rep.read_text()) if rep.is_file() else {}
    report['traffic'] = scene['lanes_v1']['report']['traffic']
    rep.write_text(json.dumps(report, indent=1))
    log('traffic', json.dumps(report['traffic']['audit']))


if __name__ == '__main__':
    main()
