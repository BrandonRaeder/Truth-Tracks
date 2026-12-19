"""MIT. Infrastructure v1 preparation: bridges, railways, power lines and other large mapped structures for one scene.

    .venv/Scripts/python.exe tools/prepare_infrastructure_v1.py data/scenes/<scene>.json [--margin 700] [--refresh-osm]
        [--only bridges,rail,power,misc,highways] [--no-highways] [--dry-run]

Reads the scene (terrain, water, roads, imagery, context ring), a bounded Overpass extract of infrastructure tags over the
core + margin (data/osm_infrastructure_v1/<scene>.json, ODbL, cached), runs the generic generators
(tools/infra_bridges_v1.py, infra_rail_v1.py, infra_power_v1.py, infra_misc_v1.py) and writes:
  data/infrastructure_v1/<scene>_<sha12>.bin   TIF1 instances + procedural layers + road hide lists + deck centrelines
  scene key `infrastructure_v1`                 (tools/scene_io_v1.py, inputs re-checked: roads / road_surfaces / terrain)
  reports/infrastructure_v1/<scene>.json        structures, tag coverage, offline geometry checks
Native: Source/TruthTracks/TruthInfrastructure.cpp (-TTNoInfrastructure / TT_INFRASTRUCTURE=0 disables). Nothing here is
specific to a place: every structure comes from OSM tags + geometry, the scene DEM / water / roads and the imagery.
"""
import argparse
import datetime
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import infrastructure_v1 as I  # noqa: E402
from infrastructure_kit_v1 import KIT  # noqa: E402

OSM_DIR = ROOT / 'data/osm_infrastructure_v1'
BIN_DIR = ROOT / 'data/infrastructure_v1'
REP_DIR = ROOT / 'reports/infrastructure_v1'
ASSETS = ROOT / 'data/assets/infrastructure_v1/infrastructure_assets_v1.json'
SECTIONS = ('asphalt', 'sidewalk', 'markings', 'curbs', 'markings_white')


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def osm_extract(scene, margin, refresh, log):
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    path = OSM_DIR / f"{scene['name']}.json"
    if path.exists() and not refresh:
        d = json.loads(path.read_text(encoding='utf-8'))
        if d.get('margin_m') == margin and d.get('origin') == [scene['origin']['latitude'], scene['origin']['longitude']]:
            return d, path
    t = time.time()
    got = I.acquire(scene, margin_m=margin, log=log)
    d = dict(schema=1, license='ODbL-1.0', attribution='OpenStreetMap contributors', margin_m=margin,
             origin=[scene['origin']['latitude'], scene['origin']['longitude']], provenance=got['provenance'], elements=got['elements'])
    path.write_text(json.dumps(d, separators=(',', ':')), encoding='utf-8')
    log(f'osm: {len(got["elements"])} elements in {time.time() - t:.1f}s -> {path.relative_to(ROOT)}')
    return d, path


def tag_coverage(F):
    keys = ('bridge', 'bridge:structure', 'bridge:support', 'man_made', 'railway', 'electrified', 'voltage', 'gauge', 'power', 'design',
            'structure', 'circuits', 'cables', 'height', 'layer', 'ele', 'waterway', 'aerialway', 'natural', 'tunnel', 'tower:type',
            'generator:source', 'rotor:diameter', 'crossing:barrier', 'service', 'usage', 'lanes', 'width', 'colour', 'building:colour')
    c = Counter()
    for w in F.ways:
        for k in keys:
            if k in w['tags']:
                c[f'way {k}={w["tags"][k]}' if k in ('bridge', 'bridge:structure', 'man_made', 'railway', 'power', 'electrified', 'waterway',
                                                    'aerialway', 'natural', 'tunnel', 'design', 'structure') else f'way {k}'] += 1
    for n in F.nodes.values():
        for k in keys:
            if k in n['tags']:
                c[f'node {k}={n["tags"][k]}' if k in ('power', 'railway', 'man_made', 'bridge:support', 'generator:source', 'design') else f'node {k}'] += 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def road_hide(scene, bridges_res, out, log):
    """Hide road_surfaces triangles of carried ways whose deck is elevated above the draped road (drawn on the deck)."""
    import shapely
    import shapely.ops
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    rs = scene.get('road_surfaces') or {}
    elevated = {}
    for wid, (pts, s, z, kind, gid) in bridges_res.get('ways', {}).items():
        if kind not in ('road', 'foot'):
            continue
        elevated[wid] = (pts, z)
    if not elevated:
        return {}
    roads = scene.get('roads') or []
    lines, rid = [], []
    for r in roads:
        if len(r.get('points') or []) < 2:
            continue
        lines.append(LineString(np.asarray(r['points'], float)[:, :2])); rid.append(r)
    tree = shapely.STRtree(lines)

    def osm_id(r):
        s = str(r.get('id', ''))
        if s.startswith('osm_way_'):
            try:
                return int(s[8:].split('_')[0])
            except ValueError:
                return None
        return None
    bridge_roads = set()
    corr = []
    for k, r in enumerate(rid):
        oid = osm_id(r)
        if oid in elevated:
            bridge_roads.add(k)
            corr.append(lines[k].buffer(r.get('width_m', 7.) / 2 + 2.5))
    ramps = getattr(out, 'ramp_hide', [])
    for rh in ramps:                                   # approach ramps: the lifted stretch of the approach road
        k = next((i for i, r in enumerate(rid) if r is roads[rh['road_index']]), None)
        if k is None:
            continue
        seg = shapely.ops.substring(rh['line'], 0, rh['length'])
        corr.append(seg.buffer(roads[rh['road_index']].get('width_m', 7.) / 2 + 2.5, cap_style='flat'))
    if not corr:
        return {}
    region = unary_union(corr)
    ramp_roads = {next((i for i, r in enumerate(rid) if r is roads[rh['road_index']]), -1): rh for rh in ramps}
    counts = {}
    for sec in SECTIONS:
        d = rs.get(sec) or {}
        if not d.get('vertices') or not d.get('triangles'):
            continue
        V = np.asarray(d['vertices'], float); T = np.asarray(d['triangles'], np.int64).reshape(-1, 3)
        c = (V[T[:, 0], :2] + V[T[:, 1], :2] + V[T[:, 2], :2]) / 3
        inside = shapely.contains_xy(region, c[:, 0], c[:, 1])
        cand = np.flatnonzero(inside)
        if not len(cand):
            continue
        pts = shapely.points(c[cand])
        near = tree.nearest(pts)
        keep = np.isin(near, list(bridge_roads))
        for j in np.flatnonzero(~keep):
            rh = ramp_roads.get(int(near[j]))
            if rh is not None and rh['line'].project(shapely.points(c[cand[j]])) <= rh['length'] + 1.:
                keep[j] = True
        hide = cand[keep]
        out.hide[sec] = set(int(i) for i in hide)
        counts[sec] = dict(hidden=int(len(hide)), total=int(len(T)))
    log(f'road hide: {counts}')
    return counts


def offline_checks(out, br, rail, power, env):
    """Geometry sanity: finite / normalised transforms, deck continuity and grades, cable sag ratios, conductor clearance."""
    chk = dict(passed=True, items={})
    bad_q = bad_p = 0
    for rows in out.groups.values():
        a = np.asarray(rows, float)
        bad_p += int((~np.isfinite(a[:, :10])).any(1).sum())
        bad_q += int((np.abs(np.linalg.norm(a[:, 3:7], axis=1) - 1) > 1e-3).sum())
    chk['items']['transforms'] = dict(non_finite=bad_p, non_unit_quaternion=bad_q, ok=bad_p == 0 and bad_q == 0)
    worst = 0.; steps = 0.
    for wid, (pts, s, z, kind, gid) in br.get('ways', {}).items():
        if len(z) > 1 and s[-1] >= 30.:                # short ways between inconsistent DEM pins are reported, not judged
            # grade over a 2.5 m baseline: stations at OSM vertices can sit centimetres from grid stations, where a few
            # millimetres of survey noise would read as a huge grade
            u = np.linspace(0., s[-1], max(2, int(np.ceil(s[-1] / 2.5)) + 1)); zu = np.interp(u, s, z)
            g = np.abs(np.diff(zu)) / np.maximum(np.diff(u), 1e-6)
            worst = max(worst, float(np.max(g)))
            steps = max(steps, float(np.max(np.abs(np.diff(zu)))))
    chk['items']['deck_profile'] = dict(max_grade=round(worst, 4), max_step_m=round(steps, 3), ok=worst < .12)
    sus = [s for s in br.get('structures', []) if s.get('type') == 'suspension' and s.get('towers')]
    chk['items']['suspension'] = [dict(name=s.get('name'), main_span_m=s['towers']['main_span_m'], sag_ratio=s['towers']['sag_ratio'],
                                       ok=1 / 13. <= s['towers']['sag_ratio'] <= 1 / 7.) for s in sus]
    if power.get('min_conductor_clearance_m') is not None:
        chk['items']['power_clearance'] = dict(min_m=power['min_conductor_clearance_m'], ok=power['min_conductor_clearance_m'] > 5.0)
    for k, v in chk['items'].items():
        vals = v if isinstance(v, list) else [v]
        if any(not x.get('ok', True) for x in vals):
            chk['passed'] = False
    return chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene', type=Path)
    ap.add_argument('--margin', type=float, default=700.)
    ap.add_argument('--refresh-osm', action='store_true')
    ap.add_argument('--only', default='bridges,rail,power,misc,highways')
    ap.add_argument('--no-highways', action='store_true', help='skip inferred highway median barriers / guard rails (infra_highways_v1; also TT_INFRA_HIGHWAYS=0)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-ring', action='store_true')
    ap.add_argument('--no-trains', action='store_true')
    ap.add_argument('--train-duration', type=float, default=150., help='train replay length (s) when the scene has no lane traffic')
    ap.add_argument('--train-warmup', type=float, default=400., help='train clock before t = 0 (covers the lane traffic warm-up)')
    ap.add_argument('--output', type=Path, help='write a derived scene (copy of the input + infrastructure_v1) instead of the input scene')
    a = ap.parse_args()
    t0 = time.time(); logs = []

    def log(m):
        logs.append(m); print(m, flush=True)
    path = a.scene.resolve()
    scene = json.loads(path.read_text(encoding='utf-8'))
    from scene_io_v1 import key_hashes, update_scene_keys
    before = key_hashes(scene, ['roads', 'road_surfaces', 'terrain', 'buildings'])
    osm, osm_path = osm_extract(scene, a.margin, a.refresh_osm, log)
    core = scene['surroundings']['core_bounds_m'] if scene.get('surroundings') else [scene['terrain'][k] for k in ('west_m', 'south_m', 'east_m', 'north_m')]
    F = I.Features(osm['elements'], scene['origin'], clip=(core[0] - a.margin, core[1] - a.margin, core[2] + a.margin, core[3] + a.margin))
    log(f'features: {len(F.ways)} ways, {len(F.nodes)} nodes, {len(F.relations)} relations')
    env = I.Env(scene, path, ring=not a.no_ring)
    img = I.Imagery(scene)
    log(f'env ready {time.time() - t0:.1f}s (imagery {"ok %.2f m/px" % img.gsd if img.ok else "missing"}, ring {"ok" if env.ring is not None else "none"})')
    out = I.Out(); only = set(a.only.split(','))
    br = rail = power = misc = highways = {}
    import os
    if a.no_highways or os.environ.get('TT_INFRA_HIGHWAYS', '1') == '0':
        only.discard('highways')
    if 'bridges' in only:
        import infra_bridges_v1 as B
        br = B.generate(F, env, img, out, scene, log)
    if 'rail' in only:
        import infra_rail_v1 as R
        rail = R.generate(F, env, img, out, scene, br.get('ways', {}), log)
        tracks = rail.pop('_tracks', None) or []
        if tracks and not a.no_trains:
            import infra_trains_v1 as TR
            lt = scene.get('lane_traffic_v1') or {}
            dur = float(lt.get('duration_s') or a.train_duration)
            rail['trains'] = TR.generate(out, F, env, scene, tracks, duration=dur, warmup=a.train_warmup, log=log)
    if 'power' in only:
        import infra_power_v1 as P
        power = P.generate(F, env, img, out, scene, log)
    if 'misc' in only:
        import infra_misc_v1 as M
        misc = M.generate(F, env, img, out, scene, br.get('ways', {}), log)
    if 'highways' in only:
        import infra_highways_v1 as H
        highways = H.generate(env, out, scene, br.get('ways', {}), log)
    hide = road_hide(scene, br, out, log) if br else {}
    checks = offline_checks(out, br, rail, power, env)
    counts = out.counts()
    log(f'counts: {json.dumps(counts)}')
    import rolling_stock_v1 as RS
    parts = list(KIT) + RS.part_names()                # rolling stock v1 parts (trains, TIF1 v3)
    rep = dict(scene=scene['name'], generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
               seconds=round(time.time() - t0, 1), osm=dict(file=osm_path.relative_to(ROOT).as_posix(), sha256=sha_file(osm_path),
                                                            elements=len(osm['elements']), provenance=osm['provenance']),
               tag_coverage=tag_coverage(F), counts=counts, bridges=_jsonable(br.get('structures', [])), bridge_conflicts=br.get('conflicts', []), bridge_crossings=_jsonable(br.get('crossings')), bridge_measured=_jsonable(br.get('measured')),
               approach_ramps=_jsonable(br.get('ramps', [])),
               railways=_jsonable(rail), power=_jsonable(power), misc=_jsonable(misc), highways=_jsonable(highways), road_hide=hide, checks=checks,
               skip_buildings=sorted(out.skip_buildings), log=logs)
    target = a.output.resolve() if a.output else path
    stem = target.stem                              # one binary / report per scene file (derived scenes have their own)
    REP_DIR.mkdir(parents=True, exist_ok=True)
    (REP_DIR / f"{stem}.json").write_text(json.dumps(rep, indent=1, default=_default), encoding='utf-8')
    if a.dry_run:
        log('dry run: nothing written to the scene'); return 0
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    tmp = BIN_DIR / f"{stem}.tmp"
    sha, nbytes = out.write(tmp, parts)
    binp = BIN_DIR / f"{stem}_{sha[:12]}.bin"
    tmp.replace(binp)
    for old in BIN_DIR.glob(f"{stem}_*.bin"):
        if old != binp and old.stem[:-13] == stem:
            old.unlink()
    rs = scene.get('road_surfaces') or {}
    key = dict(schema_version=I.SCHEMA, generator='tools/prepare_infrastructure_v1.py', file=binp.relative_to(ROOT).as_posix(), sha256=sha, bytes=nbytes,
               parts={p: (f'/Game/RollingStockV1/SM_RS_{p}.SM_RS_{p}' if p.startswith('rs_') else f'/Game/InfrastructureV1/SM_INF_{p}.SM_INF_{p}') for p in parts},
               roles=list(I.ROLES), classes=list(I.CLASSES),
               road_sections={s: len(rs[s]['triangles']) // 3 for s in SECTIONS if (rs.get(s) or {}).get('triangles')},
               inputs=dict(roads=before['roads'], road_surfaces=before['road_surfaces'], terrain=before['terrain']),
               osm=dict(file=osm_path.relative_to(ROOT).as_posix(), sha256=sha_file(osm_path), kind='infrastructure_extract'),
               level_crossings=[dict(xy=c['xy'], closures=[[a_, b_] for a_, b_, _ in c.get('closures', [])]) for c in getattr(out, 'crossings', [])],
               trains=[dict(id=t['id'], kind=t['kind'], cars=len(t['cars']), length_m=round(t['Lc'], 1), route=t['route'],
                            consist=dict(Counter(t['cars']))) for t in (getattr(out, 'trains', None) or {}).get('trains', [])],
               counts=counts, structures=[dict(id=s['id'], kind=s['kind'], cls=s['cls'], **({'name': s['name']} if s.get('name') else {}),
                                               **({'type': s['type']} if s.get('type') else {}),
                                               **({'height_m': s['height_m']} if s.get('height_m') is not None else {}),
                                               **({k: s[k] for k in ('way', 'partner', 'side', 'median_m') if s.get(k) is not None} if s['cls'] == 'guard_rail' else {})) for s in out.structures],
               report=f"reports/infrastructure_v1/{stem}.json",
               limitations=['Structure types / spans / heights are inferred from OSM tags and generic engineering rules where untagged; not surveyed designs.',
                            'Deck profiles are solved from the DEM, water levels and crossings; bathymetry is the scene bed (synthetic where the DEM had no data).',
                            'Vehicles use the deck through the lane path height remap and deck ContactRoad triangles; crowds stay on the ground layer.',
                            'Colours: imagery over-represented colours of the deck corridor (paint / grey); OSM colour tags; material defaults.'])
    if target != path:
        import shutil
        shutil.copyfile(path, target)
    update_scene_keys(target, {'infrastructure_v1': key}, expect=None)
    after = key_hashes(json.loads(target.read_text(encoding='utf-8')), ['roads', 'road_surfaces', 'terrain', 'buildings'])
    if after != before:
        log('WARNING: scene inputs changed while preparing; re-run')
    log(f'wrote {binp.relative_to(ROOT)} ({nbytes / 1e6:.1f} MB) and scene key infrastructure_v1 -> {target.name} in {time.time() - t0:.1f}s')
    return 0


def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _jsonable(o):
    return json.loads(json.dumps(o, default=_default))


if __name__ == '__main__':
    raise SystemExit(main())
