"""MIT. Demo explorer: build a scene at a GPS point (or a random populated place) with the standard location chain.

    python tools/demo_location_v1.py --latitude LAT --longitude LON --name NAME [--radius 400]
    python tools/demo_location_v1.py --random --name NAME [--seed N]

Used by the in-game "Random location" / "Update scene here" buttons (Source/TruthTracks/TruthExplore.cpp). Writes
data/preparation/<name>.status.json ({state, message, scene, latitude, longitude, step, steps}) after every step and
the final scene path in 'scene' when state == 'complete'. Nothing here names a place: random points are drawn uniformly
from the 170k GeoNames populated places (data/geo/geonames_cities1000_v1, tools/build_settlements_v1.py) and moved up
to 250 m from the listed point.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent  # this tool's own directory (benchmark snapshots run a frozen copy)
sys.path.insert(0, str(TOOLS))


class Status:
    def __init__(self, name, steps):
        self.path = ROOT / 'data/preparation' / (name + '.status.json'); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.doc = {'state': 'preparing', 'message': '', 'step': 0, 'steps': steps, 'started_unix_s': time.time()}

    def __call__(self, message, state='preparing', **extra):
        self.doc.update(extra, state=state, message=message, updated_unix_s=time.time())
        if state == 'complete':
            self.doc['progress'] = 1.0
        f, el = self.doc.get('progress'), time.time() - self.doc['started_unix_s']
        self.doc['elapsed_s'] = round(el)
        self.doc['remaining_s'] = round(el * (1 - f) / f) if f and f > .03 and state == 'preparing' else None
        tmp = self.path.with_suffix('.tmp'); tmp.write_text(json.dumps(self.doc), encoding='utf-8')
        for _ in range(20):
            try:
                tmp.replace(self.path); break
            except PermissionError:  # the game may be reading it
                time.sleep(.05)
        print(json.dumps({k: self.doc.get(k) for k in ('state', 'step', 'message')}), flush=True)


def random_place(rng, status):
    """A uniformly random populated place (GeoNames cities1000, population >= 1000) moved up to 250 m from its point."""
    import gzip
    from country_lookup_v1 import country_info
    rows = json.loads(gzip.open(ROOT / 'data/geo/geonames_cities1000_v1/settlements.json.gz').read())
    lat, lon, pop, name, cc = rows[rng.randrange(len(rows))]
    d, bearing = 250 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
    lat += math.degrees(d * math.cos(bearing) / 6371000); lon += math.degrees(d * math.sin(bearing) / (6371000 * math.cos(math.radians(lat))))
    info = country_info(lat, lon) or {}
    return lat, lon, name, info.get('name') or cc


# (label, essential, command builder). Order follows docs/SCENERY_OVERHAUL_V3.md: location (incl. ecology + imagery
# de-ghost) -> V3 classes / buildings -> structures / industrial -> lanes + traffic -> street ground / furniture ->
# removed-object placement -> crowd (bound to the final scene hash, so last) -> wildlife. A non-essential step that fails
# leaves the previous scene file as the result.
STEPS = [
    ('Classes, trees and buildings (V3 chain)', 'run_location_v3_chain.py', lambda s: [str(s)], '_classes_v3'),
    ('Building structures', 'building_structures_v1.py', lambda s: [str(s)], None),
    ('Industrial sites', 'prepare_industrial_v1.py', lambda s: [str(s)], None),
    ('Ports (terminals, cranes, docked ships)', 'prepare_port_v1.py', lambda s: [str(s)], None),   # TT_PORTS=0 skips (docs/PORT_V1.md)
    ('Building appearance coverage', 'appearance_coverage_v1.py', lambda s: [str(s)], None),   # parts / relations added after the appearance steps
    # --keep-elevated: bridge / viaduct roads stay in the lane network (vehicles ride the infrastructure deck natively)
    ('Lanes, signals and traffic', 'prepare_lanes_v1.py', lambda s: [str(s), '--hour', '%.1f' % LOCAL_HOUR[0], '--keep-elevated',
                                                               '--duration', '%g' % TRAFFIC_S] + traffic_args(s), '_lanes_v1'),
    ('Street ground', 'prepare_street_ground_v1.py', lambda s: [str(s)], None),
    ('Street furniture', 'prepare_street_furniture_v1.py', lambda s: [str(s), '--network'], None),
    # street surfaces in the surrounding-building ring (display only; after street ground, which rewrites its layer list)
    ('Surrounding street surfaces', 'ring_streets_v1.py', lambda s: [str(s)], None),
    ('Removed-object placement', 'place_removed_objects_v1.py', lambda s: [str(s)], None),
    # Bridges, railways (+ trains), power lines and other large mapped structures (docs/INFRASTRUCTURE_V1.md): after the
    # roads are final, before the crowd (bridge footways join its walk graph). Deck heights from open lidar where it exists.
    ('Measured bridge decks (open lidar)', 'prepare_deck_surface_v1.py', lambda s: [str(s)], None),
    ('Bridges, railways and power lines', 'prepare_infrastructure_v1.py', lambda s: [str(s)], None),
    # Generic detail layers that hand-built scenes carried but the demo build skipped (2026-11-17 audit)
    ('Trails, fences and walls', 'prepare_trails_barriers_v1.py', lambda s: [str(s), '--network'], None),   # docs/TRAILS_BARRIERS_V1.md
    ('Roof overhangs', 'prepare_roof_overhangs_v1.py', lambda s: [str(s)], None),
    ('Forest floor', 'prepare_forest_floor_v1.py', lambda s: [str(s)], None),                           # docs/FOREST_FLOOR_V1.md
    ('Forest understory', 'prepare_understory_v2.py', lambda s: [str(s)], None),
    ('Solid shrub and fern meshes', 'prepare_veg_opaque_v3.py', lambda s: [str(s)], None),             # docs/SCENERY_OVERHAUL_V3.md
    # the game rejects a scene whose synthetic lake bed no longer matches the terrain (changed by later steps), and refuses
    # to start a run when deadwood / inland water / lake wetness are stale against the rendered terrain: set the bed aside
    # and regenerate those layers here, after every terrain-changing step
    ('Lake bed and terrain binding check', 'lake_bed_guard_v1.py', lambda s: [str(s)], None),
    # Distant low-poly buildings + raised roads / towers / tanks beyond the collar (never fails the build; TTNoFarBlocks hides it).
    # Before the crowd and wildlife: both are bound to the final scene hash (a later scene edit made the game reject the crowd).
    ('Distant buildings and infrastructure', 'far_blocks_v1.py', lambda s: [str(s), '--radius-km', '9.5', '--best-effort'], None),
    ('People (crowd navigation)', 'prepare_crowd_v1.py', lambda s: [s.stem, '--fetch-pois'], None),
    ('Wildlife', 'prepare_wildlife_v1.py', lambda s: [s.stem], None),
]
LOCAL_HOUR = [12.0]
# Moving road traffic (tools/lane_traffic_v1.py) is a single-threaded Python agent simulation whose cost grows with the
# vehicle count: a dense downtown core (~340-440 vehicles) spends 30-40 min in this step vs ~4 min for a ~40-200 vehicle
# scene. Demo builds of large cities (more mapped roads in the core than CITY_ROADS) therefore skip the traffic
# simulation (lanes, markings and signals are still prepared; no road-wear overlay, which comes from the traffic step).
# In the game the panel's ground-vehicle count then drives the simple per-road traffic (0 = none).
# --traffic on / off overrides the rule.
TRAFFIC = ['auto']
CITY_ROADS = 300
TRAFFIC_S = 30.   # recorded traffic schedule of demo builds (the demo loops on it); datasets prepare their own longer ones


def traffic_args(scene_path):
    mode = TRAFFIC[0]
    if mode == 'auto':
        try:
            roads = len(json.loads(Path(scene_path).read_text(encoding='utf-8')).get('roads', []))
        except (OSError, ValueError):
            roads = 0
        mode = 'off' if roads > CITY_ROADS else 'on'
        print('traffic %s: %d mapped roads in the core (large-city limit %d)' % (mode, roads, CITY_ROADS), flush=True)
    return ['--no-traffic'] if mode == 'off' else []
FEATURES = {'radius_km': 2.0, 'budget': 'standard'}  # surrounding-building collar; --feature-radius-km / --feature-budget city widen it
TOTAL = [len(STEPS) + 1]  # steps shown to the user (world-only runs fewer)
WORLD_SKIP = {'prepare_lanes_v1.py', 'place_removed_objects_v1.py', 'prepare_crowd_v1.py', 'prepare_wildlife_v1.py'}
STEP_TIMEOUT_S = 5400
# share of a typical build's wall time per stage (benchmarks): location, V3 chain, then the dynamic-asset steps
STAGE_SHARE = {'world': (.8, .2, 0.), 'full': (.6, .15, .25)}
STAGE = [STAGE_SHARE['world']]


def progress_of(path):
    try:
        return float(json.loads(Path(path).read_text(encoding='utf-8')).get('fraction', 0.))
    except (OSError, ValueError, TypeError):
        return 0.


def run_step(command, status, label, log, on_wait=None, env=None):
    from speedlog_v1 import SpeedLog
    speed, trace = SpeedLog.from_env(), os.environ.get('TT_SCENE_TRACE')
    log.write('\n==== %s: %s\n' % (label, ' '.join(command))); log.flush()
    tool = Path(command[0]).name; sub = tool == 'run_location_v3_chain.py'  # the V3 chain logs its own steps
    target = next((Path(c) for c in command[1:] if c.endswith('.json')), None)
    before = {}
    if trace and not sub and target and target.exists():
        from scene_io_v1 import key_hashes
        before = key_hashes(json.loads(target.read_bytes()))
    runner = ([str(TOOLS / 'scene_trace_v1.py'), trace] if trace and not sub else []) + ([] if sub else [str(TOOLS / 'perf_shim_v1.py')])
    t = time.time()
    with speed.step(tool, label, 'chain' if sub else 'post') if speed else open(os.devnull) as rec:
        p = subprocess.Popen([sys.executable, *runner, *command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        deadline = time.time() + STEP_TIMEOUT_S
        while True:
            try:
                p.wait(timeout=1); break
            except subprocess.TimeoutExpired:
                if time.time() > deadline:
                    p.kill(); p.wait(); break
                if on_wait:
                    on_wait()
        if speed:
            rec['exit'] = p.returncode
    if trace and not sub and target and target.exists():
        from scene_io_v1 import key_hashes
        after = key_hashes(json.loads(target.read_bytes()))
        with open(trace, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps({'tool': tool, 'writes': sorted(k for k in after if after[k] != before.get(k)), 'removes': sorted(k for k in before if k not in after)}) + chr(10))
    log.write('==== exit %s after %.0f s\n' % (p.returncode, time.time() - t)); log.flush()
    return p.returncode


def location_command(name, lat, lon, radius, context_km, utc, deghost='core'):
    """The demo's location build (also what tools/demo_prefetch_v1.py warms the caches for, with --prefetch-only)."""
    return [str(TOOLS / 'prepare_location.py'), '--name', name + '_loc', '--latitude', '%.8f' % lat, '--longitude', '%.8f' % lon,
            '--radius', '%.1f' % radius, '--context-radius-km', str(context_km), '--feature-radius-km', str(min(FEATURES['radius_km'], context_km - .5)) if context_km else '0', '--utc', utc,
            '--generated-lakebeds', '--wet-banks', '--building-diversity', '--wall-appearance', '--roof-appearance', '--deghost', deghost] + \
        ([] if FEATURES['budget'] == 'standard' else ['--feature-budget', FEATURES['budget']])


TRANSIENT = ('urllib.error.HTTPError: HTTP Error 5', 'urllib.error.URLError', 'TimeoutError', 'timed out', 'ConnectionResetError',
             'RemoteDisconnected', 'IncompleteRead', 'HTTP Error 429', 'ConnectionAbortedError')


def transient_failure(name):
    """Did the last location attempt fail on a network error (the tail of its log)?"""
    try:
        with open(ROOT / 'data/preparation' / (name + '_loc.log'), 'rb') as fh:
            fh.seek(0, 2); fh.seek(max(0, fh.tell() - 6000))
            tail = fh.read().decode('utf-8', 'replace')
    except OSError:
        return False
    return any(t in tail for t in TRANSIENT)


def prepare_location(name, lat, lon, radius, context_km, utc, status, log, deghost='core'):
    sub = ROOT / 'data/preparation' / (name + '_loc.status.json')
    cmd = location_command(name, lat, lon, radius, context_km, utc, deghost)
    status('Step 1/%d: location data' % (TOTAL[0]), step=1)
    log.write('\n==== prepare_location context %s km\n' % context_km); log.flush()
    pf = ROOT / 'data/preparation' / (name + '_loc.progress.json'); pf.unlink(missing_ok=True)
    env = dict(os.environ, TT_PROGRESS_FILE=str(pf))
    t = time.time(); p = subprocess.Popen([sys.executable, *cmd], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    last = msg = ''; shown = 0.
    while True:
        done = p.poll() is not None
        try:
            msg = json.loads(sub.read_text(encoding='utf-8')).get('message', '')
        except (OSError, ValueError):
            pass
        if done:
            return p.returncode, msg
        if msg and (msg != last or time.time() - shown >= 1):  # at least once a second: the loading view never looks frozen
            last = msg; shown = time.time()
            status('Step 1/%d: %s (%.0f min)' % (TOTAL[0], msg[:160], (time.time() - t) / 60), step=1, stage='Location data',
                   progress=round(STAGE[0][0] * progress_of(pf), 4))
        try:
            p.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            pass


def run_chain(args, lat, lon, status, allow_no_ring=True):
    import datetime as dt
    utc = args.utc or dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    LOCAL_HOUR[0] = (dt.datetime.fromisoformat(utc.replace('Z', '+00:00')).hour + lon / 15) % 24
    # without de-ghosting there are no removed objects to replace with 3D ones
    steps = [st for st in STEPS if not (args.world_only and st[1] in WORLD_SKIP) and not (args.deghost == 'off' and st[1] == 'place_removed_objects_v1.py')]
    TOTAL[0] = len(steps) + 1
    STAGE[0] = STAGE_SHARE['world' if args.world_only else 'full']
    name = args.name
    log = (ROOT / 'data/preparation' / (name + '.chain.log')).open('w', encoding='utf-8')
    # 1. Location: terrain, imagery (+ de-ghost), OSM, ecology, buildings; it reports its own sub-steps. The 10 km distant
    # scenery needs cloud-free imagery over a large area, which some regions / seasons do not have: retry with a smaller
    # distant ring. Without any ring the V3 classes / trees / buildings chain cannot run (it needs the surroundings), so a
    # random pick moves to another place first and only its last attempt accepts a ring-less scene.
    t = time.time()
    rings = (10, 4, 2) + ((0,) if allow_no_ring else ())
    for k, context_km in enumerate(rings):
        code, msg = prepare_location(name, lat, lon, args.radius, context_km, utc, status, log, args.deghost)
        if code and transient_failure(name):
            # a service hiccup (HTTP 5xx / timeout / reset) is not a reason for a smaller distant ring: same ring once more
            # (downloads that succeeded are cached)
            status('Step 1/%d: %s; network error, retrying the same %s km ring' % (TOTAL[0], msg[:160], context_km), step=1)
            code, msg = prepare_location(name, lat, lon, args.radius, context_km, utc, status, log, args.deghost)
        if code == 0:
            break
        if k + 1 < len(rings):
            status('Step 1/%d: %s; retrying with %s' % (TOTAL[0], msg[:200], 'a %d km distant ring' % rings[k + 1] if rings[k + 1] else 'no distant ring'), step=1)
    if code:
        raise RuntimeError('Location preparation failed: ' + (msg or 'see data/preparation/%s_loc.log' % name))
    scene = ROOT / 'data/scenes' / (name + '_loc.json'); done = [{'step': 'prepare_location', 'seconds': round(time.time() - t)}]
    merged = set()  # in-place steps right after the V3 chain run inside its dependency graph (run_location_v3_chain --then)
    for i, (label, tool, build, suffix) in enumerate(steps, start=2):
        if tool in merged:
            done.append({'step': tool, 'exit': 0, 'seconds': 0, 'in': 'run_location_v3_chain.py'}); continue
        status('Step %d/%d: %s' % (i, TOTAL[0], label), step=i)
        extra = []
        if tool == 'run_location_v3_chain.py' and os.environ.get('TT_BUILD_GRAPH', '1') != '0' and not os.environ.get('TT_SCENE_TRACE'):
            v3 = scene.with_name(scene.stem + suffix + '.json')
            for _, then_tool, then_build, then_suffix in steps[i - 1:]:
                argv = then_build(v3)
                if then_suffix or argv[:1] != [str(v3)]:
                    break
                extra += ['--then', ' '.join([then_tool, *argv[1:]])]; merged.add(then_tool)
        loc, v3, post = STAGE[0]; posts = max(1, len(steps) - 1)
        base = loc + (v3 if i > 2 else 0) + post * max(0, i - 3) / posts; share = v3 if i == 2 else post / posts
        status('Step %d/%d: %s' % (i, TOTAL[0], label), step=i, stage=label, progress=round(base, 4))
        pf = ROOT / 'data/preparation' / (name + '_step%d.progress.json' % i); pf.unlink(missing_ok=True)
        tick = lambda i=i, label=label, base=base, share=share, pf=pf: status('Step %d/%d: %s' % (i, TOTAL[0], label), step=i, stage=label,
                                                                              progress=round(base + share * progress_of(pf), 4))
        t = time.time(); code = run_step([str(TOOLS / tool), *build(scene), *extra], status, label, log, on_wait=tick,
                                         env=dict(os.environ, TT_PROGRESS_FILE=str(pf)))
        if extra and code == 0:  # the chain report records each merged step's own exit (only right after the V3 chain step)
            report = ROOT / 'reports' / (scene.stem + '_v3_chain.json')
            failed = {Path(r['cmd'][0]).name for r in json.loads(report.read_text(encoding='utf-8')).get('then', []) if r['exit']}
            for _, then_tool, _, _ in steps[i - 1:]:
                if then_tool in failed:
                    status('Step %d/%d: %s failed; continuing with the previous scene' % (i, TOTAL[0], then_tool), step=i)
        done.append({'step': tool, 'exit': code, 'seconds': round(time.time() - t)})
        out = scene.with_name(scene.stem + suffix + '.json') if suffix else scene
        if code == 0 and out.exists():
            scene = out
        elif suffix:  # a scene-producing step failed: later steps would run on an incomplete base
            status('Step %d/%d: %s failed (exit %s); continuing with the previous scene' % (i, TOTAL[0], label, code), step=i)
    (ROOT / 'reports' / ('demo_location_' + name + '.json')).write_text(json.dumps({'latitude': lat, 'longitude': lon, 'utc': utc, 'scene': scene.relative_to(ROOT).as_posix(), 'steps': done}, indent=1), encoding='utf-8')
    return scene


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--name', required=True); a.add_argument('--latitude', type=float); a.add_argument('--longitude', type=float)
    a.add_argument('--random', action='store_true'); a.add_argument('--seed', type=int)
    a.add_argument('--radius', type=float, default=400); a.add_argument('--utc')
    a.add_argument('--deghost', choices=('off', 'core', 'all'), default='core', help='remove photographed vehicles from the imagery: off, '
                   'core area (default), or also the surrounding rings (slow on dense places); the demo window passes off unless asked')
    a.add_argument('--world-only', action='store_true', help='scenery only: skip lanes / traffic, removed-object placement, crowd and wildlife')
    a.add_argument('--feature-radius-km', type=float, default=2.0, help='surrounding-building collar radius (1-5 km, within the distant ring)')
    a.add_argument('--feature-budget', choices=('standard', 'city'), default='standard', help='city: 4x collar display budget for wide flyovers of dense downtowns')
    a.add_argument('--traffic', choices=('auto', 'on', 'off'), default='auto', help='moving road traffic: auto skips it for '
                   'large cities (more than %d mapped roads in the core; slow single-threaded simulation)' % CITY_ROADS)
    args = a.parse_args()
    TRAFFIC[0] = args.traffic
    if not 1 <= args.feature_radius_km <= 5:
        a.error('--feature-radius-km must be 1-5')
    FEATURES.update(radius_km=args.feature_radius_km, budget=args.feature_budget)
    # De-ghosting picks its device itself: CUDA when no Unreal process (e.g. the demo game) holds the GPU, else CPU
    # (tools/imagery_deghost_v1.gpu_free).
    status = Status(args.name, TOTAL[0])
    try:
        import demo_prefetch_v1  # a build has priority over any background cache warm-up (network, CPU)
        demo_prefetch_v1.stop()
    except Exception:
        pass
    try:
        rng = random.Random(args.seed)
        for attempt in range(3 if args.random else 1):
            if args.random:
                lat, lon, place, country = random_place(rng, status)
                where = '%s%s (%.5f, %.5f)' % (place + ', ' if place else '', country, lat, lon)
                status('Random location: ' + where, latitude=lat, longitude=lon, place=place, country=country)
            else:
                lat, lon = args.latitude, args.longitude
                if lat is None or lon is None or not (abs(lat) <= 85 and abs(lon) <= 180):
                    raise RuntimeError('Need --latitude/--longitude within +-85 / +-180, or --random')
                where = '%.5f, %.5f' % (lat, lon)
                status('Building scene at ' + where, latitude=lat, longitude=lon)
            try:
                scene = run_chain(args, lat, lon, status, allow_no_ring=not args.random or attempt == 2)
                break
            except RuntimeError as error:  # open data unavailable here: a random pick tries another place
                if not args.random or attempt == 2:
                    raise
                status('%s; picking another random place' % str(error)[:300])
        status('Scene ready: %s. %s' % (where, scene.stem), state='complete', scene=scene.relative_to(ROOT).as_posix())
        if os.environ.get('TT_DEMO_PREFETCH', '1') != '0' and not os.environ.get('TT_SPEEDLOG'):
            try:  # warm the caches around this place while the user looks at it (stopped by the next build)
                import demo_prefetch_v1
                demo_prefetch_v1.start(lat, lon, args.radius, args.utc)
            except Exception:
                pass
    except Exception as error:
        status(str(error)[:600], state='failed')
        raise SystemExit(1)


if __name__ == '__main__':
    main()
