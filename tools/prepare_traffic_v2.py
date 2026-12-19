"""MIT. Traffic v2 on a lanes_v1 scene: steady-state lane traffic, parked vehicles, bus stops, road wear overlays.

    prepare_traffic_v2.py data/scenes/<parent>_lanes_v1.json [--output ...] [--in-place] [--seed 7] [--hour 17]
                          [--duration 150] [--warmup 360] [--vehicles N | --density-scale 1.0] [--no-wear]

tools/prepare_lanes_v1.py calls apply() directly, so freshly prepared lanes_v1 scenes already carry traffic v2. This CLI
re-runs only the traffic v2 stage on an existing lanes_v1 scene (a new <stem>_traffic_v2.json unless --in-place).
Scene keys written:
  * lane_traffic_v1  - TTL1 per-trip schedules (same native format), simulated with a warm-up before the recording clock
                       (steady state at t = 0, audited), regional vehicle mix bound to ground_catalog_v2 (path + sha256),
                       interior trip ends at service-way accesses, bus-stop dwells, parked vehicles (static trips).
  * traffic_signals_v1 - unchanged semantics (dataset seconds from recording start); the controller clock does not
                       depend on the warm-up, so the timelines stay identical to a lanes_v1 parent.
  * road_wear_v2     - wheel paths, oil stains, patches, manholes conformed to the asphalt (tools/road_wear_v2.py).
  * road_appearance_v2 - material selection for native road surfaces (asphalt v2, worn retroreflective paint).
Everything is derived from the scene's OSM data and documented priors; nothing is location-specific.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from lane_network_v1 import Network  # noqa: E402
import lane_traffic_v1 as LT  # noqa: E402

APPEARANCE = {'version': 1, 'asphalt': '/Game/Materials/Traffic2/M_RoadAsphaltV2',
              'paint': '/Game/Materials/Traffic2/M_RoadPaintV2',
              'wear': {'wheel_paths': '/Game/Materials/Traffic2/M_RoadWheelPathV2', 'stains': '/Game/Materials/Traffic2/M_RoadStainV2',
                       'patches': '/Game/Materials/Traffic2/M_RoadPatchV2', 'manholes': '/Game/Materials/Traffic2/M_RoadManholeV2'},
              'source': 'tools/author_road_appearance_v2.py (original procedural materials over CC0 Poly Haven / ambientCG asphalt scans)'}


def canonical(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def scene_koppen(scene):
    """Majority Koppen-Geiger class of the scene's ecology grid (None if unavailable)."""
    try:
        e = scene.get('ecology', {})
        grid = json.loads((ROOT / e['file']).read_text())['grid']
        vals = [c for row in grid['classes'] for c in row if c != grid.get('nodata', 0)]
        return max(set(vals), key=vals.count) if vals else None
    except (KeyError, OSError, ValueError, TypeError):
        return None


def add_appearance(binary, scene, result, seed):
    """Per-vehicle appearance randomizer (tools/vehicle_appearance_v2.py), recorded in the scene key and applied natively."""
    from vehicle_appearance_v2 import appearance, SOURCE
    o = scene['origin']
    try:
        from country_lookup_v1 import country_code
        country = country_code(o['latitude'], o['longitude'])
    except (ImportError, OSError, ValueError):
        country = None
    mix = getattr(result['sim'], 'mix', None) or {}
    region = mix.get('region', 'default')
    era = {}
    try:
        cat = json.loads((ROOT / binary.get('ground_catalog', 'data/assets/vehicles/ground_catalog_v2.json')).read_text())['models']
        era = {k: (r.get('era'), r.get('body_type')) for k, r in cat.items()}
    except (OSError, ValueError, KeyError):
        pass
    koppen = scene_koppen(scene)
    for row in binary['vehicles']:
        e, body = era.get(row['model_id'], (None, None))
        row['appearance'] = appearance(row['id'] + '/' + row['model_id'], row.get('body_type') or body or 'sedan', e, region, country, koppen, seed)
    binary['appearance_v2'] = {'source': SOURCE, 'region': region, 'country': country, 'koppen_class': koppen,
                               'scope': 'Deterministic per vehicle (seed, vehicle id, model); applied natively to paint/glass/rim slots'}


def apply(scene, net, conv, out_stem, seed=7, duration=150., warmup=LT.WARMUP_S, vehicles=None, density_scale=1.,
          hour=17., wear=True, log=print, traffic_v3=False):
    """Run traffic v2 on `scene` (modified in place); returns a report dict. traffic_v3 (tools/prepare_traffic_v3.py):
    catalogue v3 two-wheelers with riders, steering-side mirroring, turn-signal intervals."""
    report = {}
    warmup = LT.WARMUP_S if warmup is None else warmup
    result = LT.simulate(net, scene, conv, seed=seed, duration=duration, warmup=warmup, vehicles=vehicles,
                         density_scale=density_scale, hour=hour, log=log, **({'traffic_v3': traffic_v3} if traffic_v3 else {}))
    binary = LT.write_binary(result, out_stem)
    binary['model_revision'] = ('traffic_v3_vehicles_v4' if traffic_v3 == 'v4' else 'traffic_v3') if traffic_v3 else 'traffic_v2'
    add_appearance(binary, scene, result, seed)
    binary['signal_clock'] = {'controller_time_s': f'dataset t + {LT.SIGNAL_EPOCH_S:g}', 'epoch_s': LT.SIGNAL_EPOCH_S,
                              'scope': 'Signal controllers run on the dataset clock; the warm-up length does not shift them'}
    binary['steady_state'] = result['sim'].stats.get('steady_state', {})
    old_signals = scene.get('traffic_signals_v1')
    scene['lane_traffic_v1'] = binary
    signals = LT.signal_timelines(net, duration)
    report['traffic_signals_identical_to_previous'] = old_signals is not None and canonical(signals) == canonical(old_signals)
    scene['traffic_signals_v1'] = signals
    if getattr(result['sim'], 'ped_crossings', None) is not None:
        scene['pedestrian_crossings_v1'] = LT.pedestrian_crossings_key(result['sim'], duration)   # crowds v4 yield windows
    if wear and scene.get('road_surfaces', {}).get('asphalt', {}).get('vertices'):
        from road_wear_v2 import build
        try:
            from osm_street_furniture_v1 import local_nodes
            furniture = local_nodes(scene)
        except (OSError, ValueError, KeyError):
            furniture = None
        t = time.time()
        scene['road_wear_v2'] = build(net, scene, furniture, seed)
        report['road_wear'] = scene['road_wear_v2']['audit']
        log('road wear', round(time.time() - t, 1), 's', json.dumps(report['road_wear']))
        scene['road_appearance_v2'] = APPEARANCE
    scene['traffic_v2'] = {'version': 1, 'source': 'tools/prepare_traffic_v2.py', 'warmup_s': warmup,
                           'limitations': ['Synthetic boundary/interior demand and turning shares (no counts/OD matrix)',
                                           'Signal plans inferred (fixed time), not measured controller programs',
                                           'Parked vehicles only where OSM parking tags exist; bus stops only where mapped',
                                           'Road wear patches and unmapped manholes are seeded priors']}
    report['traffic'] = {k: v for k, v in binary.items() if k not in ('vehicles', 'signals')}
    report['steady_state_series'] = getattr(result['sim'], 'steady_series', [])
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path); p.add_argument('--output', type=Path); p.add_argument('--in-place', action='store_true')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--vehicles', type=int); p.add_argument('--density-scale', type=float, default=1.0)
    p.add_argument('--hour', type=float, default=17.0)
    p.add_argument('--duration', type=float, default=150.0)
    p.add_argument('--warmup', type=float, default=LT.WARMUP_S)
    p.add_argument('--no-wear', action='store_true')
    a = p.parse_args()
    t0 = time.time()
    parent_bytes = a.scene.read_bytes()
    scene = json.loads(parent_bytes.decode('utf-8'))
    from scene_io_v1 import key_hashes, write_changed_keys
    before = key_hashes(scene)
    if 'lanes_v1' not in scene:
        raise SystemExit('Parent must be a lanes_v1 scene (tools/prepare_lanes_v1.py)')
    out = a.scene if a.in_place else (a.output or a.scene.with_name(a.scene.stem + '_traffic_v2.json'))
    conv = scene['lanes_v1']['conventions']
    net = Network(scene, conv, seed=a.seed)
    log = lambda *x: print('[traffic_v2]', *x, flush=True)  # noqa: E731
    old_file = scene.get('lane_traffic_v1', {}).get('file')
    report = {'schema_version': 1, 'tool': 'tools/prepare_traffic_v2.py', 'parent_scene': a.scene.name,
              'parent_sha256': hashlib.sha256(parent_bytes).hexdigest(), 'network_audit': net.audit}
    report.update(apply(scene, net, conv, out.stem, a.seed, a.duration, a.warmup, a.vehicles, a.density_scale, a.hour,
                        not a.no_wear, log))
    if not a.in_place:
        scene['traffic_v2']['parent_scene'] = a.scene.name; scene['traffic_v2']['parent_sha256'] = report['parent_sha256']
    report['seconds'] = round(time.time() - t0, 1)
    if a.in_place:   # key-scoped write: other tools may edit other keys of the same scene meanwhile
        report['written_keys'] = write_changed_keys(out, scene, before, inputs=('roads', 'lanes_v1', 'road_surfaces', 'connected_junction_surfaces'))
    else:
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
        tmp.replace(out)
    if a.in_place and old_file and old_file != scene['lane_traffic_v1']['file'] and (ROOT / old_file).is_file():
        (ROOT / old_file).unlink()
    rep = ROOT / 'reports/traffic' / f'traffic2_{out.stem}.json'
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(report, indent=1))
    t = report['traffic']
    log('wrote', out, 'report', rep, 'in', report['seconds'], 's; audit passed', t['audit']['passed'],
        'steady state', t['steady_state'].get('passed'), 'signals identical', report['traffic_signals_identical_to_previous'])
    if not a.no_wear:   # street surfaces v2 sidecar (lane-centre drips; re-run by prepare_street_ground_v1 after resurfacing)
        try:
            import road_wear_v3
            road_wear_v3.main([out])
        except Exception as error:  # optional layer
            log('road_wear_v3 skipped:', repr(error))


if __name__ == '__main__':
    main()
