"""MIT. Traffic v3 on a lanes_v1 scene: traffic v2 (steady-state lanes, parking, wear) plus two-wheelers with seated
riders, steering-side (RHD/LHD) mirroring and turn-signal intervals. Generic: everything comes from the scene origin
(Natural Earth country -> two-wheeler share / region), the lanes_v1 driving side and the hash-bound catalogue.

    .venv/Scripts/python.exe tools/prepare_traffic_v3.py data/scenes/<parent>_lanes_v1.json [--output ...] [--in-place]
                             [--seed 7] [--hour 17] [--duration 150] [--warmup 360] [--vehicles N | --density-scale 1]

Writes <stem>_traffic_v3.json (unless --in-place) and reports/traffic/traffic3_<stem>.json. Scene keys:
  * lane_traffic_v1 (same TTL1 binary format, version 1): model_revision 'traffic_v3', ground_catalog
    data/assets/vehicles/ground_catalog_v3.json (+ sha256), vehicle_mix.two_wheelers (share, basis, PCU factor);
    per vehicle row: lamps {indicator: [[t_on, t_off, 'left'|'right'], ...], reverse: [], hazard: []} in dataset
    seconds, steering_mirror (LHD/RHD rig mirrored into the local convention), rider {stature_m, palette, helmet} for
    two-wheelers. Existing lanes_v1 / traffic v2 scenes are untouched and load exactly as before.
  * traffic_v3 - provenance, lamp/headlight model and limitations.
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
import prepare_traffic_v2 as T2  # noqa: E402

LIMITATIONS = ['Two-wheelers follow lane centrelines in single file (no lane filtering or side-by-side riding)',
               'Riders are a static seated pose fitted to the catalogue contact anchors (no balance, foot-down or steering motion)',
               'Two-wheeler share and helmet use are country/region priors, not counts',
               'Turn signals from simulated turns/lane changes; no reversing manoeuvres are simulated, so reverse lamps stay off',
               'Mirrored RHD/LHD variants mirror the whole rig (badges/text mirror too)']


def audit_lamps(binary):
    rows = binary['vehicles']; dur = binary['duration_s']
    ind = [e for r in rows for e in r.get('lamps', {}).get('indicator', [])]
    bad = [e for e in ind if not (0 <= e[0] < e[1] <= dur + 1e-6 and e[2] in ('left', 'right'))]
    moving = [r for r in rows if not r.get('parked')]
    two = [r for r in rows if r['class'] == 'motorcycle']
    return {'vehicles': len(rows), 'with_indicator_events': sum(1 for r in rows if r.get('lamps', {}).get('indicator')),
            'indicator_events': len(ind), 'left': sum(1 for e in ind if e[2] == 'left'), 'right': sum(1 for e in ind if e[2] == 'right'),
            'mean_event_s': round(sum(e[1] - e[0] for e in ind) / max(len(ind), 1), 2), 'invalid_events': len(bad),
            'two_wheelers': len(two), 'two_wheeler_share_of_moving': round(len(two) / max(len(moving), 1), 3),
            'riders': sum(1 for r in two if r.get('rider')), 'helmets': sum(1 for r in two if r.get('rider', {}).get('helmet')),
            'steering_mirrored': sum(1 for r in rows if r.get('steering_mirror')), 'passed': not bad}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path); p.add_argument('--output', type=Path); p.add_argument('--in-place', action='store_true')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--vehicles', type=int); p.add_argument('--density-scale', type=float, default=1.0)
    p.add_argument('--hour', type=float, default=17.0)
    p.add_argument('--duration', type=float, default=150.0)
    p.add_argument('--warmup', type=float, default=LT.WARMUP_S)
    p.add_argument('--no-wear', action='store_true')
    p.add_argument('--vehicles-v4', action='store_true', help='vehicles v4 catalogue (ground_catalog_v4.json: service vehicles, kei, more body types)')
    a = p.parse_args()
    t0 = time.time()
    parent_bytes = a.scene.read_bytes()
    scene = json.loads(parent_bytes.decode('utf-8'))
    if 'lanes_v1' not in scene:
        raise SystemExit('Parent must be a lanes_v1 scene (tools/prepare_lanes_v1.py)')
    out = a.scene if a.in_place else (a.output or a.scene.with_name(a.scene.stem + '_traffic_v3.json'))
    conv = scene['lanes_v1']['conventions']
    net = Network(scene, conv, seed=a.seed)
    log = lambda *x: print('[traffic_v3]', *x, flush=True)  # noqa: E731
    report = {'schema_version': 1, 'tool': 'tools/prepare_traffic_v3.py', 'parent_scene': a.scene.name,
              'parent_sha256': hashlib.sha256(parent_bytes).hexdigest(), 'network_audit': net.audit}
    report.update(T2.apply(scene, net, conv, out.stem, a.seed, a.duration, a.warmup, a.vehicles, a.density_scale, a.hour,
                           not a.no_wear, log, traffic_v3='v4' if a.vehicles_v4 else True))
    binary = scene['lane_traffic_v1']
    report['lamps_riders'] = audit_lamps(binary)
    scene['traffic_v3'] = {'version': 1, 'source': 'tools/prepare_traffic_v3.py', 'parent_scene': a.scene.name,
                           'parent_sha256': report['parent_sha256'], 'two_wheelers': binary.get('vehicle_mix', {}).get('two_wheelers'),
                           'lamp_model': {'indicator': 'Turn signals from lane_traffic_v1.vehicles[].lamps.indicator, flashing 1.5 Hz 50 % duty from each '
                                                       'interval start (UN R6/R48 60-120 flashes/min)',
                                          'headlights': 'Low beam emissive + budgeted native spot lights at dusk/night (camera-nearest first)',
                                          'reverse': 'Rigged; no reversing manoeuvres simulated'},
                           'limitations': LIMITATIONS}
    report['seconds'] = round(time.time() - t0, 1)
    if out.exists():
        # re-run over an existing output: write only the keys whose value changed (re-read + atomic replace via
        # tools/scene_io_v1.py), so keys other tools added to the output meanwhile are kept
        from scene_io_v1 import key_hashes, write_changed_keys
        current = json.loads(out.read_text(encoding='utf-8'))
        log('changed keys', write_changed_keys(out, scene, key_hashes(current, [k for k in current if k in scene])))
    else:
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
        tmp.replace(out)
    rep = ROOT / 'reports/traffic' / f'traffic3_{out.stem}.json'
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(report, indent=1))
    t = report['traffic']
    log('wrote', out, 'report', rep, 'in', report['seconds'], 's; audit passed', t['audit']['passed'], 'lamps', json.dumps(report['lamps_riders']))


if __name__ == '__main__':
    main()
