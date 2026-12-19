"""MIT. TruthTracks v1.0 demo runner: one demo spec -> camera path -> (airport ops fleet) -> labelled render -> labels ->
track products -> (SkySat pan, tools/satellite_video_v1.py) -> 4-panel composite + single-panel variants.

    .venv/Scripts/python.exe tools/run_demo_v1.py --demo airport_eye [--quality draft|final] [--spec data/demo_v1/demos_v1.json]
        [--skip-render RUN_DIR] [--no-compose]

Demo specs (data/demo_v1/demos_v1.json) are DATA: scene, POV, rig + rig overrides / focus point, conditions, and which
dynamic layers to enable (lane traffic, crowd, wildlife, airport operations). Nothing here is location-specific.
Camera rigs: every rig of tools/dataset_rigs_v1.py (drone_orbit, drone_flyover, cctv, skysat_video, ...) with an optional
fixed point of interest, plus `static_look` (a fixed camera at position/AGL looking at a target point: CCTV / tripod).
Render: tools/run_dataset_export.py under tools/ue_lock.py (label `demo`); extra native switches the export wrapper does
not expose yet (e.g. -TTWildlife=) are appended to the emitted command. Output: reports/screenshots/progress/
demo_<quality>_<demo>.mp4 (+ variants, sidecar JSON) and Saved/demo_v1/<demo>_<quality>/demo_run.json.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
PY = str(ROOT / '.venv/Scripts/python.exe')


def log(*a):
    print('[demo]', *a, flush=True)


def run(cmd, lock=False, check=True, **kw):
    cmd = [str(c) for c in cmd]
    if lock:
        cmd = [PY, str(ROOT / 'tools/ue_lock.py'), '--label', 'demo', '--'] + cmd
    log(' '.join(cmd)[:600])
    r = subprocess.run(cmd, cwd=ROOT, **kw)
    if check and r.returncode != 0:
        raise RuntimeError(f'command failed ({r.returncode}): {cmd[:4]}')
    return r


def camera_path(spec, q, out):
    import dataset_rigs_v1 as R
    cam = spec['camera']; rig = cam['rig']; duration = q['duration']
    ctx = R.SceneContext(spec['scene'])
    if rig == 'satellite_video_v1':   # SkySat-class stare via the track exporter's satellite tool (orbit + range-scaled proxy)
        sat = out / 'satellite'
        cmd = [PY, ROOT / 'tools/satellite_video_v1.py', 'plan', '--scene', spec['scene'], '--out', sat, '--utc', spec['utc'],
               '--duration', duration, '--fps', q['fps']]
        if cam.get('focus_enu'):
            cmd += ['--target', *cam['focus_enu'][:2]]
        for k in ('off_nadir', 'look_azimuth', 'pass_dir', 'proxy_focal_mm'):
            if k in cam:
                cmd += ['--' + k.replace('_', '-'), cam[k]]
        run(cmd)
        plan = json.loads((sat / 'satellite_plan.json').read_text())
        path = json.loads(Path(plan['camera_path']).read_text())
        q['width'], q['height'] = plan['frame_px']
        camera = dict(model='skysat_video (tools/satellite_video_v1.py)', render_focal_mm_equiv_36=round(plan['render_focal_mm_36'], 4))
        gen = dict(path=path, camera=camera, focus_m=float(plan['proxy']['range_mid_m']), params=dict(satellite_plan=str(sat / 'satellite_plan.json'),
                   core_coverage={k: v for k, v in (plan.get('core_coverage') or {}).items() if k in ('min_fraction', 'fits', 'chosen', 'requested', 'target_shift_m', 'core_size_m', 'margin_m')}))
    elif rig == 'static_look':
        p = np.array(cam['position_enu'][:2], float); t = np.array(cam['target_enu'][:2], float)
        P = np.array([*p, R._ground(ctx, p) + cam.get('agl_m', 5.)]); T = np.array([*t, R._ground(ctx, t) + cam.get('target_agl_m', 2.)])
        yaw, pitch = R.look(P, T)
        keys = [R.key(0., P, yaw, pitch), R.key(duration + R.TAIL_S, P, yaw, pitch)]
        model = R.CAMERAS[cam['camera_model']]; f = float(cam.get('focal_mm', model['focal_mm'][0])); eq = f * 36. / model['sensor_width_mm']
        camera = dict(model=cam['camera_model'], kind=model['kind'], focal_mm=f, focal_mm_equiv_36=round(eq, 3), render_focal_mm_equiv_36=round(eq, 3),
                      hfov_deg=round(math.degrees(2 * math.atan(18 / eq)), 2))
        path = dict(version=2, rig='static_look', generator='tools/run_demo_v1.py', seed=0, duration_s=duration, key_hz=R.KEY_HZ, keys=keys)
        gen = dict(path=path, camera=camera, focus_m=float(np.linalg.norm(T - P)), params=dict(position=P.round(2).tolist(), target=T.round(2).tolist()))
    else:
        if cam.get('focus_enu'):
            fx = [tuple(cam['focus_enu'])]
            ctx.interest_points = lambda rng, n=1, inner=.6: fx
        if cam.get('overrides'):
            R.RIGS[rig] = {**R.RIGS[rig], **cam['overrides']}
        if cam.get('camera_model'):
            R.RIGS[rig] = {**R.RIGS[rig], 'camera_models': [cam['camera_model']]}
        gen = R.generate(ctx, rig, int(cam.get('seed', 1)), duration, attempts=int(cam.get('attempts', 40)))
        if gen.get('failed'):
            raise RuntimeError('camera rig failed: ' + json.dumps(gen)[:800])
    (out / 'camera_path.json').write_text(json.dumps(gen['path'], indent=1) + '\n')
    (out / 'camera.json').write_text(json.dumps({k: v for k, v in gen.items() if k != 'path'}, indent=1, default=float) + '\n')
    return gen


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--demo', required=True); ap.add_argument('--spec', default=str(ROOT / 'data/demo_v1/demos_v1.json'))
    ap.add_argument('--quality', default='draft'); ap.add_argument('--skip-render', type=Path); ap.add_argument('--no-compose', action='store_true')
    ap.add_argument('--label', help='output name suffix (default: quality)')
    ap.add_argument('--no-wildlife', action='store_true', help='ignore the spec wildlife layer (e.g. assets not imported yet)')
    a = ap.parse_args()
    specs = json.loads(Path(a.spec).read_text(encoding='utf-8'))
    spec = specs['demos'][a.demo]; q = {**specs['quality'][a.quality], **spec.get('quality', {}).get(a.quality, {})}
    tag = a.label or a.quality
    out = ROOT / 'Saved/demo_v1' / f'{a.demo}_{tag}'; out.mkdir(parents=True, exist_ok=True)
    record = dict(demo=a.demo, quality=a.quality, spec=spec, settings=q, started_unix_s=time.time())
    run_dir = a.skip_render
    if run_dir is None:
        gen = camera_path(spec, q, out); record['camera'] = {k: v for k, v in gen.items() if k != 'path'}
        scene = spec['scene']; seed = int(spec.get('seed', 42)); utc = spec['utc']
        args = [PY, ROOT / 'tools/run_dataset_export.py', '--scene', scene, '--runtime', '--duration', q['duration'], '--fps', q['fps'],
                '--samples', q['samples'], '--width', q['width'], '--height', q['height'], '--count', '1' if spec.get('lane_traffic') else '0',
                '--utc', utc, '--focal-length', gen['camera']['render_focal_mm_equiv_36'], '--focus-distance', round(gen['focus_m'], 3),
                '--camera-path', out / 'camera_path.json', '--labels', '--stable-render-sampling', '--ground-paint', 'Varied',
                '--timeout', q.get('timeout', 3000), '--report', out / 'export_report.json']
        for k, v in spec.get('export_args', {}).items():
            args += ['--' + k] + ([] if v is True else [v])
        crowd = spec.get('crowd')
        if crowd == 'auto':
            crowd = f'data/crowds/{scene}_crowd_v1.json'
        if crowd and (ROOT / crowd).exists():
            args += ['--crowd', crowd, '--crowd-seed', str(seed), '--crowd-time-of-day', '1']
            if spec.get('crowd_count'):
                args += ['--crowd-count', spec['crowd_count']]
        ops = spec.get('airport_ops')
        if ops is not None:
            fleet = out / 'fleet'
            cmd = [PY, ROOT / 'tools/prepare_airport_ops_v1.py', '--scene', ROOT / 'data/scenes' / f'{scene}.json', '--output', fleet,
                   '--duration', float(q['duration']) + 2., '--seed', seed, '--utc', utc]
            for k, v in ops.items():
                cmd += ['--' + k] + ([str(x) for x in v] if isinstance(v, list) else [v])
            run(cmd)
            args += ['--fleet', fleet / 'manifest.json']
            m = json.loads((fleet / 'manifest.json').read_text())
            if m['static_water']:
                args += ['--static-water']
        elif spec.get('static_water', True):
            args += ['--static-water']
        extra = list(spec.get('native_args', []))
        wl = None if a.no_wildlife else spec.get('wildlife')
        if wl == 'auto':
            wl = f'data/wildlife/{scene}_wildlife_v1.json'
        if wl and (ROOT / wl).exists():
            extra.append('-TTWildlife=' + (ROOT / wl).as_posix())
        before = set((ROOT / 'Saved/Runs').glob('*'))
        if extra:
            emit = out / 'emitted_command.json'
            run(args + ['--emit-command', emit])
            command = json.loads(emit.read_text())['command'] + extra
            r = run(command, lock=True, check=False, timeout=float(q.get('timeout', 3000)) + 600)
        else:
            r = run(args, lock=True, check=False)
        # other agents render in parallel: keep only new runs of THIS scene / UTC with a completed manifest
        mine = []
        for d in set((ROOT / 'Saved/Runs').glob('*')) - before:
            try:
                m = json.loads((d / 'manifest.json').read_text(encoding='utf-8-sig'))
            except (OSError, ValueError):
                continue
            if m.get('scene') in (scene, scene.split('_classes_v3')[0]) or scene.startswith(str(m.get('scene'))):
                if str(m.get('environment_utc', ''))[:19] == utc[:19]:
                    mine.append(d)
        if not mine:
            raise RuntimeError(f'render produced no run directory (exit {r.returncode}); see the export log')
        run_dir = sorted(mine, key=lambda p: p.stat().st_mtime)[-1]; record['render_exit'] = r.returncode
    run_dir = Path(run_dir); record['run_dir'] = str(run_dir)
    log('run', run_dir)
    run([PY, ROOT / 'tools/labels_v1.py', run_dir], check=False)
    pov = spec['pov']
    spaceborne = spec['camera']['rig'] in ('satellite_video_v1', 'skysat_video')   # satellite_video_v1.py post runs the track export
    if (ROOT / 'tools/track_export_v1.py').exists() and not spaceborne:
        r = run([PY, ROOT / 'tools/track_export_v1.py', run_dir, '--pov', {'ground': 'ground', 'drone': 'drone', 'satellite': 'satellite'}[pov]], check=False)
        record['track_export_exit'] = r.returncode
    rgb_dir = None
    if pov == 'satellite' and spaceborne:   # one SkySat path: tools/satellite_video_v1.py (plan from satellite/ or the camera path)
        r = run([PY, ROOT / 'tools/satellite_video_v1.py', 'post', '--run', run_dir, '--camera-path', out / 'camera_path.json'], check=False)
        record['satellite_post_exit'] = r.returncode
        if (run_dir / 'images/pan').is_dir():
            rgb_dir = run_dir / 'images/pan'
    if not a.no_compose:
        mp4 = ROOT / 'reports/screenshots/progress' / f'demo_{tag}_{a.demo}.mp4'
        cmd = [PY, ROOT / 'tools/demo_compose_v1.py', run_dir, '--out', mp4, '--title', spec['title'], '--pov', pov, '--still'] + (['--single', 'raw,tracks'] if pov in ('drone', 'satellite') else ['--all-variants'])
        if rgb_dir:
            cmd += ['--rgb-dir', rgb_dir]
        cmd += [str(x) for x in spec.get('compose_args', [])] + [str(x) for x in q.get('compose_args', [])]
        r = run(cmd, check=False); record['compose_exit'] = r.returncode; record['video'] = str(mp4)
    record['finished_unix_s'] = time.time()
    (out / 'demo_run.json').write_text(json.dumps(record, indent=1, default=str) + '\n')
    log(json.dumps({k: record.get(k) for k in ('run_dir', 'render_exit', 'track_export_exit', 'compose_exit', 'video')}))


if __name__ == '__main__':
    main()
