"""MIT. B-roll batch renderer: a list of cinematic shots (data/broll_v1/shots_v1.json) -> one 4K/60 MP4 per shot.

    .venv/Scripts/python.exe tools/broll_v1.py [--spec data/broll_v1/shots_v1.json] [--only NAME ...] [--test]
        [--out $TT_WORK_ROOT/Saved/Runs/broll_v1]

Each shot = scene + UTC + camera move + export options. Camera moves are generic keyframe generators (orbit, line /
dolly / crane, static, any tools/dataset_rigs_v1.py rig) evaluated against the prepared scene (ground + building tops
for clearance); nothing here names a location. Render: tools/run_dataset_export.py (no labels) under tools/ue_lock.py.
Encode: HEVC (NVENC, 10-bit, CQ 16) at the render fps. Every shot is time-boxed; a failure is recorded in
<out>/status.json and the batch moves on. Done shots (clip exists) are skipped on re-run.
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
PY = str(ROOT / '.venv/Scripts/python.exe')
import dataset_rigs_v1 as R  # noqa: E402


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def smooth(u):
    u = min(max(u, 0.), 1.)
    return u * u * (3 - 2 * u)


def ground(ctx, xy):
    try:
        return float(ctx.surface(np.asarray(xy, float))[0])
    except Exception:
        return 0.


_RING = {}


def ring_tops(scene):
    """Coarse (5 m) max-top grid of the context-ring buildings (surroundings.features file). SceneContext's rasters only
    cover the detailed core, so an orbit outside it flew through Midtown skyscrapers (2026-11-18). Bounding boxes:
    conservative, only ever raises the camera."""
    if scene in _RING:
        return _RING[scene]
    grid = None
    try:
        s = json.loads((ROOT / 'data/scenes' / f'{scene}.json').read_text(encoding='utf-8'))
        f = ((s.get('surroundings') or {}).get('features') or {}).get('file')
        boxes = []
        if f:
            for b in json.loads((ROOT / f).read_text(encoding='utf-8')).get('buildings', []):
                pts = [q for ring in b.get('wall_rings') or [] for q in ring]
                if not pts:
                    continue
                a = np.asarray(pts, float); top = float(a[:, 3].max()) if a.shape[1] > 3 else float(b.get('base_m', 0) + b.get('height_m', 0))
                rv = b.get('roof_vertices')
                if rv:
                    top = max(top, float(np.asarray(rv, float)[:, 2].max()))
                boxes.append((a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max(), top))
        if boxes:
            B = np.asarray(boxes); c = 5.; x0, y0 = B[:, 0].min(), B[:, 1].min()
            W, H = int((B[:, 2].max() - x0) / c) + 2, int((B[:, 3].max() - y0) / c) + 2
            G = np.full((W, H), -1e9)
            for bx0, by0, bx1, by1, t in boxes:
                i0, j0, i1, j1 = int((bx0 - x0) / c), int((by0 - y0) / c), int((bx1 - x0) / c) + 1, int((by1 - y0) / c) + 1
                G[i0:i1, j0:j1] = np.maximum(G[i0:i1, j0:j1], t)
            grid = (G, x0, y0, c)
    except Exception as e:
        log('ring clearance unavailable', scene, e)
    _RING[scene] = grid
    return grid


def clearance_z(ctx, xy, agl, margin=25.):
    g = ground(ctx, xy)
    try:
        top = ctx.max_top(np.asarray(xy, float), 30.)
    except Exception:
        top = g
    rg = ring_tops(ctx.scene_name) if hasattr(ctx, 'scene_name') else None
    if rg is not None:
        G, x0, y0, c = rg; i, j = int((xy[0] - x0) / c), int((xy[1] - y0) / c); k = int(40 / c)
        sub = G[max(i - k, 0):max(i + k + 1, 0), max(j - k, 0):max(j + k + 1, 0)]
        if sub.size:
            top = max(top, float(sub.max()))
    if top - g > 700:   # no building / crown is that tall: isolated DEM spikes under drawn water (Golden Gate bay), not geometry
        log(f'ignoring implausible top {top:.0f} m over ground {g:.0f} m at {np.round(xy, 1).tolist()}'); top = g
    return max(g + agl, top + margin)


def keys_from(fn, duration, hz=60.):
    T = duration + R.TAIL_S; ts = np.arange(int(math.ceil(T * hz)) + 1) / hz
    keys = []
    for t in ts:
        p, tgt, roll = fn(float(t) / T)
        yaw, pitch = R.look(p, tgt); keys.append(R.key(t, p, yaw, pitch, roll))
    return R.unwrap_keys(keys)


def move_orbit(ctx, m, duration):
    c = np.array(m['center'][:2], float); r = float(m['radius_m']); a0 = math.radians(m.get('from_deg', 0.)); a1 = math.radians(m.get('to_deg', 60.))
    gz = ground(ctx, c); tz = float(m['target_z']) if 'target_z' in m else gz + m.get('target_agl_m', 5.)
    z = max(clearance_z(ctx, c + r * np.array([math.cos(a), math.sin(a)]), m.get('agl_m', 80.)) for a in np.linspace(a0, a1, max(9, int(abs(a1 - a0) * r / 5) + 1))) if not m.get('absolute_z') else m['z']
    z1 = z + m.get('climb_m', 0.)

    def f(u):
        e = smooth(u) if m.get('ease', True) else u; a = a0 + (a1 - a0) * e
        return np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a), z + (z1 - z) * e]), np.array([c[0], c[1], tz]), 0.
    return keys_from(f, duration), math.hypot(r, z - tz)


def move_line(ctx, m, duration):
    """Dolly / crane / flyover: camera from start to end; looks at a fixed target, or along heading/pitch."""
    s = np.array(m['start'][:2], float); e = np.array(m['end'][:2], float)
    za = clearance_z(ctx, s, m.get('agl_m', 60.), m.get('margin_m', 25.)); zb = clearance_z(ctx, e, m.get('end_agl_m', m.get('agl_m', 60.)), m.get('margin_m', 25.))
    if m.get('flat', True) and 'end_agl_m' not in m:
        mid = max(clearance_z(ctx, s + (e - s) * u, m.get('agl_m', 60.), m.get('margin_m', 25.)) for u in np.linspace(0, 1, max(15, int(np.linalg.norm(e - s) / 5) + 1))); za = zb = mid
    if 'z' in m:
        za = zb = float(m['z']); zb = float(m.get('end_z', za))
    tgt = m.get('target'); roll = math.radians(m.get('roll_deg', 0.))
    if tgt is not None:
        gt = (lambda xy: float(m['target_z'])) if 'target_z' in m else (lambda xy: ground(ctx, xy) + m.get('target_agl_m', 5.))
        T0 = np.array([tgt[0], tgt[1], gt(tgt[:2])])
        T1 = np.array([*m['target_end'][:2], gt(m['target_end'][:2])]) if m.get('target_end') else T0
    pitch = math.radians(m.get('pitch_deg', 30.))

    def f(u):
        k = smooth(u) if m.get('ease', False) else u
        p = np.array([*(s + (e - s) * k), za + (zb - za) * smooth(u)])
        if tgt is not None:
            return p, T0 + (T1 - T0) * k, roll * math.sin(math.pi * u)
        d = e - s; d = d / max(np.linalg.norm(d), 1e-6)
        return p, p + np.array([d[0] * math.cos(pitch), d[1] * math.cos(pitch), -math.sin(pitch)]) * 100, roll * math.sin(math.pi * u)
    focus = (m.get('focus_m') or (np.linalg.norm(np.array([*s, za]) - T0) if tgt is not None else (za - ground(ctx, s)) / max(math.sin(pitch), .2)))
    return keys_from(f, duration), float(focus)


def move_static(ctx, m, duration):
    p = np.array(m['position'][:2], float); t = np.array(m['target'][:2], float)
    P = np.array([*p, ground(ctx, p) + m.get('agl_m', 2.)]) if 'z' not in m else np.array([*p, m['z']])
    T = np.array([*t, ground(ctx, t) + m.get('target_agl_m', 2.)]) if 'target_z' not in m else np.array([*t, m['target_z']])
    pan = math.radians(m.get('pan_deg', 0.))
    base = T - P

    def f(u):
        a = pan * (u - .5); c, s_ = math.cos(a), math.sin(a)
        d = np.array([base[0] * c - base[1] * s_, base[0] * s_ + base[1] * c, base[2]])
        return P, P + d, 0.
    return keys_from(f, duration), float(np.linalg.norm(base))


def move_follow(ctx, m, duration, manifest):
    """Chase / formation / ground-tracking camera on one fleet actor (fleet.bin: ticks x actors x 13: pos, vel, quat, angvel)."""
    import struct
    if manifest is None:
        raise RuntimeError('follow move needs a fleet')
    man = json.loads(Path(manifest).read_text()); raw = Path(man['binary_file']).read_bytes()
    _, _, count, ticks, dt = struct.unpack('<4sIIId', raw[:24]); S = np.frombuffer(raw[24:], '<f8').reshape(ticks, count, 13)
    acts = man['actors']; want = m.get('actor', {})
    def score(i):
        a = acts[i]; sc = 0
        for k, v in want.items():
            sc += 10 if str(a.get(k, '')).lower() == str(v).lower() else 0
        sp = np.linalg.norm(S[:, i, 3:6], axis=1); sc += min(float(np.percentile(sp, 50)), 200) / 100.
        return sc
    i = max(range(count), key=score)
    T = duration + R.TAIL_S; ts = np.arange(int(math.ceil(T * 60)) + 1) / 60.
    idx = np.clip((ts / dt).astype(int), 0, ticks - 1); P = S[idx, i, :3].copy(); V = S[idx, i, 3:6].copy()
    from scipy.ndimage import gaussian_filter1d
    Vs = gaussian_filter1d(V, 30, axis=0, mode='nearest'); hd = np.arctan2(Vs[:, 1], Vs[:, 0])
    sp = np.linalg.norm(Vs[:, :2], axis=1); hd[sp < 1.] = hd[np.argmax(sp)] if sp.max() >= 1 else 0.
    hd = np.unwrap(hd); hd = gaussian_filter1d(hd, 20, mode='nearest')
    off = np.array(m.get('offset_body', [-60., 20., 12.]), float); mode = m.get('mode', 'chase')
    keys = []
    if mode == 'ground':   # fixed camera position tracking the actor
        cam0 = np.array([*m['position'][:2], ground(ctx, m['position'][:2]) + m.get('agl_m', 2.)])
    for k, t in enumerate(ts):
        c, s_ = math.cos(hd[k]), math.sin(hd[k]); tgt = P[k] + np.array([c, s_, 0.]) * m.get('lead_m', 0.)
        if mode == 'ground':
            p = cam0
        else:
            p = P[k] + np.array([c * off[0] - s_ * off[1], s_ * off[0] + c * off[1], off[2]])
            p[2] = max(p[2], ground(ctx, p[:2]) + 3.)
        yaw, pitch = R.look(p, tgt); keys.append(R.key(t, p, yaw, pitch))
    # temporal smoothing of the orientation is implicit (smoothed heading); positions follow the actor exactly
    return R.unwrap_keys(keys), float(np.linalg.norm(off)) if mode != 'ground' else float(np.linalg.norm(P[len(P) // 2] - cam0))


def camera(shot, q, out, fleet_manifest=None):
    ctx = R.SceneContext(shot['scene']); ctx.scene_name = shot['scene']; m = shot['move']; kind = m['kind']; duration = q['duration']
    if kind == 'follow':
        keys, focus = move_follow(ctx, m, duration, fleet_manifest)
        path = dict(version=2, rig='broll_follow', generator='tools/broll_v1.py', seed=0, duration_s=duration, key_hz=60., keys=keys)
        focal = float(m.get('focal_mm_36', 35.))
    elif kind in ('orbit', 'line', 'static'):
        keys, focus = {'orbit': move_orbit, 'line': move_line, 'static': move_static}[kind](ctx, m, duration)
        path = dict(version=2, rig='broll_' + kind, generator='tools/broll_v1.py', seed=0, duration_s=duration, key_hz=60., keys=keys)
        focal = float(m.get('focal_mm_36', 24.))
    else:   # any dataset rig, optional fixed focus point and parameter overrides
        if m.get('focus'):
            fx = [tuple(m['focus'])]
            ctx.interest_points = lambda rng, n=1, inner=.6: fx
        if m.get('overrides'):
            R.RIGS[kind] = {**R.RIGS[kind], **m['overrides']}
        gen = R.generate(ctx, kind, int(m.get('seed', 1)), duration, attempts=40)
        if gen.get('failed'):
            raise RuntimeError('rig failed: ' + json.dumps(gen)[:400])
        path, focus = gen['path'], gen['focus_m']; focal = float(m.get('focal_mm_36', gen['camera']['render_focal_mm_equiv_36']))
    (out / 'camera_path.json').write_text(json.dumps(path) + '\n')
    zs = [k['position_enu_m'][2] for k in path['keys']]
    return dict(focal=focal, focus=max(float(focus), 1.), z_range=[min(zs), max(zs)])


def fresh(rel, scene, tool, targs, out):
    """True when the layer file is bound to the current scene hash; regenerates it once if it is stale."""
    import hashlib
    sh = hashlib.sha256((ROOT / 'data/scenes' / f'{scene}.json').read_bytes()).hexdigest()

    def ok():
        try:
            return json.loads((ROOT / rel).read_text(encoding='utf-8'))['scene']['sha256'] == sh
        except Exception:
            return False
    if ok():
        return True
    log('refreshing', rel)
    with open(out / f'{Path(tool).stem}.log', 'w', encoding='utf-8', errors='replace') as lf:
        subprocess.run([PY, str(ROOT / 'tools' / tool), *targs], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, timeout=2400)
    return ok()


def find_run(before, scene, utc):
    mine = []
    for d in set((ROOT / 'Saved/Runs').glob('2026*')) - before:
        try:
            mm = json.loads((d / 'manifest.json').read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            continue
        if (mm.get('scene') in (scene, scene.split('_classes_v3')[0]) or scene.startswith(str(mm.get('scene')))) and str(mm.get('environment_utc', ''))[:16] == utc[:16]:
            mine.append(d)
    return sorted(mine, key=lambda p: p.stat().st_mtime)[-1] if mine else None


def encode(frames, fps, mp4):
    mp4.parent.mkdir(parents=True, exist_ok=True); tmp = mp4.with_suffix('.tmp.mp4')
    cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-framerate', str(fps), '-i', str(frames / '%06d.png'),
           '-c:v', 'hevc_nvenc', '-preset', 'p7', '-tune', 'hq', '-rc', 'vbr', '-cq', '16', '-b:v', '0', '-maxrate', '150M', '-bufsize', '300M',
           '-profile:v', 'main10', '-pix_fmt', 'p010le', '-tag:v', 'hvc1', '-movflags', '+faststart', str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        cmd = cmd[:10] + ['-c:v', 'libx264', '-crf', '14', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('ffmpeg failed: ' + r.stderr[-600:])
    tmp.replace(mp4)


def fill_walls(scene):
    """B-roll-only scenes (broll_*): the wall / roof appearance preparation covers only the buildings present when it runs.
    Multipolygon relation parts (relation_v5, added later) and building:part volumes (massing_v1 parts) carry no appearance, and
    the native loader then rejects the whole scene. Relation parts take the nearest prepared building's appearance, massing
    parts their parent's, and the prepared core counts follow the building list."""
    f = ROOT / 'data/scenes' / f'{scene}.json'
    s = json.loads(f.read_text(encoding='utf-8')); B = s['buildings']; n = 0
    cen = lambda b: np.array([(p[0], p[1]) for p in b['footprint']], float).mean(0)
    for field, block in (('wall_appearance', 'building_wall_appearance'), ('roof_appearance', 'building_roof_surface')):
        if block not in s:
            continue
        good = [(cen(b), b[field]) for b in B if field in b]; C = np.array([g[0] for g in good])
        for b in B:
            if field not in b:
                b[field] = dict(good[int(np.argmin(np.linalg.norm(C - cen(b), axis=1)))][1]); n += 1
            for part in (b.get('massing_v1') or {}).get('parts', []):
                if field not in part:
                    part[field] = dict(b[field]); n += 1
        if s[block].get('core_buildings') != len(B):
            s[block]['core_buildings'] = len(B); n += 1
    # known chain bug (fresh scenes with an inland lake): a step after prepare_lake_bed.py changes terrain heights, so the
    # runtime rejects the scene ("Synthetic lake bed: source elevation changed"). Without the block the lake keeps its cutout.
    if 'inland_bathymetry' in s:
        s['broll_removed_inland_bathymetry'] = s.pop('inland_bathymetry'); n += 1
    if n:
        tmp = f.with_suffix('.broll.tmp'); tmp.write_text(json.dumps(s, separators=(',', ':')), encoding='utf-8'); tmp.replace(f)
        log('filled wall / roof appearance:', n, 'changes in', scene)
    return n


def yield_unreal(quiet_s=600):
    """B-roll is the lowest-priority Unreal user: only join the lock queue once nobody else has held or queued for it
    (demo, C++ builds, other threads' renders) for quiet_s seconds, and Saved/broll_hold.request does not exist."""
    queue = Path(str(WORK_ROOT / 'ue_queue')); clear_since = None; told = False
    while True:
        busy = (ROOT / 'Saved/broll_hold.request').exists() or any(queue.glob('*.ticket'))
        if not busy:
            for name in ('UnrealEditor.exe', 'UnrealEditor-Cmd.exe', 'UnrealBuildTool.exe'):
                if name.lower() in subprocess.run(['tasklist', '/FI', f'IMAGENAME eq {name}', '/NH'], capture_output=True, text=True).stdout.lower():
                    busy = True
        if busy:
            clear_since = None
            if not told:
                log('Unreal in use by others (or hold file): waiting'); told = True
        else:
            clear_since = clear_since or time.time()
            if time.time() - clear_since >= (quiet_s if told else 45):   # full quiet period only after somebody else was using Unreal
                return
        time.sleep(20)


def render(shot, q, out, status):
    name = shot['name']; scene = shot['scene']; utc = shot['utc']
    if scene.startswith(('broll_', 'city_')):
        status['walls_filled'] = fill_walls(scene)
        sp = ROOT / 'data/scenes' / f'{scene}.json'; mark = out.parent / 'bindings_checked.json'
        seen = json.loads(mark.read_text()) if mark.exists() else {}
        with open(out / 'bindings_fix.log', 'w', encoding='utf-8', errors='replace') as lf:   # terrain-bound layers gone stale after late steps
          if seen.get(scene) != sp.stat().st_mtime_ns:   # once per scene state, not once per shot
              try:   # best effort: on scenes with a multi-km city ring this check ran past an hour; never let it cost the shot
                  subprocess.run([PY, str(ROOT / 'tools/lake_bed_guard_v1.py'), str(ROOT / 'data/scenes' / f'{scene}.json')], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, timeout=1500)   # the chain's own guard: lake bed, lake wetness, deadwood, inland water
              except subprocess.TimeoutExpired:
                  log(f'bindings check timed out for {scene}; rendering anyway')
              seen[scene] = sp.stat().st_mtime_ns; mark.write_text(json.dumps(seen))
    args = [PY, ROOT / 'tools/run_dataset_export.py', '--scene', scene, '--runtime', '--duration', q['duration'], '--fps', q['fps'],
            '--samples', q['samples'], '--width', q['width'], '--height', q['height'], '--count', '1' if shot.get('lane_traffic', True) else '0',
            '--utc', utc, '--camera-path', out / 'camera_path.json', '--stable-render-sampling', '--ground-paint', 'Varied', '--sensor-noise', 'off',
            '--timeout', q['timeout'], '--report', out / 'export_report.json']
    ex = {'cloud-model': 'v3', 'cloud-quality': 'high', 'cloud-preset': 'fair', **shot.get('export_args', {})}
    for k, v in ex.items():
        if v is None or v is False:
            continue
        args += ['--' + k] + ([] if v is True else ([str(x) for x in v] if isinstance(v, list) else [v]))
    crowd = shot.get('crowd')
    if crowd == 'auto':
        crowd = f'data/crowds/{scene}_crowd_v1.json'
    if crowd and (fresh(crowd, scene, 'prepare_crowd_v1.py', [scene, '--fetch-pois'], out)):
        args += ['--crowd', crowd, '--crowd-seed', '42', '--crowd-time-of-day', '1']
        if shot.get('crowd_count'):
            args += ['--crowd-count', shot['crowd_count']]
    wl = shot.get('wildlife')
    if wl == 'auto':
        wl = f'data/wildlife/{scene}_wildlife_v1.json'
    if wl and fresh(wl, scene, 'prepare_wildlife_v1.py', [scene], out):
        args += ['--wildlife', wl]
    ops = shot.get('airport_ops')
    if ops is not None:
        fleet = out / 'fleet'
        cmd = [PY, ROOT / 'tools/prepare_airport_ops_v1.py', '--scene', ROOT / 'data/scenes' / f'{scene}.json', '--output', fleet,
               '--duration', float(q['duration']) + 2., '--seed', 42, '--utc', utc]
        for k, v in ops.items():
            cmd += ['--' + k] + ([str(x) for x in v] if isinstance(v, list) else [v])
        subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, stdout=open(out / 'airport_ops.log', 'w'), stderr=subprocess.STDOUT, timeout=1800)
        args += ['--fleet', fleet / 'manifest.json']
        if json.loads((fleet / 'manifest.json').read_text()).get('static_water'):
            args += ['--static-water']
    elif shot.get('fleet_prep') is not None:
        fleet = out / 'fleet'
        cmd = [PY, ROOT / 'tools/prepare_fleet.py', '--scene', ROOT / 'data/scenes' / f'{scene}.json', '--output', fleet,
               '--duration', float(q['duration']) + 2., '--utc', utc]
        for k, v in shot['fleet_prep'].items():
            if isinstance(v, str) and v.startswith('-'):   # e.g. --rotor-centre=-150,-1100: argparse would read the value as an option
                cmd += [f'--{k}={v}']; continue
            cmd += ['--' + k] + ([] if v is True else ([str(x) for x in v] if isinstance(v, list) else [v]))
        subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, stdout=open(out / 'fleet_prep.log', 'w'), stderr=subprocess.STDOUT, timeout=5400)
        args += ['--fleet', fleet / 'manifest.json']
        if json.loads((fleet / 'manifest.json').read_text()).get('static_water'):
            args += ['--static-water']
    elif shot.get('fleet'):
        args += ['--fleet', shot['fleet']]
        if json.loads(Path(shot['fleet']).read_text()).get('static_water'):
            args += ['--static-water']
    elif shot.get('static_water', True) and not ex.get('spectral-ocean'):
        args += ['--static-water']
    fleet_manifest = next((a_ for a_ in (out / 'fleet' / 'manifest.json',) if (ops is not None or shot.get('fleet_prep') is not None) and a_.exists()), None)
    if shot.get('fleet'):
        fleet_manifest = Path(shot['fleet'])
    cam = camera(shot, q, out, fleet_manifest); status['camera'] = cam
    args += ['--focal-length', round(cam['focal'], 3), '--focus-distance', round(cam['focus'], 3)]
    args = [str(a) for a in args]
    extra = list(q.get('native_args', [])) + list(shot.get('native_args', []))   # quality-wide native flags (crop cull range) + per shot
    before = set((ROOT / 'Saved/Runs').glob('2026*'))
    lockcmd = [PY, str(ROOT / 'tools/ue_lock.py'), '--label', 'broll', '--']
    yield_unreal()
    with open(out / 'render.log', 'w', encoding='utf-8', errors='replace') as lf:
        if extra:
            subprocess.run(args + ['--emit-command', str(out / 'emitted.json')], cwd=ROOT, check=True, stdout=lf, stderr=subprocess.STDOUT)
            command = json.loads((out / 'emitted.json').read_text())['command'] + extra
            r = subprocess.run(lockcmd + [str(c) for c in command], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, timeout=q['timeout'] + 8 * 3600)
        else:
            r = subprocess.run(lockcmd + args, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, timeout=q['timeout'] + 8 * 3600)
    status['render_exit'] = r.returncode
    run_dir = find_run(before, scene, utc)
    if run_dir is None:
        raise RuntimeError(f'no run directory (exit {r.returncode})')
    status['run_dir'] = str(run_dir)
    frames = run_dir / 'images/rgb'; n = len(list(frames.glob('*.png')))
    status['frames'] = n
    need = int(q['duration'] * q['fps'] * .9)
    if n < need:
        raise RuntimeError(f'only {n} frames (exit {r.returncode})')
    try:   # a validation failure during the render (render_error) left actors frozen on older builds: never ship it
        export = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8-sig')).get('image_export', {}).get('status')
    except Exception:
        export = None
    status['export_status'] = export
    if export != 'complete':
        # Since the 2026-11-18 replay fix a validation failure no longer freezes the replay; a ground vehicle losing its
        # sampled road support (one car on a bridge deck) is then the only difference, so accept that and nothing else.
        logs = sorted((ROOT / 'Saved/Logs').glob(f'dataset_{scene}_*.log'), key=lambda f: f.stat().st_mtime)
        errs = set()
        if logs:
            for line in logs[-1].read_text(encoding='utf-8', errors='replace').splitlines():
                if 'Error: TRUTHTRACKS_' in line:
                    errs.add(line.split('Error: TRUTHTRACKS_', 1)[1].split()[0])
        status['export_errors'] = sorted(errs)
        if errs != {'GROUND_VEHICLE_SUPPORT_INVALID'}:
            raise RuntimeError(f'export status {export} {sorted(errs)} (exit {r.returncode})')
    return run_dir, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', default=str(ROOT / 'data/broll_v1/shots_v1.json'))
    ap.add_argument('--out', default=str(WORK_ROOT / 'Saved/Runs/broll_v1'))
    ap.add_argument('--only', nargs='*'); ap.add_argument('--quality', default='final'); ap.add_argument('--redo', action='store_true')
    ap.add_argument('--wait', type=float, default=0, help='keep polling the spec for new / unblocked shots for this many hours')
    a = ap.parse_args()
    outroot = Path(a.out); (outroot / 'clips').mkdir(parents=True, exist_ok=True)
    stpath = outroot / f'status_{a.quality}.json'
    allst = json.loads(stpath.read_text()) if stpath.exists() else {}
    tried = set(); t_end = time.time() + a.wait * 3600; code_mtime = Path(__file__).stat().st_mtime
    while True:
        if Path(__file__).stat().st_mtime != code_mtime:
            log('code changed: restarting'); sys.exit(75)
        spec = json.loads(Path(a.spec).read_text(encoding='utf-8-sig'))   # re-read: shots may be appended while the batch runs
        todo = None
        for shot in spec['shots']:
            name = shot['name']
            if name in tried or (a.only and name not in a.only) or (shot.get('skip') and not a.only):
                continue
            mp4 = outroot / 'clips' / (f"{shot.get('group', 'misc')}__{name}.mp4" if a.quality == 'final' else f'{a.quality}__{name}.mp4')
            if mp4.exists() and not a.redo:
                tried.add(name); continue
            if not (ROOT / 'data/scenes' / f"{shot['scene']}.json").exists() or (shot.get('fleet') and not Path(shot['fleet']).exists()):
                continue   # scene / shared fleet still being generated
            todo = (shot, mp4); break
        if todo is None:
            if time.time() < t_end and not (ROOT / 'Saved/broll_stop.request').exists():
                time.sleep(60); continue
            break
        shot, mp4 = todo; name = shot['name']; tried.add(name)
        q = {**spec['quality'][a.quality], **shot.get('quality', {})}
        out = outroot / 'shots' / f'{name}_{a.quality}'; out.mkdir(parents=True, exist_ok=True)
        st = dict(name=name, scene=shot['scene'], started=time.strftime('%Y-%m-%dT%H:%M:%S'), state='running'); allst[name] = st
        stpath.write_text(json.dumps(allst, indent=1, default=str))
        t0 = time.time(); log('shot', name, shot['scene'])
        try:
            run_dir, frames = render(shot, q, out, st)
            encode(frames, q['fps'], mp4)
            shutil.copy(run_dir / 'images/rgb' / f"{int(st['frames']) // 2:06d}.png", mp4.with_suffix('.png'))
            st.update(state='done', clip=str(mp4))
            if q.get('delete_frames') or shutil.disk_usage('D:/').free < 350e9:
                shutil.rmtree(frames, ignore_errors=True); st['frames_deleted'] = True
        except Exception as e:
            st.update(state='failed', error=f'{type(e).__name__}: {e}'[:1500]); (out / 'error.txt').write_text(traceback.format_exc())
            log('FAILED', name, st['error'][:300])
        st['minutes'] = round((time.time() - t0) / 60, 1)
        stpath.write_text(json.dumps(allst, indent=1, default=str))
        log(st['state'], name, st['minutes'], 'min')


if __name__ == '__main__':
    main()
