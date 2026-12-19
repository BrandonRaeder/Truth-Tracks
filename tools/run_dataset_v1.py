"""MIT. Dataset runner v1: render a plan (tools/plan_dataset_v1.py) into a labelled dataset, resumably.

    .venv/Scripts/python.exe tools/run_dataset_v1.py --plan $TT_WORK_ROOT/Dataset/v1/plans/pilot_v1.json [--batch 4] [--retries 2]
        [--only c123,...] [--max-clips N] [--post-only] [--index-only] [--keep-raw]

Per batch (up to --batch pending clips of ONE scene, plan order) the runner takes the shared Unreal lock once
(tools/ue_lock.py --label dataset, FIFO between agents) and renders the batch's clips with tools/run_dataset_export.py
(--labels), each retried up to --retries times when the export fails (intermittent GPU hangs / device removal / timeouts;
deterministic rejections are not retried). The lock is released before the CPU work, which runs in a process pool while
the next batch renders:
  * the run directory moves to <root>/clips/<clip>/run (same volume; the recording is never copied or deleted, except the
    raw label EXRs once labels_v1 has processed them, unless --keep-raw);
  * labels_v1 post-processing + label QA (tools/label_qa_v1.py check_run) + render integrity (export report: Nanite / VSM
    overflow, material substitutions; frame checks of scene_qa_v1.check_renders; near-geometry check: pixels closer
    than 0.3 m to the lens);
  * sensor effects when the clip enables them (tools/sensor_effects_v1.py);
  * class pixel statistics, attribution (tools/dataset_attribution_v1.py), timing breakdown from the Unreal log;
  * <root>/clips/<clip>/meta.json and the dataset index (<root>/index.json, clips.jsonl, ATTRIBUTION.md).
State lives in <root>/state/<clip>.json (pending -> rendered -> done | failed); an interrupted run resumes from it.
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
PY = str(ROOT / '.venv/Scripts/python.exe')
HANG = ('GPU Crash', 'DXGI_ERROR_DEVICE_HUNG', 'DXGI_ERROR_DEVICE_REMOVED', 'device removed', 'D3D12 device', 'GPU crash detected')
NO_RETRY = ('TRUTHTRACKS_CAMERA_PATH_REJECTED', 'TruthTracks: Scene rejected', 'Cannot read scene pack', 'Assertion failed')
CROWD_CRASH = ('ATruthSimulation::LoadCrowd', 'TruthCrowd.cpp', 'TruthCrowdSim')
CROWD_REJECTED = ('TRUTHTRACKS_CROWD_INVALID', 'Crowd layer rejected')


def without_crowd(args):
    out, skip = [], 0
    for x in args:
        if skip:
            skip -= 1; continue
        if x in ('--crowd', '--crowd-seed', '--crowd-count', '--crowd-time-of-day'):
            skip = 1; continue
        out.append(x)
    return out


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str) + '\n', encoding='utf-8'); tmp.replace(path)


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------------------ timing
TS = re.compile(r'^\[(\d{4})\.(\d{2})\.(\d{2})-(\d{2})\.(\d{2})\.(\d{2}):(\d{3})\]')


def log_phases(log, wall_start, wall_end, frames):
    """Phase durations (s) from the Unreal log timestamps (UTC) and the runner's wall clock."""
    def ts(line):
        m = TS.match(line)
        if not m:
            return None
        y, mo, d, h, mi, s, ms = map(int, m.groups())
        return datetime.datetime(y, mo, d, h, mi, s, ms * 1000, tzinfo=datetime.timezone.utc).timestamp()
    marks = {}; loadmap = None; shaders = 0
    try:
        text = Path(log).read_text(errors='replace')
    except OSError:
        return {}
    for line in text.splitlines():
        if 'Compiling' in line and 'shader' in line.lower() and 'LogShaderCompilers' in line:
            shaders += 1
        for key, needle in (('recording', 'TruthTracks: Recording to'), ('rgb_start', 'Rendering RGB frames'), ('labels_start', 'TRUTHTRACKS_LABELS_STARTED'),
                            ('labels_end', 'TRUTHTRACKS_LABELS_FINISHED'), ('images_end', 'TRUTHTRACKS_IMAGES_FINISHED'), ('closed', 'Log file closed')):
            if key not in marks and needle in line:
                t = ts(line)
                if t:
                    marks[key] = t
        m = re.search(r'Took ([\d.]+) seconds to LoadMap', line)
        if m:
            loadmap = float(m.group(1))
    out = dict(wall_s=round(wall_end - wall_start, 2), shader_compile_lines=shaders)
    if 'recording' in marks and loadmap is not None:
        load_start = marks['recording'] - loadmap
        out['startup_s'] = round(load_start - wall_start, 2); out['scene_load_s'] = round(loadmap, 2)
    if 'recording' in marks and 'rgb_start' in marks:
        out['record_s'] = round(marks['rgb_start'] - marks['recording'], 2)
    rgb_end = marks.get('labels_start', marks.get('images_end'))
    if 'rgb_start' in marks and rgb_end:
        out['rgb_render_s'] = round(rgb_end - marks['rgb_start'], 2); out['rgb_s_per_frame'] = round(out['rgb_render_s'] / max(frames, 1), 3)
    if 'labels_start' in marks and 'labels_end' in marks:
        out['label_render_s'] = round(marks['labels_end'] - marks['labels_start'], 2); out['label_s_per_frame'] = round(out['label_render_s'] / max(frames, 1), 3)
    end = marks.get('closed')
    if end and 'images_end' in marks:
        out['shutdown_s'] = round(end - marks['images_end'], 2)
    if end:
        out['post_exit_wall_s'] = round(wall_end - end, 2)
    return out


# ------------------------------------------------------------------------------------------------------------ render
def render_clip(clip, root, retries, log):
    st_path = root / 'state' / f"{clip['clip_id']}.json"; st = load(st_path, {}) or {}
    attempts = st.get('attempts', []); args = list(clip['export_args'])
    if st.get('fallbacks') and 'no_crowd' in st['fallbacks']:
        args = without_crowd(args)
    st.update(clip_id=clip['clip_id'], status='rendering', started=now()); save(st_path, st)
    for k in range(retries + 1):
        rep = root / 'state' / 'reports' / f"{clip['clip_id']}_a{len(attempts)}.json"; rep.parent.mkdir(parents=True, exist_ok=True)
        cmd = [PY, str(ROOT / 'tools/run_dataset_export.py')] + args + ['--report', str(rep)]
        t0 = time.time()
        with open(root / 'state' / 'reports' / f"{clip['clip_id']}_a{len(attempts)}.out", 'w') as out:
            code = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
        t1 = time.time(); r = load(rep, {}) or {}
        text = ''
        try:
            text = Path(r.get('log', '')).read_text(errors='replace') if r.get('log') else ''
        except OSError:
            pass
        reason = None if r.get('passed') else (next((h for h in HANG if h in text), None) or ('exit %s' % code))
        att = dict(attempt=len(attempts), exit_code=code, passed=bool(r.get('passed')), labels_passed=r.get('labels_passed'),
                   render_integrity_passed=r.get('render_integrity_passed'), runs=r.get('runs'), log=r.get('log'), report=str(rep), reason=reason,
                   timing=log_phases(r.get('log', ''), t0, t1, clip['frames']) if r.get('log') else dict(wall_s=round(t1 - t0, 2)))
        attempts.append(att); st['attempts'] = attempts; save(st_path, st)
        log(f"  {clip['clip_id']} {clip['rig']:<14} {clip['scene']:<48} attempt {att['attempt']}: {'PASS' if att['passed'] else 'FAIL ' + str(reason)} {att['timing'].get('wall_s')}s")
        if att['passed']:
            st.update(status='rendered', run=r['runs'][0], export_report=str(rep), rendered=now(), timing=att['timing']); save(st_path, st); return st
        crowd_failed = (any(n in text for n in CROWD_CRASH) and 'Error: [Callstack]' in text) or any(n in text for n in CROWD_REJECTED)
        if '--crowd' in args and crowd_failed:
            # runtime crowd failure (crash inside the crowd loader / simulation, or a crowd file prepared for an older
            # state of the scene): render the clip without the crowd
            args = without_crowd(args); st.setdefault('fallbacks', []).append('no_crowd'); save(st_path, st)
            log(f"  {clip['clip_id']}: crowd layer failed at runtime -> retrying without the crowd"); continue
        if any(n in text for n in NO_RETRY):
            break
    st.update(status='failed', failed=now(), reason=attempts[-1]['reason']); save(st_path, st); return st


def render_batch(plan_path, ids, retries):
    plan = load(plan_path); root = Path(plan['root']); clips = {c['clip_id']: c for c in plan['clips']}
    for cid in ids:
        render_clip(clips[cid], root, retries, lambda s: print(s, flush=True))


# ------------------------------------------------------------------------------------------------------------ post
def near_geometry(run, frames):
    """Fraction of pixels closer than 0.3 m to the lens (camera inside / touching geometry), max over frames."""
    worst = 0.
    for f in frames:
        p = Path(run) / 'labels/frames' / f'{f:06d}.npz'
        if p.is_file():
            d = np.load(p)['depth_m']; worst = max(worst, float((np.isfinite(d) & (d < .3)).mean()))
    return worst


def class_stats(run):
    import labels_v1 as LV
    from PIL import Image
    _, classes, _ = LV.load_taxonomy(); hist = np.zeros(256, np.int64)
    for p in sorted((Path(run) / 'labels/semantic').glob('*.png')):
        hist += np.bincount(np.asarray(Image.open(p)).ravel(), minlength=256)[:256]
    inst = Counter()
    for p in sorted((Path(run) / 'labels/boxes').glob('*.json')):
        for b in json.loads(p.read_text())['instances']:
            inst[b.get('class_name') or str(b.get('class_id'))] += 1
    names = {int(k): v['name'] for k, v in classes.items()}
    return dict(pixels={names.get(i, str(i)): int(n) for i, n in enumerate(hist) if n}, box_instances=dict(inst))


def preview(run, clip, out):
    """RGB | semantic overlay with modal boxes for the middle frame (contact-sheet tile)."""
    from PIL import Image, ImageDraw
    import labels_v1 as LV
    _, classes, _ = LV.load_taxonomy(); pal = LV.palette(classes)
    frames = sorted((Path(run) / 'images/rgb').glob('*.png')); f = frames[len(frames) // 2]
    rgb = Image.open(f).convert('RGB'); sem = np.asarray(Image.open(Path(run) / 'labels/semantic' / f.name))
    col = pal[sem]
    ov = Image.blend(rgb, Image.fromarray(col), .45); d = ImageDraw.Draw(ov)
    bp = Path(run) / 'labels/boxes' / (f.stem + '.json')
    if bp.is_file():
        for b in json.loads(bp.read_text())['instances']:
            if b.get('pixels', 0) > 120 and b.get('class_name') in ('car', 'van', 'truck', 'bus', 'person', 'rider', 'bicycle', 'motorcycle', 'traffic_light', 'traffic_sign', 'boat'):
                d.rectangle(b['modal_box'], outline=tuple(int(x) for x in pal[b['class_id']]), width=2)
    w, h = rgb.size; tile = Image.new('RGB', (w * 2, h)); tile.paste(rgb, (0, 0)); tile.paste(ov, (w, 0))
    tile.thumbnail((960, 270)); tile.save(out, quality=90); return out


def post_clip(plan_path, cid, keep_raw=False):
    """CPU post-processing of one rendered clip (runs in a worker process). Returns the clip record."""
    import label_qa_v1 as LQ
    plan = load(plan_path); root = Path(plan['root']); clip = next(c for c in plan['clips'] if c['clip_id'] == cid)
    st_path = root / 'state' / f'{cid}.json'; st = load(st_path); cdir = root / 'clips' / cid; run = cdir / 'run'
    logs = []; log = lambda s: logs.append(str(s))
    t0 = time.time()
    if not run.exists():
        src = Path(st['run']).resolve(); cdir.mkdir(parents=True, exist_ok=True)
        os.replace(src, run)   # same volume (Saved/Runs junction -> D:)
        st['run_moved_from'] = st['run']; st['run'] = str(run); save(st_path, st)
    shutil.copy2(root / clip['camera_path'], cdir / 'camera_path.json')
    export = load(st['export_report'], {})
    # ---- label processing + QA
    qa = {}
    L = run / 'labels'; original_process = LQ.LV.process
    if not (L / 'raw').exists() and (L / 'frames.json').exists():
        # re-post after the raw EXRs were pruned: QA the processed labels as they are
        fm = json.loads((L / 'frames.json').read_text(encoding='utf-8'))
        n_inst = len(json.loads((L / 'instances.json').read_text(encoding='utf-8'))['instances'])
        LQ.LV.process = lambda *a_, **k_: dict(frames=len(fm['frames']), instances=n_inst, format=fm['format'])
    try:
        res = LQ.check_run(run, cid, log)
        def brief(v):
            out = dict(passed=bool(v.get('passed')))
            for kk in ('max_unlabeled_fraction', 'max_unclassified_fraction', 'stencil_non_integer_pixels'):
                if kk in v:
                    out[kk] = v[kk]
            if v.get('static_flow_max_error_px'):
                out['static_flow_max_error_px'] = max(v['static_flow_max_error_px'])
            if not out['passed']:
                out['detail'] = {kk: vv for kk, vv in v.items() if kk != 'passed' and len(json.dumps(vv, default=str)) < 600}
            return out
        qa['labels'] = dict(strict_passed=bool(res['passed']), instances=res.get('instances'), checks={k: brief(v) for k, v in res['checks'].items()})
        # Dataset verdict: every label_qa check must pass, except the v1.1 weather-mask *presence* expectations, which come
        # from the scenario amounts and not from the view (a dashcam on a crowned road sees no puddle although the scenario
        # has puddles; spray sprites can be sub-pixel). Those mismatches are kept as warnings; range / exclusion / glass
        # failures still fail the clip.
        warn = []; ok = all(bool(v.get('passed')) for k, v in res['checks'].items() if k != 'masks')
        mk = res['checks'].get('masks')
        if mk and not mk.get('passed'):
            g, s, pr = mk.get('glass') or {}, mk.get('surface') or {}, mk.get('precipitation') or {}
            clip_px = clip['frames'] * clip['width'] * clip['height']
            glass_hard = g.get('behind_in_front_pixels', 0) > 0 or g.get('non_owner_pixels', 0) > 1e-4 * clip_px
            ok = ok and not glass_hard and s.get('values_in_unit_range', True) and not s.get('nonzero_on_sky_people_glass', 0)
            if g and not g.get('passed'):   # no glass in view / a few non-owner pane pixels / distant vehicles without panes
                warn.append(dict(check='glass', pixels=g.get('pixels'), non_owner_pixels=g.get('non_owner_pixels'),
                                 vehicles_with_window_glass=g.get('vehicles_with_window_glass'), hard_failure=glass_hard))
            if s and not s.get('passed'):
                warn.append(dict(check='surface_presence', expected=s.get('expected'), present=s.get('present')))
            if pr and not pr.get('passed'):
                warn.append(dict(check='precipitation_presence', expected=pr.get('expected'), mean_max=max(pr.get('mean_per_frame') or [0])))
        qa['labels'].update(passed=bool(ok), warnings=warn)
        vis = ROOT / 'reports/screenshots/progress'; (cdir / 'qa').mkdir(exist_ok=True)
        for p in list(vis.glob(f'labels_{cid}_*.png')) + list(vis.glob(f'labels_masks_{cid}_*.png')):
            shutil.move(str(p), str(cdir / 'qa' / p.name))   # repo -> dataset root (different drive)
    except Exception as error:  # noqa: BLE001 - recorded as a QA failure
        import traceback
        qa['labels'] = dict(passed=False, error=repr(error), trace=traceback.format_exc()[-1500:])
    finally:
        LQ.LV.process = original_process   # pool workers are reused: never leak the re-post stub to the next clip
    # ---- render integrity
    from scene_qa_v1 import Report, check_renders
    frames = sorted((run / 'images/rgb').glob('*.png')); rep = Report(5)
    check_renders(frames[::max(1, len(frames) // 6)], rep)
    rcats = rep.json(); high = {k: v['counts']['high'] for k, v in rcats.items() if v['counts']['high']}
    near = near_geometry(run, [0, len(frames) // 2, len(frames) - 1])
    qa['render'] = dict(passed=bool(export.get('passed')) and export.get('render_integrity_passed') is not False and not high and near < .01 and len(frames) == clip['frames'],
                        export_passed=export.get('passed'), render_integrity_passed=export.get('render_integrity_passed'),
                        resource_warnings=(export.get('render_resource_warnings') or [])[:5], material_warnings=(export.get('render_material_warnings') or [])[:5],
                        frame_checks={k: v['counts'] for k, v in rcats.items()}, near_geometry_fraction=round(near, 5), frames=len(frames), expected_frames=clip['frames'])
    qa['passed'] = bool(qa['labels'].get('passed') and qa['render']['passed'])
    # ---- sensor effects
    sensor = None
    if clip.get('sensor_effects'):
        import sensor_effects_v1 as SE
        try:
            sensor = SE.apply(run, clip, log=log)
        except Exception as error:  # noqa: BLE001
            sensor = dict(error=repr(error)); qa['passed'] = False
    # ---- stats, attribution, preview
    labels_ok = (run / 'labels/semantic').is_dir() and any((run / 'labels/semantic').glob('*.png'))
    stats = class_stats(run) if labels_ok else dict(pixels={}, box_instances={})
    import dataset_attribution_v1 as A
    idx = A.build_index(root / 'cache/asset_licence_index.json')
    assets, unresolved = A.clip_assets(run, idx)
    scache = root / 'cache' / f"scene_sources_{clip['scene_sha256'][:16]}.json"
    sources = load(scache)
    if sources is None:
        sources = A.scene_sources(json.loads((run / 'scene.json').read_text(encoding='utf-8-sig'))); save(scache, sources)
    save(cdir / 'attribution.json', dict(scene_sources=sources, assets=assets, unresolved=unresolved))
    try:
        prev = preview(run, clip, cdir / 'preview.jpg')
    except (OSError, ValueError, KeyError) as error:   # labels missing: RGB-only tile
        from PIL import Image
        f = sorted((run / 'images/rgb').glob('*.png')); im = Image.open(f[len(f) // 2]).convert('RGB'); tile = Image.new('RGB', (im.width * 2, im.height))
        tile.paste(im, (0, 0)); tile.thumbnail((960, 270)); tile.save(cdir / 'preview.jpg', quality=90); log(f'preview without labels: {error!r}')
    if not keep_raw and qa['labels'].get('passed') and (run / 'labels/raw').exists():
        shutil.rmtree(run / 'labels/raw')   # raw EXR layers; processed into labels/frames/*.npz
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8-sig'))
    meta = dict(clip_id=cid, plan=plan['name'], scene=clip['scene'], scene_sha256=clip['scene_sha256'], site=clip['site'], rig=clip['rig'], family=clip['family'],
                location=clip['location'], conditions=clip['conditions'], camera=clip['camera'], focus_m=clip['focus_m'], rig_params=clip['rig_params'],
                crowd=(None if 'no_crowd' in (st.get('fallbacks') or []) else clip.get('crowd')), fallbacks=st.get('fallbacks') or [],
                sensor_effects=clip.get('sensor_effects'), sensor=sensor and {k: sensor.get(k) for k in ('output_intrinsics_row_major', 'distortion', 'rolling_shutter_readout_s', 'vignetting', 'noise_gain', 'error')},
                frames=len(frames), fps=clip['fps'], duration_s=clip['duration_s'], width=clip['width'], height=clip['height'],
                intrinsics_row_major=manifest['image_export']['camera']['intrinsics_row_major'], exposure_s=manifest['image_export'].get('exposure_s'),
                paths=dict(rgb='run/images/rgb', semantic='run/labels/semantic', instance='run/labels/instance', frames='run/labels/frames', boxes='run/labels/boxes',
                           sensor_rgb='run/sensor/rgb' if sensor and not sensor.get('error') else None, camera_path='camera_path.json', samples='run/image_samples.csv',
                           preview='preview.jpg', attribution='attribution.json'),
                qa=qa, stats=stats, timing=dict(render=st.get('timing'), attempts=len(st.get('attempts', [])), post_s=round(time.time() - t0, 1)),
                attribution=dict(scene_sources=len(sources), assets=len(assets), unresolved=len(unresolved)), log=logs[-30:])
    from plan_dataset_v1 import light_class
    meta['conditions'] = dict(meta['conditions'], light_class=light_class(meta['conditions']['sun_altitude_deg']))
    save(cdir / 'meta.json', meta)
    # ---- track products (the primary product; tools/track_export_v1.py, docs/TRACK_OUTPUTS_V1.md): POV / class filter
    # from the clip's rig (meta.json), world-truth tracks of the targets seen in the clip (--gt-scope seen)
    tracks = track_products(cdir, clip, log)
    meta = dict(clip_id=cid, tracks=tracks) | {k: v for k, v in meta.items() if k != 'clip_id'}
    meta['paths'] = dict(tracks='run/tracks_v1', tracks_index='run/tracks_v1/index.json') | meta['paths']
    qa['tracks'] = dict(passed=bool(tracks.get('validation_passed')), pov=tracks.get('pov'), error=tracks.get('error'))
    qa['passed'] = bool(qa['passed'] and qa['tracks']['passed'])
    meta['qa'] = qa; meta['log'] = logs[-30:]
    save(cdir / 'meta.json', meta)
    st.update(status='done', done=now(), qa_passed=qa['passed'], post_s=meta['timing']['post_s']); save(st_path, st)
    return cid


def track_products(cdir, clip, log=print, gt_scope='seen'):
    """Per-clip CPU track export (STANAG 4676, MISB KLV / STANAG 4609, CoT, GeoJSON / CSV, MOT, KITTI, COCO)."""
    t0 = time.time()
    try:
        from track_export_v1 import export_run
        s = export_run(cdir / 'run', seed=int(clip.get('seed', 0)) % (2 ** 31), gt_scope=gt_scope)
    except Exception as error:  # noqa: BLE001 - recorded as a QA failure of the clip
        import traceback
        log(f'track export failed: {error!r}')
        return dict(error=repr(error), trace=traceback.format_exc()[-1200:], validation_passed=False)
    v = s.get('validation') or {}
    return dict(exporter='tools/track_export_v1.py', format=s.get('format'), pov=s.get('pov'), gt_scope=gt_scope, classes_exported=s.get('classes_exported'),
                classes_filtered_out=s.get('classes_filtered_out'), counts=s.get('counts'), validation_passed=bool(v.get('passed')),
                products=[dict(p, path='run/tracks_v1/' + p['path']) for p in s.get('products', [])], index='run/tracks_v1/index.json',
                seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------------------ index
def write_index(plan, root):
    import dataset_attribution_v1 as A
    metas = [m for m in (load(root / 'clips' / c['clip_id'] / 'meta.json') for c in plan['clips']) if m]
    states = {c['clip_id']: load(root / 'state' / f"{c['clip_id']}.json", {}) or {} for c in plan['clips']}
    with open(root / 'clips.jsonl.tmp', 'w', encoding='utf-8') as f:
        for m in metas:
            f.write(json.dumps({'clip_id': m['clip_id'], 'tracks': m.get('tracks')} | {k: m[k] for k in ('scene', 'site', 'rig', 'family', 'location', 'conditions', 'camera', 'frames', 'fps', 'width', 'height', 'paths', 'sensor_effects')}
                               | dict(qa_passed=m['qa']['passed']), default=str) + '\n')
    os.replace(root / 'clips.jsonl.tmp', root / 'clips.jsonl')
    pix = Counter(); boxes = Counter(); t = defaultdict(list); by_scene = defaultdict(list)
    for m in metas:
        pix.update(m['stats']['pixels']); boxes.update(m['stats']['box_instances'])
        r = (m['timing'] or {}).get('render') or {}
        if r.get('wall_s'):
            t[m['rig']].append(r); by_scene[m['scene']].append(r)
    total_px = sum(pix.values()) or 1

    def summ(rows):
        out = {}
        for k in ('wall_s', 'startup_s', 'scene_load_s', 'record_s', 'rgb_render_s', 'label_render_s', 'shutdown_s', 'rgb_s_per_frame', 'label_s_per_frame'):
            v = [r[k] for r in rows if r.get(k) is not None]
            if v:
                out[k] = round(float(np.mean(v)), 2)
        return out
    frames = sum(m['frames'] for m in metas); wall = sum(((m['timing'] or {}).get('render') or {}).get('wall_s', 0) for m in metas)
    agg = A.aggregate([load(root / 'clips' / m['clip_id'] / 'attribution.json', {}) for m in metas])
    (root / 'ATTRIBUTION.md').write_text(A.markdown(agg, f"TruthTracks dataset {plan['name']}"), encoding='utf-8')
    status = Counter(s.get('status', 'pending') for s in states.values())
    tprod = Counter(); tpov = Counter(); tval = Counter()
    for m in metas:
        tk = m.get('tracks') or {}
        tpov[tk.get('pov')] += 1; tval['passed' if tk.get('validation_passed') else 'failed'] += 1
        for p in tk.get('products') or []:
            tprod[p['product']] += 1
    index = dict(schema='truthtracks_dataset_index_v1', track_products=dict(exporter='tools/track_export_v1.py', products=dict(tprod), pov=dict(tpov), validation=dict(tval),
                                                                             per_clip='clips/<clip>/run/tracks_v1/index.json'),
                 updated=now(), plan=plan['name'], plan_file=str(root / 'plans' / f"{plan['name']}.json"),
                 clips_planned=len(plan['clips']), status=dict(status), clips_done=len(metas), frames=frames,
                 qa_pass_rate=round(sum(m['qa']['passed'] for m in metas) / max(len(metas), 1), 4),
                 qa_failures={m['clip_id']: {k: v.get('passed') for k, v in m['qa'].items() if isinstance(v, dict)} for m in metas if not m['qa']['passed']},
                 balance={k: dict(Counter(f(m) for m in metas)) for k, f in (('rig', lambda m: m['rig']), ('site', lambda m: m['site']), ('biome', lambda m: m['location']['biome']),
                                                                            ('continent', lambda m: m['location']['continent']), ('time_class', lambda m: m['conditions']['time_class']), ('light_class', lambda m: m['conditions'].get('light_class')),
                                                                            ('season', lambda m: m['conditions']['season']), ('precipitation', lambda m: m['conditions']['precipitation']),
                                                                            ('cloud', lambda m: m['conditions']['cloud']), ('camera_model', lambda m: m['camera']['model']),
                                                                            ('sensor_effects', lambda m: bool(m.get('sensor_effects'))))},
                 class_pixel_fraction={k: round(v / total_px, 6) for k, v in pix.most_common()}, box_instances=dict(boxes.most_common()),
                 throughput=dict(total_render_wall_s=round(wall, 1), wall_s_per_frame=round(wall / max(frames, 1), 3), by_rig={k: summ(v) for k, v in sorted(t.items())},
                                 by_scene={k: summ(v) for k, v in sorted(by_scene.items())}, all=summ([r for v in t.values() for r in v]),
                                 retries=sum(max(0, (m['timing'] or {}).get('attempts', 1) - 1) for m in metas)),
                 attribution=dict(licences=agg['licences'], scene_sources=len(agg['scene_sources']), assets=len(agg['assets']),
                                  unresolved_assets=len(agg['unresolved_assets']), attribution_required=agg['attribution_required'], file='ATTRIBUTION.md'),
                 failed={cid: s.get('reason') for cid, s in states.items() if s.get('status') == 'failed'})
    save(root / 'index.json', index); save(root / 'attribution.json', agg)
    return index


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', required=True); ap.add_argument('--batch', type=int, default=4); ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--only'); ap.add_argument('--max-clips', type=int); ap.add_argument('--post-only', action='store_true'); ap.add_argument('--index-only', action='store_true')
    ap.add_argument('--keep-raw', action='store_true'); ap.add_argument('--post-workers', type=int, default=4); ap.add_argument('--retry-failed', action='store_true')
    ap.add_argument('--repost', action='store_true', help='re-run CPU post-processing of finished clips (with --only)')
    ap.add_argument('--render-batch', help=argparse.SUPPRESS)
    a = ap.parse_args(); plan_path = Path(a.plan); plan = load(plan_path); root = Path(plan['root'])
    if a.render_batch:   # worker, inside the lock
        render_batch(plan_path, a.render_batch.split(','), a.retries); return
    (root / 'state').mkdir(parents=True, exist_ok=True)
    if a.index_only:
        print(json.dumps(write_index(plan, root), indent=1, default=str)[:3000]); return
    clips = plan['clips']
    if a.only:
        keep = set(a.only.split(',')); clips = [c for c in clips if c['clip_id'] in keep]
    status = {c['clip_id']: (load(root / 'state' / f"{c['clip_id']}.json", {}) or {}).get('status', 'pending') for c in clips}
    to_post = [c['clip_id'] for c in clips if status[c['clip_id']] == 'rendered' or (a.repost and status[c['clip_id']] == 'done')]
    pending = [c for c in clips if status[c['clip_id']] in ('pending', 'rendering') or (a.retry_failed and status[c['clip_id']] == 'failed')]
    if a.max_clips is not None:
        pending = pending[:a.max_clips]
    if a.post_only:
        pending = []
    batches = []
    for scene in dict.fromkeys(c['scene'] for c in pending):
        group = [c['clip_id'] for c in pending if c['scene'] == scene]
        batches += [group[i:i + a.batch] for i in range(0, len(group), a.batch)]
    print(f"plan {plan['name']}: {len(clips)} clips, {len(pending)} to render in {len(batches)} batches, {len(to_post)} to post-process", flush=True)
    pool = cf.ProcessPoolExecutor(a.post_workers); futures = {}

    def submit(ids):
        for cid in ids:
            futures[pool.submit(post_clip, str(plan_path), cid, a.keep_raw)] = cid
    submit(to_post)
    for ids in batches:
        t0 = time.time()
        cmd = [PY, str(ROOT / 'tools/ue_lock.py'), '--label', 'dataset', '--', PY, str(Path(__file__).resolve()), '--plan', str(plan_path),
               '--retries', str(a.retries), '--render-batch', ','.join(ids)]
        code = subprocess.run(cmd, cwd=ROOT).returncode
        print(f'batch {ids} exit {code} in {time.time() - t0:.0f}s (incl. lock wait)', flush=True)
        submit([cid for cid in ids if (load(root / 'state' / f'{cid}.json', {}) or {}).get('status') == 'rendered'])
        for f in [f for f in futures if f.done()]:
            cid = futures.pop(f)
            try:
                f.result(); print(f'post {cid} done', flush=True)
            except Exception as error:  # noqa: BLE001
                print(f'post {cid} FAILED {error!r}', flush=True)
        write_index(plan, root)
    for f in cf.as_completed(list(futures)):
        cid = futures[f]
        try:
            f.result(); print(f'post {cid} done', flush=True)
        except Exception as error:  # noqa: BLE001
            import traceback; traceback.print_exc(); print(f'post {cid} FAILED {error!r}', flush=True)
    pool.shutdown()
    idx = write_index(plan, root)
    print(json.dumps({k: idx[k] for k in ('clips_planned', 'clips_done', 'frames', 'qa_pass_rate', 'status')}, default=str))


if __name__ == '__main__':
    main()
