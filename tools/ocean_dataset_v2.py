"""MIT. Truth Tracks ocean dataset v2: optical + SAR, 1 km x 1 km scenes, train / val / test splits.

    .venv/Scripts/python.exe tools/ocean_dataset_v2.py --out $TT_WORK_ROOT/Dataset/ocean_v2 pilot --clips 5
    .venv/Scripts/python.exe tools/ocean_dataset_v2.py --out $TT_WORK_ROOT/Dataset/ocean_v2 run --train-gb 200 --val-gb 20 --test-gb 10

Built on tools/ocean_dataset_v1.py / ocean_dataset_post_v1.py (imported and extended here, v1 files unchanged):
  scene      1 km x 1 km: SAR image and frame stacks cover 1000 x 1000 m (scene_half 500 m); the optical frame is sized
             so its footprint covers >= 1 km across (<= 4096 px); ships are placed across the whole km (recorded-window
             routes, pre-roll upstream).
  ships      per-type realistic speeds (data/dataset/ocean_ship_speeds_v2.json) drawn so the four equal-width speed
             bins over 0-20 m/s get comparable numbers; ~50 % straight, the rest arcs / S-turns / speed changes
             (tools/ship_manoeuvres_v2.py); planing-capable craft above the displacement guard use the kinematic
             planing model (motion_model per ship); fleet prep via tools/prepare_fleet_v2.py.
  optical    Unreal raw optics (-TTRawOptics: no vignette / grain / bloom / fringe / lens flare / eye adaptation / tone
             curve; linear half-float EXR), so no flat field and no 8-bit banding: optical/raw 16-bit pan (12-bit DN).
             Plus a true nadir orthographic ground-truth render of the same replay (optical/ortho, 0.25 m) and the
             satellite view orthorectified onto the sea surface (optical/orthorect, 0.5 m); labels in all three.
  SAR        tools/ocean_sar_v2.py: v1 products on the 1 km grid, mBP speeds = speed-bin centres, complex
             zero-velocity frames, neighbour-frame and coherent change (sar/frames/change_neighbors.npz).
  change     tools/change_products_v2.py: previous / next / symmetric (three-frame) and temporal-median change.
             SAR: stored. Optical: exact from the lossless 16-bit frames (change_products_v2.optical_change).
  splits     train / val / test roots with disjoint seeds, interleaved so each split has the same condition mix;
             each has its own manifest.json + index.jsonl; <out>/manifest.json is the global manifest.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocean_dataset_v1 as O              # noqa: E402
import ocean_dataset_post_v1 as P         # noqa: E402
import ship_manoeuvres_v2 as SM           # noqa: E402
import change_products_v2 as CP           # noqa: E402

ROOT = O.ROOT
VERSION = 'truthtracks_ocean_dataset_v2'
O.VERSION = VERSION
SCENE_M = 1000.0
HALF_M = SCENE_M / 2
ORTHO_GSD, ORTHO_PX = 0.25, 4096           # nadir ortho ground truth: 1024 m at 0.25 m
RECT_GSD, RECT_PX = 0.5, 2048              # orthorectified satellite view: 1024 m at 0.5 m
ORTHO_HEIGHT_M = 600.0
# size presets (--preset): what is stored per clip. full = everything; balanced / compact trade stored redundancy for clips
PRESETS = {
    'full': dict(ortho_stride=1, rect_stride=1, label_keep_every=20, complex_fraction=1.0, mbp_dtype='float16', change_store='all',
                 pan_stride=1, ortho_gsd=0.25, sar_frame_m=0.75),
    'balanced': dict(ortho_stride=2, rect_stride=5, label_keep_every=50, complex_fraction=0.10, mbp_dtype='uint8', change_store='coherence',
                     pan_stride=1, ortho_gsd=0.5, sar_frame_m=0.75),
    'compact': dict(ortho_stride=10, rect_stride=10, label_keep_every=100, complex_fraction=0.05, mbp_dtype='uint8', change_store='coherence',
                    pan_stride=2, ortho_gsd=0.5, sar_frame_m=1.0),
}
STORE_V2 = dict(PRESETS['full'], preset='full')
MAX_FRAME_PX = 4096
SPEEDS2_FILE = ROOT / 'data/dataset/ocean_ship_speeds_v2.json'
SPEEDS2 = json.loads(SPEEDS2_FILE.read_text(encoding='utf-8'))
SPLITS = {'train': dict(seed=1001, gb=200.0), 'val': dict(seed=2002, gb=20.0), 'test': dict(seed=3003, gb=10.0)}
PILOT_SEED = 9009
BIN_WEIGHTS = (1.4, 0.7, 0.85, 1.9)   # tuned on 150 dry-run scenarios (837 ships) for ~25 % per mBP bin
VERSIONS = dict(dataset=VERSION, optical_pipeline_version='truthtracks_ocean_optical_pan_v2',
                optical_render='truthtracks_dataset_optics_v2 (UE -TTRawOptics, linear half-float EXR, ZIP)',
                ortho='truthtracks_ortho_camera_v1 (UE nadir orthographic pass)', orthorect='truthtracks_orthorect_v1',
                sar='truthtracks_ocean_sar_v2', sar_frames='truthtracks_ocean_sar_frames_v2', change=CP.VERSION,
                fleet='prepare_fleet_v2 + ship_manoeuvres_v2', labels='truthtracks_labels_v1_1 + shapes_v1 + ortho_labels_v1',
                tracks='track_export_v1 (satellite POV)')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def h32(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def ceil16(x):
    return int(math.ceil(x / 16.0) * 16)


# ============================================================================================ scenario
_sample_v1 = O.sample_scenario
_camera_path_v1 = O.camera_path
_stage_plan_v1 = O.stage_plan


def speed_model(model):
    return SPEEDS2['models'].get(model)


# False-positive / sparse-scene splits (cmd 'fp'): exact ship count and featured size class per clip, keyed by the split
# seed and clip index. Everything else (sea state, geometry, SAR) is sampled exactly as for the main splits.
FP_SEEDS = {'train_fp': 1101, 'val_fp': 2202}
FP_PLAN = {
    1101: [(0, None)] * 8 + [(1, 'small_under_15m'), (1, 'small_under_15m'), (1, 'boat_15_40m'), (1, 'boat_15_40m'),
                             (1, 'medium_40_100m'), (1, 'medium_40_100m'), (1, 'large_100_200m'), (1, 'very_large_200m_plus')],
    2202: [(0, None), (0, None), (1, 'boat_15_40m'), (1, 'large_100_200m')],
}


def fp_override(sc, clip_id, seed, models):
    """Apply FP_PLAN: n ships (0 or 1), featured hull of the requested size class (round-robin within the class)."""
    plan = FP_PLAN.get(int(seed))
    if plan is None:
        return sc
    idx = int(''.join(ch for ch in clip_id if ch.isdigit()) or 0)
    n, cls = plan[idx % len(plan)]
    if n == 0:
        # the Unreal fleet loader needs >= 1 actor: an empty scene carries one 4.5 m row boat that stage_fleet moves
        # DECOY_OFFSET_M away (outside the 1 km SAR scene, the optical frame and the ortho), so no sensor sees a ship
        fleet = ['Ship_RowBoat']
    else:
        hulls = sorted(k for k in models if O.size_class(models[k]['length_m']) == cls and speed_model(k))
        fleet = [hulls[h32('%s/%d' % (clip_id, int(seed))) % len(hulls)]]   # varied hull within the class
    sc['ships'].update(models=fleet, featured_model=fleet[0] if fleet else None, featured_size_class=cls,
                       size_classes=[O.size_class(models[m]['length_m']) for m in fleet],
                       speed_fraction=sc['ships']['speed_fraction'][:len(fleet)], fp_split=dict(n_ships=n, size_class=cls),
                       fp_decoy=(n == 0))
    return sc


# the Unreal water mesh only refines ship contacts within --coastal-detail-radius (1400 m) of the scene origin, so the
# decoy sits at a fixed point 1.27 km out (outside the 1 km SAR scene, the 1024 m ortho and the ship placement disc),
# at its minimum speed (0.5 m/s: SAR azimuth shift <= ~90 m, route <= 5 m)
DECOY_TARGET_M = (900.0, 900.0)


def decoy_shift(fdir, target=DECOY_TARGET_M):
    """Move every actor of a prepared fleet so its mean position is at `target` (constant horizontal offset; fleet.bin
    TTF1 samples: x, y, z, vx, vy, vz, quaternion, angular rate per actor and tick); manifest binary hash updated.
    Used for empty fp scenes."""
    import struct
    b = fdir / 'fleet.bin'
    raw = bytearray(b.read_bytes())
    magic, ver, count, ticks, step = struct.unpack_from('<4sIIId', raw, 0)
    a = np.frombuffer(bytes(raw[24:]), '<f8').reshape(ticks, count, 13).copy()
    offset = (target[0] - float(a[:, :, 0].mean()), target[1] - float(a[:, :, 1].mean()))
    a[:, :, 0] += offset[0]; a[:, :, 1] += offset[1]
    b.write_bytes(bytes(raw[:24]) + a.astype('<f8').tobytes())
    m = json.loads((fdir / 'manifest.json').read_text())
    m['binary_sha256'] = hashlib.sha256(b.read_bytes()).hexdigest()
    m['fp_decoy'] = dict(offset_m=list(offset), target_m=list(target), note='empty scene: the single actor was moved outside every sensor footprint')
    (fdir / 'manifest.json').write_text(json.dumps(m, indent=1))


def sample_scenario(clip_id, seed, args, models):
    sc = fp_override(_sample_v1(clip_id, seed, args, models), clip_id, seed, models)
    sc['schema'] = VERSION
    sc['sar']['scene_half_m'] = HALF_M
    rng = np.random.default_rng([seed, h32(clip_id), 77])
    edges, centres = SM.speed_bins(0.0, SM.SPEED_MAX, 4)
    pool = sorted(k for k in models if speed_model(k))
    slots = []
    for i, (m, cls) in enumerate(zip(sc['ships']['models'], sc['ships']['size_classes'])):
        cands = [m] if i == 0 else [k for k in pool if O.size_class(models[k]['length_m']) == cls] or [m]

        def reach(k):
            lo, hi = speed_model(k)['effective_range_mps'] if speed_model(k) else (0.5, 3.0)
            return [b for b in range(4) if min(hi, edges[b + 1]) - max(lo, edges[b], SM.SPEED_MIN) > 0.05]
        bins = sorted({b for k in cands for b in reach(k)})
        # most size classes reach 5-10 m/s: down-weight that bin so the four mBP bins fill about evenly (pilot check)
        w = np.array([BIN_WEIGHTS[x] for x in bins])
        b = int(rng.choice(bins, p=w / w.sum()))
        ks = [k for k in cands if b in reach(k)]
        k = str(rng.choice(ks))
        lo, hi = speed_model(k)['effective_range_mps'] if speed_model(k) else (0.5, 3.0)
        a_, b_ = max(lo, edges[b], SM.SPEED_MIN), min(hi, edges[b + 1])
        v = float(rng.uniform(a_, b_))
        L = models[k]['length_m']
        planing = bool(speed_model(k) and speed_model(k)['planing_capable'] and v > speed_model(k)['displacement_cap_mps'])
        man = SM.sample(rng, L, v, (lo, hi), planing)
        slots.append(dict(slot=i, model=k, speed_mps=round(v, 3), speed_bin=b, motion_model=man['motion_model'], manoeuvre=man))
    sc['ships']['models'] = [s['model'] for s in slots]
    sc['ships']['size_classes'] = [O.size_class(models[s['model']]['length_m']) for s in slots]
    sc['ships']['speed_fraction'] = [float(s['slot']) for s in slots]     # carries the slot index through v1 trimming
    if sc['ships'].get('fp_decoy') and slots:     # empty fp scene: the off-scene decoy hull at its minimum speed
        lo_, hi_ = speed_model(slots[0]['model'])['effective_range_mps']
        man = SM.sample(np.random.default_rng([seed, h32(clip_id), 78]), models[slots[0]['model']]['length_m'], lo_, (lo_, hi_), False)
        slots[0].update(speed_mps=round(lo_, 3), speed_bin=0, motion_model=man['motion_model'], manoeuvre=man)
    sc['ships']['v2_slots'] = slots
    sc['ships']['speed_bins_mps'] = edges
    sc['ships']['mbp_speeds_mps'] = centres
    sc['ships']['speeds_file'] = str(SPEEDS2_FILE.relative_to(ROOT))
    sc['ships']['speeds_file_sha256'] = sha(SPEEDS2_FILE)
    return sc


def camera_path(sc, ps):
    """Optical frame sized so the footprint covers >= 1 km across at the narrowest frame (square, <= 4096 px)."""
    cp, frames = _camera_path_v1(sc, ps)
    g = min(min(f['gsd_cross_m'] for f in frames), min(f['gsd_along_m'] for f in frames))
    W = min(MAX_FRAME_PX, ceil16(SCENE_M * 1.03 / g))
    sc['optical']['frame_px'] = [W, W]
    sc['optical']['frame_px_rule'] = 'ceil16(1030 m / min GSD), <= %d px: footprint >= 1 km across' % MAX_FRAME_PX
    return _camera_path_v1(sc, ps)


def stage_plan(clip, seed, args, models):
    sc = _stage_plan_v1(clip, seed, args, models)
    if sc['ships'].get('v2_applied'):
        return sc
    slots = {int(s['slot']): s for s in sc['ships']['v2_slots']}
    kept = [slots[int(round(u))] for u in sc['ships']['speed_fraction']]
    sc['ships']['models'] = [s['model'] for s in kept]
    sc['ships']['speeds_mps'] = [s['speed_mps'] for s in kept]
    sc['ships']['manoeuvres'] = [dict(s['manoeuvre'], v0=s['speed_mps']) for s in kept]
    sc['ships']['motion_models'] = [s['motion_model'] for s in kept]
    sc['ships']['speed_bins'] = [s['speed_bin'] for s in kept]
    sc['ships']['speed_rule'] = ('v2: per slot, size class kept; speed bin b uniform over the bins the class can reach, hull '
                                 'uniform among those reaching b, speed uniform over bin b x the hull effective range '
                                 '(ocean_ship_speeds_v2.json); planing_capable hulls above their displacement cap use '
                                 'kinematic_planing_v1')
    sc['ships']['route_model'] = 'recorded_window_v2_manoeuvres'
    sc['ships']['v2_applied'] = True
    sc['versions'] = dict(VERSIONS)
    op = sc['optical']
    sc['ortho'] = dict(center_e_m=float(sc['geometry']['aimpoint_enu_m'][0]), center_n_m=float(sc['geometry']['aimpoint_enu_m'][1]),
                       # 600 m: an orthographic camera at the satellite proxy height (~2-4 km) shows a ~17 m disc artefact at the
                       # frame centre; at 600 m it is absent (pilot c000003). Projection is height-independent (ortho).
                       height_m=ORTHO_HEIGHT_M, near_m=1.0, width_m=ORTHO_PX * ORTHO_GSD, px=int(round(ORTHO_PX * ORTHO_GSD / STORE_V2['ortho_gsd'])),
                       gsd_m=STORE_V2['ortho_gsd'], orthorect_px=RECT_PX, orthorect_gsd_m=RECT_GSD)
    (clip.dir / 'ortho_camera_request.json').write_text(json.dumps(sc['ortho'], indent=1))
    (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
    return sc


# ============================================================================================ fleet / render
def stage_fleet(clip, sc, args):
    fdir = clip.dir / 'fleet'
    if (fdir / 'manifest.json').is_file() and clip.state().get('fleet') == 'done':
        return fdir
    if fdir.exists():
        shutil.rmtree(fdir)
    s = sc['sea']
    models = list(sc['ships']['models'])
    speeds = list(sc['ships']['speeds_mps'])
    mans = [dict(m) for m in sc['ships']['manoeuvres']]
    for attempt in range(6):
        t0 = time.perf_counter()
        mf = clip.dir / 'fleet_manoeuvres.json'
        mf.write_text(json.dumps(mans, indent=1))
        cmd = [str(O.PY), str(ROOT / 'tools/prepare_fleet_v2.py'), '--ship-manoeuvres', str(mf),
               '--route-seed', str(h32(sc['clip'] + str(sc['seed'])) + attempt),
               '--scene', str(ROOT / 'data/scenes' / (sc['scene']['name'] + '.json')),
               '--output', str(fdir), '--duration', '%g' % O.DURATION, '--ship-fleet', json.dumps(models), '--aircraft', '0',
               '--seed', str(O.FLEET_SEED), '--utc', O.utc_start(sc), '--static-water',
               '--seakeeping', 'spectral_pressure', '--ocean-grid', str(s['ocean_grid']), '--ocean-wind', str(s['wind_u10_mps']),
               '--ocean-fetch', str(s['fetch_m']), '--ocean-wind-from', str(s['wind_from_deg']), '--ocean-seed', str(s['ocean_seed']),
               '--placement-radius', '%.3f' % O.radius_for(sc, attempt), '--ship-workers', '3',
               '--ship-speeds', json.dumps([float(v) for v in speeds]), '--route-fit', 'recorded', '--max-froude', '0.45']
        with open(clip.dir / 'fleet.log', 'w') as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
        clip.log('fleet attempt %d exit %d in %.0f s (%s)' % (attempt, r.returncode, time.perf_counter() - t0, models))
        if r.returncode == 0:
            sc['ships'].update(models_prepared=models, speeds_prepared_mps=speeds, manoeuvres_prepared=mans,
                               motion_models_prepared=[m['motion_model'] for m in mans], fleet_seed_used=O.FLEET_SEED,
                               placement_radius_used_m=O.radius_for(sc, attempt))
            sc['timing'] = dict(sc.get('timing', {}), fleet_s=time.perf_counter() - t0)
            (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
            if sc['ships'].get('fp_decoy'):
                decoy_shift(fdir)
                clip.log('fp empty scene: decoy row boat moved to %s m (E, N)' % (DECOY_TARGET_M,))
            clip.mark(fleet='done')
            return fdir
        if fdir.exists():
            shutil.rmtree(fdir)
        txt = (clip.dir / 'fleet.log').read_text(errors='replace')

        def drop(i, why):
            sc['ships'].setdefault(why, []).append(models[i])
            for lst in (models, speeds, mans):
                lst.pop(i)
        bad = set(re.findall(r'Spectral ship (\S+) failed: Ship exceeds', txt))
        if bad and len(models) > 2:
            for i in reversed([i for i, m in enumerate(models) if m in bad and i > 0]):
                drop(i, 'dropped_outside_envelope')
        elif 'Cannot fit a collision-separated' in txt and re.search(r'route for ([0-9.]+) m ship', txt) and len(models) > 2:
            Lf = float(re.search(r'route for ([0-9.]+) m ship', txt).group(1))
            cand = [i for i, m in enumerate(models) if abs(O.cat_len(m) - Lf) < 0.6]
            # v2: never drop the featured (first) hull; drop the smallest other hull instead when it is the one failing
            cand = [i for i in cand if i > 0] or [min(range(1, len(models)), key=lambda i: O.cat_len(models[i]))]
            drop(cand[-1], 'dropped_no_route')
        elif len(models) > 2 and attempt >= 1:
            drop(len(models) - 1, 'dropped_placement')
    raise RuntimeError('fleet preparation failed (see fleet.log)')


_render_cmd_v1 = O.render_command


def render_command(clip, sc, report):
    a = _render_cmd_v1(clip, sc, report)
    a += ['--raw-optics', '--ortho-camera', str(clip.dir / 'ortho_camera_request.json'),
          # 1 km scenes at up to 4096 px: the ship-contact water refinement needs more than the default triangle budget
          '--coastal-triangle-budget', '4000000', '--coastal-detail-radius', '1400']
    if len(sc['ships'].get('models_prepared') or sc['ships']['models']) >= 6 or sc.get('render_retry') == 'coarse_contacts':
        # busy scenes: coarser far-field water (16 px edges, default 10) leaves the 4 M triangle budget for ship contacts
        # (train/c000014: 11 ships, extreme sea, contact misses at the default)
        # contact refinement covers each ship's whole route at 0.25 / 0.5 / 1 m (by hull length); x2 keeps it near the
        # satellite GSD (0.27-0.6 m) and inside the 4 M triangle budget
        a += ['--coastal-edge-pixels', '16', '--coastal-contact-scale', '2']
    return a


def wait_gpu_pause(root):
    for r in {Path(root), Path(root).parent}:
        if (r / 'PAUSE_GPU').exists():
            return _wait_v1(r)
    return _wait_v1(root)


_wait_v1 = O.wait_gpu_pause
_stage_render_v1 = O.stage_render


def _rmtree_force(path):
    import os
    import stat

    def onerr(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(path, onerror=onerr)


def stage_render(clip, sc, args):
    """v1 stage_render; an existing ue_run (re-render) is removed first, including Unreal's read-only files."""
    if clip.state().get('render') != 'done' and (clip.dir / 'ue_run').exists():
        _rmtree_force(clip.dir / 'ue_run')
    try:
        return _stage_render_v1(clip, sc, args)
    except RuntimeError:
        # water-mesh budget overflow around many / fast ships ("COASTAL_DETAIL_FROZEN ... limited=1 ... misses=N"):
        # retry once with coarse ship-contact spacing (x2) and coarser far-field water
        rep = P.load_json(clip.dir / 'render_report.json') if (clip.dir / 'render_report.json').is_file() else {}
        log = Path(rep.get('log', '')) if rep.get('log') else None
        txt = log.read_text(errors='replace') if log and log.is_file() else ''
        m = re.findall(r'COASTAL_DETAIL_FROZEN[^\n]*limited=1[^\n]*misses=([0-9]+)', txt)
        if not m or int(m[-1]) == 0 or sc.get('render_retry'):
            raise
        clip.log('render: water mesh budget overflow (%s contact misses); retrying with coarse contacts' % m[-1])
        sc['render_retry'] = 'coarse_contacts'
        (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
        if (clip.dir / 'ue_run').exists():
            _rmtree_force(clip.dir / 'ue_run')
        return _stage_render_v1(clip, sc, args)

# ============================================================================================ post: optical
def read_exr_rgb(path):
    from exr_fast import read_exr   # bit-identical to labels_v1.read_exr, ~10x faster
    ch = read_exr(path, channels=('R', 'G', 'B'))
    return np.stack([ch['R'].astype(np.float32), ch['G'].astype(np.float32), ch['B'].astype(np.float32)], -1)


def _mp4(frames, path, fps):
    try:
        from rfecho.videosar import write_mp4
        write_mp4(frames, str(path), fps=fps)
    except Exception as e:  # noqa: BLE001
        print('mp4 failed', path, e)


POST_FRAME_WORKERS = 6
_MTF = {}


def _mtf(shape, op, ifov):
    key = (shape, ifov)
    if key not in _MTF:
        from satellite_video_v1 import annular_mtf
        h0, w0 = shape
        fy = np.fft.fftfreq(h0)[:, None]
        fx = np.fft.rfftfreq(w0)[None, :]
        rho = np.hypot(fx, fy)
        lam = op['effective_wavelength_um'] * 1e-6
        fcut = op['aperture_m'] * ifov / lam
        _MTF[key] = ((annular_mtf(rho / fcut, op['central_obscuration']) * np.abs(np.sinc(fx) * np.sinc(fy)) *
                      np.exp(-2 * np.pi ** 2 * op['jitter_sigma_px'] ** 2 * rho ** 2) *
                      np.exp(np.log(op['aberration_mtf_at_nyquist']) * (rho / .5) ** 2)).astype(np.float32), fcut, fx)
    return _MTF[key]


def _pan_frame(a):
    """One satellite pan frame (sensor model, noise stream seeded per frame) -> 16-bit PNG; returns display data."""
    k, f, out, op, wts, T, path, e_per_unit, rn, gain, dark_dn, bits, seed = a
    x = read_exr_rgb(f) @ wts
    mtf = _mtf(x.shape, op, op['ifov_rad'])[0]
    L = np.fft.irfft2(np.fft.rfft2(x * T + path) * mtf, s=x.shape)
    e = np.clip(L, 0, None).astype(np.float32) * e_per_unit
    rng = np.random.default_rng(seed + [k])
    e = e + rng.standard_normal(e.shape, dtype=np.float32) * np.sqrt(e + rn ** 2)
    dn = np.clip(np.round(dark_dn + e / gain), 0, 2 ** bits - 1).astype(np.uint16)
    P.write_png16(out, dn)
    return k, (dn[::4, ::4].astype(np.float32) - dark_dn) if k % 12 == 0 else None, dn[::2, ::2]


def _ortho_frame(a):
    k, f, out, wts, o_scale = a
    dn = np.clip(np.round(np.nan_to_num(np.clip(read_exr_rgb(f) @ wts, 0, None), nan=0.0, posinf=0.0) * o_scale), 0, 65535).astype(np.uint16)
    P.write_png16(out, dn)
    return k, dn[::4, ::4]


def _rect_frame(a):
    k, raw, out, r, ce, cn, n, gsd = a
    from PIL import Image
    from scipy.ndimage import map_coordinates
    c = (np.arange(n) - (n - 1) / 2) * gsd
    E = np.broadcast_to(ce + c[None, :], (n, n))
    N = np.broadcast_to(cn - c[:, None], (n, n))
    M = np.array([[float(r['world_to_camera_%d%d' % (i, j)]) for j in range(4)] for i in range(3)])
    fx, fy, cx, cy = (float(r[x]) for x in ('fx', 'fy', 'cx', 'cy'))
    X = M[:, 0, None, None] * E + M[:, 1, None, None] * N + M[:, 3, None, None]   # z_up = 0 (still water)
    out_ = map_coordinates(np.asarray(Image.open(raw)).astype(np.float32), [fy * X[1] / X[2] + cy, fx * X[0] / X[2] + cx],
                           order=1, mode='constant', cval=0.0)
    P.write_png16(out, np.clip(np.round(out_), 0, 65535).astype(np.uint16))
    return k, out_[::2, ::2]


def optical_sensor_v2(clip, sc):
    """Linear raw-optics EXR -> 1 m telescope pan frame camera (v1 sensor model; no flat field, no sRGB decode)."""
    from satellite_video_v1 import annular_mtf
    from PIL import Image
    op = sc['optical']
    files = sorted((clip.dir / 'ue_run/images/rgb').glob('*.exr'))
    if not files:
        raise RuntimeError('no raw-optics EXR frames (render with --raw-optics)')
    frames = P.load_json(clip.dir / 'optical_frames.json')
    out_raw = clip.dir / 'optical/raw'
    if out_raw.exists():
        shutil.rmtree(out_raw)
    out_raw.mkdir(parents=True)
    rng = np.random.default_rng([sc['seed'], h32(sc['clip']), 4242])
    ifov = op['ifov_rad']
    wts = P.pan_weights(op).astype(np.float32)
    first = read_exr_rgb(files[0])
    h0, w0 = first.shape[:2]
    fy = np.fft.fftfreq(h0)[:, None]
    fx = np.fft.rfftfreq(w0)[None, :]
    rho = np.hypot(fx, fy)
    lam = op['effective_wavelength_um'] * 1e-6
    fcut = op['aperture_m'] * ifov / lam
    mtf = (annular_mtf(rho / fcut, op['central_obscuration']) * np.abs(np.sinc(fx) * np.sinc(fy)) *
           np.exp(-2 * np.pi ** 2 * op['jitter_sigma_px'] ** 2 * rho ** 2) *
           np.exp(np.log(op['aberration_mtf_at_nyquist']) * (rho / .5) ** 2)).astype(np.float32)
    nyq = float(np.interp(0.5, fx[0], mtf[0]))
    sun = sc['geometry']['sun_elevation_deg']
    illum = max(math.sin(math.radians(sun)) if sun > 0 else 0.02 * math.exp(sun / 2.0) + 2e-5, 2e-5)
    fw, rn, bits = op['full_well_e'], op['read_noise_e'], op['bit_depth']
    dark_dn = 64.0
    gain = fw / (2 ** bits - 1 - dark_dn)
    mid = read_exr_rgb(files[len(files) // 2]) @ wts
    ref = max(float(np.percentile(mid, 99.5)), 1e-9)
    e_per_unit = 0.7 * fw * min(illum / 0.5, 1.6) / ref
    hp = float(np.median([f['proxy_height_m'] for f in frames]))
    el = float(np.median([f['sat_elevation_deg'] for f in frames]))
    am = 1.0 / max(math.sin(math.radians(el)), 0.15)
    tau = 0.0088 * op['effective_wavelength_um'] ** -4.05 * math.exp(-hp / 8000.0)
    T = math.exp(-tau * am)
    path = (1 - T) * 0.25 * float(np.percentile(mid, 99))
    # frames in parallel processes; the noise stream of frame k is default_rng([seed, clip, 4242, k])
    seed = [int(sc['seed']), h32(sc['clip']), 4242]
    jobs = [(k, f, out_raw / ('%06d.png' % k), op, wts, T, path, e_per_unit, rn, gain, dark_dn, bits, seed)
            for k, f in enumerate(files) if k % STORE_V2['pan_stride'] == 0]   # size preset: pan at fps / pan_stride
    stats, small = [], []
    with cf.ProcessPoolExecutor(POST_FRAME_WORKERS) as ex:
        for k, st_, sm_ in ex.map(_pan_frame, jobs):
            if st_ is not None:
                stats.append(st_)
            small.append(sm_)
    allv = np.stack(stats)
    lo, hi = float(np.percentile(allv, 1)), float(np.percentile(allv, 99.7))
    gam = 1 / 2.2
    disp = [(np.clip((d.astype(np.float32) - dark_dn - lo) / max(hi - lo, 1), 0, 1) ** gam * 255).astype(np.uint8) for d in small]
    _mp4(disp, clip.dir / 'optical/optical.mp4', op['fps'])
    rec = dict(model='truthtracks_ocean_optical_pan_v2', optical_pipeline_version=VERSIONS['optical_pipeline_version'],
               band=op['band'], band_um=op['band_um'], frames=len(files), frame_px=[w0, h0], ifov_rad=ifov, aperture_m=op['aperture_m'],
               central_obscuration=op['central_obscuration'], pixel_pitch_um=op['pixel_pitch_um'],
               focal_length_m=op['pixel_pitch_um'] * 1e-6 / ifov, f_number=op['pixel_pitch_um'] * 1e-6 / ifov / op['aperture_m'],
               gsd=dict(cross_m=[min(f['gsd_cross_m'] for f in frames), max(f['gsd_cross_m'] for f in frames)],
                        along_look_m=[min(f['gsd_along_m'] for f in frames), max(f['gsd_along_m'] for f in frames)],
                        footprint_cross_m_min=w0 * min(f['gsd_cross_m'] for f in frames)),
               mtf=dict(model='annular diffraction x square-pixel sinc x Gaussian jitter x aberration', mtf_at_nyquist=nyq,
                        cutoff_cycles_per_px=fcut),
               pan_weights_rgb=dict(R=float(wts[0]), G=float(wts[1]), B=float(wts[2])), illumination_factor=illum,
               sun_elevation_deg=sun, electrons_per_linear_unit=e_per_unit, gain_e_per_dn=gain, dark_dn=dark_dn,
               read_noise_e=rn, full_well_e=fw, bit_depth=bits,
               atmosphere=dict(proxy_height_m=hp, airmass=am, rayleigh_tau_above_proxy=tau, transmittance=T, path_radiance_linear=path),
               display=dict(lo_dn=lo, hi_dn=hi, gamma=gam, mp4='optical.mp4 (half resolution preview)'),
               flat_field=dict(applied=False, note='v2 renders with the Unreal vignette and all lens / film effects off (raw optics); no correction needed'),
               source=dict(encoding='OpenEXR RGBA half, linear scene colour x physical exposure (no tone curve)', frames=len(files)),
               limits='render at detector sampling; relative radiometry (Unreal exposure x solar illumination); pan from rendered RGB with NIR approximated from red')
    (clip.dir / 'optical/optical_meta.json').write_text(json.dumps(rec, indent=1, default=float))
    return rec


def ortho_products(clip, sc, opt_meta):
    """Nadir ortho ground truth (clean pan, same DN scale as the satellite pan, no MTF / noise) and the satellite pan
    orthorectified onto the still-water plane of the same ground grid."""
    from scipy.ndimage import map_coordinates
    oc = P.load_json(clip.dir / 'ue_run/images/ortho_camera.json')
    files = sorted((clip.dir / 'ue_run/images/ortho').glob('*.exr'))
    wts = np.array([opt_meta['pan_weights_rgb'][k] for k in 'RGB'], np.float32)
    dark, gain, bits = opt_meta['dark_dn'], opt_meta['gain_e_per_dn'], opt_meta['bit_depth']
    e_per = opt_meta['electrons_per_linear_unit']
    T, path = opt_meta['atmosphere']['transmittance'], opt_meta['atmosphere']['path_radiance_linear']
    lo, hi, gam = opt_meta['display']['lo_dn'], opt_meta['display']['hi_dn'], opt_meta['display']['gamma']
    od = clip.dir / 'optical/ortho'
    rd = clip.dir / 'optical/orthorect'
    for d in (od, rd):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    disp_o, disp_r = [], []
    # ortho ground truth: linear radiance in 16 bits at its own clip-constant scale (99.9th percentile of the mid frame at
    # 50000), so night / twilight scenes are not crushed to the dark level of the 12-bit satellite DN scale
    mid_L = read_exr_rgb(files[len(files) // 2]) @ wts
    good = mid_L[np.isfinite(mid_L) & (mid_L > 0)]   # moonless night: denormal / non-finite half floats must not set the scale
    p999 = float(np.percentile(good, 99.9)) if good.size > 1000 else 0.0
    o_scale = 50000.0 / p999 if p999 > 1e-9 else 0.0   # 0: the scene is black at this exposure; stored as zeros
    o_lo, o_hi = None, None
    ojobs = [(k, f, od / ('%06d.png' % k), wts, o_scale) for k, f in enumerate(files) if k % STORE_V2['ortho_stride'] == 0]
    with cf.ProcessPoolExecutor(POST_FRAME_WORKERS) as ex:
        osmall = [d for _, d in ex.map(_ortho_frame, ojobs)]
    o_lo, o_hi = float(np.percentile(osmall[0], 1)), float(np.percentile(osmall[0], 99.7))
    disp_o = [(np.clip((d.astype(np.float32) - o_lo) / max(o_hi - o_lo, 1), 0, 1) ** gam * 255).astype(np.uint8) for d in osmall]
    # orthorectification: per frame, the label-pass camera (mid-exposure) maps the sea-surface grid into the pan frame
    cams = P.read_csv(clip.dir / 'ue_run/labels/label_samples.csv')
    raws = sorted((clip.dir / 'optical/raw').glob('*.png'))
    n = RECT_PX
    # file name = frame index (pan presets may store every pan_stride-th frame); keyframes every rect_stride frames
    rjobs = [(int(rp.stem), rp, rd / rp.name, cams[min(int(rp.stem), len(cams) - 1)], oc['center_e_m'], oc['center_n_m'], n, RECT_GSD)
             for rp in raws if int(rp.stem) % STORE_V2['rect_stride'] == 0]
    with cf.ProcessPoolExecutor(POST_FRAME_WORKERS) as ex:
        disp_r = [(np.clip((d - dark - lo) / max(hi - lo, 1), 0, 1) ** gam * 255).astype(np.uint8) for _, d in ex.map(_rect_frame, rjobs)]
    _mp4(disp_o, od / 'ortho.mp4', sc['optical']['fps'])
    _mp4(disp_r, rd / 'orthorect.mp4', sc['optical']['fps'])
    meta = dict(schema='truthtracks_ocean_ortho_v1',
                ortho=dict(dir='optical/ortho', frames=len(list(od.glob('*.png'))), px=oc['px'], gsd_m=oc['gsd_m'], center_e_m=oc['center_e_m'],
                           center_n_m=oc['center_n_m'], width_m=oc['width_m'], encoding='16-bit PNG, linear pan radiance x radiance_scale (no dark offset, no noise, no telescope MTF, no '
                           'atmosphere path term); radiance_scale puts the mid-frame 99.9th percentile at 50000', radiance_scale=o_scale,
                           pan_equivalent='satellite DN ~= dark_dn + (value / radiance_scale) x transmittance x electrons_per_linear_unit / gain (+ path)',
                           display=dict(lo=o_lo, hi=o_hi), projection=oc['pixel_convention'], time=oc['time']),
                orthorect=dict(dir='optical/orthorect', frames=len(list(rd.glob('*.png'))), px=n, gsd_m=RECT_GSD, center_e_m=oc['center_e_m'],
                               center_n_m=oc['center_n_m'], method='satellite pan (optical/raw) resampled bilinearly onto the still-water plane '
                               '(z = 0 scene ENU) with the per-frame label-pass camera (labels/label_samples.csv); objects above the '
                               'water lean away from the satellite (relief displacement, height x cot(elevation)); 0 = outside the frame',
                               pixel_convention='as ortho, with gsd_m = %g and px = %d' % (RECT_GSD, n)),
                stored=dict(preset=STORE_V2['preset'], ortho_frame_stride=STORE_V2['ortho_stride'], orthorect_frame_stride=STORE_V2['rect_stride'],
                            note='file names keep the frame index; ortho_labels.json covers every frame'),
                versions=dict(ortho=VERSIONS['ortho'], orthorect=VERSIONS['orthorect']))
    (clip.dir / 'optical/ortho_meta.json').write_text(json.dumps(meta, indent=1, default=float))
    return meta


def ortho_labels(clip, sc, ortho_meta):
    """labels/ortho_labels.json: per frame and ship, the plan-view footprint (shapes_v1 world.footprint_enu) in ENU and
    in the ortho / orthorect pixel grids, plus boxes. Footprints are ground truth in both ground geometries."""
    sd = clip.dir / 'ue_run/labels/shapes'
    ships = {s['id']: s for s in P.load_json(clip.dir / 'ships.json')['ships']}
    grids = {k: (ortho_meta[k]['center_e_m'], ortho_meta[k]['center_n_m'], ortho_meta[k]['gsd_m'], ortho_meta[k]['px']) for k in ('ortho', 'orthorect')}
    frames = []
    for f in sorted(sd.glob('[0-9]*.json')):
        doc = P.load_json(f)
        objs = []
        for o in doc.get('objects', []):
            tid = o.get('track_id') or o.get('target_id')
            sid = next((s for s in ships if tid == s or str(tid).endswith(s)), None)
            fp = (o.get('world') or {}).get('footprint_enu')
            if sid is None or not fp:
                continue
            rec = dict(id=sid, footprint_enu=[p['exterior'] for p in fp], footprint_area_m2=o['world'].get('footprint_area_m2'))
            for g, (ce, cn, gsd, px) in grids.items():
                polys = []
                for p in fp:
                    a = np.asarray(p['exterior'], float)
                    polys.append(np.round(np.column_stack([(a[:, 0] - ce) / gsd + (px - 1) / 2, (cn - a[:, 1]) / gsd + (px - 1) / 2]), 2).tolist())
                allp = np.concatenate([np.asarray(q) for q in polys])
                rec[g] = dict(polygons_px=polys, box_px=[float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max())],
                              in_image=bool(allp[:, 0].max() > 0 and allp[:, 0].min() < px and allp[:, 1].max() > 0 and allp[:, 1].min() < px))
            objs.append(rec)
        frames.append(dict(frame=doc['frame'], time_s=doc.get('time_s'), ships=objs))
    out = dict(schema='truthtracks_ocean_ortho_labels_v1', grids={g: dict(center_e_m=v[0], center_n_m=v[1], gsd_m=v[2], px=v[3]) for g, v in grids.items()},
               note='footprint = plan-view outline of the posed ship mesh (true ground position at the label time); in the orthorect view '
                    'the hull at the waterline is at the footprint, superstructure leans away from the satellite', frames=frames)
    (clip.dir / 'labels').mkdir(exist_ok=True)
    (clip.dir / 'labels/ortho_labels.json').write_text(json.dumps(out, separators=(',', ':')))
    return out


def ring_metric(clip):
    """Vignette / ring QA on the temporal-median pan frame (10 frames).
    A smooth 2-D quadratic (1, x, y, x^2 - y^2, xy, x^2 + y^2) is fitted robustly; the real scene has smooth gradients
    across an oblique frame (sky reflection / glint vs view angle), which are not lens artefacts.
      radial_pct     = symmetric x^2 + y^2 term at the corner (r^2 = 2) relative to the centre level: a vignette
                       (v1: -48 %) shows here, a linear / saddle-shaped sky gradient does not.
      ring_rms / max = ripple of the per-annulus MEDIAN of the residual after the fit (rings are high-frequency radial
                       structure; ships, wakes and whitecaps do not bias an annulus median)."""
    from PIL import Image
    from scipy.ndimage import binary_dilation
    raws = sorted((clip.dir / 'optical/raw').glob('*.png'))
    raws = raws[::max(1, len(raws) // 10)]
    med = np.median(np.stack([np.asarray(Image.open(f)).astype(np.float32)[::2, ::2] for f in raws]), 0)
    h, w = med.shape
    # ships (and their immediate wakes) are excluded: label-pass semantic 'boat' pixels of the sampled frames, dilated;
    # a large slow ship stays in the temporal median and would dominate the small inner annuli
    ship = np.zeros((h, w), bool)
    try:
        from labels_v1 import load_taxonomy
        boat = load_taxonomy()[2]['boat']
        for f in raws:
            sp = clip.dir / 'ue_run/labels/semantic' / f.name
            if sp.is_file():
                ship |= (np.asarray(Image.open(sp))[::2, ::2] == boat)[:h, :w]
        ship = binary_dilation(ship, iterations=12)
    except Exception:  # noqa: BLE001
        pass
    yy, xx = np.mgrid[:h, :w]
    x = (xx - (w - 1) / 2) / (w / 2)
    y = (yy - (h - 1) / 2) / (h / 2)
    A = np.stack([np.ones_like(x), x, y, x * x - y * y, x * y, x * x + y * y], -1).reshape(-1, 6)
    v = med.ravel()
    sea = ~ship.ravel()
    sub = slice(None, None, 7)
    ok = sea[sub].copy()
    for _ in range(3):   # robust: drop > 2.5 sigma outliers (ships, wakes, foam) and refit
        c, *_ = np.linalg.lstsq(A[sub][ok], v[sub][ok], rcond=None)
        res_ = v[sub] - A[sub] @ c
        ok = np.abs(res_) < 2.5 * res_[ok].std()
    fit = (A @ c).reshape(h, w)
    radial = float(c[5] * 2 / max(c[0], 1e-6) * 100)
    resid_all = (med / np.maximum(fit, 1e-6) - 1).ravel()
    sig = 1.4826 * np.median(np.abs(resid_all[sea] - np.median(resid_all[sea])))
    sea = sea & (np.abs(resid_all) < 3 * max(sig, 1e-4))   # ship shadows (low sun) / dense foam: not lens structure
    resid = resid_all[sea]
    r = np.hypot(x, y).ravel()[sea]
    bins = np.clip((r / 0.01).astype(int), 0, 141)
    order = np.lexsort((resid, bins))
    bs, vs = bins[order], resid[order]
    st_, en_ = np.searchsorted(bs, np.arange(142)), np.searchsorted(bs, np.arange(142), side='right')
    prof = np.array([vs[(a_ + e_) // 2] if e_ > a_ else np.nan for a_, e_ in zip(st_, en_)])[3:130] * 100
    bad = ~np.isfinite(prof)   # annuli fully covered by masked ships: interpolate
    if bad.any() and (~bad).sum() > 10:
        prof[bad] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], prof[~bad])
    rip = prof - np.convolve(prof, np.ones(15) / 15, 'same')
    rip = rip[7:-7]
    return dict(ring_rms_pct=float(rip.std()), ring_max_pct=float(np.abs(rip).max()), corner_vs_centre_pct=radial,
                gradient_pct=dict(east_west=float(c[1] / c[0] * 100), north_south=float(c[2] / c[0] * 100)),
                ship_masked_frac=float(ship.mean()),
                method='ships masked (label-pass boat pixels, dilated); robust quadratic fit; radial = symmetric r^2 term at the corner; '
                       'ripple of the annulus-median residual')


# ============================================================================================ post: SAR / QA / finish
def stage_sar_v2(clip, sc, args):
    if clip.state().get('sar') == 'done' and (clip.dir / 'sar/sar_meta.json').is_file():
        return P.load_json(clip.dir / 'sar/sar_meta.json')
    t0 = time.perf_counter()
    cmd = [str(O.RADAR_PY), str(ROOT / 'tools/ocean_sar_v2.py'), '--clip', str(clip.dir), '--max-points', '24000000']
    if P.keep_raw_for(clip.id, args):
        cmd.append('--keep-raw')
    mbp = ','.join('%g' % v for v in sc['ships']['mbp_speeds_mps'])
    cmd += ['--mbp-speeds', mbp, '--mbp-heading-offsets', '0,22.5,45,67.5', '--mbp-dtype', STORE_V2['mbp_dtype'],
            '--frame-pixel-m', '%g' % STORE_V2['sar_frame_m'],
            '--change-store', STORE_V2['change_store']]
    if h32(clip.id + 'complex') / 0xffffffff >= STORE_V2['complex_fraction']:   # deterministic complex subset
        cmd.append('--no-complex')
    wait_gpu_pause(clip.dir.parents[1])
    with P.GPU_LOCK, open(clip.dir / 'sar.log', 'w') as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
    clip.log('sar exit %d in %.0f s' % (r.returncode, time.perf_counter() - t0))
    if r.returncode:
        raise RuntimeError('SAR synthesis failed (sar.log)')
    clip.mark(sar='done')
    return P.load_json(clip.dir / 'sar/sar_meta.json')


def stage_label_post_v2(clip, sc):
    """tools/labels_ocean_v2.py (ocean fast path of labels_v1: same files, ~1 min instead of 12-45 min) then shape_labels_v1
    and track_export_v1 as in v1."""
    run = clip.dir / 'ue_run'
    if clip.state().get('labels_v1') != 'done':
        t0 = time.perf_counter()
        with open(clip.dir / 'labels_v1.log', 'w') as lf:
            r = subprocess.run([str(O.PY), str(ROOT / 'tools/labels_ocean_v2.py'), str(run), '--keep-every', str(STORE_V2['label_keep_every']),
                                '--workers', str(POST_FRAME_WORKERS)], stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
        clip.log('labels_ocean_v2 exit %d in %.0f s' % (r.returncode, time.perf_counter() - t0))
        if r.returncode:
            raise RuntimeError('labels_ocean_v2 failed (labels_v1.log)')
        sc['timing'] = dict(sc.get('timing', {}), labels_v1_s=time.perf_counter() - t0, labels_tool='labels_ocean_v2')
        clip.mark(labels_v1='done')
    _label_post_v1(clip, sc)   # labels_v1 marked done: runs shape_labels_v1 and track_export_v1 only


_label_post_v1 = P.stage_label_post
_ships_v1 = P.stage_ships


def stage_ships_v2(clip, sc):
    ships = _ships_v1(clip, sc)
    acts = {a['id']: a for a in P.load_json(clip.dir / 'fleet/manifest.json').get('actors', [])}
    for s in ships:
        a = acts.get(s['id'], {})
        s['motion_model'] = a.get('motion_model', 'clarke83_spectral_pressure')
        s['manoeuvre'] = a.get('manoeuvre')
        if a.get('planing'):
            s['planing'] = a['planing']
        if a.get('manoeuvre_tracking'):
            s['manoeuvre_tracking'] = a['manoeuvre_tracking']
        q = np.asarray(s['pose_quat'])
        if len(q) > 2:
            yaw = np.unwrap(np.arctan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)))
            t = np.asarray(s['pose_t'])
            s['yaw_rate_deg_s'] = dict(mean=float(np.degrees(np.gradient(yaw, t)).mean()), max_abs=float(np.degrees(np.abs(np.gradient(yaw, t))).max()))
            s['heading_change_deg'] = float(np.degrees(yaw[-1] - yaw[0]))
        e = np.asarray(s['speed_mps']['mean'])
        edges = sc['ships']['speed_bins_mps']
        s['speed_bin'] = int(np.clip(np.searchsorted(edges, e, side='right') - 1, 0, len(edges) - 2))
    doc = P.load_json(clip.dir / 'ships.json')
    doc['schema'] = 'truthtracks_ocean_ships_v2'
    doc['ships'] = ships
    (clip.dir / 'ships.json').write_text(json.dumps(doc))
    return ships


def stage_qa_v2(clip, sc, labels, extra):
    """v1 checks + ortho / orthorect frame counts + optical ring metric."""
    img, db = clip.dir / 'sar/image.npy', clip.dir / 'sar/image_db.npy'
    shim = not img.is_file() and db.is_file()
    if shim:   # magnitude-only clip: the v1 contrast check reads |image|^2 only
        np.save(img, np.sqrt(10 ** (np.load(db).astype(np.float32) / 10)).astype(np.complex64))
    try:
        q = P.stage_qa(clip, sc, labels)
    finally:
        if shim:
            img.unlink(missing_ok=True)

    def chk(name, ok, **kw):
        q['checks'][name] = dict(ok=bool(ok), **kw)
        q['passed'] &= bool(ok)
    if STORE_V2['pan_stride'] > 1:   # v1 check expects every frame; the preset stores every pan_stride-th
        n_raw = len(list((clip.dir / 'optical/raw').glob('*.png')))
        q['checks']['optical_frames'] = dict(ok=n_raw >= int(O.DURATION * sc['optical']['fps']) // STORE_V2['pan_stride'], frames=n_raw,
                                             stride=STORE_V2['pan_stride'])
        q['passed'] = all(v['ok'] for v in q['checks'].values() if v.get('gating', True))
    nf = sc['optical']['fps'] * int(O.DURATION)
    chk('ortho_frames', extra['ortho']['frames'] >= nf // STORE_V2['ortho_stride'], frames=extra['ortho']['frames'], stride=STORE_V2['ortho_stride'])
    chk('orthorect_frames', extra['orthorect']['frames'] >= nf // STORE_V2['rect_stride'], frames=extra['orthorect']['frames'], stride=STORE_V2['rect_stride'])
    rm = extra['rings']
    chk('optical_no_rings', rm['corner_vs_centre_pct'] > -15 and rm['ring_rms_pct'] < 2.0, **rm,
        rule='temporal-median pan after a robust smooth-gradient fit: no vignette (symmetric r^2 term at the corner > -15 %; '
             'v1: -48 %) and annulus-median ripple rms < 2 % (high seas: whitecap clumps reach ~1 %; v1 rings + 8-bit banding)')
    from PIL import Image
    def spread(sub, top=4095):
        f = sorted((clip.dir / 'optical' / sub).glob('*.png'))
        a = np.asarray(Image.open(f[len(f) // 2])).astype(np.float32)[::4, ::4]
        v = a[a > 0]
        if v.size == 0:   # black frame (moonless night at this exposure)
            return dict(p1=0.0, p99=0.0, max=0.0, unique=0, saturated_frac=0.0)
        return dict(p1=float(np.percentile(v, 1)), p99=float(np.percentile(v, 99)), max=float(v.max()), unique=int(len(np.unique(v))),
                    saturated_frac=float((v >= top).mean()))
    sr, so = spread('raw'), spread('ortho', 65535)
    need = 200 if sc['geometry']['sun_elevation_deg'] > 5 else 8   # twilight / night pan is photon-starved (few DN) by design
    om_ = P.load_json(clip.dir / 'optical/ortho_meta.json')['ortho']
    black = om_.get('radiance_scale', 1.0) == 0.0 and sc['geometry']['sun_elevation_deg'] < -6   # nadir truth is genuinely black
    chk('optical_dynamic_range', sr['unique'] > need and (black or so['unique'] > need) and sr['saturated_frac'] < 0.02 and so['saturated_frac'] < 0.02,
        ortho_black_scene=bool(black),
        raw=sr, ortho=so, min_unique=need, rule='mid frame: > 200 distinct DN (sun > 5 deg; else > 8) and < 2 % at 4095 in the satellite pan '
                                               'and the ortho ground truth (catches blown-out / flat renders)')
    fp = sc['optical']['frame_px'][0] * min(f['gsd_cross_m'] for f in P.load_json(clip.dir / 'optical_frames.json'))
    chk('optical_footprint_1km', fp >= SCENE_M - 1, footprint_cross_m=fp)
    (clip.dir / 'qa.json').write_text(json.dumps(q, indent=1, default=float))
    return q


def prune_v2(clip):
    n = P.prune_run(clip, keep_every=STORE_V2['label_keep_every'])
    for d in ('ue_run/images/rgb', 'ue_run/images/ortho'):   # raw EXR (converted to 16-bit pan)
        p = clip.dir / d
        if p.is_dir() and clip.state().get('optical_v2') == 'done':
            n += sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
            shutil.rmtree(p)
    return n


def finish_clip_v2(root, clip, sc, args):
    t0 = time.perf_counter()
    ships = stage_ships_v2(clip, sc)
    stage_label_post_v2(clip, sc)
    if clip.state().get('optical_v2') == 'done' and (clip.dir / 'optical/ortho_meta.json').is_file():   # resume
        om, ortho = P.load_json(clip.dir / 'optical/optical_meta.json'), P.load_json(clip.dir / 'optical/ortho_meta.json')
    else:
        om = optical_sensor_v2(clip, sc)
        ortho = ortho_products(clip, sc, om)
    ortho_labels(clip, sc, ortho)
    rings = ring_metric(clip)
    clip.mark(optical_v2='done')
    t_opt = time.perf_counter() - t0
    t1 = time.perf_counter()
    stage_sar_v2(clip, sc, args)
    t_sar = time.perf_counter() - t1
    labels = P.stage_labels(clip, sc, ships)
    freed = prune_v2(clip)
    q = stage_qa_v2(clip, sc, labels, dict(ortho=ortho['ortho'], orthorect=ortho['orthorect'], rings=rings))
    nbytes = P.clip_bytes(clip.dir)
    sc['timing'] = dict(sc.get('timing', {}), optical_post_s=t_opt, sar_s=t_sar, finish_s=time.perf_counter() - t0)
    sc['versions'] = dict(VERSIONS, scripts={p: sha(ROOT / p) for p in (
        'tools/ocean_dataset_v2.py', 'tools/ocean_sar_v2.py', 'tools/prepare_fleet_v2.py', 'tools/ship_manoeuvres_v2.py',
        'tools/change_products_v2.py', 'tools/ocean_dataset_v1.py', 'tools/ocean_dataset_post_v1.py')})
    (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
    g = sc['geometry']
    rec = dict(clip=clip.id, split=sc.get('split'), dir=str(clip.dir.relative_to(root)), qa_passed=q['passed'], bytes=nbytes,
               ship_counts=q.get('ship_counts'), ships=[s['model'] for s in ships],
               ship_speeds_mps=[round(s['speed_mps']['mean'], 2) for s in ships], speed_bins=[s['speed_bin'] for s in ships],
               motion_models=[s['motion_model'] for s in ships], manoeuvres=[(s.get('manoeuvre') or {}).get('type') for s in ships],
               sea_state=sc['sea']['sea_state_class'], wind_u10_mps=sc['sea']['wind_u10_mps'], light=sc['lighting']['light_class'],
               sun_elevation_deg=g['sun_elevation_deg'], cloud=sc['weather']['cloud_preset'], graze_deg=g['graze_deg'],
               squint_deg=g['squint_deg'], side=g['side'], node=g['node'], alt_km=g['alt_km'],
               bandwidth_mhz=sc['sar']['bandwidth_hz'] / 1e6, pol=sc['sar']['pol'], optical_frame_px=sc['optical']['frame_px'],
               rings=rings, versions=VERSIONS, timing=sc['timing'], freed_bytes=freed,
               finished_utc=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    with P.INDEX_LOCK:
        with open(Path(root) / 'index.jsonl', 'a') as f:
            f.write(json.dumps(rec, default=float) + '\n')
    clip.mark(done=True, qa_passed=q['passed'], bytes=nbytes)
    return rec


def install():
    O.sample_scenario = sample_scenario
    O.camera_path = camera_path
    O.stage_plan = stage_plan
    O.stage_fleet = stage_fleet
    O.render_command = render_command
    O.wait_gpu_pause = wait_gpu_pause
    O.stage_render = stage_render
    O.scene_name = lambda lat, lon: 'ocean_v1_%s%02d_%s%03d' % ('n' if lat >= 0 else 's', abs(lat), 'e' if lon >= 0 else 'w', abs(lon))
    P.finish_clip = finish_clip_v2


install()


# ============================================================================================ driver (splits)
def split_manifest(root, name, seed, args, target_gb):
    root.mkdir(parents=True, exist_ok=True)
    (root / '_reports').mkdir(exist_ok=True)
    m = root / 'manifest.json'
    if m.is_file():
        j = P.load_json(m)
        if j.get('seed') != seed:
            raise SystemExit('%s exists with seed %s' % (root, j.get('seed')))
        return
    m.write_text(json.dumps(dict(schema=VERSION, split=name, seed=seed, target_gb=target_gb,
                                 created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), args={k: v for k, v in vars(args).items()},
                                 sea_states=O.SEA_STATES, sea_weights=O.SEA_WEIGHTS, scenes=O.SCENES, lighting=O.LIGHT, optical=O.OPTICAL,
                                 ship_speeds_file=str(SPEEDS2_FILE.relative_to(ROOT)), ship_speeds_sha256=sha(SPEEDS2_FILE),
                                 versions=VERSIONS, generator='tools/ocean_dataset_v2.py'), indent=1, default=str))


def done_ids(root):
    out = set()
    p = root / 'index.jsonl'
    if p.is_file():
        for line in p.read_text().splitlines():
            try:
                out.add(json.loads(line)['clip'])
            except Exception:  # noqa: BLE001
                pass
    return out


RAM_GUARD_GB = 25.0


def available_ram_gb():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1e9, m.ullAvailPageFile / 1e9


def wait_ram(what, need_gb=None):
    """RAM guard: hold new work while available physical RAM (or commit headroom) is below RAM_GUARD_GB."""
    need = need_gb or RAM_GUARD_GB
    while True:
        phys, commit = available_ram_gb()
        if phys >= need and commit >= need:
            return
        print('[%s] RAM guard: %.1f GB available, %.1f GB commit headroom < %.0f GB; holding %s' %
              (dt.datetime.now().strftime('%H:%M:%S'), phys, commit, need, what), flush=True)
        time.sleep(60)


def run_splits(args, plan):
    """plan: list of (name, root, seed, target_gb or None, max_clips or None). Interleaves clips over the splits by
    their byte deficit, so the condition mix is the same in every split."""
    models = O.ship_models()
    base = Path(args.out)
    base.mkdir(parents=True, exist_ok=True)
    for name, root, seed, gb, _ in plan:
        split_manifest(root, name, seed, args, gb)
    gm = base / 'manifest.json'
    prev = P.load_json(gm).get('splits', {}) if gm.is_file() else {}     # keep the other splits (fp run adds to them)
    prev.update({n: dict(dir=str(r.relative_to(base)), seed=s, target_gb=g, max_clips=c) for n, r, s, g, c in plan})
    gm.write_text(json.dumps(dict(schema=VERSION, splits=prev, versions=VERSIONS,
                                  updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()), indent=1))
    state = {n: dict(root=r, seed=s, gb=g, cap=c, issued=0, ids=(('c%06d' % k) for k in range(10 ** 7)), done=done_ids(r))
             for n, r, s, g, c in plan}
    for st in state.values():   # resume: finished clips count toward the clip cap
        st['issued'] = len(st['done']) if st['cap'] is not None else 0

    def nxt():
        best, score = None, None
        for n, st in state.items():
            have = O.dataset_bytes(st['root']) + st['issued'] * 4e9
            if st['cap'] is not None and st['issued'] >= st['cap']:
                continue
            if st['gb'] is not None and have >= st['gb'] * 1e9:
                continue
            frac = have / (st['gb'] * 1e9) if st['gb'] else st['issued'] / max(st['cap'], 1)
            if score is None or frac < score:
                best, score = n, frac
        return best

    prep = cf.ThreadPoolExecutor(args.prep_workers)
    post = cf.ThreadPoolExecutor(args.post_workers)
    pending, posts = [], []

    def prep_one(name, clip):
        st = state[name]
        sc = O.stage_plan(clip, st['seed'], args, models)
        if sc.get('split') != name:
            sc['split'] = name
            (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
        O.stage_fleet(clip, sc, args)
        return name, clip, sc

    def fin(name, clip, sc):
        wait_ram('post ' + clip.id)
        try:
            r = finish_clip_v2(state[name]['root'], clip, sc, args)
            print('[%s] done %s/%s qa=%s %.2f GB' % (dt.datetime.now().strftime('%H:%M:%S'), name, clip.id, r['qa_passed'], r['bytes'] / 1e9), flush=True)
        except Exception as e:  # noqa: BLE001
            clip.log('finish error: %s\n%s' % (e, traceback.format_exc()))
            print('finish failed', name, clip.id, e, flush=True)

    while True:
        while len(pending) < args.prep_workers + 1:
            n = nxt()
            if n is None:
                break
            st = state[n]
            cid = next(c for c in st['ids'] if c not in st['done'])
            st['issued'] += 1
            wait_ram('fleet prep ' + cid)
            pending.append(prep.submit(prep_one, n, O.Clip(st['root'], cid)))
        if not pending:
            break
        fut = pending.pop(0)
        try:
            name, clip, sc = fut.result()
        except Exception as e:  # noqa: BLE001
            print('prep failed:', e, flush=True)
            continue
        O.wait_gpu_pause(state[name]['root'])
        if clip.state().get('done'):
            continue
        try:
            print('[%s] render %s/%s (%s, %s, %d ships, %d px)' % (dt.datetime.now().strftime('%H:%M:%S'), name, clip.id,
                  sc['sea']['sea_state_class'], sc['lighting']['light_class'], len(sc['ships']['models_prepared']),
                  sc['optical']['frame_px'][0]), flush=True)
            wait_ram('render ' + clip.id)
            O.stage_render(clip, sc, args)
        except Exception as e:  # noqa: BLE001
            clip.log('render error: %s' % e)
            print('render failed', clip.id, e, flush=True)
            continue
        posts = [p for p in posts if not p.done()]
        while len(posts) >= args.post_workers:
            cf.wait(posts, return_when=cf.FIRST_COMPLETED)
            posts = [p for p in posts if not p.done()]
        posts.append(post.submit(fin, name, clip, sc))
    for p in posts:
        p.result()
    prep.shutdown(cancel_futures=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['pilot', 'run', 'fp'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--clips', type=int, default=5, help='pilot: clips')
    ap.add_argument('--train-gb', type=float, default=200.0)
    ap.add_argument('--val-gb', type=float, default=20.0)
    ap.add_argument('--test-gb', type=float, default=10.0)
    ap.add_argument('--sea-state', default='any', choices=['any'] + list(O.SEA_STATES))
    ap.add_argument('--light', default='any', choices=['any'] + list(O.LIGHT))
    ap.add_argument('--graze', type=float, nargs=2, default=(20.0, 70.0))
    ap.add_argument('--squint', type=float, nargs=2, default=(-30.0, 30.0))
    ap.add_argument('--atmosphere', default='clear', choices=['clear'])
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--samples', type=int, default=2)
    ap.add_argument('--optical-px', type=int, default=1600, help='(v1 sampler input; v2 sizes the frame for a 1 km footprint)')
    ap.add_argument('--prep-workers', type=int, default=2)
    ap.add_argument('--post-workers', type=int, default=3)
    ap.add_argument('--keep-raw', action='store_true')
    ap.add_argument('--keep-raw-fraction', type=float, default=0.02)
    ap.add_argument('--preset', choices=list(PRESETS), default='full', help='storage size preset (see PRESETS)')
    ap.add_argument('--complex-fraction', type=float, help='override the preset: fraction of clips that keep complex SAR '
                    '(focused image + zero-velocity frames, complex64); 1.0 = every clip')
    ap.add_argument('--train-clips', type=int, help='clip count per split instead of a GB target')
    ap.add_argument('--val-clips', type=int)
    ap.add_argument('--test-clips', type=int)
    a = ap.parse_args()
    STORE_V2.update(PRESETS[a.preset], preset=a.preset)
    if a.complex_fraction is not None:
        STORE_V2.update(complex_fraction=a.complex_fraction, preset=a.preset + '+complex%g' % a.complex_fraction)
    a.route_fit, a.max_froude, a.modes, a.subset, a.min_hull_m = 'recorded', 0.45, ['optical', 'sar'], None, 0.0
    a.far_clutter, a.optical_ifov_urad, a.resume, a.seed = False, None, True, None
    base = Path(a.out)
    if a.cmd == 'pilot':
        plan = [('pilot', base / '_pilot', PILOT_SEED, None, a.clips)]
    elif a.cmd == 'fp':   # sparse / empty scenes (FP_PLAN): train_fp 16 clips, val_fp 4 clips (--train-clips / --val-clips)
        plan = [('train_fp', base / 'train_fp', FP_SEEDS['train_fp'], None, a.train_clips if a.train_clips is not None else 16),
                ('val_fp', base / 'val_fp', FP_SEEDS['val_fp'], None, a.val_clips if a.val_clips is not None else 4)]
    else:
        caps = (a.train_clips, a.val_clips, a.test_clips)
        if any(c is not None for c in caps):   # clip-count targets (interleaved by issued fraction)
            plan = [(n, base / n, s['seed'], None, c or 0) for (n, s), c in zip(SPLITS.items(), caps)]
        else:
            plan = [(n, base / n, s['seed'], g, None) for (n, s), g in zip(SPLITS.items(), (a.train_gb, a.val_gb, a.test_gb))]
    run_splits(a, plan)


if __name__ == '__main__':
    main()
