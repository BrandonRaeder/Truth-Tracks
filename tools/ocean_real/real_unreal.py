"""MIT. Unreal-rendered clips of ocean_real_v1 (optical val / test clips and the hull-outline calibration clips).

Reuses the ocean_easy Unreal runner (tools/ocean_easy/easy_unreal.py: v2 plan -> placement -> v2 fleet motion -> Unreal render ->
optical / ortho products / ortho mesh-outline labels) with the realistic sampler, ship builder and motion adapter swapped in for
this process only. Each Unreal clip is its own ocean scene (no scene reuse), daytime.

    .venv python       real_unreal.py render --out $TT_WORK_ROOT/Dataset/ocean_real_v1 --split unreal_val --start 0 --count 4
    radar venv python  real_unreal.py sar    --out $TT_WORK_ROOT/Dataset/ocean_real_v1 --split unreal_val --start 0 --count 4 [--wait]
Splits: unreal_val, unreal_test (realistic ship draws), unreal_cal (every hull of the catalogue once, straight at harbour speed,
used to take each hull's plan outline from the Unreal mesh for the labels of clips that are not rendered).
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools'))
import real_gen as RG  # noqa: E402
import real_clip as RC  # noqa: E402
from real_gen import EG  # noqa: E402
import easy_clip as EC  # noqa: E402
import easy_unreal as EU  # noqa: E402

UNREAL_SEEDS = dict(unreal_val=38008, unreal_test=39009, unreal_cal=40010, unreal_pilot=41011)
CAL_PER_CLIP = 3


def cfg_for(split):
    return dict(RG.DEFAULT_CFG, reuse=1, motion='fleet_v2')


def unreal_scenario(split, idx, cfg, attempt=0):
    """realistic scenario for an Unreal clip: one ocean scene per clip"""
    RG.SCENE_SEEDS[split] = UNREAL_SEEDS[split]
    RG.SPLITS[split] = (split, 0)
    sc = RG.scenario(split, idx, dict(cfg, reuse=1), attempt)
    if split == 'unreal_cal':
        names = sorted(RG.HULLS, key=lambda k: RG.HULLS[k]['length_m'])
        pick = names[idx * CAL_PER_CLIP:(idx + 1) * CAL_PER_CLIP]
        rng = np.random.default_rng([UNREAL_SEEDS[split], idx, attempt, 3])
        sc['ships_request'] = [dict(id='ship_%04d' % i, model=m, speed_mps=round(float(min(max(RG.HULLS[m]['speed_range_mps'][0], 1.5), 4.0)), 3),
                                    speed_state='harbour', planing=False, heading_deg=round(float(rng.uniform(0, 360)), 2), manoeuvre=dict(type='straight'),
                                    length_scale=1.0, beam_scale=1.0, house=None) for i, m in enumerate(pick)]
    return sc


def install(split):
    """swap the realistic pieces into the easy Unreal runner (this process only)"""
    EG.SPLIT_SEEDS[split] = UNREAL_SEEDS[split]
    EG.sample_scenario = unreal_scenario
    EC.build_ships = RC.build_ships
    EC.fleet_motion = RC.fleet_motion
    EU.easy_cfg = lambda: cfg_for(split)


def render(root, split, idx):
    install(split)
    import ocean_dataset_v2 as D2
    # daytime only: these clips are shown next to the optical ground truth
    _orig = D2.sample_scenario

    def day_sample(clip_id, seed_, args_, models_):
        args_.light = 'day'
        return _orig(clip_id, seed_, args_, models_)
    if getattr(D2.sample_scenario, '__name__', '') != 'day_sample':
        D2.sample_scenario = day_sample
    return EU.render_stage(root, split, idx)


def sar(root, split, idx):
    """two-channel synthesis with noise on the rendered clip's v2 poses; labels from the Unreal ortho footprints (mesh outline)"""
    install(split)
    cdir = Path(root) / split / 'clips' / ('c%06d' % idx)
    if not (cdir / 'easy_ships.json').is_file():
        return 'not rendered yet'
    if (cdir / 'real_state.json').is_file():
        return 'done already'
    sc = json.loads((cdir / 'easy_scenario.json').read_text())
    doc = json.loads((cdir / 'easy_ships.json').read_text())
    req = {r['id']: r for r in sc['ships_request']}
    ships = copy.deepcopy(doc['ships'])
    for s in ships:
        r = req.get(s['id'], {})
        s.update(speed_state=r.get('speed_state', 'harbour'), planing=bool(r.get('planing')), size_class=RG.G.size_class(s['length_m']),
                 house=None, wake=bool((s.get('speed_command_mps') or 2.0) >= 1.0))
        if s.get('speed_command_mps') is None:
            s['speed_command_mps'], s['heading_command_deg'] = r.get('speed_mps'), r.get('heading_deg')
        EC.kin_from_poses(s)
    sc['scene_key'] = '%s_s%05d' % (split, idx)
    sc.setdefault('scene_index', idx)
    sc.setdefault('scene_slot', 0)
    wd = RC.work_dir(root, split, idx)
    wd.mkdir(parents=True, exist_ok=True)
    with open(wd / 'plan.pkl', 'wb') as f:
        pickle.dump(dict(sc=sc, ships=ships), f)

    def labels_hook(labels_ships, truth_ships, ships_):
        ol = json.loads((cdir / 'labels/ortho_labels.json').read_text())
        fr_t = np.array([f['time_s'] for f in ol['frames']], float)
        for L_, T_ in zip(labels_ships, truth_ships):
            for lf, tf in zip(L_['frames'], T_['frames']):
                j = int(np.argmin(np.abs(fr_t - lf['t_s'])))
                rec = next((o for o in ol['frames'][j]['ships'] if o['id'] == L_['id']), None)
                tf['footprint_parametric_enu_m'] = lf['footprint_enu_m']
                tf['pose_reference_enu_m'] = lf['centre_enu_m']
                if rec is None:
                    lf['footprint_source'] = 'parametric (ship missing from the Unreal ortho labels at this frame)'
                    continue
                polys = [np.asarray(p, float)[:, :2] for p in rec['footprint_enu']]
                poly = max(polys, key=lambda a: abs(float(np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1]))))
                poly = poly + np.asarray(lf['velocity_enu_mps'][:2]) * (lf['t_s'] - fr_t[j])
                x, y = poly[:, 0], poly[:, 1]
                cr = x * np.roll(y, -1) - np.roll(x, -1) * y
                A = cr.sum() / 2
                cen = np.array([((x + np.roll(x, -1)) * cr).sum(), ((y + np.roll(y, -1)) * cr).sum()]) / (6 * A) if abs(A) > 1e-6 else poly.mean(0)
                lf['footprint_enu_m'] = poly.tolist()
                lf['centre_enu_m'] = [float(cen[0]), float(cen[1]), float(lf['centre_enu_m'][2])]
                lf['footprint_source'] = 'unreal ortho label pass (mesh outline), frame %d, dt %.3f s' % (ol['frames'][j]['frame'], lf['t_s'] - fr_t[j])
    cfg = dict(cfg_for(split), labels_hook=labels_hook, keep_small_fail=True, state_name='real_state.json')   # rendered ships cannot be removed: failing small boats are marked ignore
    msg = RC.sar_clip(root, split, idx, cfg, out_dir=cdir)
    st = json.loads((cdir / 'real_state.json').read_text())
    # readers look for <clip>/state.json with done = true: keep the v2 state file and add the flag
    v2s = json.loads((cdir / 'state.json').read_text()) if (cdir / 'state.json').is_file() else {}
    v2s.update(done=True, real=dict(n_ships=st['n_ships'], n_ignore=st['n_ignore'], seconds=st['seconds'], bytes=st['bytes'], nonfinite=st['nonfinite']))
    (cdir / 'state.json').write_text(json.dumps(v2s, indent=1, default=float))
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['render', 'sar'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='unreal_pilot')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--ids', default='')
    ap.add_argument('--wait', action='store_true')
    a = ap.parse_args()
    (Path(a.out) / a.split).mkdir(parents=True, exist_ok=True)
    ids = [int(x) for x in a.ids.split(',')] if a.ids else list(range(a.start + a.offset, a.start + a.count, a.stride))
    logf = Path(a.out) / a.split / ('progress_%s_%d.log' % (a.stage, a.offset))
    for i in ids:
        t0 = time.time()
        cdir = Path(a.out) / a.split / 'clips' / ('c%06d' % i)
        while True:
            try:
                msg = render(a.out, a.split, i) if a.stage == 'render' else sar(a.out, a.split, i)
            except Exception:  # noqa: BLE001
                msg = 'FAILED\n' + traceback.format_exc()
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / ('%s_failed.txt' % a.stage)).write_text(msg)
            if a.stage == 'sar' and a.wait and msg == 'not rendered yet' and not (cdir / 'render_failed.txt').is_file():
                time.sleep(30)
                continue
            break
        line = '%s %s %s/c%06d %s (%.0f s)' % (time.strftime('%Y-%m-%d %H:%M:%S'), a.stage, a.split, i, msg, time.time() - t0)
        print(line, flush=True)
        with open(logf, 'a') as f:
            f.write(line + '\n')


# the v2 post stages use multiprocessing (spawn on Windows): keep the guard
if __name__ == '__main__':
    main()
