"""MIT. Unreal-driven clips for ocean_easy_v1 (scoring splits unreal_val / unreal_test): the same easy settings and
two-channel SAR synthesis, but ship motion from v2's fleet preparation on the real hull meshes (tools/prepare_fleet_v2.py),
an Unreal render for the optical frames and labels from the Unreal ortho footprints (mesh outline).

Two stages, because the v2 pipeline runs in the repo .venv and the SAR synthesis in the radar venv:
    .venv python      tools/ocean_easy/easy_unreal.py render --out $TT_WORK_ROOT/Dataset/ocean_easy_v1 --split unreal_val --start 0 --count 4
    radar venv python tools/ocean_easy/easy_unreal.py sar    --out $TT_WORK_ROOT/Dataset/ocean_easy_v1 --split unreal_val --start 0 --count 4
`render`: v2 scenario (lighting, optics, pass) with the easy ships / sea / scene size -> easy placement rules (position-only
retries) -> prepare_fleet_v2 at those positions -> Unreal render -> ships.json, label passes, optical and ortho products,
ortho footprints. Writes <clip>/easy_ships.json and <clip>/easy_scenario.json for the second stage.
`sar`: two-channel synthesis on those poses, labels from the ortho footprints, truth file, detectability gate.
Nothing in the v2 generator files is modified; its functions are called with per-run overrides of module constants.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools'))

DECOY_MODEL = 'Ship_RowBoat'
DECOY_POS = (1000.0, 1000.0)


def easy_cfg():
    import easy_clip as EC
    return dict(EC.DEFAULT_CFG, motion='fleet_v2', hull_variation=False)


# =================================================================================================== stage 1 (.venv)
def render_stage(root, split, idx, log=print):
    import ocean_dataset_v2 as D2
    import easy_clip as EC
    import easy_fleet_v2 as FV
    O, P, EG, G = D2.O, D2.P, EC.EG, EC.G
    # per-run overrides of v2 module constants: 1.5 km scene, ortho views covering it, balanced storage preset
    D2.STORE_V2.update(D2.PRESETS['balanced'], preset='balanced')
    D2.SCENE_M, D2.HALF_M = 1500.0, 750.0
    D2.ORTHO_GSD, D2.RECT_GSD = 0.375, 0.75                 # 4096 px x 0.375 m = 1536 m, 2048 px x 0.75 m = 1536 m
    args = argparse.Namespace(sea_state='any', light='any', graze=(40.0, 60.0), squint=(-15.0, 15.0), atmosphere='clear', fps=10, samples=2,
                              optical_px=1600, route_fit='recorded', max_froude=0.45, modes=['optical', 'sar'], subset=None, min_hull_m=0.0,
                              far_clutter=False, optical_ifov_urad=None, resume=True, seed=None, keep_raw=False, keep_raw_fraction=0.0)
    models = O.ship_models()
    cfg = easy_cfg()
    seed = EG.SPLIT_SEEDS[split]
    clip = O.Clip(Path(root) / split, 'c%06d' % idx)
    if (clip.dir / 'easy_ships.json').is_file():
        return 'already rendered'
    tm = {}

    def my_sample(clip_id, seed_, args_, models_):
        sc = D2.sample_scenario(clip_id, seed_, args_, models_)
        attempt = int(clip_id.split('#')[1]) if '#' in clip_id else 0
        er = EG.sample_scenario(split, idx, cfg, attempt)
        u10 = er['sea']['wind_u10_mps']
        cls = next((k for k, ((a, b), _) in O.SEA_STATES.items() if a <= u10 < b), 'moderate')
        sc['sea'].update(sea_state_class=cls, wind_u10_mps=u10, fetch_m=er['sea']['fetch_m'], wind_from_deg=er['sea']['wind_from_deg'],
                         ocean_seed=er['sea']['ocean_seed'], hs_m_jonswap=er['sea']['hs_m_jonswap'], tp_s_jonswap=er['sea']['tp_s_jonswap'])
        sc['sar'].update(bandwidth_hz=EG.BW, scene_half_m=750.0, baseline_m=EG.BASELINE_M)
        req = er['ships_request']
        decoy = len(req) == 0
        if decoy:
            req = [dict(id='ship_0000', model=DECOY_MODEL, speed_mps=0.6, heading_deg=0.0, manoeuvre=dict(type='straight'))]
        slots = [dict(slot=i, model=r['model'], speed_mps=r['speed_mps'], speed_bin=int(min(r['speed_mps'] // 5, 3)), motion_model='clarke83_spectral_pressure',
                      manoeuvre=dict(motion_model='clarke83_spectral_pressure', t_on=0.0, v0=r['speed_mps'], type='straight')) for i, r in enumerate(req)]
        sc['ships'].update(models=[r['model'] for r in req], size_classes=[O.size_class(models[r['model']]['length_m']) for r in req],
                           speed_fraction=[float(i) for i in range(len(req))], v2_slots=slots, featured_model=req[0]['model'], easy_decoy=decoy)
        sc['ships'].pop('fp_decoy', None)
        sc['easy_attempt'] = attempt
        return sc
    O.sample_scenario = my_sample
    t0 = time.perf_counter()
    sc = O.stage_plan(clip, seed, args, models)
    if sc.get('split') != split:
        sc['split'] = split
    er = EG.sample_scenario(split, idx, cfg, sc.get('easy_attempt', 0))
    sc_e = copy.deepcopy(er)
    sc_e.update(scene=dict(latitude=sc['scene']['latitude'], longitude=sc['scene']['longitude']), utc_coa=sc['utc_coa'],
                geometry_request=dict(sc['geometry_request']), utc_fleet=O.utc_start(sc), unreal=True)
    sc_e['sea'].update(wind_u10_mps=sc['sea']['wind_u10_mps'])
    tm['plan_s'] = time.perf_counter() - t0
    # ---- easy placement (position-only retries) + v2 fleet preparation at those positions
    t0 = time.perf_counter()
    sce = copy.deepcopy(sc_e)
    ps, origin, B, aim = EG.design(sce)
    sar = sce['sar']
    half = sar['scene_half_m']
    lam = EC.C / sar['fc_hz']
    graze = math.radians(sce['geometry']['graze_deg'])
    sce['geometry']['az_res_cpi_m'] = lam * sce['geometry']['slant_range_m'] / (2 * sce['geometry']['v_perp_mps'] * EG.CPI_S)
    window = 2 * (2 * half * math.sqrt(2)) * math.cos(graze) / EC.C * 1.25 + 0.4e-6
    col, info = EC.orbit.build_collect(ps, duration_s=EC.DURATION, prf=sar['prf_hz'], fc_hz=sar['fc_hz'], bandwidth_hz=sar['bandwidth_hz'],
                                       window_s=window, image_half_m=half, name='TRUTHTRACKS-OCEAN-EASY-V1')
    vhat = col.pvp['TxVel'] / np.linalg.norm(col.pvp['TxVel'], axis=1)[:, None]
    rx2 = np.asarray(col.pvp['RcvPos'], np.float64) + sar['baseline_m'] * vhat
    pm = col.num_vectors // 2
    sat_mid = (0.5 * (col.pvp['TxPos'][pm] + col.pvp['RcvPos'][pm]) - origin) @ B.T
    satv_mid = np.asarray(col.pvp['TxVel'][pm]) @ B.T
    fr, sats, satvs, tc = EC.frame_geometry(col, rx2, origin, B, aim)
    decoy = bool(sc['ships'].get('easy_decoy'))
    ships = []
    notes = []
    if clip.state().get('fleet') != 'done':
        ok = False
        for ptry in range(8):
            if decoy:
                ships = []
                mans = [dict(motion_model='clarke83_spectral_pressure', t_on=0.0, v0=0.6, type='straight', easy_rec0=list(DECOY_POS), easy_yaw=0.0)]
                FV.run_fleet(clip.dir / 'fleet', dict(sce, utc_fleet=sc_e['utc_fleet']), [DECOY_MODEL], [0.6], mans, route_seed=1)
                ok = True
                break
            ships = EC.build_ships(sce)
            rng = np.random.default_rng([sce['seed'], EG.h32(sce['split'] + sce['clip']), 0, 5, ptry])
            Kvec, why = EG.place_ships(sce, ships, sat_mid, satv_mid, rng)
            if why:
                notes.append('try %d placement: %s' % (ptry, why))
                continue
            EG.seakeeping(ships, sce['sea'])                         # cheap motion, only to pre-check the layout before the costly fleet step
            _, _, _, why = EC.ship_truth(ships, fr, sats, satvs, tc, half, aim, sar['prf_hz'], lam)
            if why:
                notes.append('try %d pre-check: %s' % (ptry, '; '.join(why)))
                continue
            if (clip.dir / 'fleet').exists():
                D2._rmtree_force(clip.dir / 'fleet')
            try:
                secs = EC.fleet_motion(dict(sce, utc_fleet=sc_e['utc_fleet']), ships, clip.dir, route_seed=1 + ptry)
            except RuntimeError as e:
                # v2 fleet preparation refused this placement (for example its keel / shore reserve check): the check is not
                # loosened, the ships are re-drawn at another position
                tail = ''
                try:
                    tail = (clip.dir / 'fleet.log').read_text(errors='replace').strip().splitlines()[-1][:200]
                except Exception:  # noqa: BLE001
                    pass
                notes.append('try %d fleet preparation failed: %s' % (ptry, tail or e))
                continue
            _, _, _, why = EC.ship_truth(ships, fr, sats, satvs, tc, half, aim, sar['prf_hz'], lam)
            if why:
                notes.append('try %d after fleet preparation: %s' % (ptry, '; '.join(why)))
                continue
            ok = True
            break
        if not ok:
            raise RuntimeError('no valid placement: %s' % notes[-3:])
        mm = [s['seakeeping']['v2_manoeuvre'] for s in ships] if ships else [dict(type='straight')]
        sc['ships'].update(models_prepared=list(sc['ships']['models']), speeds_prepared_mps=list(sc['ships']['speeds_mps']),
                           manoeuvres_prepared=mm, motion_models_prepared=['clarke83_spectral_pressure'] * len(mm), fleet_seed_used=O.FLEET_SEED,
                           placement_radius_used_m=sc['ships'].get('placement_radius_m'), easy_placement_notes=notes)
        (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
        (clip.dir / 'easy_fleet_ships.json').write_text(json.dumps([dict(id=s.get('fleet_id', s['id']), easy_id=s['id'], model=s['model'], manoeuvre=s['manoeuvre'],
                                                                    speed_command_mps=s['speed_command_mps'], heading_command_deg=s['heading_command_deg'],
                                                                    seakeeping=s.get('seakeeping')) for s in ships], default=float))
        clip.mark(fleet='done')
    tm['fleet_s'] = time.perf_counter() - t0
    # ---- Unreal render and the v2 post stages (no v2 SAR)
    t0 = time.perf_counter()
    O.wait_gpu_pause(Path(root) / split)
    O.stage_render(clip, sc, args)
    tm['render_s'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    v2ships = D2.stage_ships_v2(clip, sc)
    D2.stage_label_post_v2(clip, sc)
    om = D2.optical_sensor_v2(clip, sc)
    ortho = D2.ortho_products(clip, sc, om)
    D2.ortho_labels(clip, sc, ortho)
    clip.mark(optical_v2='done')
    D2.prune_v2(clip)
    tm['post_s'] = time.perf_counter() - t0
    fleet_info = json.loads((clip.dir / 'easy_fleet_ships.json').read_text()) if (clip.dir / 'easy_fleet_ships.json').is_file() else []
    by_id = {f['id']: f for f in fleet_info}
    out = []
    for s in v2ships:
        if decoy:
            continue
        f = by_id.get(s['id'], {})
        out.append(dict(id=s['id'], model=s['model'], display_name=s.get('display_name'), class_name='ship', length_m=s['length_m'], beam_m=s['beam_m'],
                        draft_m=s.get('draft_m') or 0.06 * s['length_m'], height_m=s.get('height_m') or 0.25 * s['length_m'],
                        bounds_flu_m=s.get('bounds_flu_m') or [[-s['length_m'] / 2, -s['beam_m'] / 2, 0], [s['length_m'] / 2, s['beam_m'] / 2, 0.25 * s['length_m']]],
                        size_class=G.size_class(s['length_m']), manoeuvre=f.get('manoeuvre') or dict(type='straight'),
                        speed_command_mps=f.get('speed_command_mps'), heading_command_deg=f.get('heading_command_deg'), wake=True,
                        seakeeping=f.get('seakeeping'), pose_t=s['pose_t'], pose_pos=s['pose_pos'], pose_quat=s['pose_quat'],
                        motion_model=s.get('motion_model')))
    (clip.dir / 'easy_scenario.json').write_text(json.dumps(sc_e, default=float))
    (clip.dir / 'easy_ships.json').write_text(json.dumps(dict(ships=out, decoy=decoy, timing=tm), default=float))
    return 'rendered in %.0f s (plan %.0f, fleet %.0f, render %.0f, post %.0f)' % (sum(tm.values()), tm['plan_s'], tm['fleet_s'], tm['render_s'], tm['post_s'])


# =================================================================================================== stage 2 (radar venv)
def sar_stage(root, split, idx, log=print):
    import easy_clip as EC
    cdir = Path(root) / split / 'clips' / ('c%06d' % idx)
    if not (cdir / 'easy_ships.json').is_file():
        return 'not rendered yet'
    sc_e = json.loads((cdir / 'easy_scenario.json').read_text())
    doc = json.loads((cdir / 'easy_ships.json').read_text())
    cfg = easy_cfg()
    sc_e['config'] = {k: v for k, v in cfg.items()}

    def sample(attempt):
        return copy.deepcopy(sc_e)

    def ships_fn(sc, ctx):
        ships = copy.deepcopy(doc['ships'])
        for s in ships:
            EC.kin_from_poses(s)
        return ships

    def labels_fn(labels_ships, truth_ships, ships, ctx):
        """footprints from the Unreal ortho label pass (plan-view outline of the posed mesh), moved to the SAR frame time"""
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
    st = EC.run_clip(root, split, idx, cfg, hooks=dict(sample=sample, ships=ships_fn, labels=labels_fn, cdir=cdir, keep_dir=True, state_name='easy_state.json'))
    # v2 compatibility: the trainer / eval look for <clip>/state.json with done = true
    v2s = json.loads((cdir / 'state.json').read_text()) if (cdir / 'state.json').is_file() else {}
    v2s.update(done=True, easy=dict(n_ships=st['n_ships'], gate_ok=st['gate_ok'], seconds=st['seconds'], bytes=st['bytes'], nonfinite=st['nonfinite']))
    (cdir / 'state.json').write_text(json.dumps(v2s, indent=1, default=float))
    # thin the optical products: keep every 10th satellite pan frame (previews, ortho and orthorectified views are kept whole)
    freed = 0
    rawd = cdir / 'optical' / 'raw'
    if rawd.is_dir():
        for k, f in enumerate(sorted(rawd.glob('*.png'))):
            if k % 10:
                freed += f.stat().st_size
                f.unlink()
    v2s['easy']['optical_raw_thinned_bytes'] = int(freed)
    (cdir / 'state.json').write_text(json.dumps(v2s, indent=1, default=float))
    return 'sar done: ships %d, gate ok %s, %.0f s, margins %s' % (st['n_ships'], st['gate_ok'], st['seconds'], ['%.0f' % m for m in st.get('detect_min_margin_db', [])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['render', 'sar'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='unreal_pilot')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=1)
    ap.add_argument('--wait', action='store_true', help='sar: wait for clips that are not rendered yet')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--ids', default='', help='explicit comma list of clip indices (overrides start / count)')
    a = ap.parse_args()
    (Path(a.out) / a.split).mkdir(parents=True, exist_ok=True)
    logf = Path(a.out) / a.split / ('progress_%s.log' % a.stage)
    ids = [int(x) for x in a.ids.split(',')] if a.ids else list(range(a.start + a.offset, a.start + a.count, a.stride))
    logf = Path(a.out) / a.split / ('progress_%s_%d.log' % (a.stage, a.offset))
    for i in ids:
        t0 = time.time()
        while True:
            try:
                msg = render_stage(a.out, a.split, i) if a.stage == 'render' else sar_stage(a.out, a.split, i)
            except Exception:  # noqa: BLE001
                msg = 'FAILED\n' + traceback.format_exc()
            if a.stage == 'sar' and a.wait and msg == 'not rendered yet':
                time.sleep(30)
                continue
            break
        line = '%s %s %s/c%06d %s (%.0f s)' % (time.strftime('%Y-%m-%d %H:%M:%S'), a.stage, a.split, i, msg, time.time() - t0)
        print(line, flush=True)
        with open(logf, 'a') as f:
            f.write(line + '\n')


if __name__ == '__main__':
    main()
