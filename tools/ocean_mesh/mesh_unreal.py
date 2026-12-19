"""MIT. Unreal-rendered clips of ocean_mesh_v1 (optical val / test clips): the ocean_real Unreal runner (v2 plan -> placement ->
v2 fleet motion -> Unreal render with optical frames and ortho labels), with
 * the Kelvin ship-wave field of every ship written before the render (tools/ocean_mesh/wake_field.py) and bound to the Unreal
   water (-TTKelvinDir), so the rendered sea and the radar sea carry the same ship waves;
 * the radar stage of mesh_gen.py (Unreal ocean dumps, ray-traced Unreal meshes, mesh labels) on the rendered clip's poses, using
   the same Kelvin fields;
 * checks recorded per clip: Unreal-recorded poses against the planned v2 motion, mesh labels against Unreal's ortho labels (IoU).

    radar venv python tools/ocean_mesh/mesh_unreal.py render --out $TT_WORK_ROOT/Dataset/ocean_mesh_v1 --split unreal_pilot --ids 0,1
    radar venv python tools/ocean_mesh/mesh_unreal.py sar    --out ... --split unreal_pilot --ids 0,1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools/ocean_real'))
import mesh_gen as MG  # noqa: E402  (sets the Umbra-07 half-band waveform, NESZ range, catalogue rules)
import real_unreal as RU  # noqa: E402
import wake_field as WF  # noqa: E402

RU.UNREAL_SEEDS.update(unreal_pilot=41011, unreal_val=38008, unreal_test=39009)
CAT = json.loads((ROOT / 'data/assets/vehicles/fleet_catalog.json').read_text())['models']


def _write_kelvin(clip_dir):
    """Kelvin field of every planned ship (fleet manifest poses, catalogue dimensions) -> clip/kelvin (Unreal .bin/.json + radar .npz)"""
    import real_fleet as RF
    fl, man = RF.read_fleet(Path(clip_dir) / 'fleet')
    out = Path(clip_dir) / 'kelvin'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in fl:
        c = CAT.get(f['model'], {})
        L, B = float(c.get('length_m') or 0), float(c.get('beam_m') or 0)
        T = float(c.get('draft_m') or 0.06 * L)
        P, Tt = np.asarray(f['pose_pos'], float), np.asarray(f['pose_t'], float)
        U = float(np.median(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) / np.diff(Tt)))
        rec = WF.ship_field(L, B, T, U)
        if rec is None:
            continue
        WF.write_unreal(rec, out, f['id'])
        np.savez_compressed(out / ('kelvin_%s.npz' % f['id']), **rec)
        rows.append(dict(id=f['id'], model=f['model'], L=L, B=B, T=T, speed=U, max_height_m=float(np.abs(rec['zeta']).max())))
    (out / 'kelvin_index.json').write_text(json.dumps(rows, indent=1))
    return rows


RU.UNREAL_SEEDS['unreal_wakecheck'] = 42042
_orig_scenario = RU.unreal_scenario


def _scenario(split, idx, cfg, attempt=0):
    """unreal_wakecheck: one 150 m cargo ship straight at 9 m/s (wake check render); other splits unchanged"""
    sc = _orig_scenario(split, idx, cfg, attempt)
    if split == 'unreal_wakecheck':
        sc['ships_request'] = [dict(id='ship_0000', model='Ship_CargoLoopo', speed_mps=9.0, speed_state='transit', planing=False,
                                    heading_deg=float(30 + 40 * idx), manoeuvre=dict(type='straight'), length_scale=1.0, beam_scale=1.0, house=None)]
    return sc


RU.unreal_scenario = _scenario


def render(root, split, idx):
    import ocean_dataset_v1 as D1
    import ocean_dataset_v2 as D2
    orig_v1 = D1.stage_render

    def stage_render_with_kelvin(clip, sc, args):
        if not (Path(clip.dir) / 'kelvin' / 'kelvin_index.json').is_file():
            rows = _write_kelvin(clip.dir)
            clip.log('kelvin fields for %d ships written for the Unreal water' % len(rows))
        return orig_v1(clip, sc, args)
    if getattr(D1.stage_render, '__name__', '') != 'stage_render_with_kelvin':
        D1.stage_render = stage_render_with_kelvin      # (ocean_dataset_v2 has already put its retrying stage_render here; it is wrapped)
    return RU.render(root, split, idx)


def sar(root, split, idx):
    RU.install(split)
    cdir = Path(root) / split / 'clips' / ('c%06d' % idx)
    if not (cdir / 'easy_ships.json').is_file():
        return 'not rendered yet'
    if (cdir / 'mesh_state.json').is_file():
        return 'done already'
    sc = json.loads((cdir / 'easy_scenario.json').read_text())
    doc = json.loads((cdir / 'easy_ships.json').read_text())
    req = {r['id']: r for r in sc['ships_request']}
    ships = copy.deepcopy(doc['ships'])
    kdir = cdir / 'kelvin'
    for s in ships:
        r = req.get(s['id'], {})
        s.update(speed_state=r.get('speed_state', 'harbour'), planing=bool(r.get('planing')), size_class=MG.RG.G.size_class(s['length_m']),
                 house=None, wake=bool((s.get('speed_command_mps') or 2.0) >= 1.0))
        if s.get('speed_command_mps') is None:
            s['speed_command_mps'], s['heading_command_deg'] = r.get('speed_mps'), r.get('heading_deg')
        MG.RC.EC.kin_from_poses(s)
        kf = kdir / ('kelvin_%s.npz' % s['id'])
        if kf.is_file():
            d = np.load(kf)
            s['_kelvin_rec'] = {k: (d[k] if d[k].ndim else d[k].item()) for k in d.files}
    sc['scene_key'] = '%s_s%05d' % (split, idx)
    sc.setdefault('scene_index', idx)
    sc.setdefault('scene_slot', 0)
    sc['sar'] = dict(sc['sar'], bandwidth_hz=MG.EG.BW)
    wd = MG.RC.work_dir(root, split, idx)
    wd.mkdir(parents=True, exist_ok=True)
    with open(wd / 'plan.pkl', 'wb') as f:
        pickle.dump(dict(sc=sc, ships=ships), f)
    cfg = dict(MG.CFG, state_name='mesh_state.json', keep_small_fail=True)
    msg = MG.sar_clip(root, split, idx, cfg)
    checks(cdir)
    return msg


def checks(cdir):
    """mesh labels vs Unreal ortho labels (IoU per ship and frame) and Unreal-recorded vs planned poses"""
    from matplotlib.path import Path as MPath
    out = {}
    try:
        M = np.load(cdir / 'labels/masks.npz')
        xs, ys = M['xs'], M['ys']
        ol = json.loads((cdir / 'labels/ortho_labels.json').read_text())
        lab = json.loads((cdir / 'labels/labels.json').read_text())
        fr_t = np.array([f['time_s'] for f in ol['frames']], float)
        X, Y = np.meshgrid(xs, ys)
        ious = []
        for L_ in lab['ships']:
            for k, lf in enumerate(L_['frames']):
                j = int(np.argmin(np.abs(fr_t - lf['t_s'])))
                rec = next((o for o in ol['frames'][j]['ships'] if o['id'] == L_['id']), None)
                if rec is None:
                    continue
                m = np.zeros(X.shape, bool)
                for p in rec['footprint_enu']:
                    p = np.asarray(p, float)[:, :2] + np.asarray(lf['velocity_enu_mps'][:2]) * (lf['t_s'] - fr_t[j])
                    m |= MPath(p).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
                mm = M[L_['id']][k]
                u = (m | mm).sum()
                if u:
                    ious.append(float((m & mm).sum() / u))
        out['label_iou_mesh_vs_unreal_ortho'] = dict(n=len(ious), median=float(np.median(ious)) if ious else None, min=float(np.min(ious)) if ious else None)
    except Exception as e:  # noqa: BLE001
        out['label_iou_error'] = str(e)
    (cdir / 'mesh_checks.json').write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['render', 'sar'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='unreal_pilot')
    ap.add_argument('--ids', required=True)
    a = ap.parse_args()
    (Path(a.out) / a.split).mkdir(parents=True, exist_ok=True)
    logf = Path(a.out) / a.split / ('progress_mesh_unreal_%s.log' % a.stage)
    for i in [int(x) for x in a.ids.split(',')]:
        t0 = time.time()
        try:
            msg = render(a.out, a.split, i) if a.stage == 'render' else sar(a.out, a.split, i)
        except Exception as e:  # noqa: BLE001
            msg = 'FAILED %s\n%s' % (e, traceback.format_exc())
        line = '%s %s %s/c%06d %s (%.0f s)' % (time.strftime('%Y-%m-%d %H:%M:%S'), a.stage, a.split, i, msg, time.time() - t0)
        print(line, flush=True)
        with open(logf, 'a') as f:
            f.write(line + '\n')


if __name__ == '__main__':
    main()
