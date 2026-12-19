"""MIT. Ambiguities and sidelobe clutter of the open sea around the 1.5 km scene, from the Umbra far-clutter module of this
project (rfecho.farclutter: real Umbra-07 antenna pattern, native PRF 6,600 Hz range ambiguities k = -2..2, azimuth ambiguities
through the presum Doppler mask, receive-window gate). Open ocean: all water on the ellipsoid, no land, no other ships.

 * the far sea gets the SAME brightness model as the scene's own sea (sea_model.sigma0_sea at each far cell's incidence, the
   scene's wind and polarisation), not the fixed 'water_rough' material of the land scenes;
 * the scene square itself is left to the main sea (exclude_fn on the north-up square);
 * one far-clutter signal per ocean scene and receive channel, added to the scene's base signal (sea only), so every clip of the
   sea carries it.
Ghosts of the scene's own ships are not here: their azimuth ambiguities fall about lambda R PRF / (2 V) = 9 km away and their
range ambiguities 23 km away, outside the scene.

    radar venv: python tools/ocean_mesh/far_sea.py $TT_WORK_ROOT/Dataset/ocean_mesh_pilot pilot 0,8      (measurement, prints levels)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)


def build(sc, g, cfg=None, log=print):
    """FarClutter of one ocean scene (points, amplitudes with the scene's sea brightness model)"""
    import sea_model as SEA
    from rfecho import farclutter as fc, geo, materials as mat
    cfg = cfg or {}
    col, origin, B, aim, half = g['col'], g['origin'], g['B'], g['aim'], g['half']
    sar, sea = sc['sar'], sc['sea']

    def in_scene(p):
        enu = (np.asarray(p, np.float64) - origin) @ B.T
        return (np.abs(enu[:, 0] - aim[0]) < half) & (np.abs(enu[:, 1] - aim[1]) < half)
    import zlib
    seed = zlib.crc32((sc['scene_key'] + '/far').encode()) % 2 ** 31
    far = fc.make_far_clutter(col, native_prf=sar['native_prf_hz'], k_max=int(cfg.get('far_k_max', 2)), floor_db=float(cfg.get('far_floor_db', -70.0)),
                              cell_m=float(cfg.get('far_cell_m', 25.0)), cell_far_m=float(cfg.get('far_cell_far_m', 100.0)), exclude_fn=in_scene,
                              landcover='sea', sea_material='water_rough', band='X', pol=sar['pol'], seed=seed, bright=False, progress=False)
    # brightness: replace the land-scene water material by the scene's own sea model at each cell's incidence angle
    m = col.num_vectors // 2
    sat = 0.5 * (np.asarray(col.pvp['TxPos'][m], np.float64) + np.asarray(col.pvp['RcvPos'][m], np.float64))
    los = sat[None, :] - far.pos
    los /= np.linalg.norm(los, axis=1)[:, None]
    inc = np.arccos(np.clip((los * geo.ellipsoid_normal(far.pos)).sum(1), -1.0, 1.0))
    phi = math.radians(sc['geometry']['azimuth_deg']) - math.radians(sea['wind_from_deg'])
    lam = 299_792_458.0 / sar['fc_hz']
    s_new = SEA.sigma0_sea(inc, sea['wind_u10_mps'], np.full(inc.shape, phi), sar['pol'], lam)
    s_old = mat.sigma0_curve('water_rough', inc, 'X', sar['pol'])
    far.amp = (far.amp * np.sqrt(s_new / np.maximum(s_old, 1e-12))).astype(np.complex64)
    far.info['sea_sigma0_source'] = 'tools/ocean_mesh/sea_model.py at each cell (scene wind, polarisation)'
    far.info['incidence_deg_range'] = [float(np.degrees(inc.min())), float(np.degrees(inc.max()))]
    return far


def synth(sc, g, cfg=None, log=print):
    """(signal channel 1, signal channel 2, stats): the far-clutter phase history for both receive phase centres"""
    from rfecho import farclutter as fc
    t0 = time.perf_counter()
    far = build(sc, g, cfg, log)
    s1, st1 = fc.synth_far(g['col'], far, device='gpu', progress=False)
    s2, st2 = fc.synth_far(g['col2'], far, device='gpu', progress=False)
    stats = dict(points=int(len(far)), power_db_by_band=far.info['power_db_by_band'], az_half_m=far.info['az_half_m'], range_span_m=far.info['range_span_m'],
                 seconds=time.perf_counter() - t0, native_prf_hz=far.info['native_prf_hz'], k_max=far.info['k_max'], floor_db=far.info['floor_db'])
    return s1, s2, stats


if __name__ == '__main__':
    import json
    import pickle
    sys.path.insert(0, str(HERE.parents[0]))
    import mesh_gen as MG
    root, split, ids = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')]
    for i in ids:
        plan = pickle.load(open(MG.RC.work_dir(root, split, i) / 'plan.pkl', 'rb'))
        sc = plan['sc']
        g = MG.RC.geometry(sc)
        sar = sc['sar']
        col = g['col']
        ns = col.num_samples
        rho_g = MG.C / (2 * sar['bandwidth_hz']) / math.cos(g['graze'])
        cell = rho_g * sc['geometry']['az_res_cpi_m']
        from rfecho import videosar as vs
        cal = 1.0 / (ns * float(np.mean(vs._taylor(ns))) * math.sqrt(cell))
        s1, s2, st = synth(sc, g)
        z, tc, vplan, (xs, ys) = MG.EG.form_frames(s1, col, g['origin'], g['B'], g['aim'], g['half'], cal)
        P = np.abs(z) ** 2
        lvl = 10 * math.log10(float(P.mean()))
        print(json.dumps(dict(clip=i, scene=sc['scene_key'], wind=sc['sea']['wind_u10_mps'], pol=sar['pol'], graze=sc['geometry']['graze_deg'], nesz_db=sar['nesz_db'],
                              far_points=st['points'], seconds=st['seconds'], power_db_by_band=st['power_db_by_band'], az_half_km=st['az_half_m'] / 1e3,
                              range_span_km=[x / 1e3 for x in st['range_span_m']],
                              image_mean_db=lvl, image_p99_over_mean_db=10 * math.log10(float(np.percentile(P, 99) / P.mean())),
                              note='image level in the stored calibration: the same units in which an empty clip reads (noise + sea) + 1.55 dB'), indent=1), flush=True)
        np.save(str(WORK_ROOT / ('Runs/mesh_v1/far_test_c%d_f9.npy' % i)), z[9])
