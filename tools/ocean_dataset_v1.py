"""MIT. Open-ocean optical + SAR dataset generator (Truth Tracks ocean dataset v1).

    .venv/Scripts/python.exe tools/ocean_dataset_v1.py --out $TT_WORK_ROOT/Dataset/ocean_v1 --clips 10 --seed 1
    .venv/Scripts/python.exe tools/ocean_dataset_v1.py --out $TT_WORK_ROOT/Dataset/ocean_v1 --target-gb 200 --resume
    .venv/Scripts/python.exe tools/ocean_dataset_v1.py --out ... --sea-state extreme --modes optical,sar --clips 4
    .venv/Scripts/python.exe tools/ocean_dataset_v1.py --out ... sheet            # contact sheet + report of finished clips

Each clip is a 10 s pass of one Umbra-like LEO satellite (rfecho.orbit: J2 sun-synchronous orbit, spotlight pass with
random graze / squint / side / node / altitude / aimpoint) carrying a 1 m aperture optical telescope (video) and an
X-band SAR, over a synthetic open-ocean scene (no GIS data, prescribed depth, spectral JONSWAP ocean) with 1-6 ships.
Optical: Unreal render through the range-scaled proxy camera on the true line of sight (tools/satellite_video_v1.py
method), then a sensor model (1 m annular-aperture diffraction MTF, detector, jitter, residual atmosphere, shot/read
noise, 12-bit). SAR: tools/ocean_sar_v1.py (radar venv, GPU) -> CPHD phase history, focused image, VideoSAR frames.
Labels: tracks, ship details, per-frame optical boxes + visibility, SAR footprints / Doppler-displaced boxes.
See docs/OCEAN_DATASET_V1.md.
"""
from __future__ import annotations
from tt_paths import RADAR_ROOT, RADAR_PYTHON  # release: configurable roots (tools/tt_paths.py)

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import re
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / '.venv/Scripts/python.exe'
RADAR_PY = Path(str(RADAR_PYTHON))
RFECHO = Path(str(RADAR_ROOT))
sys.path.insert(0, str(RFECHO))
sys.path.insert(0, str(ROOT / 'tools'))

from rfecho import cphd_io as cio  # noqa: E402
from rfecho import geo as rgeo  # noqa: E402
from rfecho import orbit  # noqa: E402

VERSION = 'truthtracks_ocean_dataset_v1'
DURATION = 10.0
C = 299_792_458.0

# --------------------------------------------------------------------------------------------- sampler tables
SEA_STATES = {   # Douglas-like classes by 10 m wind (m/s) and fetch (km)
    'calm': ((1.0, 4.0), (20, 200)),
    'slight': ((4.0, 7.0), (50, 300)),
    'moderate': ((7.0, 11.0), (80, 500)),
    'rough': ((11.0, 15.0), (100, 800)),
    'very_rough': ((15.0, 20.0), (150, 1000)),
    'high': ((20.0, 26.0), (200, 1000)),
    'extreme': ((26.0, 34.0), (300, 1000)),
}
SEA_WEIGHTS = {'calm': .12, 'slight': .16, 'moderate': .2, 'rough': .17, 'very_rough': .14, 'high': .11, 'extreme': .10}
SCENES = [(-55, -60), (-35, 10), (-12, -110), (4, 150), (20, -150), (35, -40), (48, -20), (60, -170)]
LIGHT = {'day': ((25, 80), .55), 'low_sun': ((2, 15), .25), 'twilight': ((-6, 2), .11), 'night': ((-90, -10), .09)}   # night capped ~9 %
CATALOG = ROOT / 'data/assets/vehicles/fleet_catalog.json'
POOL_FILE = ROOT / 'data/dataset/ocean_ship_pool_v1.json'     # ocean sampler hull pool (base 17 + enabled new hulls)
SPEEDS_FILE = ROOT / 'data/dataset/ocean_ship_speeds_v1.json'    # ocean-only per-hull speed ranges (catalog unchanged)
SPEEDS = json.loads(SPEEDS_FILE.read_text(encoding='utf-8'))
SPEEDS_SHA256 = hashlib.sha256(SPEEDS_FILE.read_bytes()).hexdigest()
OPTICAL = dict(
    band='PAN', band_um=(0.45, 0.80), effective_wavelength_um=0.625,
    # WorldView-3 / Legion / Pleiades Neo class: 0.31 m pan GSD at nadir from 617 km -> IFOV ~0.502 urad
    ifov_rad=0.31 / 617e3, reference='WorldView-3 class pan: 0.31 m GSD at nadir from 617 km',
    aperture_m=1.0, central_obscuration=0.3, pixel_pitch_um=8.0, bit_depth=12, read_noise_e=12.0, full_well_e=20000.0,
    jitter_sigma_px=0.15, aberration_mtf_at_nyquist=0.9,
    # pan response = band width x relative QE over the rendered blue / green / red bands plus NIR 700-800 nm, which the
    # renderer does not have: NIR taken as NIR_OVER_RED x red (sea water and painted steel are dark / flat in the NIR)
    pan_weights=dict(B=(0.450, 0.515, 0.55), G=(0.515, 0.595, 0.65), R=(0.595, 0.700, 0.65), NIR=(0.700, 0.800, 0.45)),
    nir_over_red=0.5,
    note='single-channel panchromatic frame camera (video); 1 m annular aperture; GSD from the true slant range '
         '(cross = IFOV R, along-look = IFOV R / cos(incidence))')


SIZE_CLASSES = ('small_under_15m', 'boat_15_40m', 'medium_40_100m', 'large_100_200m', 'very_large_200m_plus')


def size_class(length_m):
    return SIZE_CLASSES[int(np.searchsorted([15.0, 40.0, 100.0, 200.0], length_m, side='right'))]


def load_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


MIN_HULL_M = [0.0]   # set from --min-hull-m (subset runs)


def ship_models():
    c = load_json(CATALOG)['models']
    pool = load_json(POOL_FILE) if POOL_FILE.is_file() else {}
    extra = set(pool.get('enabled_new_models', []))
    out = {}
    for k, m in c.items():
        # new catalogue hulls (e.g. the procedural commercial fleet) join the ocean sampler only once listed in
        # data/dataset/ocean_ship_pool_v1.json enabled_new_models (after their fleet / seakeeping checks pass)
        if k not in pool.get('base_models', [k]) and k not in extra:
            continue
        if float(m.get('length_m') or 0) < MIN_HULL_M[0]:
            continue
        if m.get('class_name') == 'ship' and m.get('playback_ready', True):
            out[k] = dict(role=m.get('fleet_role'), length_m=float(m['length_m']), beam_m=float(m.get('beam_m') or 0),
                          draft_m=float(m.get('draft_m') or 0), display_name=m.get('display_name'),
                          speed_max_mps=float(SPEEDS['models'].get(k, {}).get('speed_max_mps', 3.0)),
                          speed_range_v2_mps=SPEEDS['models'].get(k, {}).get('speed_range_v2_mps'),
                          speed_type=SPEEDS['models'].get(k, {}).get('type'),
                          rights=m.get('rights'))
    return out


def scene_name(lat, lon):
    return 'ocean_v1_%s%02d_%s%03d' % ('n' if lat >= 0 else 's', abs(lat), 'e' if lon >= 0 else 'w', abs(lon))


def ensure_scene(lat, lon):
    name = scene_name(lat, lon)
    path = ROOT / 'data/scenes' / (name + '.json')
    if not path.is_file():
        rep = ROOT / 'Saved/Diagnostics' / ('ocean_v1_scene_%s.json' % name)
        rep.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(PY), str(ROOT / 'tools/prepare_open_ocean.py'), '--name', name, '--latitude', str(lat),
                        '--longitude', str(lon), '--bathymetry', 'prescribed', '--depth', '4000', '--radius', '2000',
                        '--context-radius', '20000', '--report', str(rep)], check=True, cwd=ROOT / 'tools',
                       stdout=subprocess.DEVNULL)
    return name, path


def pick_utc(rng, lat, lon, light):
    lo, hi = LIGHT[light][0]
    T = cio.llh_to_ecef(lat, lon, 0.0)
    for _ in range(40):
        day = dt.datetime(2026, 1, 1) + dt.timedelta(days=int(rng.integers(0, 365)))
        hours = np.arange(0, 24, 0.1)
        el = np.array([rgeo.sun_elevation_deg(day + dt.timedelta(hours=float(h)), T) for h in hours])
        ok = np.nonzero((el >= lo) & (el <= hi))[0]
        if len(ok):
            h = float(hours[rng.choice(ok)] + rng.uniform(0, 0.1))
            t = day + dt.timedelta(hours=h)
            return t.replace(microsecond=0), float(rgeo.sun_elevation_deg(t, T))
    return None, None


def jonswap_stats(u10, fetch_m):
    """Fetch-limited JONSWAP Hs / Tp (Hasselmann et al. 1973 / CERC), capped at the fully developed PM sea."""
    g = 9.81
    x = g * fetch_m / u10 ** 2
    hs = 0.0016 * math.sqrt(x) * u10 ** 2 / g
    tp = 0.286 * x ** (1 / 3) * u10 / g
    hs_pm = 0.21 * u10 ** 2 / g
    tp_pm = 7.69 * u10 / g * 1.0
    return min(hs, hs_pm), min(tp, tp_pm * 1.0 + 1e-9) if hs < hs_pm else tp_pm


def px_for(fleet, models, args):
    """Optical frame size: clips with a hull >= 200 m get 1.5x the pixels (wider footprint so their routes fit)."""
    big = any(models[m]['length_m'] >= 200 for m in fleet)
    return int(round(args.optical_px * (1.5 if big else 1.0) / 16) * 16)


def sample_scenario(clip_id, seed, args, models):
    rng = np.random.default_rng([seed, int(hashlib.sha256(clip_id.encode()).hexdigest()[:8], 16)])
    # sea state
    if args.sea_state in SEA_STATES:
        cls = args.sea_state
    else:
        ks = list(SEA_WEIGHTS)
        cls = str(rng.choice(ks, p=np.array([SEA_WEIGHTS[k] for k in ks]) / sum(SEA_WEIGHTS.values())))
    (u0, u1), (f0, f1) = SEA_STATES[cls]
    u10 = float(rng.uniform(u0, u1))
    fetch = float(rng.uniform(f0, f1) * 1000)
    wind_from = float(rng.uniform(0, 360))
    hs, tp = jonswap_stats(u10, fetch)
    sea = dict(sea_state_class=cls, wind_u10_mps=round(u10, 3), fetch_m=round(fetch, 1), wind_from_deg=round(wind_from, 2),
               ocean_seed=int(rng.integers(1, 2 ** 31 - 1)), ocean_grid=128, spectrum='JONSWAP (deep water, fetch-limited)',
               hs_m_jonswap=round(hs, 3), tp_s_jonswap=round(tp, 3))
    # lighting / location
    lights = list(LIGHT)
    light = args.light if args.light != 'any' else str(rng.choice(lights, p=[LIGHT[k][1] for k in lights]))
    for _ in range(20):
        lat, lon = SCENES[int(rng.integers(len(SCENES)))]
        utc, sun_el = pick_utc(rng, lat, lon, light)
        if utc is not None:
            break
    # weather (clouds / fog / rain) conditioned on the sea state
    storm = cls in ('high', 'extreme')
    cp_choices = ['clear', 'fair', 'cumulus', 'broken', 'stratus', 'overcast'] + (['storm'] * 3 if storm else [])
    cloud = str(rng.choice(cp_choices))
    if cls in ('very_rough',) and rng.uniform() < 0.3:
        cloud = 'storm'
    cov = {'clear': 0.0, 'fair': rng.uniform(.1, .3), 'cumulus': rng.uniform(.25, .5), 'broken': rng.uniform(.5, .75),
           'stratus': rng.uniform(.7, .95), 'overcast': rng.uniform(.85, 1.0), 'storm': rng.uniform(.6, .95)}[cloud]
    fog = None
    if cls in ('calm', 'slight', 'moderate') and rng.uniform() < 0.25:
        fog = dict(visibility_m=round(float(rng.uniform(300, 3000)), 1), top_m=round(float(rng.uniform(60, 400)), 1))
    rain = round(float(rng.uniform(0.3, 1.0)), 3) if cloud == 'storm' and rng.uniform() < 0.7 else 0.0
    weather = dict(cloud_preset=cloud, cloud_coverage=round(float(cov), 3), cloud_seed=int(rng.integers(1, 2 ** 31 - 1)),
                   fog=fog, rain_amount=rain, storm_effects=cloud == 'storm', lightning=bool(cloud == 'storm' and rng.uniform() < 0.3))
    if getattr(args, 'atmosphere', 'clear') == 'clear':
        # default: clear sky, no clouds / fog / haze / rain (the sea state, whitecaps and lighting keep their full range);
        # the sampled weather is drawn anyway (same random stream) and kept for reference only
        weather = dict(atmosphere='clear', cloud_preset='off', cloud_coverage=0.0, cloud_seed=weather['cloud_seed'], fog=None,
                       rain_amount=0.0, storm_effects=False, lightning=False, height_fog=False, aerosol_haze=False,
                       sampled_weather_not_rendered=weather)
    else:
        weather.update(atmosphere='weather', height_fog=True, aerosol_haze=True)
    # ships: 2-12 per clip (weighted to 3-6), mixed hull types, at most 3 large hulls
    counts = list(range(2, 13))
    w = np.array([.10, .14, .15, .15, .13, .10, .07, .05, .04, .04, .03])
    n = int(rng.choice(counts, p=w / w.sum()))
    names = sorted(models)
    large = [k for k in names if models[k]['role'] == 'large_ship']
    small = [k for k in names if models[k]['role'] != 'large_ship']
    # full hull diversity, balanced by size class (row boat 4.5 m .. carrier 335 m): the featured ship of clip i is
    # from size class i mod 5 (round-robin over that class's hulls); the other ships are drawn class-uniformly
    try:
        idx = int(''.join(ch for ch in clip_id.split('#')[0] if ch.isdigit()) or 0)
    except ValueError:
        idx = 0
    by_cls = {}
    for k in names:
        by_cls.setdefault(size_class(models[k]['length_m']), []).append(k)
    cls_names = [c for c in SIZE_CLASSES if c in by_cls]
    fc = cls_names[idx % len(cls_names)]
    featured = by_cls[fc][(idx // len(cls_names)) % len(by_cls[fc])]
    fleet = [featured]
    n_big = int(size_class(models[featured]['length_m']) in ('large_100_200m', 'very_large_200m_plus'))
    while len(fleet) < n:
        c = cls_names[int(rng.integers(len(cls_names)))]
        if c in ('large_100_200m', 'very_large_200m_plus'):
            if n_big >= 3:
                continue
            n_big += 1
        fleet.append(str(rng.choice(by_cls[c])))
    if not any(models[m]['length_m'] < 40 for m in fleet):
        fleet[-1] = str(rng.choice(by_cls[cls_names[0]]))
    fleet = [fleet[0]] + [str(x) for x in rng.permutation(fleet[1:])]
    # speed fraction per ship of its usable range (resolved in stage_plan once the placement radius is known); hulls
    # that can reach the 5 / 8 m/s mBP channels are drawn toward their top speed
    speed_u = [round(float(rng.beta(1.6, 1.1) if models[m]['speed_max_mps'] >= 5 else rng.beta(1.3, 1.6)), 4) for m in fleet]
    wakes = bool(rng.uniform() < 0.85)
    # geometry
    graze = float(rng.uniform(*args.graze))
    squint = float(rng.uniform(*args.squint))
    side = str(rng.choice(['L', 'R']))
    node = str(rng.choice(['asc', 'desc']))
    alt = float(rng.uniform(500, 560))
    aim = [float(rng.uniform(-20, 20)), float(rng.uniform(-20, 20)), 0.0]
    # SAR
    bw = float(rng.choice([300e6, 450e6, 636e6]))
    sar = dict(fc_hz=9.8e9, bandwidth_hz=bw, pol=str(rng.choice(['VV', 'HH'], p=[.6, .4])),
               nesz_db=round(float(rng.uniform(-24, -17)), 2), native_prf_hz=6600.0, scene_half_m=(450.0 if any(models[m]['length_m'] >= 200 for m in fleet) else 300.0),
               pixel_m=round(0.5 * C / (2 * bw), 4))
    return dict(schema=VERSION, clip=clip_id, seed=int(seed), duration_s=DURATION, sea=sea, lighting=dict(
        light_class=light, sun_elevation_deg_target=sun_el), weather=weather,
        scene=dict(latitude=lat, longitude=lon, name=scene_name(lat, lon)), utc_coa=utc.strftime('%Y-%m-%dT%H:%M:%SZ'),
        ships=dict(model_pool=names, model_pool_size=len(names), models=fleet, featured_model=fleet[0], featured_size_class=fc, size_classes=[size_class(models[m]['length_m']) for m in fleet],
                   speed_fraction=speed_u, speeds_file_sha256=SPEEDS_SHA256, wakes=wakes,
                   fleet_seed=int(rng.integers(1, 2 ** 31 - 1))),
        geometry_request=dict(graze_deg=graze, squint_deg=squint, side=side, node=node, alt_km=alt, aimpoint_enu_m=aim),
        sar=sar, optical=dict(OPTICAL, ifov_rad=(args.optical_ifov_urad * 1e-6 if getattr(args, 'optical_ifov_urad', None) else OPTICAL['ifov_rad']),
                              frame_px=[px_for(fleet, models, args)] * 2, fps=args.fps, samples=args.samples))


# --------------------------------------------------------------------------------------------- geometry
def enu_basis(lat, lon):
    e, n, u = cio._enu_basis(lat, lon)
    return np.stack([e, n, u])


def design_geometry(sc):
    """rfecho.orbit pass (J2, SSO, real epoch) through the aimpoint at COA = mid clip; optical frames + SAR prf."""
    gr = sc['geometry_request']
    lat0, lon0 = sc['scene']['latitude'], sc['scene']['longitude']
    o = cio.llh_to_ecef(lat0, lon0, 0.0)
    B = enu_basis(lat0, lon0)
    aim = np.asarray(gr['aimpoint_enu_m'], float)
    aim_ecef = o + aim @ B
    alat, alon, ahae = cio.ecef_to_llh(aim_ecef)
    ps = orbit.design_pass((float(alat), float(alon), float(ahae)), gr['graze_deg'], gr['squint_deg'], gr['side'],
                           gr['node'], gr['alt_km'], epoch=sc['utc_coa'])
    g = dict(ps.geometry)
    geom = dict(model='rfecho.orbit.design_pass (two-body + J2, DOP853, GMST at epoch; sun-synchronous inclination)',
                graze_deg=float(g['graze_deg']), squint_deg=float(g['squint_deg']), side=str(g['side']), node=ps.node,
                alt_km=ps.alt_km, inc_deg=ps.inc_deg, raan_deg=ps.raan_deg, arglat_deg=ps.arglat_deg, ltan_h=ps.ltan_hours,
                azimuth_deg=float(g['azimuth_deg']), slant_range_m=float(g['slant_range_m']),
                ground_range_m=float(g['ground_range_m']), doppler_cone_deg=float(g['doppler_cone_deg']),
                layover_deg=g.get('layover_deg'), twist_deg=float(g['twist_deg']), slope_deg=float(g['slope_deg']),
                epoch_coa_utc=sc['utc_coa'], aimpoint_enu_m=aim.tolist(), aimpoint_llh=[float(alat), float(alon), float(ahae)],
                sun_elevation_deg=float(rgeo.sun_elevation_deg(dt.datetime.strptime(sc['utc_coa'], '%Y-%m-%dT%H:%M:%SZ'), aim_ecef)))
    # SAR prf: scene Doppler bandwidth + target / sea motion, 30 % margin
    P, V = ps.states_ecef(np.array([0.0]))
    R = float(np.linalg.norm(P[0] - aim_ecef))
    lam = C / sc['sar']['fc_hz']
    los = (P[0] - aim_ecef) / R
    vperp = float(np.linalg.norm(V[0] - (V[0] @ los) * los))
    diag = 2 * sc['sar']['scene_half_m'] * math.sqrt(2)
    hs = sc['sea']['hs_m_jonswap']
    tp = max(sc['sea']['tp_s_jonswap'], 1.0)
    v_orb = math.pi * hs / tp + 0.5
    v_max = max(v_orb, 3.0)
    prf = 1.3 * (2 * vperp * diag / (lam * R) + 4 * v_max / lam)
    sc['sar']['prf_hz'] = float(math.ceil(prf / 10) * 10)
    sc['sar']['prf_note'] = 'effective PRF after presumming (scene Doppler band + 2 x max(sea orbital, 3 m/s) motion, x1.3; faster movers wrap in azimuth (flagged in sar_labels))'
    sc['geometry'] = geom
    return ps


def write_radar_geometry(path, sc, ps, step_s=0.25):
    """-TTRadarGeometry input of the shape-labels pass (same format as rfecho.orbit.write_radar_geometry): satellite
    position / velocity in the scene ENU frame (tangent plane at the scene origin) on the simulation clock."""
    lat0, lon0 = sc['scene']['latitude'], sc['scene']['longitude']
    o = cio.llh_to_ecef(lat0, lon0, 0.0)
    B = enu_basis(lat0, lon0)
    t = np.arange(0.0, DURATION + 1e-9, step_s)
    P, V = ps.states_ecef(t - DURATION / 2)
    d = {'frame': 'scene ENU (tangent plane at origin_llh), metres', 'origin_llh': [lat0, lon0, 0.0],
         'generator': 'tools/ocean_dataset_v1.py (rfecho.orbit pass, same satellite as the SAR and optical)',
         'samples': [{'time_s': float(ti), 'radar_enu_m': ((p - o) @ B.T).tolist(), 'radar_velocity_enu_mps': (v @ B.T).tolist()}
                     for ti, p, v in zip(t, P, V)]}
    Path(path).write_text(json.dumps(d, indent=1))
    return d


def camera_path(sc, ps):
    """Range-scaled proxy camera (satellite_video_v1 method) staring at the aimpoint from the true LOS of the same
    satellite; per-frame satellite state for the optical sensor."""
    from scipy.spatial.transform import Rotation
    op = sc['optical']
    W, H = op['frame_px']
    fps = op['fps']
    lat0, lon0 = sc['scene']['latitude'], sc['scene']['longitude']
    o = cio.llh_to_ecef(lat0, lon0, 0.0)
    B = enu_basis(lat0, lon0)
    aim = np.asarray(sc['geometry']['aimpoint_enu_m'], float)
    aim_ecef = o + aim @ B
    ifov = op['ifov_rad']
    f_px = 200.0 * W / 36.0
    n = int(round(DURATION * fps)) + 1
    t = np.arange(n) / fps
    P, V = ps.states_ecef(t - DURATION / 2)
    keys, frames = [], []
    for k in range(n):
        los = P[k] - aim_ecef
        R = float(np.linalg.norm(los))
        u_ecef = los / R
        u = B @ u_ecef
        D = f_px * ifov * R
        cam = aim + u * D
        fwd = -u
        v_enu = B @ (V[k] / np.linalg.norm(V[k]))
        up = v_enu - fwd * (v_enu @ fwd)
        up /= np.linalg.norm(up)
        left = np.cross(up, fwd)
        q = Rotation.from_matrix(np.column_stack([fwd, left, up])).as_quat()
        keys.append({'t_s': round(float(t[k]), 6), 'position_enu_m': [round(float(x), 4) for x in cam],
                     'orientation_xyzw_enu': [float(x) for x in q / np.linalg.norm(q)]})
        el = math.degrees(math.asin(float(u[2])))
        frames.append(dict(frame=k, t_s=float(t[k]), sat_ecef_m=P[k].tolist(), sat_vel_ecef_mps=V[k].tolist(),
                           sat_enu_m=((P[k] - o) @ B.T).tolist(), slant_range_m=R, sat_elevation_deg=el,
                           gsd_cross_m=ifov * R, gsd_along_m=ifov * R / max(math.sin(math.radians(el)), 0.2),
                           proxy_range_m=D, proxy_height_m=float(cam[2]), camera_enu_m=cam.tolist(),
                           camera_q_xyzw_enu=keys[-1]['orientation_xyzw_enu']))
    cp = {'version': 2, 'rig': 'satellite_video', 'generator': 'tools/ocean_dataset_v1.py', 'seed': sc['seed'],
          'duration_s': DURATION, 'key_hz': float(fps), 'keys': keys}
    sc['optical'].update(ifov_rad=ifov, focal_px=f_px, render_focal_mm_36=200.0, telescope_focal_m=op['pixel_pitch_um'] * 1e-6 / ifov,
                         f_number=op['pixel_pitch_um'] * 1e-6 / ifov / op['aperture_m'],
                         gsd_nadir_617km_m=ifov * 617e3, gsd_cross_mid_m=frames[n // 2]['gsd_cross_m'],
                         gsd_along_mid_m=frames[n // 2]['gsd_along_m'],
                         proxy_range_mid_m=frames[n // 2]['proxy_range_m'], proxy_height_min_m=min(f['proxy_height_m'] for f in frames),
                         hfov_proxy_deg=math.degrees(2 * math.atan(W / 2 / f_px)))
    return cp, frames


# --------------------------------------------------------------------------------------------- stages
class Clip:
    def __init__(self, root, cid):
        self.id = cid
        self.dir = Path(root) / 'clips' / cid
        self.dir.mkdir(parents=True, exist_ok=True)

    def state(self):
        p = self.dir / 'state.json'
        return load_json(p) if p.is_file() else {}

    def mark(self, **kw):
        s = self.state()
        s.update(kw)
        (self.dir / 'state.json').write_text(json.dumps(s, indent=1))

    def log(self, msg):
        with open(self.dir / 'clip.log', 'a', encoding='utf-8') as f:
            f.write('[%s] %s\n' % (dt.datetime.now().strftime('%H:%M:%S'), msg))


def stage_plan(clip, seed, args, models):
    if (clip.dir / 'scenario.json').is_file() and (clip.dir / 'camera_path.json').is_file():
        return load_json(clip.dir / 'scenario.json')
    for attempt in range(8):
        sc = sample_scenario(clip.id if attempt == 0 else '%s#%d' % (clip.id, attempt), seed, args, models)
        sc['clip'] = clip.id
        try:
            ps = design_geometry(sc)
            break
        except ValueError as e:
            clip.log('pass design failed (%s); resampling' % e)
    name, _ = ensure_scene(sc['scene']['latitude'], sc['scene']['longitude'])
    cp, frames = camera_path(sc, ps)
    # placement radius: every route (incl. the seakeeping pre-roll) stays inside both the optical footprint at its
    # narrowest frame and the SAR image area, so all ships are in both frames for the whole clip
    W, H = sc['optical']['frame_px']
    foot = min(W * min(f['gsd_cross_m'] for f in frames), H * min(f['gsd_along_m'] for f in frames))
    route_fit = getattr(args, 'route_fit', 'recorded')
    if route_fit == 'recorded':
        # route model v2: only the recorded 10 s (+ hull) must lie inside both frames; straight constant-heading routes
        # anywhere in the frames, the seakeeping pre-roll runs upstream outside them
        rp = float(np.clip(0.47 * foot, 150.0, sc['sar']['scene_half_m'] - 10.0))
    else:
        rp = float(np.clip(0.42 * foot, 120.0, sc['sar']['scene_half_m'] - 40.0))
    sc['ships']['route_model'] = 'recorded_window_v2' if route_fit == 'recorded' else 'full_route_in_circle_v1'
    sc['ships']['max_froude'] = float(getattr(args, 'max_froude', 0.35))
    sc['ships']['placement_radius_m'] = round(rp, 2)
    sc['ships']['optical_footprint_min_m'] = round(foot, 1)
    # trim crowded fleets so the collision-separated routes fit: total hull length <= 2.2 R_p (keep >= 2 ships)
    ms, us = list(sc['ships']['models']), list(sc['ships']['speed_fraction'])
    while len(ms) > 2 and sum(models[m]['length_m'] + 15.0 for m in ms) > 2.2 * rp:
        cand = list(range(1, len(ms)))
        k = max(cand, key=lambda i: models[ms[i]]['length_m']) if sum(models[m]['length_m'] for m in ms) > 1.5 * rp else len(ms) - 1
        sc['ships'].setdefault('trimmed_for_space', []).append(ms.pop(k))
        us.pop(k)
    sc['ships']['models'], sc['ships']['speed_fraction'] = ms, us
    speeds = []
    for m, u in zip(sc['ships']['models'], sc['ships']['speed_fraction']):
        rng_v = models[m].get('speed_range_v2_mps')
        if route_fit == 'recorded' and rng_v:
            # realistic service speed for the type (uniform over its range, displacement-capped)
            speeds.append(round(rng_v[0] + (rng_v[1] - rng_v[0]) * u, 3))
        else:
            vmax = min(models[m]['speed_max_mps'], max(0.6, (2 * 0.9 * rp - models[m]['length_m'] - 20.0) / (DURATION + 35.0)))
            speeds.append(round(0.5 + (vmax - 0.5) * u, 3) if vmax > 0.6 else 0.5)
    sc['ships']['speeds_mps'] = speeds
    if getattr(args, 'subset', None):
        sc['subset'] = args.subset
    sc['ships']['speed_rule'] = ('route model v2: v = v_lo + (v_hi - v_lo) u over speed_range_v2_mps (service range, Froude <= .43)'
                                 if route_fit == 'recorded' else
                                 '0.5 + (v_max - 0.5) u; v_max = min(ocean_ship_speeds_v1 speed_max, route fit '
                                 '(2 * 0.9 R_p - L - 20) / 45 s); u ~ Beta(1.6, 1.1) for hulls reaching 5 m/s, else Beta(1.3, 1.6)')
    # clouds below the proxy camera (the camera is a range-scaled proxy at a few km; clouds above it cannot occlude)
    w = sc['weather']
    hcam = sc['optical']['proxy_height_min_m']
    if w['cloud_preset'] not in ('clear', 'off'):
        rng = np.random.default_rng(sc['weather']['cloud_seed'])
        base = float(min(max(250.0, rng.uniform(0.15, 0.45) * hcam), 0.5 * hcam))
        top = float(rng.uniform(0.6, 0.85) * hcam)
        w['cloud_base_m'] = round(base, 1)
        w['cloud_thickness_m'] = round(max(top - base, 150.0), 1)
        w['cloud_note'] = 'cloud layer kept below the proxy camera height (%.0f m) so it occludes in the optical render' % hcam
    (clip.dir / 'camera_path.json').write_text(json.dumps(cp, indent=1))
    write_radar_geometry(clip.dir / 'radar_geometry.json', sc, ps)
    (clip.dir / 'optical_frames.json').write_text(json.dumps(frames, indent=1))
    (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
    return sc


FLEET_SEED = 42   # the Unreal run seed (run_dataset_export passes no -TTSeed): a fleet clip prepared with another seed is
                  # rejected by the runtime cache check and re-prepared in-game (~1 min per ship); placement varies instead
                  # through a per-clip / per-attempt placement radius


def cat_len(model):
    return float(load_json(CATALOG)['models'][model]['length_m'])


def radius_for(sc, attempt):
    r = sc['ships']['placement_radius_m'] * np.random.default_rng([sc['ships']['fleet_seed'], attempt]).uniform(0.9, 1.0)
    return float(round(r, 3))


def stage_fleet(clip, sc, args):
    fdir = clip.dir / 'fleet'
    if (fdir / 'manifest.json').is_file() and clip.state().get('fleet') == 'done':
        return fdir
    if fdir.exists():
        shutil.rmtree(fdir)
    s = sc['sea']
    models = list(sc['ships']['models'])
    spd = dict(zip(sc['ships']['models'], sc['ships'].get('speeds_mps') or []))
    for attempt in range(6):
        t0 = time.perf_counter()
        cmd = [str(PY), str(ROOT / 'tools/prepare_fleet.py'), '--scene', str(ROOT / 'data/scenes' / (sc['scene']['name'] + '.json')),
               '--output', str(fdir), '--duration', '%g' % DURATION, '--ship-fleet', json.dumps(models), '--aircraft', '0',
               '--seed', str(FLEET_SEED), '--utc', utc_start(sc), '--static-water',
               '--seakeeping', 'spectral_pressure', '--ocean-grid', str(s['ocean_grid']), '--ocean-wind', str(s['wind_u10_mps']),
               '--ocean-fetch', str(s['fetch_m']), '--ocean-wind-from', str(s['wind_from_deg']), '--ocean-seed', str(s['ocean_seed']),
               '--placement-radius', '%.3f' % radius_for(sc, attempt), '--ship-workers', '3']
        if spd:
            cmd += ['--ship-speeds', json.dumps([float(spd.get(m, 3.0)) for m in models])]
        if sc['ships'].get('route_model') == 'recorded_window_v2':
            cmd += ['--route-fit', 'recorded', '--max-froude', '%.3f' % sc['ships'].get('max_froude', 0.45)]
        with open(clip.dir / 'fleet.log', 'w') as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
        clip.log('fleet attempt %d exit %d in %.0f s (%s)' % (attempt, r.returncode, time.perf_counter() - t0, models))
        if r.returncode == 0:
            sc['ships']['models_prepared'] = models
            sc['ships']['speeds_prepared_mps'] = [float(spd.get(m, 3.0)) for m in models] if spd else None
            sc['ships']['fleet_seed_used'] = FLEET_SEED
            sc['ships']['placement_radius_used_m'] = radius_for(sc, attempt)
            sc['timing'] = dict(sc.get('timing', {}), fleet_s=time.perf_counter() - t0)
            (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
            clip.mark(fleet='done')
            return fdir
        if fdir.exists():
            shutil.rmtree(fdir)
        import re
        txt = (clip.dir / 'fleet.log').read_text(errors='replace')
        bad = set(re.findall(r'Spectral ship (\S+) failed: Ship exceeds', txt))
        if bad:   # small hull outside the incident-pressure envelope at this sea state: drop it
            models = [m for m in models if m not in bad]
            sc['ships'].setdefault('dropped_outside_envelope', []).extend(sorted(bad))
            if not models:
                cat = load_json(CATALOG)['models']
                big = sorted([k for k, v in cat.items() if v.get('class_name') == 'ship' and v.get('fleet_role') == 'large_ship'
                              and float(v['length_m']) >= 140])
                models = [big[sc['ships']['fleet_seed'] % len(big)]]
        elif 'Cannot fit a collision-separated' in txt and len(models) > 2 and re.search(r'route for ([0-9.]+) m ship', txt):
            Lf = float(re.search(r'route for ([0-9.]+) m ship', txt).group(1))
            cand = [i for i, m in enumerate(models) if i > 0 and abs(cat_len(m) - Lf) < 0.6]
            k = cand[-1] if cand else len(models) - 1
            sc['ships'].setdefault('dropped_no_route', []).append(models.pop(k))
        elif ('No route fits' in txt or 'Cannot fit a collision-separated' in txt or 'exceeds the displacement guard' in txt) and spd and attempt < 3:
            spd = {k: max(0.5, round(v * 0.7, 3)) for k, v in spd.items()}   # long fast routes: slow down first
            sc['ships']['speeds_reduced_for_route_fit'] = True
        elif len(models) > 2 and attempt >= 1:
            models = models[:-2] if len(models) > 5 else models[:-1]   # placement failures: drop ships (keep >= 2)
    raise RuntimeError('fleet preparation failed (see fleet.log)')


def utc_start(sc):
    t = dt.datetime.strptime(sc['utc_coa'], '%Y-%m-%dT%H:%M:%SZ') - dt.timedelta(seconds=DURATION / 2)
    return t.strftime('%Y-%m-%dT%H:%M:%SZ')


def render_command(clip, sc, report):
    s, w, op = sc['sea'], sc['weather'], sc['optical']
    models = load_json(CATALOG)['models']
    shipm = sc['ships']['models_prepared']
    nl = sum(1 for m in shipm if models[m].get('fleet_role') == 'large_ship')
    W, H = op['frame_px']
    a = [str(PY), str(ROOT / 'tools/run_dataset_export.py'), '--scene', sc['scene']['name'], '--runtime',
         '--duration', '%g' % DURATION, '--fps', str(op['fps']), '--samples', str(op['samples']), '--width', str(W),
         '--height', str(H), '--count', '0', '--ships', str(len(shipm) - nl), '--large-ships', str(nl), '--aircraft', '0',
         '--fleet', str(clip.dir / 'fleet/manifest.json'), '--camera-path', str(clip.dir / 'camera_path.json'),
         '--focal-length', '200', '--focus-distance', '%.1f' % op['proxy_range_mid_m'], '--utc', utc_start(sc),
         '--weather', 'clear', '--time-of-day', 'keep', '--weather-exposure', '--stable-render-sampling', '--static-water',
         '--spectral-ocean', '--ocean-grid', str(s['ocean_grid']), '--ocean-wind', str(s['wind_u10_mps']),
         '--ocean-fetch', str(s['fetch_m']), '--ocean-wind-from', str(s['wind_from_deg']), '--ocean-seed', str(s['ocean_seed']),
         '--cloud-preset', w['cloud_preset'], '--cloud-seed', str(w['cloud_seed']), '--cloud-wind', str(s['wind_u10_mps']),
         '--cloud-wind-from', str(s['wind_from_deg']), '--cirrus-coverage', '0', '--fast-record',
         '--timeout', '2400', '--report', str(report), '--labels', '--sensor-noise', 'off']
    if (clip.dir / 'radar_geometry.json').is_file():
        a += ['--radar-geometry', str(clip.dir / 'radar_geometry.json')]
    if w['cloud_preset'] not in ('clear', 'off'):
        a += ['--cloud-coverage', str(w['cloud_coverage']), '--cloud-base', str(w['cloud_base_m']),
              '--cloud-thickness', str(w['cloud_thickness_m'])]
    if not w.get('height_fog', True):
        a.append('--fog-off')
    if w.get('fog'):
        a += ['--fog-range', str(w['fog']['visibility_m']), '--fog-height', str(w['fog']['top_m'])]
    if w.get('rain_amount'):
        a += ['--rain-amount', str(w['rain_amount']), '--rain-seed', str(w['cloud_seed']), '--rain-wind', str(s['wind_u10_mps']),
              '--rain-wind-from', str(s['wind_from_deg'])]
    if w.get('storm_effects'):
        a.append('--storm-effects')
    if w.get('lightning'):
        a += ['--lightning']
    if not sc['ships']['wakes']:
        a.append('--no-ship-wakes')
    if (clip.dir / 'kelvin').is_dir():                 # ship-wave fields shared with the radar (tools/ocean_mesh/wake_field.py)
        a += ['--kelvin-dir', str(clip.dir / 'kelvin')]
    if sc['geometry']['sun_elevation_deg'] < -4:
        a.append('--night-exposure')
    return a


def stage_render(clip, sc, args):
    if clip.state().get('render') == 'done' and (clip.dir / 'ue_run/manifest.json').is_file():
        return clip.dir / 'ue_run'
    report = clip.dir / 'render_report.json'
    cmd = render_command(clip, sc, report)
    (clip.dir / 'render_command.json').write_text(json.dumps(cmd, indent=1))
    t0 = time.perf_counter()
    lock = [str(PY), str(ROOT / 'tools/ue_lock.py'), '--label', 'ocean_dataset_v1', '--'] + cmd
    with open(clip.dir / 'render.log', 'w') as lf:
        r = subprocess.run(lock, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
    el = time.perf_counter() - t0
    rep = load_json(report) if report.is_file() else {}
    clip.log('render exit %d in %.0f s' % (r.returncode, el))
    if r.returncode or not rep.get('runs'):
        raise RuntimeError('render failed (render.log / render_report.json)')
    run = Path(rep['runs'][0])
    dst = clip.dir / 'ue_run'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(run), str(dst))
    sc['timing'] = dict(sc.get('timing', {}), render_s=el, ue_run_source=str(run))
    (clip.dir / 'scenario.json').write_text(json.dumps(sc, indent=1))
    clip.mark(render='done')
    return dst


# --------------------------------------------------------------------------------------------- driver
BUSY_PATTERNS = ('gpubench', 'gpu_bench', 'benchmark_gpu', 'bench_gpu')


def gpu_busy_other(patterns=BUSY_PATTERNS):
    """Command line of another process that is benchmarking the GPU (other sessions), else ''."""
    try:
        out = subprocess.run(['powershell', '-NoProfile', '-c', 'Get-CimInstance Win32_Process | % { $_.CommandLine }'],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        return ''
    for line in out.splitlines():
        low = line.lower()
        if 'get-ciminstance' in low:
            continue
        if any(p in low for p in patterns):
            return line.strip()[:160]
    return ''


def wait_gpu_pause(root):
    """Hold GPU work while <root>/PAUSE_GPU exists (another session needs the card) or a GPU benchmark runs."""
    while True:
        if (Path(root) / 'PAUSE_GPU').exists():
            reason = 'PAUSE_GPU file'
        else:
            reason = gpu_busy_other()
        if not reason:
            return
        print('[%s] GPU held (%s); waiting' % (dt.datetime.now().strftime('%H:%M:%S'), reason[:80]), flush=True)
        time.sleep(60)


def dataset_bytes(root):
    p = Path(root) / 'index.jsonl'
    seen = {}
    if p.is_file():
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
                seen[r['clip']] = r['bytes']
            except Exception:  # noqa: BLE001
                pass
    return sum(seen.values())


def changelog(root, msg):
    p = Path(root) / '_reports/CHANGELOG.md'
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.is_file()
    with open(p, 'a', encoding='utf-8') as f:
        if new:
            f.write('# Ocean dataset v1 changelog\n\n')
        f.write('- %s %s\n' % (dt.datetime.now().strftime('%Y-%m-%d %H:%M'), msg))


def run_dataset(args):
    import ocean_dataset_post_v1 as post_mod
    root = Path(args.out)
    (root / '_reports').mkdir(parents=True, exist_ok=True)
    models = ship_models()
    man = root / 'manifest.json'
    if man.is_file():
        m = load_json(man)
        if not args.resume and m.get('seed') != args.seed:
            raise SystemExit('dataset exists with seed %s: pass --resume (or another --out)' % m.get('seed'))
        args.seed = m['seed']
    else:
        man.write_text(json.dumps(dict(schema=VERSION, seed=args.seed, created_utc=dt.datetime.utcnow().isoformat() + 'Z',
                                       args={k: v for k, v in vars(args).items()}, sea_states=SEA_STATES,
                                       sea_weights=SEA_WEIGHTS, scenes=SCENES, lighting=LIGHT, optical=OPTICAL,
                                       ship_speeds_file=str(SPEEDS_FILE.relative_to(ROOT)), ship_speeds_sha256=SPEEDS_SHA256,
                                       generator='tools/ocean_dataset_v1.py'), indent=1, default=str))
    done = set()
    if (root / 'index.jsonl').is_file():
        for line in (root / 'index.jsonl').read_text().splitlines():
            try:
                done.add(json.loads(line)['clip'])
            except Exception:  # noqa: BLE001
                pass
    target = args.target_gb * 1e9 if args.target_gb else None
    limit = args.clips if args.clips else (10 ** 6 if target else 10)
    ids = ('c%06d' % k for k in range(int(getattr(args, 'start_index', 0) or 0), 10 ** 7))
    todo = (c for c in ids if c not in done)
    prep = cf.ThreadPoolExecutor(args.prep_workers)
    post = cf.ThreadPoolExecutor(args.post_workers)
    pending, posts = [], []
    issued = 0
    started = time.perf_counter()

    def prep_one(clip):
        sc = stage_plan(clip, args.seed, args, models)
        stage_fleet(clip, sc, args)
        return clip, sc

    def fin(clip, sc):
        try:
            r = post_mod.finish_clip(root, clip, sc, args)
            print('[%s] done %s qa=%s %.2f GB  total %.1f GB' % (dt.datetime.now().strftime('%H:%M:%S'), clip.id,
                  r['qa_passed'], r['bytes'] / 1e9, dataset_bytes(root) / 1e9), flush=True)
        except Exception as e:  # noqa: BLE001
            clip.log('finish error: %s\n%s' % (e, traceback.format_exc()))
            print('finish failed', clip.id, e, flush=True)

    while True:
        while issued < limit and len(pending) < args.prep_workers + 1 and (target is None or dataset_bytes(root) < target):
            clip = Clip(root, next(todo))
            issued += 1
            pending.append(prep.submit(prep_one, clip))
        if not pending:
            break
        fut = pending.pop(0)
        try:
            clip, sc = fut.result()
        except Exception as e:  # noqa: BLE001
            print('prep failed:', e, flush=True)
            continue
        wait_gpu_pause(root)
        if clip.state().get('done'):
            continue
        try:
            print('[%s] render %s (%s, %s, %s, %d ships)' % (dt.datetime.now().strftime('%H:%M:%S'), clip.id,
                  sc['sea']['sea_state_class'], sc['lighting']['light_class'], sc['weather']['cloud_preset'],
                  len(sc['ships']['models_prepared'])), flush=True)
            stage_render(clip, sc, args)
        except Exception as e:  # noqa: BLE001
            clip.log('render error: %s' % e)
            print('render failed', clip.id, e, flush=True)
            continue
        posts = [p for p in posts if not p.done()]
        while len(posts) >= args.post_workers:      # post stages (labels, optical, SAR) overlap the next renders
            cf.wait(posts, return_when=cf.FIRST_COMPLETED)
            posts = [p for p in posts if not p.done()]
        posts.append(post.submit(fin, clip, sc))
        if target and dataset_bytes(root) >= target:
            break
    for p in posts:
        p.result()
    prep.shutdown(cancel_futures=True)
    print('finished: %.1f GB in %.0f s' % (dataset_bytes(root) / 1e9, time.perf_counter() - started), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', nargs='?', default='run', choices=['run', 'sheet'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--clips', type=int, help='new clips to make (default 10; unlimited with --target-gb)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--sea-state', default='any', choices=['any'] + list(SEA_STATES))
    ap.add_argument('--light', default='any', choices=['any'] + list(LIGHT))
    ap.add_argument('--route-fit', default='recorded', choices=['recorded', 'full'],
                    help='recorded (default, route model v2): only the recorded clip segment must lie in the frames, realistic '
                         'service speeds; full: v1 model (whole route incl. pre-roll inside a ~200-260 m circle, slow ships)')
    ap.add_argument('--max-froude', type=float, default=0.45, help='displacement route guard for prepare_fleet (<= .45)')
    ap.add_argument('--min-hull-m', type=float, default=0.0, help='only hulls at least this long (subset runs)')
    ap.add_argument('--start-index', type=int, default=0, help='first clip index to use for new clips (continue numbering after existing ones)')
    ap.add_argument('--subset', help='tag written to every new clip (scenario, index), e.g. fast_large_v1')
    ap.add_argument('--atmosphere', default='clear', choices=['clear', 'weather'],
                    help='clear (default): no clouds / fog / haze / rain; weather: sampled clouds, fog, rain (cloudy split)')
    ap.add_argument('--modes', default='optical,sar', help='comma list of optical, sar')
    ap.add_argument('--target-gb', type=float, help='stop once the dataset reaches this size')
    ap.add_argument('--resume', action='store_true', help='continue an existing dataset (its seed; finished clips skipped)')
    ap.add_argument('--graze', type=float, nargs=2, default=(20.0, 70.0))
    ap.add_argument('--squint', type=float, nargs=2, default=(-30.0, 30.0))
    ap.add_argument('--optical-px', type=int, default=1600)
    ap.add_argument('--optical-ifov-urad', type=float, help='optical IFOV in microradians (default 0.502: WorldView-3 class; '
                    'e.g. ~0.3 for a Clarity-1-like 10 cm class sensor at its own altitude)')
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--samples', type=int, default=2)
    ap.add_argument('--prep-workers', type=int, default=3, help='parallel CPU fleet preparations')
    ap.add_argument('--post-workers', type=int, default=3, help='parallel post stages (labels_v1 is CPU-bound, ~9 min / clip)')
    ap.add_argument('--keep-raw', action='store_true', help='keep the raw SAR phase history (CPHD) for every clip')
    ap.add_argument('--keep-raw-fraction', type=float, default=0.02, help='keep the raw CPHD for this fraction of clips (deterministic by clip id)')
    ap.add_argument('--mbp-speeds', default='5,8,12.5,20', help='mBP hypothesis speeds, m/s; one set of 4 headings 90 deg apart per speed')
    ap.add_argument('--mbp-preset', choices=['ocean', 'vehicle'], help='ocean: 5,8,12.5,20 m/s; vehicle (land clips): 5,10,20,40 m/s')
    ap.add_argument('--mbp-heading-offsets', default='0,22.5,45,67.5', help='heading offset per set, deg relative to the radar look direction')
    ap.add_argument('--far-clutter', action='store_true', help='add SAR sidelobe / ambiguity clutter (slow)')
    a = ap.parse_args()
    a.modes = [m.strip() for m in a.modes.split(',')]
    MIN_HULL_M[0] = a.min_hull_m
    if a.mbp_preset:
        a.mbp_speeds = {'ocean': '5,8,12.5,20', 'vehicle': '5,10,20,40'}[a.mbp_preset]
    if a.cmd == 'sheet':
        import ocean_dataset_sheet_v1 as sh
        sh.main(Path(a.out))
    else:
        run_dataset(a)


if __name__ == '__main__':
    main()

