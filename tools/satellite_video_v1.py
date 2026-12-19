"""SkySat-style satellite video demo for TruthTracks (video mode only; PAN band).

    # 1. plan: orbit pass + range-scaled proxy camera path (no Unreal)
    .venv/Scripts/python.exe tools/satellite_video_v1.py plan --scene ecology_denver_classes_v3_lanes_v1 --out $TT_WORK_ROOT/Satellite/denver_v1
    # 2. render (Unreal, under the shared lock) + PAN conversion + track products (pov 'satellite')
    .venv/Scripts/python.exe tools/ue_lock.py --label tracks -- .venv/Scripts/python.exe tools/satellite_video_v1.py render --plan $TT_WORK_ROOT/Satellite/denver_v1/satellite_plan.json
    # 3. post only (already rendered run; a dataset-rig skysat_video run carries its plan in camera_path.json)
    .venv/Scripts/python.exe tools/satellite_video_v1.py post --plan .../satellite_plan.json --run <run_dir>
    .venv/Scripts/python.exe tools/satellite_video_v1.py post --run <run_dir> [--camera-path <clip camera_path.json>]
    # 4. display video only: re-stretch images/pan from the 11-bit images/pan_raw, remux the STANAG 4609 TS
    .venv/Scripts/python.exe tools/satellite_video_v1.py display --run <run_dir>

This is the ONE SkySat video implementation: the demo runner (tools/run_demo_v1.py, rig satellite_video_v1), the dataset
rig catalogue (tools/dataset_rigs_v1.py rig skysat_video -> build_plan) and the track exporter (pov 'satellite') all use
it; tools/skysat_video_v1.py is a thin compatibility wrapper around `post`.

Geometry. A circular two-body orbit at the SkySat operational altitude (475 km, sun-synchronous inclination computed
from J2) passes the target so that at mid-clip the spacecraft looks at it with the requested off-nadir angle and look
azimuth; the spacecraft stares at the target for the whole clip (SkySat video is a staring collection: Planet's sample
metadata shows ~6 deg convergence and ~95 deg azimuth change over 60 s). Earth rotation is applied (ECEF), no
perturbations. Unreal cannot render from 475 km, so the camera is a RANGE-SCALED PROXY: on the true line of sight from
the target to the satellite at distance D(t) = f_px * ifov * R(t) (R = true slant range), with the focal length f_px
fixed (default 200 mm on the 36 mm sensor, the renderer's maximum) so the rendered pixel footprint equals SkySat's (ifov * R). Pixel scale, look direction, convergence and image
motion match the real geometry; perspective differs slightly (proxy field of view ~10 deg vs ~0.3 deg, proxy range ~10 km), i.e. relief
displacement varies a little across the frame. The per-frame satellite state (ECEF/ECI position and velocity, attitude
quaternion, off-nadir/look/incidence angles, slant range, GSD, band) is written to satellite_video.json in the run;
tools/track_export_v1.py turns it into ST 0601 platform metadata (spaceborne), a Planet-style frame index and
STANAG 4676 / VMTI products restricted to ground vehicles and aircraft (pov 'satellite').
Specs and sources: data/tracks/track_profiles_v1.json platforms.skysat, data/dataset/camera_models_v1.json
skysat_video_pan, PAN_SOURCES below, docs/TRACK_OUTPUTS_V1.md.

PAN sensor model (post, per frame; constants in PAN_MODEL, sources in PAN_SOURCES):
  1. sRGB -> linear. Pan band 450-900 nm = width x relative-QE weights of the Planet B/G/R/NIR band edges; the renderer has
     no NIR, so NIR = (NIR/red ratio of the pixel's semantic class, labels/semantic) x red (vegetation bright in NIR,
     water dark); without semantic labels an excess-green vegetation mask stands in. Spectrally flat grey stays grey.
  2. Residual atmosphere above the proxy camera (the render already has the haze below it): Rayleigh + aerosol optical
     depth above the proxy height along the true slant airmass 1/sin(elevation); L = L0 T + L_path (1 - T).
  3. System MTF on the render grid: diffraction of the 35 cm annular aperture at the pan effective wavelength x residual
     aberration x square-pixel detector sinc, point-sampled at the detector pixel centres (aliasing kept).
  4. Radiometry: 11-bit DN = dark + gain x L; noise variance read^2 + k (DN - dark), sigma 4.3 DN at DN 600 (d'Angelo et
     al. 2014, SkySat-1 video pan); seeded per frame; quantised -> images/pan_raw/<frame>.png (16-bit PNG, 11-bit DN).
  5. Display: one clip-constant tone curve (2-98 % stretch over frames sampled across the clip, auto gamma putting the
     clip median at mid-grey, 40 % histogram-equalisation blend) -> images/pan/<frame>.png (8 bit; demo, compose and the
     STANAG 4609 TS video). `display --run <run>` re-derives it from images/pan_raw (the raw DN are never rewritten).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_export_v1 import Geo, geodetic_to_ecef, ecef_to_geodetic, enu_basis, PROFILES, load_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MU, RE, J2, WE = 3.986004418e14, 6378137.0, 1.08262668e-3, 7.2921150e-5


def sso_inclination(alt_m):
    a = RE + alt_m
    node_rate = 2 * math.pi / (365.2422 * 86400)
    return math.degrees(math.acos(-node_rate * a ** 3.5 / (1.5 * J2 * RE ** 2 * math.sqrt(MU))))


def gmst_rad(t: dt.datetime):
    jd = (t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    return math.radians((280.46061837 + 360.98564736629 * jd) % 360.0)


def eci_fields(fr, utc: dt.datetime):
    """ECI (GMST rotation of ECEF; no precession/nutation/polar motion) position, velocity, camera attitude."""
    g = gmst_rad(utc)
    Rz = np.array([[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]])
    S, V = np.array(fr['ecef_m']), np.array(fr['ecef_vel_mps'])
    S_eci = Rz @ S
    w, x, y, z = fr['q_cam_to_ecef_wxyz']
    q = (Rotation.from_matrix(Rz) * Rotation.from_quat([x, y, z, w])).as_quat()
    return {'eci_m': S_eci.tolist(), 'eci_vel_mps': (Rz @ V + np.cross([0, 0, WE], S_eci)).tolist(),
            'q_cam_to_eci_wxyz': [q[3], q[0], q[1], q[2]], 'eci_frame': 'GMST-rotated ECEF (TEME-like approximation)'}


def rot_axis(v, axis, ang):
    axis = axis / np.linalg.norm(axis)
    return v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * (axis @ v) * (1 - math.cos(ang))


def destination(lat, lon, az_deg, gamma):
    la, lo, az = math.radians(lat), math.radians(lon), math.radians(az_deg)
    la2 = math.asin(math.sin(la) * math.cos(gamma) + math.cos(la) * math.sin(gamma) * math.cos(az))
    lo2 = lo + math.atan2(math.sin(az) * math.sin(gamma) * math.cos(la), math.cos(gamma) - math.sin(la) * math.sin(la2))
    return math.degrees(la2), math.degrees(lo2)


def to_enu(vec_ecef, lat, lon):
    e, n, u = enu_basis(lat, lon)
    return np.array([vec_ecef @ e, vec_ecef @ n, vec_ecef @ u])


CORE_MARGIN_M = 20.0


def build_plan(scene_name, target=None, target_up=0.0, utc='2026-06-21T17:30:00Z', off_nadir=15.0, look_azimuth=100.0,
               pass_dir='descending', duration=None, fps=None, proxy_focal_mm=200.0, altitude_m=None, out=None, scene=None,
               generator='tools/satellite_video_v1.py', core_fit='auto', core_margin_m=CORE_MARGIN_M):
    """Orbit pass + range-scaled proxy camera path. Returns (camera_path, plan_doc); `out` (dir) writes camera_path.json
    and satellite_plan.json. Shared by the plan CLI, the demo runner and the dataset rig catalogue (skysat_video).

    core_fit: the SkySat frame is fixed (2560 x 1080 px x GSD), so the plan is fitted to the scene's detailed core
    (terrain / imagery core bounds) instead: 'auto' keeps every pixel of every frame (footprint incl. platform motion,
    image rotation and proxy perspective) at least core_margin_m inside the core by moving the target the least
    distance; when the requested geometry cannot fit, the other pass direction / look azimuths are tried and the
    geometry with the largest worst-frame core coverage wins. 'report' only measures; 'off' skips. The result is
    plan_doc['core_coverage'] (fraction of image pixels over the core, per clip)."""
    scene = scene or load_json(ROOT / 'data/scenes' / (scene_name + '.json'))
    kw = dict(target_up=target_up, utc=utc, duration=duration, fps=fps, proxy_focal_mm=proxy_focal_mm, altitude_m=altitude_m,
              scene=scene, generator=generator)
    if core_fit == 'off':
        return _write_plan(*_build_plan(scene_name, target, off_nadir=off_nadir, look_azimuth=look_azimuth, pass_dir=pass_dir, **kw), out)
    core = core_bounds(scene)
    t0 = np.array(target if target is not None else (0.0, 0.0), float)
    cands = [(float(off_nadir), pass_dir, float(look_azimuth))]
    if core_fit == 'auto':   # least change first: look azimuth / pass, then smaller off-nadir (smaller GSD, less proxy keystone)
        other = 'ascending' if pass_dir == 'descending' else 'descending'
        for on in sorted({float(off_nadir), *(float(off_nadir) * f for f in (2 / 3, 1 / 3)), min(2.0, float(off_nadir))}, reverse=True):
            cands += [(on, pd, (look_azimuth + d) % 360.0) for pd in (pass_dir, other) for d in range(0, 360, 30)
                      if (on, pd, d) != (float(off_nadir), pass_dir, 0)]
    best = None
    for i, (on, pd, laz) in enumerate(cands):
        tgt = t0
        if core_fit == 'auto':
            for _ in range(3):  # the footprint barely changes with a small target move: shift, rebuild, re-measure
                cp, doc = _build_plan(scene_name, tgt, off_nadir=on, look_azimuth=laz, pass_dir=pd, **kw)
                new = fit_target(tgt, footprint_core_coverage(cp, doc, core, core_margin_m, grid=(9, 5)), core, core_margin_m)
                if np.allclose(new, tgt, atol=.05):
                    break
                tgt = new
        cp, doc = _build_plan(scene_name, tgt, off_nadir=on, look_azimuth=laz, pass_dir=pd, **kw)
        cov = footprint_core_coverage(cp, doc, core, core_margin_m)
        score = (round(cov['min_fraction'], 4), -i)
        if best is None or score > best[0]:
            best = (score, cp, doc, cov, on, pd, laz, tgt, i + 1)
        if cov['min_fraction'] >= 1.0:
            break   # first (least-changed) geometry with a clean frame
    _, cp, doc, cov, on, pd, laz, tgt, tried = best
    cov.update(mode=core_fit, requested=dict(target_enu_m=[float(x) for x in t0], off_nadir_deg=float(off_nadir), pass_dir=pass_dir,
                                             look_azimuth_deg=float(look_azimuth)),
               chosen=dict(target_enu_m=[round(float(x), 2) for x in tgt], off_nadir_deg=round(on, 3), pass_dir=pd, look_azimuth_deg=laz),
               target_shift_m=round(float(np.linalg.norm(np.asarray(tgt) - t0)), 2), candidates_tried=tried)
    doc['core_coverage'] = cov
    if cov['min_fraction'] < 1.0:
        print('WARNING: SkySat footprint exceeds the detailed core (worst frame %.1f %% of pixels over the core, %g m margin): '
              'the core is smaller than the fixed frame; prepare a larger core (tools/prepare_location.py --radius)'
              % (100 * cov['min_fraction'], core_margin_m), file=sys.stderr)
    return _write_plan(cp, doc, out)


def core_bounds(scene):
    """Detailed core extent (west, south, east, north) in scene ENU metres: native terrain + imagery bounds (outside it
    only the coarse display surroundings exist)."""
    if (scene.get('surroundings') or {}).get('core_bounds_m'):
        return [float(x) for x in scene['surroundings']['core_bounds_m']]
    t = scene['terrain']
    b = [t['west_m'], t['south_m'], t['east_m'], t['north_m']]
    im = t.get('imagery_extent_m')
    if im:
        b = [max(b[0], im['west_m']), max(b[1], im['south_m']), min(b[2], im['east_m']), min(b[3], im['north_m'])]
    return [float(x) for x in b]


def frame_ground_points(key, W, H, f_px, z, grid=(33, 15)):
    """ENU points on the plane z of a grid of image pixels (edges included) for one proxy camera key (x fwd, y left, z up)."""
    Rm = Rotation.from_quat(key['orientation_xyzw_enu']).as_matrix()
    fwd, left, up = Rm[:, 0], Rm[:, 1], Rm[:, 2]
    P = np.asarray(key['position_enu_m'], float)
    U, V = np.meshgrid(np.linspace(0, W, grid[0]) - W / 2, np.linspace(0, H, grid[1]) - H / 2)   # right, down
    d = fwd * f_px - left * U[..., None] - up * V[..., None]
    s = (z - P[2]) / d[..., 2]
    return P + d * s[..., None]


def footprint_core_coverage(cam_path, plan_doc, core, margin=CORE_MARGIN_M, grid=(33, 15), every=None):
    """Per-frame fraction of image pixels whose ground point (target height) lies >= margin inside the core."""
    W, H = plan_doc['frame_px']
    f, z = plan_doc['focal_px'], plan_doc['target_enu_m'][2]
    keys = cam_path['keys']
    step = every or max(1, len(keys) // 30)
    idx = sorted(set(range(0, len(keys), step)) | {len(keys) - 1})
    w, s, e, n = core
    fr, lo, hi = [], np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    for k in idx:
        g = frame_ground_points(keys[k], W, H, f, z, grid)[..., :2]
        inside = (g[..., 0] >= w + margin) & (g[..., 0] <= e - margin) & (g[..., 1] >= s + margin) & (g[..., 1] <= n - margin)
        fr.append(float(inside.mean()))
        lo, hi = np.minimum(lo, g.reshape(-1, 2).min(0)), np.maximum(hi, g.reshape(-1, 2).max(0))
    t = np.asarray(plan_doc['target_enu_m'][:2], float)
    over = dict(west=w + margin - lo[0], south=s + margin - lo[1], east=hi[0] - (e - margin), north=hi[1] - (n - margin))
    return dict(core_bounds_m=[round(x, 2) for x in core], margin_m=margin, frames_checked=len(idx), grid_px=list(grid),
                min_fraction=min(fr), mean_fraction=float(np.mean(fr)), frames_fully_inside=int(sum(x >= 1.0 for x in fr)),
                footprint_bbox_rel_target_m=[round(float(x), 1) for x in (*(lo - t), *(hi - t))],
                overshoot_m={k: round(float(max(0.0, v)), 1) for k, v in over.items()},
                core_size_m=[round(e - w, 1), round(n - s, 1)], footprint_bbox_size_m=[round(float(x), 1) for x in hi - lo],
                fits=min(fr) >= 1.0)


def fit_target(target, cov, core, margin):
    """Smallest target move that puts the clip's footprint bounding box inside the core, per axis (centred on an axis
    where the footprint is larger than the core: the largest covered extent)."""
    w, s, e, n = core
    x0, y0, x1, y1 = cov['footprint_bbox_rel_target_m']
    out = []
    for c, a, b, lo_c, hi_c in ((target[0], x0, x1, w + margin, e - margin), (target[1], y0, y1, s + margin, n - margin)):
        lo_t, hi_t = lo_c - a, hi_c - b     # allowed target interval on this axis
        out.append(min(max(c, lo_t), hi_t) if lo_t <= hi_t else (lo_t + hi_t) / 2)
    return np.array(out)


def _write_plan(cam_path, plan_doc, out):
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'camera_path.json').write_text(json.dumps(cam_path, indent=1))
        plan_doc['camera_path'] = str(out / 'camera_path.json')
        (out / 'satellite_plan.json').write_text(json.dumps(plan_doc, indent=1))
    return cam_path, plan_doc


def _build_plan(scene_name, target=None, target_up=0.0, utc='2026-06-21T17:30:00Z', off_nadir=15.0, look_azimuth=100.0,
                pass_dir='descending', duration=None, fps=None, proxy_focal_mm=200.0, altitude_m=None, scene=None,
                generator='tools/satellite_video_v1.py'):
    """One orbit pass + proxy camera path for a fixed geometry (no core fitting)."""
    prof = load_json(PROFILES)['platforms']['skysat']
    geo = Geo(scene['origin'])
    alt = float(altitude_m or prof['orbit']['altitude_m'])
    inc = sso_inclination(alt)
    fps, dur = fps or prof['video']['frame_rate_hz'], duration or prof['video']['duration_s']['min']
    W, H = prof['video']['frame_px']
    ifov = prof['gsd']['ifov_rad']
    te, tn = target if target is not None else (0.0, 0.0)
    te, tn = float(te), float(tn)
    tu = float(target_up)
    tlat, tlon, tmsl, thae = (float(x) for x in geo.to_lla(te, tn, tu))
    T = geodetic_to_ecef(tlat, tlon, thae)
    rT = float(np.linalg.norm(T))
    r = rT + alt
    theta = math.radians(off_nadir)
    eps = math.asin(min(1.0, r / rT * math.sin(theta)))  # incidence at the target
    gamma = eps - theta
    slat, slon = destination(tlat, tlon, (look_azimuth + 180.0) % 360.0, gamma)
    S0 = geodetic_to_ecef(slat, slon, 0.0)
    S0 = S0 / np.linalg.norm(S0) * r
    sin_b = max(-1.0, min(1.0, math.cos(math.radians(inc)) / math.cos(math.radians(slat))))
    beta = math.degrees(math.asin(sin_b))
    heading = (180.0 - beta) % 360.0 if pass_dir == 'descending' else beta % 360.0
    e, n, u = enu_basis(slat, slon)
    vdir = e * math.sin(math.radians(heading)) + n * math.cos(math.radians(heading))
    normal = np.cross(S0, vdir)
    nmot = math.sqrt(MU / r ** 3)
    utc_mid = dt.datetime.strptime(utc[:19], '%Y-%m-%dT%H:%M:%S')
    times = np.arange(int(round(dur * fps)) + 1) / fps
    tmid = dur / 2
    # range-scaled proxy: fixed focal so that the rendered pixel footprint = ifov x true slant range
    R_mid = float(np.linalg.norm(S0 - T))
    # the renderer accepts 10-200 mm (36 mm sensor); the longest focal gives the most orthographic proxy
    f_px = min(200.0, float(proxy_focal_mm)) * W / 36.0
    proxy_range_mid = f_px * ifov * R_mid
    keys, frames = [], []
    for t in times:
        dtm = t - tmid
        S_in = rot_axis(S0, normal, nmot * dtm)
        S = rot_axis(S_in, np.array([0, 0, 1.0]), -WE * dtm)  # ECEF (frame fixed at mid-clip)
        frames.append((t, S))
    pos = [S for _, S in frames]
    for k, (t, S) in enumerate(list(frames)):
        S_prev = pos[max(0, k - 1)]
        S_next = pos[min(len(pos) - 1, k + 1)]
        V = (S_next - S_prev) / ((min(len(pos) - 1, k + 1) - max(0, k - 1)) / fps)
        los = S - T
        R = float(np.linalg.norm(los))
        u_ecef = los / R
        u_enu = to_enu(u_ecef, tlat, tlon)
        D = f_px * ifov * R
        cam = np.array([te, tn, tu]) + u_enu * D
        fwd = -u_enu
        v_enu = to_enu(V / np.linalg.norm(V), tlat, tlon)
        up_img = v_enu - fwd * (v_enu @ fwd)
        up_img /= np.linalg.norm(up_img)
        left = np.cross(up_img, fwd)
        Rm = np.column_stack([fwd, left, up_img])
        q = Rotation.from_matrix(Rm).as_quat()
        keys.append({'t_s': round(float(t), 6), 'position_enu_m': [round(float(x), 4) for x in cam],
                     'orientation_xyzw_enu': [float(x) for x in q / np.linalg.norm(q)]})
        lat, lon, hae = ecef_to_geodetic(*S)
        se, sn, su = enu_basis(lat, lon)
        to_t = -u_ecef
        look_az = math.degrees(math.atan2(to_t @ se, to_t @ sn)) % 360.0
        off_nadir = math.degrees(math.acos(max(-1, min(1, -(to_t @ su)))))
        te_, tn_, tu_ = enu_basis(tlat, tlon)
        sat_el = math.degrees(math.asin(u_ecef @ tu_))
        sat_az = math.degrees(math.atan2(u_ecef @ te_, u_ecef @ tn_)) % 360.0
        incidence = 90.0 - sat_el
        vel_enu_s = np.array([V @ se, V @ sn, V @ su])
        bore = -u_ecef  # camera optical frame (x right, y down, z boresight) in ECEF; image up = along-track
        upv = V / np.linalg.norm(V)
        upv = upv - bore * (upv @ bore)
        upv /= np.linalg.norm(upv)
        right = np.cross(-upv, bore)
        qe = Rotation.from_matrix(np.column_stack([right, -upv, bore])).as_quat()
        gsd_cross = ifov * R
        gsd_along = gsd_cross / max(0.2, math.cos(math.radians(incidence)))
        frames[k] = {'t_s': round(float(t), 6), 'utc_offset_s': round(float(t - tmid), 6),
                     'lat': lat, 'lon': lon, 'hae': hae, 'ecef_m': S.tolist(), 'ecef_vel_mps': V.tolist(),
                     'q_cam_to_ecef_wxyz': [qe[3], qe[0], qe[1], qe[2]],
                     'heading_deg': math.degrees(math.atan2(vel_enu_s[0], vel_enu_s[1])) % 360.0,
                     'ground_speed_mps': float(math.hypot(vel_enu_s[0], vel_enu_s[1])),
                     'look_azimuth_deg': look_az, 'off_nadir_deg': off_nadir, 'sat_azimuth_deg': sat_az,
                     'sat_elevation_deg': sat_el, 'incidence_deg': incidence, 'slant_range_m': R,
                     'ground_range_m': float(rT * math.acos(max(-1, min(1, (S @ T) / (np.linalg.norm(S) * rT))))),
                     'gsd_cross_m': gsd_cross, 'gsd_along_m': gsd_along, 'gsd_m': math.sqrt(gsd_cross * gsd_along),
                     'proxy_range_m': D}
        frames[k].update(eci_fields(frames[k], utc_mid + dt.timedelta(seconds=float(t - tmid))))
    focal_mm = f_px * 36.0 / W
    cam_path = {'version': 2, 'rig': 'satellite_video', 'generator': generator, 'seed': 0,
                'duration_s': float(dur), 'key_hz': float(fps), 'keys': keys}
    utc_start = utc_mid - dt.timedelta(seconds=tmid)
    plan_doc = {'schema': 'truthtracks_satellite_video_v1', 'platform': prof['name'], 'band': prof['video']['band'],
                'band_id': [b for b in prof['bands'] if b['name'] == 'PAN'][0]['id'], 'wavelengths': prof['bands'],
                'scene': scene_name, 'target_enu_m': [te, tn, tu], 'target_lla': [tlat, tlon, thae],
                'utc_start': utc_start.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z', 'utc_mid': utc_mid.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'orbit': {'altitude_m': alt, 'inclination_deg': inc, 'pass': pass_dir, 'radius_m': r,
                          'speed_inertial_mps': nmot * r, 'model': 'circular two-body, Earth rotation, no perturbations'},
                'mid': {'off_nadir_deg': off_nadir, 'look_azimuth_deg': look_azimuth},
                'frame_px': [W, H], 'fps': fps, 'duration_s': dur, 'ifov_rad': ifov, 'focal_px': f_px, 'render_focal_mm_36': focal_mm,
                'proxy': {'range_mid_m': proxy_range_mid, 'hfov_deg': math.degrees(2 * math.atan(W / 2 / f_px)),
                          'note': 'range-scaled proxy camera on the true line of sight; pixel scale = ifov x true slant range'},
                'camera_model': 'skysat_video_pan', 'frames': frames,
                'sources': prof['sources'] + list(PAN_SOURCES.values())}
    return cam_path, plan_doc


def plan_summary(plan_doc):
    frames = plan_doc['frames']
    T = geodetic_to_ecef(*plan_doc['target_lla'])
    mid = frames[len(frames) // 2]
    return {'inclination_deg': round(plan_doc['orbit']['inclination_deg'], 3), 'heading_deg': round(mid['heading_deg'], 2),
            'off_nadir_mid': round(mid['off_nadir_deg'], 3), 'sat_elevation_mid': round(mid['sat_elevation_deg'], 3),
            'slant_range_mid_km': round(mid['slant_range_m'] / 1000, 2), 'gsd_mid_m': round(mid['gsd_m'], 3),
            'convergence_deg': round(math.degrees(math.acos(max(-1, min(1, np.dot(
                np.array(frames[0]['ecef_m']) - T, np.array(frames[-1]['ecef_m']) - T) / (
                frames[0]['slant_range_m'] * frames[-1]['slant_range_m']))))), 3),
            'azimuth_change_deg': round((frames[-1]['sat_azimuth_deg'] - frames[0]['sat_azimuth_deg'] + 540) % 360 - 180, 2),
            'footprint_m': [round(plan_doc['frame_px'][0] * mid['gsd_cross_m']), round(plan_doc['frame_px'][1] * mid['gsd_along_m'])],
            'focal_mm_36': round(plan_doc['render_focal_mm_36'], 3), 'proxy_range_mid_m': round(plan_doc['proxy']['range_mid_m'], 1),
            'proxy_hfov_deg': round(plan_doc['proxy']['hfov_deg'], 3)}


def plan(a):
    _, doc = build_plan(a.scene, a.target, a.target_up, a.utc, a.off_nadir, a.look_azimuth, a.pass_dir, a.duration, a.fps,
                        a.proxy_focal_mm, out=a.out, core_fit=a.core_fit, core_margin_m=a.core_margin)
    cov = {k: doc['core_coverage'][k] for k in ('min_fraction', 'mean_fraction', 'fits', 'chosen', 'target_shift_m', 'overshoot_m',
                                                 'core_size_m', 'footprint_bbox_size_m')} if doc.get('core_coverage') else None
    print(json.dumps(dict(plan=doc['camera_path'].replace('camera_path.json', 'satellite_plan.json'), **plan_summary(doc), core_coverage=cov), indent=1))


# ------------------------------------------------------------------------------------------------- PAN sensor model
# Planet SkySat band edges (nm) and an assumed front-illuminated CMOS relative QE per band (no published SkySat QE curve)
PAN_BANDS = dict(blue=(450, 515, .55), green=(515, 595, .65), red=(605, 695, .65), nir=(740, 900, .35))
# NIR / red reflectance ratio by semantic class (typical spectra, USGS Spectral Library v7 magnitudes): green vegetation
# NDVI ~0.6-0.75 (ratio 4-7), water ~0.3, snow ~0.9, soils / urban materials ~1.1-1.3
NIR_RATIO = dict(default=1.15, tree=5., palm=5., shrub=4.5, tree_context=5., grass=4., ground_grass=4., low_vegetation=4., crop=4.5, crop_field=4.,
                 water_sea=.3, water_inland=.3, water_lake=.3, water_river=.3, snow_cover=.9, sky=1., sky_dome=1.)
PAN_MODEL = dict(
    pan_effective_wavelength_um=.65, central_obscuration=.3, aberration_mtf_at_nyquist=.9,
    rayleigh_tau_pan=.055, aerosol_tau_pan=.12, rayleigh_scale_height_m=8000., aerosol_scale_height_m=1200., path_radiance=.35,
    dark_dn=64., gain_dn=1900., bits=11, read_noise_dn=3.0, noise_ref_dn=600., noise_ref_sigma_dn=4.3,
    # display video only (images/pan; the 11-bit images/pan_raw is never changed): one clip-constant tone curve =
    # percentile stretch over frames sampled across the whole clip, then a gamma chosen so the clip median lands on
    # display_median_target (bright noon scenes: concrete / sand dominate the histogram), blended with the clip's
    # cumulative histogram (partial equalisation) for mid-tone separation; no per-frame adaptation (no flicker)
    stretch_percentiles=[2., 98.], display_gamma='auto', display_median_target=.5, display_gamma_range=[.45, 2.2],
    display_equalize=.4, display_sample_frames=12)
PAN_SOURCES = dict(
    planet_docs='https://docs.planet.com/data/imagery/skysat/ (video 30-120 s, nominal 30 fps, pan 450-900 nm from Basic L1A pan, 3.6 m focal, three 5.5 MP CMOS, 475 km operational, no stabilisation applied to frames)',
    planet_spec_2018='SkySat Imagery Product Specification, Planet, May 2018 (https://www.l3harris.com/sites/default/files/2023-06/Planet%20SkySat%20Specification%20Sheet.pdf): video PAN half of the camera only; band edges B 450-515, G 515-595, R 605-695, NIR 740-900, Pan 450-900 nm; scene ~2560 x 1080 px; video frame-index sample gsd 0.96 m at 55.5 deg elevation',
    dangelo_2014="d'Angelo, Kuschk, Reinartz 2014, Evaluation of SkyBox video and still image products, ISPRS Arch. XL-1, 95 (https://isprs-archives.copernicus.org/articles/XL-1/95/2014/): 6.5 um pixels, 2560x2160 detectors, raw video 2560x1080 px at 30 fps up to 90 s, 11-bit raw frames, video pan noise sigma 4.3 DN (DN 361-853, SNR 114)",
    eoportal='https://www.eoportal.org/satellite-missions/skysat (35 cm Ritchey-Chretien aperture, 3.6 m focal, video 1.1 m GSD at nadir for SkySat-1 ~600 km, min. video field 2.0 x 1.1 km)',
    esa_2020='https://earth.esa.int/eogateway/news/improved-resolution-for-skysat-data-and-extension-of-planet-data-availability (orbit lowered from 500 to 450 km, 2020)',
    rayleigh='Bucholtz 1995, Appl. Opt. 34, 2765: tau_R(0.65 um) ~ 0.05 at sea level (pan-weighted ~0.055)',
    nir_ratio='USGS Spectral Library v7 (Kokaly et al. 2017, https://doi.org/10.5066/F7RR1WDJ): magnitudes of NIR/red reflectance ratios (assumption, class-level)')
PAN_APPROXIMATIONS = [
    'RGB render has no NIR: NIR = class NIR/red ratio x red (semantic labels, else an excess-green vegetation mask); sRGB primaries stand in for the Planet B/G/R bands',
    'rendered RGB is display-referred (tone-mapped); linearised sRGB is used as relative radiance',
    'haze below the proxy camera comes from the renderer; only the column above it is added analytically',
    'central obscuration 0.3 and residual aberration MTF 0.9 at Nyquist are assumptions (not published)',
    'noise split between read and shot terms is assumed; total sigma calibrated to the published SkySat-1 video measurement']


def srgb_to_linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def pan_band_weights():
    w = {k: (b - a) * qe for k, (a, b, qe) in PAN_BANDS.items()}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def annular_mtf(nu, eps):
    """Diffraction MTF of an annular pupil (outer radius 1, obscuration eps) at normalised frequency nu = f / f_cutoff
    (numerical pupil autocorrelation, radially symmetric, interpolated)."""
    n = 512
    x = (np.arange(n) - n / 2) / (n / 4)  # pupil diameter spans n/2 samples
    X, Y = np.meshgrid(x, x)
    r = np.hypot(X, Y)
    P = ((r <= 1) & (r >= eps)).astype(float)
    A = np.abs(np.fft.ifft2(np.abs(np.fft.fft2(P)) ** 2))
    A = np.fft.fftshift(A) / A.max()
    prof = A[n // 2, n // 2:]
    shift = np.arange(len(prof)) / (n / 2)  # pupil shift / diameter = f / f_cutoff
    return np.interp(np.clip(nu, 0, 1), shift, prof, right=0.)


def system_mtf(shape, scale, cam):
    """2-D system MTF on the render grid (scale = render pixels per detector pixel)."""
    pitch = cam['pixel_pitch_um'] * 1e-6
    F = cam['focal_mm'][0] * 1e-3
    lam = PAN_MODEL['pan_effective_wavelength_um'] * 1e-6
    fy = np.fft.fftfreq(shape[0])[:, None] * scale
    fx = np.fft.rfftfreq(shape[1])[None, :] * scale  # cycles per detector pixel
    fcut = cam['aperture_m'] / (lam * F) * pitch  # cutoff, cycles / detector pixel
    rho = np.hypot(fx, fy)
    m = annular_mtf(rho / fcut, PAN_MODEL['central_obscuration']) * np.exp(np.log(PAN_MODEL['aberration_mtf_at_nyquist']) * (rho / .5) ** 2) \
        * np.abs(np.sinc(fx) * np.sinc(fy))
    d_nyq = float(annular_mtf(np.array([.5 / fcut]), PAN_MODEL['central_obscuration'])[0])
    return m, dict(cutoff_cycles_per_px=round(fcut, 4), nyquist_over_cutoff=round(.5 / fcut, 4), f_number=round(F / cam['aperture_m'], 3),
                   mtf_at_nyquist=round(d_nyq * PAN_MODEL['aberration_mtf_at_nyquist'] * float(np.sinc(.5)), 4), diffraction_mtf_at_nyquist=round(d_nyq, 4),
                   detector_mtf_at_nyquist=round(float(np.sinc(.5)), 4), aberration_mtf_at_nyquist=PAN_MODEL['aberration_mtf_at_nyquist'])


def to_pan(run, sat_frames, seed=0):
    """Rendered RGB -> SkySat PAN video: images/pan_raw (16-bit PNG holding the 11-bit DN) and images/pan (8-bit display).
    sat_frames: per-frame satellite state (sat_elevation_deg, proxy_range_m). Returns the model record."""
    from PIL import Image
    from scipy import ndimage
    cam = load_json(ROOT / 'data/dataset/camera_models_v1.json')['models']['skysat_video_pan']
    Wd, Hd = cam['frame_px']
    src = sorted((run / 'images/rgb').glob('*.png'))
    if not src:
        raise SystemExit('no rendered frames in %s' % (run / 'images/rgb'))
    W, H = Image.open(src[0]).size
    scale = W / Wd
    out_raw, out_pan = run / 'images/pan_raw', run / 'images/pan'
    for d in (out_raw, out_pan):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    lut = np.full(256, NIR_RATIO['default'], np.float32)
    try:
        import labels_v1 as LV
        by_name = LV.load_taxonomy()[2]
        for name, r in NIR_RATIO.items():
            if name in by_name:
                lut[by_name[name]] = r
    except Exception:  # noqa: BLE001  (taxonomy optional: rgb fallback below)
        by_name = {}
    sem = run / 'labels/semantic'
    nir_source = 'semantic' if by_name and all((sem / p.name).is_file() for p in src) else 'rgb_excess_green'
    bw = pan_band_weights()
    pad = 48
    shp = (H + 2 * pad, W + 2 * pad)
    mtf, mtf_info = system_mtf(shp, scale, cam)
    k_noise = (PAN_MODEL['noise_ref_sigma_dn'] ** 2 - PAN_MODEL['read_noise_dn'] ** 2) / (PAN_MODEL['noise_ref_dn'] - PAN_MODEL['dark_dn'])
    full = 2 ** PAN_MODEL['bits'] - 1
    yy, xx = np.mgrid[0:Hd, 0:Wd].astype(float)
    coords = [(yy + .5) * scale - .5 + pad, (xx + .5) * scale - .5 + pad]  # detector pixel centres on the render grid
    raws, per_frame = [], []
    for fp in src:
        f = int(fp.stem)
        lin = srgb_to_linear(np.asarray(Image.open(fp).convert('RGB'), np.float32) / 255.)
        if nir_source == 'semantic':
            ratio = lut[np.asarray(Image.open(sem / fp.name))]
        else:  # excess-green chromaticity vegetation mask (Woebbecke et al. 1995), smooth ramp
            exg = (2 * lin[..., 1] - lin[..., 0] - lin[..., 2]) / (lin.sum(-1) + 1e-6)
            ratio = NIR_RATIO['default'] + (NIR_RATIO['tree'] - NIR_RATIO['default']) * np.clip((exg - .05) / .15, 0, 1)
        nir = np.clip(ratio * lin[..., 0], 0, 1.)
        pan = bw['blue'] * lin[..., 2] + bw['green'] * lin[..., 1] + bw['red'] * lin[..., 0] + bw['nir'] * nir
        st = sat_frames[min(f, len(sat_frames) - 1)]
        z_p = st['proxy_range_m'] * math.sin(math.radians(st['sat_elevation_deg']))  # proxy camera height above the target
        tau = PAN_MODEL['rayleigh_tau_pan'] * math.exp(-z_p / PAN_MODEL['rayleigh_scale_height_m']) \
            + PAN_MODEL['aerosol_tau_pan'] * math.exp(-z_p / PAN_MODEL['aerosol_scale_height_m'])
        airmass = 1. / max(math.sin(math.radians(st['sat_elevation_deg'])), .1)
        T = math.exp(-tau * airmass)
        pan = pan * T + PAN_MODEL['path_radiance'] * (1 - T)
        b = np.fft.irfft2(np.fft.rfft2(np.pad(pan.astype(np.float64), pad, mode='reflect')) * mtf, s=shp)
        det = ndimage.map_coordinates(b, coords, order=3, mode='nearest')
        dn = PAN_MODEL['dark_dn'] + PAN_MODEL['gain_dn'] * np.clip(det, 0, None)
        dn = dn + np.random.default_rng([seed, f]).normal(0, 1, dn.shape) * np.sqrt(
            PAN_MODEL['read_noise_dn'] ** 2 + k_noise * np.maximum(dn - PAN_MODEL['dark_dn'], 0))
        dn = np.clip(np.round(dn), 0, full).astype(np.uint16)
        Image.fromarray(dn).save(out_raw / fp.name)
        raws.append((fp.name, dn))
        per_frame.append(dict(frame=f, residual_tau=round(tau, 5), airmass=round(airmass, 4), transmittance=round(T, 5)))
    disp = display_stretch(run, raws)
    return dict(camera_model='skysat_video_pan', frame_px=[Wd, Hd], render_px=[W, H], render_scale=scale, bit_depth=PAN_MODEL['bits'],
                raw_dir='images/pan_raw', display_dir='images/pan', nir_source=nir_source,
                band_weights={k: round(v, 4) for k, v in bw.items()}, nir_ratio_by_class=NIR_RATIO, model=PAN_MODEL, mtf=mtf_info,
                noise=dict(variance='read^2 + k (DN - dark)', k_dn=round(k_noise, 5), sigma_at_ref=PAN_MODEL['noise_ref_sigma_dn'], seed=seed),
                display=disp, display_stretch_dn=disp['stretch_dn'], frames=per_frame, sources=PAN_SOURCES,
                approximations=PAN_APPROXIMATIONS)


def display_curve(samples):
    """Clip-constant display tone curve from sampled 11-bit DN -> (uint8 LUT over every DN, record)."""
    m = PAN_MODEL
    a = np.sort(np.asarray(samples, float).ravel())
    lo, hi = np.percentile(a, m['stretch_percentiles'])
    v = np.clip((a - lo) / max(hi - lo, 1.), 0, 1)
    med = float(np.median(v))
    if m['display_gamma'] == 'auto':   # exponent p with median ** p = target (display gamma = 1 / p)
        p = math.log(m['display_median_target']) / math.log(min(max(med, 1e-3), .999))
        p = float(np.clip(p, 1 / m['display_gamma_range'][1], 1 / m['display_gamma_range'][0]))
    else:
        p = 1 / float(m['display_gamma'])
    grid = np.linspace(0, 1, 1025)
    cdf = np.searchsorted(v, grid, side='right') / max(len(v), 1)
    dn = np.arange(2 ** m['bits'], dtype=float)
    x = np.clip((dn - lo) / max(hi - lo, 1.), 0, 1)
    w = float(m['display_equalize'])
    y = (1 - w) * x ** p + w * np.interp(x, grid, cdf)
    lut = np.clip(np.round(y * 255), 0, 255).astype(np.uint8)
    return lut, dict(stretch_percentiles=m['stretch_percentiles'], stretch_dn=[round(float(lo), 1), round(float(hi), 1)],
                     median_after_stretch=round(med, 4), gamma=round(1 / p, 4), median_target=m['display_median_target'],
                     equalize_weight=w, sample_frames=m['display_sample_frames'],
                     rule='display = (1-w) clip((DN-lo)/(hi-lo))^(1/gamma) + w CDF_clip; lo/hi = clip percentiles; constant per clip')


def display_stretch(run, raws=None):
    """(Re)write images/pan (8-bit display video) from the 11-bit DN; images/pan_raw is only read."""
    from PIL import Image
    run = Path(run)
    if raws is None:
        raws = [(p.name, None) for p in sorted((run / 'images/pan_raw').glob('*.png'))]
    if not raws:
        raise SystemExit('no images/pan_raw in %s' % run)

    def dn_of(i):
        name, dn = raws[i]
        return dn if dn is not None else np.asarray(Image.open(run / 'images/pan_raw' / name))
    n = len(raws)
    k = max(1, min(n, PAN_MODEL['display_sample_frames']))
    idx = sorted({int(round(i * (n - 1) / max(k - 1, 1))) for i in range(k)})
    lut, rec = display_curve(np.concatenate([dn_of(i)[::3, ::3].ravel() for i in idx]))
    out = run / 'images/pan'
    out.mkdir(parents=True, exist_ok=True)
    full = 2 ** PAN_MODEL['bits'] - 1
    for i in range(n):
        Image.fromarray(lut[np.clip(dn_of(i), 0, full).astype(np.int64)], 'L').save(out / raws[i][0])
    rec['frames'] = n
    return rec


def redisplay(run):
    """display subcommand: new display video from pan_raw, satellite_video.json record, STANAG 4609 TS remux (the TS
    carries the display video; the KLV packets are unchanged), tracks_v1/index.json sizes / hashes / validation refreshed."""
    import hashlib
    run = Path(run)
    rec = display_stretch(run)
    sj = run / 'satellite_video.json'
    if sj.is_file():
        sat = load_json(sj)
        if sat.get('pan'):
            sat['pan']['display'] = rec
            sat['pan']['display_stretch_dn'] = rec['stretch_dn']
            sat['pan']['model'] = PAN_MODEL
            sj.write_text(json.dumps(sat, indent=1, default=float))
    tdir = run / 'tracks_v1'
    st0601 = tdir / 'klv/st0601.klv'
    if st0601.is_file():
        import misb_klv_v1 as klv
        from track_export_v1 import make_stanag4609_ts
        ie = load_json(run / 'manifest.json').get('image_export') or {}
        packets = [full for _, full, _ in klv.split_packets(st0601.read_bytes())]
        ts = make_stanag4609_ts(dict(run_dir=run, fps=float(ie.get('frame_rate_hz') or 30.)), packets, tdir / 'klv')
        idx = load_json(tdir / 'index.json') if (tdir / 'index.json').is_file() else None
        if ts and idx:
            for pr in idx.get('products', []):
                pp = tdir / pr['path']
                if pp.is_file():
                    pr['bytes'] = pp.stat().st_size
                    pr['sha256'] = hashlib.sha256(pp.read_bytes()).hexdigest()
            try:
                import track_validate_v1 as tv
                idx['validation'] = tv.validate_products(tdir, idx)
            except Exception as e:  # noqa: BLE001
                idx.setdefault('validation', {})['redisplay_error'] = str(e)
            (tdir / 'index.json').write_text(json.dumps(idx, indent=1, default=float))
        rec['stanag4609_ts'] = str(ts) if ts else None
    print(json.dumps(rec, indent=1))
    return rec


def post(plan_doc, run, seed=0):
    sat = {k: plan_doc[k] for k in ('platform', 'band', 'band_id', 'wavelengths', 'orbit', 'utc_start', 'target_lla', 'ifov_rad')}
    ie = load_json(run / 'manifest.json').get('image_export') or {}
    fps = float(ie.get('frame_rate_hz') or plan_doc['fps'])
    frames = []
    # one satellite state per output frame (frame k at k/fps; plan keys are at the same rate)
    keys = plan_doc['frames']
    n = int(ie.get('actual_frames') or round(plan_doc['duration_s'] * fps))
    man = load_json(run / 'manifest.json')
    utc0 = dt.datetime.strptime(man['environment_utc'][:19], '%Y-%m-%dT%H:%M:%S')
    if man['environment_utc'][19:20] == '.':
        utc0 += dt.timedelta(seconds=float('0' + man['environment_utc'][19:].rstrip('Z')))
    sat['utc_start'] = utc0.strftime('%Y-%m-%dT%H:%M:%S.%f') + 'Z'
    sat['utc_planned_start'] = plan_doc['utc_start']
    for k in range(n):
        t = k / fps
        j = min(len(keys) - 1, int(round(t * plan_doc['fps'])))
        fr = dict(keys[j], frame=k)
        fr.update(eci_fields(fr, utc0 + dt.timedelta(seconds=t)))  # the run's actual clock
        frames.append(fr)
    sat['frames'] = frames
    sat['core_coverage'] = run_core_coverage(plan_doc, man)
    if sat['core_coverage']:
        print('core coverage (every frame): min %.4f, frames fully inside %d / %d' % (
            sat['core_coverage']['min_fraction'], sat['core_coverage']['frames_fully_inside'], sat['core_coverage']['frames_checked']))
    sat['pan'] = to_pan(run, frames, seed)
    sat['bit_depth'] = sat['pan']['bit_depth']
    (run / 'satellite_video.json').write_text(json.dumps(sat, indent=1, default=float))
    from track_export_v1 import export_run
    s = export_run(run, pov='satellite', seed=seed)
    print(json.dumps({k: s[k] for k in ('clip', 'pov', 'counts', 'classes_exported', 'classes_filtered_out')}, indent=1))
    print('validation passed:', s['validation']['passed'])
    return s


def run_core_coverage(plan_doc, manifest=None):
    """Rendered footprint vs the scene's detailed core: every key of the clip camera path, every image grid point
    (no margin: a value < 1 means pixels outside the native terrain / imagery)."""
    cp = Path(plan_doc.get('camera_path') or '')
    scene_file = ROOT / 'data/scenes' / (plan_doc['scene'] + '.json')
    if not cp.is_file() or not scene_file.is_file():
        return None
    cov = footprint_core_coverage(load_json(cp), plan_doc, core_bounds(load_json(scene_file)), 0.0, every=1)
    cov['scene_file'] = scene_file.relative_to(ROOT).as_posix()
    return cov


def plan_from_run(run, camera_path=None):
    """The satellite plan of a rendered run: embedded in the clip camera path (dataset rig skysat_video writes it as
    camera_path.json 'satellite_plan'), looked up next to the run or in its parent (dataset clip directory)."""
    cands = [Path(camera_path)] if camera_path else [run / 'camera_path.json', run.parent / 'camera_path.json']
    for cp in cands:
        if cp.is_file():
            doc = load_json(cp)
            if doc.get('satellite_plan'):
                return doc['satellite_plan']
            if (cp.parent / 'satellite/satellite_plan.json').is_file():   # demo layout (tools/run_demo_v1.py)
                return load_json(cp.parent / 'satellite/satellite_plan.json')
    raise SystemExit('no satellite plan for %s: pass --plan, or --camera-path of a skysat_video / satellite_video_v1 clip' % run)


def render(a):
    p = load_json(Path(a.plan))
    out = Path(a.plan).parent
    report = out / 'export_report.json'
    args = [sys.executable, str(ROOT / 'tools/run_dataset_export.py'), '--scene', p['scene'], '--runtime',
            '--duration', '%g' % p['duration_s'], '--fps', '%d' % p['fps'], '--samples', str(a.samples),
            '--width', str(p['frame_px'][0]), '--height', str(p['frame_px'][1]), '--count', '1',
            '--utc', p['utc_start'][:19] + 'Z', '--weather', 'clear', '--time-of-day', 'keep', '--weather-exposure',
            '--focal-length', '%.4f' % p['render_focal_mm_36'], '--focus-distance', '%.1f' % p['proxy']['range_mid_m'],
            '--camera-path', str(Path(p['camera_path'])), '--stable-render-sampling', '--static-water',
            '--ground-paint', 'Varied', '--cloud-model', 'v3', '--cloud-quality', 'balanced', '--cloud-preset', 'clear',
            '--timeout', '3600', '--report', str(report)]
    if a.labels:
        args.append('--labels')
    print(' '.join(args))
    r = subprocess.run(args)
    rep = load_json(report)
    if r.returncode or not rep.get('runs'):
        raise SystemExit('render failed: see %s' % report)
    run = Path(rep['runs'][0])
    print('run', run)
    post(p, run, a.seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    a1 = sp.add_parser('plan')
    a1.add_argument('--scene', required=True)
    a1.add_argument('--out', required=True)
    a1.add_argument('--utc', default='2026-06-21T17:30:00Z', help='UTC at mid-clip')
    a1.add_argument('--target', nargs=2, type=float, metavar=('EAST', 'NORTH'))
    a1.add_argument('--target-up', type=float, default=0.0)
    a1.add_argument('--off-nadir', type=float, default=15.0)
    a1.add_argument('--look-azimuth', type=float, default=100.0, help='azimuth satellite -> target, deg')
    a1.add_argument('--pass-dir', choices=['ascending', 'descending'], default='descending')
    a1.add_argument('--duration', type=float, help='seconds (SkySat video: 30-120 s; default 30)')
    a1.add_argument('--fps', type=float)
    a1.add_argument('--proxy-focal-mm', type=float, default=200.0, help='proxy render focal (36 mm sensor), <= 200')
    a1.add_argument('--core-fit', choices=['auto', 'report', 'off'], default='auto',
                    help='keep the whole footprint over the scene detailed core (auto: move target / change geometry; report: measure only)')
    a1.add_argument('--core-margin', type=float, default=CORE_MARGIN_M, help='metres the footprint stays inside the core edge')
    a2 = sp.add_parser('render')
    a2.add_argument('--plan', required=True)
    a2.add_argument('--samples', type=int, default=1)
    a2.add_argument('--labels', action='store_true')
    a2.add_argument('--seed', type=int, default=0)
    a3 = sp.add_parser('post')
    a3.add_argument('--plan', help='satellite_plan.json (default: from the clip camera path, see plan_from_run)')
    a3.add_argument('--camera-path')
    a3.add_argument('--run', required=True)
    a3.add_argument('--seed', type=int, default=0)
    a4 = sp.add_parser('display', help='re-stretch the display video images/pan from images/pan_raw; remux the STANAG 4609 TS')
    a4.add_argument('--run', required=True)
    a = ap.parse_args()
    if a.cmd == 'display':
        redisplay(a.run)
    elif a.cmd == 'plan':
        plan(a)
    elif a.cmd == 'render':
        render(a)
    else:
        run = Path(a.run)
        post(load_json(Path(a.plan)) if a.plan else plan_from_run(run, a.camera_path), run, a.seed)


if __name__ == '__main__':
    main()
