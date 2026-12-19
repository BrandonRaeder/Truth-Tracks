"""TruthTracks track products v1: STANAG 4676, MISB ST 0601/0903 KLV (+ STANAG 4609 MPEG-TS), CoT, GeoJSON/CSV,
MOTChallenge, KITTI tracking and COCO-video exports for any recorded run (dataset clip or single demo run).

    .venv/Scripts/python.exe tools/track_export_v1.py <run_dir> [--formats stanag4676,klv,cot,geojson,csv,mot,kitti,coco]
        [--pov ground|drone|aerial|satellite] [--sensor | --no-sensor] [--out DIR] [--seed N]

Library use (dataset runner): ``from track_export_v1 import export_run; summary = export_run(run_dir, formats=...)``.
Everything is a pure function of the run directory, the profile file data/tracks/track_profiles_v1.json and the
seed; products are written to <run>/tracks_v1/ (``index.json`` lists the track products first).

Ground truth comes from the simulator state (tracks.csv lane/fleet targets, crowd_tracks.csv agents,
ground_vehicle_poses.csv headings) and the label pass (labels/boxes, frames.json, depth) for image-space products.
The optional sensor variant (tools/track_sensor_sim_v1.py) is SIMULATED tracker output and labelled as such.
See docs/TRACK_OUTPUTS_V1.md for conventions (UTC = manifest environment_utc + simulation seconds; ENU -> WGS84 by the
inverse of the scene's own local projection; heights: orthometric EGM2008 from the scene origin + EGM2008 undulation).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import uuid as uuidlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import misb_klv_v1 as klv  # noqa: E402
import stanag4676_v1 as s4676  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / 'data/tracks/track_profiles_v1.json'
GEOID_CACHE = ROOT / 'data/tracks/geoid_egm2008_points_v1.json'
FORMAT_VERSION = 'truthtracks_track_products_v1'
ALL_FORMATS = ['stanag4676', 'klv', 'cot', 'geojson', 'csv', 'mot', 'kitti', 'coco']
A_WGS, E2_WGS = 6378137.0, 6.69437999014e-3
NS_UUID = uuidlib.UUID('5b1f0c0e-7d6a-4c55-9a39-1c1b5e7a7d31')


# ------------------------------------------------------------------------------------------------ geodesy
class Geo:
    """Scene local ENU (metres) <-> WGS84. Exact inverse of the projection the scenes are built with
    (tools/prepare_scene.py local_point: east = dlon * N cos(lat0), north = dlat * M at the origin latitude)."""

    def __init__(self, origin):
        self.lat0, self.lon0 = float(origin['latitude']), float(origin['longitude'])
        self.alt0 = float(origin.get('altitude_m') or 0.0)
        self.vertical_datum = origin.get('vertical_datum', 'unknown')
        phi = math.radians(self.lat0)
        den = 1 - E2_WGS * math.sin(phi) ** 2
        self.M = A_WGS * (1 - E2_WGS) / den ** 1.5
        self.N = A_WGS / math.sqrt(den)
        self.cos0 = math.cos(phi)
        self.undulation, self.undulation_source = geoid_undulation(self.lat0, self.lon0)

    def to_lla(self, e, n, u):
        """-> (lat deg, lon deg, h_msl m, h_ellipsoid m). Arrays or scalars."""
        lat = self.lat0 + np.degrees(np.asarray(n) / self.M)
        lon = self.lon0 + np.degrees(np.asarray(e) / (self.N * self.cos0))
        msl = self.alt0 + np.asarray(u)
        return lat, lon, msl, msl + (self.undulation or 0.0)

    def from_lla(self, lat, lon, msl):
        return (np.radians(np.asarray(lon) - self.lon0) * self.N * self.cos0,
                np.radians(np.asarray(lat) - self.lat0) * self.M, np.asarray(msl) - self.alt0)


def geodetic_to_ecef(lat, lon, h):
    la, lo = np.radians(lat), np.radians(lon)
    n = A_WGS / np.sqrt(1 - E2_WGS * np.sin(la) ** 2)
    return np.array([(n + h) * np.cos(la) * np.cos(lo), (n + h) * np.cos(la) * np.sin(lo), (n * (1 - E2_WGS) + h) * np.sin(la)])


def ecef_to_geodetic(x, y, z):
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - E2_WGS))
    for _ in range(8):
        n = A_WGS / math.sqrt(1 - E2_WGS * math.sin(lat) ** 2)
        h = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1 - E2_WGS * n / (n + h)))
    n = A_WGS / math.sqrt(1 - E2_WGS * math.sin(lat) ** 2)
    return math.degrees(lat), math.degrees(lon), p / math.cos(lat) - n


def enu_basis(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    e = np.array([-math.sin(lo), math.cos(lo), 0.0])
    n = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
    u = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    return e, n, u


def geoid_undulation(lat, lon):
    """EGM2008 geoid undulation (m) at a point: cached, else bilinear from the public-domain NGA EGM2008 2.5' grid
    (PROJ CDN, the source the project already uses in tools/geoid_alignment.py). None when unavailable."""
    key = '%.4f,%.4f' % (lat, lon)
    cache = {}
    try:
        cache = json.loads(GEOID_CACHE.read_text())
    except (OSError, ValueError):
        pass
    if key in cache:
        return cache[key], 'EGM2008 2.5 arc-minute grid (us_nga_egm08_25, NGA, public domain), bilinear; cached'
    if os.environ.get('TT_TRACKS_OFFLINE'):
        return None, 'unavailable (offline); ellipsoidal heights equal orthometric heights'
    try:
        import rasterio
        os.environ.setdefault('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
        with rasterio.open('/vsicurl/https://cdn.proj.org/us_nga_egm08_25.tif') as src:
            col, row = ~src.transform * (lon, lat)
            c0, r0 = int(math.floor(col - 0.5)), int(math.floor(row - 0.5))
            win = rasterio.windows.Window(c0, r0, 2, 2)
            a = src.read(1, window=win).astype(float)
            fx, fy = col - 0.5 - c0, row - 0.5 - r0
            val = (a[0, 0] * (1 - fx) * (1 - fy) + a[0, 1] * fx * (1 - fy) + a[1, 0] * (1 - fx) * fy + a[1, 1] * fx * fy)
        cache[key] = round(float(val), 3)
        GEOID_CACHE.parent.mkdir(parents=True, exist_ok=True)
        GEOID_CACHE.write_text(json.dumps(cache, indent=1, sort_keys=True))
        return cache[key], 'EGM2008 2.5 arc-minute grid (us_nga_egm08_25, NGA, public domain), bilinear'
    except Exception as error:  # recorded, never fatal
        return None, 'unavailable (%s); ellipsoidal heights equal orthometric heights' % type(error).__name__


# ------------------------------------------------------------------------------------------------ helpers
def load_json(path):
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def read_csv(path):
    import pandas as pd
    return pd.read_csv(path)


def iso(t: dt.datetime, digits=3):
    s = t.strftime('%Y-%m-%dT%H:%M:%S')
    frac = ('%.6f' % (t.microsecond / 1e6))[1:1 + digits + 1] if digits else ''
    return s + frac + 'Z'


def utc_us(t: dt.datetime):
    return int(round((t - dt.datetime(1970, 1, 1)).total_seconds() * 1e6))


def wrap360(a):
    return a % 360.0


def interp_track(times, values, t):
    """Linear interpolation along axis 0 (values: [n, k]); None outside the sampled interval."""
    if t < times[0] - 1e-6 or t > times[-1] + 1e-6:
        return None
    i = int(np.searchsorted(times, t))
    if i <= 0:
        return values[0]
    if i >= len(times):
        return values[-1]
    t0, t1 = times[i - 1], times[i]
    w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
    return values[i - 1] * (1 - w) + values[i] * w


class Track:
    __slots__ = ('target_id', 'cls', 'source', 'times', 'states', 'attrs', 'int_id', 'uuid', 'yaw')

    def __init__(self, target_id, cls, source, times, states, attrs=None, yaw=None):
        self.target_id, self.cls, self.source = target_id, cls, source
        self.times, self.states, self.attrs, self.yaw = times, states, attrs or {}, yaw
        self.int_id, self.uuid = None, None

    def at(self, t):
        """state [e, n, u, ve, vn, vu] at simulation time t (None when the target is not active)."""
        return interp_track(self.times, self.states, t)

    def heading_at(self, t, state):
        sp = math.hypot(state[3], state[4])
        if sp > 0.3 or self.yaw is None:
            return math.degrees(math.atan2(state[3], state[4])) % 360.0 if sp > 1e-3 else None
        y = interp_track(self.times, self.yaw, t)
        return None if y is None else math.degrees(math.atan2(y[0], y[1])) % 360.0


# ------------------------------------------------------------------------------------------------ loading
def pov_for(rig, override=None):
    prof = load_json(PROFILES)
    if override:
        return override, prof['povs'][override]
    for name, p in prof['povs'].items():
        if rig in p.get('rigs', []):
            return name, p
    return 'ground', prof['povs']['ground']


def load_run(run_dir: Path, pov_override=None):
    run_dir = Path(run_dir)
    man = load_json(run_dir / 'manifest.json')
    meta = {}
    for cand in (run_dir.parent / 'meta.json', run_dir / 'meta.json'):
        if cand.exists():
            meta = load_json(cand)
            break
    profile = load_json(PROFILES)
    rig = meta.get('rig') or (run_dir / 'satellite_video.json').exists() and 'satellite_video' or ''
    pov_name, pov = pov_for(rig, pov_override)
    origin = man.get('origin') or {'latitude': man['latitude'], 'longitude': man['longitude'], 'altitude_m': 0.0}
    geo = Geo(origin)
    utc_text = man.get('environment_utc') or ''
    if not utc_text[:4].isdigit():
        utc_text = (meta.get('conditions') or {}).get('utc') or '2000-01-01T00:00:00Z'
    utc0 = dt.datetime.strptime(utc_text[:19], '%Y-%m-%dT%H:%M:%S')
    if len(utc_text) > 20 and utc_text[19] == '.':
        utc0 += dt.timedelta(seconds=float('0' + utc_text[19:].rstrip('Z')))
    allowed = set(pov['families'])
    classes = profile['classes']
    fam = lambda c: (classes.get(c) or profile['fallback_class'])['family']
    tracks, skipped = {}, {}
    tpath = run_dir / 'tracks.csv'
    if tpath.exists() and tpath.stat().st_size > 200:
        df = read_csv(tpath)
        yaw = {}
        gp = run_dir / 'ground_vehicle_poses.csv'
        if gp.exists():
            g = read_csv(gp)
            # body +X forward: forward = R(q) * x
            qx, qy, qz, qw = (g[c].to_numpy() for c in ('qx', 'qy', 'qz', 'qw'))
            fe = 1 - 2 * (qy * qy + qz * qz)
            fn = 2 * (qx * qy + qz * qw)
            g = g.assign(fe=fe, fn=fn)
            for tid, sub in g.groupby('target_id'):
                yaw[tid] = (sub['time_s'].to_numpy(float), sub[['fe', 'fn']].to_numpy(float))
        for tid, sub in df.groupby('target_id'):
            cls = str(sub['class'].iloc[0])
            if fam(cls) not in allowed:
                skipped[cls] = skipped.get(cls, 0) + 1
                continue
            sub = sub.sort_values('time_s')
            times = sub['time_s'].to_numpy(float)
            st = sub[['east_m', 'north_m', 'up_m', 'velocity_east_mps', 'velocity_north_mps', 'velocity_up_mps']].to_numpy(float)
            yw = None
            if tid in yaw and len(yaw[tid][0]) == len(times):
                yw = yaw[tid][1]
            tracks[tid] = Track(tid, cls, 'lane_traffic' if tid.startswith('vehicle_') else 'fleet', times, st,
                                {'observed_sigma_m': man.get('position_noise_sigma_m')}, yw)
    cpath = run_dir / 'crowd_tracks.csv'
    if cpath.exists() and cpath.stat().st_size > 200:
        df = read_csv(cpath)
        for tid, sub in df.groupby('target_id'):
            cyc = int(sub['cyclist'].iloc[0]) if 'cyclist' in sub else 0
            cls = 'cyclist' if cyc else 'person'
            if fam(cls) not in allowed:
                skipped[cls] = skipped.get(cls, 0) + 1
                continue
            sub = sub.sort_values('time_s')
            times = sub['time_s'].to_numpy(float)
            e, n, u = (sub[c].to_numpy(float) for c in ('east_m', 'north_m', 'up_m'))
            vu = np.gradient(u, times) if len(times) > 1 else np.zeros_like(u)
            st = np.stack([e, n, u, sub['velocity_east_mps'].to_numpy(float), sub['velocity_north_mps'].to_numpy(float), vu], 1)
            h = sub['heading_rad'].to_numpy(float)  # crowd heading: radians from +east, counter-clockwise
            yw = np.stack([np.cos(h), np.sin(h)], 1)
            attrs = {k: str(sub[k].iloc[0]) for k in ('sex', 'age_class', 'stature_m', 'group') if k in sub}
            tracks[tid] = Track(tid, cls, 'crowd', times, st, attrs, yw)
    wpath = run_dir / 'wildlife_tracks.csv'   # wildlife v1/v2 (animals + birds; leashed dogs follow crowd owners)
    if wpath.exists() and wpath.stat().st_size > 200:
        tracks.update(load_wildlife(run_dir, wpath, classes, allowed, fam, skipped))
    if os.environ.get('TT_EXPORT_STATIONARY') == '1':   # industrial v1 parked lot vehicles as stationary tracks (opt-in)
        import industrial_labels_v1
        for tid, cls, times, st, yw, attrs in industrial_labels_v1.stationary_tracks(run_dir, man.get('duration_s')):
            if fam(cls) in allowed:
                tracks[tid] = Track(tid, cls, 'stationary_parked', times, st, attrs, yw)
        import removed_objects_labels_v1   # imagery de-ghosting re-populated static objects
        for tid, cls, times, st, yw, attrs in removed_objects_labels_v1.stationary_tracks(run_dir, man.get('duration_s')):
            if fam(cls) in allowed:
                tracks[tid] = Track(tid, cls, 'stationary_static', times, st, attrs, yw)
    # deterministic integer ids and UUIDs: sorted by target id
    clip = meta.get('clip_id') or run_dir.name
    for i, tid in enumerate(sorted(tracks)):
        tracks[tid].int_id = i + 1
        tracks[tid].uuid = str(uuidlib.uuid5(NS_UUID, 'truthtracks:%s:%s' % (clip, tid)))
    ie = man.get('image_export') or {}
    frames = load_frames(run_dir, man)
    return dict(run_dir=run_dir, manifest=man, meta=meta, profile=profile, pov_name=pov_name, pov=pov, geo=geo,
                utc0=utc0, tracks=tracks, skipped_classes=skipped, frames=frames, clip=clip, rig=rig,
                width=int(ie.get('width') or 0), height=int(ie.get('height') or 0),
                fps=float(ie.get('frame_rate_hz') or 0), exposure_s=float(ie.get('exposure_s') or 0),
                labels=(run_dir / 'labels/boxes').exists(), satellite=load_satellite(run_dir))


def load_wildlife(run_dir, wpath, classes, allowed, fam, skipped):
    """wildlife_tracks.csv -> Tracks. Profile class 'bird' for birds (STANAG trackEnvironment AIR), 'animal' for every other
    animal; the simulator class / species / variant / group ride along as attributes. Body dimensions per track = the asset
    manifest dims of the species' model x the instance scale (projected boxes for runs without a label pass)."""
    df = read_csv(wpath)
    model_of, dims_of = {}, {}
    wj = run_dir / 'wildlife.json'
    if wj.exists():
        model_of = {k: v.get('model') for k, v in (load_json(wj).get('species') or {}).items()}
    am = ROOT / 'data/assets/wildlife_v1/wildlife_assets_v1.json'
    if am.exists():
        dims_of = {k: v.get('dims_m') or {} for k, v in (load_json(am).get('models') or {}).items()}
    out = {}
    for tid, sub in df.groupby('target_id'):
        sim_cls = str(sub['class'].iloc[0])
        cls = sim_cls if sim_cls in classes else ('bird' if sim_cls == 'bird' else 'animal')
        if cls not in classes:
            cls = 'animal'
        if fam(cls) not in allowed:
            skipped[cls] = skipped.get(cls, 0) + 1
            continue
        sub = sub.sort_values('time_s')
        times = sub['time_s'].to_numpy(float)
        cols = ['east_m', 'north_m', 'up_m', 'velocity_east_mps', 'velocity_north_mps']
        st = sub[cols].to_numpy(float)
        vu = sub['velocity_up_mps'].to_numpy(float) if 'velocity_up_mps' in sub else np.zeros(len(times))
        st = np.column_stack([st, vu])
        h = sub['heading_rad'].to_numpy(float)
        yw = np.stack([np.cos(h), np.sin(h)], 1)
        species = str(sub['species'].iloc[0])
        attrs = {'class': sim_cls, 'species': species, 'variant': str(sub['variant'].iloc[0]) if 'variant' in sub else '',
                 'group': str(sub['group_key'].iloc[0]) if 'group_key' in sub else '',
                 'airborne_fraction': round(float(sub['airborne'].mean()), 3) if 'airborne' in sub else 0.0}
        d = dims_of.get(model_of.get(species) or '', {})
        if d.get('length'):
            sc = float(sub['scale'].iloc[0]) if 'scale' in sub else 1.0
            span = d.get('wingspan') or d.get('width', d['length'] * .3)
            attrs['dims_m'] = [round(d['length'] * sc, 3), round(max(d.get('width', 0), span if cls == 'bird' else 0) * sc, 3), round(d.get('height', d['length']) * sc, 3)]
        out[tid] = Track(tid, cls, 'wildlife', times, st, attrs, yw)
    return out


def load_satellite(run_dir):
    p = Path(run_dir) / 'satellite_video.json'
    return load_json(p) if p.exists() else None


def load_frames(run_dir, man):
    """Per output frame: index, time (label / mid-exposure), intrinsics, world->camera (ENU -> right/down/forward)."""
    out = []
    ls = run_dir / 'labels/label_samples.csv'
    if ls.exists():
        df = read_csv(ls)
        for _, r in df.iterrows():
            out.append(_frame_row(r, int(r['frame']), float(r['time_s'])))
        return out
    isp = run_dir / 'image_samples.csv'
    if not isp.exists():
        return out
    df = read_csv(isp)
    exp = float((man.get('image_export') or {}).get('exposure_s') or 0)
    for f, sub in df.groupby('frame'):
        # temporal samples are spread over the shutter; take the one nearest mid-exposure
        t_mid = float(sub['time_s'].min()) + exp / 2
        r = sub.iloc[int(np.argmin(np.abs(sub['time_s'].to_numpy() - t_mid)))]
        out.append(_frame_row(r, int(f), float(r['time_s'])))
    return out


def _frame_row(r, frame, t):
    w2c = np.array([[r['world_to_camera_%d%d' % (i, j)] for j in range(4)] for i in range(3)], float)
    return {'frame': frame, 'time_s': t, 'fx': float(r['fx']), 'fy': float(r['fy']), 'cx': float(r['cx']), 'cy': float(r['cy']),
            'R': w2c[:, :3], 't': w2c[:, 3], 'cam': np.array([r['camera_east_m'], r['camera_north_m'], r['camera_up_m']], float)}


def load_boxes(run):
    """{frame: {track_id: box dict}} for instances that belong to exported tracks (+ visibility estimate)."""
    out = {}
    if not run['labels']:
        return out
    fills = {}
    raw = {}
    for path in sorted(glob.glob(str(run['run_dir'] / 'labels/boxes/*.json'))):
        b = load_json(path)
        rows = {}
        for inst in b['instances']:
            tid = inst.get('track_id')
            if not tid or tid not in run['tracks'] or inst.get('amodal_box') is None:
                continue
            x0, y0, x1, y1 = inst['amodal_box']
            area = max(1e-6, (x1 - x0) * (y1 - y0))
            fill = inst['pixels'] / area
            if inst.get('truncation', 0) < 0.01 and inst['pixels'] >= 40:
                fills.setdefault(run['tracks'][tid].cls, []).append(fill)
            rows[tid] = dict(inst, fill=fill)
        raw[int(b['frame'])] = rows
    ref = {c: max(0.15, float(np.percentile(v, 85))) for c, v in fills.items() if len(v) >= 5}
    default_ref = {'person': 0.45, 'cyclist': 0.45}
    for f, rows in raw.items():
        for tid, inst in rows.items():
            c = run['tracks'][tid].cls
            inst['visibility'] = float(min(1.0, inst['fill'] / ref.get(c, default_ref.get(c, 0.7))))
        out[f] = rows
    run['fill_reference'] = ref
    return out


def projected_boxes(run):
    """Image boxes for runs without a label pass: every exported target's oriented 3D box (catalog length/width for
    lane vehicles, class dimensions otherwise, heading from the pose) projected with the frame camera. No occlusion
    test (visibility = in-frame fraction of the projected box); flagged box_source='projected_3d_no_occlusion'."""
    out = {}
    W, H = run['width'], run['height']
    dims_by_id = {v['id']: (v.get('length_m'), v.get('width_m')) for v in
                  ((run['manifest'].get('lane_traffic') or {}).get('vehicles') or []) if isinstance(v, dict)}
    for f in run['frames']:
        rows = {}
        for tid, tr in run['tracks'].items():
            s = tr.at(f['time_s'])
            if s is None:
                continue
            L, Wd, Ht = tr.attrs.get('dims_m') or class_info(run, tr.cls)['dims_m']
            dl, dw = dims_by_id.get(tid, (None, None))
            L, Wd = dl or L, dw or Wd
            hd = tr.heading_at(f['time_s'], s)
            a = math.radians(hd if hd is not None else 0.0)
            fwd = np.array([math.sin(a), math.cos(a), 0.0])
            left = np.array([-fwd[1], fwd[0], 0.0])
            c = np.array([s[0], s[1], s[2] + Ht / 2])
            pts = []
            for i in (-1, 1):
                for j in (-1, 1):
                    for k in (-1, 1):
                        q = project(f, c + fwd * L / 2 * i + left * Wd / 2 * j + np.array([0, 0, Ht / 2 * k]))
                        if q is None:
                            break
                        pts.append(q)
            if len(pts) < 8:
                continue
            pts = np.array(pts)
            x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
            if x1 < 0 or y1 < 0 or x0 > W - 1 or y0 > H - 1:
                continue
            full = max(1e-6, (x1 - x0) * (y1 - y0))
            cx0, cy0, cx1, cy1 = clip_box([x0, y0, x1, y1], W, H)
            inside = max(0.0, (cx1 - cx0) * (cy1 - cy0)) / full
            rows[tid] = {'amodal_box': [float(x0), float(y0), float(x1), float(y1)], 'modal_box': None,
                         'pixels': int(round(max(1.0, (cx1 - cx0) * (cy1 - cy0)))), 'truncation': round(1 - inside, 3),
                         'visibility': round(inside, 3), 'fill': 1.0,
                         'box3d_enu': {'center': c.tolist(), 'axes': [fwd.tolist(), left.tolist(), [0, 0, 1]],
                                       'half': [L / 2, Wd / 2, Ht / 2]}}
        out[f['frame']] = rows
    return out


def clip_box(box, w, h):
    x0, y0, x1, y1 = box
    return [max(0.0, min(w - 1.0, x0)), max(0.0, min(h - 1.0, y0)), max(0.0, min(w - 1.0, x1)), max(0.0, min(h - 1.0, y1))]


def project(frame, p):
    c = frame['R'] @ p + frame['t']
    if c[2] <= 0.1:
        return None
    return np.array([frame['fx'] * c[0] / c[2] + frame['cx'], frame['fy'] * c[1] / c[2] + frame['cy'], c[2]])


def pixel_ray(frame, u, v):
    d_cam = np.array([(u - frame['cx']) / frame['fx'], (v - frame['cy']) / frame['fy'], 1.0])
    return frame['R'].T @ d_cam  # world direction for unit view depth


def ground_point(run, frame, u, v, plane_up=None):
    """ENU point seen at pixel (u, v): label depth when available, else intersection with a horizontal plane."""
    npz = run['run_dir'] / ('labels/frames/%06d.npz' % frame['frame'])
    d = pixel_ray(frame, u, v)
    depth = None
    if npz.exists():
        try:
            if 'depth_cache' not in frame:
                with np.load(npz) as z:
                    frame['depth_cache'] = z['depth_m']
            dm = frame['depth_cache']
            iu, iv = int(round(min(dm.shape[1] - 1, max(0, u)))), int(round(min(dm.shape[0] - 1, max(0, v))))
            val = float(dm[iv, iu])
            depth = val if math.isfinite(val) and val > 0 else None
        except Exception:
            depth = None
    if depth is not None:
        return frame['cam'] + d * depth, 'depth'
    up = plane_up if plane_up is not None else 0.0
    if d[2] >= -1e-6:
        return None, 'sky'
    s = (up - frame['cam'][2]) / d[2]
    return frame['cam'] + d * s, 'plane'


def camera_angles(frame):
    """Camera yaw (deg from north, clockwise), pitch (deg, + up), roll (deg, + right side down)."""
    r, d, f = frame['R'][0], frame['R'][1], frame['R'][2]
    yaw = math.degrees(math.atan2(f[0], f[1])) % 360.0
    pitch = math.degrees(math.asin(max(-1, min(1, f[2]))))
    roll = math.degrees(math.atan2(-r[2], -d[2]))
    return yaw, pitch, roll


# ------------------------------------------------------------------------------------------------ products
def frame_times(run):
    return [(f['frame'], f['time_s']) for f in run['frames']]


def class_info(run, cls):
    return run['profile']['classes'].get(cls) or run['profile']['fallback_class']


def report_times(run, max_hz):
    """STANAG / CoT / CSV report instants: the video frame (label) times, decimated to <= max_hz; tracks.csv
    sample times when the run has no images."""
    ft = [t for _, t in frame_times(run)]
    if not ft:
        allt = sorted({float(t) for tr in run['tracks'].values() for t in tr.times})
        ft = allt
    if len(ft) < 2:
        return ft
    step = max(1, int(round((1.0 / max_hz) / max(1e-6, ft[1] - ft[0]))))
    return ft[::step]


def gt_rows(run, times, in_view=None):
    """Per (track, time) WGS84 rows for every active ground-truth target."""
    geo, rows = run['geo'], []
    for tid in sorted(run['tracks']):
        tr = run['tracks'][tid]
        for t in times:
            s = tr.at(t)
            if s is None:
                continue
            lat, lon, msl, hae = geo.to_lla(s[0], s[1], s[2])
            speed = math.hypot(s[3], s[4])
            rows.append(dict(track=tr, t=t, lat=float(lat), lon=float(lon), msl=float(msl), hae=float(hae), e=s[0], n=s[1],
                             u=s[2], ve=s[3], vn=s[4], vu=s[5], speed=speed, course=tr.heading_at(t, s),
                             in_view=(in_view or {}).get((tid, round(t, 6)))))
    return rows


def visible_index(run, boxes):
    out = {}
    tmap = {f: t for f, t in frame_times(run)}
    for f, rows in boxes.items():
        for tid, inst in rows.items():
            out[(tid, round(tmap.get(f, -1), 6))] = round(inst['visibility'], 3)
    return out


def utc_at(run, t):
    return run['utc0'] + dt.timedelta(seconds=float(t))


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def export_csv_geojson(run, rows, out, tag, formats, extra_cols=None):
    files = {}
    if 'csv' in formats:
        p = out / ('tracks_%s_wgs84.csv' % tag)
        hdr = ['utc', 'time_s', 'track_number', 'target_id', 'uuid', 'class', 'latitude_deg', 'longitude_deg', 'height_msl_m',
               'height_hae_m', 'east_m', 'north_m', 'up_m', 'speed_mps', 'course_deg', 'velocity_east_mps',
               'velocity_north_mps', 'velocity_up_mps', 'visibility'] + list((extra_cols or {}).keys())
        recs = []
        for r in rows:
            tr = r['track']
            recs.append([iso(utc_at(run, r['t']), 6), '%.6f' % r['t'], r.get('number', tr.int_id), tr.target_id, r.get('uuid', tr.uuid),
                         tr.cls, '%.9f' % r['lat'], '%.9f' % r['lon'], '%.3f' % r['msl'], '%.3f' % r['hae'], '%.3f' % r['e'],
                         '%.3f' % r['n'], '%.3f' % r['u'], '%.3f' % r['speed'],
                         '' if r['course'] is None else '%.2f' % r['course'], '%.3f' % r['ve'], '%.3f' % r['vn'], '%.3f' % r['vu'],
                         '' if r.get('in_view') is None else r['in_view']] + [r.get(k, '') for k in (extra_cols or {})])
        write_csv(p, hdr, recs)
        files['csv'] = p
    if 'geojson' in formats:
        p = out / ('tracks_%s.geojson' % tag)
        by = {}
        for r in rows:
            by.setdefault((r.get('number', r['track'].int_id)), []).append(r)
        feats = []
        for num, rs in sorted(by.items()):
            tr = rs[0]['track']
            coords = [[round(r['lon'], 9), round(r['lat'], 9), round(r['hae'], 3)] for r in rs]
            geom = {'type': 'LineString', 'coordinates': coords} if len(coords) > 1 else {'type': 'Point', 'coordinates': coords[0]}
            feats.append({'type': 'Feature', 'id': num, 'geometry': geom, 'properties': {
                'track_number': num, 'target_id': tr.target_id, 'uuid': rs[0].get('uuid', tr.uuid), 'class': tr.cls,
                'family': class_info(run, tr.cls)['family'], 'source': tag,
                'times_utc': [iso(utc_at(run, r['t']), 3) for r in rs], 'speed_mps': [round(r['speed'], 3) for r in rs],
                'course_deg': [None if r['course'] is None else round(r['course'], 2) for r in rs],
                'height_msl_m': [round(r['msl'], 3) for r in rs], **{k: v for k, v in tr.attrs.items() if v is not None}}})
        doc = {'type': 'FeatureCollection', 'name': 'truthtracks_%s_tracks' % tag, 'features': feats,
               'truthtracks': {'format': FORMAT_VERSION, 'variant': tag, 'clip': run['clip'],
                               'coordinates': 'RFC 7946 WGS84 lon/lat; third value = height above the WGS84 ellipsoid (m)'}}
        p.write_text(json.dumps(doc, separators=(',', ':')))
        files['geojson'] = p
    return files


def export_cot(run, rows, path, tag, stale_s=5.0):
    """Cursor-on-Target 2.0 events, one per line (event stream file)."""
    n = 0
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        for r in rows:
            tr = r['track']
            info = class_info(run, tr.cls)
            t = utc_at(run, r['t'])
            uid = 'TT-%s-%s' % ('GT' if tag == 'gt' else 'SIM', r.get('uuid', tr.uuid))
            ce = r.get('ce', 0.05)
            le = r.get('le', 0.05)
            course = '' if r['course'] is None else ' course="%.2f"' % r['course']
            fh.write('<event version="2.0" uid="%s" type="%s" how="%s" time="%s" start="%s" stale="%s">'
                     '<point lat="%.9f" lon="%.9f" hae="%.3f" ce="%.2f" le="%.2f"/><detail>'
                     '<track speed="%.3f"%s/><contact callsign="%s-%s"/>'
                     '<truthtracks variant="%s" class="%s" target_id="%s" track_number="%s" msl="%.3f"/>'
                     '<remarks>%s</remarks></detail></event>\n' % (
                         uid, info['cot'], 'm-f' if tag == 'gt' else 'm-p' if r.get('type') == 'AUTOMATIC_PREDICTED' else 'm-f',
                         iso(t), iso(t), iso(t + dt.timedelta(seconds=stale_s)), r['lat'], r['lon'], r['hae'], ce, le,
                         r['speed'], course, tr.cls.upper(), r.get('number', tr.int_id),
                         'ground_truth' if tag == 'gt' else 'simulated_sensor', tr.cls, tr.target_id if tag == 'gt' else '',
                         r.get('number', tr.int_id), r['msl'],
                         'TruthTracks synthetic %s track' % ('ground-truth' if tag == 'gt' else 'SIMULATED sensor')))
            n += 1
    return n


def stanag_tracks(run, rows, tag, sensor_meta=None):
    """Group rows into STANAG TrackEvents (generator, streaming)."""
    by = {}
    for r in rows:
        by.setdefault(r.get('number', r['track'].int_id), []).append(r)
    end_t = max([t for _, t in frame_times(run)] or [0])
    for num, rs in sorted(by.items()):
        tr = rs[0]['track']
        info = class_info(run, tr.cls)
        tuuid = rs[0].get('uuid', tr.uuid)
        pts = []
        for k, r in enumerate(rs):
            sig = r.get('sigma', 0.05)
            sv = r.get('sigma_v', 0.05)
            cov = {'covPosxPosx': sig ** 2, 'covPosyPosy': sig ** 2, 'covPoszPosz': r.get('sigma_z', sig) ** 2,
                   'covVelxVelx': sv ** 2, 'covVelyVely': sv ** 2, 'covVelzVelz': sv ** 2}
            if r.get('cov_xv') is not None:
                cov.update({'covPosxVelx': r['cov_xv'], 'covPosyVely': r['cov_xv']})
            pts.append({'uuid': str(uuidlib.uuid5(uuidlib.UUID(tuuid), 'p%.6f' % r['t'])), 'time': iso(utc_at(run, r['t'])),
                        'source': 'TRUTHTRACKS-%s' % ('GT' if tag == 'gt' else 'SIMSENSOR'),
                        'lat': r['lat'], 'lon': r['lon'], 'elev': r['hae'], 'speed': r['speed'], 'course': r['course'],
                        'type': r.get('type', 'MEASURED'), 'vel': (r['ve'], r['vn'], r['vu']), 'cov': cov})
        last = rs[-1]
        terminated = (tr.times[-1] < end_t - 1e-3) if tag == 'gt' else last.get('terminated', False)
        status = 'TERMINATED' if terminated else 'MAINTAINING'
        if len(rs) == 1 and not terminated:
            status = 'INITIATING'
        t0 = iso(utc_at(run, rs[0]['t']))
        items = [('TrackIdentityInformation', {'uuid': str(uuidlib.uuid5(uuidlib.UUID(tuuid), 'identity')), 'time': t0},
                  [('identity', 'NEUTRAL' if tag == 'gt' else 'UNKNOWN')]),
                 ('TrackClassificationInformation', {'uuid': str(uuidlib.uuid5(uuidlib.UUID(tuuid), 'class')), 'time': t0,
                                                     'comment': 'truthtracks_class=%s' % tr.cls + (' species=%s' % tr.attrs['species'] if tr.attrs.get('species') else '')},
                  [('classification', info['stanag']),
                   ('classificationCredibility', {'_children': [('valueConfidence', 100 if tag == 'gt' else int(rs[0].get('class_conf', 80))),
                                                                ('sourceReliability', 100 if tag == 'gt' else 80)]}),
                   ('numObjects', 1)]),
                 ('TrackManagementInformation', {'uuid': str(uuidlib.uuid5(uuidlib.UUID(tuuid), 'mgmt')), 'time': t0},
                  [('trackProductionArea', {'_area': run['production_area']}) if run.get('production_area') else ('trackSource', None),
                   ('trackSource', 'TruthTracks simulator state' if tag == 'gt' else 'TruthTracks simulated EO tracker (%s)' % run['pov_name']),
                   ('trackEnvironment', info['environment']),
                   ('trackQuality', 15 if tag == 'gt' else int(rs[-1].get('quality', 10))),
                   ('trackerID', {'_children': [('stationID', run['profile']['sender']['station']),
                                                ('nationality', run['profile']['sender']['nationality'])]}),
                   ('trackerType', 'AUTOMATIC_TRACKER'), ('alertIndicator', False)])]
        yield {'uuid': tuuid, 'number': str(num), 'status': status, 'points': pts, 'items': items,
               'comment': ('GROUND TRUTH (exact simulator state) target %s class %s' % (tr.target_id, tr.cls)) if tag == 'gt'
               else ('SIMULATED SENSOR OUTPUT (synthetic tracker, %s); follows ground-truth target %s' % (
                   (sensor_meta or {}).get('summary', ''), rs[0].get('gt_target', 'none (false track)')))}


def export_stanag(run, rows, path, tag, sensor_meta=None):
    sec = dict(run['profile']['security'])
    sec.pop('st0102', None)
    header = {'created': iso(dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)), 'station': run['profile']['sender']['station'],
              'nationality': run['profile']['sender']['nationality'], 'security': sec,
              'mission': 'TT-%s' % run['clip'], 'exercise': 'EXERCISE',
              'simulation': 'SYNTHESIZED' if tag == 'gt' else 'SIMULATED',
              'comment': 'TruthTracks %s STANAG 4676 track message (%s). Clip %s, scene %s, pov %s. Reconstructed AEDP-12 '
                         'structure (namespace %s), see docs/TRACK_OUTPUTS_V1.md.' % (
                             'ground-truth' if tag == 'gt' else 'SIMULATED-SENSOR', FORMAT_VERSION, run['clip'],
                             run['manifest'].get('scene'), run['pov_name'], s4676.NS)}
    return s4676.write_message(path, header, stanag_tracks(run, rows, tag, sensor_meta))


def footprint(run):
    """Camera ground footprint per frame (frame centre + 4 corners, ENU) and production area polygon (WGS84)."""
    geo, res = run['geo'], {}
    W, H = run['width'], run['height']
    ups = [float(np.median(tr.states[:, 2])) for tr in run['tracks'].values()]
    plane = float(np.median(ups)) if ups else 0.0
    for f in run['frames']:
        fc, how = ground_point(run, f, (W - 1) / 2, (H - 1) / 2, plane)
        fc_up = fc[2] if fc is not None else plane
        corners = []
        for (u, v) in ((0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1)):
            p, _ = ground_point(run, f, u, v, fc_up)
            if p is None:
                p, _ = ground_point(run, f, u, v, None)
            corners.append(p)
        left, _ = ground_point(run, f, 0, (H - 1) / 2, fc_up)
        right, _ = ground_point(run, f, W - 1, (H - 1) / 2, fc_up)
        res[f['frame']] = {'center': fc, 'center_source': how, 'corners': corners,
                           'width_m': float(np.linalg.norm(right - left)) if left is not None and right is not None else None}
        f.pop('depth_cache', None)
    pts = [c for v in res.values() for c in v['corners'] if c is not None]
    if pts:
        from shapely.geometry import MultiPoint
        hull = MultiPoint([(p[0], p[1]) for p in pts]).convex_hull
        if hull.geom_type == 'Polygon':
            ring = list(hull.exterior.coords)[:-1]
            lat, lon, msl, hae = geo.to_lla(np.array([p[0] for p in ring]), np.array([p[1] for p in ring]), np.full(len(ring), plane))
            run['production_area'] = list(zip(lat.tolist(), lon.tolist(), hae.tolist()))
    return res


# ------------------------------------------------------------------------------------------------ KLV / MI
def platform_states(run, fp):
    """Per frame platform/sensor metadata (dict of ST 0601 field names) for the camera, or the satellite."""
    geo, frames = run['geo'], run['frames']
    out = []
    cams = np.array([f['cam'] for f in frames]) if frames else np.zeros((0, 3))
    ts = np.array([f['time_s'] for f in frames])
    vel = np.gradient(cams, ts, axis=0) if len(frames) > 1 else np.zeros_like(cams)
    sat = run.get('satellite')
    for k, f in enumerate(frames):
        yaw, pitch, roll = camera_angles(f)
        hfov = math.degrees(2 * math.atan(run['width'] / 2 / f['fx']))
        vfov = math.degrees(2 * math.atan(run['height'] / 2 / f['fy']))
        info = fp.get(f['frame'], {})
        fc = info.get('center')
        m = {'precision_time_stamp_us': utc_us(utc_at(run, f['time_s'])),
             'mission_id': 'TT-%s' % run['clip'][:24], 'platform_tail_number': 'TT-SIM',
             'platform_designation': (run['rig'] or 'truthtracks_camera')[:32],
             'image_source_sensor': 'EO', 'image_coordinate_system': 'WGS-84',
             'sensor_hfov_deg': hfov, 'sensor_vfov_deg': vfov, 'uas_ls_version': klv.ST0601_VERSION,
             'operational_mode': 3}
        if fc is not None:
            la, lo, msl, hae = geo.to_lla(fc[0], fc[1], fc[2])
            m.update({'frame_center_latitude_deg': float(la), 'frame_center_longitude_deg': float(lo),
                      'frame_center_elevation_m': float(msl), 'frame_center_hae_m': float(hae)})
            if info.get('width_m'):
                m['target_width_m'] = info['width_m']
            for i, c in enumerate(info['corners']):
                if c is not None:
                    cla, clo, _, _ = geo.to_lla(c[0], c[1], c[2])
                    m['corner_lat_pt%d_deg' % (i + 1)] = float(cla)
                    m['corner_lon_pt%d_deg' % (i + 1)] = float(clo)
        if sat is not None and k < len(sat.get('frames', [])):
            s = sat['frames'][k]
            m.update({'platform_designation': sat.get('platform', 'SkySat (simulated)')[:32],
                      'image_source_sensor': sat.get('band', 'PAN'),
                      'sensor_latitude_deg': s['lat'], 'sensor_longitude_deg': s['lon'],
                      'sensor_ellipsoid_height_ext_m': s['hae'],  # > 40 km -> ST 1201 'above maximum' (orbit)
                      'platform_heading_deg': s['heading_deg'], 'platform_pitch_full_deg': 0.0, 'platform_roll_full_deg': 0.0,
                      'sensor_rel_azimuth_deg': wrap360(s['look_azimuth_deg'] - s['heading_deg']),
                      'sensor_rel_elevation_deg': -(90.0 - s['off_nadir_deg']), 'sensor_rel_roll_deg': 0.0,
                      'slant_range_m': s['slant_range_m'],
                      'ground_range_m': s['ground_range_m'], 'active_wavelengths': [sat.get('band_id', 21)],
                      'wavelengths': sat.get('wavelengths')})
            m['space'] = s
        else:
            la, lo, msl, hae = geo.to_lla(f['cam'][0], f['cam'][1], f['cam'][2])
            sp = math.hypot(vel[k][0], vel[k][1])
            heading = math.degrees(math.atan2(vel[k][0], vel[k][1])) % 360.0 if sp > 0.5 else yaw
            m.update({'sensor_latitude_deg': float(la), 'sensor_longitude_deg': float(lo), 'sensor_true_altitude_m': float(msl),
                      'sensor_ellipsoid_height_m': float(hae), 'sensor_ellipsoid_height_ext_m': float(hae),
                      'platform_heading_deg': heading, 'platform_pitch_deg': 0.0, 'platform_roll_deg': 0.0,
                      'sensor_rel_azimuth_deg': wrap360(yaw - heading), 'sensor_rel_elevation_deg': pitch,
                      'sensor_rel_roll_deg': wrap360(roll), 'platform_ground_speed_mps': sp,
                      'sensor_north_velocity_mps': float(vel[k][1]), 'sensor_east_velocity_mps': float(vel[k][0])})
            if fc is not None:
                m['slant_range_m'] = float(np.linalg.norm(fc - f['cam']))
                m['ground_range_m'] = float(np.hypot(*(fc - f['cam'])[:2]))
        out.append(m)
    return out


def vmti_frame(run, f, m, boxes, tracker_points):
    W, H = run['width'], run['height']
    targets = []
    for tid, inst in sorted(boxes.get(f['frame'], {}).items(), key=lambda kv: run['tracks'][kv[0]].int_id):
        tr = run['tracks'][tid]
        x0, y0, x1, y1 = clip_box(inst['amodal_box'], W, H)
        if x1 - x0 < 0 or y1 - y0 < 0:
            continue
        s = tr.at(f['time_s'])
        loc = None
        if s is not None:
            la, lo, _, hae = run['geo'].to_lla(s[0], s[1], s[2])
            loc = {'lat': float(la), 'lon': float(lo), 'hae': float(hae), 'sig': [0.05, 0.05, 0.05], 'rho': [0, 0, 0]}
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        p3 = project(f, np.array(inst['box3d_enu']['center'], float)) if inst.get('box3d_enu') else None
        if p3 is not None and 0 <= p3[0] < W and 0 <= p3[1] < H:
            cx, cy = p3[0], p3[1]
        area = max(1.0, (x1 - x0 + 1) * (y1 - y0 + 1))
        tp = tracker_points.get(tid, (None, None, 0))
        targets.append({'target_id': tr.int_id, 'box': (int(x0), int(y0), int(round(x1)), int(round(y1))),
                        'centroid': (int(round(cx)), int(round(cy))), 'priority': 1, 'confidence': 100,
                        'history': tp[2], 'percent_pixels': 100.0 * inst['pixels'] / area, 'location': loc,
                        'tracker': {'uuid': tr.uuid, 'status': 1, 'start_us': utc_us(utc_at(run, tr.times[0])),
                                    'end_us': m['precision_time_stamp_us'], 'confidence': 100, 'num_points': tp[2],
                                    'velocity': {'enu': [float(s[3]), float(s[4]), float(s[5])], 'sig': [0.05] * 3} if s is not None else None}})
    return {'time_us': m['precision_time_stamp_us'], 'system_name': 'TruthTracks ground truth (synthetic)',
            'frame_number': f['frame'] + 1, 'width': W, 'height': H, 'sensor': m.get('image_source_sensor', 'EO'),
            'hfov': m['sensor_hfov_deg'], 'vfov': m['sensor_vfov_deg'], 'targets': targets, 'total': len(targets)}


def export_klv(run, fp, boxes, out, make_ts=True):
    sec = run['profile']['security']['st0102']
    metas = platform_states(run, fp)
    history = {}
    packets, vmti_packets, written = [], [], []
    for f, m in zip(run['frames'], metas):
        for tid in boxes.get(f['frame'], {}):
            h = history.get(tid, (None, None, 0))
            history[tid] = (None, None, h[2] + 1)
        vm = vmti_frame(run, f, m, boxes, history)
        meta = {k: v for k, v in m.items() if k != 'space'}
        meta['security'] = sec
        meta['vmti'] = vm
        pkt = klv.encode_0601(meta)
        packets.append(pkt)
        vmti_packets.append(klv.encode_vmti_packet(vm))
        written.append({'frame': f['frame'], 'values': {k: v for k, v in meta.items() if k not in ('security', 'vmti', 'wavelengths')},
                        'vmti_targets': [(t['target_id'], t['box']) for t in vm['targets']], 'space': m.get('space')})
    kdir = out / 'klv'
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / 'st0601.klv').write_bytes(b''.join(packets))
    (kdir / 'st0903_vmti.klv').write_bytes(b''.join(vmti_packets))
    with open(kdir / 'st0601_written.jsonl', 'w', encoding='utf-8') as fh:
        for w in written:
            fh.write(json.dumps(w, default=float) + '\n')
    files = {'klv_st0601': kdir / 'st0601.klv', 'klv_st0903': kdir / 'st0903_vmti.klv'}
    if make_ts:
        ts = make_stanag4609_ts(run, packets, kdir)
        if ts:
            files['mpegts_stanag4609'] = ts
    return files, len(packets)


def make_stanag4609_ts(run, packets, kdir):
    rgb = run['run_dir'] / 'images/rgb'
    pan = run['run_dir'] / 'images/pan'
    src = pan if pan.exists() and any(pan.glob('*.png')) else rgb
    if not src.exists() or not any(src.glob('*.png')) or not run['fps']:
        return None
    ff = shutil.which('ffmpeg')
    if not ff:
        return None
    tmp = kdir / '_video_only.ts'
    fps = run['fps']
    first = sorted(src.glob('*.png'))[0].stem
    cmd = [ff, '-y', '-loglevel', 'error', '-framerate', '%g' % fps, '-start_number', str(int(first)), '-i', str(src / '%06d.png'),
           '-c:v', 'libx264', '-bf', '0', '-g', str(max(1, int(round(fps)))), '-pix_fmt', 'yuv420p', '-preset', 'medium',
           '-crf', '18', '-f', 'mpegts', '-mpegts_flags', '+resend_headers', str(tmp)]
    subprocess.run(cmd, check=True)
    data = tmp.read_bytes()
    vpts = klv.video_pts(data)
    pairs = [(vpts[i] if i < len(vpts) else vpts[-1] + int(round(90000 / fps)) * (i - len(vpts) + 1), p) for i, p in enumerate(packets)]
    out = kdir / 'stanag4609.ts'
    out.write_bytes(klv.mux_klv_into_ts(data, pairs))
    tmp.unlink()
    return out


def export_satellite_index(run, fp, out):
    """Planet SkySat video frame-index style CSV (fields of the public SkySat product specification, Table 13) plus
    the off-nadir / look / slant-range geometry; positions in km (ECI from GMST rotation of ECEF)."""
    sat = run['satellite']
    rows = []
    for f, s in zip(run['frames'], sat['frames']):
        info = fp.get(f['frame'], {})
        ring = []
        for c in info.get('corners', []):
            if c is not None:
                la, lo, _, _ = run['geo'].to_lla(c[0], c[1], c[2])
                ring.append('%.6f %.6f' % (lo, la))
        geom = 'POLYGON((%s))' % ','.join(ring + ring[:1]) if len(ring) == 4 else ''
        q = s['q_cam_to_eci_wxyz']
        rows.append(['%.6f_%s_%s' % (utc_us(utc_at(run, f['time_s'])) / 1e6, 'ttsim', sat.get('band', 'PAN')),
                     iso(utc_at(run, f['time_s']), 6), '%.6f' % s['gsd_m'], '%.4f' % s['sat_azimuth_deg'], '%.4f' % s['sat_elevation_deg'],
                     '%.3f' % (s['eci_m'][0] / 1e3), '%.3f' % (s['eci_m'][1] / 1e3), '%.3f' % (s['eci_m'][2] / 1e3),
                     '%.7f' % q[0], '%.7f' % q[1], '%.7f' % q[2], '%.7f' % q[3], sat.get('bit_depth', 8), geom, '%.4f' % s['off_nadir_deg'],
                     '%.4f' % s['look_azimuth_deg'], '%.3f' % (s['slant_range_m'] / 1e3), '%.6f' % s['lat'], '%.6f' % s['lon'],
                     '%.1f' % s['hae'], sat.get('band', 'PAN')])
    p = out / 'satellite_frame_index.csv'
    write_csv(p, ['name', 'datetime', 'gsd', 'sat_az', 'sat_elev', 'x_sat_eci', 'y_sat_eci', 'z_sat_eci', 'q0', 'q1', 'q2', 'q3',
                  'bit_depth', 'geom', 'off_nadir_deg', 'look_azimuth_deg', 'slant_range_km', 'sat_lat_deg', 'sat_lon_deg',
                  'sat_hae_m', 'band'], rows)
    return p


# ------------------------------------------------------------------------------------------------ image space
LOS_SCOPES = ('camera', 'radar', 'either', 'both')


def load_shapes(run):
    """Shape labels v1 (tools/shape_labels_v1.py, labels/shapes/): ({frame: {target_id: object}}, {(target_id, frame):
    (camera_los, radar_los)}); empty when the run has no shape labels."""
    sdir = run['run_dir'] / 'labels/shapes'
    objs, los = {}, {}
    if not (sdir / 'visibility.csv').is_file():
        return objs, los
    import csv
    with open(sdir / 'visibility.csv', newline='', encoding='utf-8') as fh:   # strings (read_csv is pandas)
        for r in csv.DictReader(fh):
            los[(r['target_id'], int(r['frame']))] = (r['camera_los'] == '1', r['radar_los'] == '1')
    for path in sorted(sdir.glob('[0-9]*.json')):
        d = load_json(path)
        objs[int(d['frame'])] = {o['target_id']: o for o in d['objects'] if o.get('track_id')}
    return objs, los


def los_filter(run, rows, los, scope):
    """Keep world-truth rows only while the target is in line of sight (nearest label frame within half a frame)."""
    ft = frame_times(run)
    if not ft or not los:
        raise SystemExit('--gt-scope %s needs shape labels (tools/shape_labels_v1.py on a labelled run)' % scope)
    fts = np.array([t for _, t in ft])
    fidx = [f for f, _ in ft]
    half = 0.5 * (fts[1] - fts[0]) if len(fts) > 1 else 1e9
    out = []
    for r in rows:
        k = int(np.argmin(np.abs(fts - r['t'])))
        if abs(fts[k] - r['t']) > half + 1e-9:
            continue
        c, rr = los.get((r['track'].target_id, fidx[k]), (False, False))
        if {'camera': c, 'radar': rr, 'either': c or rr, 'both': c and rr}[scope]:
            out.append(r)
    return out


def always_boxes(run, boxes, shapes):
    """--box-scope always: add an amodal box for every tracked target whose full silhouette (shape labels) overlaps the
    image, even when it renders no pixel (occluded); visibility 0, pixels 0."""
    W, H = run['width'], run['height']
    for f, objs in shapes.items():
        rows = boxes.setdefault(f, {})
        for tid, o in objs.items():
            if tid in rows or tid not in run['tracks']:
                continue
            am = (o.get('camera') or {}).get('amodal')
            if not am or not am.get('pixels_in_image'):
                continue
            x0, y0, x1, y1 = am['bbox_xyxy_unclipped']
            b3 = (o.get('world') or {}).get('box3d_enu')
            rows[tid] = {'amodal_box': [x0 - 0.5, y0 - 0.5, x1 - 0.5, y1 - 0.5], 'modal_box': None, 'pixels': 0, 'visibility': 0.0,
                         'truncation': round(1 - am['pixels_in_image'] / max(1, am['pixels']), 4), 'box3d_enu': b3, 'fill': 0.0,
                         'occluded_only': True}
    return boxes


def export_mot_kitti_coco(run, boxes, out, formats):
    files = {}
    W, H = run['width'], run['height']
    tmap = {f['frame']: f for f in run['frames']}
    mot_rows, kitti_rows, coco = [], [], {'images': [], 'annotations': [], 'videos': [], 'categories': []}
    cats = {}
    for cname, ci in run['profile']['classes'].items():
        if ci['family'] in run['pov']['families']:
            cats[cname] = len(cats) + 1
            coco['categories'].append({'id': cats[cname], 'name': cname, 'supercategory': ci['family']})
    coco['videos'].append({'id': 1, 'name': run['clip'], 'width': W, 'height': H, 'fps': run['fps'],
                           'start_utc': iso(run['utc0'], 6)})
    ann = 0
    for f in sorted(tmap):
        fr = tmap[f]
        coco['images'].append({'id': f + 1, 'video_id': 1, 'frame_id': f, 'file_name': 'images/rgb/%06d.png' % f,
                               'width': W, 'height': H, 'time_s': fr['time_s'], 'utc': iso(utc_at(run, fr['time_s']), 6)})
        for tid, inst in sorted(boxes.get(f, {}).items(), key=lambda kv: run['tracks'][kv[0]].int_id):
            tr = run['tracks'][tid]
            info = class_info(run, tr.cls)
            x0, y0, x1, y1 = clip_box(inst['amodal_box'], W, H)
            bw, bh = x1 - x0 + 1, y1 - y0 + 1
            if bw <= 1 or bh <= 1:
                continue
            vis = inst['visibility']
            mot_rows.append([f + 1, tr.int_id, '%.2f' % x0, '%.2f' % y0, '%.2f' % bw, '%.2f' % bh, 1, info['mot'], '%.3f' % vis])
            # KITTI tracking: camera coords x right, y down, z forward; location = bottom centre of the 3D box
            b3 = inst.get('box3d_enu')
            if b3 is not None:
                c = np.array(b3['center'], float)
                axes = np.array(b3['axes'], float)
                half = np.array(b3['half'], float)
                bottom = c - axes[2] * half[2]
                cam = fr['R'] @ bottom + fr['t']
                fwd = fr['R'] @ axes[0]
                ry = -math.atan2(fwd[2], fwd[0])
                alpha = (ry - math.atan2(cam[0], cam[2]) + math.pi) % (2 * math.pi) - math.pi
                occl = 0 if vis > 0.8 else 1 if vis > 0.4 else 2
                kitti_rows.append([f, tr.int_id, info['kitti'], '%.2f' % inst.get('truncation', 0.0), occl, '%.3f' % alpha,
                                   '%.2f' % x0, '%.2f' % y0, '%.2f' % x1, '%.2f' % y1, '%.3f' % (2 * half[2]), '%.3f' % (2 * half[1]),
                                   '%.3f' % (2 * half[0]), '%.3f' % cam[0], '%.3f' % cam[1], '%.3f' % cam[2],
                                   '%.3f' % ((ry + math.pi) % (2 * math.pi) - math.pi)])
            ann += 1
            coco['annotations'].append({'id': ann, 'image_id': f + 1, 'video_id': 1, 'track_id': tr.int_id,
                                        'instance_id': tr.int_id, 'category_id': cats.get(tr.cls, 0),
                                        'bbox': [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)], 'area': round(bw * bh, 2),
                                        'iscrowd': 0, 'visibility': round(vis, 3), 'pixels': inst['pixels'],
                                        'modal_bbox': inst.get('modal_box'), 'target_id': tid})
            so = run.get('shapes', {}).get(f, {}).get(tid)
            if so:   # shape labels v1: exact rendered mask (RLE) + full silhouette polygons
                cam = so.get('camera') or {}
                if cam.get('modal'):
                    coco['annotations'][-1]['segmentation'] = cam['modal']['rle']
                if cam.get('amodal'):
                    coco['annotations'][-1]['amodal_segmentation'] = cam['amodal']['coco_polygons']
                coco['annotations'][-1]['camera_visible_fraction'] = so['visibility'].get('camera_visible_fraction')
                coco['annotations'][-1]['radar_visible_fraction'] = so['visibility'].get('radar_visible_fraction')
    if 'mot' in formats:
        d = out / 'mot'
        (d / 'gt').mkdir(parents=True, exist_ok=True)
        with open(d / 'gt/gt.txt', 'w', newline='') as fh:
            csv.writer(fh).writerows(mot_rows)
        (d / 'seqinfo.ini').write_text('[Sequence]\nname=%s\nimDir=../../images/rgb\nframeRate=%g\nseqLength=%d\nimWidth=%d\n'
                                       'imHeight=%d\nimExt=.png\n' % (run['clip'], run['fps'], len(tmap), W, H))
        files['mot'] = d / 'gt/gt.txt'
    if 'kitti' in formats:
        p = out / 'kitti_tracking.txt'
        with open(p, 'w', newline='') as fh:
            for r in kitti_rows:
                fh.write(' '.join(str(x) for x in r) + '\n')
        files['kitti'] = p
    if 'coco' in formats:
        p = out / 'coco_video.json'
        coco['info'] = {'description': 'TruthTracks %s image-space tracks (COCO-video / TAO-style)' % run['clip'],
                        'format': FORMAT_VERSION, 'box': 'amodal (projected 3D extent) clipped to the image, xywh pixels'}
        p.write_text(json.dumps(coco, separators=(',', ':')))
        files['coco'] = p
    return files, len(mot_rows)


# ------------------------------------------------------------------------------------------------ driver
def export_run(run_dir, formats=None, pov=None, sensor=True, out=None, seed=0, max_hz=None, validate=True, make_ts=True,
               gt_scope='all', box_scope='visible'):
    formats = list(formats or ALL_FORMATS)
    run = load_run(Path(run_dir), pov)
    out = Path(out) if out else run['run_dir'] / 'tracks_v1'
    out.mkdir(parents=True, exist_ok=True)
    boxes = load_boxes(run)
    run['box_source'] = 'label_pass' if boxes else 'projected_3d_no_occlusion'
    if not boxes and run['frames'] and run['width']:
        boxes = projected_boxes(run)
    run['shapes'], shape_los = load_shapes(run)
    if box_scope == 'always':
        if not run['shapes']:
            raise SystemExit('--box-scope always needs shape labels (tools/shape_labels_v1.py on a labelled run)')
        run['box_scope_always'] = True
    fp = footprint(run) if run['frames'] and run['width'] else {}
    if gt_scope == 'seen':  # world-truth products limited to targets that appear in at least one image box
        seen = {tid for rows in boxes.values() for tid in rows}
        run['tracks'] = {k: v for k, v in run['tracks'].items() if k in seen}
    max_hz = max_hz or float(run['pov'].get('report_hz', 10.0))
    run['report_hz'] = max_hz
    times = report_times(run, max_hz)
    rows = gt_rows(run, times, visible_index(run, boxes))
    if gt_scope in LOS_SCOPES:   # world truth only while in line of sight of the camera and/or the radar
        rows = los_filter(run, rows, shape_los, gt_scope)
        keep = {r['track'].target_id for r in rows}
        run['tracks'] = {k: v for k, v in run['tracks'].items() if k in keep}
    files = {}
    counts = {'gt_tracks': len({r['track'].target_id for r in rows}), 'gt_points': len(rows)}
    if 'stanag4676' in formats:
        p = out / 'stanag4676_gt.xml'
        counts['stanag4676_gt_tracks'] = export_stanag(run, rows, p, 'gt')
        files['stanag4676_gt'] = p
        s4676.write_xsd(out / 'stanag4676_reconstructed_v0_14.xsd')
    if 'klv' in formats and run['frames'] and run['width']:
        kf, counts['klv_packets'] = export_klv(run, fp, boxes, out, make_ts)
        files.update(kf)
    if run.get('satellite') and run['frames']:
        files['satellite_frame_index'] = export_satellite_index(run, fp, out)
    if 'cot' in formats:
        p = out / 'cot_gt.cot'
        counts['cot_gt_events'] = export_cot(run, rows, p, 'gt')
        files['cot_gt'] = p
    files.update({k + '_gt': v for k, v in export_csv_geojson(run, rows, out, 'gt', formats).items()})
    if boxes and any(f in formats for f in ('mot', 'kitti', 'coco')):
        img_boxes = always_boxes(run, {f: dict(r) for f, r in boxes.items()}, run['shapes']) if run.get('box_scope_always') else boxes
        f2, counts['image_boxes'] = export_mot_kitti_coco(run, img_boxes, out, formats)
        files.update(f2)
    sensor_summary = None
    if sensor and run['frames'] and run['width']:
        import track_sensor_sim_v1 as sim
        srows, sensor_summary, sframes = sim.simulate(run, boxes, fp, seed)
        sdir = out / 'sensor'
        sdir.mkdir(exist_ok=True)
        if 'stanag4676' in formats:
            p = sdir / 'stanag4676_sensor.xml'
            counts['stanag4676_sensor_tracks'] = export_stanag(run, srows, p, 'sensor', sensor_summary)
            files['stanag4676_sensor'] = p
        if 'cot' in formats:
            p = sdir / 'cot_sensor.cot'
            counts['cot_sensor_events'] = export_cot(run, srows, p, 'sensor')
            files['cot_sensor'] = p
        files.update({k + '_sensor': v for k, v in export_csv_geojson(
            run, srows, sdir, 'sensor', formats, {'gt_target': 1, 'type': 1, 'sigma': 1, 'report_utc': 1, 'detected': 1}).items()})
        if 'mot' in formats:
            p = sdir / 'mot_sensor.txt'
            with open(p, 'w', newline='') as fh:
                csv.writer(fh).writerows(sframes['mot'])
            files['mot_sensor'] = p
        if 'klv' in formats:
            p = sdir / 'st0903_vmti_sensor.klv'
            p.write_bytes(b''.join(sframes['vmti']))
            files['klv_st0903_sensor'] = p
        (sdir / 'sensor_model.json').write_text(json.dumps(sensor_summary, indent=1, default=float))
        counts['sensor_tracks'] = sensor_summary['tracks_reported']
        counts['sensor_points'] = len(srows)
    order = ['stanag4676_gt', 'stanag4676_sensor', 'mpegts_stanag4609', 'klv_st0601', 'klv_st0903', 'klv_st0903_sensor',
             'cot_gt', 'cot_sensor', 'geojson_gt', 'geojson_sensor', 'csv_gt', 'csv_sensor', 'mot', 'mot_sensor', 'kitti', 'coco']
    products = []
    for k in order + sorted(set(files) - set(order)):
        if k in files:
            p = Path(files[k])
            products.append({'product': k, 'path': str(p.relative_to(out)).replace('\\', '/'), 'bytes': p.stat().st_size,
                             'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
    summary = {'format': FORMAT_VERSION, 'clip': run['clip'], 'scene': run['manifest'].get('scene'), 'rig': run['rig'],
               'pov': run['pov_name'], 'classes_exported': sorted({t.cls for t in run['tracks'].values()}),
               'classes_filtered_out': run['skipped_classes'], 'pov_families': run['pov']['families'],
               'time_base': {'utc_of_simulation_zero': iso(run['utc0'], 6), 'rule': 'UTC = manifest environment_utc + simulation seconds',
                             'report_instants': 'video frame label times (mid-exposure), <= %g Hz' % max_hz if run['frames'] else 'tracks.csv samples'},
               'datum': {'horizontal': 'WGS84 (EPSG:4326) via the inverse of the scene local projection',
                         'origin': {'latitude': run['geo'].lat0, 'longitude': run['geo'].lon0, 'altitude_m': run['geo'].alt0,
                                    'vertical_datum': run['geo'].vertical_datum},
                         'geoid_undulation_m': run['geo'].undulation, 'geoid_source': run['geo'].undulation_source,
                         'heights': 'height_msl_m = origin orthometric height + up_m; height_hae_m = msl + undulation'},
               'counts': counts, 'products': products, 'sensor_variant': sensor_summary and {
                   k: sensor_summary[k] for k in ('label', 'tracks_reported', 'detections', 'track_breaks', 'id_swaps', 'false_tracks')},
               'gt_scope': gt_scope, 'box_scope': box_scope, 'shape_labels': bool(run.get('shapes')), 'satellite': bool(run.get('satellite')), 'box_source': run.get('box_source'), 'fill_reference': run.get('fill_reference')}
    if validate:
        import track_validate_v1 as tv
        summary['validation'] = tv.validate_products(out, summary)
    (out / 'index.json').write_text(json.dumps(summary, indent=1, default=float))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--formats', default=','.join(ALL_FORMATS))
    p.add_argument('--pov', choices=['ground', 'drone', 'aerial', 'satellite'])
    p.add_argument('--no-sensor', action='store_true')
    p.add_argument('--no-ts', action='store_true', help='skip the H.264 + KLV MPEG-TS')
    p.add_argument('--no-validate', action='store_true')
    p.add_argument('--out', type=Path)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-hz', type=float, help='report rate cap for STANAG/CoT/CSV/GeoJSON (default: POV report_hz)')
    p.add_argument('--gt-scope', choices=['all', 'seen'] + list(LOS_SCOPES), default='all',
                   help="ground-truth world tracks: every simulated target the whole time (all), targets seen at least once "
                        "(seen), or only the instants a target is in line of sight of the camera / radar / either / both "
                        "(needs tools/shape_labels_v1.py)")
    p.add_argument('--box-scope', choices=['visible', 'always'], default='visible',
                   help="image boxes (MOT/KITTI/COCO/VMTI): rendered targets only, or also fully occluded targets whose "
                        "silhouette overlaps the image (needs shape labels)")
    a = p.parse_args()
    fmts = [f.strip() for f in a.formats.split(',') if f.strip()]
    bad = set(fmts) - set(ALL_FORMATS)
    if bad:
        p.error('unknown formats: %s' % ', '.join(sorted(bad)))
    s = export_run(a.run_dir, fmts, a.pov, not a.no_sensor, a.out, a.seed, a.max_hz, not a.no_validate, not a.no_ts, a.gt_scope, a.box_scope)
    print(json.dumps({k: s[k] for k in ('clip', 'pov', 'counts', 'validation') if k in s}, indent=1, default=float))
    if s.get('validation') and not s['validation'].get('passed'):
        sys.exit(1)


if __name__ == '__main__':
    main()
