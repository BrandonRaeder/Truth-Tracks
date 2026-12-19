"""MIT. Airport operations v1: deterministic mixed aircraft traffic on the scene's own OSM aerodrome (aeroway=*).

    .venv/Scripts/python.exe tools/prepare_airport_ops_v1.py --scene data/scenes/<scene>.json --output <dir>
        [--duration 20] [--seed 42] [--utc 2026-07-15T19:00:00Z] [--focus E N] [--landing-end auto|<designator>]
        [--landings 1] [--departures 1] [--taxi 4] [--pushbacks 1] [--parked 8] [--helicopters 2] [--overflights 1]

Writes a fleet clip (TTF1 binary + schema-4 manifest: one visual model per aircraft actor) that the native fleet
replays exactly like tools/prepare_fleet.py clips (`run_dataset_export.py --fleet <dir>/manifest.json`); aircraft are
labelled by the native label pass (class `aircraft`, attribute model=...) and written to tracks.csv / fleet_poses.csv.

Geometry is never location-specific: runways (centreline, width, designators), taxiways / taxilanes, parking positions,
holding positions and helipads are read from OpenStreetMap (OSM API map tiles around the scene origin, cached in
data/cache/http; the extracted aeroway subset with element ids is kept in <output>/aeroway_v1.json for attribution,
ODbL). Operations (generic priors in data/airport_ops/airport_ops_v1.json):

  landing     3 deg final, cubic flare, touchdown 300-450 m past the threshold, rollout to an exit taxiway, taxi in
  departure   line-up at the threshold, takeoff roll, rotation, lift-off and initial climb
  taxi        stand -> holding position (or runway exit -> stand) along the taxiway graph (Dijkstra, runway edges
              penalised), curvature-limited speed profile, turns smoothed
  pushback    1 m/s backwards from a stand along its parking-position line
  parked      static at stands (nose along the stand line)
  helicopter  lift-off from a helipad (else an apron point), hover, accelerating climb-out; or the time-reversed arrival
  overflight  light aircraft / helicopter straight transit across the focus area

Kinematics are scripted (not JSBSim): aircraft meshes carry no landing gear, the body is placed with its lowest mesh
point at the category gear clearance above the rendered terrain; ground pitch follows terrain slope. Every actor's own
timeline is shifted so its event of interest (touchdown, lift-off, closest approach to the focus) falls inside the clip;
actors are rejected / resampled (seeded) when they would overlap another actor (horizontal footprint discs at 4 Hz).
The native fleet manifest still binds each actor to its catalog flight profile and a generated (unused) flight-model
XML, as the replay contract requires.
"""
import argparse
import datetime as dt
import hashlib
import heapq
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from prepare_scene import local_point  # noqa: E402
from grade_roads import render_terrain  # noqa: E402
from refine_terrain_surface import terrain_heights  # noqa: E402

HZ = 120
CONFIG = ROOT / 'data/airport_ops/airport_ops_v1.json'
GROUND_WAYS = ('runway', 'taxiway', 'taxilane', 'parking_position')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ OSM aeroway data
def fetch_aeroway(scene, radius_m, cache_gib=2.):
    """OSM API map tiles (<= ~1.1 km) over origin +- radius; returns the aeroway subset in scene ENU."""
    from download_cache import DownloadCache
    o = scene['origin']; lat0, lon0 = o['latitude'], o['longitude']
    dlat = radius_m / 111000.; dlon = dlat / math.cos(math.radians(lat0))
    n = max(1, math.ceil(2 * radius_m / 1100.))
    cache = DownloadCache(ROOT / 'data/cache/http', int(cache_gib * 1024 ** 3))
    nodes, ways, node_tags, sources = {}, {}, {}, []
    try:
        for i in range(n):
            for j in range(n):
                s = lat0 - dlat + 2 * dlat * i / n; w = lon0 - dlon + 2 * dlon * j / n
                bbox = f'{w:.6f},{s:.6f},{w + 2 * dlon / n:.6f},{s + 2 * dlat / n:.6f}'
                url = 'https://api.openstreetmap.org/api/0.6/map?bbox=' + bbox
                path, meta = cache.fetch(url, max_bytes=64 * 1024 ** 2)
                payload = Path(path).read_bytes()
                sources.append(dict(url=url, sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload),
                                    fetched_unix_s=meta.get('fetched_unix_s')))
                root = ET.fromstring(payload)
                for nd in root.iter('node'):
                    nodes[nd.get('id')] = (float(nd.get('lat')), float(nd.get('lon')))
                    tags = {t.get('k'): t.get('v') for t in nd.iter('tag')}
                    if tags.get('aeroway'):
                        node_tags[nd.get('id')] = tags
                for wy in root.iter('way'):
                    tags = {t.get('k'): t.get('v') for t in wy.iter('tag')}
                    if tags.get('aeroway'):
                        ways[wy.get('id')] = dict(id=wy.get('id'), tags=tags, refs=[r.get('ref') for r in wy.iter('nd')])
    finally:
        cache.close()
    enu = {}
    def p(ref):
        if ref not in enu:
            lat, lon = nodes[ref]; e, nn, _ = local_point(lat, lon, lat0, lon0, None); enu[ref] = (round(e, 3), round(nn, 3))
        return enu[ref]
    out_ways = []
    for wy in ways.values():
        refs = [r for r in wy['refs'] if r in nodes]
        if len(refs) < 1:
            continue
        out_ways.append(dict(id=wy['id'], aeroway=wy['tags']['aeroway'], tags=wy['tags'], refs=refs, points=[p(r) for r in refs]))
    out_nodes = [dict(id=k, aeroway=v['aeroway'], tags=v, point=p(k)) for k, v in node_tags.items() if k in nodes]
    return dict(schema='truthtracks_aeroway_v1', origin=dict(latitude=lat0, longitude=lon0), radius_m=radius_m,
                source=dict(provider='OpenStreetMap contributors', license='ODbL-1.0',
                            attribution_url='https://www.openstreetmap.org/copyright', tiles=sources),
                ways=sorted(out_ways, key=lambda w: int(w['id'])), nodes=sorted(out_nodes, key=lambda w: int(w['id'])))


# ------------------------------------------------------------------------------------------------ geometry helpers
def resample(points, ds=1.0):
    pts = np.asarray(points, float)
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6]
    pts = pts[keep]
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], max(2, int(math.ceil(s[-1] / ds)) + 1))
    return np.column_stack([np.interp(t, s, pts[:, k]) for k in range(pts.shape[1])])


def fillet(points, radius):
    """Round polyline corners with circular-ish arcs (quadratic Bezier, tangent length <= radius*tan(theta/2))."""
    pts = [np.asarray(p, float) for p in points]
    if len(pts) < 3:
        return np.asarray(pts)
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        u = b - a; v = c - b; lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if lu < 1e-6 or lv < 1e-6:
            continue
        u /= lu; v /= lv; turn = math.acos(max(-1., min(1., float(u @ v))))
        if turn < math.radians(3):
            out.append(b); continue
        t = min(radius * math.tan(turn / 2), 0.45 * lu, 0.45 * lv)
        p0, p2 = b - u * t, b + v * t
        for k in np.linspace(0, 1, 9):
            out.append((1 - k) ** 2 * p0 + 2 * (1 - k) * k * b + k ** 2 * p2)
    out.append(pts[-1])
    return np.asarray(out)


def speed_profile(path, v_max, a_lat, a_acc, a_dec, v0=0., v1=0.):
    """Curvature-limited speed along a 1 m resampled path -> (s, v, t)."""
    d = np.diff(path, axis=0); ds = np.linalg.norm(d, axis=1); s = np.r_[0, np.cumsum(ds)]
    hd = np.arctan2(d[:, 1], d[:, 0]); dh = np.abs(np.angle(np.exp(1j * np.diff(hd))))
    kappa = np.r_[0, dh / np.maximum(ds[1:], 1e-6), 0]
    kappa = np.convolve(kappa, np.ones(9) / 9, mode='same')
    v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(kappa, 1e-9)))
    v[0] = min(v[0], v0); v[-1] = min(v[-1], v1)
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_acc * ds[i - 1]))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_dec * ds[i]))
    vm = np.maximum((v[1:] + v[:-1]) / 2, 0.05)
    t = np.r_[0, np.cumsum(ds / vm)]
    return s, v, t


class Track:
    """An actor's own timeline: samples (tau, x, y, z_above_ground or absolute, yaw, pitch, roll)."""
    def __init__(self, tau, xy, height, yaw, pitch, roll=None, absolute=False):
        self.tau = np.asarray(tau, float); self.xy = np.asarray(xy, float); self.h = np.asarray(height, float)
        self.yaw = np.unwrap(np.asarray(yaw, float)); self.pitch = np.asarray(pitch, float)
        self.roll = np.zeros_like(self.tau) if roll is None else np.asarray(roll, float); self.absolute = absolute

    def at(self, tau):
        tau = np.clip(tau, self.tau[0], self.tau[-1])
        f = lambda a: np.interp(tau, self.tau, a)
        return np.column_stack([f(self.xy[:, 0]), f(self.xy[:, 1])]), f(self.h), f(self.yaw), f(self.pitch), f(self.roll)


def concat(*tracks):
    tau, xy, h, yaw, pitch, roll = [], [], [], [], [], []; offset = 0.
    for k, tr in enumerate(tracks):
        sl = slice(1, None) if k else slice(None)
        tau.append(tr.tau[sl] - tr.tau[0] + offset); xy.append(tr.xy[sl]); h.append(tr.h[sl]); yaw.append(tr.yaw[sl])
        pitch.append(tr.pitch[sl]); roll.append(tr.roll[sl]); offset = tau[-1][-1]
    return Track(np.concatenate(tau), np.concatenate(xy), np.concatenate(h), np.concatenate(yaw), np.concatenate(pitch), np.concatenate(roll))


def ground_track(path, prof, v0=0., v1=0.):
    path = resample(path, 1.0)
    s, v, t = speed_profile(path, prof['taxi_speed_mps'], prof['turn_lateral_accel_mps2'], 0.5, 0.8, v0, v1)
    d = np.gradient(path, axis=0); yaw = np.arctan2(d[:, 1], d[:, 0])
    return Track(t, path, np.zeros(len(t)), yaw, np.zeros(len(t)))


def smoothstep(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


# ------------------------------------------------------------------------------------------------ aerodrome model
class Aerodrome:
    def __init__(self, aero):
        self.ways = aero['ways']; self.nodes = aero['nodes']
        self.pt = {}
        for w in self.ways:
            for r, p in zip(w['refs'], w['points']):
                self.pt[r] = np.asarray(p, float)
        for n in self.nodes:
            self.pt[n['id']] = np.asarray(n['point'], float)
        self.adj = {}
        for w in self.ways:
            if w['aeroway'] not in GROUND_WAYS:
                continue
            pen = {'runway': 25., 'parking_position': 2.}.get(w['aeroway'], 1.)
            for a, b in zip(w['refs'][:-1], w['refs'][1:]):
                l = float(np.linalg.norm(self.pt[a] - self.pt[b]))
                self.adj.setdefault(a, []).append((b, l * pen, w['aeroway'])); self.adj.setdefault(b, []).append((a, l * pen, w['aeroway']))
        self.runways = self._runways()
        self.stands = self._stands()
        self.holds = [n for n in self.nodes if n['aeroway'] == 'holding_position' and n['id'] in self.adj]
        self.helipads = [np.asarray(w['points'], float).mean(axis=0) for w in self.ways if w['aeroway'] == 'helipad'] + \
                        [np.asarray(n['point'], float) for n in self.nodes if n['aeroway'] == 'helipad']
        self.aprons = [np.asarray(w['points'], float) for w in self.ways if w['aeroway'] == 'apron' and len(w['points']) > 3]

    def _runways(self):
        groups = {}
        for w in self.ways:
            if w['aeroway'] == 'runway' and len(w['refs']) >= 2 and w['tags'].get('area') != 'yes':
                groups.setdefault(w['tags'].get('ref', w['id']), []).append(w)
        out = []
        for ref, ws in groups.items():
            chain = list(ws[0]['refs']); rest = ws[1:]
            while rest:
                for w in list(rest):
                    r = w['refs']
                    if r[0] == chain[-1]: chain += r[1:]
                    elif r[-1] == chain[0]: chain = r[:-1] + chain
                    elif r[-1] == chain[-1]: chain += r[::-1][1:]
                    elif r[0] == chain[0]: chain = r[::-1][:-1] + chain
                    else: continue
                    rest.remove(w); break
                else:
                    break
            pts = np.array([self.pt[r] for r in chain])
            length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
            if length < 300:
                continue
            width = float(str(ws[0]['tags'].get('width', '45')).split()[0]) if str(ws[0]['tags'].get('width', '45')).replace('.', '', 1).split()[0].isdigit() else 45.
            d = pts[-1] - pts[0]; bearing = math.degrees(math.atan2(d[0], d[1])) % 360   # true bearing A -> B
            names = [x.strip() for x in str(ref).split('/')]
            ends = {}
            for nm in names:
                digits = ''.join(ch for ch in nm if ch.isdigit())
                if not digits:
                    continue
                hdg = int(digits) * 10 % 360
                diff_ab = abs((hdg - bearing + 180) % 360 - 180); diff_ba = abs((hdg - bearing - 180 + 180) % 360 - 180)
                ends[nm] = 'AB' if diff_ab < diff_ba else 'BA'
            out.append(dict(ref=str(ref), refs=chain, points=pts, length_m=length, width_m=width, ends=ends))
        return sorted(out, key=lambda r: -r['length_m'])

    def _stands(self):
        out = []
        for w in self.ways:
            if w['aeroway'] != 'parking_position' or len(w['refs']) < 2:
                continue
            a, b = w['refs'][0], w['refs'][-1]
            deg = lambda r: sum(1 for x in self.adj.get(r, []) if x[2] != 'parking_position')
            entry, stop = (a, b) if deg(a) >= deg(b) else (b, a)
            pts = [self.pt[r] for r in (w['refs'] if entry == a else w['refs'][::-1])]
            out.append(dict(id=w['id'], entry=entry, stop=stop, points=np.asarray(pts), ref=w['tags'].get('ref')))
        for n in self.nodes:
            if n['aeroway'] == 'parking_position' and n['id'] in self.adj:
                pass
        return out

    def direction(self, rw, designator):
        pts = rw['points'] if rw['ends'][designator] == 'AB' else rw['points'][::-1]
        return pts

    def route(self, a, b):
        dist = {a: 0.}; prev = {}; heap = [(0., a)]
        while heap:
            d, u = heapq.heappop(heap)
            if u == b:
                break
            if d > dist.get(u, 1e18):
                continue
            for v, w, _ in self.adj.get(u, []):
                nd = d + w
                if nd < dist.get(v, 1e18):
                    dist[v] = nd; prev[v] = u; heapq.heappush(heap, (nd, v))
        if b not in dist:
            return None
        path = [b]
        while path[-1] != a:
            path.append(prev[path[-1]])
        return path[::-1]

    def nearest_graph_node(self, p, kinds=('taxiway', 'taxilane')):
        best, bd = None, 1e18
        for u, edges in self.adj.items():
            if not any(e[2] in kinds for e in edges):
                continue
            d = float(np.linalg.norm(self.pt[u] - p))
            if d < bd:
                best, bd = u, d
        return best, bd

    def runway_exits(self, rw):
        on = set(rw['refs'])
        return [r for r in rw['refs'] if any(e[2] in ('taxiway', 'taxilane') for e in self.adj.get(r, []))]


# ------------------------------------------------------------------------------------------------ operations
def landing_track(ad, rw, designator, prof, rng):
    pts = ad.direction(rw, designator); thr = pts[0]; u = pts[-1] - pts[0]; u /= np.linalg.norm(u)
    yaw = math.atan2(u[1], u[0]); d_td = float(rng.uniform(300, 450)); v = prof['approach_speed_mps']
    gs = math.tan(math.radians(3.0)); d_f = 450.
    # cubic flare h(d) = c3 d^3 + c2 d^2 + c1 d, d = distance before touchdown: h(0)=0, h'(0)=0.004, h(d_f)=gs*d_f, h'(d_f)=gs
    c1 = 0.004; A = np.array([[d_f ** 3, d_f ** 2], [3 * d_f ** 2, 2 * d_f]]); bvec = np.array([gs * d_f - c1 * d_f, gs - c1])
    c3, c2 = np.linalg.solve(A, bvec)
    d_app = 6000.; t_app = np.arange(0, d_app / v, 0.1); dist = d_app - v * t_app
    h = np.where(dist > d_f, gs * dist, c3 * dist ** 3 + c2 * dist ** 2 + c1 * dist)
    pitch = np.radians(prof['approach_pitch_deg'] + (prof['touchdown_pitch_deg'] - prof['approach_pitch_deg']) * smoothstep(1 - dist / d_f))
    xy = thr[None] + u[None] * (d_td - dist)[:, None]
    approach = Track(t_app, xy, h, np.full(len(t_app), yaw), pitch, absolute=False)
    # rollout to the first exit beyond the stopping distance at exit speed
    stop = (v ** 2 - prof['exit_speed_mps'] ** 2) / (2 * prof['rollout_decel_mps2'])
    along = lambda p: float((p - thr) @ u)
    exits = [r for r in ad.runway_exits(rw) if along(ad.pt[r]) > d_td + stop]
    t_roll = np.arange(0, (v - prof['exit_speed_mps']) / prof['rollout_decel_mps2'], 0.1)
    s_roll = v * t_roll - 0.5 * prof['rollout_decel_mps2'] * t_roll ** 2
    xy_roll = thr[None] + u[None] * (d_td + s_roll)[:, None]
    pitch_roll = np.radians(prof['touchdown_pitch_deg']) * (1 - smoothstep(t_roll / 4.0))
    roll_tr = Track(t_roll, xy_roll, np.zeros(len(t_roll)), np.full(len(t_roll), yaw), pitch_roll)
    tracks = [approach, roll_tr]; event = float(t_app[-1])
    if exits:
        ex = min(exits, key=lambda r: along(ad.pt[r]))
        # continue along the runway to the exit, then onto the taxiway network to a stand
        p_end = xy_roll[-1]; seg = [p_end, ad.pt[ex]]
        nbrs = [e for e in ad.adj.get(ex, []) if e[2] in ('taxiway', 'taxilane')]
        if nbrs and ad.stands:
            stand = ad.stands[int(rng.integers(len(ad.stands)))]
            r = ad.route(ex, stand['stop'])
            if r:
                seg = [p_end] + [ad.pt[x] for x in r]
        path = fillet(seg, 35.)
        taxi = ground_track(path, dict(prof, taxi_speed_mps=max(prof['taxi_speed_mps'], prof['exit_speed_mps'])), v0=prof['exit_speed_mps'])
        tracks.append(taxi)
    return concat(*tracks), event


def departure_track(ad, rw, designator, prof, rng):
    pts = ad.direction(rw, designator); thr = pts[0]; u = pts[-1] - pts[0]; u /= np.linalg.norm(u)
    yaw = math.atan2(u[1], u[0]); start = thr + u * float(rng.uniform(40, 120))
    a = prof['takeoff_accel_mps2']; t_lof = prof['liftoff_speed_mps'] / a; t_r = prof['rotate_speed_mps'] / a
    t = np.arange(0, t_lof + 40, 0.1)
    v = np.where(t < t_lof, a * t, prof['liftoff_speed_mps'] + 0.7 * (t - t_lof))
    s = np.where(t < t_lof, 0.5 * a * t ** 2, 0.5 * a * t_lof ** 2 + prof['liftoff_speed_mps'] * (t - t_lof) + 0.35 * (t - t_lof) ** 2)
    gamma = np.radians(prof['climb_path_deg']) * smoothstep((t - t_lof) / 5.0)
    h = np.r_[0, np.cumsum(v[1:] * np.sin(gamma[1:]) * 0.1)]
    pitch = np.radians(prof['climb_pitch_deg']) * smoothstep((t - t_r) / 3.0)
    xy = start[None] + u[None] * s[:, None]
    hold = Track(np.arange(0, 6.0, 0.1), np.repeat(start[None], 60, 0), np.zeros(60), np.full(60, yaw), np.zeros(60))
    return concat(hold, Track(t, xy, h, np.full(len(t), yaw), pitch)), 6.0 + t_lof


def taxi_track(ad, prof, rng, rw=None, designator=None, outbound=True):
    if not ad.stands:
        return None, None
    stand = ad.stands[int(rng.integers(len(ad.stands)))]
    if rw is not None:
        thr = ad.direction(rw, designator)[0]
        holds = sorted(ad.holds, key=lambda n: np.linalg.norm(ad.pt[n['id']] - thr))
        target = holds[int(rng.integers(min(3, len(holds))))]['id'] if holds else ad.nearest_graph_node(thr)[0]
    else:
        target = ad.nearest_graph_node(ad.pt[stand['entry']] + rng.normal(0, 400, 2))[0]
    if target is None:
        return None, None
    r = ad.route(stand['stop'], target) if outbound else ad.route(target, stand['stop'])
    if not r or len(r) < 3:
        return None, None
    path = fillet([ad.pt[x] for x in r], 30.)
    return ground_track(path, prof), None


def pushback_track(ad, prof, stand):
    pts = stand['points'][::-1]   # stop -> entry
    path = resample(pts, 1.0)
    d = np.gradient(path, axis=0); yaw = np.arctan2(-d[:, 1], -d[:, 0])   # nose stays toward the stand
    s, v, t = speed_profile(path, 1.0, 1.0, 0.15, 0.15)
    return Track(t, path, np.zeros(len(t)), yaw, np.zeros(len(t)))


def parked_track(stand):
    p = stand['points']; d = p[-1] - p[-2]; yaw = math.atan2(d[1], d[0])
    return Track([0, 1e4], [p[-1], p[-1]], [0, 0], [yaw, yaw], [0, 0])


def helicopter_track(pad, heading, prof, arrival=False):
    t1 = prof['hover_height_m'] / prof['vertical_climb_mps']
    idle = np.arange(0, 3.0, 0.1)
    up = np.arange(0, t1, 0.1)
    acc = np.arange(0, 60, 0.1)
    v = np.minimum(prof['transition_accel_mps2'] * acc, prof['cruise_speed_mps'])
    s = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * 0.1)]
    h = prof['hover_height_m'] + np.minimum(prof['climb_rate_mps'] * acc * smoothstep(acc / 6), 400)
    pitch = np.radians(prof['transition_pitch_deg']) * smoothstep(acc / 3) * (1 - 0.6 * smoothstep((acc - 25) / 10))
    u = np.array([math.cos(heading), math.sin(heading)])
    tau = np.r_[idle, 3.0 + up[1:], 3.0 + t1 + acc[1:]]
    xy = np.r_[np.repeat(pad[None], len(idle), 0), np.repeat(pad[None], len(up) - 1, 0), pad[None] + u[None] * s[1:, None]]
    hh = np.r_[np.zeros(len(idle)), prof['vertical_climb_mps'] * up[1:], h[1:]]
    pp = np.r_[np.zeros(len(idle) + len(up) - 1), pitch[1:]]
    yaw = np.full(len(tau), heading)
    event = 3.0 + t1
    if arrival:   # time-reversed take-off; decelerating approach is nose-up
        T = tau[-1]
        return Track(T - tau[::-1], xy[::-1], hh[::-1], yaw[::-1], -pp[::-1]), T - event
    return Track(tau, xy, hh, yaw, pp), event


def overflight_track(focus, heading, height, speed, offset):
    u = np.array([math.cos(heading), math.sin(heading)]); n = np.array([-u[1], u[0]])
    t = np.arange(0, 80, 0.1); s = speed * (t - 40)
    xy = focus[None] + n[None] * offset + u[None] * s[:, None]
    return Track(t, xy, np.full(len(t), height), np.full(len(t), heading), np.full(len(t), math.radians(2.))), 40.


def closest_time(track, focus):
    d = np.linalg.norm(track.xy - focus[None], axis=1); return float(track.tau[int(np.argmin(d))]), float(d.min())


# ------------------------------------------------------------------------------------------------ poses
def body_offsets(row, clearance):
    zmin = min(p['position_flu_m'][2] + p['bounds_local_m'][0][2] for p in row['parts'].values())
    return clearance - zmin


def poses_for(track, offset, times, ground, row, clearance, length):
    xy, h, yaw, pitch, roll = track.at(times + offset)
    lift = body_offsets(row, clearance)
    u = np.column_stack([np.cos(yaw), np.sin(yaw)])
    g0 = ground(xy); gn = ground(xy + u * length / 2); gt = ground(xy - u * length / 2)
    slope = np.arctan2(gn - gt, length)
    on_ground = h < 0.05
    pitch_total = pitch + np.where(on_ground, slope, 0.)
    z = g0 + h + lift
    q = Rotation.from_euler('ZYX', np.column_stack([yaw, -pitch_total, roll])).as_quat()
    return np.column_stack([xy, z, q])


def samples_from_poses(poses):
    positions = poses[:, :3]; quaternions = poses[:, 3:]
    velocity = np.gradient(positions, 1 / HZ, axis=0, edge_order=2)
    rotations = Rotation.from_quat(quaternions)
    interval = (rotations[1:] * rotations[:-1].inv()).as_rotvec() * HZ
    angular = np.vstack([interval[0], (interval[:-1] + interval[1:]) * .5, interval[-1]])
    return np.column_stack((positions, velocity, quaternions, angular))


# ------------------------------------------------------------------------------------------------ main planner
def prepare(a):
    cfg = json.loads(CONFIG.read_text(encoding='utf-8')); cats = cfg['categories']
    scene_path = Path(a.scene); scene = json.loads(scene_path.read_text(encoding='utf-8'))
    from fleet_assets import load_catalog, resolve
    from flight_dynamics import create_aircraft
    from flight_profiles import FILE as FLIGHT_PROFILES_FILE
    catalog, catalog_sha = load_catalog()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    aero_file = out / 'aeroway_v1.json'
    if a.aeroway and Path(a.aeroway).is_file():
        aero = json.loads(Path(a.aeroway).read_text(encoding='utf-8'))
    else:
        aero = fetch_aeroway(scene, a.aeroway_radius)
    aero_file.write_text(json.dumps(aero, separators=(',', ':')), encoding='utf-8')
    ad = Aerodrome(aero)
    if not ad.runways:
        raise ValueError('No mapped runway (aeroway=runway) within the aeroway radius')
    rng = np.random.default_rng(a.seed & 0xffffffff)
    focus = np.array(a.focus if a.focus else [0., 0.], float)
    rw = ad.runways[0]
    designators = sorted(rw['ends'])
    if not designators:
        raise ValueError('Runway designators missing (ref tag)')
    land_end = a.landing_end if a.landing_end != 'auto' else designators[int(rng.integers(len(designators)))]
    if land_end not in rw['ends']:
        raise ValueError(f'Landing end {land_end} not among {designators}')
    terrain = {**scene['terrain'], 'heights_m': np.asarray(render_terrain(scene)['heights_m'])}
    ground = lambda xy: terrain_heights(terrain, np.asarray(xy))
    D = float(a.duration); ticks = math.ceil((D + .05) * HZ) + 1; times = np.arange(ticks) / HZ

    def pick(cat):
        pool = cats[cat]['models']; ids = sorted(pool); w = np.array([pool[i] for i in ids], float)
        return ids[int(rng.choice(len(ids), p=w / w.sum()))]

    plan = []   # (category, model, operation, track, offset, extra)

    def add(cat, op, track, event_tau, clip_t, extra=None, model=None):
        model = model or pick(cat)
        plan.append(dict(category=cat, model=model, operation=op, track=track, offset=float(event_tau - clip_t), extra=extra or {}))
        if conflicts():
            plan.pop(); return False
        return True

    def footprint(item):
        row = catalog['models'][item['model']]; return 0.5 * max(row['length_m'], row['beam_m'])

    check_t = np.arange(0, D + 1e-9, 1 / cfg['separation']['check_hz'])

    def conflicts():
        if len(plan) < 2:
            return False
        new = plan[-1]; xy_n, h_n, *_ = new['track'].at(check_t + new['offset']); r_n = footprint(new)
        for it in plan[:-1]:
            xy, h, *_ = it['track'].at(check_t + it['offset'])
            close = np.linalg.norm(xy - xy_n, axis=1) < r_n + footprint(it) + cfg['separation']['ground_margin_m']
            vert = np.abs(h - h_n) < cfg['separation']['air_vertical_m']
            if np.any(close & vert):
                return True
        return False

    # parked aircraft at stands nearest the focus (static)
    stands = sorted(ad.stands, key=lambda s: np.linalg.norm(s['points'][-1] - focus))
    used_stands = set()
    for s in stands[:max(0, a.parked) * 2]:
        if sum(1 for p in plan if p['operation'] == 'parked') >= a.parked:
            break
        cat = 'airliner' if rng.random() < 0.6 else ('regional' if rng.random() < 0.5 else 'business')
        if add(cat, 'parked', parked_track(s), 0., 0., dict(stand=s['id'], stand_ref=s['ref'])):
            used_stands.add(s['id'])
    free = [s for s in stands if s['id'] not in used_stands]
    for _ in range(a.pushbacks):
        for attempt in range(10):
            if not free:
                break
            s = free.pop(int(rng.integers(min(6, len(free)))))
            tr = pushback_track(ad, cats['airliner'], s)
            if add('airliner', 'pushback', tr, float(rng.uniform(0, tr.tau[-1] * 0.3)), 0., dict(stand=s['id'])):
                break
    for k in range(a.departures):
        for attempt in range(20):
            cat = ['airliner', 'regional', 'business', 'general_aviation'][int(rng.choice(4, p=[.5, .2, .15, .15]))]
            tr, ev = departure_track(ad, rw, land_end, cats[cat], rng)
            if add(cat, 'departure', tr, ev, D * (a.departure_at if a.departure_at is not None else float(rng.uniform(0.25, 0.45))), dict(runway=rw['ref'], end=land_end)):
                break
    for k in range(a.landings):
        for attempt in range(20):
            cat = ['airliner', 'regional', 'business'][int(rng.choice(3, p=[.6, .25, .15]))]
            tr, ev = landing_track(ad, rw, land_end, cats[cat], rng)
            if add(cat, 'landing', tr, ev, D * (a.landing_at if a.landing_at is not None else float(rng.uniform(0.55, 0.8))), dict(runway=rw['ref'], end=land_end)):
                break
    for k in range(a.taxi):
        for attempt in range(40):
            cat = ['airliner', 'regional', 'business', 'general_aviation'][int(rng.choice(4, p=[.45, .2, .15, .2]))]
            tr, _ = taxi_track(ad, cats[cat], rng, rw, land_end, outbound=bool(rng.random() < 0.6))
            if tr is None:
                continue
            tc, dmin = closest_time(tr, focus)
            if dmin > a.focus_radius:
                continue
            tc = min(max(tc, D * 0.5), tr.tau[-1] - D * 0.5)
            if add(cat, 'taxi', tr, tc, D * float(rng.uniform(0.3, 0.7))):
                break
    pads = list(ad.helipads) or ([ap.mean(axis=0) for ap in ad.aprons] if ad.aprons else [])
    pads = sorted(pads, key=lambda p: np.linalg.norm(p - focus))
    for k in range(a.helicopters):
        for attempt in range(20):
            if not pads:
                break
            pad = pads[int(rng.integers(min(3, len(pads))))] + rng.normal(0, 3 if ad.helipads else 25, 2)
            arrival = bool(k % 2)
            tr, ev = helicopter_track(pad, float(rng.uniform(-math.pi, math.pi)), cats['helicopter'], arrival)
            if add('helicopter', 'helicopter_arrival' if arrival else 'helicopter_departure', tr, ev, D * float(rng.uniform(0.2, 0.6))):
                break
    for k in range(a.overflights):
        for attempt in range(20):
            heli = rng.random() < 0.5; cat = 'helicopter' if heli else 'general_aviation'; p = cats[cat]
            tr, ev = overflight_track(focus, float(rng.uniform(-math.pi, math.pi)), p['transit_height_m'] if heli else p['pattern_height_m'],
                                      p['cruise_speed_mps'] if heli else p['pattern_speed_mps'], float(rng.uniform(-300, 300)))
            if add(cat, 'overflight', tr, ev, D * float(rng.uniform(0.3, 0.7))):
                break
    if not plan:
        raise ValueError('No aircraft operation could be planned')
    if len(plan) > 32:
        plan = plan[:32]

    # ---- poses, profiles, manifest
    actors, results, fleet, flight_models = [], [], [], {}
    for i, it in enumerate(plan):
        visual, profile = resolve(catalog, it['model'], 'aircraft'); row = catalog['models'][it['model']]
        poses = poses_for(it['track'], it['offset'], times, ground, row, cats[it['category']]['gear_clearance_m'], row['length_m'])
        results.append(samples_from_poses(poses))
        ac = create_aircraft(scene['origin']['latitude'], scene['origin']['longitude'], scene['origin']['altitude_m'] + 500., 0.,
                             speed_mps=profile['nominal_speed_mps'], profile=profile)
        try:
            xml, xml_sha = ac.model_xml, ac.model_xml_sha256
        finally:
            ac.close()
        if profile['id'] in flight_models and flight_models[profile['id']]['model_xml_sha256'] != xml_sha:
            raise ValueError('Inconsistent model definitions for one profile')
        flight_models[profile['id']] = dict(profile_id=profile['id'], profile=profile, model_xml_file='flight_models/' + xml_sha + '.xml',
                                            model_xml_sha256=xml_sha, xml=xml)
        aid = f'aircraft_{i:04d}'
        rotor = profile['integration'] == 'rotorcraft_powered_v1'
        actors.append({'id': aid, 'class': 'aircraft', 'visual_model': it['model'], 'fleet_role': 'aircraft',
                       'length_m': visual['length_m'], 'beam_m': visual['beam_m'], 'height_m': visual['height_m'],
                       'flight_profile_id': profile['id'], 'flight_profile': profile, 'flight_model_xml_sha256': xml_sha,
                       'model': 'scripted aerodrome kinematics (tools/prepare_airport_ops_v1.py); flight profile bound for the replay contract only',
                       'visual': 'selected_prepared_asset', 'pose_reference': visual['reference'],
                       'motion_family': 'powered_rotorcraft' if rotor else 'fixed_wing',
                       'airport_operation': it['operation'], 'aircraft_category': cats[it['category']]['label_attribute'],
                       'timeline_offset_s': it['offset'], **{('operation_' + k): v for k, v in it['extra'].items()}})
        fleet.append(dict(actor_id=aid, model_id=it['model']))
    samples = np.stack(results, axis=1)
    if not np.isfinite(samples).all() or abs(samples[:, :, :2]).max() > 100000 or abs(samples[:, :, 2]).max() > 20000 or np.linalg.norm(samples[:, :, 3:6], axis=2).max() > 1000:
        raise ValueError('Fleet state bounds exceeded')
    binary = out / 'fleet.bin'
    binary.write_bytes(struct.pack('<4sIIId', b'TTF1', 1, len(actors), ticks, 1 / HZ) + samples.astype('<f8').tobytes())
    for item in flight_models.values():
        p = out / item['model_xml_file']; p.parent.mkdir(exist_ok=True); p.write_bytes(item.pop('xml'))
    (out / 'flight_profile_library.json').write_bytes(FLIGHT_PROFILES_FILE.read_bytes())
    utc = dt.datetime.fromisoformat(a.utc.replace('Z', '+00:00')).astimezone(dt.timezone.utc).isoformat().replace('+00:00', 'Z')
    tides = scene.get('coastal_tides', {})
    static = a.static_water or not (tides.get('status') == 'ready' and tides.get('samples'))
    ops = {}
    for it in plan:
        ops[it['operation']] = ops.get(it['operation'], 0) + 1
    manifest = dict(schema_version=4, binary_file=str(binary.resolve()), binary_sha256=digest(binary), scene_sha256=digest(scene_path),
                    utc=utc, static_water=bool(static), seed=int(a.seed), duration_s=float(D), clip_duration_s=float(times[-1]), sample_hz=HZ,
                    actors=actors, ships=0, large_ships=0, aircraft=len(actors),
                    coordinate_frame='local ENU metres; quaternion xyzw rotates body FLU into local ENU',
                    visual_catalog_file='data/assets/vehicles/fleet_catalog.json', visual_catalog_sha256=catalog_sha,
                    requested_models=dict(boat=None, large_ship=None, aircraft=plan[0]['model']), aircraft_fleet=fleet,
                    flight_models=list(flight_models.values()), flight_profile_library_sha256=digest(FLIGHT_PROFILES_FILE),
                    flight_profile_library_file='flight_profile_library.json', seakeeping_mode='appearance',
                    audit=dict(passed=True, actors=len(actors), operations=ops, runway=rw['ref'], landing_end=land_end,
                               min_separation_check='horizontal footprint discs + margin at 4 Hz over the clip'),
                    airport_ops=dict(config_file='data/airport_ops/airport_ops_v1.json', config_sha256=digest(CONFIG),
                                     aeroway_file='aeroway_v1.json', aeroway_sha256=digest(aero_file), focus_enu_m=focus.tolist(),
                                     runway=dict(ref=rw['ref'], length_m=rw['length_m'], width_m=rw['width_m'], ends=rw['ends']),
                                     stands=len(ad.stands), holding_positions=len(ad.holds), helipads=len(ad.helipads)),
                    generator_sources={n: digest(ROOT / 'tools' / n) for n in ('prepare_airport_ops_v1.py', 'fleet_assets.py', 'flight_profiles.py')},
                    limitations=['Scripted kinematics with generic category priors; no aerodynamic integration, wind, or ATC procedure model.',
                                 'Meshes have no landing gear: body lowest point placed at a category gear clearance above the rendered terrain.',
                                 'Outside the scene core the ground height is the core terrain edge (clamped).'])
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    (out / 'status.json').write_text(json.dumps({'status': 'complete', 'message': f'Prepared {len(actors)} aircraft'}))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--scene', required=True); p.add_argument('--output', required=True)
    p.add_argument('--duration', type=float, default=20.); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--utc', default='2026-07-15T19:00:00Z'); p.add_argument('--static-water', action='store_true')
    p.add_argument('--focus', type=float, nargs=2, help='ENU point the operations are framed around (default: scene origin)')
    p.add_argument('--focus-radius', type=float, default=700.)
    p.add_argument('--landing-end', default='auto'); p.add_argument('--aeroway', help='Reuse an extracted aeroway_v1.json')
    p.add_argument('--aeroway-radius', type=float, default=2500.)
    p.add_argument('--landing-at', type=float, help='clip fraction of the landing touchdown (default random 0.55-0.8)')
    p.add_argument('--departure-at', type=float, help='clip fraction of the departure lift-off (default random 0.25-0.45)')
    for name, default in [('landings', 1), ('departures', 1), ('taxi', 4), ('pushbacks', 1), ('parked', 8), ('helicopters', 2), ('overflights', 1)]:
        p.add_argument('--' + name, type=int, default=default)
    a = p.parse_args()
    try:
        m = prepare(a)
        print(json.dumps(dict(actors=len(m['actors']), audit=m['audit'], output=str(Path(a.output).resolve()))))
    except Exception as error:
        Path(a.output).mkdir(parents=True, exist_ok=True)
        (Path(a.output) / 'status.json').write_text(json.dumps({'status': 'failed', 'message': str(error)}))
        raise


if __name__ == '__main__':
    main()
