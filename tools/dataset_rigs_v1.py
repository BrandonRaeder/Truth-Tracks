"""MIT. Dataset camera rigs v1: data-driven, collision-checked camera paths for training-data clips.

Rig families (data/dataset/rigs_v1.json) produce version-2 camera paths (keyframes in absolute dataset time, native
TruthCameraPath.cpp; reference evaluator tools/camera_path.py):

  drone_orbit / drone_flyover / drone_descent   30-300 m AGL around a ground-covered point of interest
  aerial_nadir / aerial_oblique                  500-3000 m AGL, aircraft speed, survey / EO camera models
  dashcam                                        roof-front mount on a replayed lane_traffic_v1 vehicle (same TTL1
                                                 schedule + cubic Hermite path evaluation as TrafficCore.h)
  pedestrian                                     handheld at eye height walking the crowd walk graph (step bob / sway)
  cctv                                           static pole camera at a road junction (signalised first)
  skysat_video                                   SkySat-class video stare from orbit (450-475 km), rendered through a
                                                 proxy range on the true line of sight (explicit_only; orbit + proxy
                                                 from tools/satellite_video_v1.py build_plan, post-process
                                                 satellite_video_v1.py post --run)

Every candidate pose (4 Hz along the path) is checked against the rendered scene model of tools/scene_qa_v1.py
(rendered terrain + baked asphalt, water levels, core building prisms, tree crowns): camera under the surface / below
water / inside a building / inside a crown, too close to the surface for the rig, and the 24 x 15 ray occlusion test of
scene_qa_v1.check_cameras (frame fraction blocked within 3 m, solid obstacle in the frame centre within 5 m for
non-nadir rigs). Rejected candidates are resampled (seeded); a rig that finds no valid candidate is reported, never
forced. Nothing is location-specific: all inputs are the scene's own terrain, roads, buildings, lanes and walk graph.

Camera models (data/dataset/camera_models_v1.json): the renderer is a pinhole on a 36 mm-wide virtual sensor, so the
rig's field of view is reproduced by the 36 mm-equivalent focal length; when sensor effects are enabled the render
focal is reduced so that the lens distortion applied offline has no empty corners (tools/sensor_effects_v1.py).
"""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
RIGS = json.loads((ROOT / 'data/dataset/rigs_v1.json').read_text(encoding='utf-8'))['rigs']
CAMERAS = json.loads((ROOT / 'data/dataset/camera_models_v1.json').read_text(encoding='utf-8'))['models']
KEY_HZ = 30.
CHECK_HZ = 4.
TAIL_S = 0.6          # keys extend past the last shutter (native holds the last key anyway)


# ----------------------------------------------------------------------------------------------------------- geometry
def quat(yaw, pitch_down=0., roll=0.):
    """xyzw ENU quaternion of a camera (+X forward, +Y left, +Z up) with heading yaw (rad from east, CCW),
    positive pitch looking down and roll about the forward axis."""
    q = Rotation.from_euler('ZYX', [yaw, pitch_down, roll]).as_quat()
    return [float(x) for x in q / np.linalg.norm(q)]


def look(position, target):
    d = np.asarray(target, float) - np.asarray(position, float); n = np.linalg.norm(d); d = d / n
    return math.atan2(d[1], d[0]), -math.asin(max(-1., min(1., d[2])))


def forward(yaw, pitch_down):
    return np.array([math.cos(pitch_down) * math.cos(yaw), math.cos(pitch_down) * math.sin(yaw), -math.sin(pitch_down)])


def key(t, p, yaw, pitch, roll=0.):
    return dict(t_s=round(float(t), 6), position_enu_m=[round(float(x), 4) for x in p], orientation_xyzw_enu=quat(yaw, pitch, roll))


def unwrap_keys(keys):
    """Shortest-arc continuity of consecutive quaternions (both evaluators take the shortest arc anyway)."""
    prev = None
    for k in keys:
        q = np.array(k['orientation_xyzw_enu'])
        if prev is not None and float(q @ prev) < 0:
            q = -q; k['orientation_xyzw_enu'] = [float(x) for x in q]
        prev = q
    return keys


def times(duration):
    n = int(math.ceil((duration + TAIL_S) * KEY_HZ))
    return np.arange(n + 1) / KEY_HZ


# ----------------------------------------------------------------------------------------------------------- scene
class SceneContext:
    """Lazily loaded rendered-scene model for one scene file."""

    def __init__(self, name, scene_dir=ROOT / 'data/scenes'):
        self.name = name; self.path = Path(scene_dir) / f'{name}.json'
        self.scene = json.loads(self.path.read_text(encoding='utf-8'))
        t = self.scene['terrain']; self.ext = (t['west_m'], t['east_m'], t['south_m'], t['north_m'])
        self._m = self._cov = self._crowns = self._trips = self._walk = self._junctions = None

    @property
    def m(self):
        if self._m is None:
            from scene_qa_v1 import SceneModel
            self._m = SceneModel(self.scene, self.path)
        return self._m

    @property
    def coverage(self):
        if self._cov is None:
            from benchmark_views import Coverage
            try:
                self._cov = Coverage(self.scene)
            except (KeyError, OSError):
                self._cov = lambda e, n: np.ones(np.shape(e))
        return self._cov

    @property
    def crowns(self):
        if self._crowns is None:
            from scene_qa_v1 import crown_grid
            self._crowns = crown_grid(self.m)
        return self._crowns

    def surface(self, xy):
        return self.m.surface(np.asarray(xy, float).reshape(-1, 2))

    def inside(self, xy, margin=0.):
        w, e, s, n = self.ext; x, y = xy[0], xy[1]
        return w + margin < x < e - margin and s + margin < y < n - margin

    def max_top(self, xy, radius):
        """Highest building top / surface within radius of xy (absolute z)."""
        g = self.m.g; x, y = xy
        i0, j0, _ = g.ij([[x - radius, y + radius]]); i1, j1, _ = g.ij([[x + radius, y - radius]])
        bt = self.m.bld_top[i0[0]:i1[0] + 1, j0[0]:j1[0] + 1]; gr = self.m.ground[i0[0]:i1[0] + 1, j0[0]:j1[0] + 1]
        hi = float(np.nanmax(gr)) if np.isfinite(gr).any() else 0.
        if np.isfinite(bt).any():
            hi = max(hi, float(np.nanmax(bt)))
        _, chi = self.crowns; c = chi[i0[0]:i1[0] + 1, j0[0]:j1[0] + 1]
        if np.isfinite(c).any():
            hi = max(hi, float(np.nanmax(c)))
        return hi

    def interest_points(self, rng, n=1, inner=.6):
        """Ground-covered points of interest (detailed ground mask >= 0.6) in the inner part of the core extent."""
        w, e, s, nn = self.ext; cx, cy = (w + e) / 2, (s + nn) / 2; hw, hh = (e - w) / 2 * inner, (nn - s) / 2 * inner
        out = []
        for _ in range(400):
            p = (cx + rng.uniform(-hw, hw), cy + rng.uniform(-hh, hh))
            if float(np.asarray(self.coverage(p[0], p[1]))) >= .6:
                out.append(p)
                if len(out) >= n:
                    break
        return out

    # ---- lane traffic trips (TTL1) and vehicle dimensions
    def trips(self):
        if self._trips is None:
            lt = self.scene.get('lane_traffic_v1') or {}
            self._trips = []
            if lt.get('file') and (ROOT / lt['file']).exists():
                b = (ROOT / lt['file']).read_bytes(); off = 0
                magic, ver, n, ticks, dt = struct.unpack_from('<4sIIId', b, off); off += struct.calcsize('<4sIIId')
                cat = {}
                try:
                    cat = json.loads((ROOT / lt.get('ground_catalog', 'data/assets/vehicles/ground_catalog_v2.json')).read_text(encoding='utf-8'))['models']
                except (OSError, KeyError, ValueError):
                    pass
                rows = lt.get('vehicles') or []
                for i in range(n):
                    m, = struct.unpack_from('<I', b, off); off += 4
                    P = np.frombuffer(b, '<f8', m * 3, off).reshape(m, 3).copy(); off += m * 24
                    SV = np.frombuffer(b, '<f8', ticks * 2, off).reshape(ticks, 2).copy(); off += ticks * 16
                    row = rows[i] if i < len(rows) else {}
                    dims = (cat.get(row.get('model_id')) or {}).get('dimensions_m') or [row.get('length_m', 4.5), row.get('width_m', 1.8), 1.5]
                    self._trips.append(dict(index=i, row=row, path=ExactPath(P), S=SV[:, 0], V=SV[:, 1], dt=dt, dims=dims))
        return self._trips

    # ---- crowd walk graph
    def walk_graph(self):
        if self._walk is None:
            p = ROOT / 'data/crowds' / f'{self.name}_crowd_v1.json'
            self._walk = None
            if p.exists():
                c = json.loads(p.read_text(encoding='utf-8'))
                f = c.get('edge_fields') or ['a', 'b', 'kind']; kinds = {v: k for k, v in (c.get('kinds') or {}).items()}
                ia, ib, ik = f.index('a'), f.index('b'), f.index('kind')
                nodes = np.asarray(c['nodes'], float)[:, :2]
                adj = {}
                for e in c['edges']:
                    adj.setdefault(int(e[ia]), []).append((int(e[ib]), kinds.get(int(e[ik]), str(e[ik]))))
                    adj.setdefault(int(e[ib]), []).append((int(e[ia]), kinds.get(int(e[ik]), str(e[ik]))))
                self._walk = dict(file=p.relative_to(ROOT).as_posix(), nodes=nodes, adj=adj)
        return self._walk

    # ---- road junctions (signalised clusters first, then OSM road graph nodes of degree >= 3)
    def junctions(self):
        if self._junctions is None:
            out = []
            sig = (self.scene.get('lane_traffic_v1') or {}).get('signals') or []
            groups = {}
            for h in sig:
                if 'cluster' in h and h.get('position'):
                    groups.setdefault(h['cluster'], []).append(h['position'][:2])
            for k, pts in sorted(groups.items()):
                out.append(dict(xy=tuple(np.mean(np.asarray(pts, float), 0)), signalised=True, source=f'lane_traffic_v1.signals cluster {k}'))
            count = {}
            skip = ('footway', 'path', 'cycleway', 'steps', 'pedestrian', 'track', 'bridleway', 'corridor', 'service')
            for r in self.scene.get('roads') or []:
                if (r.get('tags') or {}).get('highway') in skip:
                    continue
                pts = r.get('points') or []
                for i, p in enumerate(pts):
                    deg = 1 if i in (0, len(pts) - 1) else 2
                    kxy = (round(p[0]), round(p[1]))
                    c = count.setdefault(kxy, [0, 0]); c[0] += deg; c[1] += 1
            for kxy, (deg, ways) in sorted(count.items()):
                if deg >= 3 and ways >= 2 and not any(math.dist(kxy, j['xy']) < 25 for j in out):
                    out.append(dict(xy=(float(kxy[0]), float(kxy[1])), signalised=False, source='roads graph node degree %d' % deg))
            self._junctions = [j for j in out if self.inside(j['xy'], 40)]
        return self._junctions


class ExactPath:
    """truthtraffic::makeExactPath + Path::at (cubic Hermite through the prepared points, finite-difference tangents)."""

    def __init__(self, P):
        keep = [0]
        for i in range(1, len(P)):
            if np.linalg.norm(P[i] - P[keep[-1]]) > 1e-4:
                keep.append(i)
        self.p = P[keep]; seg = np.linalg.norm(np.diff(self.p, axis=0), axis=1); self.d = np.concatenate([[0], np.cumsum(seg)])
        n = len(self.p); a = np.maximum(np.arange(n) - 1, 0); b = np.minimum(np.arange(n) + 1, n - 1)
        self.t = (self.p[b] - self.p[a]) / (self.d[b] - self.d[a])[:, None]

    @property
    def length(self):
        return float(self.d[-1])

    def at(self, s):
        s = min(max(s, 0.), self.length); i = int(np.searchsorted(self.d, s, side='right')); i = max(1, min(i, len(self.p) - 1)) - 1
        h = self.d[i + 1] - self.d[i]; t = (s - self.d[i]) / h; t2, t3 = t * t, t * t * t
        a, b, u, v = self.p[i], self.p[i + 1], self.t[i] * h, self.t[i + 1] * h
        p = a * (2 * t3 - 3 * t2 + 1) + u * (t3 - 2 * t2 + t) + b * (-2 * t3 + 3 * t2) + v * (t3 - t2)
        der = (a * (6 * t2 - 6 * t) + u * (3 * t2 - 4 * t + 1) + b * (-6 * t2 + 6 * t) + v * (3 * t2 - 2 * t)) / h
        return p, der


def schedule_at(S, V, dt, t):
    """truthtraffic::Path::scheduleAt: cubic Hermite distance between 10 Hz (s, v) states; s < 0 = not in the scene."""
    k = min(max(t / dt, 0.), len(S) - 1.); i = min(int(k), len(S) - 2); u = k - i; a, b = S[i], S[i + 1]
    if a < 0 or b < 0:
        return (a if u < .5 else b), 0.
    va, vb = V[i] * dt, V[i + 1] * dt; u2, u3 = u * u, u * u * u
    s = (2 * u3 - 3 * u2 + 1) * a + (u3 - 2 * u2 + u) * va + (-2 * u3 + 3 * u2) * b + (u3 - u2) * vb
    return min(max(s, min(a, b)), max(a, b)), V[i] + (V[i + 1] - V[i]) * u


# ----------------------------------------------------------------------------------------------------------- checks
def check_pose(ctx, cam, fwd, focal_eq, rig, nadir=False):
    """Issues of one camera pose against the rendered scene model (empty list = valid)."""
    m = ctx.m; g = m.g; issues = []
    xy = np.asarray(cam[:2], float)[None]
    clear = RIGS[rig].get('min_clearance_m', 1.)
    if not (g.west < cam[0] < g.east and g.south < cam[1] < g.north):
        if RIGS[rig]['family'] != 'aerial':
            issues.append('outside_scene')
        return issues
    sup = float(m.surface(xy)[0]); lv = float(g.at(m.level, xy)[0])
    if math.isfinite(lv) and cam[2] < lv + .3:
        issues.append('below_water')
    if cam[2] < sup + clear:
        issues.append(f'clearance<{clear}m')
    bi = int(g.at(m.bld_id, xy, 0)[0])
    if bi and m.bld[bi - 1]['base'] - .5 < cam[2] < m.bld[bi - 1]['top'] + max(.5, min(clear, 3.)):
        issues.append('in_building')
    clo, chi = ctx.crowns
    if float(g.at(clo, xy, np.inf)[0]) - .2 <= cam[2] <= float(g.at(chi, xy, -np.inf)[0]) + .2:
        issues.append('in_crown')
    # 24 x 15 ray grid, scene_qa_v1.check_cameras
    up0 = np.array([0, 0, 1.]) if abs(fwd[2]) < .99 else np.array([0, 1., 0])
    right = np.cross(fwd, up0); right /= np.linalg.norm(right); up = np.cross(right, fwd)
    tx, ty = 18 / focal_eq, 11.25 / focal_eq
    U, Vv = np.meshgrid(np.linspace(-tx, tx, 24), np.linspace(-ty, ty, 15))
    dirs = fwd[None, :] + U.reshape(-1, 1) * right[None, :] + Vv.reshape(-1, 1) * up[None, :]
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    steps = np.concatenate([np.arange(.25, 3.01, .25), np.arange(3.5, 12.01, .5)])
    pts = (np.asarray(cam, float)[None, None, :] + dirs[:, None, :] * steps[None, :, None]).reshape(-1, 3)
    gz = m.surface(pts[:, :2]); bt = g.at(m.bld_top, pts[:, :2]); bb = g.at(m.bld_base, pts[:, :2])
    cl = g.at(clo, pts[:, :2], np.inf); ch = g.at(chi, pts[:, :2], -np.inf)
    solid = (pts[:, 2] < gz) | (np.isfinite(bt) & (pts[:, 2] <= bt) & (pts[:, 2] >= bb - 1))
    foliage = (pts[:, 2] >= cl) & (pts[:, 2] <= ch)

    def first(h):
        h = h.reshape(len(dirs), len(steps)); return np.where(h.any(1), steps[np.argmax(h, 1)], np.inf)
    f_all, f_solid = first(solid | foliage), first(solid)
    occ3 = float((f_all <= 3.).mean()); occ3s = float((f_solid <= 3.).mean())
    centre_s = float(np.median(f_solid.reshape(15, 24)[6:9, 10:14])); centre = float(np.median(f_all.reshape(15, 24)[6:9, 10:14]))
    if occ3 > .15 or occ3s > .05:
        issues.append(f'occluded_3m={occ3:.2f}')
    if not nadir and (centre_s < 5. or centre < 2.5):
        issues.append(f'facing_obstacle={min(centre, centre_s):.1f}m')
    return issues


def check_path(ctx, keys, focal_eq, rig, duration, nadir=False):
    from camera_path import pose_at
    path = dict(version=2, keys=keys); bad = []
    for t in np.arange(0., duration + 1e-9, 1. / CHECK_HZ):
        p, r = pose_at(path, float(t)); fwd = r.apply([1., 0, 0])
        iss = check_pose(ctx, p, fwd, focal_eq, rig, nadir)
        if iss:
            bad.append(dict(t_s=round(float(t), 2), issues=iss))
    return bad


# ----------------------------------------------------------------------------------------------------------- optics
def choose_camera(rig, rng, effects):
    name = RIGS[rig]['camera_models'][int(rng.integers(len(RIGS[rig]['camera_models'])))]
    c = CAMERAS[name]; f = float(rng.uniform(*c['focal_mm'])); eq = f * 36. / c['sensor_width_mm']
    margin = 1.
    if effects and effects.get('distortion'):
        margin = distortion_margin(c['distortion'], eq, 16 / 9)
    render_eq = max(10., min(200., eq / margin))
    return dict(model=name, kind=c['kind'], sensor_width_mm=c['sensor_width_mm'], sensor_height_mm=c['sensor_height_mm'], focal_mm=round(f, 3),
                focal_mm_equiv_36=round(eq, 3), render_focal_mm_equiv_36=round(render_eq, 3),
                hfov_deg=round(math.degrees(2 * math.atan(18 / eq)), 2), render_hfov_deg=round(math.degrees(2 * math.atan(18 / render_eq)), 2))


def distortion_margin(dist, focal_eq, aspect):
    """Ratio undistorted/distorted normalised radius at the image corner (>= 1 for barrel), so the pinhole render covers it."""
    k1, k2 = dist.get('k1', 0.), dist.get('k2', 0.)
    rd = math.hypot(18 / focal_eq, 18 / focal_eq / aspect)
    ru = rd
    for _ in range(60):   # solve ru (1 + k1 ru^2 + k2 ru^4) = rd
        f = ru * (1 + k1 * ru ** 2 + k2 * ru ** 4) - rd; df = 1 + 3 * k1 * ru ** 2 + 5 * k2 * ru ** 4
        ru = max(1e-6, ru - f / max(df, 1e-3))
    return max(1., ru / rd * 1.01)


# ----------------------------------------------------------------------------------------------------------- rigs
def _ground(ctx, xy):
    return float(ctx.surface(xy)[0])


def rig_drone_orbit(ctx, rng, duration, cfg):
    c = ctx.interest_points(rng)
    if not c:
        return None
    c = np.array(c[0]); R = rng.uniform(*cfg['radius_m']); v = rng.uniform(*cfg['speed_mps']); direction = rng.choice([-1., 1.])
    gz = _ground(ctx, c); top = ctx.max_top(c, R + 25) - gz
    h = max(rng.uniform(*cfg['agl_m']), top + 20.)
    if h > cfg['agl_m'][1] * 1.2:
        return None
    w = direction * v / R; ph = rng.uniform(0, 2 * math.pi); target = np.array([c[0], c[1], gz + 1.])
    keys = []
    for t in times(duration):
        a = ph + w * t; p = np.array([c[0] + R * math.cos(a), c[1] + R * math.sin(a), gz + h])
        yaw, pitch = look(p, target); keys.append(key(t, p, yaw, pitch))
    return dict(keys=keys, focus_m=math.hypot(R, h), params=dict(centre=c.round(2).tolist(), radius_m=round(R, 1), agl_m=round(h, 1), speed_mps=round(v, 2)))


def rig_drone_flyover(ctx, rng, duration, cfg):
    c = ctx.interest_points(rng)
    if not c:
        return None
    c = np.array(c[0]); th = rng.uniform(0, 2 * math.pi); v = rng.uniform(*cfg['speed_mps']); L = v * (duration + TAIL_S)
    d = np.array([math.cos(th), math.sin(th)]); s0 = c - d * L / 2
    pitch = math.radians(rng.uniform(*cfg['gimbal_pitch_deg']))
    line = [s0 + d * x for x in np.linspace(0, L, 12)]
    top = max(ctx.max_top(p, 30) for p in line) - _ground(ctx, c)
    h = max(rng.uniform(*cfg['agl_m']), top + 20.); z = _ground(ctx, c) + h
    keys = [key(t, [*(s0 + d * v * t), z], th, pitch) for t in times(duration)]
    return dict(keys=keys, focus_m=h / max(math.sin(pitch), .2), params=dict(start=s0.round(2).tolist(), heading_deg=round(math.degrees(th), 1), agl_m=round(h, 1),
                                                                           speed_mps=round(v, 2), gimbal_pitch_deg=round(math.degrees(pitch), 1)))


def rig_drone_descent(ctx, rng, duration, cfg):
    c = ctx.interest_points(rng)
    if not c:
        return None
    c = np.array(c[0]); gz = _ground(ctx, c); th = rng.uniform(0, 2 * math.pi); d = np.array([math.cos(th), math.sin(th)])
    r0 = rng.uniform(*cfg['standoff_m']); r1 = r0 * rng.uniform(.6, .85)
    h0 = rng.uniform(*cfg['start_agl_m']); top = ctx.max_top(c, r0 + 20) - gz; h1 = max(rng.uniform(*cfg['end_agl_m']), top + 15.)
    if h1 >= h0:
        return None
    target = np.array([c[0], c[1], gz + 1.]); T = duration + TAIL_S
    keys = []
    for t in times(duration):
        u = t / T; u = u * u * (3 - 2 * u)   # ease in/out
        r = r0 + (r1 - r0) * u; p = np.array([*(c - d * r), gz + h0 + (h1 - h0) * u])
        yaw, pitch = look(p, target); keys.append(key(t, p, yaw, pitch))
    return dict(keys=keys, focus_m=math.hypot(r1, h1), params=dict(centre=c.round(2).tolist(), start_agl_m=round(h0, 1), end_agl_m=round(h1, 1),
                                                                  standoff_m=[round(r0, 1), round(r1, 1)]))


def rig_aerial_nadir(ctx, rng, duration, cfg):
    c = ctx.interest_points(rng, inner=.3)
    if not c:
        return None
    c = np.array(c[0]); gz = _ground(ctx, c); H = rng.uniform(*cfg['agl_m']); v = rng.uniform(*cfg['speed_mps']); th = rng.uniform(0, 2 * math.pi)
    d = np.array([math.cos(th), math.sin(th)]); s0 = c - d * v * duration / 2
    pitch = math.radians(89.5)
    keys = [key(t, [*(s0 + d * v * t), gz + H], th, pitch) for t in times(duration)]
    return dict(keys=keys, focus_m=H, params=dict(centre=c.round(2).tolist(), agl_m=round(H, 1), speed_mps=round(v, 2), heading_deg=round(math.degrees(th), 1)))


def rig_aerial_oblique(ctx, rng, duration, cfg):
    c = ctx.interest_points(rng, inner=.4)
    if not c:
        return None
    c = np.array(c[0]); gz = _ground(ctx, c); H = rng.uniform(*cfg['agl_m']); v = rng.uniform(*cfg['speed_mps'])
    pitch = math.radians(rng.uniform(*cfg['view_pitch_deg'])); az = rng.uniform(0, 2 * math.pi)   # view azimuth
    back = H / math.tan(pitch); view = np.array([math.cos(az), math.sin(az)]); side = np.array([-view[1], view[0]]) * rng.choice([-1., 1.])
    mid = c - view * back; s0 = mid - side * v * duration / 2
    keys = []
    for t in times(duration):
        p = np.array([*(s0 + side * v * t), gz + H]); tgt = np.array([*(c + side * v * (t - duration / 2)), gz])
        yaw, pt = look(p, tgt); keys.append(key(t, p, yaw, pt))
    return dict(keys=keys, focus_m=H / math.sin(pitch), params=dict(target=c.round(2).tolist(), agl_m=round(H, 1), view_pitch_deg=round(math.degrees(pitch), 1),
                                                                    speed_mps=round(v, 2)))


def rig_dashcam(ctx, rng, duration, cfg, t0=None):
    trips = ctx.trips()
    if not trips:
        return None
    lt = ctx.scene['lane_traffic_v1']; span = float(lt.get('duration_s', 150.)); T = duration + TAIL_S
    order = rng.permutation(len(trips))
    for idx in order[:300]:
        tr = trips[int(idx)]; row = tr['row']
        if row.get('parked') or row.get('class') not in cfg['vehicle_classes']:
            continue
        S = tr['S']; act = np.flatnonzero(S >= 0)
        if len(act) < 2:
            continue
        # the recording starts at schedule time 0 (native PlaceLaneTrafficVehicles), so the trip must be in the scene
        # for the whole clip from t = 0
        a0, a1 = act[0] * tr['dt'], act[-1] * tr['dt']
        start = 0. if t0 is None else t0
        if a0 > start or a1 < start + T + .5 or start + T > span:
            continue
        s_a, _ = schedule_at(S, tr['V'], tr['dt'], start); s_b, _ = schedule_at(S, tr['V'], tr['dt'], start + duration)
        if s_a < 0 or s_b < 0 or (s_b - s_a) / duration < cfg['min_mean_speed_mps']:
            continue
        L, W, Hh = tr['dims'][:3]; pitch_cam = math.radians(rng.uniform(*cfg['pitch_down_deg']))
        keys = []; ok = True
        for t in times(duration):
            s, _ = schedule_at(S, tr['V'], tr['dt'], start + t)
            if s < 0:
                ok = False; break
            p, der = tr['path'].at(s); fwd = der / max(np.linalg.norm(der), 1e-9)
            pos = p + fwd * (.15 * L)
            z = max(float(pos[2]), _ground(ctx, pos[:2])) + Hh + .12
            yaw = math.atan2(fwd[1], fwd[0]); grade = -math.asin(max(-1., min(1., fwd[2])))
            keys.append(key(t, [pos[0], pos[1], z], yaw, grade + pitch_cam))
        if not ok or not ctx.inside(keys[0]['position_enu_m'], 30) or not ctx.inside(keys[-1]['position_enu_m'], 30):
            continue
        return dict(keys=keys, focus_m=20., time_offset_s=round(start, 3),
                    params=dict(vehicle=row.get('id'), vehicle_index=tr['index'], model_id=row.get('model_id'), vehicle_class=row.get('class'),
                                vehicle_dims_m=[round(x, 3) for x in tr['dims'][:3]], schedule_start_s=round(start, 3), mean_speed_mps=round((s_b - s_a) / duration, 2),
                                mount='roof front: +0.15 L ahead of the body centre, vehicle height + 0.12 m above max(path z, rendered road)'))
    return None


def rig_pedestrian(ctx, rng, duration, cfg):
    wg = ctx.walk_graph()
    if not wg:
        return None
    nodes, adj = wg['nodes'], wg['adj']; kinds = set(cfg['edge_kinds'])
    v = rng.uniform(*cfg['speed_mps']); need = v * (duration + TAIL_S) + 6.
    cand = [i for i in adj if ctx.inside(nodes[i], 60) and any(k in kinds for _, k in adj[i])]
    if not cand:
        return None
    for _ in range(60):
        n0 = int(cand[int(rng.integers(len(cand)))]); pts = [nodes[n0]]; prev = None; cur = n0; total = 0.
        for _ in range(200):
            opts = [(b, k) for b, k in adj.get(cur, []) if k in kinds and b != prev]
            if not opts:
                break
            if len(pts) >= 2:   # prefer continuing straight
                h = pts[-1] - pts[-2]; h = h / max(np.linalg.norm(h), 1e-9)
                sc = [float(np.dot(h, (nodes[b] - nodes[cur]) / max(np.linalg.norm(nodes[b] - nodes[cur]), 1e-9))) for b, _ in opts]
                w = np.exp(3 * np.array(sc)); b = opts[int(rng.choice(len(opts), p=w / w.sum()))][0]
            else:
                b = opts[int(rng.integers(len(opts)))][0]
            total += float(np.linalg.norm(nodes[b] - nodes[cur])); pts.append(nodes[b]); prev, cur = cur, b
            if total >= need:
                break
        if total < need:
            continue
        P = np.asarray(pts); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); D = np.concatenate([[0], np.cumsum(seg)])
        # smooth the polyline corners (4 m window) so the walker does not snap at graph nodes
        sd = np.arange(0, D[-1], .5); xy = np.column_stack([np.interp(sd, D, P[:, 0]), np.interp(sd, D, P[:, 1])])
        k = 8; ker = np.ones(2 * k + 1) / (2 * k + 1)
        pad = np.pad(xy, ((k, k), (0, 0)), mode='edge'); xy = np.column_stack([np.convolve(pad[:, 0], ker, 'valid'), np.convolve(pad[:, 1], ker, 'valid')])
        def at(s): return np.array([np.interp(s, sd, xy[:, 0]), np.interp(s, sd, xy[:, 1])])
        eye = rng.uniform(*cfg['eye_m']); f = rng.uniform(*cfg['step_hz']); ph = rng.uniform(0, 2 * math.pi)
        pitch0 = math.radians(rng.uniform(*cfg['pitch_down_deg'])); lateral = rng.uniform(-.3, .3)
        keys = []
        for t in times(duration):
            s = v * t + 1.; p = at(s); ahead = at(s + 4.) - p; yaw = math.atan2(ahead[1], ahead[0])
            nrm = np.array([-math.sin(yaw), math.cos(yaw)]); p = p + nrm * lateral
            z = _ground(ctx, p) + eye + cfg['bob_m'] * math.sin(2 * math.pi * f * t + ph)
            yaw += math.radians(1.5) * math.sin(math.pi * f * t + ph); pitch = pitch0 + math.radians(.6) * math.sin(2 * math.pi * f * t + ph + 1.)
            roll = math.radians(1.) * math.sin(math.pi * f * t + ph + .5)
            keys.append(key(t, [p[0], p[1], z], yaw, pitch, roll))
        return dict(keys=keys, focus_m=10., params=dict(walk_graph=wg['file'], start_node=n0, speed_mps=round(v, 2), eye_m=round(eye, 3), step_hz=round(f, 2),
                                                       lateral_offset_m=round(lateral, 2)))
    return None


def rig_cctv(ctx, rng, duration, cfg):
    js = ctx.junctions()
    if not js:
        return None
    sig = [j for j in js if j['signalised']]; pool = sig if sig and rng.uniform() < .8 else js
    m = ctx.m
    for _ in range(40):
        j = pool[int(rng.integers(len(pool)))]; J = np.array(j['xy']); gz = _ground(ctx, J)
        for az in rng.permutation(16) * (2 * math.pi / 16):
            d = rng.uniform(*cfg['standoff_m']); h = rng.uniform(*cfg['height_m'])
            xy = J + d * np.array([math.cos(az), math.sin(az)])
            if not ctx.inside(xy, 20) or bool(m.g.at(m.asphalt, xy[None])[0]) or m.in_building(xy[None], 0.)[0] >= 0:
                continue
            base = _ground(ctx, xy); p = np.array([xy[0], xy[1], base + h]); tgt = np.array([J[0], J[1], gz])
            # line of sight to the junction: building prisms / terrain along the segment
            seg = p[None] + (tgt - p)[None] * np.linspace(.05, .95, 40)[:, None]
            bt = m.g.at(m.bld_top, seg[:, :2]); blocked = (np.isfinite(bt) & (seg[:, 2] <= bt)) | (seg[:, 2] < m.surface(seg[:, :2]))
            if blocked.any():
                continue
            yaw, pitch = look(p, tgt)
            keys = [key(0., p, yaw, pitch), key(duration + TAIL_S, p, yaw, pitch)]
            return dict(keys=keys, focus_m=float(np.linalg.norm(tgt - p)), params=dict(junction=[round(J[0], 2), round(J[1], 2)], junction_source=j['source'],
                                                                                 signalised=j['signalised'], pole_height_m=round(h, 2), standoff_m=round(d, 2)))
    return None


# ----------------------------------------------------------------------------------------------------------- spaceborne
# SkySat-class video stare (docs/DATASET_PIPELINE_V1.md "SkySat video rig"). ONE implementation: the orbit, the stare and
# the range-scaled proxy camera come from tools/satellite_video_v1.py build_plan (also used by the demo runner and the
# track exporter). The renderer cannot draw the scene from hundreds of km (core vegetation fades from 3.5 km camera
# distance, TruthVegetation.cpp), so the render camera sits on the true line of sight at a proxy range with a fixed
# focal that reproduces the true pixel footprint (ifov x true slant range). This rig only samples the free parameters
# (altitude, off-nadir, look azimuth, pass direction), picks the target and sizes the proxy so that the footprint
# corners stay inside proxy_max_corner_distance_m; the plan document travels in the camera path ('satellite_plan') and
# `satellite_video_v1.py post --run <run>` turns the rendered clip into PAN video + satellite track products.


def pinhole_corners(cam, fwd, up, tan_h, tan_v, z=0.):
    """Ground (plane z) intersections of the four image-corner rays of a pinhole (half-angle tangents tan_h, tan_v)."""
    left = np.cross(up, fwd); out = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        d = fwd + sx * tan_h * (-left) + sy * tan_v * up
        s = (z - cam[2]) / d[2]; out.append(cam + s * d)
    return np.array(out)


def relief_displacement(cam, p, h):
    """Ground-plane displacement (vector, m) of the top of a vertical object of height h standing at ground point p, as
    seen from cam (projection of the top along the viewing ray onto the base plane)."""
    return h * (p[:2] - cam[:2]) / (cam[2] - p[2] - h)


def _plan_corners(plan, path, k):
    """Ground footprint corners of plan key k (proxy camera, render focal)."""
    W, H = plan['frame_px']; f = plan['focal_px']; key_ = path['keys'][k]
    Rm = Rotation.from_quat(key_['orientation_xyzw_enu']).as_matrix(); cam = np.asarray(key_['position_enu_m'])
    return cam, pinhole_corners(cam, Rm[:, 0], Rm[:, 2], W / 2 / f, H / 2 / f, plan['target_enu_m'][2])


def rig_skysat_video(ctx, rng, duration, cfg):
    import satellite_video_v1 as SV
    alt = rng.uniform(*cfg['altitude_km']) * 1e3; off_nadir = float(rng.uniform(*cfg['off_nadir_deg']))
    look_az = float(rng.uniform(0, 360)); pass_dir = 'ascending' if rng.uniform() < .5 else 'descending'
    fps = float(cfg.get('key_hz', KEY_HZ)); dur = duration + TAIL_S
    lat = float(ctx.scene['origin']['latitude'])
    if abs(math.cos(math.radians(SV.sso_inclination(alt))) / math.cos(math.radians(lat))) > .999:
        return None     # the sun-synchronous ground track does not reach this latitude

    def make(c, focal):
        return SV.build_plan(ctx.name, (float(c[0]), float(c[1])), float(_ground(ctx, c)), utc='2026-06-21T12:00:00Z', off_nadir=off_nadir,
                             look_azimuth=look_az, pass_dir=pass_dir, duration=dur, fps=fps, proxy_focal_mm=focal, altitude_m=alt,
                             scene=ctx.scene, generator='tools/dataset_rigs_v1.py (satellite_video_v1.build_plan)')
    # ---- target: ground-covered point whose footprint holds the most moving lane-traffic vehicles at mid-clip
    w, e_, s_, n_ = ctx.ext; cx, cy = (w + e_) / 2, (s_ + n_) / 2
    path0, plan0 = make((cx, cy), 200.)
    mid = len(path0['keys']) // 2
    fp_rel = _plan_corners(plan0, path0, mid)[1][:, :2] - [cx, cy]
    t_mid = duration / 2; veh = []
    for tr in ctx.trips():
        if tr['row'].get('parked'):
            continue
        s, v = schedule_at(tr['S'], tr['V'], tr['dt'], t_mid)
        if s >= 0 and v > 1.:
            veh.append(tr['path'].at(s)[0][:2])
    veh = np.asarray(veh).reshape(-1, 2)
    from matplotlib.path import Path as MPath
    best = None
    for _ in range(int(cfg.get('target_candidates', 60))):
        c = np.array([cx + rng.uniform(-.25, .25) * (e_ - w), cy + rng.uniform(-.25, .25) * (n_ - s_)])
        if float(np.asarray(ctx.coverage(c[0], c[1]))) < .6:
            continue
        inside = MPath(fp_rel + c).contains_points(veh).sum() if len(veh) else 0
        near = int((np.linalg.norm(veh - c, axis=1) < 250).sum()) if len(veh) else 0
        score = inside + .5 * near - .002 * float(np.linalg.norm(c - [cx, cy]))
        if best is None or score > best[0]:
            best = (score, c, int(inside))
    if best is None:
        return None
    c = best[1]
    # ---- proxy: longest render focal (most orthographic) whose footprint corners stay within the vegetation draw distance
    focal = 200.; path = plan = None
    for _ in range(6):
        path, plan = make(c, focal)
        worst = max(float(np.max(np.linalg.norm(cr - cam, axis=1))) for cam, cr in (_plan_corners(plan, path, k) for k in (0, mid, len(path['keys']) - 1)))
        if worst <= cfg['proxy_max_corner_distance_m']:
            break
        focal = focal * cfg['proxy_max_corner_distance_m'] / worst * .99
    if not 10. <= focal <= 200. or worst > cfg['proxy_max_corner_distance_m']:
        return None
    fr = plan['frames']; fm = fr[mid]; gsd = fm['gsd_m']; T = np.asarray(plan['target_enu_m'])
    # ---- residual perspective (relief) error of the proxy at mid-clip: true camera = target + unit LOS x true range
    cam_mid, fp = _plan_corners(plan, path, mid)
    u = (cam_mid - T) / np.linalg.norm(cam_mid - T); true_cam = T + u * fm['slant_range_m']; hb = cfg.get('relief_check_height_m', 50.)
    pts = np.vstack([fp, (fp + np.roll(fp, -1, 0)) / 2, [T]])
    err = [float(np.linalg.norm(relief_displacement(cam_mid, q_, hb) - relief_displacement(true_cam, q_, hb))) for q_ in pts]
    width = (np.linalg.norm(fp[1] - fp[0]) + np.linalg.norm(fp[2] - fp[3])) / 2; height = (np.linalg.norm(fp[3] - fp[0]) + np.linalg.norm(fp[2] - fp[1])) / 2
    proxy = dict(plan['proxy'], render_focal_mm_equiv_36=round(plan['render_focal_mm_36'], 4),
                 relief_error=dict(object_height_m=hb, points='4 corners, 4 edge midpoints, target of the mid-clip footprint',
                                   max_error_m=round(max(err), 3), max_error_px=round(max(err) / gsd, 2), centre_error_m=round(err[8], 4)))
    params = dict(altitude_km=round(alt / 1e3, 3), inclination_deg=round(plan['orbit']['inclination_deg'], 3), pass_direction=pass_dir,
                  off_nadir_mid_deg=round(fm['off_nadir_deg'], 3), look_azimuth_mid_deg=round(fm['look_azimuth_deg'], 2),
                  satellite_elevation_mid_deg=round(fm['sat_elevation_deg'], 3), slant_range_mid_km=round(fm['slant_range_m'] / 1e3, 2),
                  target_enu_m=[round(float(x), 2) for x in T], target_vehicles_in_footprint=best[2], frame_px=plan['frame_px'],
                  footprint_mid_m=[round(float(width), 1), round(float(height), 1)], gsd_mid_m=round(gsd, 4), proxy=proxy)
    eq = plan['render_focal_mm_36']
    camera = dict(focal_mm=3600., render_focal_mm_equiv_36=round(eq, 4), render_hfov_deg=round(math.degrees(2 * math.atan(18 / eq)), 4),
                  hfov_deg=round(math.degrees(2 * plan['frame_px'][0] / 2 * plan['ifov_rad']), 5))
    return dict(keys=path['keys'], focus_m=plan['proxy']['range_mid_m'], params=params, camera=camera,
                path_extra=dict(satellite_plan=plan, postprocess='tools/satellite_video_v1.py post --run <run>'))


GENERATORS = dict(drone_orbit=rig_drone_orbit, drone_flyover=rig_drone_flyover, drone_descent=rig_drone_descent, aerial_nadir=rig_aerial_nadir,
                  aerial_oblique=rig_aerial_oblique, dashcam=rig_dashcam, pedestrian=rig_pedestrian, cctv=rig_cctv, skysat_video=rig_skysat_video)


def available(ctx, rig):
    req = RIGS[rig].get('requires')
    if req == 'lane_traffic_v1':
        return bool((ctx.scene.get('lane_traffic_v1') or {}).get('file'))
    if req == 'crowd_walk_graph':
        return (ROOT / 'data/crowds' / f'{ctx.name}_crowd_v1.json').exists()
    if req == 'road_junction':
        return bool(ctx.junctions())
    return True


def generate(ctx, rig, seed, duration, effects=None, attempts=25):
    """Seeded, collision-checked camera path for one clip, or dict(failed=...) after `attempts` rejected candidates."""
    rng = np.random.default_rng(seed); cfg = RIGS[rig]; rejected = []
    for attempt in range(attempts):
        cam = choose_camera(rig, rng, effects)
        cand = GENERATORS[rig](ctx, rng, duration, cfg)
        if cand is None:
            rejected.append(dict(attempt=attempt, reason='no candidate')); continue
        keys = unwrap_keys(cand['keys'])
        if cand.get('camera'):   # rigs whose render optics follow from the geometry (spaceborne proxy range)
            cam.update(cand['camera'])
        bad = check_path(ctx, keys, cam['render_focal_mm_equiv_36'], rig, duration, nadir=rig in ('aerial_nadir', 'skysat_video'))
        if bad:
            rejected.append(dict(attempt=attempt, reason=bad[0]['issues'], at_s=bad[0]['t_s'], bad_samples=len(bad))); continue
        path = dict(version=2, rig=rig, generator='tools/dataset_rigs_v1.py', seed=int(seed), duration_s=duration, key_hz=KEY_HZ, keys=keys)
        path.update(cand.get('path_extra') or {})
        return dict(path=path, camera=cam, focus_m=round(float(cand['focus_m']), 3), params=cand['params'], time_offset_s=cand.get('time_offset_s'),
                    attempts=attempt + 1, rejected=rejected[-5:], checks=dict(samples=int(duration * CHECK_HZ) + 1, hz=CHECK_HZ, issues=0))
    return dict(failed=True, attempts=attempts, rejected=rejected[-8:])


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Generate one rig camera path (debug).'); ap.add_argument('scene'); ap.add_argument('rig', choices=sorted(GENERATORS))
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--duration', type=float, default=3.); ap.add_argument('--out')
    a = ap.parse_args(); ctx = SceneContext(a.scene); r = generate(ctx, a.rig, a.seed, a.duration)
    if a.out and not r.get('failed'):
        Path(a.out).write_text(json.dumps(r['path'], indent=1) + '\n')
    print(json.dumps({k: v for k, v in r.items() if k != 'path'}, indent=1))
