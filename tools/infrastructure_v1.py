"""MIT. Infrastructure v1 core: shared output model, geometry, environment sampling, imagery colour and OSM parsing for the
generative large-structure system (bridges, railways, power lines, piers, dams, turbines, masts, ...).

Everything is derived from OSM tags + geometry, the scene DEM / water / roads and the scene imagery; nothing is keyed to
a place. Structure generators live in tools/infra_bridges_v1.py, infra_rail_v1.py, infra_power_v1.py, infra_misc_v1.py;
tools/prepare_infrastructure_v1.py runs them on a scene and writes the scene key `infrastructure_v1` (docs/INFRASTRUCTURE_V1.md).

Output model (one binary per scene, TIF1, read by Source/TruthTracks/TruthInfrastructure.cpp):
  * instance groups: Nanite kit part (tools/infrastructure_kit_v1.py) x material role x label class; per instance an ENU
    position (f64), ENU rotation quaternion, scale and 8 custom floats (linear rgb, roughness, metallic, emissive, grime,
    structure id). The structure id is the label instance group (TruthLabels: component tag tt_igroup).
  * procedural layers: unique swept / extruded geometry (deck bodies, road tops on decks, ballast beds, embankments,
    breakwaters, dams, cliff faces ...) per role x class x structure; vertex colour = sqrt(linear albedo), alpha = grime.
  * road integration: road_surfaces triangles replaced by bridge decks (hidden natively), deck centrelines for the lane
    path height remap and ContactRoad, building records taken over by bridge supports.
"""
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

SCHEMA = 1
# label classes (data/labels/labels_v1.json ids; new ones added by infrastructure v1)
CLASSES = ('bridge', 'railway_track', 'power_tower', 'railway_mast', 'wind_turbine', 'tower_mast', 'lighthouse', 'crane', 'dam',
           'pier', 'tunnel_portal', 'cliff', 'aerialway', 'railway_equipment', 'railway_platform', 'overhead_wire', 'street_light',
           'road', 'road_marking', 'sidewalk', 'train', 'chimney', 'guard_rail')
# material roles -> native material instance (/Game/InfrastructureV1/MI_INF_<Role>), default roughness / metallic
ROLES = {
    'paint': (.42, .25), 'concrete': (.88, 0.), 'galv': (.5, .35), 'weathering': (.75, .3), 'timber': (.82, 0.), 'cable': (.5, .35),
    'steel': (.35, .85), 'ceramic': (.25, 0.), 'lens': (.3, 0.), 'glass': (.08, 0.), 'rubber': (.9, 0.), 'ballast': (.95, 0.),
    'rock': (.9, 0.), 'asphalt': (.9, 0.), 'paint_white': (.6, 0.), 'paint_yellow': (.6, 0.), 'sidewalk': (.88, 0.), 'earth': (.95, 0.),
    'masonry': (.85, 0.), 'stay': (.35, .1), 'water': (.05, 0.),
}
# default linear albedo per role (used when imagery gives no reliable colour)
ROLE_RGB = {
    'paint': (.30, .32, .33), 'concrete': (.42, .41, .38), 'galv': (.55, .56, .57), 'weathering': (.20, .10, .06), 'timber': (.21, .14, .08),
    'cable': (.05, .05, .055), 'steel': (.40, .40, .41), 'ceramic': (.30, .18, .10), 'lens': (1., .85, .6), 'glass': (.05, .06, .06),
    'rubber': (.02, .02, .02), 'ballast': (.30, .28, .25), 'rock': (.25, .23, .20), 'asphalt': (.06, .06, .065), 'paint_white': (.72, .72, .70),
    'paint_yellow': (.70, .48, .05), 'sidewalk': (.40, .39, .36), 'earth': (.20, .17, .12), 'masonry': (.45, .40, .33), 'stay': (.70, .70, .68),
    'water': (.02, .04, .05),
}


# ------------------------------------------------------------------ geometry
def unit(v):
    v = np.asarray(v, float); n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-12, n, 1.)


def frame_x(d, up=(0., 0., 1.)):
    """Right-handed rotation whose local +x is d, local +z as close to `up` as possible (columns ex, ey, ez)."""
    ex = unit(d)
    u = np.asarray(up, float)
    if abs(ex @ unit(u)) > .995:
        u = np.array([1., 0., 0.]) if abs(ex[0]) < .9 else np.array([0., 1., 0.])
    ez = unit(u - ex * (u @ ex)); ey = np.cross(ez, ex)
    return np.column_stack((ex, ey, ez))


def yaw_frame(heading):
    c, s = math.cos(heading), math.sin(heading)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def quat(R):
    """(x, y, z, w) of a proper rotation matrix."""
    m = R; t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.) * 2; w = .25 * s; x = (m[2, 1] - m[1, 2]) / s; y = (m[0, 2] - m[2, 0]) / s; z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1. + m[0, 0] - m[1, 1] - m[2, 2]) * 2; w = (m[2, 1] - m[1, 2]) / s; x = .25 * s; y = (m[0, 1] + m[1, 0]) / s; z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1. + m[1, 1] - m[0, 0] - m[2, 2]) * 2; w = (m[0, 2] - m[2, 0]) / s; x = (m[0, 1] + m[1, 0]) / s; y = .25 * s; z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1. + m[2, 2] - m[0, 0] - m[1, 1]) * 2; w = (m[1, 0] - m[0, 1]) / s; x = (m[0, 2] + m[2, 0]) / s; y = (m[1, 2] + m[2, 1]) / s; z = .25 * s
    q = np.array([x, y, z, w]); return q / np.linalg.norm(q)


def polyline_length(P):
    P = np.asarray(P, float)
    return float(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum()) if len(P) > 1 else 0.


def cumlen(P):
    P = np.asarray(P, float)
    return np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])


def resample(P, step, keep_vertices=False):
    """Points every <= step metres along a 2D/3D polyline (vertices kept when keep_vertices)."""
    P = np.asarray(P, float); s = cumlen(P); L = s[-1]
    if L <= 1e-9:
        return P[:1].copy(), np.zeros(1)
    n = max(1, int(math.ceil(L / step)))
    t = np.linspace(0, L, n + 1)
    if keep_vertices:
        t = np.unique(np.concatenate([t, s]))
    out = np.column_stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])])
    return out, t


def at_s(P, s_P, t):
    """Interpolate a polyline P (with cumulative stations s_P) at stations t."""
    P = np.asarray(P, float); t = np.clip(np.asarray(t, float), s_P[0], s_P[-1])
    return np.column_stack([np.interp(t, s_P, P[:, k]) for k in range(P.shape[1])])


def tangents(P):
    P = np.asarray(P, float)[:, :2]
    if len(P) < 2:
        return np.array([[1., 0.]])
    d = np.gradient(P, axis=0)
    return unit(d)


def smooth_polyline(P, iters=2):
    """Chaikin corner cutting on interior vertices (ends kept)."""
    P = np.asarray(P, float)
    for _ in range(iters):
        if len(P) < 3:
            break
        q = .75 * P[:-1] + .25 * P[1:]; r = .25 * P[:-1] + .75 * P[1:]
        mid = np.empty((2 * (len(P) - 1), P.shape[1])); mid[0::2] = q; mid[1::2] = r
        P = np.vstack([P[:1], mid[1:-1], P[-1:]])
    return P


def catenary(p0, p1, sag, n=24):
    """Points of a catenary (true cosh curve) between p0 and p1 (3D) whose vertical drop below the chord at mid-span is
    `sag` (m, > 0). Returns (n+1, 3)."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    L = float(np.linalg.norm(p1[:2] - p0[:2])); dz = p1[2] - p0[2]
    t = np.linspace(0, 1, n + 1)
    xy = p0[:2] + (p1[:2] - p0[:2]) * t[:, None]
    if L < 1e-6 or sag <= 1e-4:
        return np.column_stack([xy, p0[2] + dz * t])

    def curve(a, x):
        u = L / (2 * a)
        sh = math.sinh(u) if u < 700 else 1e300
        xm = L / 2 - a * math.asinh(dz / (2 * a * sh)) if sh < 1e299 else L / 2
        return a * (np.cosh((x - xm) / a) - math.cosh(-xm / a))

    def sag_of(a):
        return (dz / 2) - float(curve(a, np.array([L / 2]))[0])

    lo, hi = 1e-3 * L, 1e6 * L
    for _ in range(200):                               # sag decreases with a
        mid = math.sqrt(lo * hi)
        try:
            s = sag_of(mid)
        except (OverflowError, ValueError):
            lo = mid; continue
        if s > sag:
            lo = mid
        else:
            hi = mid
    a = math.sqrt(lo * hi)
    z = p0[2] + curve(a, t * L)
    return np.column_stack([xy, z])


def parabola_sag(p0, p1, sag, n=24):
    t = np.linspace(0, 1, n + 1)
    pts = p0 + (p1 - p0) * t[:, None]
    pts[:, 2] -= 4 * sag * t * (1 - t)
    return pts


def num(v, default=None):
    """Leading number of an OSM value (m; ft/feet converted)."""
    if v is None:
        return default
    import re
    s = str(v).strip().split(';')[0]
    m = re.match(r'^\s*(-?\d+(?:\.\d+)?)\s*(m|ft|feet|\')?', s)
    if not m:
        return default
    x = float(m.group(1))
    if m.group(2) in ('ft', 'feet', "'"):
        x *= .3048
    return x


def voltage_kv(tags):
    vs = []
    for part in str(tags.get('voltage', '')).replace(',', ';').split(';'):
        x = num(part)
        if x:
            vs.append(x / 1000. if x > 1000 else x)
    return max(vs) if vs else None


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def hex_colour(v):
    """OSM colour tag -> linear rgb (hex or a few names) or None."""
    if not v:
        return None
    s = str(v).strip().lower()
    names = {'red': '#b02020', 'white': '#e8e8e4', 'grey': '#808080', 'gray': '#808080', 'black': '#202020', 'green': '#2e6b3a',
             'blue': '#2a4d8a', 'yellow': '#d8b020', 'orange': '#d0602a', 'brown': '#6a4a30', 'silver': '#a8a8a8', 'beige': '#c8b898'}
    s = names.get(s, s)
    if s.startswith('#') and len(s) in (4, 7):
        if len(s) == 4:
            s = '#' + ''.join(ch * 2 for ch in s[1:])
        try:
            return tuple(float(x) for x in srgb_to_linear(np.array([int(s[i:i + 2], 16) for i in (1, 3, 5)]) / 255.))
        except ValueError:
            return None
    return None


# ------------------------------------------------------------------ output model
class Layer:
    """Procedural triangle mesh (ENU absolute positions until written)."""

    def __init__(self, role, cls, gid, contact=False, shadow=True):
        self.role, self.cls, self.gid, self.contact, self.shadow = role, cls, gid, contact, shadow
        self.P = []; self.N = []; self.UV = []; self.C = []; self.T = []; self.n = 0

    def add(self, P, T, UV=None, C=(.5, .5, .5, 1.), N=None):
        P = np.asarray(P, float).reshape(-1, 3); T = np.asarray(T, np.int64).reshape(-1, 3)
        if not len(P) or not len(T):
            return
        if N is None:
            N = vertex_normals(P, T)
        if UV is None:
            UV = P[:, :2]
        C = np.asarray(C, float)
        if C.ndim == 1:
            C = np.tile(C, (len(P), 1))
        if C.shape[1] == 3:
            C = np.column_stack([C, np.ones(len(C))])
        self.P.append(P); self.N.append(np.asarray(N, float)); self.UV.append(np.asarray(UV, float)); self.C.append(C)
        self.T.append(T + self.n); self.n += len(P)

    def arrays(self):
        if not self.P:
            return None
        return (np.vstack(self.P), np.vstack(self.N), np.vstack(self.UV), np.vstack(self.C), np.vstack(self.T))

    def triangles(self):
        return sum(len(t) for t in self.T)


def vertex_normals(P, T):
    N = np.zeros_like(P)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    return unit(N)


class Out:
    def __init__(self):
        self.groups = {}           # (part, role, cls, shadow, cull) -> list of rows
        self.layers = {}           # (role, cls, gid, contact) -> Layer
        self.structures = []       # dicts
        self.decks = []            # (gid, half_width, (n,3) points) carriageway centrelines on decks
        self.hide = {}             # road_surfaces section -> set(triangle index)
        self.skip_buildings = set()
        self.notes = []

    def structure(self, kind, cls, **attrs):
        gid = len(self.structures) + 1
        self.structures.append(dict(id=gid, kind=kind, cls=cls, **attrs))
        return gid

    def inst(self, part, role, cls, gid, pos, R=None, scale=(1, 1, 1), rgb=None, rough=None, metal=None, emis=0., grime=.35,
             shadow=True, cull=None):
        r0, m0 = ROLES[role]
        rgb = ROLE_RGB[role] if rgb is None else rgb
        q = quat(np.eye(3) if R is None else R)
        from infrastructure_kit_v1 import CULL_M
        cull = CULL_M.get(part, 0.) if cull is None else cull
        key = (part, role, cls, bool(shadow), float(cull))
        self.groups.setdefault(key, []).append((float(pos[0]), float(pos[1]), float(pos[2]), *map(float, q), *map(float, scale),
                                                float(rgb[0]), float(rgb[1]), float(rgb[2]), float(r0 if rough is None else rough),
                                                float(m0 if metal is None else metal), float(emis), float(grime), float(gid)))

    def member(self, part, role, cls, gid, a, b, w, h=None, up=(0, 0, 1), **kw):
        """Kit member (beam / cyl_x / wire_x) from a to b with section w x h."""
        a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; L = float(np.linalg.norm(d))
        if L < 1e-4:
            return
        self.inst(part, role, cls, gid, a, frame_x(d, up), (L, w, w if h is None else h), **kw)

    def polyline_members(self, part, role, cls, gid, pts, w, h=None, **kw):
        for a, b in zip(pts[:-1], pts[1:]):
            self.member(part, role, cls, gid, a, b, w, h, **kw)

    def column(self, part, role, cls, gid, base, height, wx, wy=None, heading=0., **kw):
        if height <= 1e-3:
            return
        self.inst(part, role, cls, gid, base, yaw_frame(heading), (wx, wx if wy is None else wy, height), **kw)

    def layer(self, role, cls, gid, contact=False, shadow=True):
        key = (role, cls, gid, contact, shadow)
        if key not in self.layers:
            self.layers[key] = Layer(role, cls, gid, contact, shadow)
        return self.layers[key]

    def counts(self):
        inst = {}
        for (part, role, cls, *_), rows in self.groups.items():
            inst[cls] = inst.get(cls, 0) + len(rows)
        tris = {}
        for l in self.layers.values():
            tris[l.cls] = tris.get(l.cls, 0) + l.triangles()
        return dict(instances=sum(len(r) for r in self.groups.values()), instances_by_class=inst,
                    layer_triangles=sum(l.triangles() for l in self.layers.values()), layer_triangles_by_class=tris,
                    structures=len(self.structures), groups=len(self.groups), layers=len(self.layers))

    # ---- binary
    def write(self, path, parts):
        roles = list(ROLES); classes = list(CLASSES)
        buf = bytearray(b'TIF1'); buf += struct.pack('<I', 3)
        groups = [(k, v) for k, v in sorted(self.groups.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])) if v]
        buf += struct.pack('<I', len(groups))
        for (part, role, cls, shadow, cull), rows in groups:
            buf += struct.pack('<HHHHfI', parts.index(part), roles.index(role), classes.index(cls), 1 if shadow else 0, cull, len(rows))
            a = np.asarray(rows, float)
            rec = np.zeros(len(a), dtype=[('p', '<f8', 3), ('q', '<f4', 4), ('s', '<f4', 3), ('c', '<f4', 8)])
            rec['p'] = a[:, 0:3]; rec['q'] = a[:, 3:7]; rec['s'] = a[:, 7:10]; rec['c'] = a[:, 10:18]
            buf += rec.tobytes()
        layers = [l for l in self.layers.values() if l.P]
        buf += struct.pack('<I', len(layers))
        for l in layers:
            P, N, UV, C, T = l.arrays()
            o = P.mean(0) if len(P) else np.zeros(3); o = np.round(o, 1)
            buf += struct.pack('<HHII3dII', roles.index(l.role), classes.index(l.cls), int(l.gid), (1 if l.contact else 0) | (2 if l.shadow else 0),
                               *o, len(P), len(T))
            rec = np.zeros(len(P), dtype=[('p', '<f4', 3), ('n', '<f4', 3), ('uv', '<f4', 2), ('c', 'u1', 4)])
            rec['p'] = P - o; rec['n'] = N; rec['uv'] = UV
            c = np.clip(C, 0, 1); c[:, :3] = np.sqrt(c[:, :3])
            rec['c'] = np.round(c * 255).astype(np.uint8)
            buf += rec.tobytes(); buf += np.asarray(T, '<u4').tobytes()
        buf += struct.pack('<I', len(self.hide))
        for name in sorted(self.hide):
            idx = np.asarray(sorted(self.hide[name]), '<u4'); nb = name.encode()
            buf += struct.pack('<H', len(nb)) + nb + struct.pack('<I', len(idx)) + idx.tobytes()
        buf += struct.pack('<I', len(self.decks))
        for gid, hw, pts in self.decks:
            pts = np.asarray(pts, '<f8').reshape(-1, 3)
            buf += struct.pack('<IfI', int(gid), float(hw), len(pts)) + pts.tobytes()
        sk = sorted(self.skip_buildings)
        buf += struct.pack('<I', len(sk))
        for s in sk:
            nb = s.encode(); buf += struct.pack('<H', len(nb)) + nb
        # ---- v2: trains (routes + replay), level crossings (gates, lamps, closures), wind turbines
        T = getattr(self, 'trains', None) or dict(trains=[], routes=[], times=np.zeros(1), dt=.1)
        times = np.asarray(T['times'], float)
        buf += struct.pack('<fdI', float(T['dt']), float(times[0]), len(times))
        buf += struct.pack('<I', len(T['routes']))
        for r in T['routes']:
            P = np.asarray(r['P'], '<f8'); buf += struct.pack('<I', len(P)) + P.tobytes()
        buf += struct.pack('<I', len(T['trains']))
        for tr in T['trains']:
            nb = tr['id'].encode(); buf += struct.pack('<H', len(nb)) + nb + struct.pack('<II', tr['route'], len(tr['cars']))
            rs = tr.get('rs') or [None] * len(tr['cars'])
            for c, L, col, r in zip(tr['cars'], tr['lens'], tr['cols'], rs):
                buf += struct.pack('<Hf3f', parts.index(c), L, *col)
                # v3 (rolling stock v1): bogie half spacing, flags (1 = reversed), 20 custom floats, attachments
                cd = list(r['cd']) if r else [0.] * 20
                att = r['att'] if r else []
                buf += struct.pack('<fI', r['bogie_half'] if r else 0., 1 if (r and r['flipped']) else 0) + struct.pack('<20f', *cd)
                buf += struct.pack('<H', len(att))
                for a in att:
                    buf += struct.pack('<HBx3f4f3ff', parts.index(a['part']), a['mode'], *a['p'], *a['q'], *a['s'], a['r']) + struct.pack('<20f', *a['cd'])
            sv = np.zeros((len(times), 2), '<f4'); sv[:, 0] = tr['s']; sv[:, 1] = tr['v']; buf += sv.tobytes()
        cr = getattr(self, 'crossings', [])
        buf += struct.pack('<I', len(cr))
        for c in cr:
            buf += struct.pack('<I', len(c['gates']))
            for g in c['gates']:
                buf += struct.pack('<3d3ff', *g['pivot'], *g['down'], g['length'])
            buf += struct.pack('<I', len(c['lamps']))
            for q in c['lamps']:
                buf += struct.pack('<3d', *q)
            cl = c.get('closures', [])
            buf += struct.pack('<I', len(cl))
            for a_, b_, _ in cl:
                buf += struct.pack('<ff', a_, b_)
        tb = getattr(self, 'turbines', [])
        buf += struct.pack('<I', len(tb))
        for t in tb:
            buf += struct.pack('<3d3f3f', *t['top'], t['k'], t['D'], t['phase'], *t['rgb'])
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        data = bytes(buf); path.write_bytes(data)
        return hashlib.sha256(data).hexdigest(), len(data)


def read_tif1(path):
    """Parse a TIF1 file (tests / QA)."""
    data = Path(path).read_bytes(); o = 0
    assert data[:4] == b'TIF1'; o = 8
    ng, = struct.unpack_from('<I', data, o); o += 4; groups = []
    rt = np.dtype([('p', '<f8', 3), ('q', '<f4', 4), ('s', '<f4', 3), ('c', '<f4', 8)])
    for _ in range(ng):
        part, role, cls, flags, cull, n = struct.unpack_from('<HHHHfI', data, o); o += 16
        rec = np.frombuffer(data, rt, n, o); o += rt.itemsize * n
        groups.append(dict(part=part, role=role, cls=cls, flags=flags, cull=cull, rows=rec))
    nl, = struct.unpack_from('<I', data, o); o += 4; layers = []
    lt = np.dtype([('p', '<f4', 3), ('n', '<f4', 3), ('uv', '<f4', 2), ('c', 'u1', 4)])
    for _ in range(nl):
        role, cls, gid, flags, ox, oy, oz, nv, nt = struct.unpack_from('<HHII3dII', data, o); o += struct.calcsize('<HHII3dII')
        v = np.frombuffer(data, lt, nv, o); o += lt.itemsize * nv
        t = np.frombuffer(data, '<u4', nt * 3, o).reshape(-1, 3); o += 12 * nt
        layers.append(dict(role=role, cls=cls, gid=gid, flags=flags, origin=(ox, oy, oz), v=v, t=t))
    nh, = struct.unpack_from('<I', data, o); o += 4; hide = {}
    for _ in range(nh):
        ln, = struct.unpack_from('<H', data, o); o += 2; name = data[o:o + ln].decode(); o += ln
        n, = struct.unpack_from('<I', data, o); o += 4; hide[name] = np.frombuffer(data, '<u4', n, o); o += 4 * n
    nd, = struct.unpack_from('<I', data, o); o += 4; decks = []
    for _ in range(nd):
        gid, hw, n = struct.unpack_from('<IfI', data, o); o += 12
        decks.append((gid, hw, np.frombuffer(data, '<f8', n * 3, o).reshape(-1, 3))); o += 24 * n
    ns, = struct.unpack_from('<I', data, o); o += 4; skip = []
    for _ in range(ns):
        ln, = struct.unpack_from('<H', data, o); o += 2; skip.append(data[o:o + ln].decode()); o += ln
    res = dict(groups=groups, layers=layers, hide=hide, decks=decks, skip_buildings=skip, trains=[], routes=[], crossings=[], turbines=[])
    version = struct.unpack_from('<I', data, 4)[0]; res['version'] = version
    if version >= 2:
        dt, t0, nt = struct.unpack_from('<fdI', data, o); o += struct.calcsize('<fdI'); res.update(dt=dt, t0=t0, ticks=nt)
        nr, = struct.unpack_from('<I', data, o); o += 4
        for _ in range(nr):
            n, = struct.unpack_from('<I', data, o); o += 4; res['routes'].append(np.frombuffer(data, '<f8', n * 3, o).reshape(-1, 3)); o += 24 * n
        ntr, = struct.unpack_from('<I', data, o); o += 4
        for _ in range(ntr):
            ln, = struct.unpack_from('<H', data, o); o += 2; tid = data[o:o + ln].decode(); o += ln
            route, nc = struct.unpack_from('<II', data, o); o += 8; cars = []
            for _ in range(nc):
                cars.append(struct.unpack_from('<Hf3f', data, o)); o += struct.calcsize('<Hf3f')
                if version >= 3:
                    bh, fl = struct.unpack_from('<fI', data, o); o += 8; cd = struct.unpack_from('<20f', data, o); o += 80
                    na, = struct.unpack_from('<H', data, o); o += 2; att = []
                    for _ in range(na):
                        a = struct.unpack_from('<HBx3f4f3ff', data, o); o += 48; acd = struct.unpack_from('<20f', data, o); o += 80
                        att.append(dict(part=a[0], mode=a[1], p=a[2:5], q=a[5:9], s=a[9:12], r=a[12], cd=acd))
                    cars[-1] = (*cars[-1], dict(bogie_half=bh, flags=fl, cd=cd, att=att))
            sv = np.frombuffer(data, '<f4', nt * 2, o).reshape(-1, 2); o += 8 * nt
            res['trains'].append(dict(id=tid, route=route, cars=cars, sv=sv))
        nc_, = struct.unpack_from('<I', data, o); o += 4
        for _ in range(nc_):
            ng, = struct.unpack_from('<I', data, o); o += 4; gates = []
            for _ in range(ng):
                gates.append(struct.unpack_from('<3d3ff', data, o)); o += struct.calcsize('<3d3ff')
            nl, = struct.unpack_from('<I', data, o); o += 4; lamps = [struct.unpack_from('<3d', data, o + 24 * i) for i in range(nl)]; o += 24 * nl
            ncl, = struct.unpack_from('<I', data, o); o += 4; cl = [struct.unpack_from('<ff', data, o + 8 * i) for i in range(ncl)]; o += 8 * ncl
            res['crossings'].append(dict(gates=gates, lamps=lamps, closures=cl))
        ntb, = struct.unpack_from('<I', data, o); o += 4
        for _ in range(ntb):
            res['turbines'].append(struct.unpack_from('<3d3f3f', data, o)); o += struct.calcsize('<3d3f3f')
    assert o == len(data), (o, len(data))
    return res


# ------------------------------------------------------------------ swept geometry
def sweep(layer, path, lateral, profile, colour, closed=False, u_scale=1., grime=None):
    """Sweep a 2D profile [(lateral offset, up offset)] along path (N,3) with per-station lateral unit vectors (N,2).
    Each profile segment is its own strip (hard edges between segments, smooth along the path). Profile ordered so that
    walking along it the outside is on the LEFT when looking along +path... use orient() to fix if needed."""
    path = np.asarray(path, float); lat = np.asarray(lateral, float)
    s = cumlen(path)
    prof = list(profile) + ([profile[0]] if closed else [])
    lat3 = np.column_stack([lat, np.zeros(len(lat))])
    for k in range(len(prof) - 1):
        (a0, b0), (a1, b1) = prof[k], prof[k + 1]
        A = path + lat3 * a0 + np.array([0, 0, 1.]) * b0
        B = path + lat3 * a1 + np.array([0, 0, 1.]) * b1
        n = len(path)
        P = np.vstack([A, B]); seg = math.hypot(a1 - a0, b1 - b0)
        UV = np.vstack([np.column_stack([s * u_scale, np.zeros(n)]), np.column_stack([s * u_scale, np.full(n, seg)])])
        i = np.arange(n - 1)
        T = np.vstack([np.column_stack([i, i + 1, n + i + 1]), np.column_stack([i, n + i + 1, n + i])])
        C = colour if np.ndim(colour) == 1 else np.vstack([colour, colour])
        layer.add(P, T, UV, C)


def ribbon(layer, left, right, colour, uv_along=None):
    """Flat strip between two polylines of equal length (upward faces for left/right seen along the path)."""
    left = np.asarray(left, float); right = np.asarray(right, float); n = len(left)
    s = cumlen((left + right) / 2) if uv_along is None else uv_along
    P = np.vstack([left, right])
    w = np.linalg.norm(left[:, :2] - right[:, :2], axis=1)
    UV = np.vstack([np.column_stack([s, np.zeros(n)]), np.column_stack([s, w])])
    i = np.arange(n - 1)
    # left is +lateral (left of travel): triangle (L_i, R_i, R_i+1) is CCW seen from above
    T = np.vstack([np.column_stack([i, n + i, n + i + 1]), np.column_stack([i, n + i + 1, i + 1])])
    layer.add(P, T, UV, colour)


def extrude_polygon(layer, ring_xy, z0, z1, colour, top=True, bottom=False, sides=True):
    """Vertical prism of a polygon ring (ENU xy, any orientation) between z0 (scalar or per-vertex) and z1."""
    import shapely
    from shapely.geometry import Polygon
    ring_xy = np.asarray(ring_xy, float)[:, :2]
    if np.allclose(ring_xy[0], ring_xy[-1]):
        ring_xy = ring_xy[:-1]
    if len(ring_xy) < 3:
        return
    poly = Polygon(ring_xy)
    if not poly.is_valid or poly.area < 1e-4:
        return
    if poly.exterior.is_ccw is False:
        ring_xy = ring_xy[::-1]
    n = len(ring_xy)
    z0 = np.broadcast_to(np.asarray(z0, float), (n,)); z1 = np.broadcast_to(np.asarray(z1, float), (n,))
    if sides:
        for k in range(n):
            j = (k + 1) % n
            P = np.array([[*ring_xy[k], z0[k]], [*ring_xy[j], z0[j]], [*ring_xy[j], z1[j]], [*ring_xy[k], z1[k]]])
            L = float(np.linalg.norm(ring_xy[j] - ring_xy[k]))
            UV = np.array([[0, 0], [L, 0], [L, z1[j] - z0[j]], [0, z1[k] - z0[k]]])
            layer.add(P, [[0, 1, 2], [0, 2, 3]], UV, colour)
    if top or bottom:
        tris = shapely.delaunay_triangles(poly, only_edges=False)
        for t in shapely.get_parts(tris):
            if not poly.buffer(1e-6).contains(t.centroid):
                continue
            c = np.asarray(t.exterior.coords)[:3]
            if shapely.Polygon(c).exterior.is_ccw is False:
                c = c[::-1]
            if top:
                zz = np.interp(0, [0, 1], [0, 0]) + float(np.mean(z1))
                layer.add(np.column_stack([c, np.full(3, zz)]), [[0, 1, 2]], c, colour)
            if bottom:
                zz = float(np.mean(z0))
                layer.add(np.column_stack([c[::-1], np.full(3, zz)]), [[0, 1, 2]], c[::-1], colour)


# ------------------------------------------------------------------ environment
class Env:
    """Ground / bed / water / roads around the scene, core (rendered terrain, 1 m water level grid) and the context ring."""

    def __init__(self, scene, path=None, ring=True):
        from scene_qa_v1 import SceneModel
        self.scene = scene
        self.m = SceneModel(scene, path)
        self.core = scene['surroundings']['core_bounds_m'] if scene.get('surroundings') else [
            scene['terrain']['west_m'], scene['terrain']['south_m'], scene['terrain']['east_m'], scene['terrain']['north_m']]
        self.ring = None
        if ring and scene.get('surroundings', {}).get('meshes', {}).get('land'):
            try:
                from context_features import SurfaceSampler
                self.ring = SurfaceSampler(scene)
            except Exception as e:  # missing / changed ring mesh: core only
                print('infrastructure_v1: context ring sampler unavailable:', e)
        o = scene['origin'].get('altitude_m', 0.) or 0.
        wb = (scene.get('surroundings') or {}).get('water_base_absolute_m')
        self.sea = (float(wb) - o) if wb is not None else -o
        lv = self.m.level[np.isfinite(self.m.level)]
        self.water_any = bool(len(lv))

    def in_core(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2); w, s, e, n = self.core
        return (xy[:, 0] >= w + 1) & (xy[:, 0] <= e - 1) & (xy[:, 1] >= s + 1) & (xy[:, 1] <= n - 1)

    def ground(self, xy):
        """Visible ground / bed height (core rendered terrain incl. bed under water; ring land; ring water -> sea - 6 m)."""
        xy = np.asarray(xy, float).reshape(-1, 2); z = np.full(len(xy), np.nan); c = self.in_core(xy)
        if c.any():
            z[c] = self.m.rendered(xy[c])
        r = ~c
        if r.any():
            if self.ring is not None:
                z[r] = self.ring.sample(xy[r])
            z[r & np.isnan(z)] = self.sea - 6.
        return z

    def water(self, xy):
        """Water surface level or NaN (core grid; ring: NaN land, sea level where the ring has no land)."""
        xy = np.asarray(xy, float).reshape(-1, 2); out = np.full(len(xy), np.nan); c = self.in_core(xy)
        if c.any():
            g = self.m.g
            lv = g.at(self.m.level, xy[c]); gr = self.m.rendered(xy[c])
            out[c] = np.where(np.isfinite(lv) & (lv > gr + .05), lv, np.nan)
        r = ~c
        if r.any() and self.ring is not None:
            land = self.ring.sample(xy[r])
            out[r] = np.where(np.isnan(land), self.sea, np.nan)
        return out

    def road_z(self, xy):
        """Baked asphalt height where a road surface exists, else ground."""
        xy = np.asarray(xy, float).reshape(-1, 2); z = self.ground(xy); c = self.in_core(xy)
        if c.any():
            a = self.m.g.at(self.m.asphalt_z, xy[c])
            z[c] = np.where(np.isfinite(a), a, z[c])
        return z


# ------------------------------------------------------------------ imagery colour
class Imagery:
    """Core imagery (scene terrain imagery) as uint8 rgb; colour statistics of corridors vs their surroundings."""

    def __init__(self, scene):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        t = scene['terrain']; self.ok = False
        f = t.get('imagery_file'); ext = t.get('imagery_extent_m')
        if not f or not ext or not (ROOT / f).exists():
            return
        im = Image.open(ROOT / f).convert('RGB')
        self.a = np.asarray(im); self.H, self.W = self.a.shape[:2]
        self.ext = ext; self.ok = True
        self.gsd = ((ext['east_m'] - ext['west_m']) / self.W + (ext['north_m'] - ext['south_m']) / self.H) / 2

    def pixels(self, geom, return_xy=False):
        """Linear rgb of pixel centres inside a shapely geometry (and their ENU xy)."""
        import shapely
        if not self.ok or geom is None or geom.is_empty:
            return (np.zeros((0, 3)), np.zeros((0, 2))) if return_xy else np.zeros((0, 3))
        e = self.ext; x0, y0, x1, y1 = geom.bounds
        c0 = int(max(0, (x0 - e['west_m']) / (e['east_m'] - e['west_m']) * self.W)); c1 = int(min(self.W, (x1 - e['west_m']) / (e['east_m'] - e['west_m']) * self.W + 1))
        r0 = int(max(0, (e['north_m'] - y1) / (e['north_m'] - e['south_m']) * self.H)); r1 = int(min(self.H, (e['north_m'] - y0) / (e['north_m'] - e['south_m']) * self.H + 1))
        if c1 <= c0 or r1 <= r0:
            return (np.zeros((0, 3)), np.zeros((0, 2))) if return_xy else np.zeros((0, 3))
        step = max(1, int(math.sqrt((c1 - c0) * (r1 - r0) / 250000.)))     # <= ~250k samples
        cc, rr = np.meshgrid(np.arange(c0, c1, step), np.arange(r0, r1, step))
        x = e['west_m'] + (cc + .5) / self.W * (e['east_m'] - e['west_m']); y = e['north_m'] - (rr + .5) / self.H * (e['north_m'] - e['south_m'])
        inside = shapely.contains_xy(geom, x.ravel(), y.ravel())
        px = self.a[rr.ravel()[inside], cc.ravel()[inside]]
        if return_xy:
            return srgb_to_linear(px / 255.), np.column_stack([x.ravel()[inside], y.ravel()[inside]])
        return srgb_to_linear(px / 255.)

    @staticmethod
    def _feat(px):
        lum = px @ np.array([.2126, .7152, .0722])
        mx = px.max(1); mn = px.min(1); chroma = (mx - mn) / np.maximum(mx, 1e-4)
        hue = np.degrees(np.arctan2(math.sqrt(3) * (px[:, 1] - px[:, 2]), 2 * px[:, 0] - px[:, 1] - px[:, 2])) % 360
        return lum, chroma, hue

    def contrast_colours(self, corridor, reference, min_px=40, exclude=None):
        """Colours over-represented in `corridor` relative to `reference` (both shapely geometries):
        returns dict(paint=(rgb, share) or None, grey=(rgb, share) or None, n=pixels). Paint = saturated colour bin;
        grey = low-chroma bin (concrete / galvanised / weathered). Linear rgb, shadows (< 2 % luminance) removed."""
        A = self.pixels(corridor); B = self.pixels(reference)
        res = dict(paint=None, grey=None, n=int(len(A)), n_ref=int(len(B)))
        if len(A) < min_px:
            return res
        def bins(px):
            lum, ch, hue = self._feat(px)
            ok = lum > .02
            hb = np.where((ch > .33) & (lum > .08), (hue // 30).astype(int), 12)   # 12 hue bins (sunlit only: shadows are not paint) + grey
            lb = np.clip((np.log2(np.maximum(lum, 1e-4)) + 6).astype(int), 0, 6)
            return hb * 8 + lb, ok, ch
        ka, oka, cha = bins(A)
        ha = np.bincount(ka[oka], minlength=13 * 8).astype(float) / max(1, oka.sum())
        if len(B) >= min_px:
            kb, okb, _ = bins(B)
            hb = np.bincount(kb[okb], minlength=13 * 8).astype(float) / max(1, okb.sum())
        else:
            hb = np.zeros_like(ha)
        over = ha - hb
        ratio = ha / (hb + 2e-4)
        # paint: a saturated hue that is clearly over-represented, or thin but distinctive (cables, railings: a small share
        # that the surroundings almost never show)
        banned = set()
        if exclude is not None and len(exclude) >= min_px:          # hues of the background surface (e.g. the water under a deck)
            ke, oke, _ = bins(exclude)
            he = np.bincount(ke[oke] // 8, minlength=13).astype(float) / max(1, oke.sum())
            banned = {h for h in range(12) if he[h] > .05}
        sat = [k for k in np.argsort(-over) if k // 8 < 12 and k // 8 not in banned and (over[k] > .03 or (over[k] > .006 and ratio[k] > 6.))]
        if sat:
            # merge neighbouring luminance bins of the winning hue
            hue = sat[0] // 8; sel = (ka // 8 == hue) & oka
            share = float(over[[k for k in range(hue * 8, hue * 8 + 8) if over[k] > 0]].sum())
            if sel.sum() >= 10:
                res['paint'] = (tuple(np.median(A[sel], 0).round(4).tolist()), round(share, 3))
                res['paint_ratio'] = round(float(ratio[sat[0]]), 1)
        grey = [k for k in np.argsort(-over) if k // 8 == 12 and over[k] > .03]
        if grey:
            sel = (ka == grey[0]) & oka
            if sel.sum() >= 10:
                res['grey'] = (tuple(np.median(A[sel], 0).round(4).tolist()), round(float(over[grey[0]]), 3))
        return res


def albedo_from_imagery(rgb, lo=.03, hi=.75):
    """Imagery linear rgb -> plausible albedo (keep hue, bounded luminance)."""
    c = np.asarray(rgb, float); lum = float(c @ np.array([.2126, .7152, .0722]))
    if lum <= 1e-4:
        return tuple(c)
    t = min(hi, max(lo, lum)) / lum
    return tuple(np.clip(c * t, 0, 1).round(4).tolist())


# ------------------------------------------------------------------ OSM
def project(lat, lon, origin):
    from prepare_scene import local_point
    p = local_point(lat, lon, origin['latitude'], origin['longitude'], None)
    return p[0], p[1]


class Features:
    """OSM elements (Overpass `out geom` schema) projected into the scene frame."""

    def __init__(self, elements, origin, clip=None):
        """clip = (w, s, e, n) local metres: long linear features (railways, power lines, aerialways, layered highways
        that are not bridges) are cut to the runs inside the box (+ one vertex beyond each end)."""
        self.nodes = {}; self.ways = []; self.relations = []; self.node_tags = {}
        for e in elements:
            if e['type'] == 'node':
                x, y = project(e['lat'], e['lon'], origin)
                self.nodes[e['id']] = dict(id=e['id'], xy=np.array([x, y]), tags=e.get('tags') or {})
        for e in elements:
            if e['type'] == 'way' and e.get('geometry'):
                g = [g for g in e['geometry'] if g]
                if len(g) < 2:
                    continue
                pts = np.array([project(p['lat'], p['lon'], origin) for p in g])
                nodes = e.get('nodes') or []
                tags = e.get('tags') or {}
                closed = len(nodes) > 3 and nodes[0] == nodes[-1]
                linear = not closed and (tags.get('railway') or tags.get('power') in ('line', 'minor_line') or tags.get('aerialway'))                     and tags.get('bridge') in (None, 'no')
                if clip is not None and linear and len(nodes) == len(pts):
                    w_, s_, e_, n_ = clip
                    inside = (pts[:, 0] >= w_) & (pts[:, 0] <= e_) & (pts[:, 1] >= s_) & (pts[:, 1] <= n_)
                    keep = inside.copy(); keep[1:] |= inside[:-1]; keep[:-1] |= inside[1:]
                    runs, k = [], 0
                    while k < len(keep):
                        if keep[k]:
                            j = k
                            while j + 1 < len(keep) and keep[j + 1]:
                                j += 1
                            if j > k:
                                runs.append((k, j))
                            k = j + 1
                        else:
                            k += 1
                    for r, (a, b) in enumerate(runs):
                        self.ways.append(dict(id=e['id'] if len(runs) == 1 else int(e['id']) * 100 + r, nodes=nodes[a:b + 1], pts=pts[a:b + 1],
                                              tags=tags, closed=False, clipped=(a > 0 or b < len(pts) - 1)))
                    continue
                self.ways.append(dict(id=e['id'], nodes=nodes, pts=pts, tags=tags, closed=closed))
            elif e['type'] == 'relation':
                mem = []
                for m in e.get('members') or []:
                    if m.get('geometry'):
                        pts = np.array([project(p['lat'], p['lon'], origin) for p in m['geometry'] if p])
                        mem.append(dict(type=m['type'], ref=m['ref'], role=m.get('role', ''), pts=pts))
                    else:
                        mem.append(dict(type=m['type'], ref=m['ref'], role=m.get('role', ''), pts=None))
                self.relations.append(dict(id=e['id'], tags=e.get('tags') or {}, members=mem))
        self.way_by_id = {w['id']: w for w in self.ways}
        # node tags for way vertices (Overpass returns tagged nodes only when they matched the query)
        self.node_of_way_vertex = {}
        for w in self.ways:
            for k, nid in enumerate(w['nodes']):
                if nid in self.nodes:
                    self.node_of_way_vertex[(w['id'], k)] = self.nodes[nid]

    def ways_with(self, key, values=None, exclude=('no',)):
        out = []
        for w in self.ways:
            v = w['tags'].get(key)
            if v is None or v in exclude:
                continue
            if values is None or v in values:
                out.append(w)
        return out

    def nodes_with(self, key, values=None):
        return [n for n in self.nodes.values() if n['tags'].get(key) is not None and (values is None or n['tags'].get(key) in values)]


def overpass_query(bbox):
    s, w, n, e = bbox; bb = ','.join('%.7f' % v for v in (s, w, n, e))
    parts = [
        'way["bridge"]["bridge"!="no"]', 'way["man_made"~"^(bridge|pier|breakwater|groyne|quay|tower|mast|lighthouse|crane|dyke|embankment|chimney|communications_tower)$"]',
        'node["man_made"~"^(tower|mast|lighthouse|crane|chimney|communications_tower)$"]', 'way["bridge:support"]', 'node["bridge:support"]',
        'way["railway"]', 'node["railway"~"^(level_crossing|crossing|switch|signal|buffer_stop|railway_crossing|halt|stop)$"]',
        'way["power"~"^(line|minor_line|tower|portal)$"]', 'node["power"~"^(tower|pole|portal|terminal|generator)$"]', 'way["power"="generator"]',
        'way["waterway"~"^(dam|weir|lock_gate)$"]', 'node["waterway"~"^(waterfall|weir|dam|lock_gate)$"]', 'way["tunnel"]["tunnel"!="no"]',
        'way["aerialway"]', 'node["aerialway"]', 'way["natural"~"^(cliff|arch)$"]', 'node["natural"="arch"]', 'relation["type"="bridge"]',
        'way["highway"]["layer"]', 'way["building"]["bridge:support"]', 'way["building:part"]["bridge:support"]',
        'way["seamark:type"~"^(fairway|recommended_track|navigation_line|dredged_area)$"]', 'way["waterway"]["ship"]', 'way["waterway"]["CEMT"]',
    ]
    return '[out:json][timeout:150];(' + ''.join(p + '(' + bb + ');' for p in parts) + ');out geom;'


def acquire(scene, margin_m=700., cache_gib=2., log=print):
    """Bounded Overpass extract of infrastructure tags over the scene core + margin (cached; ODbL)."""
    import urllib.parse
    from download_cache import DownloadCache
    from osm_tiled_overpass_v1 import ENDPOINTS, http_get
    import time
    o = scene['origin']; w, s, e, n = scene['surroundings']['core_bounds_m'] if scene.get('surroundings') else (
        scene['terrain']['west_m'], scene['terrain']['south_m'], scene['terrain']['east_m'], scene['terrain']['north_m'])
    lat0, lon0 = o['latitude'], o['longitude']
    m_lat = 111320.; m_lon = 111320. * math.cos(math.radians(lat0))
    bbox = (lat0 + (s - margin_m) / m_lat, lon0 + (w - margin_m) / m_lon, lat0 + (n + margin_m) / m_lat, lon0 + (e + margin_m) / m_lon)
    cache = DownloadCache(ROOT / 'data/cache/http', int(cache_gib * 1024 ** 3))
    q = overpass_query(bbox); errors = []
    state = {'last': 0.}
    for ep in ENDPOINTS:
        url = ep + '?' + urllib.parse.urlencode({'data': q})
        try:
            path, meta = http_get(cache, url, 64 * 1024 ** 2, state)
            raw = json.loads(Path(path).read_bytes())
            if raw.get('remark') and 'runtime error' in str(raw.get('remark')):
                raise ValueError(str(raw.get('remark'))[:200])
            return dict(elements=raw['elements'], provenance=dict(endpoint=ep, sha256=meta['sha256'], bytes=meta['bytes'], bbox=bbox,
                                                                   margin_m=margin_m, query_sha256=hashlib.sha256(q.encode()).hexdigest(),
                                                                   fetched_unix_s=meta.get('fetched_unix_s', time.time()),
                                                                   license='ODbL-1.0', attribution='OpenStreetMap contributors'))
        except Exception as ex:
            errors.append(f'{ep}: {type(ex).__name__}: {str(ex)[:200]}')
    raise RuntimeError('infrastructure OSM extract failed: ' + ' | '.join(errors))


def deck_walk_triangles(scene):
    """Up-facing walkway tops on bridge decks (sidewalk / boardwalk layers of the scene's infrastructure_v1 binary) as
    (n, 3, 3) ENU triangles: the crowd height raster (tools/prepare_crowd_v1.py) lifts footway nodes onto decks."""
    key = (scene or {}).get('infrastructure_v1')
    if not key or not (ROOT / key['file']).exists():
        return np.zeros((0, 3, 3))
    d = read_tif1(ROOT / key['file']); roles = key['roles']; classes = key['classes']; out = []
    for l in d['layers']:
        if classes[l['cls']] not in ('sidewalk',) and not (classes[l['cls']] == 'bridge' and roles[l['role']] == 'timber'):
            continue
        P = l['v']['p'].astype(float) + np.asarray(l['origin']); T = l['t'].astype(np.int64)
        tri = P[T]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        up = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-9) > .8
        out.append(tri[up])
    return np.vstack(out) if out else np.zeros((0, 3, 3))
