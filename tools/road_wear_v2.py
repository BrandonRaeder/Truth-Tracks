"""MIT. Road-surface wear overlays for lanes_v1 pavement (traffic v2): scene key road_wear_v2.

Thin meshes conformed to the rendered asphalt faces (same method as lane paint), each vertex carrying
uv = (across, along) in the feature frame and colour.r = intensity, drawn by native TruthRoadWear.cpp with the
/Game/Materials/Traffic2 overlay materials:
  * wheel_paths - two polished/darkened tracks per lane (wheel spacing ~1.7 m), intensity from road class
                  (traffic volume prior) - where tyres actually run on the simulated lane geometry
  * stains      - oil/rubber drip zones on the lane centre behind stop lines (signal/stop/yield approaches), where
                  vehicles idle
  * patches     - repaired utility cuts: long trench patches along lanes and square/rectangular repairs. No open data
                  maps them, so they are a seeded prior per lane-km by road class (documented, not surveyed)
  * manholes    - OSM man_made=manhole nodes on the carriageway where mapped (tools/osm_street_furniture_v1.py);
                  otherwise a seeded prior: one cover per ~60-90 m of lane near the lane centre and in junction centres
Nothing is location-specific: geometry comes from the scene's lane network, intensity from road class.
"""
import hashlib
import math

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point, Polygon

from generate_road_surfaces import conformed_paint


def _rand(*key):
    h = hashlib.sha256(('|'.join(map(str, key))).encode()).digest()
    return int.from_bytes(h[:8], 'little') / 2 ** 64


def _offset(line, d):
    try:
        g = line.offset_curve(d, join_style='round')
    except (ValueError, shapely.errors.GEOSException):
        return None
    if g.is_empty:
        return None
    if g.geom_type == 'MultiLineString':
        g = max(g.geoms, key=lambda x: x.length)
    return g


class Feature:
    __slots__ = ('poly', 'kind', 'line', 'width', 'origin', 'axis', 'size', 'strength')


def _strip(line, width, strength, kind):
    f = Feature(); f.poly = line.buffer(width / 2, cap_style='flat'); f.kind = kind; f.line = line; f.width = width
    f.origin = f.axis = f.size = None; f.strength = strength
    return f


def _rect(c, t, length, width, strength, kind):
    n = np.array([-t[1], t[0]])
    pts = [c + t * length / 2 + n * width / 2, c + t * length / 2 - n * width / 2, c - t * length / 2 - n * width / 2, c - t * length / 2 + n * width / 2]
    f = Feature(); f.poly = Polygon(pts); f.kind = kind; f.line = None; f.width = width
    f.origin = np.asarray(c, float); f.axis = np.asarray(t, float); f.size = (length, width); f.strength = strength
    return f


def _disc(c, r, strength, kind):
    f = Feature(); f.poly = Point(c).buffer(r, 16); f.kind = kind; f.line = None; f.width = 2 * r
    f.origin = np.asarray(c, float); f.axis = np.array([1., 0.]); f.size = (2 * r, 2 * r); f.strength = strength
    return f


def features(net, scene, furniture=None, seed=7):
    lanes = [l for l in net.links if l.kind == 'lane' and l.length > 6]
    out = {'wheel_paths': [], 'stains': [], 'patches': [], 'manholes': []}
    for l in lanes:
        line = LineString(l.p)
        rank = max(1, l.rank or 3)
        wear = float(np.clip(.3 + .08 * rank, .35, 1.))
        track = min(.85, .27 * l.width)
        for side in (-1, 1):
            g = _offset(line, side * track)
            if g is not None and g.length > 4:
                out['wheel_paths'].append(_strip(g, .62, wear, 'wheel'))
        # oil/rubber drip zone behind the stop line where traffic queues (controlled approaches only)
        end = 'b' if l.direction == 'forward' else 'a'
        cl = net.clusters.get(l.end_cluster)
        ctl = cl.get('control', {}).get(f'{l.edge}{end}') if cl else None
        if ctl in ('signal', 'stop', 'yield') and l.length > 12:
            a, b = max(0., l.length - 16.), l.length - 1.2
            g = shapely.ops.substring(line, a, b)
            if g.length > 3:
                out['stains'].append(_strip(g, 1.05, wear, 'stain'))
        # repaired cuts: seeded prior, ~3 per lane-km on minor roads up to ~5 on arterials
        n = int(l.length / 1000. * (2.5 + .3 * rank) + _rand(seed, 'npatch', l.id))
        for k in range(n):
            s = 5 + _rand(seed, 'ps', l.id, k) * max(1., l.length - 10)
            c = l.point(s); t = l.heading(s); nrm = np.array([-t[1], t[0]])
            if _rand(seed, 'pk', l.id, k) < .45:      # utility trench along the lane
                ln = 6 + 24 * _rand(seed, 'pl', l.id, k); w = .55 + .5 * _rand(seed, 'pw', l.id, k)
                off = (_rand(seed, 'po', l.id, k) - .5) * (l.width - w)
                out['patches'].append(_rect(c + nrm * off, t, min(ln, l.length - 4), w, .4 + .6 * _rand(seed, 'pa', l.id, k), 'patch'))
            else:                                       # square/rectangular repair
                ln = 1.2 + 2.2 * _rand(seed, 'pl', l.id, k); w = 1. + 1.6 * _rand(seed, 'pw', l.id, k)
                off = (_rand(seed, 'po', l.id, k) - .5) * max(0., l.width - w)
                ang = (_rand(seed, 'pr', l.id, k) - .5) * .25
                tr = np.array([t[0] * math.cos(ang) - t[1] * math.sin(ang), t[0] * math.sin(ang) + t[1] * math.cos(ang)])
                out['patches'].append(_rect(c + nrm * off, tr, ln, w, .4 + .6 * _rand(seed, 'pa', l.id, k), 'patch'))
    # manholes: mapped nodes on lanes, else prior
    lane_union = shapely.union_all([LineString(l.p).buffer(l.width / 2) for l in lanes])
    shapely.prepare(lane_union)
    mapped = 0
    for node in (furniture or {}).get('manholes', []):
        p = Point(node['position'])
        if lane_union.contains(p):
            out['manholes'].append(_disc(np.array(node['position'], float), .33, 1., 'manhole')); mapped += 1
    mapped_xy = np.array([f.origin for f in out['manholes']] or [[1e9, 1e9]])
    if True:   # prior where nothing is mapped nearby (OSM manhole mapping is sparse)
        for l in lanes:
            if (l.rank or 0) < 2:
                continue
            step = 60 + 30 * _rand(seed, 'mstep', l.id)
            s = step * _rand(seed, 'm0', l.id)
            k = 0
            while s < l.length - 3:
                if s > 3:
                    c = l.point(s); t = l.heading(s); nrm = np.array([-t[1], t[0]])
                    off = (_rand(seed, 'mo', l.id, k) - .5) * .6 * l.width * .5
                    if np.min(np.linalg.norm(mapped_xy - (c + nrm * off), axis=1)) > 25.:
                        out['manholes'].append(_disc(c + nrm * off, .32, 1., 'manhole'))
                s += step; k += 1
        for c in net.clusters.values():
            if c['kind'] == 'junction' and _rand(seed, 'mj', c['id']) < .6:
                p = np.array(c['position'][:2], float)
                if lane_union.buffer(4).contains(Point(p)):
                    out['manholes'].append(_disc(p + (np.array([_rand(seed, 'mjx', c['id']), _rand(seed, 'mjy', c['id'])]) - .5) * 4, .32, 1., 'manhole'))
    return out, {'manholes_mapped_osm': mapped, 'manhole_source': 'osm where mapped, seeded prior elsewhere'}


def _attributes(f, xy):
    if f.line is not None:
        v = f.line.project(Point(xy))
        a = f.line.interpolate(max(0., v - .3)); b = f.line.interpolate(min(f.line.length, v + .3))
        t = np.array([b.x - a.x, b.y - a.y]); t /= max(np.linalg.norm(t), 1e-9)
        q = f.line.interpolate(v); d = np.array(xy) - np.array([q.x, q.y])
        u = .5 + float(t[0] * d[1] - t[1] * d[0]) / f.width
        return [round(min(max(u, 0.), 1.), 4), round(float(v), 3)]
    d = np.asarray(xy) - f.origin; t = f.axis; n = np.array([-t[1], t[0]])
    return [round(.5 + float(d @ n) / f.size[1], 4), round(.5 + float(d @ t) / f.size[0], 4)]


def build(net, scene, furniture=None, seed=7):
    feats, info = features(net, scene, furniture, seed)
    asphalt = scene['road_surfaces']['asphalt']
    v = np.asarray(asphalt['vertices']); fc = np.asarray(asphalt['triangles']).reshape(-1, 3)
    e1 = v[fc[:, 1], :2] - v[fc[:, 0], :2]; e2 = v[fc[:, 2], :2] - v[fc[:, 0], :2]
    keep = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-9          # drop degenerate (zero-area) faces
    if not keep.all():
        fc = fc[keep]; asphalt = dict(asphalt, triangles=fc.ravel().tolist())
    footprint = shapely.union_all(shapely.polygons(v[fc, :2])).buffer(0)
    layers = {}
    audit = dict(info)
    for kind, fs in feats.items():
        fs = [f for f in fs if f.poly.is_valid and not f.poly.is_empty]
        if not fs:
            continue
        geom = shapely.union_all([f.poly for f in fs]).intersection(footprint)
        mesh = conformed_paint(geom, asphalt, scene['terrain'])
        if not mesh['vertices']:
            continue
        tree = shapely.STRtree([f.poly for f in fs])
        uv, col = [], []
        for x, y, _ in mesh['vertices']:
            cand = tree.query(Point(x, y).buffer(.05))
            best = None
            for i in cand:
                d = fs[i].poly.distance(Point(x, y))
                if best is None or d < best[0]:
                    best = (d, i)
            f = fs[best[1]] if best else fs[0]
            uv.append(_attributes(f, (x, y))); col.append(round(f.strength, 3))
        mesh['uv'] = uv; mesh['strength'] = col
        mesh['vertices'] = [[round(a, 4), round(b, 4), round(c, 4)] for a, b, c in mesh['vertices']]
        layers[kind] = mesh
        audit[kind] = {'features': len(fs), 'vertices': len(mesh['vertices']), 'triangles': len(mesh['triangles']) // 3,
                       'area_m2': round(geom.area, 1)}
    return {'version': 1, 'source': 'tools/road_wear_v2.py (lanes_v1 network; seeded priors for patches/unmapped manholes)',
            'layers': layers, 'audit': audit,
            'encoding': 'per layer: vertices ENU m (z on the asphalt face), triangles, uv=[across 0..1, along m (strips) or 0..1 (rect/disc)], strength 0..1',
            'limitations': ['Patch locations and unmapped manholes are seeded priors, not surveyed defects',
                            'Wheel-path wear intensity follows road class, not measured traffic loading']}
