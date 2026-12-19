"""MIT. Crowds v3 preparation layers, called by tools/prepare_crowd_v1.py (block `crowd_v3` of the crowd navigation file).

  appearance        regional appearance priors at the scene origin (tools/regional_appearance_v1.py: NCD-RisC stature and BMI
                    by country + documented skin/hair subregion priors).
  seating           CC0 benches (OSM amenity=bench / leisure=picnic_table nodes, bus stops tagged bench=yes) and cafe table sets
                    (OSM cafe/restaurant/bar/pub/fast_food/ice_cream nodes tagged outdoor_seating=yes). Each prop is placed beside
                    the nearest walk corridor (outside every corridor, buildings, water and carriageway), facing the path, within
                    8 m of the mapped node; nodes without such a spot are skipped (counted). Seats carry an access point on the
                    corridor edge; props become 'seat' destinations.
  queues            per transit destination: queue slots along the kerb behind the stop, 0.75 m apart, validated walkable.
  vehicles          from the scene's lane_traffic_v1 replay (TTL1 binary, dataset clock): per crossing edge, the time windows
                    in which any moving (>= 0.5 m/s) vehicle footprint (3 discs along its axis, radius = half width) is within 0.5 m
                    of the crossing corridor (vehicles held at stop lines / in queues are not conflicts); per transit stop, bus dwell windows (bus within 15 m of the stop, speed < 0.6 m/s
                    for >= 3 s). Pedestrians gap-accept against these windows, so the crowd stays a pure function of time and
                    consistent with the rendered traffic. Outside [0, duration] nothing is known (documented).
"""
import hashlib
import math
import struct
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.affinity import rotate, translate

ROOT = Path(__file__).resolve().parents[1]
PROPS = {  # footprint (depth along facing x, width along y), seats (x, y, yaw offset), extra items
    'bench': dict(depth=.62, width=1.76, seats=[(0., -.5, 0.), (0., 0., 0.), (0., .5, 0.)], items=[('bench', 0., 0., 0.)]),
    'cafe_set': dict(depth=.75, width=1.75, seats=[(0., -.6, math.pi / 2), (0., .6, -math.pi / 2)],
                     items=[('cafe_table', 0., 0., 0.), ('cafe_chair', 0., -.6, math.pi / 2), ('cafe_chair', 0., .6, -math.pi / 2)]),
}
CAFE_AMENITY = ('cafe', 'restaurant', 'bar', 'pub', 'fast_food', 'ice_cream')


def corridor_polys(nodes, edges, node_radius):
    out = []
    for a, b, e in edges:
        A, B = np.array(nodes[a]), np.array(nodes[b]); d = B - A; L = float(np.hypot(*d))
        if L < 1e-6: continue
        d /= L; n = np.array([-d[1], d[0]])
        out.append(Polygon([A + n * e['lw'], B + n * e['lw'], B - n * e['rw'], A - n * e['rw']]))
    for i, r in enumerate(node_radius):
        if r > .05: out.append(Point(nodes[i]).buffer(r, 12))
    return shapely.union_all(out)


def place_props(pois, lat0, lon0, local_point, core, nodes, edges, node_radius, etree, edge_lines, blocked, zat, log):
    """Benches and cafe sets beside walk corridors. Returns props, seats, dests (kind 'seat'), stats."""
    walk = corridor_polys(nodes, edges, node_radius)
    props, seats, dests = [], [], []; stats = {}
    taken = []
    def bump(k): stats[k] = stats.get(k, 0) + 1
    cand = []
    for el in (pois or {}).get('elements', []):
        if el.get('type') != 'node': continue
        t = el.get('tags', {})
        kind = None
        if t.get('amenity') == 'bench' or t.get('leisure') == 'picnic_table' or (t.get('highway') == 'bus_stop' and t.get('bench') == 'yes'): kind = 'bench'
        elif t.get('amenity') in CAFE_AMENITY and t.get('outdoor_seating') == 'yes': kind = 'cafe_set'
        elif t.get('leisure') == 'outdoor_seating': kind = 'cafe_set'
        if kind: cand.append((el['id'], kind, local_point(el['lat'], el['lon'], lat0, lon0, None)[:2], t))
    for osm_id, kind, xy, tags in sorted(cand, key=lambda c: c[0]):
        if not core.contains(Point(xy)): bump(kind + '_outside_core'); continue
        spec = PROPS[kind]; n_sets = 2 if kind == 'cafe_set' else 1
        hits = etree.query(Point(xy).buffer(8.))
        if not len(hits): bump(kind + '_far'); continue
        placed = 0
        # Candidate spots: along each nearby edge, both sides, just outside its corridor.
        options = []
        for ei in sorted(int(h) for h in hits):
            a, b, e = edges[ei]
            if e['kind'] in ('crossing', 'steps'): continue
            A, B = np.array(nodes[a]), np.array(nodes[b]); d = B - A; L = float(np.hypot(*d))
            if L < 2.: continue
            d /= L; nrm = np.array([-d[1], d[0]])
            t0 = float(np.clip(np.dot(np.array(xy) - A, d), 1., L - 1.))
            for side, hw in ((1., e['lw']), (-1., e['rw'])):
                for k in range(-4, 5):
                    t = t0 + k * 1.0 * spec['width'] * .6
                    if t < .8 or t > L - .8: continue
                    off = hw + .08 + spec['depth'] / 2
                    c = A + d * t + nrm * side * off
                    yaw = math.atan2(-nrm[1] * side, -nrm[0] * side)  # face the path
                    options.append((float(np.hypot(*(c - np.array(xy)))) + .3 * abs(k), ei, c, yaw, A + d * t + nrm * side * max(0., hw - .45)))
        options.sort(key=lambda o: (round(o[0], 3), o[1]))
        for dist, ei, c, yaw, access in options:
            if placed >= n_sets or dist > 8.: break
            fp = Polygon([(-spec['depth'] / 2, -spec['width'] / 2), (spec['depth'] / 2, -spec['width'] / 2), (spec['depth'] / 2, spec['width'] / 2), (-spec['depth'] / 2, spec['width'] / 2)])
            fp = translate(rotate(fp, yaw, origin=(0, 0), use_radians=True), c[0], c[1])
            if fp.intersects(walk) or not core.contains(fp) or any(fp.buffer(.3).intersects(q) for q in taken): continue
            if len(blocked.tree.query(fp, predicate='intersects')) if blocked.tree is not None else False: continue
            taken.append(fp); pid = len(props); z = zat(c)
            cy, sy = math.cos(yaw), math.sin(yaw)
            items = [dict(mesh=m, xy=[round(c[0] + cy * x - sy * y, 3), round(c[1] + sy * x + cy * y, 3)], yaw=round(yaw + dy, 4)) for m, x, y, dy in spec['items']]
            props.append(dict(id=pid, kind=kind, xy=[round(c[0], 3), round(c[1], 3)], z=round(z, 3), yaw=round(yaw, 4), items=items, osm_node=osm_id, edge=ei))
            first = len(seats)
            for sx, sy_, syaw in spec['seats']:
                p = (c[0] + cy * sx - sy * sy_, c[1] + sy * sx + cy * sy_)
                acc = np.array(access) + np.array([-sy, cy]) * sy_  # one access point per seat, as far apart as the seats
                seats.append(dict(prop=pid, xy=[round(p[0], 3), round(p[1], 3)], z=round(z, 3), yaw=round(yaw + syaw, 4), access=[round(float(acc[0]), 3), round(float(acc[1]), 3)], edge=ei))
            ea, eb, _ = edges[ei]; A, B = np.array(nodes[ea]), np.array(nodes[eb]); AB = B - A
            tp = float(np.clip(np.dot(np.array(access) - A, AB) / max(1e-9, AB @ AB), 0, 1))
            dests.append(dict(kind='seat', xy=[round(float(access[0]), 3), round(float(access[1]), 3)], z=round(zat(access), 3), edge=ei, t=round(tp, 4),
                              weight=2.5 if kind == 'bench' else 3.5, building=None, use=kind, facing=round(yaw, 4), seats=[first, len(seats)]))
            placed += 1; bump(kind)
        if not placed: bump(kind + '_no_free_spot')
    log(f'v3 seating props={len(props)} seats={len(seats)} {stats}')
    return props, seats, dests, stats


def queue_slots(dest, nodes, edges, walkable, n=10, gap=.75):
    """Slots behind a transit stop along its edge (away from the edge midpoint toward the longer side), facing the road."""
    a, b, e = edges[dest['edge']]; A, B = np.array(nodes[a]), np.array(nodes[b]); d = B - A; L = float(np.hypot(*d)) or 1; d /= L
    p0 = np.array(dest['xy']); t = float(np.dot(p0 - A, d))
    sgn = 1. if L - t > t else -1.
    face = np.array([math.cos(dest['facing']), math.sin(dest['facing'])])
    lat = face - d * float(face @ d); ln = float(np.hypot(*lat))
    lat = lat / ln if ln > 1e-6 else np.zeros(2)
    slots = []
    for k in range(n):
        q = p0 + d * sgn * gap * k + lat * .35
        if not walkable(q): q = p0 + d * sgn * gap * k
        if not walkable(q): break
        slots.append([round(float(q[0]), 3), round(float(q[1]), 3)])
    return slots


def read_ttl1(path):
    raw = Path(path).read_bytes(); magic, ver, nveh, ticks, dt = struct.unpack_from('<4sIIId', raw, 0); assert magic == b'TTL1'
    off = struct.calcsize('<4sIIId'); out = []
    for _ in range(nveh):
        n, = struct.unpack_from('<I', raw, off); off += 4
        P = np.frombuffer(raw, '<f8', n * 3, off).reshape(n, 3); off += n * 24
        SV = np.frombuffer(raw, '<f8', ticks * 2, off).reshape(ticks, 2); off += ticks * 16
        out.append((P, SV))
    return out, ticks, dt


def vehicle_layers(scene, nodes, edges, dests, log):
    lt = scene.get('lane_traffic_v1')
    if not isinstance(lt, dict) or not lt.get('file'): return None
    path = ROOT / lt['file']
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != lt.get('sha256'): log('v3 vehicles: lane_traffic_v1 file missing or hash mismatch'); return None
    tracks, ticks, dt = read_ttl1(path); meta = lt.get('vehicles') or []
    cross = [(i, a, b, e) for i, (a, b, e) in enumerate(edges) if e['kind'] == 'crossing']
    zones = [LineString([nodes[a], nodes[b]]).buffer(max(e['lw'], e['rw']) + .5, cap_style='flat') for _, a, b, e in cross]
    ztree = shapely.STRtree(zones) if zones else None
    transit = [(k, d) for k, d in enumerate(dests) if d['kind'] == 'transit']
    ttree = shapely.STRtree([Point(d['xy']).buffer(15.) for _, d in transit]) if transit else None
    occ = {}; dwell = {}; skipped = 0
    for vi, (P, SV) in enumerate(tracks):
        m = meta[vi] if vi < len(meta) else {}
        if m.get('parked'): skipped += 1; continue
        s = SV[:, 0]; v = SV[:, 1]; live = np.where(s >= 0)[0]
        if not len(live): continue
        seg = np.hypot(*np.diff(P[:, :2], axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)])
        if cum[-1] < 1.: skipped += 1; continue
        half_l = float(m.get('length_m', 4.5)) / 2; r = float(m.get('width_m', 1.9)) / 2
        def at(sv):
            x = np.interp(sv, cum, P[:, 0]); y = np.interp(sv, cum, P[:, 1]); return np.column_stack((x, y))
        sl = s[live]; c = at(sl); f = at(np.minimum(sl + half_l * .8, cum[-1])); bk = at(np.maximum(sl - half_l * .8, 0))
        moving = v[live] >= .5  # vehicles held at a stop line / in a queue are not a threat (pedestrians pass in front)
        if ztree is not None and moving.any():
            for pts in (c, f, bk):
                qi, zi = ztree.query(shapely.buffer(shapely.points(pts[moving]), r), predicate='intersects')
                mv = live[moving]
                for q, z in zip(qi, zi): occ.setdefault(int(z), set()).add(int(mv[q]))
        if ttree is not None and m.get('class') == 'bus':
            qi, zi = ttree.query(shapely.points(c), predicate='intersects')
            hits = {}
            for q, z in zip(qi, zi):
                if v[live[q]] < .6: hits.setdefault(int(z), []).append(int(live[q]))
            for z, tk in hits.items():
                for t0, t1 in runs(sorted(tk)):
                    if (t1 - t0) * dt >= 3.: dwell.setdefault(transit[z][0], []).append([round(t0 * dt, 2), round(t1 * dt, 2)])
    windows = []
    for z, tk in occ.items():
        for t0, t1 in runs(sorted(tk)):
            windows.append([cross[z][0], -1e6 if t0 == 0 else round(t0 * dt - dt, 2), 1e6 if t1 >= ticks - 1 else round(t1 * dt + dt, 2)])
    windows.sort()
    log(f'v3 vehicles: tracks={len(tracks)} skipped_static={skipped} crossing_windows={len(windows)} crossings_with_traffic={len(occ)}/{len(cross)} bus_dwells={sum(len(x) for x in dwell.values())}')
    return dict(source=dict(file=lt['file'], sha256=lt['sha256'], duration_s=lt.get('duration_s'), dt_s=dt, clock='dataset seconds (same clock as the traffic replay and signal heads)'),
                zone='crossing corridor buffered by 0.5 m; vehicle = 3 discs (rear, centre, front at +-0.4 length) of radius half width, only while moving >= 0.5 m/s',
                crossing_windows=windows, bus_dwells={str(k): sorted(v) for k, v in dwell.items()},
                note='Windows open at -1e6 when the vehicle was already in the zone at t=0 and close at +1e6 when still there at the end; nothing is known outside [0, duration].')


def runs(ticks_sorted, gap=2):
    out = []
    for t in ticks_sorted:
        if out and t - out[-1][1] <= gap: out[-1][1] = t
        else: out.append([t, t])
    return out
