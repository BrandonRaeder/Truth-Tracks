"""MIT. Interior trip ends for lane-level traffic: OSM service-road accesses (alleys, driveways, parking aisles).

Real urban traffic is not only through traffic from the extract edge: vehicles leave and enter parking lots, garages
and alleys along every block. Each OSM highway=service way (parking_aisle, alley, driveway, other service) whose end
meets a traffic road away from junctions becomes an access point on the adjacent kerb lane:
  * lead-in path  - the last metres of the service way (on its own pavement) into a smooth merge onto the kerb lane,
  * lead-out path - a smooth diverge from the kerb lane into the service way.
Only accesses whose whole manoeuvre footprint lies on the rendered asphalt (same mesh as native vehicle support) and
that turn off at a real angle are kept. Generation/attraction rates are documented priors per service kind (parking
aisles serve many spaces; driveways one property), scaled by time of day. Nothing is location-specific.
"""
import math

import numpy as np

STUB_M = 12.0          # metres of the service way used before/after the kerb
MERGE_M = 9.0          # lane distance over which the vehicle merges into / diverges from the kerb lane
RATE = {'parking_aisle': .03, 'service': .012, 'alley': .006, 'driveway': .003}   # veh/s at the peak-hour factor 1
EXCLUDED_SERVICE = {'emergency_access', 'drive-through', 'drive_through'}


def _resample(p, step=.5):
    p = np.asarray(p, dtype=float)[:, :2]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    p = p[np.r_[True, seg > 1e-4]]
    if len(p) < 2:
        return p
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(2, int(math.ceil(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.column_stack((np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])))


def _bezier(a, ta, b, tb, k, n=24, k2=None):
    c1 = a + ta * k; c2 = b - tb * (k if k2 is None else k2)
    u = np.linspace(0, 1, n)[:, None]
    return (1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * c1 + 3 * (1 - u) * u ** 2 * c2 + u ** 3 * b


def _project(link, q):
    d = np.linalg.norm(link.p - q, axis=1); i = int(np.argmin(d))
    best = (float(d[i]), float(link.s[i]))
    for j in (i - 1, i):
        if j < 0 or j + 1 >= len(link.p):
            continue
        a, b = link.p[j], link.p[j + 1]; ab = b - a; L2 = float(ab @ ab)
        if L2 < 1e-12:
            continue
        u = float(np.clip((q - a) @ ab / L2, 0, 1)); x = a + ab * u
        dist = float(np.linalg.norm(q - x))
        if dist < best[0]:
            best = (dist, float(link.s[j] + u * (link.s[j + 1] - link.s[j])))
    return best


def footprint_ok(sampler, path, L, W, zref=0., step=1.0):
    """Inset footprint (0.32 L, 0.35 W) of a vehicle along `path` must lie on the asphalt with a planar fit (checked
    every `step` metres)."""
    P = _resample(path, .5)
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    hx, hy = L * .32, W * .35
    for s in np.arange(0, S[-1] + 1e-9, step):
        x = np.interp(s, S, P[:, 0]); y = np.interp(s, S, P[:, 1])
        x2 = np.interp(min(s + .5, S[-1]), S, P[:, 0]); y2 = np.interp(min(s + .5, S[-1]), S, P[:, 1])
        x1 = np.interp(max(s - .5, 0), S, P[:, 0]); y1 = np.interp(max(s - .5, 0), S, P[:, 1])
        h = math.atan2(y2 - y1, x2 - x1); f = np.array([math.cos(h), math.sin(h)]); n = np.array([-f[1], f[0]])
        hs = []
        for ox, oy in ((hx, hy), (hx, -hy), (-hx, -hy), (-hx, hy)):
            q = np.array([x, y]) + f * ox + n * oy
            z = sampler.at(q[0], q[1], zref)
            if z is None:
                return False
            hs.append(z)
        zref = sum(hs) / 4
        if abs(hs[0] - hs[1] + hs[2] - hs[3]) / 2 >= .18:
            return False
    return True


def _crosses_other(net, lane, path, W):
    lo = path.min(axis=0) - 12; hi = path.max(axis=0) + 12
    for l in net.links:
        if l is lane or l.p[:, 0].max() < lo[0] or l.p[:, 0].min() > hi[0] or l.p[:, 1].max() < lo[1] or l.p[:, 1].min() > hi[1]:
            continue
        if l.kind == 'connector' and (l.from_link is lane or l.to_link is lane):
            continue
        d = np.min(np.linalg.norm(l.p[:, None, :] - path[None, :, :], axis=2))
        if d < l.width / 2 + W / 2 + .2:
            return True
    return False


class Access:
    __slots__ = ('id', 'kind', 'lane', 's', 'lead', 'out', 'rate', 'kerb', 'busy_until', 'osm')

    def to_json(self):
        return {'id': self.id, 'kind': self.kind, 'lane': self.lane.id, 's_m': round(self.s, 2), 'osm_way': self.osm,
                'kerb_enu': [round(float(v), 3) for v in self.kerb], 'rate_vps_peak': self.rate}


def access_points(net, scene, sampler, probe=(5.2, 2.1)):
    """Accesses on routable kerb lanes; probe = (length, width) of the reference vehicle for the footprint check."""
    lanes = [l for l in net.links if l.kind == 'lane']
    if not lanes:
        return [], {}
    bbox = np.array([[l.p[:, 0].min(), l.p[:, 1].min(), l.p[:, 0].max(), l.p[:, 1].max()] for l in lanes])
    junction_pos = np.array([c['position'][:2] for c in net.clusters.values() if c['kind'] in ('junction', 'transition')] or [[1e9, 1e9]])
    out, audit = [], {'candidates': 0, 'kept': 0, 'rejected': {}}

    def reject(why):
        audit['rejected'][why] = audit['rejected'].get(why, 0) + 1
    for r in scene['roads']:
        tags = r.get('tags', {})
        if tags.get('highway') != 'service' or tags.get('access') in ('no', 'private_no') or tags.get('service') in EXCLUDED_SERVICE:
            continue
        kind = tags.get('service') if tags.get('service') in RATE else 'service'
        pts = _resample(r['points'], .5)
        if len(pts) < 4:
            continue
        for end in (0, -1):
            audit['candidates'] += 1
            p = pts[end]; inward = pts[::-1] if end == -1 else pts       # from the meeting point into the service way
            near = [l for l, b in zip(lanes, bbox) if b[0] - 12 <= p[0] <= b[2] + 12 and b[1] - 12 <= p[1] <= b[3] + 12]
            best = None
            for l in near:
                d, s = _project(l, p)
                if d < 10. and (best is None or d < best[0]):
                    best = (d, s, l)
            if best is None:
                reject('no_traffic_lane_near'); continue
            # the kerb lane on the service way's side: nearest lane to the first service-way point that lies
            # outside every carriageway lane (wide one-way streets: the outermost lane, not an inner one)
            S_in = np.r_[0, np.cumsum(np.linalg.norm(np.diff(inward, axis=0), axis=1))]
            q4 = None
            for k0, x in enumerate(inward):
                clear = min(_project(l, x)[0] - l.width / 2 for l in near)
                if clear > .8:
                    q4 = x; break
            if q4 is None:
                reject('no_adjacent_kerb_lane'); continue
            cand = sorted(((_project(l, q4), l) for l in near), key=lambda x: x[0][0])
            (dk, sk), lane = cand[0]
            if dk > lane.width / 2 + 9. or abs(_project(lane, p)[0]) > 12.:
                reject('no_adjacent_kerb_lane'); continue
            if lane.id not in net.good:
                reject('kerb_lane_not_routable'); continue
            if sk < 15. or sk > lane.length - 25.:
                reject('too_close_to_junction'); continue
            if np.min(np.linalg.norm(junction_pos - p, axis=1)) < 20.:
                reject('too_close_to_junction'); continue
            # the service way must leave the carriageway at an angle (not run along it)
            tan = lane.heading(sk); side = np.array([-tan[1], tan[0]])
            away = q4 - lane.point(sk)
            if np.linalg.norm(away) < 1e-6:
                reject('degenerate'); continue
            lat = float(away @ side) / np.linalg.norm(away)
            if abs(lat) < math.sin(math.radians(35.)):
                reject('parallel_service_way'); continue
            # kerb crossing: first point of the service way clear of every carriageway lane (q4, index k0)
            if S_in[-1] - S_in[k0] < STUB_M:
                reject('service_way_too_short'); continue
            kerb = inward[k0]
            ks = np.searchsorted(S_in, S_in[k0] + STUB_M)
            stub = inward[k0:ks + 1][::-1]                  # far end -> kerb (driving out)
            d_out = stub[-1] - stub[-2]; d_out = d_out / max(np.linalg.norm(d_out), 1e-9)
            s_ins = min(lane.length - 20., sk + MERGE_M)
            a = lane.point(s_ins); ta = lane.heading(s_ins)
            merge = _bezier(kerb, d_out, a, ta, 1.2, k2=5.0)
            lead = np.vstack((stub, merge[1:]))
            s_div = max(5., sk - MERGE_M)
            b = lane.point(s_div); tb = lane.heading(s_div)
            diverge = _bezier(b, tb, kerb, -d_out, 5.0, k2=1.2)
            outp = np.vstack((diverge, stub[::-1][1:]))
            if not footprint_ok(sampler, lead, *probe) or not footprint_ok(sampler, outp, *probe):
                reject('manoeuvre_off_asphalt'); continue
            # the manoeuvre may only touch its own kerb lane: stub and merge clear of every other lane/connector
            if _crosses_other(net, lane, np.vstack((lead, outp)), probe[1]):
                reject('crosses_other_lanes'); continue
            if any(o.lane is lane and abs(o.s - sk) < 20. for o in out):
                reject('duplicate_on_lane'); continue
            acc = Access(); acc.id = len(out); acc.kind = kind; acc.lane = lane; acc.s = float(sk)
            acc.lead = (lane, s_ins, _resample(lead, .5)); acc.out = (lane, s_div, _resample(outp, .5))
            acc.rate = RATE[kind]; acc.kerb = kerb; acc.busy_until = -1e9; acc.osm = r.get('id')
            out.append(acc)
    audit['kept'] = len(out)
    audit['by_kind'] = {k: sum(1 for a in out if a.kind == k) for k in sorted(RATE)}
    return out, audit
