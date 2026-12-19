"""MIT. Kerbside parked vehicles from OSM parking tags (traffic v2).

Every traffic road whose OSM way carries parking:{left,right,both} / parking:lane:* = lane | parallel | marked |
diagonal | perpendicular | street_side | yes gets parked vehicles along that side of the carriageway, inside the
parking strip that tools/lane_model_v1.py already reserved in the road width. Vehicles are only placed where the
whole support footprint lies on the rendered asphalt, clear of every moving lane, away from junctions, crossings,
service-way accesses and bus stops. Occupancy (gaps) and models are seeded; models come from the regional mix.
Parked vehicles become static trips of lane_traffic_v1 (flag 'parked'), so they are tracked targets in the dataset.
"""
import hashlib
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from lane_model_v1 import lane_layout, traffic_eligible
from traffic_access_v2 import footprint_ok

OCCUPANCY = .75          # share of kerb length used by parked cars at the reference hour (prior)
PARK_TAGS = ('lane', 'parallel', 'marked', 'diagonal', 'perpendicular', 'street_side', 'yes', 'on_street', 'half_on_kerb')


def _rand(*key):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, key)).encode()).digest()[:8], 'little') / 2 ** 64


def _side_tag(tags, side):
    for k in (f'parking:{side}', 'parking:both', f'parking:lane:{side}', 'parking:lane:both'):
        if tags.get(k) in PARK_TAGS:
            orient = tags.get(f'parking:{side}:orientation') or tags.get('parking:both:orientation') or tags.get(k)
            return {'diagonal': 'diagonal', 'perpendicular': 'perpendicular'}.get(orient, 'parallel')
    return None


def place(scene, net, conv, mix, sampler, seed=7, exclusions=()):
    """Returns ([{'model', 'L', 'W', 'cls', 'body_type', 'position': (x, y), 'heading': rad, 'orientation'}], audit)."""
    pool = [m for b in ('sedan', 'hatchback', 'suv', 'pickup', 'taxi', 'van') for m in mix['by_body'].get(b, ())]
    if not pool:
        return [], {'parked': 0, 'reason': 'no car models in the regional mix'}
    shares = {b: s for b, s in mix['body_share'].items() if b in ('sedan', 'hatchback', 'suv', 'pickup', 'van')}
    lanes = [l for l in net.links if l.kind in ('lane', 'connector')]     # moving paths incl. junction connectors
    lane_lines = [LineString(l.p) for l in lanes]
    tree = shapely.STRtree(lane_lines)
    junctions = np.array([c['position'][:2] for c in net.clusters.values() if c['kind'] in ('junction', 'transition')] or [[1e9, 1e9]])
    excl = [(np.asarray(p, float), r) for p, r in exclusions]
    out, audit = [], {'roads_with_parking': 0, 'candidates': 0, 'rejected': {}}

    def reject(why):
        audit['rejected'][why] = audit['rejected'].get(why, 0) + 1

    def pick(key):
        r = _rand(seed, 'body', *key) * sum(shares.values()); body = sorted(shares)[-1]
        for b in sorted(shares):
            r -= shares[b]
            if r <= 0:
                body = b; break
        cands = [m for m in pool if m['body_type'] == body] or pool
        r = _rand(seed, 'model', *key) * sum(m['weight'] for m in cands)
        for m in cands:
            r -= m['weight']
            if r <= 0:
                return m
        return cands[-1]
    for road in scene['roads']:
        tags = road.get('tags', {})
        if not traffic_eligible(road):
            continue
        sides = {s: _side_tag(tags, s) for s in ('left', 'right')}
        if not any(sides.values()):
            continue
        audit['roads_with_parking'] += 1
        layout = lane_layout(road, conv)
        line = LineString([p[:2] for p in road['points']])
        if line.length < 30:
            continue
        for side, orient in sides.items():
            if orient is None:
                continue
            strip = layout.get(f'{side}_strip_m') or {'diagonal': 4.5, 'perpendicular': 5.0}.get(orient, 2.3)
            depth = {'diagonal': 4.5, 'perpendicular': 5.0}.get(orient, 2.3)
            off = road['width_m'] / 2 - min(strip, depth) / 2 - .15
            try:
                kerb = line.offset_curve(off if side == 'left' else -off)
            except (ValueError, shapely.errors.GEOSException):
                continue
            if kerb.is_empty or kerb.geom_type != 'LineString':
                continue
            s = 8. + 4 * _rand(seed, road['id'], side, 's0'); k = 0
            while s < kerb.length - 8.:
                k += 1
                m = pick((road['id'], side, k))
                along = m['length'] if orient == 'parallel' else (2.6 if orient == 'perpendicular' else 3.1)
                if _rand(seed, road['id'], side, k, 'occ') > OCCUPANCY:
                    s += along + 1.5; continue
                audit['candidates'] += 1
                c = kerb.interpolate(s + along / 2)
                a = kerb.interpolate(max(0., s + along / 2 - .5)); b = kerb.interpolate(min(kerb.length, s + along / 2 + .5))
                t = np.array([b.x - a.x, b.y - a.y]); t /= max(np.linalg.norm(t), 1e-9)
                p = np.array([c.x, c.y])
                s += along + (.8 + 1.6 * _rand(seed, road['id'], side, k, 'gap') if orient == 'parallel' else .4)
                if np.min(np.linalg.norm(junctions - p, axis=1)) < 18.:
                    reject('junction'); continue
                if any(np.linalg.norm(p - q) < r for q, r in excl):
                    reject('crossing_access_or_stop'); continue
                # face the travel direction of the nearest lane
                near = tree.query(Point(p).buffer(8.))
                if not len(near):
                    reject('no_lane'); continue
                j = min(near, key=lambda i: lane_lines[i].distance(Point(p)))
                lane = lanes[j]; d0 = lane_lines[j].project(Point(p))
                ht = lane.heading(d0)
                if float(ht @ t) < 0:
                    t = -t
                if orient != 'parallel':
                    ang = math.radians(90. if orient == 'perpendicular' else 60.)
                    n = np.array([-t[1], t[0]]) * (1 if side == 'left' else -1)
                    t = t * math.cos(ang) + n * math.sin(ang)
                L, W = m['length'], m['width']
                body = shapely.geometry.Polygon([p + t * L / 2 + np.array([-t[1], t[0]]) * W / 2, p + t * L / 2 - np.array([-t[1], t[0]]) * W / 2,
                                                 p - t * L / 2 - np.array([-t[1], t[0]]) * W / 2, p - t * L / 2 + np.array([-t[1], t[0]]) * W / 2])
                # clear of the widest body allowed on the lane (lane width + 0.12 m mirror tolerance) - wide trucks pass parked cars
                clash = any(lane_lines[i].buffer(lanes[i].width / 2 + .1).intersects(body) for i in tree.query(body.buffer(4.)))
                if clash:
                    reject('in_moving_lane'); continue
                if any(body.intersects(o['poly']) for o in out[-4:]):
                    reject('overlap'); continue
                if not footprint_ok(sampler, np.array([p - t * .5, p + t * .5]), L, W):
                    reject('off_asphalt'); continue
                out.append({'model': m['id'], 'L': L, 'W': W, 'cls': m['class'], 'body_type': m['body_type'], 'position': p,
                            'heading': math.atan2(t[1], t[0]), 'orientation': orient, 'poly': body})
    audit['parked'] = len(out)
    return out, audit
