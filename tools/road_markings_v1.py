"""MIT. Lane markings from the lane network: lane lines, centre lines, edge lines, stop/yield lines,
crosswalks (junction + mapped mid-block) and turn arrows, split by paint colour.

Geometry only (shapely polygons, ENU metres); the caller conforms paint to the rendered asphalt.
Dimensions follow published practice (MUTCD part 3 for yellow-centre regions, Vienna-convention style
otherwise) as documented priors - not surveyed markings.
"""
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from lane_network_v1 import arclen, normals, resample, smooth


def _offset_line(centre, nrm, station, offset, a, b):
    """Polyline at lateral `offset` (+right) for stations [a, b] of an index-aligned centreline."""
    if b - a < .05:
        return None
    t = np.r_[a, station[(station > a) & (station < b)], b]
    x = np.interp(t, station, centre[:, 0]); y = np.interp(t, station, centre[:, 1])
    nx = np.interp(t, station, nrm[:, 0]); ny = np.interp(t, station, nrm[:, 1])
    pts = np.column_stack((x + nx * offset, y + ny * offset))
    return LineString(pts)


def _stripe(centre, nrm, station, offset, a, b, width):
    line = _offset_line(centre, nrm, station, offset, a, b)
    return None if line is None else line.buffer(width / 2, cap_style='flat', join_style='mitre')


def _dashed(centre, nrm, station, offset, a, b, width, dash, gap, phase=0.):
    parts = []
    s = a + phase
    while s < b:
        e = min(s + dash, b)
        if e - s > .3:
            parts.append(_stripe(centre, nrm, station, offset, s, e, width))
        s += dash + gap
    return [p for p in parts if p is not None]


def _frame(centre, nrm, station, s):
    p = np.array([np.interp(s, station, centre[:, 0]), np.interp(s, station, centre[:, 1])])
    n = np.array([np.interp(s, station, nrm[:, 0]), np.interp(s, station, nrm[:, 1])])
    n /= max(np.linalg.norm(n), 1e-9)
    return p, n, np.array([-n[1], n[0]])   # point, right normal, forward tangent


def _local(poly_pts, origin, forward, left):
    pts = [origin + forward * x + left * y for x, y in poly_pts]
    return Polygon(pts)


def _arrow(path, head_len, head_w, shaft_w=.16):
    path = np.asarray(path, dtype=float)
    d = path[-1] - path[-2]; d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])
    tip = path[-1] + d * head_len
    head = Polygon([path[-1] + n * head_w / 2, tip, path[-1] - n * head_w / 2])
    return unary_union([LineString(path).buffer(shaft_w / 2, cap_style='flat', join_style='mitre'), head])


def _arrow_polys(kinds, origin, forward, left):
    """Turn arrow in a lane (local x forward, y left), ~5 m long: through / left / right and combinations."""
    shapes = []
    if 'through' in kinds:
        shapes.append(_arrow([(0, 0), (3.6, 0)], 1.4, .75))
    for turn, sign in (('left', 1), ('right', -1)):
        if turn in kinds:
            x0 = 1.0 if 'through' in kinds else 0.
            shapes.append(_arrow([(x0, 0), (x0 + 2.3, 0), (x0 + 2.9, .55 * sign)], 1.1, .75))
    if not shapes:
        return None
    geom = unary_union(shapes)
    m = np.array([[forward[0], left[0]], [forward[1], left[1]]])
    from shapely import affinity
    return affinity.affine_transform(geom, [m[0, 0], m[0, 1], m[1, 0], m[1, 1], origin[0], origin[1]])


def markings(net, scene, conv):
    white, yellow = [], []
    audit = {'lane_lines_m': 0., 'centre_lines_m': 0., 'edge_lines_m': 0., 'stop_lines': 0, 'yield_lines': 0,
             'crosswalks_junction': 0, 'crosswalks_midblock': 0, 'turn_arrows': 0, 'twltl_m': 0.}
    W = conv['line_width_m']
    centre_colour = yellow if conv['centre_colour'] == 'yellow' else white
    edge_colour = yellow if conv['edge_colour'] == 'yellow' else white
    lane_dash, lane_gap = conv['lane_dash_m']
    c_dash, c_gap = conv['centre_dash_m']
    for e in net.edges:
        if e.get('internal') or e.get('too_short') or 'centre' not in e:
            continue
        L = e['layout']
        c, t = e['centre'], e['station']
        nrm, _ = normals(c)
        a, b = float(t[0]), float(t[-1])
        offs = e['lane_offsets']
        slots = [(o, w, 'f') for o, w in offs['forward']] + [(o, w, 'b') for o, w in offs['backward']] + \
                [(o, w, 'c') for o, w in offs['centre']]
        slots.sort(key=lambda x: x[0])
        ca, cb = e['ca'], e['cb']
        ctl_a = net.clusters[ca].get('control', {}).get(f"{e['id']}a")
        ctl_b = net.clusters[cb].get('control', {}).get(f"{e['id']}b")
        controlled = {'a': ctl_a in ('signal', 'stop', 'yield'), 'b': ctl_b in ('signal', 'stop', 'yield')}
        solid_zone = 15.
        major = L['rank'] >= 6 or L['forward'] + L['backward'] >= 4
        unmarked_minor = L['class'] in ('residential', 'living_street', 'service') and not L['explicit_lanes']
        for (o1, w1, k1), (o2, w2, k2) in zip(slots[:-1], slots[1:]):
            x = (o1 + w1 / 2 + o2 - w2 / 2) / 2
            if k1 == k2 and k1 in 'fb':
                # same-direction lane line; solid near a controlled stop line at the travel end
                end_ctl = controlled['b'] if k1 == 'f' else controlled['a']
                if k1 == 'f':
                    da, db = a, (b - solid_zone if end_ctl else b)
                    segs = _dashed(c, nrm, t, x, da, db, W, lane_dash, lane_gap, phase=lane_gap / 2)
                    if end_ctl and db < b:
                        segs.append(_stripe(c, nrm, t, x, max(db, a), b, W))
                else:
                    da, db = (a + solid_zone if end_ctl else a), b
                    segs = _dashed(c, nrm, t, x, da, db, W, lane_dash, lane_gap, phase=lane_gap / 2)
                    if end_ctl and da > a:
                        segs.append(_stripe(c, nrm, t, x, a, min(da, b), W))
                white.extend(s for s in segs if s is not None)
                audit['lane_lines_m'] += b - a
            elif {k1, k2} == {'f', 'b'}:
                if unmarked_minor:
                    continue
                if conv['centre_colour'] == 'yellow' and (major or L['class'] in ('secondary', 'primary', 'trunk')):
                    for dx in (-(W / 2 + .05), W / 2 + .05):     # double solid yellow
                        centre_colour.append(_stripe(c, nrm, t, x + dx, a, b, W))
                elif major and L['rank'] >= 7:
                    centre_colour.append(_stripe(c, nrm, t, x, a, b, W))
                else:
                    centre_colour.extend(_dashed(c, nrm, t, x, a, b, W, c_dash, c_gap, phase=c_gap / 2))
                audit['centre_lines_m'] += b - a
            elif 'c' in (k1, k2):
                # two-way left-turn lane: solid outer line beside traffic, broken inner line beside the centre lane
                inner_dir = 1 if k1 == 'c' else -1
                centre_colour.append(_stripe(c, nrm, t, x - inner_dir * (W / 2 + .05), a, b, W))
                centre_colour.extend(_dashed(c, nrm, t, x + inner_dir * (W / 2 + .05), a, b, W, c_dash, c_gap))
                audit['twltl_m'] += b - a
        # edge lines
        left_edge, right_edge = offs['carriageway']
        draw_edges = L['rank'] >= 6 or conv['edge_colour'] == 'yellow' and L['rank'] >= 5 or \
            (scene_context(e) == 'sparse' and L['rank'] >= 4)
        for side, off, strip in (('left', left_edge, L['left_strip_m']), ('right', right_edge, L['right_strip_m'])):
            if not draw_edges and strip <= 0:
                continue
            inset = .25 if strip <= 0 else 0.
            pos = off + inset if side == 'left' else off - inset
            colour = edge_colour
            if conv['centre_colour'] == 'yellow' and L['oneway'] and side == 'left' and strip <= 0:
                colour = yellow   # MUTCD: left edge of one-way roadways is yellow
            colour.append(_stripe(c, nrm, t, pos, a, b, W if strip <= 0 else .1))
            audit['edge_lines_m'] += b - a
        # stop/yield lines, crosswalks, arrows at both ends
        full = smooth(resample(e['pts'], 1.0)); fs = arclen(full); fn, _ = normals(full)
        for end, ctl, cid in (('b', ctl_b, cb), ('a', ctl_a, ca)):
            cl = net.clusters[cid]
            if cl['kind'] != 'junction':
                continue
            incoming = offs['forward'] if end == 'b' else offs['backward']
            stop_s = (b - .25) if end == 'b' else (a + .25)
            if incoming and ctl in ('signal', 'stop', 'yield'):
                lo = min(o - w / 2 for o, w in incoming); hi = max(o + w / 2 for o, w in incoming)
                if ctl in ('signal', 'stop'):
                    white.append(LineString([tuple(_frame(c, nrm, t, stop_s)[0] + _frame(c, nrm, t, stop_s)[1] * lo),
                                             tuple(_frame(c, nrm, t, stop_s)[0] + _frame(c, nrm, t, stop_s)[1] * hi)]).buffer(
                        conv['stop_line_width_m'] / 2, cap_style='flat'))
                    audit['stop_lines'] += 1
                else:
                    p, n, f = _frame(c, nrm, t, stop_s)
                    fwd = f if end == 'b' else -f
                    y = lo + .15
                    while y + .6 <= hi:
                        base0 = p + n * y; base1 = p + n * (y + .6)
                        tip = p + n * (y + .3) - fwd * .9
                        white.append(Polygon([base0, base1, tip])); y += .9
                    audit['yield_lines'] += 1
            if net._crosswalk(e, cl):
                # band beyond the stop line toward the junction, curb to curb
                if end == 'b':
                    s0, s1 = b + 1.0, b + 1.0 + net.crosswalk_depth
                else:
                    s0, s1 = a - 1.0 - net.crosswalk_depth, a - 1.0
                if s0 >= 0 and s1 <= fs[-1]:
                    half = e['width'] / 2
                    bar, gap = (.6, .6) if conv['crosswalk_style'] == 'continental' else (.5, .5)
                    y = -half + .3
                    while y + bar <= half - .3:
                        white.append(_stripe(full, fn, fs, y + bar / 2, s0, s1, bar)); y += bar + gap
                    audit['crosswalks_junction'] += 1
            # turn arrows on approaches with explicit turn lanes
            lanes = net._approach_lanes(e['id'], end, True)
            explicit = (L['turn_forward'] if end == 'b' else L['turn_backward']) is not None
            if lanes and explicit and ctl != 'priority':
                for lane, (o, w) in zip(lanes, incoming):
                    kinds = lane.allowed or set()
                    for back in (6., 30.):
                        if lane.length < back + 8:
                            continue
                        ss = (b - back) if end == 'b' else (a + back)
                        p, n, f = _frame(c, nrm, t, ss)
                        fwd = f if end == 'b' else -f
                        origin = p + n * o
                        left = np.array([-fwd[1], fwd[0]])
                        arrow = _arrow_polys(kinds, origin, fwd, left)
                        if arrow is not None:
                            white.append(arrow); audit['turn_arrows'] += 1
    # mid-block mapped crossings on traffic roads (outside junction setbacks)
    junction_zones = unary_union([Point(cl['position']).buffer(25) for cl in net.clusters.values() if cl['kind'] == 'junction'])
    for node in net.osm.get('crossings', []):
        tags = node['tags']
        marked = tags.get('crossing') in ('zebra', 'marked', 'uncontrolled', 'traffic_signals') or \
            tags.get('crossing:markings') not in (None, 'no') or tags.get('crossing_ref') == 'zebra'
        if not marked or tags.get('crossing') in ('unmarked', 'no'):
            continue
        q = Point(node['position'])
        if junction_zones.contains(q):
            continue
        best = None
        for e in net.edges:
            if e.get('internal') or 'centre' not in e:
                continue
            d = LineString(e['centre']).distance(q)
            if d < 1.5 and (best is None or d < best[0]):
                best = (d, e)
        if best is None:
            continue
        e = best[1]
        c, t = e['centre'], e['station']; nrm, _ = normals(c)
        s = float(LineString(c).project(q)) + float(t[0])
        if s - 1.6 < t[0] or s + 1.6 > t[-1]:
            continue
        half = e['width'] / 2
        y = -half + .3
        bar, gap = (.6, .6) if conv['crosswalk_style'] == 'continental' else (.5, .5)
        while y + bar <= half - .3:
            white.append(_stripe(c, nrm, t, y + bar / 2, s - 1.5, s + 1.5, bar)); y += bar + gap
        audit['crosswalks_midblock'] += 1
    white = [g for g in white if g is not None and not g.is_empty]
    yellow = [g for g in yellow if g is not None and not g.is_empty]
    for k in ('lane_lines_m', 'centre_lines_m', 'edge_lines_m', 'twltl_m'):
        audit[k] = round(audit[k], 1)
    return unary_union(white) if white else Polygon(), unary_union(yellow) if yellow else Polygon(), audit


def scene_context(edge):
    return 'built_up'   # edge-level context is recorded on roads; urban scenes default to built-up
