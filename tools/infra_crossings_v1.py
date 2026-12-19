"""MIT. Level-crossing holds for lane traffic (tools/lane_traffic_v1.py): where a lane link crosses a railway level crossing
of the scene's infrastructure_v1 key, road vehicles stop short of the tracks while the crossing is closed (closure
intervals from the train schedules, tools/infra_trains_v1.py, recording clock). Absent key / crossings -> no holds."""
import numpy as np


def holds(net, scene, margin=4.5):
    """lane link id -> [(stop station on the link, [(t0, t1), ...])]."""
    key = (scene or {}).get('infrastructure_v1') or {}
    xs = key.get('level_crossings') or []
    if not xs:
        return {}
    from shapely.geometry import LineString, Point
    out = {}
    for l in net.links:
        if l.kind != 'lane' or l.p is None or len(l.p) < 2:
            continue
        ln = LineString(l.p[:, :2])
        for c in xs:
            if not c.get('closures'):
                continue
            pt = Point(c['xy'])
            if ln.distance(pt) > 6.:
                continue
            s = float(ln.project(pt))
            out.setdefault(l.id, []).append((max(0., s - margin), [(float(a), float(b)) for a, b in c['closures']]))
    return out


def gap(holds_for_lane, veh_s, veh_half_len, t_rec):
    """Stop gap (m) for a vehicle at veh_s when a crossing ahead is closed at t_rec, else None."""
    best = None
    for s_stop, cl in holds_for_lane:
        if veh_s + veh_half_len > s_stop + .5:
            continue                                  # already past the stop line (on / beyond the tracks: keep going)
        if any(a <= t_rec <= b for a, b in cl):
            g = s_stop - veh_s - veh_half_len
            best = g if best is None else min(best, g)
    return None if best is None else max(0., best)
