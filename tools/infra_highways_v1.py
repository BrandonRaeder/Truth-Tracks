"""MIT. Infrastructure v1 highways: median barriers and roadside guard rails on motorways / trunk roads and their ramps.

Generic, tag + terrain driven (no place lookups). Inputs: the scene's rendered roads (`roads[]`: points, width_m, OSM
tags), the rendered terrain / water (infrastructure_v1.Env) and the elevated ways solved by infra_bridges_v1 (decks
already carry their own barriers / railings). Mapped `barrier=guard_rail|jersey_barrier` ways are drawn by
trails_barriers_v1; this layer only adds the barriers OSM practically never maps.

Rules (engineering priors after AASHTO Roadside Design Guide / EN 1317 practice, not surveyed installations):
* Divided carriageways: two one-way motorway / trunk ways running anti-parallel with an edge-to-edge median of
  1-12 m get a median barrier on the median centre line: concrete safety-shape (New-Jersey) barrier in the Americas,
  double-sided steel W-beam on posts elsewhere. Wider (grass) medians get none.
* Roadside W-beam (posts every 2 m, beam centre 0.55 m, rail top ~0.75 m) on the outer edge of motorway / trunk / link
  carriageways where the side is warranted: fill drop >= 2 m within 6 m of the edge (or a 1:3+ slope over >= 1.2 m),
  water within 8 m, the outside of link curves with radius < 150 m, and 45 m before / 25 m after each bridge end.
  Warranted stretches are dilated (flare), runs < 24 m are dropped, and both ends are turned down to the ground.
* Never inside another road surface (junctions, merges, gores), a building or water.
Output instances go to class `guard_rail` (label id 29); W-beam / posts use the `galv` (metal) role, safety-shape
barriers `concrete`. One structure (instance group) per continuous run.
"""
import math

import numpy as np

from infrastructure_v1 import cumlen, frame_x, resample, unit

HW = {'motorway', 'trunk', 'motorway_link', 'trunk_link'}
MAIN = {'motorway', 'trunk'}
STEP = 2.0


def _oneway(r):
    t = r.get('tags') or {}
    return bool(r.get('oneway')) or t.get('oneway') in ('yes', '1', '-1') or t.get('highway') in ('motorway', 'motorway_link')


def _osm_id(r):
    s = str(r.get('id', ''))
    try:
        return int(s[8:].split('_')[0]) if s.startswith('osm_way_') else None
    except ValueError:
        return None


def _runs(mask, min_len_steps):
    """(start, end) index runs of True with at least min_len_steps stations."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if j - i + 1 >= min_len_steps:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _dilate(mask, before, after):
    m = mask.copy()
    for k in np.flatnonzero(mask):
        m[max(0, k - before):k + after + 1] = True
    return m


def _curvature_radius(P):
    """Signed radius per station (+ = curving left) from the turning of the tangent over +-3 stations."""
    n = len(P)
    R = np.full(n, np.inf)
    if n < 7:
        return R
    t = unit(np.gradient(P[:, :2], axis=0))
    h = np.arctan2(t[:, 1], t[:, 0])
    for k in range(3, n - 3):
        dh = (h[k + 3] - h[k - 3] + math.pi) % (2 * math.pi) - math.pi
        ds = 6 * STEP
        if abs(dh) > 1e-4:
            R[k] = ds / dh
    return R


def _w_beam(out, gid, P, z, n3, double=False):
    """Posts every station + beam chords, beam turned down to the ground over the end 4 m (turned-down terminal)."""
    L = cumlen(P)[-1]
    if L < 4:
        return
    s = cumlen(P)
    hb = np.full(len(P), .55)                                  # beam centre above the ground / road
    for k in range(len(P)):
        e = min(s[k], L - s[k])
        if e < 4.:
            hb[k] = .55 * e / 4. - .05
    sides = (1., -1.) if double else (1.,)
    for k in range(len(P)):
        base = np.array([P[k, 0], P[k, 1], z[k] - .5])
        out.inst('beam', 'galv', 'guard_rail', gid, base, frame_x([0., 0., 1.], up=[n3[k, 0], n3[k, 1], 0.]), (1.3, .15, .1))
    for sgn in sides:
        off = n3[:, :2] * sgn * .12                             # beam face stands off the post (blockout)
        for k in range(len(P) - 1):
            a = np.array([P[k, 0] + off[k, 0], P[k, 1] + off[k, 1], z[k] + hb[k]])
            b = np.array([P[k + 1, 0] + off[k + 1, 0], P[k + 1, 1] + off[k + 1, 1], z[k + 1] + hb[k + 1]])
            out.member('beam', 'galv', 'guard_rail', gid, a, b, .08, .31)


def _jersey(out, gid, P, z):
    s = cumlen(P); L = s[-1]
    if L < 2:
        return
    n = max(1, int(round(L / 4.)))
    t = np.linspace(0, L, n + 1)
    Q = np.column_stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1]), np.interp(t, s, z)])
    for a, b in zip(Q[:-1], Q[1:]):
        d = b - a; ln = float(np.linalg.norm(d))
        if ln > .2:
            out.inst('barrier_jersey', 'concrete', 'guard_rail', gid, a, frame_x(d), (ln / 4., 1., 1.))


def generate(env, out, scene, bridge_ways=None, log=print):
    import shapely
    from shapely.geometry import LineString, Point
    americas = -170 < scene['origin']['longitude'] < -30
    roads = [r for r in scene.get('roads') or [] if len(r.get('points') or []) >= 2]
    elevated = set((bridge_ways or {}).keys())
    sel = []
    for r in roads:
        t = r.get('tags') or {}
        if t.get('highway') not in HW or t.get('tunnel') not in (None, 'no') or t.get('covered') == 'yes':
            continue
        try:
            if float(t.get('layer', 0)) < 0:
                continue
        except ValueError:
            pass
        if _osm_id(r) in elevated or t.get('bridge') not in (None, 'no'):
            continue                                          # decks carry their own barriers
        sel.append(r)
    stats = dict(ways=len(sel), median_m=0., median_jersey_m=0., median_wbeam_m=0., roadside_m=0., runs=0,
                 warrant_m=dict(fill=0., water=0., curve=0., bridge=0.))
    if not sel:
        return stats
    # other-road surfaces (junctions / merges / gores) and obstacles
    polys = {id(r): LineString(np.asarray(r['points'], float)[:, :2]).buffer(float(r.get('width_m') or 7.) / 2, cap_style='flat')
             for r in roads}
    tree_polys = list(polys.values()); keys = [id(r) for r in roads]
    tree = shapely.STRtree(tree_polys)
    btree = getattr(env.m, 'bld_tree', None)               # scene_qa_v1 building footprints

    def blocked(xy, own):
        """Station points inside another road surface or a building."""
        pts = shapely.points(xy)
        hit = np.zeros(len(xy), bool)
        pi, gi = tree.query(pts, predicate='intersects')
        for p, g in zip(pi, gi):
            if keys[g] not in own:
                hit[p] = True
        if btree is not None:
            pi, _ = btree.query(pts, predicate='intersects')
            hit[pi] = True
        wet = np.isfinite(env.water(xy))
        return hit | wet

    # bridge end points (deck ends of the elevated ways)
    ends = []
    for wid, rec in (bridge_ways or {}).items():
        pts = np.asarray(rec[0], float)
        if len(pts) >= 2 and rec[3] == 'road':
            ends += [pts[0, :2], pts[-1, :2]]
    ends = np.asarray(ends, float).reshape(-1, 2)

    placed = []                                                # medians already drawn (dedupe A/B pairs)
    lines = {id(r): LineString(np.asarray(r['points'], float)[:, :2]) for r in sel}
    for r in sel:
        t = r['tags']; kind = t['highway']
        P, _ = resample(np.asarray(r['points'], float)[:, :2], STEP)
        if len(P) < 4:
            continue
        w = float(r.get('width_m') or 7.)
        tg = unit(np.gradient(P, axis=0)); nl = np.column_stack([-tg[:, 1], tg[:, 0]])          # left normal
        n3 = np.column_stack([nl, np.zeros(len(P))])
        zc = env.road_z(P)
        if not np.isfinite(zc).all():
            continue
        median_sign = 0.
        # ---- median barrier (anti-parallel one-way partner on the left / right depending on driving side is not assumed)
        if kind in MAIN and _oneway(r):
            for o in sel:
                if o is r or o['tags'].get('highway') not in MAIN or not _oneway(o):
                    continue
                L2 = lines[id(o)]
                if L2.distance(lines[id(r)]) > w / 2 + float(o.get('width_m') or 7.) / 2 + 12.:
                    continue
                wo = float(o.get('width_m') or 7.)
                d = shapely.distance(shapely.points(P), L2)
                proj = [L2.interpolate(L2.project(Point(p))) for p in P]
                Q = np.array([[q.x, q.y] for q in proj])
                v = Q - P
                side = np.sign(np.einsum('ij,ij->i', v, nl))
                Oc = np.asarray(L2.coords)[:, :2]
                # partner direction at the projected point
                sO = np.array([L2.project(Point(q)) for q in Q])
                q2 = np.array([[L2.interpolate(min(L2.length, s + 1.)).x - L2.interpolate(max(0., s - 1.)).x,
                                L2.interpolate(min(L2.length, s + 1.)).y - L2.interpolate(max(0., s - 1.)).y] for s in sO])
                anti = np.einsum('ij,ij->i', unit(q2), tg) < -.8
                gap = d - w / 2 - wo / 2
                ok = anti & (gap >= 1.0) & (gap <= 12.) & (len(Oc) >= 2)
                if not ok.any():
                    continue
                mid = P + v * ((w / 2 + gap / 2) / np.maximum(d, 1e-6))[:, None]
                ok &= ~blocked(mid, {id(r), id(o)})
                if placed:
                    from scipy.spatial import cKDTree
                    dd, _ = cKDTree(np.vstack(placed)).query(mid)
                    ok &= dd > 2.5
                for a, b in _runs(ok, 6):
                    M = mid[a:b + 1]
                    zm = .5 * (env.road_z(P[a:b + 1]) + env.road_z(Q[a:b + 1]))
                    gid = out.structure('median_barrier', 'guard_rail', way=_osm_id(r), partner=_osm_id(o),
                                        median_m=round(float(np.median(gap[a:b + 1])), 2))
                    Ln = float(cumlen(M)[-1])
                    if americas:
                        _jersey(out, gid, M, zm); stats['median_jersey_m'] += Ln
                    else:
                        tm = unit(np.gradient(M, axis=0)); nm = np.column_stack([-tm[:, 1], tm[:, 0], np.zeros(len(M))])
                        _w_beam(out, gid, M, zm, nm, double=True); stats['median_wbeam_m'] += Ln
                    stats['median_m'] += Ln; stats['runs'] += 1
                    placed.append(M)
                    if not median_sign:
                        median_sign = float(np.sign(np.median(side[a:b + 1])))
        # ---- roadside W-beam on the outer edge(s)
        R = _curvature_radius(P)
        for sgn in (1., -1.):
            if median_sign == sgn:
                continue                                       # median side handled above
            edge = P + nl * sgn * (w / 2 + .6)
            ge4 = env.ground(P + nl * sgn * (w / 2 + 4.))
            ge6 = env.ground(P + nl * sgn * (w / 2 + 6.))
            ge1 = env.ground(P + nl * sgn * (w / 2 + 1.2))
            drop = zc - np.fmin(ge4, ge6)
            steep = (ge1 - ge4) / 2.8 > 1 / 3.
            fill = (drop >= 2.) | (steep & (drop >= 1.2))
            water = np.isfinite(env.water(P + nl * sgn * (w / 2 + 4.))) | np.isfinite(env.water(P + nl * sgn * (w / 2 + 8.)))
            curve = np.zeros(len(P), bool)
            if kind.endswith('_link'):
                curve = np.isfinite(R) & (np.abs(R) < 150.) & (np.sign(R) == -sgn)    # outside of the curve
            near_bridge = np.zeros(len(P), bool)
            if len(ends):
                from scipy.spatial import cKDTree
                dd, _ = cKDTree(ends).query(P)
                near_bridge = dd < 45.
            warrant = fill | water | curve | near_bridge
            for nm_, m in (('fill', fill), ('water', water), ('curve', curve), ('bridge', near_bridge)):
                stats['warrant_m'][nm_] += float(m.sum()) * STEP
            warrant = _dilate(warrant, 8, 4)
            ok = warrant & ~blocked(edge, {id(r)})
            for a, b in _runs(ok, 12):
                E = edge[a:b + 1]
                ze = np.fmax(env.ground(E), zc[a:b + 1] - .15)
                gid = out.structure('guard_rail', 'guard_rail', way=_osm_id(r), side='left' if sgn > 0 else 'right')
                _w_beam(out, gid, E, ze, n3[a:b + 1] * sgn)
                stats['roadside_m'] += float(cumlen(E)[-1]); stats['runs'] += 1
    for k in ('median_m', 'median_jersey_m', 'median_wbeam_m', 'roadside_m'):
        stats[k] = round(stats[k], 1)
    stats['warrant_m'] = {k: round(v, 1) for k, v in stats['warrant_m'].items()}
    log(f'highways: {stats}')
    return stats
