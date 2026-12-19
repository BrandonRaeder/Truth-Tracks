"""MIT. Infrastructure v1 railways: OSM railway=rail / light_rail / subway / tram / narrow_gauge / preserved / disused ways ->
formation (grade-limited profile on the DEM, embankments), ballast bed, sleepers, rails, third rail, overhead catenary
(masts / portals, cantilevers, contact + messenger wires with droppers, zig-zag stagger), switches, level crossings
(panels, gates, warning lights, crossbucks), platforms, buffer stops and signals. Railway bridges take their deck height
from tools/infra_bridges_v1.py; tunnels are not drawn (portals: tools/infra_misc_v1.py).

Tags: gauge (mm; default 1435), electrified (contact_line / rail / 4th_rail / yes / no), voltage, frequency, tracks, usage,
service (yard / siding / spur / crossover -> secondary track: timber sleepers, lighter ballast), embedded / tram ->
grooved rails flush with the road, railway:preserved, crossing:barrier / crossing:light / crossing:bell.
"""
import math
from collections import defaultdict

import numpy as np

from infrastructure_v1 import ROLE_RGB, at_s, cumlen, frame_x, num, resample, sweep, unit, yaw_frame

DRAW = {'rail', 'light_rail', 'subway', 'tram', 'narrow_gauge', 'preserved', 'disused', 'funicular'}


def gauge_m(tags):
    g = num(str(tags.get('gauge', '')).split(';')[0])
    if g and 500 < g < 2000:
        return g / 1000.
    return 1.0 if tags.get('railway') == 'narrow_gauge' else 1.435


def electrified(tags):
    e = tags.get('electrified')
    if e in ('contact_line', 'yes'):
        return 'contact_line'
    if e in ('rail', '4th_rail', 'ground-level_power_supply'):
        return 'rail'
    if tags.get('railway') == 'tram' and e is None:
        return 'contact_line'
    return None


class Track:
    def __init__(self, w):
        self.id = w['id']; self.tags = w['tags']; self.nodes = list(w['nodes']); self.raw = np.asarray(w['pts'], float)
        t = self.tags
        self.kind = t.get('railway'); self.gauge = gauge_m(t)
        self.secondary = t.get('service') in ('yard', 'siding', 'spur', 'crossover') or t.get('usage') in ('industrial', 'military', 'tourism')
        self.tram = self.kind == 'tram' or t.get('embedded') == 'yes' or t.get('embedded_rails')
        self.elec = electrified(t)
        self.kv = None
        v = num(str(t.get('voltage', '')).split(';')[0])
        if v:
            self.kv = v / 1000.
        self.bridge = t.get('bridge') not in (None, 'no')
        self.grade = .04 if (self.tram or self.kind in ('light_rail', 'funicular')) else .025


def formation(tr, env, bridge_ways, step=2.):
    P, s = resample(tr.raw, step, keep_vertices=False)
    if tr.bridge and tr.id in bridge_ways:
        bp, bs, bz, _, _ = bridge_ways[tr.id]
        from shapely.geometry import LineString, Point
        ln = LineString(bp)
        t = np.array([ln.project(Point(p)) for p in P[:, :2]])
        z = np.interp(t, bs, bz)
        return P[:, :2], s, z, 'bridge'
    tg = unit(np.gradient(P[:, :2], axis=0)) if len(P) > 1 else np.array([[1., 0.]])
    n = np.column_stack([-tg[:, 1], tg[:, 0]])
    if tr.tram:
        z = env.road_z(P[:, :2]) - .02
        return P[:, :2], s, z, 'embedded'
    hw = tr.gauge / 2 + 1.2
    samp = np.concatenate([P[:, None, :2] + n[:, None, :] * o for o in (-hw, 0., hw)], axis=1).reshape(-1, 2)
    g = env.ground(samp).reshape(len(P), 3)
    wl = env.water(samp).reshape(len(P), 3)
    g = np.where(np.isfinite(wl), np.maximum(g, wl + .8), g)              # never under water (causeway level)
    base = np.nanmax(g, 1)
    z = base.copy()
    # grade-limited upper envelope (forward / backward), then a 30 m moving average kept above the ground - 0.15 m
    ds = np.diff(s)
    for _ in range(2):
        for i in range(1, len(z)):
            z[i] = max(z[i], z[i - 1] - tr.grade * ds[i - 1])
        for i in range(len(z) - 2, -1, -1):
            z[i] = max(z[i], z[i + 1] - tr.grade * ds[i])
        k = max(1, int(15 / step))
        pad = np.pad(z, k, mode='edge'); sm = np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode='valid')
        z = np.maximum(sm, base - .15)
    return P[:, :2], s, z, 'formation'


def tie_junctions(tracks):
    """Equalise formation heights where tracks share OSM nodes (blend 30 m)."""
    acc = defaultdict(list)
    for tr in tracks:
        for end, nid in ((0, tr.nodes[0]), (-1, tr.nodes[-1])):
            acc[nid].append(tr.z[end])
        # interior shared nodes (switch / junction): nearest station
    for tr in tracks:
        for end, nid in ((0, tr.nodes[0]), (-1, tr.nodes[-1])):
            vals = acc.get(nid)
            if not vals or len(vals) < 2:
                continue
            target = float(np.mean(vals)); dz = target - tr.z[end]
            d = tr.s if end == 0 else tr.s[-1] - tr.s
            tr.z = tr.z + dz * np.clip(1 - d / 30., 0, 1)


def neighbours_lateral(tracks, tr):
    """Per station: min lateral distance to another track on the left / right (inf if none within 7 m)."""
    from scipy.spatial import cKDTree
    pts = []; owner = []
    for o in tracks:
        if o is tr:
            continue
        pts.append(o.P); owner += [o.id] * len(o.P)
    left = np.full(len(tr.P), np.inf); right = np.full(len(tr.P), np.inf)
    if not pts:
        return left, right
    T = cKDTree(np.vstack(pts))
    tg = unit(np.gradient(tr.P, axis=0)); n = np.column_stack([-tg[:, 1], tg[:, 0]])
    for k, p in enumerate(tr.P):
        for j in T.query_ball_point(p, 7.):
            q = T.data[j]; d = q - p
            along = abs(d @ tg[k]); lat = d @ n[k]
            if along > 3.5:
                continue
            if lat > 1.0:
                left[k] = min(left[k], lat)
            elif lat < -1.0:
                right[k] = min(right[k], -lat)
    return left, right


def ballast(out, tr, env, gid, cols):
    P3 = np.column_stack([tr.P, tr.z]); tg = unit(np.gradient(tr.P, axis=0)); n = np.column_stack([-tg[:, 1], tg[:, 0]])
    b = tr.gauge / 2 + (1.05 if tr.secondary else 1.25)
    depth = .35 if tr.secondary else .45
    left, right = tr.nb
    lb = np.where(np.isfinite(left), np.maximum(b, left / 2), b); rb = np.where(np.isfinite(right), np.maximum(b, right / 2), b)
    shared_l = np.isfinite(left); shared_r = np.isfinite(right)
    # ballast: (right toe, right top, left top, left toe); a shared side keeps the top level to the half distance
    k_all = range(len(P3))
    prof = [lambda k: (-(rb[k] + (0. if shared_r[k] else depth * 1.5)), 0. if not shared_r[k] else depth - .02),
            lambda k: (-rb[k], depth), lambda k: (lb[k], depth),
            lambda k: (lb[k] + (0. if shared_l[k] else depth * 1.5), 0. if not shared_l[k] else depth - .02)]
    from infra_bridges_v1 import sweep_var
    if tr.mode != 'embedded':
        sweep_var(out.layer('ballast', 'railway_track', gid), P3, np.column_stack([n, np.zeros(len(n))]), prof, cols['ballast'])
    # embankment slopes to the ground (formation sides)
    if tr.mode == 'formation':
        for sgn, half, shared in ((1, lb, shared_l), (-1, rb, shared_r)):
            edge = half + depth * 1.5
            xy = tr.P + n * sgn * (edge + .5)[:, None]
            gz = env.ground(xy)
            drop = tr.z - gz
            toe = edge + 1.5 * np.maximum(drop, 0.) + .3
            if shared.all() or np.nanmax(drop) < .25:
                continue
            if sgn == 1:
                pr = [lambda k: (edge[k], 0.), lambda k: (toe[k], -max(drop[k], 0.) - .3)]
            else:
                pr = [lambda k: (-toe[k], -max(drop[k], 0.) - .3), lambda k: (-edge[k], 0.)]
            sweep_var(out.layer('earth', 'railway_track', gid), P3, np.column_stack([n, np.zeros(len(n))]), pr, cols['earth'])


def sleepers_rails(out, tr, gid, cols):
    P3 = np.column_stack([tr.P, tr.z]); s = tr.s
    tg3 = unit(np.gradient(P3, axis=0))
    concrete = not (tr.secondary or tr.kind in ('preserved', 'disused', 'narrow_gauge') or tr.tram)
    spacing = .6 if concrete else .65
    depth = .35 if tr.secondary else .45
    z_sleeper = depth - (.2 if concrete else .13)
    rail_base = z_sleeper + (.22 if concrete else .15) + .01
    if tr.mode == 'embedded':
        rail_base = -.167 + .02                      # head 5 mm above the road surface (z is road - 0.02)
    elif tr.mode == 'bridge':
        z_sleeper += .05; rail_base += .05
    tr.rail_top = tr.z + rail_base + .172
    if tr.mode != 'embedded':
        ts = np.arange(spacing / 2, s[-1], spacing)
        pp = at_s(P3, s, ts); tt = at_s(tg3, s, ts)
        part = 'sleeper_concrete' if concrete else 'sleeper_timber'
        sy = (tr.gauge + 1.165) / 2.6
        for p, t in zip(pp, tt):
            R = frame_x(t)                                          # local x along the track, sleeper length = local y
            out.inst(part, 'concrete' if concrete else 'timber', 'railway_track', gid, p + [0, 0, z_sleeper], R, (1, sy, 1),
                     cols['sleeper'] if concrete else ROLE_RGB['timber'])
    # rails: chords <= 6 m (<= 3 m on curves)
    n2 = np.column_stack([-tg3[:, 1], tg3[:, 0], np.zeros(len(tg3))]); n2 = unit(n2)
    curv = np.abs(np.gradient(np.unwrap(np.arctan2(tg3[:, 1], tg3[:, 0])))) / np.maximum(np.gradient(s), 1e-6)
    ts = [0.]
    while ts[-1] < s[-1]:
        k = int(np.clip(np.searchsorted(s, ts[-1]), 0, len(s) - 1))
        ts.append(min(s[-1], ts[-1] + (3. if curv[k] > 1 / 800. else 6.)))
    ts = np.asarray(ts)
    pp = at_s(P3, s, ts); nn = at_s(n2, s, ts)
    for sgn in (1, -1):
        off = sgn * (tr.gauge / 2 + .036)
        line = pp + nn * off + [0, 0, rail_base]
        for a, b in zip(line[:-1], line[1:]):
            d = b - a; L = float(np.linalg.norm(d))
            if L > 1e-3:
                out.inst('rail', 'steel', 'railway_track', gid, a, frame_x(d), (L, 1, 1), (.32, .30, .28), rough=.4, metal=.9, grime=.6)
    if tr.elec == 'rail' and tr.mode != 'embedded':                    # third rail + cover board on the field side
        line = pp + nn * (tr.gauge / 2 + .72) + [0, 0, rail_base + .05]
        for a, b in zip(line[:-1], line[1:]):
            d = b - a; L = float(np.linalg.norm(d))
            if L > 1e-3:
                out.inst('rail', 'steel', 'railway_track', gid, a, frame_x(d), (L, 1, 1), (.28, .27, .26))
                out.inst('beam', 'timber', 'railway_track', gid, a + [0, 0, .26], frame_x(d), (L, .32, .04), (.55, .48, .25))


# ------------------------------------------------------------------ catenary
def along_neg_z(d):
    """Rotation taking the kit's -z axis (insulator strings) onto direction d."""
    F = frame_x(d)
    return F @ np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])


def span_for(curv):
    R = 1. / max(curv, 1e-6)
    return float(np.clip(math.sqrt(8 * R * .45), 30., 63.))


def catenary_system(out, tracks, env, scene, log):
    """Masts / portals and wires for electrified (contact_line) tracks; corridors share masts."""
    el = [tr for tr in tracks if tr.elec == 'contact_line' and tr.mode in ('formation', 'bridge', 'embedded')]
    if not el:
        return dict(masts=0, portals=0)
    from scipy.spatial import cKDTree
    from shapely.geometry import LineString
    americas = -170 < scene['origin']['longitude'] < -30
    reg = {tr.id: [] for tr in el}                 # registration points per track: (s, xyz, stagger sign)
    covered = {tr.id: np.zeros(len(tr.P), bool) for tr in el}
    masts = portals = 0
    gid_m = out.structure('catenary', 'railway_mast', tracks=[tr.id for tr in el])
    for ref in sorted(el, key=lambda t: -t.s[-1]):
        if covered[ref.id].mean() > .8:
            continue
        others = [tr for tr in el if tr is not ref]
        trees = [(tr, cKDTree(tr.P)) for tr in others]
        tg = unit(np.gradient(ref.P, axis=0)); n = np.column_stack([-tg[:, 1], tg[:, 0]])
        curv = np.abs(np.gradient(np.unwrap(np.arctan2(tg[:, 1], tg[:, 0])))) / np.maximum(np.gradient(ref.s), 1e-6)
        st = 8.; flip = 1
        last_hit = {}                                   # member track -> station index of its previous registration

        def cover(tr, j):
            j0 = last_hit.get(tr.id)
            if j0 is not None and abs(tr.s[j] - tr.s[j0]) < 90.:
                a_, b_ = sorted((j0, j)); covered[tr.id][a_:b_ + 1] = True
            covered[tr.id][max(0, j - 3):j + 4] = True
            last_hit[tr.id] = j
        while st < ref.s[-1] - 4:
            k = int(np.clip(np.searchsorted(ref.s, st), 0, len(ref.s) - 1))
            if covered[ref.id][k]:
                st += 10.; continue
            p = ref.P[k]; nk = n[k]
            members = [(0., ref, k)]
            for tr, T in trees:
                for j in T.query_ball_point(p, 16.):
                    d = tr.P[j] - p
                    if abs(d @ tg[k]) < 1.5:
                        lat = float(d @ nk)
                        if all(abs(lat - m[0]) > 2.5 for m in members):
                            members.append((lat, tr, j))
            members.sort(key=lambda m: m[0])
            lats = [m[0] for m in members]
            ztop = max(m[1].rail_top[m[2]] for m in members)
            stag = .3 * flip
            if len(members) >= 3:
                # portal: masts 3.2 m outside the outer tracks, cross beam at contact + 2.9 m, drop tubes over each track
                lo_, hi_ = lats[0] - 3.2, lats[-1] + 3.2
                a = p + nk * lo_; b = p + nk * hi_
                za = float(env.ground(a[None])[0]); zb = float(env.ground(b[None])[0])
                zc = ztop + 5.5 + 2.9
                for q, zq in ((a, za), (b, zb)):
                    out.inst('beam' if not americas else 'cyl_z', 'galv', 'railway_mast', gid_m, (q[0], q[1], zq - .5) if americas else (q[0], q[1], zq - .5),
                             frame_x(np.array([0, 0, 1.]), up=np.array([*tg[k], 0.])) if not americas else None,
                             (zc - zq + 1.0, .3, .3) if not americas else (.35, .35, zc - zq + 1.0))
                out.member('beam', 'galv', 'railway_mast', gid_m, np.array([a[0], a[1], zc]), np.array([b[0], b[1], zc]), .35, .5)
                for lat, tr, j in members:
                    q = p + nk * (lat + stag)
                    zt = tr.rail_top[j] + 5.5
                    out.member('cyl_x', 'galv', 'railway_mast', gid_m, np.array([q[0], q[1], zc]), np.array([q[0], q[1], zt + 1.4]), .06)
                    out.inst('insulator', 'ceramic', 'railway_mast', gid_m, np.array([q[0], q[1], zt + 1.4]), None, (.6, .6, .5))
                    reg[tr.id].append((float(tr.s[j]), np.array([q[0], q[1], zt]), stag))
                    cover(tr, j)
                portals += 1
            else:
                # single masts outside each outer track with a cantilever
                sides = [(members[0], -1)] + ([(members[-1], 1)] if len(members) == 2 else [])
                if len(members) == 1:
                    sides = [(members[0], -1 if flip > 0 else -1)]
                for (lat, tr, j), sgn in sides:
                    off = lat + sgn * (3.0 + (.3 if (sgn * stag) > 0 else -.3) * 0)
                    mq = p + nk * (lat + sgn * 3.0)
                    zg = float(env.ground(mq[None])[0])
                    zr = tr.rail_top[j]
                    zg = min(zg, zr - .2)
                    zt = zr + 5.5
                    mast_h = zt + 2.2 - zg
                    if americas:
                        out.inst('cyl_z', 'galv', 'railway_mast', gid_m, (mq[0], mq[1], zg - .5), None, (.32, .32, mast_h + .5))
                    else:
                        out.inst('beam', 'galv', 'railway_mast', gid_m, (mq[0], mq[1], zg - .5), frame_x(np.array([0, 0, 1.]), up=np.array([*tg[k], 0.])),
                                 (mast_h + .5, .26, .26))
                    wire_pt = p + nk * (lat + stag)
                    mast_top = np.array([mq[0], mq[1], zt + 1.9]); mast_mid = np.array([mq[0], mq[1], zt + .2])
                    reg_pt = np.array([wire_pt[0], wire_pt[1], zt]); mess = np.array([wire_pt[0], wire_pt[1], zt + 1.4])
                    out.member('cyl_x', 'galv', 'railway_mast', gid_m, mast_mid, mess + [0, 0, .05], .055)       # bracket tube
                    out.member('cyl_x', 'galv', 'railway_mast', gid_m, mast_top, mess + [0, 0, .1], .045)        # stay tube
                    out.member('cyl_x', 'galv', 'railway_mast', gid_m, mast_mid + (reg_pt - mast_mid) * .55 + [0, 0, .0], reg_pt + [0, 0, .02], .03)
                    out.inst('insulator', 'ceramic', 'railway_mast', gid_m, mast_mid + [0, 0, .25], along_neg_z(mess - mast_mid), (.5, .5, .55))
                    reg[tr.id].append((float(tr.s[j]), reg_pt, stag))
                    cover(tr, j)
                    masts += 1
            flip = -flip
            st += span_for(curv[k])
        covered[ref.id][:] = True
    # wires
    nw = 0
    for tr in el:
        pts = sorted(reg[tr.id], key=lambda r: r[0])
        for (s0, a, _), (s1, b, _) in zip(pts[:-1], pts[1:]):
            if not (5. < s1 - s0 < 80.):
                continue
            out.member('wire_x', 'cable', 'overhead_wire', gid_m, a, b, .014, rgb=(.30, .20, .12), metal=.8, rough=.35)          # copper contact wire
            ma = a + [0, 0, 1.4]; mb = b + [0, 0, 1.4]
            cat = __import__('infrastructure_v1').catenary(ma, mb, .8, n=8)
            out.polyline_members('wire_x', 'cable', 'overhead_wire', gid_m, cat, .012, rgb=(.25, .22, .18), metal=.7)
            sc = cumlen(cat); L = sc[-1]
            for u in np.arange(4.5, L - 2, 9.):
                q = at_s(cat, sc, [u])[0]; f = u / max(L, 1e-6)
                c = a + (b - a) * f
                if q[2] - c[2] > .15:
                    out.member('wire_x', 'cable', 'overhead_wire', gid_m, c, q, .006, rgb=(.25, .22, .18))
            nw += 1
    return dict(masts=masts, portals=portals, wire_spans=nw, structure=gid_m)


# ------------------------------------------------------------------ crossings / equipment
def level_crossings(out, F, tracks, env, scene, log):
    from scipy.spatial import cKDTree
    from shapely.geometry import LineString, Point
    lc = [n for n in F.nodes.values() if n['tags'].get('railway') in ('level_crossing', 'crossing', 'railway_crossing')]
    if not lc or not tracks:
        return dict(level_crossings=0)
    americas = -170 < scene['origin']['longitude'] < -30
    roads = [(LineString(np.asarray(r['points'])[:, :2]), r) for r in scene.get('roads') or [] if len(r.get('points') or []) >= 2]
    allp = np.vstack([tr.P for tr in tracks]); own = np.concatenate([[i] * len(tr.P) for i, tr in enumerate(tracks)])
    T = cKDTree(allp); count = 0
    for node in lc:
        p = node['xy']; t = node['tags']
        d, j = T.query(p)
        if d > 6.:
            continue
        tr = tracks[own[j]]; k = j - sum(len(x.P) for x in tracks[:own[j]])
        tg = unit(np.gradient(tr.P, axis=0))[k]; nr = np.array([-tg[1], tg[0]])
        rail_top = float(tr.rail_top[k])
        foot = t.get('railway') == 'crossing'
        # road direction: nearest scene road
        best = None
        for ln, r in roads:
            dd = ln.distance(Point(p))
            if dd < 8 and (best is None or dd < best[0]):
                best = (dd, ln, r)
        width = 3. if foot else (best[2].get('width_m', 7.) if best else 7.)
        if best is not None:
            ln = best[1]; u = ln.project(Point(p)); a = np.asarray(ln.interpolate(max(0, u - 2)).coords[0]); b = np.asarray(ln.interpolate(u + 2).coords[0])
            rd = unit(b - a)
        else:
            rd = nr
        gid = out.structure('level_crossing', 'railway_equipment', node=node['id'], foot=foot)
        crec = dict(xy=[float(p[0]), float(p[1])], gid=gid, gates=[], lamps=[], road_dir=[float(rd[0]), float(rd[1])])
        if not hasattr(out, 'crossings'):
            out.crossings = []
        out.crossings.append(crec)
        # panels between / beside the rails along the road
        R = frame_x(np.array([*rd, 0.]))
        out.inst('box', 'rubber', 'road', gid, (p[0], p[1], rail_top - .06), R, (width, tr.gauge + 1.6, .12), (.03, .03, .03))
        if foot:
            count += 1; continue
        barrier = t.get('crossing:barrier', 'yes' if americas else 'half')
        lights = t.get('crossing:light', 'yes')
        for sgn in (1, -1):                       # each road approach (right-hand side)
            approach = -sgn * rd
            side = np.array([approach[1], -approach[0]])              # right of the approaching driver
            base = p + (-approach) * 0 + sgn * rd * (tr.gauge / 2 + 3.5) + side * (width / 2 + .8)
            zb = float(env.road_z(base[None])[0])
            if lights != 'no':
                out.inst('cyl_z', 'galv', 'railway_equipment', gid, (base[0], base[1], zb), None, (.12, .12, 4.0))
                head = np.array([base[0], base[1], zb + 3.1])
                for o in (-.35, .35):
                    q = head + np.array([*(-side * o), 0.]) + np.array([*(-approach * .1), 0.])
                    crec['lamps'].append([float(x) for x in q])           # flashing warning lights: native (closures)
                # crossbuck
                for ang in (math.radians(35), -math.radians(35)):
                    ax = np.array([*side, 0.]) * math.cos(ang) + np.array([0, 0, 1.]) * math.sin(ang)
                    c = np.array([base[0], base[1], zb + 3.75])
                    out.member('beam', 'paint_white', 'railway_equipment', gid, c - ax * .6, c + ax * .6, .22, .02, up=np.array([*(-approach), 0.]))
            if barrier not in ('no', 'none'):
                gate = base + side * .4
                out.inst('box', 'paint', 'railway_equipment', gid, (gate[0], gate[1], zb + .6), yaw_frame(math.atan2(side[1], side[0])), (.4, .4, 1.2), (.85, .85, .82))
                # boom raised (82 deg), length to the road centre (half barrier) or across (full)
                length = width / 2 + .5 if barrier in ('half', 'yes', 'double_half') else width + .5
                d = np.array([*(-side), 0.]) * math.cos(math.radians(82)) + np.array([0, 0, 1.]) * math.sin(math.radians(82))
                crec['gates'].append(dict(pivot=[float(gate[0]), float(gate[1]), zb + 1.1], down=[float(-side[0]), float(-side[1]), 0.], length=float(length)))
        count += 1
    return dict(level_crossings=count)


def equipment(out, F, tracks, env, log):
    from scipy.spatial import cKDTree
    if not tracks:
        return {}
    allp = np.vstack([tr.P for tr in tracks]); own = np.concatenate([[i] * len(tr.P) for i, tr in enumerate(tracks)])
    starts = np.cumsum([0] + [len(tr.P) for tr in tracks])
    T = cKDTree(allp); n_sw = n_sig = n_buf = 0
    for node in F.nodes.values():
        t = node['tags']; kind = t.get('railway')
        if kind not in ('switch', 'signal', 'buffer_stop'):
            continue
        d, j = T.query(node['xy'])
        if d > 4.:
            continue
        tr = tracks[own[j]]; k = j - starts[own[j]]
        tg = unit(np.gradient(tr.P, axis=0))[k]; nr = np.array([-tg[1], tg[0]])
        z = float(tr.rail_top[k]); p = tr.P[k]
        gid = out.structure(kind, 'railway_equipment', node=node['id'])
        if kind == 'switch':
            q = p - nr * (tr.gauge / 2 + .9)
            out.inst('box', 'paint', 'railway_equipment', gid, (q[0], q[1], z - .1), yaw_frame(math.atan2(tg[1], tg[0])), (1.3, .45, .32), (.12, .14, .12))
            n_sw += 1
        elif kind == 'signal':
            sgn = 1 if t.get('railway:signal:position') == 'left' else -1
            q = p + nr * sgn * (tr.gauge / 2 + 2.2)
            zg = float(env.ground(q[None])[0])
            out.inst('cyl_z', 'galv', 'railway_equipment', gid, (q[0], q[1], zg), None, (.14, .14, 4.2))
            out.inst('box', 'paint', 'railway_equipment', gid, (q[0], q[1], zg + 4.6), yaw_frame(math.atan2(tg[1], tg[0])), (.25, .4, .9), (.02, .02, .02))
            for dz, c in ((.25, (.02, .5, .1)), (-.15, (.6, .02, .01))):
                out.inst('sphere', 'lens', 'railway_equipment', gid, (q[0] - tg[0] * .14, q[1] - tg[1] * .14, zg + 4.6 + dz), None, (.16, .16, .16), c, emis=.3)
            n_sig += 1
        else:
            fwd = tg if k > len(tr.P) / 2 else -tg
            q = p + fwd * .5
            out.inst('box', 'paint', 'railway_equipment', gid, (q[0], q[1], z + .4), yaw_frame(math.atan2(tg[1], tg[0])), (1.0, tr.gauge + .9, 1.1), (.55, .1, .05))
            n_buf += 1
    return dict(switches=n_sw, signals=n_sig, buffer_stops=n_buf)


def platforms(out, F, tracks, env, log):
    from shapely.geometry import LineString, Polygon
    from scipy.spatial import cKDTree
    from infrastructure_v1 import extrude_polygon
    if not tracks:
        return dict(platforms=0)
    allp = np.vstack([tr.P for tr in tracks]); rt = np.concatenate([tr.rail_top for tr in tracks]); T = cKDTree(allp)
    n = 0
    for w in F.ways:
        t = w['tags']
        if t.get('railway') != 'platform' and not (t.get('public_transport') == 'platform' and t.get('train') == 'yes'):
            continue
        if w['closed']:
            poly = Polygon(w['pts']).buffer(0)
        else:
            poly = LineString(w['pts']).buffer((num(t.get('width')) or 4.) / 2, cap_style='flat')
        if poly.is_empty or poly.area < 4:
            continue
        if poly.geom_type != 'Polygon':
            poly = max(poly.geoms, key=lambda p: p.area)
        c = np.asarray(poly.centroid.coords[0]); d, j = T.query(c)
        if d > 12:
            continue
        americas = -170 < env.scene['origin']['longitude'] < -30
        height = num(t.get('height')) or (.30 if t.get('tram') == 'yes' else (1.0 if americas else .55))
        z1 = float(rt[j]) + height                                   # platform height above the rail top
        g = env.ground(np.asarray(poly.exterior.coords)[:, :2])
        gid = out.structure('platform', 'railway_platform', way=w['id'])
        extrude_polygon(out.layer('sidewalk', 'railway_platform', gid), np.asarray(poly.exterior.coords), float(np.nanmin(g)) - .5, z1, ROLE_RGB['sidewalk'])
        n += 1
    return dict(platforms=n)


# ------------------------------------------------------------------ main
def generate(F, env, img, out, scene, bridge_ways, log=print):
    tracks = []
    for w in F.ways:
        t = w['tags']
        if t.get('railway') not in DRAW:
            continue
        if t.get('tunnel') not in (None, 'no') or t.get('covered') == 'yes' or (num(t.get('layer'), 0) or 0) < 0 or (num(t.get('level'), 0) or 0) < 0:
            continue
        if t.get('railway') == 'subway' and t.get('bridge') in (None, 'no') and not t.get('embankment'):
            # at-grade subway sections exist, but most subway ways without a tunnel tag are still underground
            if t.get('location') != 'overground':
                continue
        if len(w['pts']) < 2:
            continue
        tracks.append(Track(w))
    if not tracks:
        return dict(tracks=0)
    for tr in tracks:
        tr.P, tr.s, tr.z, tr.mode = formation(tr, env, bridge_ways)
    tie_junctions(tracks)
    for tr in tracks:
        tr.nb = neighbours_lateral(tracks, tr)
    # colours: ballast from imagery over the track beds (lit-pixel median), embankment from the ground beside it
    cols = dict(ballast=ROLE_RGB['ballast'], earth=ROLE_RGB['earth'], sleeper=(.45, .44, .41))
    if img is not None and img.ok:
        from shapely.geometry import LineString
        from shapely.ops import unary_union
        beds = unary_union([LineString(tr.P).buffer(tr.gauge / 2 + .9, cap_style='flat') for tr in tracks if tr.mode == 'formation'])
        px = img.pixels(beds)
        if len(px) > 50:
            lum = px @ np.array([.2126, .7152, .0722]); ok = lum > .02
            if ok.sum() > 30:
                from infrastructure_v1 import albedo_from_imagery
                cols['ballast'] = albedo_from_imagery(np.median(px[ok], 0), .10, .40)
        side = unary_union([LineString(tr.P).buffer(9., cap_style='flat') for tr in tracks]).difference(
            unary_union([LineString(tr.P).buffer(4.5, cap_style='flat') for tr in tracks]))
        px = img.pixels(side)
        if len(px) > 50:
            from infrastructure_v1 import albedo_from_imagery
            cols['earth'] = albedo_from_imagery(np.median(px, 0), .06, .35)
    gid_t = out.structure('railway', 'railway_track', tracks=len(tracks))
    km = 0.
    for tr in tracks:
        ballast(out, tr, env, gid_t, cols)
        sleepers_rails(out, tr, gid_t, cols)
        km += tr.s[-1] / 1000.
    cat = catenary_system(out, tracks, env, scene, log)
    lc = level_crossings(out, F, tracks, env, scene, log)
    eq = equipment(out, F, tracks, env, log)
    pf = platforms(out, F, tracks, env, log)
    rec = dict(tracks=len(tracks), track_km=round(km, 2), electrified_km=round(sum(tr.s[-1] for tr in tracks if tr.elec) / 1000., 2),
               modes={m: sum(1 for tr in tracks if tr.mode == m) for m in ('formation', 'bridge', 'embedded')},
               colours={k: [round(x, 3) for x in v] for k, v in cols.items()}, catenary=cat, **lc, **eq, **pf)
    log(f"railways: {rec['tracks']} tracks {rec['track_km']} km, catenary {cat}")
    rec['_tracks'] = tracks
    return rec
