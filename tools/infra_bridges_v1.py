"""MIT. Infrastructure v1 bridges: OSM bridge=* ways (+ man_made=bridge outlines, type=bridge relations, bridge:support /
tower parts) -> deck profiles, structure type, supports and superstructure (tools/infrastructure_v1.py output model).

Pipeline (generic; tags first, rules second):
 1. carried ways (highway / railway / waterway with bridge != no, layer >= 0) -> groups (outline / relation membership,
    else touching parallel corridors, else same-name chains);
 2. structure type: bridge:structure (outline, relation, ways) else a span rule from the obstacles under the deck (water
    width along the axis, valley depth, carried kind): beam <= 45 m, girder <= 90, truss / box girder <= 250 (arch in
    valleys), cable-stayed <= 600, suspension beyond;
 3. deck profile on a station graph of every carried way (5 m): ends that leave the bridge pinned to the road / ground
    height, lower bounds from ground + structure depth, water level + navigation clearance (0.045 x water width + 2 m,
    2.5..70 m, tapered toward the banks), roads (5.1 m), railways (6.6 m) and lower-layer decks underneath; OSM `ele`
    (deck height above the datum) as a crest target; grade-limited envelope (road 5 %, motorway 4 %, rail 2.5 %,
    foot 8 %) + constrained smoothing, side-by-side ways tied;
 4. supports: mapped (bridge:support nodes / areas, man_made=tower tower:type=bridge parts with their heights) else
    inferred per type (piers avoid carriageways / rails underneath and the navigation channel);
 5. components: deck body, carriageway tops with lane paint (ContactRoad), raised walkways, barriers / railings, lamps,
    piers / bents / wall piers / footings, abutments, towers + portal struts, main cables (true catenary) + hangers,
    stiffening trusses, stays, through / deck trusses, arches with hangers or spandrel columns, anchorages;
 6. colour: imagery colours over-represented in the deck corridor vs its surroundings (saturated -> paint, grey ->
    concrete), then OSM colour tags, then material defaults by type.
"""
import math
from collections import defaultdict

import numpy as np

from infrastructure_v1 import (ROLE_RGB, albedo_from_imagery, at_s, catenary, cumlen, frame_x, hex_colour, num, resample, ribbon,
                               smooth_polyline, sweep, unit, yaw_frame, extrude_polygon)

ROAD_HW = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'service', 'motorway_link',
           'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link', 'living_street', 'road', 'busway', 'track'}
FOOT_HW = {'footway', 'path', 'cycleway', 'pedestrian', 'steps', 'bridleway', 'corridor'}
RAIL = {'rail', 'light_rail', 'subway', 'tram', 'narrow_gauge', 'monorail', 'funicular', 'preserved', 'disused'}
MINOR_UNDER = ('service', 'track', 'living_street', 'pedestrian', 'busway')
MINOR_UNDER_DECK_M = 12.             # decks higher than this over minor roads use columns that fit between the lanes
ABUT_MAX_H = 12.                    # deck ends higher than this get an end pier, not a solid abutment wall
CROSS_CLEAR_M = 5.3                 # deck-to-deck vertical clearance at stacked crossings (+ upper structure depth)
VEH_CLEAR_M = 4.6                   # least free height under a crossing upper structure (15 ft) when the survey fixes both decks
GRADE = {'road': .05, 'motorway': .04, 'rail': .025, 'foot': .08, 'water': .002}
TYPES = ('beam', 'girder', 'box_girder', 'truss', 'arch', 'cantilever', 'cable-stayed', 'suspension', 'boardwalk', 'trestle')
STRUCT_ALIAS = {'beam': 'beam', 'girder': 'girder', 'box_girder': 'box_girder', 'truss': 'truss', 'arch': 'arch', 'cantilever': 'cantilever',
                'cable-stayed': 'cable-stayed', 'cable_stayed': 'cable-stayed', 'suspension': 'suspension', 'simple-suspension': 'suspension',
                'simple_suspension': 'suspension', 'humpback': 'arch', 'floating': 'beam', 'trestle': 'trestle', 'tied_arch': 'arch',
                'deck_arch': 'arch', 'through_arch': 'arch', 'self-anchored_suspension': 'suspension', 'cable_stayed_bridge': 'cable-stayed'}


def kind_of(tags):
    if tags.get('railway') in RAIL:
        return 'rail'
    hw = tags.get('highway')
    if hw in FOOT_HW:
        return 'foot'
    if hw in ROAD_HW or (hw and hw not in ('proposed', 'construction', 'platform', 'elevator', 'raceway', 'bus_stop')):
        return 'road'
    if tags.get('waterway') in ('canal', 'river', 'stream', 'ditch', 'drain'):
        return 'water'
    return None


def carriage_width(tags, kind):
    w = num(tags.get('width'))
    if kind == 'foot':
        return w or {'cycleway': 3.0, 'footway': 2.5, 'pedestrian': 4.0, 'steps': 2.0}.get(tags.get('highway'), 2.2)
    if kind == 'rail':
        n = int(num(tags.get('tracks'), 1) or 1)
        return 4.4 + 4.5 * (max(1, n) - 1)
    if kind == 'water':
        return w or 6.
    if w and w > 2:
        return w
    hw = tags.get('highway', '')
    lanes = num(tags.get('lanes'))
    oneway = tags.get('oneway') in ('yes', '1', 'true') or hw in ('motorway',) and tags.get('oneway') != 'no'
    if not lanes:
        lanes = {'motorway': 2, 'trunk': 2}.get(hw, 1 if oneway else 2)
    lw = 3.65 if hw.startswith(('motorway', 'trunk')) else 3.4 if hw.startswith(('primary', 'secondary')) else 3.1
    shoulders = 1.0 + (2.0 if hw.startswith(('motorway', 'trunk')) else .5)
    return lanes * lw + shoulders


def sidewalk_sides(tags):
    s = tags.get('sidewalk', '')
    out = set()
    if s in ('both', 'yes'):
        out = {'left', 'right'}
    elif s in ('left', 'right'):
        out = {s}
    for side in ('left', 'right'):
        if tags.get(f'sidewalk:{side}') in ('yes', 'separate_no'):
            out.add(side)
    return out


class Way:
    def __init__(self, w, kind):
        self.id = w['id']; self.tags = w['tags']; self.kind = kind; self.nodes = list(w['nodes'])
        self.pts = np.asarray(w['pts'], float)
        self.width = carriage_width(self.tags, kind)
        self.layer = int(num(self.tags.get('layer'), 1) or 0)
        self.sides = sidewalk_sides(self.tags) if kind == 'road' else set()
        self.hw_total = self.width / 2 + (1.9 if self.sides else 0.)
        g = 'motorway' if self.tags.get('highway', '').startswith(('motorway', 'trunk')) else kind
        self.grade = GRADE.get(g, .05)
        self.group = None


# ------------------------------------------------------------------ grouping
def build_groups(F, log):
    import shapely
    from shapely.geometry import LineString, Polygon
    ways = []
    for w in F.ways:
        t = w['tags']
        if t.get('bridge') in (None, 'no', 'low_water_crossing') or t.get('man_made') == 'bridge':
            continue
        if num(t.get('layer'), 1) is not None and num(t.get('layer'), 1) < 0:
            continue
        k = kind_of(t)
        if k is None or len(w['pts']) < 2:
            continue
        if t.get('railway') in ('abandoned', 'razed', 'dismantled', 'proposed', 'construction'):
            continue
        ways.append(Way(w, k))
    outlines = []
    for w in F.ways:
        t = w['tags']
        if t.get('man_made') == 'bridge' and w['closed']:
            try:
                p = Polygon(w['pts'])
                if not p.is_valid:
                    p = p.buffer(0)
                if p.area > 4:
                    outlines.append(dict(id=w['id'], poly=p, tags=t))
            except Exception:
                pass
    rels = []
    for r in F.relations:
        if r['tags'].get('type') != 'bridge':
            continue
        polys = []
        for m in r['members']:
            if m['role'] == 'outline' and m['pts'] is not None and len(m['pts']) >= 4:
                try:
                    polys.append(Polygon(m['pts']).buffer(0))
                except Exception:
                    pass
        rels.append(dict(id=r['id'], tags=r['tags'], across={m['ref'] for m in r['members'] if m['type'] == 'way'}, polys=polys))
    groups = []
    lines = [LineString(w.pts) for w in ways]
    # 1. outlines (and relation outlines)
    for o in outlines:
        g = dict(outline=o['poly'], tags=dict(o['tags']), ways=[], source=f"man_made=bridge way {o['id']}")
        groups.append(g)
    for r in rels:
        for p in r['polys']:
            if not any(g['outline'] is not None and g['outline'].equals_exact(p, 1.) for g in groups):
                groups.append(dict(outline=p, tags=dict(r['tags']), ways=[], source=f"type=bridge relation {r['id']}"))
    tree = shapely.STRtree([g['outline'] for g in groups]) if groups else None
    for w, ln in zip(ways, lines):
        if tree is None:
            break
        best, frac = None, 0.
        for gi in tree.query(ln):
            f = ln.intersection(groups[gi]['outline'].buffer(2.)).length / max(ln.length, 1e-6)
            if f > frac:
                best, frac = gi, f
        if best is not None and frac >= .5:
            groups[best]['ways'].append(w); w.group = best
    # relation 'across' members inherit relation tags when not in an outline group
    for r in rels:
        for w in ways:
            if w.id in r['across'] and w.group is not None:
                for k, v in r['tags'].items():
                    groups[w.group]['tags'].setdefault(k, v)
    # 2. remaining ways: union touching parallel corridors + same-name continuations
    rest = [i for i, w in enumerate(ways) if w.group is None]
    parent = {i: i for i in rest}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    bufs = {i: lines[i].buffer(ways[i].hw_total + 1.5, cap_style='flat') for i in rest}
    if rest:
        t2 = shapely.STRtree([bufs[i] for i in rest])
        for a_k, i in enumerate(rest):
            for b_k in t2.query(bufs[i]):
                j = rest[b_k]
                if j <= i:
                    continue
                wi, wj = ways[i], ways[j]
                shared = set(wi.nodes[:1] + wi.nodes[-1:]) & set(wj.nodes[:1] + wj.nodes[-1:])
                same_name = (wi.tags.get('bridge:name') or wi.tags.get('name')) == (wj.tags.get('bridge:name') or wj.tags.get('name')) and \
                    (wi.tags.get('bridge:structure') == wj.tags.get('bridge:structure'))
                inter = bufs[i].intersection(bufs[j])
                parallel = inter.area / max(1e-6, min(wi.hw_total, wj.hw_total) * 2 + 3) > 15.
                if parallel or (shared and same_name and wi.kind == wj.kind):
                    parent[find(i)] = find(j)
        comp = defaultdict(list)
        for i in rest:
            comp[find(i)].append(i)
        for members in comp.values():
            tags = {}
            for i in members:
                for k in ('bridge:structure', 'bridge:name', 'name', 'ele', 'start_date', 'colour', 'bridge:colour', 'material', 'bridge:material', 'bridge', 'lit'):
                    if ways[i].tags.get(k):
                        tags.setdefault(k, ways[i].tags[k])
            gi = len(groups)
            groups.append(dict(outline=None, tags=tags, ways=[ways[i] for i in members], source='carried ways (touching corridors / named chain)'))
            for i in members:
                ways[i].group = gi
    groups = [g for g in groups if g['ways']]
    # continuations: a group without an outline whose ways join an outlined group end-to-end with the same bridge name /
    # structure is the same bridge (the outline or relation is often drawn shorter than the carried ways)
    def ident(g):
        t = g['tags']; w0 = g['ways'][0].tags
        return (t.get('bridge:name') or w0.get('bridge:name') or t.get('name') or w0.get('name'), t.get('bridge:structure') or w0.get('bridge:structure'))
    from scipy.spatial import cKDTree

    def joins(a, b):
        ends = np.array([w.pts[k] for w in a['ways'] for k in (0, -1)])
        verts = np.vstack([w.pts for w in b['ways']])
        return bool((cKDTree(verts).query(ends)[0] < 3.).any())
    changed = True
    while changed:
        changed = False
        for a in groups:
            if a['outline'] is not None or not a['ways']:
                continue
            for b in sorted(groups, key=lambda g: -sum(cumlen(w.pts)[-1] for w in g['ways'])):
                if b is a or not b['ways']:
                    continue
                ia, ib = ident(a), ident(b)
                same = (ia[1] and ia[1] == ib[1] and ia[1] not in ('beam', 'girder')) or (ia[0] and ia[0] == ib[0])
                if same and joins(a, b):
                    b['ways'] += a['ways']; a['ways'] = []; changed = True
                    break
    groups = [g for g in groups if g['ways']]
    for g in groups:                       # the bridge's name: relation / ways' bridge:name of the longest carried way
        lw = max(g['ways'], key=lambda w: cumlen(w.pts)[-1])
        if lw.tags.get('bridge:name'):
            g['tags']['bridge:name'] = lw.tags['bridge:name']
    for gi, g in enumerate(groups):
        for w in g['ways']:
            w.group = gi
        for w in g['ways']:                                 # way tags fill group gaps (structure / name / ele)
            for k in ('bridge:structure', 'bridge:name', 'name', 'ele', 'start_date', 'lit', 'bridge:support'):
                if w.tags.get(k):
                    g['tags'].setdefault(k, w.tags[k])
    log(f'bridges: {len(ways)} carried ways, {len(outlines)} outlines, {len(rels)} relations -> {len(groups)} structures')
    return ways, groups


# ------------------------------------------------------------------ obstacles / type
def water_intervals(env, pts, step=4.):
    P, s = resample(pts, step)
    lv = env.water(P[:, :2]); wet = np.isfinite(lv)
    out = []; i = 0
    while i < len(wet):
        if wet[i]:
            j = i
            while j + 1 < len(wet) and wet[j + 1]:
                j += 1
            out.append((float(s[i]), float(s[j]), float(np.nanmax(lv[i:j + 1]))))
            i = j + 1
        else:
            i += 1
    return out, P, s, lv


def nav_clearance(W, nav=None):
    """Vertical clearance over a water interval of width W (m) along the deck.

    Small-craft prior 0.045 W + 2 m (2.5..70 m). With navigation context (nav, from navigation_context()): a tagged
    clearance wins; movable bridges keep a low closed clearance (0.02 W + 3 m, 3..15 m: they open for shipping); fixed
    bridges over a ship channel (tagged fairway / ship waterway, or sea-level water >= 80 m wide with mapped quays /
    cranes nearby) get the deep-draft prior 38 m + 0.01 W (38..67 m; USCG-style fixed-bridge clearances).
    """
    base = float(np.clip(.045 * W + 2., 2.5, 70.))
    if not nav:
        return base
    if nav.get('tagged_clearance_m'):
        return float(nav['tagged_clearance_m'])
    if nav.get('movable'):
        return float(np.clip(.02 * W + 3., 3., 15.))
    if nav.get('ship') and W >= 60:
        return max(base, float(np.clip(38. + .01 * W, 38., 67.)))
    return base


CLEARANCE_KEYS = ('seamark:bridge:clearance_height', 'bridge:clearance', 'clearance', 'maxheight:marine')
NAV_SEAMARK = ('fairway', 'recommended_track', 'navigation_line', 'dredged_area')


def navigation_context(g, F, env, axis, log=None):
    """Generic navigation evidence for one bridge group (tags first, then mapped port features at sea level)."""
    from shapely.geometry import LineString, Point
    t = dict(g['tags']); tags_all = [t] + [w.tags for w in g['ways']]
    movable = any(x.get('bridge') == 'movable' or x.get('bridge:movable') not in (None, 'no') for x in tags_all)
    res = dict(movable=bool(movable), ship=False, tagged_clearance_m=None, reasons=[])
    for x in tags_all:
        for k in (('seamark:bridge:clearance_height_closed',) if movable else ()) + CLEARANCE_KEYS:
            v = num(x.get(k))
            if v and 1. < v < 120.:
                res['tagged_clearance_m'] = v; res['reasons'].append(f'tag {k}={x.get(k)}'); break
        if res['tagged_clearance_m']:
            break
    ln = LineString(axis[:, :2])
    for w in F.ways:
        wt = w['tags']
        nav_tag = wt.get('seamark:type') in NAV_SEAMARK or (wt.get('waterway') and (wt.get('ship') in ('yes', 'designated') or
                                                                                     str(wt.get('CEMT', '')).upper() in ('IV', 'VA', 'VB', 'VIA', 'VIB', 'VIC', 'VII')))
        if nav_tag and len(w['pts']) >= 2 and LineString(w['pts']).intersects(ln):
            res['ship'] = True; res['reasons'].append(f"crosses way {w['id']} ({wt.get('seamark:type') or 'waterway ' + str(wt.get('waterway'))})"); break
    # untagged harbour evidence only for structures that can reach a deep-draft clearance: a long-span type, or an axis long
    # enough to climb ~40 m and back at <= 6 % (most short bridges over port waterways are movable or low)
    long_span = g.get('type') in ('cable-stayed', 'suspension', 'cantilever', 'arch', 'box_girder')
    if not res['ship'] and (long_span or float(cumlen(axis[:, :2])[-1]) >= 2 * 38. / .06):
        ivs, P, s, lv = water_intervals(env, axis)
        wide = [(a, b, l) for a, b, l in ivs if b - a >= 80. and abs(l - getattr(env, 'sea', 0.)) < 1.5]
        if wide:
            a, b, l = max(wide, key=lambda r: r[1] - r[0])
            c = Point(at_s(axis[:, :2], cumlen(axis[:, :2]), [.5 * (a + b)])[0])
            port = [w for w in F.ways if w['tags'].get('man_made') in ('quay', 'crane') and len(w['pts']) >= 2
                    and LineString(w['pts']).distance(c) < 600.] + \
                   [n for n in F.nodes.values() if n['tags'].get('man_made') == 'crane' and Point(n['xy']).distance(c) < 600.]
            if port:
                res['ship'] = True
                res['reasons'].append(f'sea-level water {b - a:.0f} m wide with {len(port)} mapped quay / crane features within 600 m')
    return res


class DeckSurface:
    """Measured elevated-surface heights (scene key deck_surface_v1, tools/prepare_deck_surface_v1.py): `deck` = lidar
    bridge-deck class, `hi` = highest non-ground / vegetation / building return (or the provider DSM)."""

    def __init__(self, scene):
        import os
        from pathlib import Path
        self.ok = False; self.reason = None
        rec = scene.get('deck_surface_v1')
        if os.environ.get('TT_BRIDGE_MEASURED', '1') == '0':
            self.reason = 'disabled (TT_BRIDGE_MEASURED=0)'; return
        if not rec:
            self.reason = 'no deck_surface_v1 key (no open lidar / DSM prepared for this scene)'; return
        f = Path(__file__).resolve().parents[1] / rec['file']
        if not f.exists():
            self.reason = f'missing {rec["file"]}'; return
        d = np.load(f)
        self.layers = {k: d[k] for k in d.files}
        self.west, self.north = float(rec['west_m']), float(rec['north_m'])
        self.sx, self.sy = (float(v) for v in rec['cell_m'])
        self.rec = rec; self.ok = True

    def sample(self, layer, xy):
        a = self.layers.get(layer)
        xy = np.asarray(xy, float).reshape(-1, 2)
        if a is None:
            return np.full(len(xy), np.nan)
        c = np.floor((xy[:, 0] - self.west) / self.sx).astype(int); r = np.floor((self.north - xy[:, 1]) / self.sy).astype(int)
        ok = (c >= 0) & (c < a.shape[1]) & (r >= 0) & (r < a.shape[0])
        out = np.full(len(xy), np.nan); out[ok] = a[r[ok], c[ok]]
        return out


def measured_heights(w, surf, env):
    """Per-station measured road-surface height of a carried way (NaN where unmeasured / rejected).

    Samples across the carriageway (5 offsets, +-45 % of its width) at each station; the lidar bridge-deck class when the
    way has it on >= 30 % of its stations, else the highest-return layer. A station needs >= 2 samples; its value is their
    median (vehicles / barriers / signs are outliers). Rejected: values < 1 m above the ground or water (ground or water
    returns, or a deck the survey did not resolve) and values > 1.5 m off the +-25 m running median of the way."""
    from scipy.ndimage import median_filter
    pts = w.st_pts; n = len(pts)
    tg = unit(np.gradient(pts[:, :2], axis=0)) if n > 1 else np.array([[1., 0.]]); nr = lateral_of(tg)
    offs = np.linspace(-.45, .45, 5) * w.width
    xy = (pts[:, None, :2] + nr[:, None, :] * offs[None, :, None]).reshape(-1, 2)
    layer = 'deck'
    v = surf.sample('deck', xy).reshape(n, 5)
    if (np.isfinite(v).sum(1) >= 2).mean() < .3:
        layer = 'hi'; v = surf.sample('hi', xy).reshape(n, 5)
    good = np.isfinite(v).sum(1) >= 2
    m = np.full(n, np.nan)
    if good.any():
        m[good] = np.nanmedian(v[good], axis=1)
    base = env.ground(pts[:, :2]); wl = env.water(pts[:, :2]); base = np.where(np.isfinite(wl), np.maximum(base, wl), base)
    m[m < base + 1.] = np.nan
    fin = np.isfinite(m); s = np.asarray(w.st_s, float)
    if fin.sum() >= 3:
        # distance-based (stations are not uniform: OSM vertices sit between the 5 m grid stations)
        fs_, fv = s[fin], m[fin]
        med = np.array([np.median(fv[np.abs(fs_ - t) <= 25.]) for t in fs_])
        keep = np.abs(fv - med) <= 1.5
        out = np.full(n, np.nan)
        if keep.sum() >= 3:
            ks, kv = fs_[keep], fv[keep]
            sm = np.array([np.mean(kv[np.abs(ks - t) <= 7.5]) for t in ks])     # 15 m moving mean: one value per place
            out[np.flatnonzero(fin)[keep]] = sm
        m = out
    elif fin.any():
        m[:] = np.nan                                   # one or two isolated values: no profile evidence
    return m, layer


def required_span(W, total_len):
    if W <= 60:
        return W
    if W > 800:
        return .8 * W
    if W > 300:
        return float(np.clip(.4 * W, 80, 250))
    return 60. + .1 * (W - 60)


def choose_type(g, env, axis, kind, log):
    tag = g['tags'].get('bridge:structure')
    t = STRUCT_ALIAS.get(str(tag).lower()) if tag else None
    bridge_v = g['tags'].get('bridge', 'yes')
    L = float(cumlen(axis)[-1])
    ivs, P, s, lv = water_intervals(env, axis)
    Wmax = max([b - a for a, b, _ in ivs], default=0.)
    ground = env.ground(P[:, :2])
    s_req = required_span(Wmax, L) if Wmax else 0.
    reason = f'tag bridge:structure={tag}' if t else ''
    if t in ('suspension', 'cable-stayed') and Wmax < 80:
        # long-span types need a long clear span: a tagged approach / continuation over land without a deep valley
        # (mapped towers are handled by the caller) is built as a girder viaduct
        ends = float(np.nanmax(ground[[0, -1]])) if len(ground) else 0.
        if not len(ground) or ends - float(np.nanmin(ground)) < max(40., .25 * L):
            t, reason = 'girder', f'tag bridge:structure={tag} without a long clear span here (water {Wmax:.0f} m, no deep valley) -> girder viaduct'
    if not t:
        if bridge_v == 'boardwalk':
            t, reason = 'boardwalk', 'bridge=boardwalk'
        elif bridge_v == 'trestle':
            t, reason = 'trestle', 'bridge=trestle'
        elif s_req > 600:
            t = 'suspension'
        elif s_req > 250:
            t = 'cable-stayed'
        elif s_req > 90:
            t = 'truss' if kind == 'rail' else 'box_girder'
        elif s_req > 45:
            t = 'truss' if kind == 'rail' else 'girder'
        else:
            t = 'beam'
        if not reason:
            reason = f'span rule: widest water {Wmax:.0f} m along the axis -> required clear span {s_req:.0f} m ({kind})'
    return t, dict(reason=reason, water_intervals=[[round(a, 1), round(b, 1), round(c, 2)] for a, b, c in ivs], widest_water_m=round(Wmax, 1),
                   required_span_m=round(s_req, 1), axis_length_m=round(L, 1))


def type_depth(t, span, kind):
    if t == 'suspension':
        return max(3., span / 170.)
    if t == 'cable-stayed':
        return 3.0
    if t in ('box_girder', 'girder'):
        return max(1.6, min(6., span / 25.))
    if t in ('truss', 'cantilever'):
        return 1.4                                  # through truss: floor system only under the deck
    if t == 'arch':
        return 1.4
    if t in ('boardwalk',):
        return .35
    return max(.9, min(2.4, span / 18.))


# ------------------------------------------------------------------ profile solve
class Stations:
    def __init__(self):
        self.P = []; self.way = []; self.s = []; self.edges = []; self.node_of = {}

    def add_way(self, w, step=5.):
        P = smooth_polyline(w.pts, 0)
        sv = cumlen(P)
        ts = np.unique(np.concatenate([np.linspace(0, sv[-1], max(2, int(math.ceil(sv[-1] / step)) + 1)), sv]))
        pts = at_s(P, sv, ts)
        idx = []
        vert_of_t = {round(float(t), 6): k for k, t in enumerate(sv)}
        for t, p in zip(ts, pts):
            k = vert_of_t.get(round(float(t), 6))
            nid = w.nodes[k] if k is not None and k < len(w.nodes) else None
            if nid is not None and nid in self.node_of:
                i = self.node_of[nid]
            else:
                i = len(self.P); self.P.append(p); self.way.append(w); self.s.append(float(t))
                if nid is not None:
                    self.node_of[nid] = i
            idx.append(i)
        for a, b in zip(idx[:-1], idx[1:]):
            if a != b:
                self.edges.append((a, b, float(np.linalg.norm(np.asarray(self.P[a]) - np.asarray(self.P[b]))), w.grade))
        w.st_idx = np.asarray(idx); w.st_s = ts; w.st_pts = pts
        return idx


def _cone_min(W, vals, mask):
    """min_k(vals_k + grade distance(k, i)) over the stations in mask (super-source Dijkstra); +inf when mask is empty."""
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    N = W.shape[0]
    if not mask.any():
        return np.full(N, np.inf)
    v0 = float(np.min(vals[mask]))
    k = np.flatnonzero(mask)
    src = sparse.csr_matrix(((vals[k] - v0) + 1e-9, (np.zeros(len(k), int), k)), shape=(1, N))
    G = sparse.vstack([sparse.hstack([W, sparse.csr_matrix((N, 1))]), sparse.hstack([src, sparse.csr_matrix((1, 1))])]).tocsr()
    return v0 + dijkstra(G, directed=True, indices=[N])[0][:N]


def find_crossings(ways, S, max_link_m=80.):
    """Crossings between carried ways (centrelines intersecting at an angle) that are not the same junction: stations of
    both ways over the other's width, the crossing angle and both layers. Ways linked through the station graph within
    max_link_m of the crossing (forks / merges) do not count."""
    import shapely
    from shapely.geometry import LineString, Point
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    N = len(S.P)
    r, c, l = [], [], []
    for a, b, ln, gr in S.edges:
        r += [a, b]; c += [b, a]; l += [ln, ln]
    G = sparse.csr_matrix((np.maximum(l, 1e-6), (r, c)), shape=(N, N))
    lines = [LineString(w.st_pts[:, :2]) for w in ways]
    tree = shapely.STRtree(lines)
    out = []
    for ia, wa in enumerate(ways):
        for ib in tree.query(lines[ia], predicate='intersects'):
            ib = int(ib)
            if ib <= ia:
                continue
            wb = ways[ib]
            inter = lines[ia].intersection(lines[ib])
            for p in shapely.get_coordinates(inter):
                sa = lines[ia].project(Point(p)); sb = lines[ib].project(Point(p))
                ka = int(np.clip(np.searchsorted(wa.st_s, sa), 0, len(wa.st_s) - 1)); kb = int(np.clip(np.searchsorted(wb.st_s, sb), 0, len(wb.st_s) - 1))
                ta = wa.tangents[ka]; tb = wb.tangents[kb]
                cosang = abs(float(ta @ tb)) / max(np.linalg.norm(ta) * np.linalg.norm(tb), 1e-9)
                if cosang > .85:
                    continue
                if wa.st_idx[ka] == wb.st_idx[kb]:
                    continue
                d = dijkstra(G, indices=[int(wa.st_idx[ka])], limit=max_link_m)[0]
                if np.isfinite(d[int(wb.st_idx[kb])]):
                    continue
                sin = math.sqrt(max(1e-6, 1 - cosang ** 2))
                ha = (wb.width / 2 + 1.5) / max(.3, sin) + wa.hw_total * cosang
                hb = (wa.width / 2 + 1.5) / max(.3, sin) + wb.hw_total * cosang
                out.append(dict(a=wa, b=wb, sel_a=wa.st_idx[np.abs(wa.st_s - sa) <= ha + 2.5], sel_b=wb.st_idx[np.abs(wb.st_s - sb) <= hb + 2.5],
                                xy=[round(float(p[0]), 1), round(float(p[1]), 1)], angle_deg=round(math.degrees(math.acos(min(1., cosang))), 1)))
    return out


def solve_profiles(ways, groups, env, roads_under, rails_under, depths, log, surf=None):
    """Deck height for every carried way station (graph over all carried ways).

    Measured road-surface heights (deck_surface_v1 lidar / DSM, measured_heights()) pin the stations they cover; chain-end
    pins that contradict them within the grade are released. Stacked crossings between carried ways are separated
    afterwards (vertical-separation pass: >= CROSS_CLEAR_M + the upper structure's depth, layer order first)."""
    import shapely
    from shapely.geometry import LineString
    S = Stations()
    for w in sorted(ways, key=lambda w: -len(w.pts)):
        S.add_way(w)
    P = np.asarray(S.P); N = len(P)
    if not N:
        return
    deg = defaultdict(int)                       # carried ways touching each OSM node (any vertex: merges mid-way count)
    for w in ways:
        for nid in set(w.nodes):
            deg[nid] += 1
    elevated_nodes = getattr(solve_profiles, 'elevated_nodes', set())
    # ---------------- measured deck heights (lidar / DSM)
    meas = np.full(N, np.nan); meas_deck = np.zeros(N, bool)     # meas_deck: from the lidar bridge-deck class
    mrep = dict(available=bool(surf is not None and surf.ok), reason=None if surf is None else surf.reason,
                source=(surf.rec.get('source') if surf is not None and surf.ok else None), ways={})
    if surf is not None and surf.ok:
        from scipy.spatial import cKDTree
        for w in ways:
            w.tangents = unit(np.gradient(w.st_pts[:, :2], axis=0)) if len(w.st_pts) > 1 else np.array([[1., 0.]])
        per = {w.id: measured_heights(w, surf, env) for w in ways}
        # stacked / crossing footprints: the survey sees the top deck only. A station whose footprint overlaps another carried
        # way keeps its value only when it is the higher layer (same layer, unrelated ways: dropped on both)
        allp = np.vstack([w.st_pts[:, :2] for w in ways]); owner = np.concatenate([np.full(len(w.st_pts), k) for k, w in enumerate(ways)])
        kt = cKDTree(allp); maxhw = max(w.hw_total for w in ways)
        node_sets = [set(w.nodes) for w in ways]
        for ka, wa in enumerate(ways):
            m, layer = per[wa.id]
            if not np.isfinite(m).any():
                mrep['ways'][wa.id] = dict(layer=layer, stations=int(len(m)), measured=0)
                continue
            for k in np.flatnonzero(np.isfinite(m)):
                for j in kt.query_ball_point(wa.st_pts[k, :2], wa.hw_total + maxhw + 3.):
                    kb = owner[j]
                    if kb == ka:
                        continue
                    wb = ways[kb]
                    if np.linalg.norm(allp[j] - wa.st_pts[k, :2]) > wa.hw_total + wb.hw_total + 3.:   # footprints + shoulders / edges
                        continue
                    if wa.group == wb.group and wa.layer == wb.layer:
                        continue
                    if wb.layer < wa.layer:
                        continue
                    if wb.layer == wa.layer and (node_sets[ka] & node_sets[kb]):
                        continue                                   # fork / merge of connected ways at one level
                    m[k] = np.nan
                    break
            # smooth the surviving runs (3-station moving mean); pins need >= 3 consecutive measured stations
            fin = np.isfinite(m); sm = m.copy()
            runs = np.zeros(len(m), bool); k = 0
            while k < len(m):
                if fin[k]:
                    j = k
                    while j + 1 < len(m) and fin[j + 1]:
                        j += 1
                    if j - k + 1 >= 3:
                        runs[k:j + 1] = True
                    k = j + 1
                else:
                    k += 1
            for k in np.flatnonzero(runs):
                i = wa.st_idx[k]
                if not np.isfinite(meas[i]):
                    meas[i] = sm[k]; meas_deck[i] = layer == 'deck'
                elif abs(meas[i] - sm[k]) <= 1.:
                    meas[i] = .5 * (meas[i] + sm[k])
                else:
                    meas[i] = np.inf                       # shared station measured differently by two ways: dropped below
            mrep['ways'][wa.id] = dict(layer=layer, stations=int(len(m)), measured=int(runs.sum()))
    meas[np.isinf(meas)] = np.nan
    # graph consistency: measured neighbours must agree within the carried way's grade (+0.3 m); offenders are dropped
    for _ in range(3):
        bad = set()
        for a, b, ln, gr in S.edges:
            if np.isfinite(meas[a]) and np.isfinite(meas[b]) and abs(meas[a] - meas[b]) > gr * 1.5 * ln + .3:
                bad.update((a, b))
        if not bad:
            break
        meas[list(bad)] = np.nan
    # groups with measured decks: rule-based ship-channel clearances do not apply (the survey shows the real deck)
    gmeas = defaultdict(list)
    for w in ways:
        gmeas[w.group].append(np.isfinite(meas[w.st_idx]))
    gshare = {gi: float(np.mean(np.concatenate(v))) for gi, v in gmeas.items()}
    # lower bounds
    L = np.full(N, -1e9); Lh = np.full(N, -1e9); pin = np.full(N, np.nan); target = np.full(N, np.nan)
    Lh_obs = np.full(N, -1e9)                     # hard bounds from mapped obstacles (roads / rails) only
    road_tree = shapely.STRtree([r[0] for r in roads_under]) if roads_under else None
    rail_tree = shapely.STRtree([r[0] for r in rails_under]) if rails_under else None
    for w in ways:
        g = groups[w.group]; d = depths[w.group]; idx = w.st_idx; pts = w.st_pts; s = w.st_s; Lw = s[-1]
        tg = w.tangents = unit(np.gradient(pts[:, :2], axis=0)) if len(pts) > 1 else np.array([[1., 0.]])
        nrm = np.column_stack([-tg[:, 1], tg[:, 0]])
        hw = w.hw_total
        samp = np.concatenate([pts[:, None, :2] + nrm[:, None, :] * o for o in (-hw, 0., hw)], axis=1).reshape(-1, 2)
        gr = env.ground(samp).reshape(len(pts), 3); wl = env.water(samp).reshape(len(pts), 3)
        gmax = np.nanmax(gr, 1); wmax = np.nanmax(np.where(np.isfinite(wl), wl, -1e9), 1); wet = wmax > -1e8
        # water intervals along this way
        nav = np.zeros(len(pts))
        i = 0
        while i < len(pts):
            if wet[i]:
                j = i
                while j + 1 < len(pts) and wet[j + 1]:
                    j += 1
                W = s[j] - s[i]; c = nav_clearance(W, g.get('nav') if gshare.get(w.group, 0.) < .2 else None)
                for k in range(i, j + 1):
                    u = (s[k] - s[i]) / max(W, 1e-6); taper = min(1., min(u, 1 - u) / .15) if W > 40 else 1.
                    nav[k] = max(2.5, c * (.3 + .7 * taper))
                i = j + 1
            else:
                i += 1
        end_zone = np.minimum(s, Lw - s) < min(15., Lw * .2)
        lb = np.where(wet, -1e9, gmax + d + .5)                  # soft: ground clearance (abutment zones may ramp)
        lb = np.where(end_zone & ~wet, gmax - 3., lb)
        hb = np.where(wet, wmax + nav + d, -1e9)                 # hard: navigation clearance
        ho = np.full(len(pts), -1e9)
        # roads / rails underneath: where an under-feature crosses the deck corridor (at an angle, not an approach or
        # continuation running along the deck), every station over its width gets its clearance as a hard bound
        import shapely as _sh
        centre = LineString(pts[:, :2]); corridor = centre.buffer(hw, cap_style='flat')
        for tree, items in ((road_tree, roads_under), (rail_tree, rails_under)):
            if tree is None:
                continue
            for h in tree.query(corridor, predicate='intersects'):
                line, zf, wid, ident, clear = items[h]
                if ident == w.id:
                    continue
                inter = line.intersection(centre)
                if inter.is_empty:
                    continue
                for c in _sh.get_coordinates(inter):
                    u_ = line.project(_sh.geometry.Point(c)); sc = centre.project(_sh.geometry.Point(c))
                    a_ = np.asarray(line.interpolate(max(0., u_ - 3.)).coords[0]); b_ = np.asarray(line.interpolate(u_ + 3.).coords[0])
                    dl = b_ - a_; nl = np.linalg.norm(dl)
                    kk = int(np.clip(np.searchsorted(s, sc), 0, len(s) - 1))
                    cosang = abs(float(dl @ tg[kk]) / nl) if nl > 1e-6 else 1.
                    if cosang > .85:
                        continue                                  # runs along the deck: approach / continuation
                    half = (wid / 2 + 1.5) / max(.3, math.sqrt(1 - cosang ** 2)) + hw * cosang
                    zc = zf(c) + clear + d
                    sel = np.abs(s - sc) <= half + 2.5
                    hb[sel] = np.maximum(hb[sel], zc); ho[sel] = np.maximum(ho[sel], zc)
        for k, i in enumerate(idx):
            L[i] = max(L[i], lb[k]); Lh[i] = max(Lh[i], hb[k]); Lh_obs[i] = max(Lh_obs[i], ho[k])
        # pins: chain ends (node not shared with another carried way)
        for k_end, nid in ((0, w.nodes[0]), (len(idx) - 1, w.nodes[-1])):
            if deg[nid] <= 1 and nid not in elevated_nodes:
                pin[idx[k_end]] = float(env.road_z(pts[k_end:k_end + 1, :2])[0])
        e = num(g['tags'].get('ele')) if g['tags'].get('ele') else None
        if e is not None:
            z_ele = e - (env.scene['origin'].get('altitude_m') or 0.)
            if -50 < z_ele < 600:
                mid = idx[len(idx) // 2]; target[mid] = max(target[mid] if np.isfinite(target[mid]) else -1e9, z_ele)
    if surf is not None and surf.ok:
        # a measured station far below a mapped road / rail clearance is a bad measurement (or a mis-tagged obstacle)
        bad = np.isfinite(meas) & ~meas_deck & (Lh_obs > meas + 3.)     # bridge-deck returns are trusted over the map
        meas[bad] = np.nan
        mrep['dropped_below_obstacle_bound'] = int(bad.sum())
        mrep['measured_stations'] = int(np.isfinite(meas).sum())
        mm_ = np.isfinite(meas)
        Lh = np.where(mm_, np.minimum(Lh, np.where(meas_deck, meas, np.maximum(Lh_obs, meas))), Lh)   # the survey replaces the priors there
    # ties between side-by-side ways of the same group
    ties = []
    by_group = defaultdict(list)
    for w in ways:
        by_group[w.group].append(w)
    for gws in by_group.values():
        if len(gws) < 2:
            continue
        for a in gws:
            for b in gws:
                if a is b or a.layer != b.layer:
                    continue
                from scipy.spatial import cKDTree
                tb = cKDTree(b.st_pts[:, :2]); dd, jj = tb.query(a.st_pts[:, :2])
                lim = a.hw_total + b.hw_total + 4.
                for k in np.flatnonzero(dd < lim):
                    ties.append((a.st_idx[k], b.st_idx[jj[k]]))
    # numerics on a sparse graph: harmonic interpolation of pins / ele targets, grade-limited upper envelope (shortest
    # paths from a super source), constrained Laplacian smoothing; side-by-side ties are zero-length edges.
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components, dijkstra
    rows, cols, lens, grades = [], [], [], []
    for a, b, ln, gr in S.edges:
        rows += [a, b]; cols += [b, a]; lens += [ln, ln]; grades += [gr, gr]
    ne = len(rows)
    # ties near measured stations would pull unmeasured gaps toward the neighbouring carriageway: the survey already
    # relates side-by-side decks there, so those ties are dropped (gaps interpolate along their own way)
    near_m = np.zeros(N, bool)
    for w in ways:
        mw = np.isfinite(meas[w.st_idx])
        if mw.any():
            sw = w.st_s[mw]
            near_m[w.st_idx] |= np.array([np.min(np.abs(sw - t)) <= 15. for t in w.st_s])
    ties = [(a, b) for a, b in ties if not (near_m[a] or near_m[b])]
    for a, b in ties:                                # ties: smoothing only (soft), never in the grade envelope
        rows += [a, b]; cols += [b, a]; lens += [0., 0.]; grades += [1., 1.]
    rows = np.asarray(rows, int); cols = np.asarray(cols, int); lens = np.asarray(lens); grades = np.asarray(grades)
    Adj = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N))
    Adj.data[:] = 1.
    deg_ = np.asarray(Adj.sum(1)).ravel()
    W = sparse.csr_matrix((np.maximum(lens[:ne] * grades[:ne], 1e-9), (rows[:ne], cols[:ne])), shape=(N, N))
    # chain-end pins contradicting measured heights within the grade (approach continues elevated) are released
    pin0 = pin.copy(); released_meas = []
    mm = np.isfinite(meas)
    if mm.any():
        upm = _cone_min(W, np.where(mm, meas, 0.), mm); downm = -_cone_min(W, np.where(mm, -meas, 0.), mm)
        for i in np.flatnonzero(np.isfinite(pin0) & ~mm):
            if pin0[i] < downm[i] - 1. or pin0[i] > upm[i] + 1.:
                released_meas.append(dict(station=int(i), pin=round(float(pin0[i]), 2), measured_band=[round(float(downm[i]), 2), round(float(upm[i]), 2)]))
                pin0[i] = np.nan
        pin0[mm] = meas[mm]
    ncomp, lab = connected_components(Adj, directed=False)
    Lap = sparse.diags(deg_) - Adj
    Dinv = sparse.diags(1. / np.maximum(deg_, 1))

    def run(Lx, U):
        """Lx: crossing lifts (soft: they yield to pin cones like ground clearance, never release a pin); U: crossing caps."""
        pin = pin0.copy()
        fixed = np.isfinite(pin)
        Lc = np.maximum(np.maximum(L, Lh), Lx)
        lbz = np.where(Lc > -1e8, Lc, -1e9)
        # pins a hard clearance cannot reach within the grade (DTM cuts / removed approach embankments) are released
        released = []
        if (Lh > -1e8).any() and fixed.any():
            hz = np.where(Lh > -1e8, Lh, -1e5); C0 = float(np.max(hz)) + 1.
            src0 = sparse.csr_matrix(((C0 - hz) + 1e-9, (np.zeros(N, int), np.arange(N))), shape=(1, N))
            G0 = sparse.vstack([sparse.hstack([W, sparse.csr_matrix((N, 1))]), sparse.hstack([src0, sparse.csr_matrix((1, 1))])]).tocsr()
            eh = C0 - dijkstra(G0, directed=True, indices=[N])[0][:N]
            for i in np.flatnonzero(fixed):
                # measured pins too (tolerance 1.5 m): a mapped road / rail below that the grade cannot clear from the
                # survey value means the survey caught a lower surface there (gap, joint, approach slab)
                if eh[i] > pin[i] + (1.5 if mm[i] else 1.0):
                    released.append(dict(station=int(i), pin=round(float(pin[i]), 2), required=round(float(eh[i]), 2))); pin[i] = np.nan
            fixed = np.isfinite(pin)
        known = np.where(fixed, pin, np.where(np.isfinite(target), target, np.nan))
        z = np.where(lbz > -1e8, lbz, 0.)
        for c in range(ncomp):
            idx = np.flatnonzero(lab == c); kn = idx[np.isfinite(known[idx])]; fr = idx[~np.isfinite(known[idx])]
            if len(kn) == 0:
                z[idx] = np.max(lbz[idx]) if np.max(lbz[idx]) > -1e8 else 0.
                continue
            z[kn] = known[kn]
            if len(fr):
                from scipy.sparse.linalg import spsolve
                M = Lap[fr][:, fr].tocsc() + sparse.identity(len(fr)) * 1e-9
                rhs = -(Lap[fr][:, kn] @ known[kn])
                z[fr] = spsolve(M, rhs)
        harmonic = z.copy()
        z = np.maximum(z, lbz)

        def envelope2(z):
            C = float(np.max(z)) + 1.
            src = sparse.csr_matrix(((C - z) + 1e-9, (np.zeros(N, int), np.arange(N))), shape=(1, N))
            G = sparse.vstack([sparse.hstack([W, sparse.csr_matrix((N, 1))]), sparse.hstack([src, sparse.csr_matrix((1, 1))])]).tocsr()
            dist = dijkstra(G, directed=True, indices=[N])[0][:N]
            return np.where(fixed, z, np.maximum(z, C - dist))
        # pin cones: a deck cannot rise faster than its grade away from a pinned end (ceiling, lower bounds still win)
        if fixed.any():
            up = _cone_min(W, np.where(fixed, pin, 0.), fixed)
            ceiling = np.maximum(np.where(np.isfinite(up), up, np.inf), harmonic + .05)   # inconsistent pins: ramp between them
        else:
            ceiling = np.full(N, np.inf)
        um = np.isfinite(U)
        if um.any():                                  # crossing upper bounds, grade-limited around each crossing
            # the cap spreads through free stations only: a pinned (measured) station already holds its height and must
            # not pass a crossing's cap on to unmeasured gaps beyond it
            keep = sparse.diags((~(fixed & ~um)).astype(float))
            ceiling = np.minimum(ceiling, _cone_min((keep @ W @ keep).tocsr(), np.where(um, U, 0.), um))
        # soft lower bounds yield to the pin cones (decks ramp down to their abutments); hard ones never do
        lbz = np.maximum(np.where(Lh > -1e8, Lh, -1e9), np.minimum(lbz, ceiling))

        def cap(z):
            return np.where(fixed, pin, np.maximum(np.minimum(z, ceiling), lbz))
        for it in range(4):
            z = cap(envelope2(z))
            for _ in range(150):
                new = Dinv @ (Adj @ z)
                z = cap(np.where(deg_ > 0, .5 * z + .5 * new, z))
        z = cap(envelope2(z))
        run.floor = -_cone_min(W, np.where(fixed, -pin, 0.), fixed) if fixed.any() else np.full(N, -np.inf)
        return z, pin, fixed, Lc, released
    # ---------------- vertical separation of stacked crossings
    import os
    crossings = find_crossings(ways, S) if len(ways) > 1 and os.environ.get('TT_BRIDGE_CROSSINGS', '1') != '0' else []
    crossings = [c for c in crossings if bool(env.in_core(np.asarray([c['xy']]))[0])]    # context ring: no detailed ground / decks
    U = np.full(N, np.nan); Lh_c = np.full(N, -1e9)
    z, pin, fixed, Lc, released = run(Lh_c, U)

    def order(c, z):
        a, b = c['a'], c['b']
        if a.layer != b.layer:
            return (a, c['sel_a'], b, c['sel_b']) if a.layer > b.layer else (b, c['sel_b'], a, c['sel_a'])
        return (a, c['sel_a'], b, c['sel_b']) if np.mean(z[c['sel_a']]) >= np.mean(z[c['sel_b']]) else (b, c['sel_b'], a, c['sel_a'])

    def gaps(z):
        res = []
        for c in crossings:
            top, ts, bot, bs = order(c, z)
            req = CROSS_CLEAR_M + depths[top.group]
            res.append((c, top, ts, bot, bs, float(np.min(z[ts]) - np.max(z[bs])), req))
        return res
    before = gaps(z)
    # first pass: split the deficit (lift the upper deck, lower the lower one) from the unseparated solution; later passes
    # (the two decks are linked through the network further away and moved together) only lower the lower deck further,
    # and the upper deck's lift stays bounded by the first deficit + 0.5 m (no runaway lifts of connected ramps)
    def separate(z, pin, fixed, Lc, released):
        first = {}
        for it in range(8):
            viol_c = [r for r in gaps(z) if r[5] < r[6] - .05]
            if not viol_c:
                break
            for c, top, ts, bot, bs, gap, req in viol_c:
                D = req - gap + .1
                top_fixed = bool(fixed[ts].any()); bot_fixed = bool(fixed[bs].any())
                if top_fixed and bot_fixed:
                    continue
                zb = float(np.max(z[bs])); zt = float(np.min(z[ts]))
                f0 = first.setdefault(id(c), dict(zt=zt, D=D, lift=0.))
                share = 0. if bot_fixed else (1. if (top_fixed or len(first) and it > 0) else .5)
                # hard bounds and the grade cone below neighbouring pins (a cap next to a measured station would be a step)
                floor = max(float(np.max(np.where(Lh[bs] > -1e8, Lh[bs], -1e9))), float(np.max(run.floor[bs])))
                drop = min(D * share, max(0., zb - floor))
                lift = min(D - drop, max(0., f0['D'] + .5 - f0['lift']))
                if drop > 0:
                    U[bs] = np.fmin(U[bs], zb - drop)
                if lift > 0:
                    f0['lift'] += lift
                    Lh_c[ts] = np.maximum(Lh_c[ts], f0['zt'] + f0['lift'])
            z, pin, fixed, Lc, released = run(Lh_c, U)
        return z, pin, fixed, Lc, released
    z, pin, fixed, Lc, released = separate(z, pin, fixed, Lc, released)
    rel_x = 0
    after = gaps(z)
    # crossings the profiles cannot separate further (survey-measured decks, grade cones from measured neighbours): the
    # upper structure is built shallower there so that >= VEH_CLEAR_M stays free under it (deck depth floor 0.9 m)
    reduced = {}
    for c, top, ts, bot, bs, gap, req in after:
        if gap < req - .05:
            dnew = max(.9, gap - VEH_CLEAR_M)
            if dnew < depths[top.group] - .05:
                reduced[top.group] = min(reduced.get(top.group, 9e9), dnew)
    for gi, dnew in reduced.items():
        depths[gi] = dnew
    crep = dict(crossings=len(crossings), required_m=f'{CROSS_CLEAR_M} + upper structure depth', released_lower_measured=int(rel_x) if crossings else 0, depth_reduced={int(k): round(v, 2) for k, v in reduced.items()},
                violations_before=sum(1 for r in before if r[5] < r[6] - .05), violations_after=sum(1 for r in after if r[5] < r[6] - .05),
                items=[dict(top=r[1].id, bottom=r[3].id, top_layer=r[1].layer, bottom_layer=r[3].layer, xy=r[0]['xy'], angle_deg=r[0]['angle_deg'],
                            gap_before_m=round(b[5], 2), gap_after_m=round(r[5], 2), required_m=round(r[6], 2),
                            top_measured=bool(mm[r[2]].any()), bottom_measured=bool(mm[r[4]].any()),
                            top_fixed=bool(fixed[r[2]].any()), bottom_fixed=bool(fixed[r[4]].any()),
                            clear_under_structure_m=round(r[5] - depths[r[1].group], 2))
                       for b, r in zip(before, after)])
    viol = [dict(station=int(i), pin=float(pin[i]), lower_bound=float(Lc[i])) for i in np.flatnonzero(fixed & (Lc > pin + .5) & ~mm)] + \
        [dict(released_pin=r) for r in released] + [dict(released_pin_measured=r) for r in released_meas]
    S.z = z; S.L = Lc; S.pin = pin; S.crossings = crep; S.measured = mrep; S.meas = meas
    for w in ways:
        w.st_z = z[w.st_idx]
        w.st_measured = np.isfinite(meas[w.st_idx])
    log(f'bridges: profile graph {N} stations, {len(S.edges)} edges, {len(ties)} ties, {int(fixed.sum())} pins '
        f'({int(mm.sum())} measured), {len(viol)} pin/lower-bound conflicts; crossings {len(crossings)}: '
        f'{crep["violations_before"]} under clearance before, {crep["violations_after"]} after')
    return S, viol


# ------------------------------------------------------------------ helpers
def lateral_of(tg):
    return np.column_stack([-tg[:, 1], tg[:, 0]])


def deck_axis(g):
    """Longest carried way as the group axis (stations, z, tangents)."""
    w = max(g['ways'], key=lambda w: w.st_s[-1])
    return w


def project_to_axis(axis_pts, s_axis, pts):
    """Station on the axis + signed lateral offset (left +) of points."""
    from shapely.geometry import LineString, Point
    ln = LineString(axis_pts[:, :2]); out = []
    tg = unit(np.gradient(axis_pts[:, :2], axis=0)); nrm = lateral_of(tg)
    for p in pts:
        t = ln.project(Point(p[:2]))
        k = int(np.clip(np.searchsorted(s_axis, t), 1, len(s_axis) - 1))
        base = at_s(axis_pts[:, :2], s_axis, [t])[0]
        n = nrm[k]; off = float((np.asarray(p[:2]) - base) @ n)
        out.append((t, off))
    return np.asarray(out)


def edge_extents(g, ax_pts, ax_s):
    """Left / right deck edge offsets along the axis (all carried ways + their sidewalks)."""
    nb = len(ax_s)
    lo = np.full(nb, np.inf); hi = np.full(nb, -np.inf)
    for w in g['ways']:
        tg = unit(np.gradient(w.st_pts[:, :2], axis=0)); nrm = lateral_of(tg)
        for side, sgn in (('left', 1), ('right', -1)):
            off = w.width / 2 + (1.9 if side in w.sides else 0.) + .35
            e = w.st_pts[:, :2] + nrm * sgn * off
            pr = project_to_axis(ax_pts, ax_s, e)
            k = np.clip(np.searchsorted(ax_s, pr[:, 0]), 0, nb - 1)
            for kk, o in zip(k, pr[:, 1]):
                lo[kk] = min(lo[kk], o); hi[kk] = max(hi[kk], o)
    ok = np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return np.full(nb, -4.), np.full(nb, 4.)
    lo = np.interp(ax_s, ax_s[ok], lo[ok]); hi = np.interp(ax_s, ax_s[ok], hi[ok])
    # widen-only smoothing (decks do not neck between stations)
    from scipy.ndimage import minimum_filter1d, maximum_filter1d, uniform_filter1d
    lo = uniform_filter1d(minimum_filter1d(lo, 5), 3); hi = uniform_filter1d(maximum_filter1d(hi, 5), 3)
    return lo, hi


def colour_of(g, env, img, deck_poly, height, log, support_tags=None):
    tags = g['tags']
    res = dict(source='default')
    paint = grey = None
    if img is not None and img.ok and deck_poly is not None:
        buf = float(np.clip(.25 * max(height, 0), 3., 30.))
        corr = deck_poly.buffer(buf)
        # far reference ring: cables / towers of tall bridges are displaced (relief) into the near surroundings
        ref = deck_poly.buffer(buf + 220).difference(deck_poly.buffer(buf + 120))
        rp, rxy = img.pixels(ref, return_xy=True)
        wet = np.isfinite(env.water(rxy)) if len(rxy) else np.zeros(0, bool)
        c = img.contrast_colours(corr, ref, exclude=rp[wet] if wet.any() else None)
        res.update(imagery=dict(paint=c['paint'], grey=c['grey'], pixels=c['n'], reference_pixels=c['n_ref'], corridor_buffer_m=round(buf, 1)))
        water_like = False
        if c['paint'] and wet.any():               # over water: cyan / blue candidates are usually the water itself
            pr = np.asarray(c['paint'][0]); h = math.degrees(math.atan2(math.sqrt(3) * (pr[1] - pr[2]), 2 * pr[0] - pr[1] - pr[2])) % 360
            water_like = 150 <= h <= 260 and c['paint'][1] < .15
            res['imagery']['rejected_water_like'] = bool(water_like)
        if c['paint'] and not water_like and (c['paint'][1] >= .04 or c.get('paint_ratio', 0) > 6.):
            paint = albedo_from_imagery(c['paint'][0], .05, .45); res['source'] = 'imagery'
        if c['grey'] and c['grey'][1] >= .04:
            grey = albedo_from_imagery(c['grey'][0], .12, .55)
    if paint is None:
        for src in [tags] + [m_['tags'] for m_ in (support_tags or [])]:
            for k in ('bridge:colour', 'colour', 'building:colour'):
                t = hex_colour(src.get(k))
                if t:
                    paint = t; res['source'] = f'osm {k}' + ('' if src is tags else ' (mapped support)'); break
            if paint is not None:
                break
    res['paint'] = paint; res['grey'] = grey
    return res


# ------------------------------------------------------------------ main
def generate(F, env, img, out, scene, log=print):
    import shapely
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import unary_union
    ways, groups = build_groups(F, log)
    if not groups:
        return dict(structures=[], ways={})
    # obstacles underneath: scene roads (not bridges / tunnels) + OSM railways (not bridges / tunnels)
    roads_under = []
    for r in scene.get('roads') or []:
        t = r.get('tags') or {}
        if t.get('bridge') not in (None, 'no') or t.get('tunnel') not in (None, 'no') or len(r.get('points') or []) < 2:
            continue
        pts = np.asarray(r['points'], float)[:, :2]
        roads_under.append((LineString(pts), (lambda c: float(env.road_z(np.asarray(c)[None, :2])[0])), r.get('width_m', 6.), r.get('id'),
                            road_clearance(t)))
    rails_under = []
    for w in F.ways:
        t = w['tags']
        if t.get('railway') in RAIL and t.get('bridge') in (None, 'no') and t.get('tunnel') in (None, 'no'):
            rails_under.append((LineString(w['pts']), (lambda c: float(env.ground(np.asarray(c)[None, :2])[0])), 4.5, w['id'], 6.6))
    # types + depths per group (before the profile)
    info = []
    depths = {}
    for gi, g in enumerate(groups):
        ax = max(g['ways'], key=lambda w: cumlen(w.pts)[-1])
        kind = 'rail' if any(w.kind == 'rail' for w in g['ways']) else ('road' if any(w.kind == 'road' for w in g['ways']) else
                                                                        ('foot' if any(w.kind == 'foot' for w in g['ways']) else 'water'))
        t, why = choose_type(g, env, ax.pts, kind, log)
        span_guess = max(why['required_span_m'], 30.)
        g['type'] = t; g['kind'] = kind; g['why'] = why
        g['nav'] = navigation_context(g, F, env, ax.pts) if why['widest_water_m'] > 0 else None
        if g['nav'] and (g['nav']['ship'] or g['nav']['movable'] or g['nav']['tagged_clearance_m']):
            why['navigation'] = g['nav']
        depths[gi] = type_depth(t, span_guess, kind)
    # ends joining non-bridge ways mapped above ground (layer >= 1: unmapped viaduct / ramp continuations) stay free
    solve_profiles.elevated_nodes = {n for w in F.ways if (w['tags'].get('highway') or w['tags'].get('railway'))
                                     and w['tags'].get('bridge') in (None, 'no') and (num(w['tags'].get('layer'), 0) or 0) >= 1 for n in w['nodes']}
    surf = DeckSurface(scene)
    log(f'bridges: measured deck surface: {"yes (" + str((surf.rec.get("source") or {}).get("provider")) + ")" if surf.ok else "no (" + str(surf.reason) + ")"}')
    S, viol = solve_profiles(ways, groups, env, roads_under, rails_under, depths, log, surf=surf)
    generate.all_ways = [(LineString(w.st_pts[:, :2]), w, groups[w.group]) for w in ways]
    generate.S = S; generate.ways = ways
    summary = []
    way_profiles = {}
    for gi, g in enumerate(groups):
        try:
            rec = build_structure(gi, g, env, img, out, scene, depths[gi], F, log)
        except Exception as ex:
            import traceback
            log(f'bridges: structure {gi} failed: {type(ex).__name__}: {ex}\n{traceback.format_exc()}')
            rec = dict(failed=f'{type(ex).__name__}: {ex}')
        summary.append(rec)
        for w in g['ways']:
            way_profiles[w.id] = (w.st_pts[:, :2], w.st_s, w.st_z, w.kind, rec.get('gid'))
    ramps = approach_ramps(ways, groups, summary, env, img, out, scene, log)
    return dict(structures=summary, ways=way_profiles, conflicts=viol, ramps=ramps, crossings=S.crossings,
                measured=dict({k: v for k, v in S.measured.items() if k != 'ways'}, ways_measured=sum(1 for v in S.measured['ways'].values() if v['measured']),
                              ways=len(ways)))


def road_clearance(tags):
    """Clearance (m) a deck keeps over a road beneath it: its mapped maxheight (+0.3 m, physical value preferred) else
    5.1 m (US / EU design practice)."""
    for k in ('maxheight:physical', 'maxheight'):
        v = num((tags or {}).get(k))
        if v and 2. < v < 8.:
            return v + .3
    return 5.1


def approach_ramps(ways, groups, summary, env, img, out, scene, log):
    """Where a deck end sits above the draped approach road (DTMs remove approach embankments; clearance over roads /
    railways lifts the deck), the approach road is carried up on an embankment (or between retaining walls where buildings
    are close) at the carried way's grade: earth / wall sweep, carriageway top (ContactRoad, lane path remap) and the
    draped road triangles of that stretch hidden (recorded in out.ramp_hide for the road hide pass)."""
    from shapely.geometry import LineString, Point
    roads = [(k, r, np.asarray(r['points'], float)[:, :2]) for k, r in enumerate(scene.get('roads') or []) if len(r.get('points') or []) >= 2 and
             (r.get('tags') or {}).get('bridge') in (None, 'no') and (r.get('tags') or {}).get('tunnel') in (None, 'no')]
    out.ramp_hide = getattr(out, 'ramp_hide', [])
    m = env.m; recs = []
    earth = ROLE_RGB['earth']
    for w in ways:
        if w.kind not in ('road', 'foot') or not hasattr(w, 'st_z'):
            continue
        rec_g = summary[w.group] if w.group < len(summary) else {}
        gid = rec_g.get('gid')
        if not gid:
            continue
        for end in (0, -1):
            p = w.st_pts[end, :2]; zd = float(w.st_z[end])
            zr = float(env.road_z(p[None])[0])
            dz = zd - zr
            if dz < .5:
                continue
            best = None
            for k, r, pts in roads:
                for e_ in (0, -1):
                    d = float(np.linalg.norm(pts[e_] - p))
                    if d < 2.0 and (best is None or d < best[0]):
                        best = (d, k, r, pts if e_ == 0 else pts[::-1])
            if best is None:
                # the deck ends mid-way along a scene road (road graph split differently from the OSM bridge way): the part
                # of that road leaving the deck end in the deck's direction is the approach (else the ramp is a stub)
                out_dir = w.st_pts[0, :2] - w.st_pts[min(2, len(w.st_pts) - 1), :2] if end == 0 else w.st_pts[-1, :2] - w.st_pts[max(-3, -len(w.st_pts)), :2]
                out_dir = out_dir / max(np.linalg.norm(out_dir), 1e-9)
                P0 = Point(p)
                for k, r, pts in roads:
                    ln_ = LineString(pts)
                    d = ln_.distance(P0)
                    if d > 3. or (best is not None and d >= best[0]):
                        continue
                    u = ln_.project(P0)
                    for sgn in (1, -1):
                        u2 = u + sgn * 4.
                        if not (0 <= u2 <= ln_.length):
                            continue
                        q = np.asarray(ln_.interpolate(u2).coords[0]) - np.asarray(ln_.interpolate(u).coords[0])
                        if float(q @ out_dir) / max(np.linalg.norm(q), 1e-9) > .7:
                            import shapely.ops as _ops
                            sub = _ops.substring(ln_, u, ln_.length) if sgn == 1 else _ops.substring(ln_, u, 0.)
                            if sub.length >= 5.:
                                best = (d, k, r, np.asarray(sub.coords)[:, :2])
            if best is None:
                continue
            _, k, r, pts = best
            # vertical curve: smooth-step profile (no grade break at the deck end or the toe), length so that its steepest
            # point equals the carried way's grade (1.5 x dz / grade)
            Lr = min(1.5 * dz / w.grade, 400.)
            line = LineString(pts)
            if line.length < 5:
                continue
            Lr = min(Lr, line.length)
            # the ramp surface runs 1 m past the hidden road section so wheel support has no seam at the toe
            Lx = min(Lr + 1., line.length)
            ts = np.append(np.linspace(0, Lr, max(3, int(Lr / 2.5) + 1)), [Lx] if Lx > Lr + .1 else [])
            P = np.array([line.interpolate(t).coords[0] for t in ts])
            zg = env.road_z(P)
            f = ts / max(Lr, 1e-6)
            fc = np.clip(f, 0, 1)
            zz = zd + (zg - zd) * fc * fc * (3 - 2 * fc)
            zz = np.maximum(zz, zg)
            tg = unit(np.gradient(P, axis=0)); nr = np.column_stack([-tg[:, 1], tg[:, 0]]); n3 = np.column_stack([nr, np.zeros(len(nr))])
            hw = (r.get('width_m') or w.width) / 2
            P3 = np.column_stack([P, zz])
            # retaining walls when buildings stand within the embankment footprint, else 1:1.5 earth slopes
            foot = 1.5 * float(np.max(zz - zg)) + hw + 1.
            near_b = m.bld_tree is not None and len(m.bld_tree.query(LineString(P).buffer(foot)))
            hgt = zz - zg
            from infra_bridges_v1 import sweep_var as _sv
            if near_b:
                _sv(out.layer('concrete', 'bridge', gid), P3, n3, [lambda k_: (-hw - .6, .9), lambda k_: (-hw - .3, .9), lambda k_: (-hw - .3, -hgt[k_] - .5)], ROLE_RGB['concrete'])
                _sv(out.layer('concrete', 'bridge', gid), P3, n3, [lambda k_: (hw + .3, -hgt[k_] - .5), lambda k_: (hw + .3, .9), lambda k_: (hw + .6, .9)], ROLE_RGB['concrete'])
            else:
                _sv(out.layer('earth', 'bridge', gid), P3, n3, [lambda k_: (-hw - .8 - 1.5 * hgt[k_] - .5, -hgt[k_] - .5), lambda k_: (-hw - .8, -.05)], earth)
                _sv(out.layer('earth', 'bridge', gid), P3, n3, [lambda k_: (hw + .8, -.05), lambda k_: (hw + .8 + 1.5 * hgt[k_] + .5, -hgt[k_] - .5)], earth)
            if w.kind == 'road':
                ribbon(out.layer('asphalt', 'road', gid, contact=True), P3 + n3 * hw + [0, 0, .005], P3 - n3 * hw + [0, 0, .005], ROLE_RGB['asphalt'])
                out.decks.append((gid, hw + .6, P3))
            else:
                sidewalk_strip(out, gid, P3, n3, 2 * hw, ROLE_RGB['concrete'])
            # shoulders between the carriageway and the slope / wall
            sweep(out.layer('earth' if not near_b else 'concrete', 'bridge', gid), P3, nr, [(-hw - .8, -.05), (-hw, 0.)], earth)
            sweep(out.layer('earth' if not near_b else 'concrete', 'bridge', gid), P3, nr, [(hw, 0.), (hw + .8, -.05)], earth)
            out.ramp_hide.append(dict(road_index=k, line=line, length=Lr, at_start=True))
            recs.append(dict(way=w.id, road=r.get('id'), lift_m=round(dz, 2), length_m=round(Lr, 1), walls=bool(near_b)))
    if recs:
        log(f'bridges: {len(recs)} approach ramps (max lift {max(r["lift_m"] for r in recs):.1f} m)')
    return recs


def supports_from_osm(F, g, ax_pts, ax_s, lo, hi, env):
    """Mapped supports near the deck: bridge:support nodes / areas and tower parts (man_made=tower tower:type=bridge)."""
    from shapely.geometry import LineString, Point, Polygon
    deck = LineString(ax_pts[:, :2]).buffer(max(np.max(hi), -np.min(lo)) + 12.)
    if g['outline'] is not None:
        deck = deck.union(g['outline'].buffer(10.))
    res = []
    for w in F.ways:
        t = w['tags']
        is_sup = t.get('bridge:support') or (t.get('man_made') == 'tower' and t.get('tower:type') == 'bridge')
        if not is_sup or not w['closed']:
            continue
        try:
            p = Polygon(w['pts']).buffer(0)
        except Exception:
            continue
        if p.is_empty or not deck.intersects(p):
            continue
        c = p.centroid
        st, off = project_to_axis(ax_pts, ax_s, [np.array([c.x, c.y])])[0]
        res.append(dict(kind=t.get('bridge:support') or 'pylon', tower=t.get('man_made') == 'tower', poly=p, station=float(st), offset=float(off),
                        height=num(t.get('height')), min_height=num(t.get('min_height'), 0.), tags=t, id=w['id'],
                        building=bool(t.get('building') or t.get('building:part'))))
    for n in F.nodes.values():
        t = n['tags']
        if not t.get('bridge:support'):
            continue
        if not deck.contains(Point(n['xy'])):
            continue
        st, off = project_to_axis(ax_pts, ax_s, [n['xy']])[0]
        res.append(dict(kind=t['bridge:support'], tower=False, poly=None, station=float(st), offset=float(off), height=num(t.get('height')),
                        min_height=0., tags=t, id=n['id'], building=False))
    return res


def cluster_stations(items, tol=30.):
    items = sorted(items, key=lambda r: r['station']); out = []
    for r in items:
        if out and abs(r['station'] - out[-1][-1]['station']) < tol:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def place_piers(L, span, fixed, forbidden, min_gap=8., max_span=None):
    """Pier stations in (0, L): fixed ones kept, others at ~span spacing (no span longer than max_span when given),
    moved out of forbidden intervals."""
    fixed = sorted(fixed)
    pts = [0.] + fixed + [L]
    piers = list(fixed)
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(round((b - a) / span)))
        if max_span:
            n = max(n, int(math.ceil((b - a) / max_span - 1e-6)))
        for k in range(1, n):
            s = a + (b - a) * k / n
            for fa, fb in forbidden:
                if fa - min_gap < s < fb + min_gap:
                    s = fa - min_gap if s - (fa - min_gap) < (fb + min_gap) - s else fb + min_gap
            if min_gap < s < L - min_gap and all(abs(s - p) > min_gap for p in piers):
                piers.append(s)
    return sorted(piers)


def build_structure(gi, g, env, img, out, scene, d, F, log):
    import shapely
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import unary_union
    t = g['type']; kind = g['kind']; tags = g['tags']
    ax = deck_axis(g)
    ax_pts = np.column_stack([ax.st_pts[:, :2], ax.st_z]); ax_s = ax.st_s.copy(); Lg = float(ax_s[-1])
    # finer axis for geometry (2.5 m)
    fs = np.linspace(0, Lg, max(3, int(math.ceil(Lg / 2.5)) + 1))
    A = at_s(ax_pts, ax_s, fs)
    tg = unit(np.gradient(A[:, :2], axis=0)); nrm = lateral_of(tg); n3 = np.column_stack([nrm, np.zeros(len(nrm))])
    lo, hi = edge_extents(g, A, fs)
    width = float(np.median(hi - lo))
    ground = env.ground(A[:, :2]); wl = env.water(A[:, :2]); base = np.where(np.isfinite(wl), np.minimum(ground, wl), ground)
    clear_h = A[:, 2] - np.where(np.isfinite(wl), wl, ground)
    height = float(np.nanmax(clear_h)) if len(clear_h) else 0.
    name = tags.get('bridge:name') or tags.get('name')
    start = num(str(tags.get('start_date', ''))[:4]) if tags.get('start_date') else None
    deck_poly = unary_union([LineString(w.st_pts[:, :2]).buffer(w.hw_total + .3, cap_style='flat') for w in g['ways']])
    mapped = supports_from_osm(F, g, A, fs, lo, hi, env)
    col = colour_of(g, env, img, deck_poly, height, log, support_tags=mapped)
    steel_type = t in ('suspension', 'truss', 'cantilever', 'arch') and not (t == 'arch' and kind == 'foot' and start and start < 1900)
    material = str(tags.get('bridge:material') or tags.get('material') or ('steel' if steel_type else 'concrete')).lower()
    paint = col['paint'] or (ROLE_RGB['weathering'] if (kind == 'rail' and t in ('truss', 'cantilever')) else (.32, .33, .34))
    concrete = col['grey'] or ROLE_RGB['concrete']
    deck_role_rgb = concrete
    gid = out.structure('bridge', 'bridge', name=name, type=t, carried=kind, length_m=round(Lg, 1), width_m=round(width, 1),
                        max_clearance_m=round(height, 1), source=g['source'], type_reason=g['why']['reason'], colour=col, material=material,
                        start_year=start, ways=[w.id for w in g['ways']])
    elevated = bool(np.nanmax(A[:, 2] - env.road_z(A[:, :2])) > .4)
    rec = dict(gid=gid, name=name, type=t, kind=kind, length_m=round(Lg, 1), width_m=round(width, 1), max_clearance_m=round(height, 1),
               elevated=elevated, colour_source=col['source'], paint=paint, why=g['why'],
               deck=dict(max_top_z_m=round(float(np.max(A[:, 2])), 2), measured_share=round(float(np.mean(getattr(ax, 'st_measured', np.zeros(1)))), 3),
                         ways_measured_share=round(float(np.mean(np.concatenate([getattr(w, 'st_measured', np.zeros(len(w.st_s))) for w in g['ways']]))), 3)))
    # ---------------- deck body
    slab = .30 if t in ('suspension', 'truss', 'cantilever', 'arch', 'beam', 'girder', 'trestle', 'boardwalk') else d
    if t == 'boardwalk':
        slab = .12
    top_off = -.06
    body = out.layer('concrete' if t not in ('boardwalk', 'trestle') else 'timber', 'bridge', gid)
    prof_l = hi; prof_r = lo
    # per-station profile (CW in lateral/up): (right, top) -> (left, top) -> (left, bottom) -> (right, bottom)
    if t in ('cable-stayed', 'box_girder', 'girder') and slab > 1.:
        inset = min(.25 * slab, .2 * width)
        prof = [(lambda k: (prof_r[k], top_off)), (lambda k: (prof_l[k], top_off)), (lambda k: (prof_l[k] - inset * .3, top_off - .4)),
                (lambda k: (prof_l[k] - inset, top_off - slab)), (lambda k: (prof_r[k] + inset, top_off - slab)), (lambda k: (prof_r[k] + inset * .3, top_off - .4))]
    else:
        prof = [(lambda k: (prof_r[k], top_off)), (lambda k: (prof_l[k], top_off)), (lambda k: (prof_l[k], top_off - slab)),
                (lambda k: (prof_r[k], top_off - slab))]
    deck_rgb = (*deck_role_rgb,) if t not in ('boardwalk', 'trestle') else ROLE_RGB['timber']
    parallel = ways_parallel(g, A, fs)
    if parallel:
        sweep_var(body, A, n3, prof, deck_rgb, closed=True)
    else:                                   # branching / crossing ways inside one outline: a deck body per way
        for w in g['ways']:
            wp = np.column_stack([w.st_pts[:, :2], w.st_z]); wl3 = np.column_stack([lateral_of(unit(np.gradient(wp[:, :2], axis=0))), np.zeros(len(wp))])
            hw = w.hw_total + .35; k_ = len(wp)
            sweep_var(body, wp, wl3, [lambda k: (-hw, top_off), lambda k: (hw, top_off), lambda k: (hw, top_off - slab), lambda k: (-hw, top_off - slab)],
                      deck_rgb, closed=True)
    # ---------------- carried ways: tops, paint, walkways, edges
    centre_yellow = (scene.get('road_paint_v1') or {}).get('centre_colour', 'yellow' if _americas(scene) else 'white') == 'yellow'
    for w in g['ways']:
        wp = np.column_stack([w.st_pts[:, :2], w.st_z])
        wtg = unit(np.gradient(wp[:, :2], axis=0)); wn = lateral_of(wtg); wn3 = np.column_stack([wn, np.zeros(len(wn))])
        if w.kind == 'road':
            hw = w.width / 2
            ribbon(out.layer('asphalt', 'road', gid, contact=True), wp + wn3 * hw + [0, 0, .005], wp - wn3 * hw + [0, 0, .005], ROLE_RGB['asphalt'])
            paint_lanes(out, gid, w, wp, wn3, centre_yellow)
            for side, sgn in (('left', 1), ('right', -1)):
                if side in w.sides:
                    sidewalk_strip(out, gid, wp + wn3 * sgn * (hw + .95), wn3, 1.9, concrete)
            if elevated:
                out.decks.append((gid, hw + .6, wp))
        elif w.kind == 'foot':
            sidewalk_strip(out, gid, wp, wn3, w.width, concrete if t not in ('boardwalk', 'trestle') else ROLE_RGB['timber'],
                           role='sidewalk' if t not in ('boardwalk', 'trestle') else 'timber')
        elif w.kind == 'water':
            sweep(out.layer('concrete', 'bridge', gid), wp, wn, [(-w.width / 2, 1.5), (-w.width / 2, 0), (w.width / 2, 0), (w.width / 2, 1.5)], concrete)
    if parallel:
        edges_and_barriers(out, gid, g, A, n3, lo, hi, kind, t, paint, concrete, elevated)
    else:
        for w in g['ways']:
            wp = np.column_stack([w.st_pts[:, :2], w.st_z]); wl3 = np.column_stack([lateral_of(unit(np.gradient(wp[:, :2], axis=0))), np.zeros(len(wp))])
            hw = w.hw_total + .35; ones = np.ones(len(wp))
            edges_and_barriers(out, gid, dict(g, ways=[w]), wp, wl3, -hw * ones, hw * ones, w.kind, t, paint, concrete, elevated)
    if kind == 'road' and (tags.get('lit') == 'yes' or Lg > 120 and any(w.tags.get('highway', '').startswith(('motorway', 'trunk', 'primary', 'secondary')) for w in g['ways'])):
        lamps(out, gid, A, n3, lo, hi, fs, paint if t in ('suspension', 'cable-stayed') else ROLE_RGB['galv'])
    # ---------------- supports + superstructure
    for m_ in mapped:
        if m_['building']:
            out.skip_buildings.add(f"osm_way_{m_['id']}")
    rec['mapped_supports'] = len(mapped)
    ctx = dict(A=A, fs=fs, n3=n3, lo=lo, hi=hi, L=Lg, d=d, slab=slab, top=top_off, paint=paint, concrete=concrete, env=env, gid=gid,
               kind=kind, width=width, material=material, start=start, base=base, wl=wl, ground=ground, height=height, t=t)
    towers_m = [c for c in cluster_stations([m_ for m_ in mapped if m_['tower'] or m_['kind'] in ('pylon', 'tower')], 60.)]
    piers_m = [c for c in cluster_stations([m_ for m_ in mapped if not m_['tower'] and m_['kind'] in ('pier', 'yes', 'bent', 'column', 'pile', 'caisson')], 15.)]
    anchors_m = [c for c in cluster_stations([m_ for m_ in mapped if m_['kind'] in ('anchorage', 'abutment')], 40.)]
    # mapped support prisms (tower parts with their own heights, piers, anchorages, abutments)
    for m_ in mapped:
        if m_['poly'] is not None:
            mapped_prism(out, gid, m_, ctx)
    forbidden = under_corridors(g, A, fs, lo, hi, env, scene, F)
    rec['forbidden_pier_zones'] = [[round(a, 1), round(b, 1)] for a, b in forbidden]
    if t == 'suspension':
        rec.update(suspension(out, ctx, towers_m, anchors_m, forbidden, g))
    elif t == 'cable-stayed':
        rec.update(cable_stayed(out, ctx, towers_m, forbidden, g))
    elif t == 'arch':
        rec.update(arch(out, ctx, piers_m, forbidden, g))
    elif t in ('truss', 'cantilever'):
        rec.update(truss(out, ctx, piers_m, forbidden, g))
    elif t in ('boardwalk', 'trestle'):
        rec.update(trestle(out, ctx))
    else:
        rec.update(girder_bridge(out, ctx, piers_m, forbidden, g))
    abutments(out, ctx, g)
    return rec


def ways_parallel(g, A, fs, cos_min=.94):
    """True when every carried way runs along the group axis (side-by-side carriageways / walkways of one deck)."""
    if len(g['ways']) == 1:
        return True
    tgA = unit(np.gradient(A[:, :2], axis=0))
    for w in g['ways']:
        pr = project_to_axis(A, fs, w.st_pts[::max(1, len(w.st_pts) // 12)])
        if pr[:, 0].min() < -8 or pr[:, 0].max() > fs[-1] + 8:
            return False
        tw = unit(np.gradient(w.st_pts[:, :2], axis=0))[::max(1, len(w.st_pts) // 12)]
        k = np.clip(np.searchsorted(fs, pr[:, 0]), 0, len(fs) - 1)
        if np.mean(np.abs(np.einsum('ij,ij->i', tw, tgA[k]))) < cos_min:
            return False
    return True


def _americas(scene):
    lon = scene['origin']['longitude']
    return -170 < lon < -30


def sweep_var(layer, path, lat3, prof, colour, closed=False):
    """Sweep a per-station profile (list of callables k -> (lateral, up)) along path; CW profile = outward faces."""
    n = len(path); k_all = range(n)
    pts = [np.array([prof[j](k) for k in k_all]) for j in range(len(prof))]
    if closed:
        pts.append(pts[0])
    s = cumlen(path)
    for j in range(len(pts) - 1):
        a, b = pts[j], pts[j + 1]
        A_ = path + lat3 * a[:, :1] + np.array([0, 0, 1.]) * a[:, 1:2]
        B_ = path + lat3 * b[:, :1] + np.array([0, 0, 1.]) * b[:, 1:2]
        P = np.vstack([A_, B_]); seg = np.linalg.norm(b - a, axis=1)
        UV = np.vstack([np.column_stack([s, np.zeros(n)]), np.column_stack([s, seg])])
        i = np.arange(n - 1)
        T = np.vstack([np.column_stack([i, i + 1, n + i + 1]), np.column_stack([i, n + i + 1, n + i])])
        layer.add(P, T, UV, colour)
    # end caps (flat polygons) at both ends
    for k, flip in ((0, True), (n - 1, False)):
        ring = np.array([path[k] + lat3[k] * pts[j][k, 0] + np.array([0, 0, pts[j][k, 1]]) for j in range(len(prof))])
        if len(ring) < 3:
            continue
        T = np.array([[0, j, j + 1] for j in range(1, len(ring) - 1)])
        if flip:
            T = T[:, ::-1]
        layer.add(ring, T, ring[:, 1:], colour)


def paint_lanes(out, gid, w, wp, wn3, centre_yellow):
    hw = w.width / 2; t = w.tags
    lanes = int(num(t.get('lanes'), 0) or 0)
    oneway = t.get('oneway') in ('yes', '1', 'true') or (t.get('highway', '').startswith('motorway') and t.get('oneway') != 'no')
    if not lanes:
        lanes = 1 if oneway and w.width < 6 else 2
    white = out.layer('paint_white', 'road_marking', gid); yellow = out.layer('paint_yellow', 'road_marking', gid)
    z = np.array([0, 0, .012])
    shoulder = .5 if w.width - lanes * 3.0 < 1.5 else min(1.5, (w.width - lanes * 3.4) / 2)
    edge = hw - max(.3, shoulder)
    for sgn in (1, -1):                                             # edge lines
        c = wp + wn3 * sgn * edge + z
        ribbon(white, c + wn3 * .075, c - wn3 * .075, ROLE_RGB['paint_white'])
    usable = 2 * edge; lw = usable / lanes
    s = cumlen(wp)
    for k in range(1, lanes):
        off = -edge + k * lw
        centre = (not oneway) and abs(off) < lw / 2 + 1e-6 and lanes % 2 == 0 and k == lanes // 2
        c = wp + wn3 * off + z
        if centre:
            lay = yellow if centre_yellow else white; rgb = ROLE_RGB['paint_yellow'] if centre_yellow else ROLE_RGB['paint_white']
            for dd in ((.1, .22) if centre_yellow else (-.075, .075)):
                cc = wp + wn3 * (off + dd) + z
                ribbon(lay, cc + wn3 * .06, cc - wn3 * .06, rgb)
        else:
            dash_ribbon(white, c, wn3, .075, s, 3.0, 9.0)


def dash_ribbon(layer, c, wn3, hw, s, dash, gap):
    period = dash + gap; L = s[-1]
    a = 0.
    while a < L:
        b = min(L, a + dash)
        ts = np.array([a, b])
        p = at_s(c, s, ts); n = at_s(wn3, s, ts)
        ribbon(layer, p + n * hw, p - n * hw, ROLE_RGB['paint_white'])
        a += period


def sidewalk_strip(out, gid, wp, wn3, width, rgb, role='sidewalk', raise_m=.18):
    hw = width / 2
    prof = [(-hw, raise_m), (hw, raise_m), (hw, -.05), (-hw, -.05)]
    sweep(out.layer(role, 'sidewalk' if role == 'sidewalk' else 'bridge', gid), wp, wn3[:, :2], prof, rgb, closed=True)


def edges_and_barriers(out, gid, g, A, n3, lo, hi, kind, t, paint, concrete, elevated):
    """Outer deck edges: pedestrian railings where walkways run along the edge, concrete barriers on vehicle edges; barriers
    between carriageways and adjacent walkways."""
    s = cumlen(A)
    for side, off in (('left', hi), ('right', lo)):
        # is there a walkway along this edge?
        ped = False
        for w in g['ways']:
            if w.kind == 'foot' or (w.kind == 'road' and w.sides):
                ped = True
        if kind == 'rail':
            ped = True
        sgn = 1 if side == 'left' else -1
        edge = A + n3 * (off[:, None] - sgn * .3)
        z = np.array([0, 0, .18 if ped else 0.])
        if ped:
            along_instances(out, 'railing_panel', 'paint' if t in ('suspension', 'truss', 'arch', 'cantilever', 'cable-stayed') else 'galv', gid,
                            edge + z, s, 2.0, paint if t in ('suspension', 'truss', 'arch', 'cantilever', 'cable-stayed') else None)
        else:
            along_instances(out, 'barrier_jersey', 'concrete', gid, edge, s, 4.0, concrete, heading_flip=False)
    # carriageway / walkway separation
    roads = [w for w in g['ways'] if w.kind == 'road']
    foots = [w for w in g['ways'] if w.kind == 'foot']
    if roads and (foots or any(w.sides for w in roads)):
        for w in roads:
            wp = np.column_stack([w.st_pts[:, :2], w.st_z]); wtg = unit(np.gradient(wp[:, :2], axis=0)); wn3 = np.column_stack([lateral_of(wtg), np.zeros(len(wp))])
            ws = cumlen(wp)
            for sgn, side in ((1, 'left'), (-1, 'right')):
                e = wp[:, :2] + wn3[:, :2] * sgn * (w.width / 2 + .45)
                near = side in w.sides
                if not near:
                    for f in foots:
                        from scipy.spatial import cKDTree
                        dd, _ = cKDTree(f.st_pts[:, :2]).query(e)
                        if np.median(dd) < f.width / 2 + 1.5:
                            near = True; break
                if near:
                    along_instances(out, 'barrier_jersey', 'concrete', gid, wp + wn3 * sgn * (w.width / 2 + .45), ws, 4.0, concrete)


def along_instances(out, part, role, gid, pts, s, step, rgb, heading_flip=False, cls='bridge'):
    """Unit-length kit parts (railing 2 m, barrier 4 m) placed end to end along a 3D polyline (chord per piece)."""
    L = s[-1]
    if L < step * .5:
        return
    n = max(1, int(round(L / step)))
    ts = np.linspace(0, L, n + 1)
    P = at_s(pts, s, ts)
    nominal = 2.0 if part == 'railing_panel' else 4.0
    for a, b in zip(P[:-1], P[1:]):
        dv = b - a; ln = float(np.linalg.norm(dv))
        if ln < .2:
            continue
        out.inst(part, role, cls, gid, a, frame_x(dv), (ln / nominal, 1., 1.), rgb)


def lamps(out, gid, A, n3, lo, hi, fs, rgb):
    L = fs[-1]
    for side, off, ph in (('left', hi, 0.), ('right', lo, 25.)):
        sgn = 1 if side == 'left' else -1
        for t_ in np.arange(15. + ph, L - 10., 50.):
            k = int(np.clip(np.searchsorted(fs, t_), 0, len(fs) - 1))
            p = A[k] + n3[k] * (off[k] - sgn * .5) + [0, 0, .18]
            # kit arm points to local +y: local +y must point inward (-sgn * lateral)
            inward = -sgn * n3[k]
            ex = np.cross(inward, [0, 0, 1.])              # ex x ez = -ey ... choose ex so that ey = inward
            R = np.column_stack([ex, inward, [0, 0, 1.]])
            out.inst('lamp_bridge', 'galv', 'street_light', 0, p, R, (1, 1, 1), rgb, emis=0.)      # own label instance per lamp


def under_corridors(g, A, fs, lo, hi, env, scene, F, max_interval=120.):
    """Axis station intervals where piers must not stand: carriageways / railways CROSSING underneath (+2 m).

    Ways running along beneath the deck (a street under a viaduct) are not crossings: real structures put their columns in
    that street's median / verges, so they do not forbid piers (otherwise the whole deck loses its supports). Each overlap
    part is projected separately (one envelope over disjoint parts used to span the whole deck), and an interval longer
    than max_interval (no span could clear it) is dropped. INFRA_PIERS_V0=1 restores the previous behaviour.
    """
    import os
    import shapely
    from shapely.geometry import LineString, Point
    legacy = os.environ.get('INFRA_PIERS_V0') == '1'
    res = []
    ax = LineString(A[:, :2]); deck = ax.buffer(float(np.max(hi - lo)) / 2 + 2); Wd = float(np.median(hi - lo))

    soft = []                                         # minor roads (service lanes, tracks): avoided unless spans grow too long

    def add(ln, buf, into=None):
        res_ = res if into is None else into
        if not ln.intersects(deck):
            return
        q = ln.buffer(buf).intersection(deck)
        if q.is_empty:
            return
        if legacy:
            ss = [ax.project(Point(c)) for c in np.asarray(q.exterior.coords if q.geom_type == 'Polygon' else q.envelope.exterior.coords)]
            res_.append((min(ss), max(ss))); return
        for part in getattr(q, 'geoms', [q]):
            if part.is_empty or part.area < 1.:
                continue
            seg = ln.intersection(part.buffer(.5))
            pts = [np.asarray(x.coords) for x in getattr(seg, 'geoms', [seg]) if x.geom_type == 'LineString' and x.length > .5]
            if pts:                                      # crossing angle of the under-way against the deck axis
                P = max(pts, key=lambda c: len(c))
                d = P[-1, :2] - P[0, :2]
                s0 = ax.project(Point(P[0, :2])); s1 = ax.project(Point(P[-1, :2]))
                k = int(np.clip(np.searchsorted(fs, .5 * (s0 + s1)), 1, len(A) - 1))
                t = A[k, :2] - A[k - 1, :2]
                cosang = abs(float(np.dot(d, t)) / max(np.linalg.norm(d) * np.linalg.norm(t), 1e-9))
                if cosang > .85:                         # runs along beneath the deck: not a crossing
                    continue
            ss = [ax.project(Point(c)) for c in np.asarray(part.exterior.coords if part.geom_type == 'Polygon' else part.envelope.exterior.coords)]
            # a crossing occupies about (deck width) / sin(angle) + its own width along the axis; a longer overlap is a
            # curving street running along beneath (chord at an angle), where columns stand in its verges / median
            sin = math.sqrt(max(1e-6, 1 - cosang ** 2)) if pts else 1.
            along_ok = legacy or max(ss) - min(ss) <= Wd / max(sin, .3) + 2 * buf + 6.
            if max(ss) - min(ss) <= max_interval and along_ok:
                res_.append((min(ss), max(ss)))

    for r in scene.get('roads') or []:
        t = r.get('tags') or {}
        if t.get('bridge') not in (None, 'no') or t.get('tunnel') not in (None, 'no') or len(r.get('points') or []) < 2:
            continue
        ln_r = LineString(np.asarray(r['points'], float)[:, :2])
        if t.get('highway') in MINOR_UNDER and not legacy and ln_r.intersects(deck):
            # service lanes / tracks under a tall deck: its columns (single / hammerhead) stand between them, so only
            # decks low enough to need full-width bents keep these as no-pier zones
            c = shapely.get_coordinates(ln_r.intersection(ax))
            if len(c):
                zd = np.interp([ax.project(Point(q)) for q in c], fs, A[:, 2]); zg = env.ground(c)
                if float(np.min(zd - zg)) > MINOR_UNDER_DECK_M:
                    continue
        add(ln_r, r.get('width_m', 6.) / 2 + 2., into=soft if t.get('highway') in MINOR_UNDER else None)
    for w in F.ways:
        t = w['tags']
        if t.get('railway') in RAIL and t.get('bridge') in (None, 'no') and t.get('tunnel') in (None, 'no'):
            add(LineString(w['pts']), 3.5)
    # other decks crossing underneath (stacked interchange ramps): a column must not stand on / through a lower deck
    for ln, w2, g2 in getattr(generate, 'all_ways', []):
        if g2 is g or not ln.intersects(deck) or not hasattr(w2, 'st_z'):
            continue
        inter = ln.intersection(ax)
        for c in shapely.get_coordinates(inter):
            z_here = float(np.interp(ax.project(Point(c)), fs, A[:, 2])); z_o = float(np.interp(ln.project(Point(c)), w2.st_s, w2.st_z))
            if z_here - z_o > 2.:
                add(ln, w2.hw_total + 1.5)
                break
    def merge(iv):
        out = []
        for a, b in sorted(iv):
            if out and a <= out[-1][1] + 2:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        return out
    under_corridors.hard = merge(res)
    return merge(res + soft)


def deck_at(ctx, s):
    A, fs = ctx['A'], ctx['fs']
    k = float(np.clip(s, 0, fs[-1]))
    p = at_s(A, fs, [k])[0]; n = at_s(ctx['n3'], fs, [k])[0]; n = n / max(np.linalg.norm(n), 1e-9)
    lo = float(np.interp(k, fs, ctx['lo'])); hi = float(np.interp(k, fs, ctx['hi']))
    return p, n, lo, hi


def bed_under(ctx, xy):
    env = ctx['env']
    xy = np.asarray(xy, float).reshape(-1, 2)
    return float(np.nanmin(env.ground(xy)))


def water_at(ctx, xy):
    w = ctx['env'].water(np.asarray(xy, float).reshape(-1, 2))
    return float(np.nanmax(w)) if np.isfinite(w).any() else None


def footing(out, ctx, centre_xy, size_along, size_across, heading, top_hint=None):
    """Pile cap / caisson where a support stands in water: from the bed to water + 2 m."""
    wl = water_at(ctx, centre_xy)
    if wl is None:
        return
    bed = bed_under(ctx, [centre_xy])
    z0 = min(bed, wl - 2.) - 1.; z1 = wl + 2.
    out.inst('box', 'concrete', 'bridge', ctx['gid'], (centre_xy[0], centre_xy[1], (z0 + z1) / 2), yaw_frame(heading),
             (size_along, size_across, z1 - z0), ctx['concrete'])


def pier(out, ctx, s, kind='auto'):
    """Pier / bent under the deck at axis station s."""
    p, n, lo, hi = deck_at(ctx, s)
    W = hi - lo; mid = (lo + hi) / 2
    under = p[2] + ctx['top'] - ctx['slab'] - (ctx['d'] - ctx['slab'] if ctx['t'] in ('girder', 'beam') else 0.)
    heading = math.atan2(n[1], n[0]) - math.pi / 2           # local x along the deck
    c = p[:2] + n[:2] * mid
    across = np.array([n[0], n[1]])
    xs = [c + across * o for o in np.linspace(-W / 2 + 1, W / 2 - 1, 5)]
    bed = bed_under(ctx, xs)
    H = under - bed
    if H < .3:
        return None
    gid = ctx['gid']
    wl = water_at(ctx, [c])
    tall = H > 40 or ctx['kind'] == 'rail'
    if tall:
        along = float(np.clip(1.5 + H / 30, 2., 6.)); acr = max(2.5, .55 * W)
        if W >= 14.:                                    # wide decks: twin shafts under the cap, not one solid wall
            sw = float(np.clip(.2 * W, 2.5, 6.))
            for o in (-W / 4, W / 4):
                q = c + across * o; b = bed_under(ctx, [q])
                out.inst('box', 'concrete', 'bridge', gid, (q[0], q[1], b - 1 + (under - b + 1) / 2), yaw_frame(heading), (along, sw, under - b + 1), ctx['concrete'])
        else:
            out.inst('box', 'concrete', 'bridge', gid, (c[0], c[1], bed - 1 + (H + 1) / 2), yaw_frame(heading), (along, acr, H + 1), ctx['concrete'])
        out.inst('box', 'concrete', 'bridge', gid, (c[0], c[1], under - .6), yaw_frame(heading), (along + .6, W - .4, 1.2), ctx['concrete'])
    else:
        ncol = 1 if W < 11 else max(2, int(round(W / 7.5)))
        dcol = float(np.clip(.9 + H / 30, 1.0, 2.6))
        offs = [0.] if ncol == 1 else list(np.linspace(-W / 2 + 2.2, W / 2 - 2.2, ncol))
        for o in offs:
            q = c + across * o
            b = bed_under(ctx, [q])
            out.inst('cyl_z', 'concrete', 'bridge', gid, (q[0], q[1], b - 1.), yaw_frame(heading), (dcol, dcol, under - b + 1. - 1.2), ctx['concrete'])
        cap_w = W - .6 if ncol > 1 else min(W - .6, max(3., W * .75))
        out.inst('box', 'concrete', 'bridge', gid, (c[0], c[1], under - .6), yaw_frame(heading), (max(1.6, dcol + .4), cap_w, 1.2), ctx['concrete'])
    if wl is not None:
        footing(out, ctx, c, 6. if not tall else 8., W * .8 + 2, heading)
    return dict(station=round(s, 1), height_m=round(H, 1))


def girders(out, ctx, spans):
    """Steel / concrete I-girders under the slab between supports (beam / girder types)."""
    if ctx['t'] not in ('beam', 'girder'):
        return
    A, fs, n3 = ctx['A'], ctx['fs'], ctx['n3']
    W = float(np.median(ctx['hi'] - ctx['lo'])); ng = max(2, int(round(W / 3.)))
    depth = ctx['d'] - ctx['slab']
    if depth < .3:
        return
    role = 'concrete' if ctx['material'] in ('concrete', 'reinforced_concrete', 'prestressed_concrete') or ctx['t'] == 'beam' else 'paint'
    rgb = ctx['concrete'] if role == 'concrete' else ctx['paint']
    for a, b in spans:
        ts = np.linspace(a, b, max(2, int(math.ceil((b - a) / 15.)) + 1))
        for j in range(ng):
            frac = (j + .5) / ng
            pts = []
            for t_ in ts:
                p, n, lo, hi = deck_at(ctx, t_)
                off = lo + (hi - lo) * frac
                pts.append(p + n * off + [0, 0, ctx['top'] - ctx['slab'] - depth / 2])
            out.polyline_members('beam', role, 'bridge', ctx['gid'], np.asarray(pts), .45, depth, rgb=rgb)


def fill_long_spans(st, L, span, max_span, hard, min_gap=8.):
    """Spans still longer than max_span (dense minor-road zones underneath, e.g. a terminal yard) get piers that avoid only
    the hard zones (major roads, rails, lower decks, the navigation channel)."""
    edges = [0.] + sorted(st) + [L]; out = list(st)
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a <= max_span:
            continue
        n = int(math.ceil((b - a) / span))
        for k in range(1, n):
            s_ = a + (b - a) * k / n
            for fa, fb in hard:
                if fa - min_gap < s_ < fb + min_gap:
                    s_ = fa - min_gap if s_ - (fa - min_gap) < (fb + min_gap) - s_ else fb + min_gap
            if a + min_gap < s_ < b - min_gap and all(abs(s_ - p) > min_gap for p in out):
                out.append(s_)
    return sorted(out)


def channel_zones(ctx, min_w=40.):
    """Central 70 % of each water interval >= min_w along the axis: the navigation channel stays free of piers."""
    fs, wet = ctx['fs'], np.isfinite(ctx['wl']); out = []; i = 0
    while i < len(wet):
        if wet[i]:
            j = i
            while j + 1 < len(wet) and wet[j + 1]:
                j += 1
            a, b = float(fs[i]), float(fs[j])
            if b - a >= min_w:
                out.append((a + .15 * (b - a), b - .15 * (b - a)))
            i = j + 1
        else:
            i += 1
    return out


def girder_bridge(out, ctx, piers_m, forbidden, g):
    L = ctx['L']; t = ctx['t']
    span = {'beam': 32., 'girder': 55., 'box_girder': 85.}.get(t, 35.)
    fixed = [float(np.mean([m['station'] for m in c])) for c in piers_m]
    # no span longer than 2 x the type span outside the navigation channel (long viaducts keep their columns)
    st = place_piers(L, span, fixed, sorted(forbidden + channel_zones(ctx)), max_span=2. * span)
    st = fill_long_spans(st, L, span, 2. * span, sorted(getattr(under_corridors, 'hard', forbidden) + channel_zones(ctx)))
    res = [pier(out, ctx, s) for s in st]
    edges = [0.] + st + [L]
    girders(out, ctx, list(zip(edges[:-1], edges[1:])))
    return dict(piers=[r for r in res if r], spans=[round(b - a, 1) for a, b in zip(edges[:-1], edges[1:])])


def truss_panel_members(out, ctx, a, b, h_fn, through=True, role='paint'):
    """Two plane trusses (Warren with verticals) between stations a..b at both deck edges; h_fn(s) = truss height."""
    gid = ctx['gid']; rgb = ctx['paint'] if role == 'paint' else ctx['concrete']
    hmax = max(h_fn(a), h_fn((a + b) / 2), h_fn(b))
    panel = float(np.clip(hmax * .9, 5., 15.))
    n = max(2, int(round((b - a) / panel)))
    ts = np.linspace(a, b, n + 1)
    chord = float(np.clip(hmax / 18., .45, 1.4))
    for side in (1, -1):
        bot = []; top = []
        for t_ in ts:
            p, nn, lo, hi = deck_at(ctx, t_)
            off = (hi + .6) if side == 1 else (lo - .6)
            base = p + nn * off + [0, 0, ctx['top'] - .5]
            h = h_fn(t_)
            bot.append(base); top.append(base + [0, 0, h if through else -h])
        bot = np.asarray(bot); top = np.asarray(top)
        out.polyline_members('beam', role, 'bridge', gid, bot, chord, chord, rgb=rgb)
        out.polyline_members('beam', role, 'bridge', gid, top[1:-1] if through else top, chord, chord, rgb=rgb)
        if through:                                      # inclined end posts
            out.member('beam', role, 'bridge', gid, bot[0], top[1], chord, chord, rgb=rgb)
            out.member('beam', role, 'bridge', gid, bot[-1], top[-2], chord, chord, rgb=rgb)
        for k in range(1, n):
            out.member('beam', role, 'bridge', gid, bot[k], top[k], chord * .6, chord * .6, rgb=rgb)
        for k in range(1, n - 1) if through else range(n):
            # diagonals sloping toward mid-span (Pratt-like)
            if ts[k] < (a + b) / 2:
                out.member('beam', role, 'bridge', gid, top[k], bot[k + 1], chord * .55, chord * .55, rgb=rgb)
            else:
                out.member('beam', role, 'bridge', gid, bot[k], top[k + 1], chord * .55, chord * .55, rgb=rgb)
    # floor beams + top lateral bracing
    for k, t_ in enumerate(ts):
        p, nn, lo, hi = deck_at(ctx, t_)
        l = p + nn * (hi + .6) + [0, 0, ctx['top'] - .5]; r = p + nn * (lo - .6) + [0, 0, ctx['top'] - .5]
        out.member('beam', role, 'bridge', gid, l - [0, 0, .6], r - [0, 0, .6], chord * .8, 1.0, rgb=rgb)
        h = h_fn(t_)
        if through and h > 7. and 0 < k < n:
            out.member('beam', role, 'bridge', gid, l + [0, 0, h], r + [0, 0, h], chord * .5, chord * .5, rgb=rgb)
            if k + 1 < n:
                p2, n2, lo2, hi2 = deck_at(ctx, ts[k + 1])
                r2 = p2 + n2 * (lo2 - .6) + [0, 0, ctx['top'] - .5 + h_fn(ts[k + 1])]
                out.member('beam', role, 'bridge', gid, l + [0, 0, h], r2, chord * .35, chord * .35, rgb=rgb)
    return n


def truss(out, ctx, piers_m, forbidden, g):
    L = ctx['L']; t = ctx['t']
    fixed = [float(np.mean([m['station'] for m in c])) for c in piers_m]
    wi = ctx.get('water_main')
    span = 90. if t == 'truss' else 140.
    st = place_piers(L, span, fixed, sorted(forbidden + channel_zones(ctx)), min_gap=10., max_span=1.15 * span)
    edges = [0.] + st + [L]
    res = [pier(out, ctx, s) for s in st]
    if t == 'cantilever' and len(edges) >= 3:
        # main piers = the two supports around the longest span
        k = int(np.argmax(np.diff(edges))); Sm = edges[k + 1] - edges[k]
        mains = [edges[k], edges[k + 1]]
        hmax, hmin = float(np.clip(Sm / 6, 12, 90)), float(np.clip(Sm / 16, 6, 30))

        def h_fn(s_):
            dmin = min(abs(s_ - m) for m in mains)
            return hmin + (hmax - hmin) * max(0., 1 - dmin / (.5 * Sm)) ** 1.3
        truss_panel_members(out, ctx, 0., L, h_fn)
    else:
        for a, b in zip(edges[:-1], edges[1:]):
            sp = b - a; h0 = float(np.clip(sp / 7., 6.5, 25.)); camel = sp > 80

            def h_fn(s_, a=a, b=b, h0=h0, camel=camel):
                if not camel:
                    return h0
                u = (s_ - a) / max(b - a, 1e-6)
                return h0 * (.75 + .25 * 4 * u * (1 - u))
            if sp >= 25:
                truss_panel_members(out, ctx, a + .5, b - .5, h_fn)
            else:
                girders(out, dict(ctx, t='girder', d=max(ctx['d'], 1.6)), [(a, b)])
    return dict(piers=[r for r in res if r], spans=[round(b - a, 1) for a, b in zip(edges[:-1], edges[1:])])


def arch(out, ctx, piers_m, forbidden, g):
    """Main arch over the widest water / valley interval; beam approach spans."""
    A, fs, L = ctx['A'], ctx['fs'], ctx['L']
    env = ctx['env']
    wl = ctx['wl']; gr = ctx['ground']
    low = np.isfinite(wl) | (A[:, 2] - gr > 12.)
    best = (0., 0.); i = 0
    while i < len(low):
        if low[i]:
            j = i
            while j + 1 < len(low) and low[j + 1]:
                j += 1
            if fs[j] - fs[i] > best[1] - best[0]:
                best = (fs[i], fs[j])
            i = j + 1
        else:
            i += 1
    a, b = best
    if b - a < 20:
        # no water / valley under the deck: the arch spans the widest crossing obstacle (railway / road corridors, merged
        # within 15 m) with girder approach spans; nothing to span -> girder viaduct (tag kept in the record)
        cl = []
        for fa, fb in sorted(forbidden):
            if cl and fa - cl[-1][1] < 15.:
                cl[-1] = (cl[-1][0], max(cl[-1][1], fb))
            else:
                cl.append((fa, fb))
        cl = [(max(0., fa - 6.), min(L, fb + 6.)) for fa, fb in cl]
        wide = max(cl, key=lambda r: r[1] - r[0], default=None)
        if wide is None or wide[1] - wide[0] < 20. or wide[1] - wide[0] > .9 * L and L > 150:
            r = girder_bridge(out, dict(ctx, t='girder'), piers_m, forbidden, g)
            r['arch'] = dict(skipped='tagged arch without a water / valley / crossing span to clear: girder spans')
            return r
        a, b = wide
    a = max(0., a - 3.); b = min(L, b + 3.)
    span = b - a
    pa, na, loa, hia = deck_at(ctx, a); pb, nb_, lob, hib = deck_at(ctx, b)
    za = bed_under(ctx, [pa[:2]]); zb = bed_under(ctx, [pb[:2]])
    deck_under = min(pa[2], pb[2]) + ctx['top'] - ctx['slab']
    spring = max(za, zb) + 1.
    rise_below = deck_under - 2. - spring
    deck_arch = rise_below > span / 8.
    gid = ctx['gid']; role = 'paint' if ctx['material'] == 'steel' or span > 150 else 'concrete'
    rgb = ctx['paint'] if role == 'paint' else ctx['concrete']
    sec = float(np.clip(span / 70., 1.2, 4.))
    ts = np.linspace(a, b, 25)
    ribs = []
    for side in (1, -1):
        pts = []
        for t_ in ts:
            p, n, lo, hi = deck_at(ctx, t_)
            u = (t_ - a) / span
            if deck_arch:
                off = (hi * .55) if side == 1 else (lo * .55)
                z = spring + rise_below * 4 * u * (1 - u)
            else:
                off = (hi + .8) if side == 1 else (lo - .8)
                z = (pa[2] + (pb[2] - pa[2]) * u) + ctx['top'] + float(np.clip(span / 6., 6., 70.)) * 4 * u * (1 - u)
            pts.append(np.array([*(p[:2] + n[:2] * off), z]))
        pts = np.asarray(pts); ribs.append(pts)
        out.polyline_members('beam', role, 'bridge', gid, pts, sec, sec * 1.4, rgb=rgb)
    step = 10. if deck_arch else 8.
    for t_ in np.arange(a + step, b - step / 2, step):
        u = (t_ - a) / span; k = u * (len(ts) - 1); k0 = int(min(k, len(ts) - 2)); f = k - k0
        for rib, side in zip(ribs, (1, -1)):
            rp = rib[k0] * (1 - f) + rib[k0 + 1] * f
            p, n, lo, hi = deck_at(ctx, t_)
            if deck_arch:
                top = np.array([rp[0], rp[1], p[2] + ctx['top'] - ctx['slab']])
                if top[2] - rp[2] > .8:
                    out.member('beam', role, 'bridge', gid, rp, top, sec * .5, sec * .5, rgb=rgb)
            else:
                dk = np.array([rp[0], rp[1], p[2] + ctx['top'] - .3])
                if rp[2] - dk[2] > 1.:
                    out.member('cyl_x', 'cable', 'bridge', gid, dk, rp, .12, rgb=ROLE_RGB['cable'])
    if not deck_arch:                                       # wind bracing between ribs
        for k in range(2, len(ts) - 2, 2):
            if ribs[0][k][2] - A[0, 2] > 7.:
                out.member('beam', role, 'bridge', gid, ribs[0][k], ribs[1][k], sec * .4, sec * .4, rgb=rgb)
    # approach spans: piers outside the arch
    fixed = [float(np.mean([m['station'] for m in c])) for c in piers_m if not (a < np.mean([m['station'] for m in c]) < b)]
    st = [s for s in place_piers(L, 35., fixed + [a, b], forbidden) if not (a + 2 < s < b - 2)]
    res = [pier(out, ctx, s) for s in st if not (abs(s - a) < 2 or abs(s - b) < 2) or deck_arch is False]
    if deck_arch:
        for s_, rib_end in ((a, 0), (b, -1)):
            for rib in ribs:
                q = rib[rib_end]
                out.inst('box', 'concrete', 'bridge', gid, (q[0], q[1], q[2] - 2.), None, (sec * 3, sec * 3, 4.), ctx['concrete'])
    return dict(arch=dict(start=round(a, 1), end=round(b, 1), span_m=round(span, 1), deck_arch=bool(deck_arch)), piers=[r for r in res if r])


def tower_legs(out, ctx, s, z_top, legs_off, role, rgb, struts=True, mapped=False):
    """Two tower legs (tapered) from the bed to z_top at axis station s, lateral offsets legs_off, + portal struts."""
    gid = ctx['gid']
    p, n, lo, hi = deck_at(ctx, s)
    heading = math.atan2(n[1], n[0]) - math.pi / 2
    H_above = z_top - p[2]
    along = float(np.clip(4. + ctx['Sm'] / 250., 4., 11.)); across = .8 * along
    tops = []
    for o in legs_off:
        c = p[:2] + n[:2] * o
        bed = bed_under(ctx, [c])
        z0 = bed - 1.; H = z_top - z0
        segs = 6
        for k in range(segs):
            za = z0 + H * k / segs; zb = z0 + H * (k + 1) / segs
            f = 1 - .35 * (k + .5) / segs
            out.inst('box', role, 'bridge', gid, (c[0], c[1], (za + zb) / 2), yaw_frame(heading), (along * f, across * f, zb - za + .02), rgb)
        tops.append(np.array([c[0], c[1], z_top]))
        footing(out, ctx, c, along * 1.6, across * 1.8, heading)
    if struts and len(tops) == 2:
        levels = [p[2] + ctx['top'] - ctx['d'] - 1.5, z_top - 3.]
        k = 1
        while (z_top - 3.) - (p[2] + 10) > 55 * k:
            levels.append(p[2] + 10 + (z_top - 3. - p[2] - 10) * k / (int((z_top - p[2]) / 55) + 1)); k += 1
        for zl in levels:
            a = tops[0].copy(); b = tops[1].copy(); a[2] = b[2] = zl
            out.member('beam', role, 'bridge', gid, a, b, across * .7, 5.0 if zl > p[2] else 2.5, rgb=rgb)
    return tops


def suspension(out, ctx, towers_m, anchors_m, forbidden, g):
    A, fs, L = ctx['A'], ctx['fs'], ctx['L']; gid = ctx['gid']; env = ctx['env']
    W = float(np.median(ctx['hi'] - ctx['lo']))
    why = g['why']
    # tower stations: mapped (clusters) else inferred around the widest water interval
    ts_m = [float(np.mean([m['station'] for m in c])) for c in towers_m]
    if len(ts_m) >= 2:
        t1, t2 = sorted(ts_m)[0], sorted(ts_m)[-1]; src = 'mapped'
    else:
        ivs = why['water_intervals']
        if ivs:
            a, b, _ = max(ivs, key=lambda r: r[1] - r[0]); c = (a + b) / 2; Wd = b - a
        else:
            c, Wd = L / 2, L * .6
        Sm = float(np.clip(.7 * Wd, .45 * L, .66 * L))
        t1, t2 = max(.12 * L, c - Sm / 2), min(.88 * L, c + Sm / 2); src = 'inferred (0.7 x water width, 0.45-0.66 x length)'
    Sm = t2 - t1; ctx['Sm'] = Sm
    p1, n1, lo1, hi1 = deck_at(ctx, t1); p2, n2, lo2, hi2 = deck_at(ctx, t2); pm, nm, lom, him = deck_at(ctx, (t1 + t2) / 2)
    cable_off = [hi1 + 1.0, lo1 - 1.0]
    # tower top: mapped part heights else sag rule (sag ratio 1:9.5, cable 2.5 m above the deck at mid-span)
    sag = Sm / 9.5
    z_mid_cable = pm[2] + 2.5
    top_mapped = []
    for c in towers_m:
        zs = []
        for m in c:
            if m['height']:
                b = water_at(ctx, [np.array(m['poly'].centroid.coords[0])]) if m['poly'] is not None else None
                b = b if b is not None else bed_under(ctx, [np.array(m['poly'].centroid.coords[0])]) if m['poly'] is not None else p1[2]
                zs.append(b + m['height'])
        if zs:
            top_mapped.append(max(zs))
    if len(top_mapped) >= 2:
        z_top = float(np.mean(top_mapped)); sag = max(Sm / 14., z_top - 1.5 - z_mid_cable)
    else:
        z_top = z_mid_cable + sag + 1.5
    tagged = str(g['tags'].get('bridge:material') or g['tags'].get('material') or '').lower()
    steel = tagged == 'steel' if tagged else ((ctx['start'] < 1966) if ctx['start'] else True)   # modern suspension towers: concrete
    role = 'paint' if steel else 'concrete'; trgb = ctx['paint'] if steel else ctx['concrete']
    mapped_towers = any(m['poly'] is not None for c in towers_m for m in c)
    tops = {}
    for s_, (lo_, hi_) in ((t1, (lo1, hi1)), (t2, (lo2, hi2))):
        if mapped_towers:
            p, n, lo, hi = deck_at(ctx, s_)
            tops[s_] = [np.array([*(p[:2] + n[:2] * (hi + 1.)), z_top]), np.array([*(p[:2] + n[:2] * (lo - 1.)), z_top])]
            footing(out, ctx, p[:2] + n[:2] * (lo + hi) / 2, 25., W + 18., math.atan2(n[1], n[0]) - math.pi / 2)
        else:
            tops[s_] = tower_legs(out, ctx, s_, z_top, [hi_ + 1.0, lo_ - 1.0], role, trgb)
        if z_top - ctx['base'].min() > 100:                                       # aviation obstruction lights
            for q in tops[s_]:
                out.inst('sphere', 'lens', 'bridge', gid, q + [0, 0, 1.0], None, (.6, .6, .6), (1., .05, .02), emis=2.)
    # anchorages: mapped clusters else the group ends (or 20 m beyond when the end is on land)
    an_m = [float(np.mean([m['station'] for m in c])) for c in anchors_m]
    a1 = min([s for s in an_m if s < t1], default=0.); a2 = max([s for s in an_m if s > t2], default=L)
    dc = float(np.clip(.3 + Sm / 2500., .3, 1.0))
    cables = []
    for j in range(2):
        T1 = tops[t1][j] - [0, 0, 1.0]; T2 = tops[t2][j] - [0, 0, 1.0]
        main = catenary(T1, T2, sag, n=max(24, int(Sm / 8)))
        pa, na, loa, hia = deck_at(ctx, a1); pb, nb_, lob, hib = deck_at(ctx, a2)
        offa = (hia + 1.0) if j == 0 else (loa - 1.0); offb = (hib + 1.0) if j == 0 else (lob - 1.0)
        Aa = np.array([*(pa[:2] + na[:2] * offa), max(pa[2] - 2., bed_under(ctx, [pa[:2]]) + 3.)])
        Ab = np.array([*(pb[:2] + nb_[:2] * offb), max(pb[2] - 2., bed_under(ctx, [pb[:2]]) + 3.)])
        Ls1 = t1 - a1; Ls2 = a2 - t2
        side1 = catenary(Aa, T1, sag * (Ls1 / Sm) ** 2, n=max(8, int(Ls1 / 8))) if Ls1 > 5 else np.array([Aa, T1])
        side2 = catenary(T2, Ab, sag * (Ls2 / Sm) ** 2, n=max(8, int(Ls2 / 8))) if Ls2 > 5 else np.array([T2, Ab])
        for seg in (side1, main, side2):
            out.polyline_members('cyl_x', 'paint', 'bridge', gid, seg, dc, rgb=ctx['paint'])
        cables.append((side1, main, side2))
        for q in (Aa, Ab):                                        # anchorage blocks (unless mapped)
            if not anchors_m:
                z0 = bed_under(ctx, [q[:2]]) - 2.
                ab = float(np.clip(Sm * .015, 3., 30.))
                out.inst('box', 'concrete', 'bridge', gid, (q[0], q[1], (z0 + q[2] + ab * .2) / 2), yaw_frame(math.atan2(n1[1], n1[0]) - math.pi / 2),
                         (ab * 1.4, ab, q[2] + ab * .2 - z0), ctx['concrete'])
    # hangers (vertical suspenders) from each cable to the deck edge
    hsp = float(np.clip(Sm / 80., 10., 20.)); nh = 0
    for j, (side1, main, side2) in enumerate(cables):
        for seg in (side1, main, side2):
            sseg = cumlen(seg)
            if sseg[-1] < hsp:
                continue
            for u in np.arange(hsp / 2, sseg[-1], hsp):
                q = at_s(seg, sseg, [u])[0]
                st, off = project_to_axis(A, fs, [q])[0]
                if st <= 1 or st >= L - 1:
                    continue
                p, n, lo, hi = deck_at(ctx, st)
                dz = p[2] + ctx['top']
                if q[2] - dz < 1.2:
                    continue
                out.member('cyl_x', 'paint', 'bridge', gid, np.array([q[0], q[1], dz - .2]), q - [0, 0, dc * .5], .09, rgb=ctx['paint']); nh += 1
    # stiffening truss (pre-1970 / steel) or box (handled by the deck body sweep)
    if steel:
        dt = max(3., Sm / 170.)
        truss_panel_members(out, ctx, max(0., a1 + 1), min(L, a2 - 1), lambda s_: dt, through=False)
    piers = []
    for s_ in place_piers(L, 40., [a1, t1, t2, a2], forbidden):
        if s_ < a1 - 5 or s_ > a2 + 5:
            r = pier(out, ctx, s_)
            if r:
                piers.append(r)
    return dict(towers=dict(stations=[round(t1, 1), round(t2, 1)], source=src, top_z=round(z_top, 1), main_span_m=round(Sm, 1),
                            sag_m=round(sag, 1), sag_ratio=round(sag / Sm, 4), mapped_parts=mapped_towers),
                anchorages=[round(a1, 1), round(a2, 1)], cable_diameter_m=round(dc, 2), hangers=nh, hanger_spacing_m=round(hsp, 1), piers=piers,
                material='steel' if steel else 'concrete')


def cable_stayed(out, ctx, towers_m, forbidden, g):
    A, fs, L = ctx['A'], ctx['fs'], ctx['L']; gid = ctx['gid']
    why = g['why']
    ts_m = sorted(float(np.mean([m['station'] for m in c])) for c in towers_m)
    ivs = why['water_intervals']
    if ts_m:
        pylons = ts_m; src = 'mapped'
    else:
        if ivs:
            a, b, _ = max(ivs, key=lambda r: r[1] - r[0]); c = (a + b) / 2; Wd = b - a
        else:
            c, Wd = L / 2, L * .5
        Sm = float(np.clip(.75 * Wd, .35 * L, .6 * L))
        if Sm < 160 or L < 300:
            pylons = [float(np.clip(c - Sm / 2 if c > L / 2 else c + Sm / 2, .2 * L, .8 * L))]
        else:
            pylons = [max(.15 * L, c - Sm / 2), min(.85 * L, c + Sm / 2)]
        src = 'inferred'
    Sm = (pylons[-1] - pylons[0]) if len(pylons) > 1 else max(pylons[0], L - pylons[0])
    ctx['Sm'] = Sm
    Hp = float(np.clip((.22 if len(pylons) > 1 else .38) * Sm, 25., 230.))
    W = float(np.median(ctx['hi'] - ctx['lo']))
    shape = 'inverted_y' if Sm > 400 else 'h'
    nst = 0
    for s_ in pylons:
        p, n, lo, hi = deck_at(ctx, s_)
        z_top = p[2] + Hp
        heading = math.atan2(n[1], n[0]) - math.pi / 2
        offs = [hi + 1.2, lo - 1.2]
        legs = []
        for o in offs:
            c = p[:2] + n[:2] * o; bed = bed_under(ctx, [c])
            top_c = p[:2] + n[:2] * ((lo + hi) / 2) if shape == 'inverted_y' else c
            z_join = p[2] + .62 * Hp if shape == 'inverted_y' else z_top
            base3 = np.array([c[0], c[1], bed - 1.]); knee = np.array([c[0], c[1], p[2] + ctx['top'] - 4.])
            join = np.array([top_c[0], top_c[1], z_join])
            out.member('beam', 'concrete', 'bridge', gid, base3, knee, 4.5, 6., rgb=ctx['concrete'])
            out.member('beam', 'concrete', 'bridge', gid, knee, join, 3.6, 4.8, rgb=ctx['concrete'])
            legs.append(join)
            footing(out, ctx, c, 14., 14., heading)
        if shape == 'inverted_y':
            mid = p[:2] + n[:2] * ((lo + hi) / 2)
            out.member('beam', 'concrete', 'bridge', gid, np.array([mid[0], mid[1], legs[0][2]]), np.array([mid[0], mid[1], z_top]), 4.2, 5.5, rgb=ctx['concrete'])
            anchor_xy = [mid, mid]
        else:
            out.member('beam', 'concrete', 'bridge', gid, legs[0] - [0, 0, 2], legs[1] - [0, 0, 2], 3., 3., rgb=ctx['concrete'])
            anchor_xy = [legs[0][:2], legs[1][:2]]
        a = np.array([*legs[0][:2], p[2] + ctx['top'] - ctx['d'] - 1.]); b = np.array([*legs[1][:2], p[2] + ctx['top'] - ctx['d'] - 1.])
        out.member('beam', 'concrete', 'bridge', gid, a, b, 3., 2.5, rgb=ctx['concrete'])
        # stays: semi-fan, 12 m deck spacing, both directions
        reach_main = Sm / 2 - 4 if len(pylons) > 1 else Sm - 10
        for direction in (1, -1):
            limit = (L - s_ - 5) if direction == 1 else (s_ - 5)
            limit = min(limit, reach_main if len(pylons) > 1 else .55 * Sm)       # back spans mirror the main-span fan
            ks = np.arange(12., max(12., limit), 12.)
            for i_, dd in enumerate(ks):
                sd = s_ + direction * dd
                pd, nd, lod, hid = deck_at(ctx, sd)
                zz = z_top - 2 - (Hp * .4) * (1 - i_ / max(1, len(ks) - 1))
                for j, (off, axy) in enumerate(zip((hid + .4, lod - .4), anchor_xy)):
                    deck_pt = np.array([*(pd[:2] + nd[:2] * off), pd[2] + ctx['top'] + .4])
                    py_pt = np.array([axy[0], axy[1], zz])
                    out.member('cyl_x', 'stay', 'bridge', gid, deck_pt, py_pt, .18, rgb=ROLE_RGB['stay'] if not ctx['paint'] else ROLE_RGB['stay']); nst += 1
        if z_top - ctx['base'].min() > 100:
            out.inst('sphere', 'lens', 'bridge', gid, (anchor_xy[0][0], anchor_xy[0][1], z_top + 1.), None, (.6, .6, .6), (1., .05, .02), emis=2.)
    piers = []
    for s_ in place_piers(L, 45., pylons, forbidden):
        if all(abs(s_ - q) > 5 for q in pylons):
            r = pier(out, ctx, s_)
            if r:
                piers.append(r)
    return dict(pylons=dict(stations=[round(x, 1) for x in pylons], source=src, height_above_deck_m=round(Hp, 1), shape=shape, main_span_m=round(Sm, 1)),
                stays=nst, piers=piers)


def trestle(out, ctx):
    A, fs, L = ctx['A'], ctx['fs'], ctx['L']; gid = ctx['gid']; n = 0
    for s_ in np.arange(2.5, L - 1, 3.0 if ctx['t'] == 'boardwalk' else 5.0):
        p, nn, lo, hi = deck_at(ctx, s_)
        for o in (lo + .25, hi - .25):
            q = p[:2] + nn[:2] * o; b = bed_under(ctx, [q])
            h = p[2] + ctx['top'] - ctx['slab'] - b
            if h > .2:
                out.inst('cyl_z', 'timber', 'bridge', gid, (q[0], q[1], b - .5), None, (.25, .25, h + .5), ROLE_RGB['timber']); n += 1
    return dict(posts=n)


def abutments(out, ctx, g):
    A, fs, L = ctx['A'], ctx['fs'], ctx['L']; gid = ctx['gid']
    for s_, sgn in ((0., 1), (L, -1)):
        p, n, lo, hi = deck_at(ctx, s_)
        gz = bed_under(ctx, [p[:2] + n[:2] * o for o in (lo, (lo + hi) / 2, hi)])
        top = p[2] + ctx['top'] - ctx['slab']
        h = top - gz
        if h < .4:
            continue
        # an axis end high in the air is not an abutment: the deck continues (another carried way / group, or an
        # elevated approach) there. A solid wall from the ground would read as a dam; a pier carries the joint instead
        cont = any(np.min(np.linalg.norm(w2.st_pts[:, :2] - p[:2], axis=1)) < 4. and not any(w2 is w for w in g['ways'])
                   for _, w2, _g in getattr(generate, 'all_ways', []) if hasattr(w2, 'st_pts'))
        if h > ABUT_MAX_H or (cont and h > 3.):
            pier(out, ctx, min(max(s_, 1.5), L - 1.5))
            continue
        heading = math.atan2(n[1], n[0]) - math.pi / 2
        t3 = np.array([-n[1], n[0], 0.]) * sgn
        c = p + t3 * 1.0
        out.inst('box', 'concrete', 'bridge', gid, (c[0], c[1], gz - 1 + (h + 1) / 2), yaw_frame(heading), (2.5, hi - lo + 1.0, h + 1), ctx['concrete'])


def mapped_prism(out, gid, m, ctx):
    """OSM support area (tower part / pier / anchorage / abutment) as a prism between its min_height and height."""
    poly = m['poly']
    if poly is None or poly.is_empty:
        return
    if poly.geom_type != 'Polygon':
        poly = max(poly.geoms, key=lambda p: p.area)
    c = np.asarray(poly.centroid.coords[0])
    wl = water_at(ctx, [c]); bed = bed_under(ctx, np.asarray(poly.exterior.coords)[:, :2])
    base = wl if (wl is not None and m['tower']) else bed
    st, off = m['station'], m['offset']
    p, n, lo, hi = deck_at(ctx, st)
    deck_under = p[2] + ctx['top'] - ctx['slab']
    if m['height'] is not None:
        z1 = base + m['height']; z0 = base + (m['min_height'] or 0.)
        if (m['min_height'] or 0.) == 0.:
            z0 = bed - 1.
    else:
        z1 = deck_under if m['kind'] not in ('anchorage', 'abutment') else max(deck_under, bed + 2.)
        if m['kind'] in ('pylon', 'tower') and not m['tower']:
            z1 = max(deck_under, p[2] + 4.)
        z0 = bed - 1.
    if z1 - z0 < .3:
        return
    t = m['tags']
    steel = str(t.get('building:material') or t.get('material') or '').lower() in ('steel', 'metal') or m['tower']
    role = 'paint' if steel else ('masonry' if str(t.get('building:material', '')).lower() in ('stone', 'brick', 'masonry') else 'concrete')
    rgb = ctx['paint'] if steel else ctx['concrete']
    extrude_polygon(out.layer(role, 'bridge', gid), np.asarray(poly.exterior.coords), z0, z1, rgb, top=True, bottom=False)
