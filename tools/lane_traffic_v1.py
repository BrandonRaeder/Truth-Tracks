"""MIT. Deterministic lane-level urban traffic on a lanes_v1 network.

Model (original implementation of published equations, no copied code):
  * Car following: Intelligent Driver Model (Treiber, Hennecke, Helbing 2000) with a curvature/connector
    speed envelope looked ahead along the planned route, ballistic update at dt = 0.1 s.
  * Lane changes: MOBIL (Kesting, Treiber, Helbing 2007) with politeness, safety braking bound and a strategic
    bias toward lanes that serve the planned turn; 3 s lateral transition with dual-lane occupancy.
  * Junctions: fixed-time signals (red/yellow/green, permissive far-side turns), stop/yield/all-way-stop and
    priority rules, critical-gap acceptance against higher-priority approaching vehicles, conflict-zone
    reservations (no two vehicles in crossing/merging zones at once) and no-block-the-box exit checks.
  * Open boundary: vehicles enter on lanes that start at the scene-extract edge (seeded Poisson arrivals by road
    class and time of day) and leave where lanes end at the edge; interior dead ends are never routed into.
    Each trip is one target with an explicit active interval (no teleports, no in-view spawning).
    Vehicles warm up before t = 0 so queues and platoons are established.
  * Shared space (traffic audit fixes): lanes of different edges whose carriageways overlap (fork / slip-road branches
    mapped inside the neighbouring carriageway) are followed like one lane (shadow lanes); opposing lanes of a two-way
    street whose bodies can touch on a tight bend are used one direction at a time (pinch zones); gap acceptance looks
    up conflicting approaches through short links between close junctions; demand only on lanes reachable from sources,
    with a bounded boundary-demand gain when the inflow priors cannot sustain the density prior.
Everything is seeded (random.Random(seed)) and iterated in vehicle-id order: identical inputs reproduce
identical output bytes.
"""
import hashlib
import json
import math
import random
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/traffic/lanes_v1'
DT = 0.1
# Signal controller clock = dataset time (seconds from recording start) + SIGNAL_EPOCH_S, independent of the warm-up
# length. 90 s is the lanes_v1 published epoch (its warm-up), so traffic_signals_v1 timelines stay identical when the
# warm-up changes (crowds consume them on the same dataset clock).
SIGNAL_EPOCH_S = 90.
SUPPORT_M = 0.         # every vehicle only uses links whose support footprint fits the pavement (native support)
SUPPORT_REF = (5.0, 2.2)  # smaller vehicles are checked with this reference footprint (one shared size class)
LONG_M = 6.5           # vehicles longer than this get swept-path checks at junctions
BODY_WIDTH_MAX = 2.6    # legal body width limit of heavy vehicles (EU 2.55 m, US 2.6 m); wider catalogue boxes = mirrors
MIRROR_TOL = .12        # mirrors may overhang the lane line slightly (lane fit = capped body width <= lane width + this)
HEAVY_LANE_M = 2.85     # buses/trucks with mirrors wider than the legal body width only use lanes at least this wide
MERGE_RELEASE_M = 7.0   # distance along an access lead-out after which a leaving vehicle no longer blocks its lane
WARMUP_S = 360.         # saturated (roundabout) networks need ~5 min after the demand controller adapted to relax
EXCLUDED_MODELS = ('Humvee', 'HEMTT', 'Oshkosh', 'MilitaryJeep', 'Abrams', 'APC', 'MPVI', 'SU122')
CLASS_SHARE = {'car': .80, 'van': .08, 'truck': .08, 'bus': .04}
# Present-day street mix: classic/vintage catalogue models stay possible but rare.
MODEL_WEIGHT = {'Ground_Camaro1969': .2, 'Ground_Mustang1968': .2, 'Ground_PontiacGTO1967': .2, 'Ground_Challenger1970': .2,
                'Ground_Cadillac1980s': .3, 'Ground_BlueWhiteMuscleCar': .2, 'Ground_VolkswagenT1Camper': .25,
                'Ground_CommerWalkThru': .3, 'Ground_FordThamesTrader': .25, 'Ground_Fiat241InspiredTruck': .3, 'Ground_IZH2715': .3,
                'Ground_BentleyContinentalGT': .4, 'Ground_PorscheGT3': .4, 'Ground_CrownVictoriaTaxi': .6, 'Ground_Tatra8157Tanker': .3,
                'Ground_ConventionalSleeperTractor': .6}


def tod_factor(hour):
    h = hour % 24
    table = [(0, .15), (5, .2), (6, .45), (7, .95), (9, .8), (10, .7), (15, .85), (16, 1.0), (19, .6), (21, .4), (23, .2), (24, .15)]
    for (h0, f0), (h1, f1) in zip(table[:-1], table[1:]):
        if h0 <= h <= h1:
            return f0 + (f1 - f0) * (h - h0) / (h1 - h0)
    return .5


DENSITY = {9: 26, 8: 25, 7: 23, 6: 19, 5: 14, 4: 7, 3: 6, 2: 2}          # initial vehicles per lane-km
INFLOW = {9: .2, 8: .15, 7: .11, 6: .085, 5: .055, 4: .025, 3: .013, 2: .006}  # boundary arrivals per lane, veh/s
PROFILE = {'car': ((1.6, 2.4), (2.0, 3.0), (1.0, 1.6), (1.8, 2.5), 1.0, 50.), 'van': ((1.2, 1.7), (1.8, 2.6), (1.3, 1.8), (2.0, 2.8), .97, 36.),
           'truck': ((.8, 1.25), (1.6, 2.2), (1.6, 2.2), (2.4, 3.2), .93, 28.), 'bus': ((.9, 1.15), (1.5, 2.0), (1.6, 2.0), (2.5, 3.2), .92, 24.),
           # traffic v3 two-wheelers: brisk acceleration, short headways and standstill gaps (urban scooter/motorcycle priors)
           'motorcycle': ((2.0, 3.2), (2.5, 3.6), (.6, 1.1), (.9, 1.6), 1.02, 25.)}


def catalog(max_width):
    path = ROOT / 'data/assets/vehicles/ground_catalog.json'
    data = json.loads(path.read_text())
    models = {}
    for key in sorted(data['models']):
        row = data['models'][key]
        if not row.get('runtime_ready') or not row.get('traffic_eligible', True):
            continue
        cls = row.get('vehicle_class')
        if cls not in CLASS_SHARE or any(x in key for x in EXCLUDED_MODELS):
            continue
        L, W, H = row['dimensions_m']
        if W > max_width:
            continue
        models.setdefault(cls, []).append({'id': key, 'class': cls, 'length': float(L), 'width': float(W), 'height': float(H)})
    return models, hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------- crowds v4
# Pedestrian yield reservations at unsignalised marked crossings (scene key pedestrian_crossings_v1). Mapped OSM crossing nodes
# (crossing=zebra/marked/uncontrolled or crossing:markings) on traffic roads, outside signalised junctions, get a seeded
# schedule of pedestrian crossing windows (dataset clock) from a documented demand prior. Approaching vehicles that can stop
# comfortably (<= 3 m/s2) stop ~1.3 m before the crosswalk while a window is active or opens before they would arrive; the
# crowd layer (tools/prepare_crowd_v1.py) reads the same windows, so pedestrians cross while the replayed vehicles yield. Both
# stay pure functions of time; TTL1 and traffic_signals_v1 are unchanged.
PED_MARKED = ('zebra', 'marked', 'uncontrolled')
PED_GAP_S = {9: 35., 8: 35., 7: 40., 6: 45., 5: 55., 4: 70., 3: 80., 2: 90.}  # mean gap between yield windows by road rank (prior)
PED_SPEED = 1.2          # m/s design walking speed for the window length
PED_EXTRA_S = 3.0        # reaction + group spread + clearance added to the walking time
PED_MIN_GAP_S = 10.      # minimum gap between two windows at one crossing (vehicles discharge)
PED_STOP_BEFORE_M = 1.0  # stop this far before the crosswalk edge (plus the IDM standstill rest)


def _ped_zone(c):
    from shapely.geometry import Polygon as _Poly
    cc, n, t, h, w = c['centre'], c['normal'], c['tangent'], c['half_length'], c['width'] / 2
    return _Poly([cc + n * h + t * w, cc + n * h - t * w, cc - n * h - t * w, cc - n * h + t * w])


def pedestrian_crossings(net, seed, t_from, t_to):
    """Unsignalised marked crossings on traffic edges with seeded yield windows [t0, t1] (dataset seconds)."""
    from shapely.geometry import LineString as _LS, Point as _P
    sig = [np.asarray(c['position'], float) for c in net.clusters.values() if c.get('signalized')]
    # mid-block crossings only: at junctions the stop/yield/priority control and turning connectors govern (pedestrians gap-accept)
    junc = [np.asarray(c['position'], float) for c in net.clusters.values() if c.get('kind') == 'junction']
    lines = [(_LS(e['pts']), e) for e in net.edges]
    out = []
    for n in net.osm.get('crossings', []):
        tags = n['tags']
        if tags.get('crossing') in ('traffic_signals', 'pelican', 'toucan', 'puffin') or tags.get('crossing:signals') == 'yes':
            continue
        if not (tags.get('crossing') in PED_MARKED or tags.get('crossing:markings') not in (None, 'no')):
            continue
        q = np.asarray(n['position'], float)
        if any(np.linalg.norm(q - c) < 30. for c in sig) or any(np.linalg.norm(q - c) < 18. for c in junc):
            continue
        best = None
        for ei, (line, e) in enumerate(lines):
            if e['layout']['class'] in ('motorway', 'trunk', 'motorway_link', 'trunk_link'):
                continue
            d = line.distance(_P(q))
            if d < 2.5 and (best is None or d < best[0]):
                best = (d, ei, line)
        if best is None:
            continue
        _, ei, line = best; e = net.edges[ei]
        u = line.project(_P(q))
        a = np.asarray(line.interpolate(max(0., u - .5)).coords[0])[:2]; b = np.asarray(line.interpolate(min(line.length, u + .5)).coords[0])[:2]
        t = (b - a) / max(np.linalg.norm(b - a), 1e-9); nrm = np.array([-t[1], t[0]]); c = np.asarray(line.interpolate(u).coords[0])[:2]
        half = e['width'] / 2 + .3
        dur = 2 * half / PED_SPEED + PED_EXTRA_S
        rank = e['layout'].get('rank', 4)
        rng = random.Random(int(hashlib.sha256(f'{seed}/ped/{n["id"]}'.encode()).hexdigest()[:12], 16))
        mean_gap = PED_GAP_S.get(rank, 70.)
        wins = []; tt = t_from - rng.uniform(0, mean_gap)
        while tt < t_to:
            tt += max(PED_MIN_GAP_S, rng.expovariate(1. / mean_gap))
            wins.append((round(tt, 2), round(tt + dur, 2))); tt += dur
        out.append({'id': f'ped_{n["id"]}', 'osm_node': n['id'], 'edge': ei, 'marking': tags.get('crossing') or tags.get('crossing:markings'),
                    'centre': c, 'normal': nrm, 'tangent': t, 'half_length': half, 'width': net.crosswalk_depth, 'windows': wins, 'rank': rank})
    return out


def ped_intercepts(links, crossings):
    """Per link id: [(s_in, s_out, crossing index)] where the link centreline passes through a crosswalk zone."""
    from shapely.geometry import LineString as _LS, Point as _P
    zones = [_ped_zone(c) for c in crossings]
    out = {}
    for L in links:
        lo, hi = L.p.min(0), L.p.max(0)
        line = None
        for k, (c, z) in enumerate(zip(crossings, zones)):
            zc = c['centre']
            if zc[0] < lo[0] - 8 or zc[0] > hi[0] + 8 or zc[1] < lo[1] - 8 or zc[1] > hi[1] + 8:
                continue
            line = line or _LS(L.p[:, :2])
            inter = line.intersection(z)
            if inter.is_empty:
                continue
            pts = [line.project(_P(xy)) for g in getattr(inter, 'geoms', [inter]) for xy in g.coords]
            s_in, s_out = min(pts), max(pts)
            f = L.length / max(line.length, 1e-9)
            if s_out - s_in > .3:
                out.setdefault(L.id, []).append((s_in * f, s_out * f, k))
    for v in out.values():
        v.sort()            # nearest crosswalk first (ped_stop returns at the first relevant one)
    return out


class Veh:
    __slots__ = ('id', 'model', 'cls', 'L', 'W', 'a_max', 'b', 'T', 's0', 'vf', 'polite', 'tcrit', 'link', 's', 'v', 'acc',
                 'lc_from', 'lc_prog', 'lc_dur', 'plan', 'conn', 'committed', 'stop_time', 'stopped_ok', 'arrive_time',
                 'hist', 'vmax', 'lc_cool', 'blocked', 'min_radius', 'lc_s0', 'lc_D', 'tick0', 'tick_end', 'next_plan', 'pre', 'wait',
                 'lead', 'sink', 'exit_d', 'exit_v', 'ring_steps', 'bstop', 'body')


def len_path(P):
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))


def _idm(v, v0, gap, dv, veh):
    v0 = max(v0, .1)
    sstar = veh.s0 + max(0., v * veh.T + v * dv / (2 * math.sqrt(veh.a_max * veh.b)))
    free = 1 - (v / v0) ** 4 if v <= v0 else max(-veh.b / veh.a_max, 1 - (v / v0) ** 4)
    inter = (sstar / max(gap, .05)) ** 2 if gap < 1e6 else 0.
    return veh.a_max * (free - inter)


class Sim:
    def __init__(self, net, conv, seed, log):
        self.net, self.conv, self.rng, self.log = net, conv, random.Random(seed), log
        self.side = conv['driving_side']
        self.links = net.links
        self.far = 'left' if self.side == 'right' else 'right'
        self.near = 'right' if self.side == 'right' else 'left'
        self.t = 0.
        self.tick = 0
        self.signal_shift = 0.   # controller clock = self.t + signal_shift (set by simulate)
        self.accesses = []; self.access_by_lane = {}; self.access_sources = []; self.sink_scale = 3.0
        self.freeze_at = 1e18; self.frozen = False
        self.bus_stops_by_lane = {}; self.bus_stop_nodes = []
        self.sampler = None
        # Roundabouts: connected components of OSM junction=roundabout/circular edges (ring), their circulating links
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        ring_edges = [e for e in net.edges if e['tags'].get('junction') in ('roundabout', 'circular')]
        for e in ring_edges:
            parent[find(e['ca'])] = find(e['cb'])
        self.ring_of_edge = {e['id']: find(e['ca']) for e in ring_edges}
        self.ring_links = {}
        for l in self.links:
            if l.kind == 'lane' and l.edge in self.ring_of_edge:
                self.ring_links.setdefault(self.ring_of_edge[l.edge], []).append(l)
            elif l.kind == 'connector' and l.from_link.edge in self.ring_of_edge and l.to_link.edge in self.ring_of_edge:
                self.ring_links.setdefault(self.ring_of_edge[l.from_link.edge], []).append(l)
        self.ring_capacity = {r: sum(l.length for l in ls) / 7.0 for r, ls in self.ring_links.items()}
        self.ring_nodes = {r: len({c for e in ring_edges if self.ring_of_edge[e['id']] == r for c in (e['ca'], e['cb'])}) for r in self.ring_links}
        self.vehicles = []      # active
        self.all = []           # every trip ever created
        self.good = net.good
        self.exits = net.exits
        self.recording_from = None
        self.recorded = 0
        self.cap = 1500
        self.stats = {'commit_overrides': 0, 'overrun_clamps': 0, 'lane_changes': 0, 'replans': 0, 'reservation_waits': 0}
        # approach lanes per (edge, end)
        self.approach_lanes = {}
        for l in self.links:
            if l.kind == 'lane':
                end = 'b' if l.direction == 'forward' else 'a'
                self.approach_lanes.setdefault((l.edge, end), []).append(l)
        for k in self.approach_lanes:
            self.approach_lanes[k].sort(key=lambda l: l.index)
        self.incoming_conn = {}
        for l in self.links:
            if l.kind == 'connector':
                self.incoming_conn.setdefault(l.to_link.id, []).append(l)
        self.shadow = self.shadow_lanes()
        self.stats['shadow_lane_pairs'] = sum(len(v) for v in self.shadow.values()) // 2
        self.pinch = self.pinch_pairs()
        self.stats['pinch_lane_pairs'] = sum(len(v) for v in self.pinch.values()) // 2

    # ------------------------------------------------------------------ tight bends of two-way streets
    PINCH_REF = (12.5, 3.1)      # largest catalogue body (bus incl. mirrors): pairs that can never touch are skipped

    def body_boxes(self, link, L, W):
        """Oriented body boxes (the audit's body model, 10 cm inset) centred every 0.5 m along a lane: (s, polygons)."""
        import shapely
        key = (link.id, round(L, 1), round(W, 2))
        cache = self.__dict__.setdefault('_body_boxes', {})
        if key not in cache:
            xs = np.arange(0., link.length + 1e-9, .5)
            o = np.array([link.point(x) for x in xs])
            a = np.array([link.point(max(0., x - .5)) for x in xs]); b = np.array([link.point(min(link.length, x + .5)) for x in xs])
            f = b - a; f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9); n = np.column_stack((-f[:, 1], f[:, 0]))
            hl, hw = L / 2 - .1, W / 2 - .1
            ring = np.stack([o + f * hl + n * hw, o + f * hl - n * hw, o - f * hl - n * hw, o - f * hl + n * hw, o + f * hl + n * hw], axis=1)
            cache[key] = (xs, shapely.polygons(ring))
        return cache[key]

    def pinch_zone(self, a, b, La, Wa, Lb, Wb):
        """Opposing lanes a / b of one carriageway: centre intervals ((a0, a1), (b0, b1)) on each where bodies of these
        sizes can touch (body overhang on a tight bend), or None."""
        import shapely
        key = (a.id, b.id, round(La, 1), round(Wa, 2), round(Lb, 1), round(Wb, 2))
        cache = self.__dict__.setdefault('_pinch', {})
        if key not in cache:
            xa, pa = self.body_boxes(a, La, Wa); xb, pb = self.body_boxes(b, Lb, Wb)
            # bodies fully on the lanes only (a held vehicle never stands with its rear in the junction; near the lane
            # ends the body follows the connector and junction conflicts govern)
            ka = (xa >= La / 2 + 1.5) & (xa <= a.length - La / 2); kb = (xb >= Lb / 2 + 1.5) & (xb <= b.length - Lb / 2)
            xa, pa, xb, pb = xa[ka], pa[ka], xb[kb], pb[kb]
            if not len(xa) or not len(xb):
                cache[key] = None; return None
            i, j = shapely.STRtree(pb).query(pa, predicate='intersects')
            cache[key] = None if not len(i) else ((float(xa[i].min()), float(xa[i].max())), (float(xb[j].min()), float(xb[j].max())))
        return cache[key]

    def pinch_pairs(self):
        """Opposing lanes of two-way carriageways whose bodies can overlap on tight bends (one direction at a time)."""
        by_edge = {}
        for l in self.links:
            if l.kind == 'lane' and l.id in self.good:
                by_edge.setdefault(l.edge, []).append(l)
        out = {}
        for e in sorted(by_edge):
            ls = by_edge[e]
            for a in ls:
                for b in ls:
                    if a.id < b.id and a.direction != b.direction and self.pinch_zone(a, b, *self.PINCH_REF, *self.PINCH_REF) is not None:
                        out.setdefault(a.id, []).append(b); out.setdefault(b.id, []).append(a)
        return out

    def pinch_stop(self, veh, horizon=50.):
        """Stop distance before a tight bend of a two-way street while an opposing vehicle whose body would touch ours
        there holds it or reaches it first (first come, first through), or None."""
        offset = 0.
        for k, L in enumerate(self.route(veh)):
            base = veh.s if k == 0 else 0.
            for B in self.pinch.get(L.id, ()) if L.kind == 'lane' else ():
                cands = [(so, o) for so, o in self.occ.get(B.id, ()) if o is not veh] + \
                        [(so - c.length, o) for c in self.incoming_conn.get(B.id, ()) for so, o in self.occ.get(c.id, ()) if o is not veh and o.link is c]
                for so, o in cands:
                    z = self.pinch_zone(L, B, veh.L, veh.W, o.L, o.W)
                    if z is None:
                        continue
                    (a0, a1), (b0, b1) = z
                    if k == 0 and veh.s > a0 - .3:
                        continue          # already in (or past) the bend: carry on
                    gap = offset + a0 - 1. - base
                    if gap > horizon or so > b1:
                        continue
                    if so < b0 - .3:
                        if o.v < .5 or b0 - so > 60.:
                            continue
                        eta_o = (b0 - so) / max(o.v, 1.); eta_v = (gap + 1.) / max(veh.v, 1.)
                        o_commits = o.v * o.v / 6. > b0 - so - 1.
                        if not (o_commits or eta_o < eta_v or (abs(eta_o - eta_v) < .3 and o.id < veh.id)):
                            continue      # we reach the bend first: the opposing vehicle waits
                    if veh.v * veh.v / 6. > gap + .5:
                        self.stats['pinch_cannot_stop'] = self.stats.get('pinch_cannot_stop', 0) + 1
                        continue
                    self.stats['pinch_holds'] = self.stats.get('pinch_holds', 0) + 1
                    return max(gap, 0.)
            offset += L.length - base
            if offset > horizon:
                break
        return None

    def shadow_lanes(self):
        """Lanes of different edges whose carriageways overlap (a mapped slip road / fork branch running inside the
        neighbouring carriageway after the junction set-back): per lane id [(other, s_other, s_here, centre distance)]
        over the overlapping stretch, so vehicles on both treat each other like vehicles in their own lane."""
        from shapely.geometry import LineString, Point
        lanes = [l for l in self.links if l.kind == 'lane' and l.id in self.good]
        boxes = {l.id: (l.p[:, 0].min(), l.p[:, 1].min(), l.p[:, 0].max(), l.p[:, 1].max()) for l in lanes}
        out = {}
        for i, a in enumerate(lanes):
            ba = boxes[a.id]; xs = None
            for b in lanes[i + 1:]:
                bb = boxes[b.id]
                if b.edge == a.edge or ba[0] > bb[2] + 6 or bb[0] > ba[2] + 6 or ba[1] > bb[3] + 6 or bb[1] > ba[3] + 6:
                    continue
                if xs is None:
                    xs = np.arange(0., a.length + 1e-9, 1.); P = np.array([a.point(x) for x in xs])
                line = LineString(b.p[:, :2])
                d = np.array([line.distance(Point(q)) for q in P])
                m = d < (a.width + b.width) / 2 + .6     # lane-fit bodies incl. mirrors can reach this far
                if m.sum() < 3:
                    continue
                sb = np.array([line.project(Point(q)) for q in P[m]]) * b.length / max(line.length, 1e-9)
                sa = xs[m]
                ha = np.array([a.heading(x) for x in sa]); hb = np.array([b.heading(x) for x in sb])
                if np.mean(np.sum(ha * hb, axis=1)) < .5 or np.any(np.diff(sb) < -1e-6):
                    continue          # opposing / crossing lanes are junction conflicts, not a shared carriageway
                out.setdefault(a.id, []).append((b, sb, sa, d[m]))
                out.setdefault(b.id, []).append((a, sa, sb, d[m]))
        return out

    def shadow_occ(self, link, W):
        """Vehicles on carriageway-overlapping lanes of `link` (shadow_lanes) whose bodies can touch a vehicle of width W
        on it: [(s mapped onto link, vehicle)]."""
        out = []
        for other, s_o, s_h, d in self.shadow.get(link.id, ()):
            for so, o in self.occ.get(other.id, ()):
                if so + o.L / 2 < s_o[0] or so - o.L / 2 > s_o[-1]:
                    continue
                if float(np.interp(np.linspace(so - o.L / 2, so + o.L / 2, 5), s_o, d).min()) >= (W + o.W) / 2 + .5:
                    continue          # (closest point of the whole body: diverging branches)
                out.append((float(np.interp(so, s_o, s_h)) + (so - min(max(so, s_o[0]), s_o[-1])), o))
        return out

    # ------------------------------------------------------------------ helpers
    def width_ok(self, W, L=0.):
        """Lanes from which a vehicle of width W (and length L) can reach a scene exit (through connectors and lane
        changes, only over lanes at least as wide as the vehicle and, for long vehicles, only through connectors whose
        swept footprint stays on the pavement): backward reachability, cached per size class. Catalogue widths are
        bounding boxes including mirrors; the lane-fit width is capped at the legal heavy-vehicle body width."""
        Wfit = min(W, BODY_WIDTH_MAX)
        L, W = max(L, SUPPORT_REF[0]), max(W, SUPPORT_REF[1])
        long_key = round(L, 1)
        key = (round(Wfit, 2), long_key, round(W, 1) if long_key else 0.)
        cache = self.__dict__.setdefault('_width_ok', {})
        if key in cache:
            return cache[key]
        # heavy vehicles (bounding width beyond the legal body width) need full-width lanes (>= HEAVY_LANE_M)
        fits = {l.id for l in self.links if l.kind == 'lane' and l.id in self.good and Wfit <= l.width + MIRROR_TOL and (W <= BODY_WIDTH_MAX or l.width >= HEAVY_LANE_M)
                and (not long_key or self.support_ok(l, L, W))}
        pred = {}
        for l in self.links:
            if l.kind != 'lane':
                continue
            for c in l.next:
                if c.id in self.good and (not long_key or self.support_ok(c, L, W)):
                    pred.setdefault(c.to_link.id, []).append(l.id)
            for n in (l.left, l.right):
                if n is not None and l.length >= 30. + (L if long_key else 0.):   # room to actually change lanes
                    pred.setdefault(n.id, []).append(l.id)
        ok = {x for x in self.exits if x in fits}
        stack = sorted(ok)
        while stack:
            x = stack.pop()
            for y in pred.get(x, ()):
                if y in fits and y not in ok:
                    ok.add(y); stack.append(y)
        cache[key] = ok
        return ok

    def support_ok(self, conn, L, W):
        """Long vehicle: the native support footprint (0.32 L x 0.35 W inset corners) stays on the rendered asphalt
        along the approach end, the connector and the exit start (same test as audit_support)."""
        if self.sampler is None:
            return True
        L, W = max(L, SUPPORT_REF[0]), max(W, SUPPORT_REF[1])
        key = (conn.id, round(L, 1), round(W, 1))
        cache = self.__dict__.setdefault('_support', {})
        if key not in cache:
            from traffic_access_v2 import footprint_ok
            if conn.kind == 'lane':
                # body fully on the lane (centre L/2 from either end); junction transitions belong to connectors
                xs = np.arange(min(L / 2, conn.length / 2), max(conn.length - L / 2, conn.length / 2) + 1e-9, .5)
                cache[key] = len(xs) < 2 or footprint_ok(self.sampler, np.array([conn.point(x) for x in xs]), L, W)
                if not cache[key]:
                    self.stats['unsupported_lanes'] = self.stats.get('unsupported_lanes', 0) + 1
                return cache[key]
            a = conn.from_link; b = conn.to_link
            pts = [a.point(x) for x in np.arange(max(0., a.length - L / 2), a.length, 1.)] + \
                  [conn.point(x) for x in np.arange(0., conn.length, .5)] + \
                  [b.point(x) for x in np.arange(0., min(b.length, L / 2) + 1e-9, 1.)]
            # dense samples: the audit checks the published states at arbitrary positions (a turning footprint can
            # clip a concave pavement corner between 1 m samples)
            cache[key] = len(pts) < 2 or footprint_ok(self.sampler, np.array(pts), L, W, step=.25)
            if not cache[key]:
                self.stats['unsupported_long_connectors'] = self.stats.get('unsupported_long_connectors', 0) + 1
        return cache[key]

    def control(self, lane):
        end = 'b' if lane.direction == 'forward' else 'a'
        c = self.net.clusters[lane.end_cluster]
        return c.get('control', {}).get(f'{lane.edge}{end}', 'priority'), c, f'{lane.edge}{end}'

    def options(self, lane, veh):
        """(kind, to_edge) -> connectors over all lanes of this approach, filtered for the vehicle and the SCC."""
        end = 'b' if lane.direction == 'forward' else 'a'
        for strict in (True, False):
            out = {}
            for l in self.approach_lanes[(lane.edge, end)]:
                for c in l.next:
                    if c.id not in self.good or c.to_link.id not in self.width_ok(veh.W, veh.L) or (veh.L > SUPPORT_M and not self.support_ok(c, veh.L, veh.W)) or (strict and veh.L > 7 and c.to_link.length < veh.L + 4 and c.to_link.id not in self.exits) or (strict and c.min_radius < (max(3.2, .72 * veh.L) if veh.L < 7 else .95 * veh.L)):
                        continue
                    out.setdefault((c.movement, c.to_link.edge, c.to_link.direction), []).append(c)
            if out:
                return out
        return out

    def choose_plan(self, veh, lane=None, s=None):
        lane = lane or veh.link
        s = veh.s if s is None else s
        if lane.kind != 'lane' or lane.id in self.exits:
            return None
        opts = self.options(lane, veh)
        if not opts:
            return None
        keys = sorted(opts)
        weights = []
        ring = self.ring_of_edge.get(lane.edge)
        for k in keys:
            kind = k[0]
            w = {'through': 3.0}.get(kind, 1.0 if kind == self.near else .9)
            if ring is not None:
                # circulating: leave at one of the next exits (geometric, mean ~1.7 exits), never more than one lap
                if self.ring_of_edge.get(k[1]) == ring:
                    w = 1.0 if veh.ring_steps < self.ring_nodes.get(ring, 4) else 0. if veh.ring_steps < 2 * self.ring_nodes.get(ring, 4) else 1e-3
                else:
                    w = 1.6
            if not any(c.from_link is lane for c in opts[k]):
                w *= min(1., max(.03, (lane.length - s - 50.) / 150.))   # needs lane changes: unlikely on short approaches
                if veh.L > 7.5:
                    w *= .2       # long vehicles change lanes reluctantly: prefer movements served by their lane
            dest = opts[k][0].to_link
            w *= 1 + dest.rank / 3.
            if veh.cls == 'bus' and kind != 'through':
                w *= .5
            weights.append(w)
        r = self.rng.random() * sum(weights)
        for k, w in zip(keys, weights):
            r -= w
            if r <= 0:
                return k
        return keys[-1]

    def conn_options_ok(self, lane, plan, veh=None):
        end = 'b' if lane.direction == 'forward' else 'a'
        return any(self.conn_for(l, plan, veh) is not None for l in self.approach_lanes[(lane.edge, end)])

    def commit(self, veh, conn):
        veh.committed = True; veh.conn = conn
        self.committed_on.setdefault(conn.id, []).append(veh)
        if conn.to_link.id not in self.exits and (veh.next_plan is None or not self.conn_options_ok(conn.to_link, veh.next_plan, veh)):
            veh.next_plan = self.choose_plan(veh, conn.to_link, 0.)

    def ahead_stop(self, veh):
        """Stop demanded at the end of the *next* lane (short links between junctions): distance or None."""
        if veh.pre is not None:
            return None
        if veh.link.kind == 'connector':
            lane2 = veh.link.to_link; base = veh.link.length - veh.s
        else:
            conn = veh.conn if (veh.committed and veh.conn is not None) else self.conn_for(veh.link, veh.plan, veh)
            if conn is None:
                return None
            lane2 = conn.to_link; base = veh.link.length - veh.s + conn.length
        if lane2.id in self.exits or lane2.length > 70 or base > 90:
            return None
        if veh.next_plan is None:
            veh.next_plan = self.choose_plan(veh, lane2, 0.)     # provisional; kept at commit
        plan = veh.next_plan
        conn2 = self.conn_for(lane2, plan, veh) if plan else None
        gap = base + lane2.length - veh.L / 2
        if conn2 is None:
            return gap
        ctl, c, key = self.control(lane2)
        if ctl == 'stop':
            return gap
        if ctl == 'priority' and self.exit_room(veh, conn2) and self.zone_free(veh, conn2, gap):
            return None           # priority stream (e.g. roundabout ring): keep flowing; entries yield to it (a vehicle
                                  # already holding a conflict zone is braked for here, not overrun at the short link)
        if not self.can_enter(veh, conn2, gap):
            return gap            # not cleared yet: approach ready to stop (pre-commit lifts this)
        if ctl == 'signal':
            st = self.net.signal_state(c['id'], key, conn2.movement, self.t + self.signal_shift)
            # state when this vehicle would reach that stop line (drivers read the yellow onset)
            st_arrive = self.net.signal_state(c['id'], key, conn2.movement, self.t + self.signal_shift + gap / max(veh.v, 2.))
            can_stop = veh.v * veh.v / (2 * 3.0) < gap
            if st == 'R' or (st == 'Y' and can_stop) or (st_arrive in ('R', 'Y') and can_stop):
                return gap
        return None

    def conn_for(self, lane, plan, veh=None):
        for c in lane.next:
            if plan and (c.movement, c.to_link.edge, c.to_link.direction) == plan and c.to_link.id in self.good:
                if veh is not None and veh.L > SUPPORT_M and not self.support_ok(c, veh.L, veh.W):
                    continue          # this lane's connector would put the long body off the pavement
                return c
        return None

    def target_lanes(self, lane, plan, veh=None):
        end = 'b' if lane.direction == 'forward' else 'a'
        return [l for l in self.approach_lanes[(lane.edge, end)] if self.conn_for(l, plan, veh) is not None]

    def pos(self, link, s, lc_from=None, prog=1.):
        p = link.point(s)
        if lc_from is not None and prog < 1:
            q = lc_from.point(lc_from.s_at_index(link.index_at(s)))
            w = prog * prog * (3 - 2 * prog)
            p = q * (1 - w) + p * w
        return p

    # ------------------------------------------------------------------ setup
    def pick_model(self, models, lane=None):
        rng = self.rng
        if getattr(self, 'mix', None):
            # regional mix (tools/vehicle_mix_v2.py): body type by regional share, then model by market weight
            shares = self.mix['body_share']
            bodies = [b for b in sorted(shares) if not (lane is not None and b == 'bus' and lane.rank < 5)]
            r = rng.random() * sum(shares[b] for b in bodies); body = bodies[-1]
            for b in bodies:
                r -= shares[b]
                if r <= 0:
                    body = b; break
            pool = self.mix['by_body'][body]
            r = rng.random() * sum(m['weight'] for m in pool)
            for m in pool:
                r -= m['weight']
                if r <= 0:
                    return m
            return pool[-1]
        r = rng.random(); acc = 0.; cls = 'car'
        for c in sorted(CLASS_SHARE):
            if c in models:
                acc += CLASS_SHARE[c]
                if r < acc:
                    cls = c; break
        if cls not in models or (lane is not None and cls == 'bus' and lane.rank < 5):
            cls = 'car'
        pool = models[cls]
        w = [MODEL_WEIGHT.get(m['id'], 1.) for m in pool]
        r = rng.random() * sum(w)
        for m, x in zip(pool, w):
            r -= x
            if r <= 0:
                return m
        return pool[-1]

    def new_vehicle(self, model, lane, s, v):
        rng = self.rng
        veh = Veh()
        veh.id = len(self.all); veh.model = model['id']; veh.cls = model['class']; veh.L = model['length']; veh.W = model['width']
        prof = PROFILE[veh.cls]
        veh.a_max = rng.uniform(*prof[0]); veh.b = rng.uniform(*prof[1]); veh.T = rng.uniform(*prof[2]); veh.s0 = rng.uniform(*prof[3])
        veh.vf = min(1.15, max(.85, rng.gauss(prof[4], .07))); veh.vmax = model.get('vmax') or prof[5]
        veh.polite = rng.uniform(.15, .5); veh.tcrit = rng.uniform(4.2, 6.0) if veh.cls in ('car', 'motorcycle') else rng.uniform(5.5, 7.0)
        veh.link = lane; veh.s = s; veh.v = v; veh.acc = 0.
        veh.lc_from = None; veh.lc_prog = 1.; veh.lc_s0 = 0.; veh.lc_D = 20.; veh.committed = False; veh.conn = None
        veh.stop_time = None; veh.stopped_ok = False; veh.arrive_time = None; veh.hist = []; veh.lc_cool = rng.uniform(0, 2); veh.blocked = 0.
        veh.tick0 = self.tick; veh.tick_end = None; veh.next_plan = None; veh.pre = None; veh.wait = 0.
        veh.lead = None; veh.sink = None; veh.exit_d = None; veh.ring_steps = 0; veh.bstop = None; veh.body = model.get('body_type')
        veh.plan = self.choose_plan(veh)
        return veh

    def populate(self, count, models):
        rng = self.rng
        lanes = [l for l in self.links if l.kind == 'lane' and l.id in self.good and l.length > 20 and l.id in getattr(self, 'demand_lanes', self.good)]
        if not lanes:
            raise ValueError('No routable lanes for traffic')
        weight = np.array([l.length * DENSITY.get(l.rank, 5) for l in lanes]); weight /= weight.sum()
        cum = np.cumsum(weight)
        placed = {l.id: [] for l in lanes}
        attempts = 0
        while len(self.vehicles) < count and attempts < count * 200:
            attempts += 1
            r = rng.random(); i = min(int(np.searchsorted(cum, r)), len(lanes) - 1)
            lane = lanes[i]
            model = self.pick_model(self.models, lane)
            if lane.id not in self.width_ok(model['width'], model['length']):
                continue
            s = rng.uniform(model['length'] / 2 + 3, lane.length - model['length'] / 2 - 12)
            if s <= model['length'] / 2 + 3:
                continue
            if any(abs(s - s2) < (model['length'] + L2) / 2 + 6 for s2, L2 in placed[lane.id]):
                continue
            veh = self.new_vehicle(model, lane, s, min(lane.speed_at(s) * .5, 6.))
            if veh.plan is None and lane.id not in self.exits:
                continue
            placed[lane.id].append((s, veh.L))
            self.vehicles.append(veh); self.all.append(veh)
        self.stats['initial_requested'] = count; self.stats['initial_placed'] = len(self.vehicles)
        self.target_population = max(1, self.population_prior)
        # boundary sources
        self.sources = []
        for lid in sorted(self.net.entries):
            lane = self.links[lid]
            if lid not in self.good:
                continue
            rate = INFLOW.get(lane.rank, .04) * self.flow_scale
            if rate > 0 and (lane.length >= 15 or lane.id in self.exits):
                self.sources.append([lane, rate, self.t + rng.expovariate(rate)])
        self.stats['boundary_sources'] = len(self.sources)

    def reachable_from_sources(self):
        """Routable lanes reachable (connectors, lane changes) from the boundary entries and the access insertion lanes."""
        seen = {x for x in self.net.entries if x in self.good} | {a.lead[0].id for a in self.accesses if a.lead[0].id in self.good}
        stack = sorted(seen)
        while stack:
            l = self.links[stack.pop()]
            for y in [c.to_link.id for c in l.next if c.id in self.good] + [n.id for n in (l.left, l.right) if n is not None]:
                if y in self.good and y not in seen:
                    seen.add(y); stack.append(y)
        return seen

    DEMAND_GAIN_MAX = 4.

    def demand_gain_feedback(self, locked, stationary):
        """Boundary demand gain: the per-lane inflow priors and the density prior are independent priors; when the
        boundary cannot sustain the target population (short / few / minor-road entries feeding long trips), raise the
        arrival rates (<= DEMAND_GAIN_MAX x prior; insertion still needs a safe gap) instead of letting the clip drain."""
        n = len(self.vehicles)
        g = getattr(self, 'demand_gain', 1.)
        hist = self.__dict__.setdefault('_demand_hist', [])
        hist.append(n)
        prev = hist[-4] if len(hist) >= 4 else None          # population 30 s ago (feedback runs every 10 s)
        # raise only while the population is well short of the target and has not grown for 30 s (supply-limited) on a
        # free-flowing network; any congestion sign returns toward the prior rates
        if locked < .005 and stationary < .25 and n < .85 * self.target_population and prev is not None and n <= prev:
            g = min(self.DEMAND_GAIN_MAX, g * 1.12)
        elif n > 1.05 * self.target_population or locked > .01 or stationary > .5:
            g = max(1., g * .85)
        self.demand_gain = g
        self.stats['demand_gain'] = round(g, 3)

    def saturation_feedback(self):
        """Network-derived demand: if the network gridlocks (vehicles stationary for longer than two signal
        cycles), lower the target population; recover toward the time-of-day prior when it clears. Red-light
        queues (stationary for less than a cycle) are normal urban operation and do not count.
        No location-specific constants."""
        if self.tick % 100 or not self.vehicles:
            return
        locked = sum(1 for x in self.vehicles if x.wait > 150.) / len(self.vehicles)
        stationary = sum(1 for x in self.vehicles if x.v < .5) / len(self.vehicles)
        if self.t >= self.freeze_at:
            # last part of the warm-up and the whole recording: demand frozen at the adapted population, so the
            # clip is stationary (spawns replace exits) instead of draining or filling
            if not self.frozen:
                self.frozen = True; self.target_population = max(1., float(len(self.vehicles)))
                self.stats['target_population_frozen'] = round(self.target_population, 1)
            self.demand_gain_feedback(locked, stationary)
            return
        self.demand_gain_feedback(locked, stationary)
        base = self.population_prior
        if locked > .04 or stationary > .6:
            self.target_population = max(.4 * base, self.target_population * .92)
        elif locked < .01 and stationary < .5:
            self.target_population = min(base, self.target_population * 1.05)
        self.stats['target_population'] = round(self.target_population, 1)
        self.stats['gridlocked_share'] = round(locked, 4)

    def spawn(self):
        # Boundary demand is steered toward the initial (time-of-day) population so a clip neither drains nor jams.
        ratio = self.target_population / max(len(self.vehicles), 1)
        factor = 0. if ratio < .9 else min(2., max(.25, ratio ** 2))
        if self.frozen:
            n_ = max(len(self.vehicles), 1)   # replace exits (faster when below the frozen population)
            factor = min(3., (self.target_population / n_) ** 2) if n_ < self.target_population else 0.
        if self.accesses:
            self.spawn_access(factor)
        for src in self.sources:
            lane, base, due = src
            rate = base * factor * getattr(self, 'demand_gain', 1.)
            if self.t < due or rate <= 0:
                continue
            if self.recording_from is not None and self.recorded >= self.cap:
                src[2] = self.t + self.rng.expovariate(rate); continue
            model = self.pick_model(self.models, lane)
            if lane.id not in self.width_ok(model['width'], model['length']) or (lane.id not in self.exits and lane.length < model['length'] + 10):
                src[2] = self.t + self.rng.expovariate(rate); continue
            s = model['length'] / 2 + .3
            v0 = lane.speed_at(s) * .8
            if lane.id not in self.exits:   # must be able to stop at this lane's own stop line
                v0 = min(v0, math.sqrt(2 * 2.0 * max(0., lane.length - s - model['length'] / 2 - 2.)))
            probe = Veh(); probe.L = model['length']; probe.W = model['width']; probe.plan = None; probe.conn = None; probe.committed = False
            probe.plan = (lambda o: o and sorted(o)[0])(self.options(lane, probe)) if lane.next else None
            gap, _, lead = self.leader(probe, lane, s, horizon=80.)
            room = gap if lead is not None else 1e9
            on_lane = min((so - o.L / 2 for so, o in self.occ.get(lane.id, ())), default=1e9)
            room = min(room, on_lane - model['length'] - .3)
            if room < 6 + v0 * 1.2:
                if room < 6:
                    continue          # wait until the entry clears (arrival stays pending)
                v0 = max(0., (room - 6) / 1.2)
            veh = self.new_vehicle(model, lane, s, v0)
            veh.tick0 = self.tick + 1    # first recorded state follows this step
            if veh.plan is None and lane.id not in self.exits:
                self.all.pop() if self.all and self.all[-1] is veh else None
                src[2] = self.t + self.rng.expovariate(rate); continue
            self.vehicles.append(veh); self.all.append(veh)
            self.occ.setdefault(lane.id, []).insert(0, (s, veh))
            if self.recording_from is not None:
                self.recorded += 1
            self.stats['spawned'] = self.stats.get('spawned', 0) + 1
            src[2] = self.t + self.rng.expovariate(rate)

    # ------------------------------------------------------------------ interior trip ends (service-way accesses)
    ACCESS_MAX_L, ACCESS_MAX_W, ACCESS_V = 6.2, 2.35, 3.0

    def access_fits(self, model_or_veh):
        L = model_or_veh['length'] if isinstance(model_or_veh, dict) else model_or_veh.L
        W = model_or_veh['width'] if isinstance(model_or_veh, dict) else model_or_veh.W
        return L <= self.ACCESS_MAX_L and W <= self.ACCESS_MAX_W

    def maybe_sink(self, veh):
        """On entering a lane: does this trip end at an access (parking aisle, alley, driveway) on this block?"""
        if not self.accesses or veh.sink is not None or veh.link.kind != 'lane' or not self.access_fits(veh):
            return
        end = 'b' if veh.link.direction == 'forward' else 'a'
        cands = [a for l in self.approach_lanes.get((veh.link.edge, end), ()) for a in self.access_by_lane.get(l.id, ())
                 if a.out[1] >= veh.s + 30. and a.lane.id in self.width_ok(veh.W, veh.L)]
        if not cands:
            return
        total = sum(a.rate for a in cands) * self.flow_scale
        if self.rng.random() >= 1 - math.exp(-self.sink_scale * total):
            return
        r = self.rng.random() * sum(a.rate for a in cands)
        pick = cands[-1]
        for a in cands:
            r -= a.rate
            if r <= 0:
                pick = a; break
        veh.sink = pick
        self.stats['sinks_planned'] = self.stats.get('sinks_planned', 0) + 1

    def diverge_clear(self, veh):
        acc = veh.sink
        if self.t < acc.busy_until:
            return False
        for so, o in self.occ.get(acc.lane.id, ()):
            if o is not veh and so - o.L / 2 < acc.s + 3. and so + o.L / 2 > acc.out[1] - 1.:
                return False
        return True

    def maybe_bus_stop(self, veh):
        """Buses (and shared minibuses at half the rate) stop at OSM bus stops on their block, dwelling 10-35 s."""
        if veh.bstop is not None or veh.link.kind != 'lane' or not self.bus_stops_by_lane:
            return
        if veh.cls != 'bus' and not (veh.body == 'minibus' and self.rng.random() < .5):
            return
        end = 'b' if veh.link.direction == 'forward' else 'a'
        cands = sorted((s, l) for l in self.approach_lanes.get((veh.link.edge, end), ()) for s in self.bus_stops_by_lane.get(l.id, ())
                       if s >= veh.s + 30. and l.id in self.width_ok(veh.W, veh.L))
        if cands:
            s, l = cands[0]
            veh.bstop = [l, s, 10. + 25. * self.rng.random(), None]

    def sink_feedback(self):
        """Interior trip ends balance interior trip starts (network-derived, no calibration constant)."""
        if self.tick % 100 or not self.accesses:
            return
        made = self.stats.get('access_spawned', 0)
        gone = self.stats.get('access_exited', 0) + sum(1 for v in self.vehicles if v.sink is not None)
        self.sink_scale = min(60., self.sink_scale * 1.06) if gone < made else max(.2, self.sink_scale * .95)

    def spawn_access(self, factor):
        # The published pre-roll drives the merge before the insertion tick: a carriageway vehicle that passed the merge
        # area during that time (and has left the lane since) must block the spawn too.
        passed = self.__dict__.setdefault('_access_pass', {})
        merge_t = self.__dict__.setdefault('_access_merge_t', {})
        for src in self.access_sources:
            acc = src[0]; lane, s_ins, path = acc.lead
            if acc.id not in merge_t:
                j = int(np.argmin(np.linalg.norm(np.asarray(path)[:, :2] - np.asarray(acc.kerb)[:2], axis=1)))
                merge_t[acc.id] = len_path(np.asarray(path)[j:]) / self.ACCESS_V
            if any(so + o.L / 2 > s_ins - 12. and so - o.L / 2 < s_ins + 3. for so, o in self.occ.get(lane.id, ())):
                passed[acc.id] = self.t
        for src in self.access_sources:
            acc, base, due = src
            if self.t - merge_t[acc.id] - 1. < passed.get(acc.id, -1e9):
                continue          # merge area occupied during the pre-roll window (arrival stays pending)
            rate = base * factor
            if self.t < due or rate <= 0 or self.t - len_path(acc.lead[2]) / self.ACCESS_V - 1. < acc.busy_until:
                continue          # the pre-roll (already driven by now) must not overlap a vehicle leaving here
            if self.recording_from is not None and self.recorded >= self.cap:
                src[2] = self.t + self.rng.expovariate(rate); continue
            model = self.pick_model(self.models, acc.lane)
            lane, s_ins, path = acc.lead
            if not self.access_fits(model) or lane.id not in self.width_ok(model['width'], model['length']):
                src[2] = self.t + self.rng.expovariate(rate); continue
            L = model['length']; ok = True
            idx = lane.index_at(s_ins)
            for ln in [lane] + [x for x in (lane.left, lane.right) if x is not None]:   # merge sweep may brush the neighbour
                si = s_ins if ln is lane else ln.s_at_index(idx)
                for so, o in self.occ.get(ln.id, ()):
                    if so >= si - 2 * MERGE_RELEASE_M:   # ahead: clear of the merge area for the whole pre-roll
                        if so - o.L / 2 - max(o.v, 2.) * 4.0 < si + L / 2 + 2.:
                            ok = False; break
                    elif si - L / 2 - (so + o.L / 2) < 8. + o.v * 3.5:
                        ok = False; break
                if not ok:
                    break
            if ok:
                # vehicles about to enter this lane through the junction behind: same time-gap rule
                for c in self.incoming_conn.get(lane.id, ()):
                    for o in self.committed_on.get(c.id, ()):
                        d = s_ins + (c.length - o.s if o.link is c else c.length + o.link.length - o.s) - (L + o.L) / 2
                        if d < 8. + max(o.v, 3.) * 4.:
                            ok = False; break
                    if not ok:
                        break
            if not ok:
                continue          # wait for a gap (arrival stays pending)
            veh = self.new_vehicle(model, lane, s_ins, self.ACCESS_V)
            if veh.plan is None and lane.id not in self.exits:
                self.all.pop() if self.all and self.all[-1] is veh else None
                src[2] = self.t + self.rng.expovariate(rate); continue
            veh.lead = path; veh.tick0 = self.tick + 1
            self.vehicles.append(veh); self.all.append(veh)
            self.occ.setdefault(lane.id, []).append((s_ins, veh)); self.occ[lane.id].sort(key=lambda x: (x[0], x[1].id))
            acc.busy_until = max(acc.busy_until, self.t)
            if self.recording_from is not None:
                self.recorded += 1
            self.stats['access_spawned'] = self.stats.get('access_spawned', 0) + 1
            src[2] = self.t + self.rng.expovariate(rate)

    # ------------------------------------------------------------------ steady-state audit
    def sample_state(self):
        """Every 5 s: population, speed ratio, stationary share and junction-approach occupancy (vehicles on the last
        60 m of approach lanes or inside connectors of junction clusters), for the warm-up / steady-state audit."""
        n = len(self.vehicles)
        if not hasattr(self, 'series'):
            self.series = []
        if not n:
            self.series.append((round(self.t - self.warmup, 1), 0, 0., 0., 0, 0)); return
        want = sum(x.link.speed_at(x.s) * x.vf for x in self.vehicles)
        junction = 0; queued = 0
        for x in self.vehicles:
            L = x.link
            c = self.net.clusters.get(L.cluster if L.kind == 'connector' else L.end_cluster)
            if c is None or c['kind'] != 'junction':
                continue
            if L.kind == 'connector' or L.length - x.s < 60.:
                junction += 1
                if x.v < .5:
                    queued += 1
        self.series.append((round(self.t - self.warmup, 1), n, round(sum(x.v for x in self.vehicles) / max(want, .1), 4),
                            round(sum(1 for x in self.vehicles if x.v < .5) / n, 4), junction, queued))

    # ------------------------------------------------------------------ occupancy
    def occupancy(self):
        occ = {}
        for v in self.vehicles:
            if v.exit_d is not None and v.exit_d > MERGE_RELEASE_M + v.L / 2:
                continue        # body has left the carriageway into the service way
            occ.setdefault(v.link.id, []).append((v.s, v))
            if v.lc_from is not None and v.lc_prog < 1:
                occ.setdefault(v.lc_from.id, []).append((v.lc_from.s_at_index(v.link.index_at(v.s)), v))
        for k in occ:
            occ[k].sort(key=lambda x: (x[0], x[1].id))
        self.occ = occ

    def leader(self, veh, link, s, horizon=150., route=None, exclude=None):
        """Nearest vehicle ahead along link + planned route: (gap, speed, vehicle)."""
        best = (1e9, 0., None)
        offset = 0.
        path = route if route is not None else self.route(veh, link)
        for k, L in enumerate(path):
            base = s if k == 0 else 0.
            for so, o in self.occ.get(L.id, ()):
                if o is veh or o is exclude:
                    continue
                if k == 0 and so <= s:
                    continue
                gap = offset + so - base - (o.L + veh.L) / 2
                if gap < best[0]:
                    best = (gap, o.v, o)
            if L.id in self.shadow:
                for so, o in self.shadow_occ(L, veh.W):
                    if o is veh or o is exclude or (k == 0 and so <= s):
                        continue
                    gap = offset + so - base - (o.L + veh.L) / 2
                    if gap < best[0]:
                        best = (gap, o.v, o)
            # diverging sibling connectors share the first metres with ours
            if L.kind == 'connector':
                for other, za, zb, kind in L.conflicts:
                    if kind != 'diverge':
                        continue
                    for so, o in self.occ.get(other.id, ()):
                        if o is veh or so - o.L / 2 > zb[1] or (k == 0 and so <= s):
                            continue
                        gap = offset + so - (o.L + veh.L) / 2 - base
                        if gap < best[0]:
                            best = (gap, o.v, o)
            if best[2] is not None:
                return best
            offset += L.length - base
            if offset > horizon:
                break
        return best

    def route(self, veh, link=None):
        link = link or veh.link
        if link.kind == 'connector':
            out = [link, link.to_link]
        else:
            conn = veh.conn if veh.conn is not None and veh.conn.from_link is link else self.conn_for(link, veh.plan, veh)
            if conn is None:
                return [link]
            out = [link, conn, conn.to_link]
        nxt = out[-1]
        # short links (roundabout rings, offset junctions): look through to the following junction as well
        if nxt.length < 30 and nxt.id not in self.exits and getattr(veh, 'next_plan', None) is not None:
            pre = getattr(veh, 'pre', None)
            conn2 = pre if pre is not None and pre.from_link is nxt else self.conn_for(nxt, veh.next_plan, veh)
            if conn2 is not None:
                out += [conn2, conn2.to_link]
        return out

    def envelope(self, veh):
        """Desired speed including look-ahead curvature/connector limits (comfortable braking)."""
        v0 = veh.link.speed_at(veh.s) * veh.vf
        if veh.sink is not None and veh.sink.lane is veh.link:
            v0 = min(v0, math.sqrt(self.ACCESS_V ** 2 + 2 * 1.2 * max(0., veh.sink.out[1] - veh.s)))
        rem = veh.link.length - veh.s
        path = self.route(veh)
        dist = 0.
        for k, L in enumerate(path):
            start = veh.s if k == 0 else 0.
            for x in np.arange(start + 4., L.length, 5.):
                d = dist + x - start
                if d > 70:
                    break
                vl = L.speed_at(x) * (veh.vf if L.kind == 'lane' else 1.)
                v0 = min(v0, math.sqrt(vl * vl + 2 * 1.5 * d))
            dist += L.length - start
            if dist > 70:
                break
        return min(v0, veh.vmax)

    # ------------------------------------------------------------------ junction logic
    def all_conflicts(self, conn):
        """(other, za, zb, kind, wide): geometric conflicts plus the wider band that only binds long vehicles."""
        return [c + (False,) for c in conn.conflicts] + [c + (True,) for c in getattr(conn, 'wide_conflicts', ())]

    def zone_free(self, veh, conn, dist=None):
        """No committed vehicle holds or will reach a conflict zone of `conn` before `veh` clears it. `dist`: front of
        `veh` to the stop line (default from its position on the approach lane)."""
        if dist is None:
            dist = conn.from_link.length - veh.s - veh.L / 2 if veh.link is conn.from_link else 0.
        v_clear = None
        for other, za, zb, kind, wide in self.all_conflicts(conn):
            if kind == 'diverge' and not wide:
                continue
            for o in self.committed_on.get(other.id, ()):
                if o is veh:
                    continue
                if wide and veh.L <= LONG_M and o.L <= LONG_M:
                    continue
                if o.pre is other:
                    return False        # cleared through a short link and already on its way
                if o.link is other:
                    if o.s - o.L / 2 > zb[1]:
                        continue
                elif o.link is not other.from_link and (o.lc_from is None or o.lc_from is not other.from_link):
                    continue   # already beyond the connector
                elif o.link is other.from_link and not wide and kind == 'cross':
                    # committed but still on its approach: blocks only if it reaches the zone before we clear it
                    d = other.from_link.length - o.s - o.L / 2 + zb[0]
                    if v_clear is None:
                        # clearing time from the current position (still short of the stop line), at no more than the
                        # connector's own speed envelope (the vehicle slows into it)
                        v_clear = max(min(veh.v, min(conn.speed_at(x) for x in (0., conn.length / 2, conn.length))), 1.5)
                    t_clear = (max(dist, 0.) + za[1] + veh.L) / v_clear + 1.
                    if d > 8. and d / max(o.v + 1.5, 3.5) > t_clear and veh.L <= LONG_M:
                        continue
                return False
        return True

    def turning(self, conn):
        h0 = conn.heading(0.); h1 = conn.heading(conn.length)
        return abs(math.atan2(h0[0] * h1[1] - h0[1] * h1[0], float(h0 @ h1))) > math.radians(30.)

    def into_sweep(self, v, sweeps):
        from shapely.geometry import Polygon
        ahead = min(v.s + v.v * 1.2 + (1.6 if v.link.kind == "lane" else .8), v.link.length)

        def box(x):
            q = v.link.point(x); f = v.link.heading(x); n = np.array([-f[1], f[0]]); hl, hw = v.L / 2 - .1, v.W / 2 - .1
            return q, Polygon([q + f * hl + n * hw, q + f * hl - n * hw, q - f * hl - n * hw, q - f * hl + n * hw])
        q, b_ahead = box(ahead)
        for o, c, poly, (x0, y0, x1, y1) in sweeps:
            if o is v or v.link is c or v.link is c.from_link or (v.link is c.to_link and v.s > o.L) or                     q[0] < x0 - 8 or q[0] > x1 + 8 or q[1] < y0 - 8 or q[1] > y1 + 8:
                continue
            # approaching on a lane: hold even if the body already touches the sweep (stop-line inside a long vehicle's turn)
            if poly.intersects(b_ahead) and (v.link.kind == 'lane' or not poly.intersects(box(v.s)[1])):
                self.stats['sweep_holds'] = self.stats.get('sweep_holds', 0) + 1
                return True
        return False

    def body_ahead_blocked(self, v):
        """Body box of a long vehicle ~1 s ahead on its connector intersects another vehicle that is (nearly) stopped."""
        from shapely.geometry import Polygon
        ahead = min(v.s + max(v.v, 1.) * 1.0 + .8, v.link.length)
        def box(L, s_, l_, w_):
            q = L.point(s_); f = L.heading(s_); n = np.array([-f[1], f[0]]); hl, hw = l_ / 2 - .1, w_ / 2 - .1
            return q, Polygon([q + f * hl + n * hw, q + f * hl - n * hw, q - f * hl - n * hw, q - f * hl + n * hw])
        q, mine = box(v.link, ahead, v.L, v.W); now_q, now_b = box(v.link, v.s, v.L, v.W)
        for o in self.vehicles:
            if o is v or o.exit_d is not None or o.v > .5:
                continue
            p = o.link.point(o.s)
            if abs(p[0] - q[0]) > 15 or abs(p[1] - q[1]) > 15:
                continue
            _, ob = box(o.link, o.s, o.L, o.W)
            if mine.intersects(ob) and not now_b.intersects(ob):
                self.stats['long_turn_blocked'] = self.stats.get('long_turn_blocked', 0) + 1
                return True
        return False

    def ring_set(self, ring):
        cache = self.__dict__.setdefault('_ring_sets', {})
        if ring not in cache:
            cache[ring] = set(self.ring_links.get(ring, ()))
        return cache[ring]

    def swept_polygon(self, conn, L, W):
        """Union of the vehicle's oriented body boxes (the audit's body model) along the connector, including the
        last/first L/2 metres of the approach and exit lanes."""
        key = (conn.id, round(L, 1), round(W, 1))
        cache = self.__dict__.setdefault('_swept', {})
        if key not in cache:
            from shapely.geometry import Polygon
            from shapely.ops import unary_union
            boxes = []
            for link, s0, s1 in ((conn.from_link, max(0., conn.from_link.length - L / 2), conn.from_link.length),
                                 (conn, 0., conn.length), (conn.to_link, 0., min(conn.to_link.length, L / 2))):
                for x in np.arange(s0, s1 + 1e-9, 1.):
                    o = link.point(x); f = link.heading(x); n = np.array([-f[1], f[0]])
                    hl, hw = L / 2 - .1, W / 2 - .1        # the audit's body model (10 cm inset)
                    boxes.append(Polygon([o + f * hl + n * hw, o + f * hl - n * hw, o - f * hl - n * hw, o - f * hl + n * hw]))
            cache[key] = unary_union(boxes).buffer(.05)
        return cache[key]

    def swept_clear(self, veh, conn):
        """Long vehicle: no other vehicle body (stationary or moving, outside its own lane queue) inside the swept path."""
        from shapely.geometry import Polygon
        poly = self.swept_polygon(conn, veh.L, veh.W)
        minx, miny, maxx, maxy = poly.bounds
        for o in self.vehicles:
            if o is veh or o.exit_d is not None or o.link is conn.from_link or (o.link is conn.to_link and o.s > veh.L) or o.link is conn:
                continue
            q = o.link.point(o.s)
            if q[0] < minx - 8 or q[0] > maxx + 8 or q[1] < miny - 8 or q[1] > maxy + 8:
                continue
            f = o.link.heading(o.s); n = np.array([-f[1], f[0]]); hl, hw = o.L / 2 - .1, o.W / 2 - .1
            if poly.intersects(Polygon([q + f * hl + n * hw, q + f * hl - n * hw, q - f * hl - n * hw, q - f * hl + n * hw])):
                return False
        return True

    def has_priority(self, me, other, my_conn, other_conn, my_ctl, other_ctl, my_state, other_state):
        """True if `other` has right of way over `me` at a conflict."""
        if (my_ctl == 'signal') != (other_ctl == 'signal'):
            # signalised entry vs uncontrolled priority stream (e.g. roundabout ring): the stream keeps priority;
            # vs a yield/stop approach the green signal wins
            if my_ctl == 'signal':
                return other_ctl == 'priority'
            return my_ctl != 'priority'
        if my_ctl == 'signal':
            rank = {'G': 2, 'Gp': 1}
            ro, rm = rank.get(other_state, 0), rank.get(my_state, 0)
            if ro != rm:
                return ro > rm
            km, ko = my_conn.movement, other_conn.movement
            order = {'through': 2, self.near: 1, self.far: 0}
            if order[km] != order[ko]:
                return order[ko] > order[km]
            return other.id < me.id
        major = {'priority': 2, 'priority_near': 1, 'yield': 0, 'stop': 0}
        rm, ro = major.get(my_ctl, 1), major.get(other_ctl, 1)
        if rm != ro:
            return ro > rm
        if my_ctl == 'stop' and other_ctl == 'stop':
            # all-way stop / two minor stops: first to stop goes first
            tm = me.stop_time if me.stop_time is not None else 1e9
            to = other.stop_time if other.stop_time is not None else 1e9
            return (to, other.id) < (tm, me.id)
        if my_ctl == 'priority_near' and other_ctl == 'priority_near':
            # yield to the vehicle approaching from the near side
            dm = my_conn.from_link.heading(my_conn.from_link.length)
            do = other_conn.from_link.heading(other_conn.from_link.length)
            cross = dm[0] * do[1] - dm[1] * do[0]
            from_near = cross > 0 if self.side == 'right' else cross < 0
            if abs(cross) > .3:
                return from_near
        km, ko = my_conn.movement, other_conn.movement
        order = {'through': 2, self.near: 1, self.far: 0}
        if order[km] != order[ko]:
            return order[ko] > order[km]
        return other.id < me.id

    def peer(self, a, b, ctl_a, ctl_b, st_a, st_b):
        """Movements of equal standing: reservation order alone decides (no critical-gap waiting)."""
        if ctl_a == 'signal' and ctl_b == 'signal':
            return st_a == st_b and a.movement == b.movement
        if ctl_a == 'stop' or ctl_b == 'stop' or ctl_a == 'priority_near' or ctl_b == 'priority_near':
            return False
        return ctl_a == ctl_b and a.movement == b.movement

    def signal(self, lane, conn):
        ctl, c, key = self.control(lane)
        if ctl != 'signal':
            return ctl, None
        return ctl, self.net.signal_state(c['id'], key, conn.movement, self.t + self.signal_shift)

    def exit_room(self, veh, conn):
        """Do not block the box: the exit lane must hold this vehicle behind everyone already committed."""
        out = conn.to_link
        ring = self.ring_of_edge.get(out.edge)
        if ring is not None and self.ring_of_edge.get(conn.from_link.edge) == ring:
            return True   # circulating: the ring links are short; vehicles simply follow each other round the ring
        if ring is not None:
            # entering a ring: the circulating stream ahead (along the ring, over our length + 8 m) must be moving -
            # never stop on the entry with the merge zone blocked
            need = veh.L + 8.; base = 0.; link = out; seen = 0
            while link is not None and base < need and seen < 6:
                for so, o in self.occ.get(link.id, ()):
                    if o is not veh and base + so - o.L / 2 < need and o.v < 2.:
                        return False
                base += link.length; seen += 1
                nxt = [c for c in link.next if self.ring_of_edge.get(c.to_link.edge) == ring] if link.kind == 'lane' else [link.to_link]
                link = nxt[0] if nxt else None
            return True
        first = min((so - o.L / 2 for so, o in self.occ.get(out.id, ()) if o is not veh), default=1e9)
        if first > 40:
            return True
        queued = 0.
        for c in self.incoming_conn.get(out.id, ()):
            for o in self.committed_on.get(c.id, ()):
                if o is veh or o.link is out:
                    continue
                if o.link is c or o.pre is c or (o.link is c.from_link and o.link.length - o.s - o.L / 2 < 5.):
                    queued += o.L + 2.5
        ring_entry = out.tags_class is not None and self.control(conn.from_link)[0] == 'yield' and             self.net.edges[out.edge]['tags'].get('junction') in ('roundabout', 'circular')
        return first - queued >= veh.L + 2.5 + (6. if ring_entry else 0.)

    def can_enter(self, veh, conn, dist):
        ctl, state = self.signal(conn.from_link, conn)
        if ctl == 'signal':
            if state == 'R':
                return False
            if state == 'Y':
                if veh.v * veh.v / (2 * 3.5) < dist - .5:   # can stop: stop
                    return False
        if ctl == 'stop' and not veh.stopped_ok:
            return False
        if not self.zone_free(veh, conn, dist):
            self.stats['reservation_waits'] += 1
            return False
        dilemma = ctl == 'signal' and state == 'Y'      # past the point of a comfortable stop on yellow
        if not dilemma and not self.exit_room(veh, conn):
            return False
        ring = self.ring_of_edge.get(conn.to_link.edge)
        if ring is not None and self.ring_of_edge.get(conn.from_link.edge) != ring:
            # roundabout entry metering: enter only while the ring has spare circulating capacity
            on_ring = sum(1 for o in self.vehicles if o.link in self.ring_set(ring) or (o.committed and o.conn is not None and self.ring_of_edge.get(o.conn.to_link.edge) == ring and o.link.edge not in self.ring_of_edge and o is not veh))
            if on_ring + 1 > .45 * self.ring_capacity[ring] and veh.wait < 30.:   # (metering yields to a long wait)
                self.stats['ring_metering_waits'] = self.stats.get('ring_metering_waits', 0) + 1
                return False
        if veh.L > LONG_M and self.turning(conn) and not self.swept_clear(veh, conn):
            self.stats['swept_path_waits'] = self.stats.get('swept_path_waits', 0) + 1
            return False
        # gap acceptance against higher-priority vehicles that may still arrive
        for other_conn, za, zb, kind, wide in self.all_conflicts(conn):
            if kind == 'diverge':
                continue
            lane_o = other_conn.from_link
            octl, ostate = self.signal(lane_o, other_conn)
            if octl == 'signal' and ostate in ('R', None):
                continue
            for so, o, d, upstream in self.approaching(veh, lane_o, other_conn):
                if wide and veh.L <= LONG_M and o.L <= LONG_M:
                    continue
                if octl == 'stop' and (upstream or not o.stopped_ok):
                    continue
                if not self.has_priority(veh, o, conn, other_conn, ctl, octl, state, ostate):
                    continue
                if self.peer(conn, other_conn, ctl, octl, state, ostate):
                    continue      # equal standing (e.g. zipper merge, same-phase movements): first come, first served
                if octl == 'signal' and ostate == 'Y' and o.v * o.v / (2 * 3.5) < d - .5:
                    continue
                if upstream and o.v < .5:
                    continue          # held at the junction upstream of the short approach link
                if o.v < .5:
                    g, _, ld = self.leader(o, lane_o, so, horizon=12.)
                    if ld is not None and g < 8.:
                        continue          # queued behind someone: not about to arrive
                    if not self.exit_room(o, other_conn) or not self.zone_free(o, other_conn):
                        continue          # held by its own downstream queue / occupied zone: cannot go now
                    if veh.wait > 20. and o.wait > 20.:
                        continue          # both stationary for long (mutual yield): the waiting one creeps in;
                                          # zone reservations still keep conflict areas exclusive
                t_arrive = d / max(o.v, 1.5)
                crit = veh.tcrit if kind == 'cross' else veh.tcrit * .75
                if ctl in ('yield', 'priority_near') and kind == 'merge':
                    crit = min(crit, 3.2)  # merging/roundabout entries accept shorter lags
                if t_arrive < crit:
                    return False
        return True

    APPROACH_LOOKBACK_M = 120.   # gap acceptance looks this far up a conflicting approach (through short links)

    def approaching(self, veh, lane_o, other_conn):
        """Uncommitted vehicles that will use `other_conn`: (s, vehicle, distance of its front to the stop line, upstream).
        Vehicles on the approach lane itself, and - when that lane is a short link between two nearby junctions -
        vehicles still upstream of it (on the connector into it or on the lane before), routed into it. Without the
        look-back a priority stream crossing a pair of close junctions is invisible to the minor movements."""
        out = []
        for so, o in self.occ.get(lane_o.id, ()):
            if o is veh or o.committed or o.link is not lane_o:
                continue
            if self.conn_for(lane_o, o.plan, o) is not other_conn:
                continue
            out.append((so, o, lane_o.length - so - o.L / 2, False))
        if lane_o.length >= self.APPROACH_LOOKBACK_M / 2:
            return out
        for c in self.incoming_conn.get(lane_o.id, ()):
            if c.id not in self.good:
                continue
            for link, base in ((c, lane_o.length), (c.from_link, lane_o.length + c.length)):
                for so, o in self.occ.get(link.id, ()):
                    if o is veh or o.link is not link or o.pre is other_conn:
                        continue      # pre-committed through the short link: zone reservations hold it
                    if link is c.from_link and not ((o.committed and o.conn is c) or (not o.committed and self.conn_for(link, o.plan, o) is c)):
                        continue
                    if o.next_plan is not None and self.conn_for(lane_o, o.next_plan, o) is not other_conn:
                        continue
                    d = base + link.length - so - o.L / 2
                    if d < self.APPROACH_LOOKBACK_M:
                        out.append((so, o, d, True))
        return out

    def precommit(self, veh):
        """Short link ahead (< 70 m): decide the next junction before the comfortable braking point."""
        if veh.pre is not None:
            return
        if veh.link.kind == 'connector':
            lane2 = veh.link.to_link; base = veh.link.length - veh.s
        elif veh.committed and veh.conn is not None:
            lane2 = veh.conn.to_link; base = veh.link.length - veh.s + veh.conn.length
        else:
            return
        if lane2.id in self.exits or lane2.length > 70:
            return
        if veh.next_plan is None:
            veh.next_plan = self.choose_plan(veh, lane2, 0.)
        conn2 = self.conn_for(lane2, veh.next_plan, veh)
        if conn2 is None or self.control(lane2)[0] == 'stop':
            return
        dist2 = base + lane2.length - veh.L / 2
        brake = veh.v * veh.v / (2 * min(veh.b, 2.5)) + max(4., veh.v * .8)
        if dist2 <= max(brake, 6.) and self.can_enter(veh, conn2, dist2):
            veh.pre = conn2
            self.committed_on.setdefault(conn2.id, []).append(veh)

    def junction(self, veh):
        """Returns stop-line gap (or None) for a vehicle on a lane approaching its junction."""
        lane = veh.link
        if veh.exit_d is not None:
            return None
        rh = getattr(self, 'rail_holds', None)
        if rh and lane.id in rh:                      # infrastructure v2: closed level crossing ahead (tools/infra_crossings_v1.py)
            from infra_crossings_v1 import gap as _rail_gap
            g = _rail_gap(rh[lane.id], veh.s, veh.L / 2, self.t - self.warmup)
            if g is not None:
                self.stats['rail_crossing_holds'] = self.stats.get('rail_crossing_holds', 0) + 1
                return g
        if veh.bstop is not None and veh.bstop[0] is lane:
            stop_s, dwell, t_end = veh.bstop[1], veh.bstop[2], veh.bstop[3]
            if t_end is None and veh.v < .2 and abs(stop_s - veh.s) < 2.5:
                veh.bstop[3] = t_end = self.t + dwell
                self.stats['bus_stop_dwells'] = self.stats.get('bus_stop_dwells', 0) + 1
            if t_end is None:
                if veh.s < stop_s + 2.5:
                    return max(0., stop_s - veh.s)
            elif self.t < t_end:
                return 0.
            else:
                veh.bstop = None
        if veh.sink is not None and veh.sink.lane is lane and veh.s < veh.sink.out[1] + 1.:
            # leaves into a service way before the stop line; hold short of the diverge while it is not clear
            if veh.sink.out[1] - veh.s < 25. and not self.diverge_clear(veh):
                if veh.wait > 20.:
                    veh.sink = None; self.stats['sinks_dropped'] = self.stats.get('sinks_dropped', 0) + 1
                    return self.junction(veh)
                return max(0., veh.sink.out[1] - veh.s - .2)
            return None
        if lane.kind == 'connector' or veh.committed:
            self.precommit(veh)
        if lane.kind != 'lane':
            return None
        if lane.id in self.exits:
            return None                               # leaves the scene at the extract edge
        conn = self.conn_for(lane, veh.plan, veh)
        if conn is None and veh.wait > 15. and lane.length - veh.s - veh.L / 2 < 4.:
            # stranded at the line in a lane that does not serve its movement (lane change impossible at
            # standstill): take a movement this lane serves, preferring exits the vehicle fits through
            own = [c for c in lane.next if c.id in self.good and c.to_link.id in self.width_ok(veh.W, veh.L) and (veh.L <= SUPPORT_M or self.support_ok(c, veh.L, veh.W))] or                   [c for c in lane.next if c.id in self.good and c.to_link.id in self.good and min(veh.W, BODY_WIDTH_MAX) <= c.to_link.width + MIRROR_TOL and (veh.W <= BODY_WIDTH_MAX or c.to_link.width >= HEAVY_LANE_M) and (veh.L <= SUPPORT_M or self.support_ok(c, veh.L, veh.W))]
            if own:
                c = min(own, key=lambda c: ({'through': 0}.get(c.movement, 1), c.id))
                veh.plan = (c.movement, c.to_link.edge, c.to_link.direction); conn = c
                self.stats['stranded_replans'] = self.stats.get('stranded_replans', 0) + 1
        if conn is None:
            return lane.length - veh.s - veh.L / 2   # needs a lane change first: hold at the end
        dist = lane.length - veh.s - veh.L / 2
        ring = self.ring_of_edge.get(lane.edge)
        if ring is not None and not veh.committed and self.ring_of_edge.get(conn.to_link.edge) != ring and                 dist < 25. and not self.exit_room(veh, conn) and veh.ring_steps < 2 * self.ring_nodes.get(ring, 4):
            # exit blocked downstream: keep circulating rather than stopping on the ring (drivers go round again)
            again = [c for c in lane.next if c.id in self.good and self.ring_of_edge.get(c.to_link.edge) == ring
                     and c.to_link.id in self.width_ok(veh.W, veh.L) and (veh.L <= SUPPORT_M or self.support_ok(c, veh.L, veh.W))]
            if again:
                c = again[0]; veh.plan = (c.movement, c.to_link.edge, c.to_link.direction); conn = c
                self.stats['ring_recirculations'] = self.stats.get('ring_recirculations', 0) + 1
        if veh.committed:
            blocked_ahead = False
            if veh.v < 1.0 and dist > -.2 and veh.pre is None:
                g2 = self.ahead_stop(veh)
                blocked_ahead = g2 is not None and g2 - dist < veh.conn.length + veh.L
            if veh.v < 1.0 and dist > -.2 and (blocked_ahead or not self.exit_room(veh, veh.conn)):
                veh.committed = False; veh.conn = None; veh.pre = None   # downstream queue: release the box, wait at the line
                self.stats['uncommits'] = self.stats.get('uncommits', 0) + 1
                return dist
            return None
        ctl, cl, key = self.control(lane)
        if ctl == 'stop':
            if dist < 2.5 and veh.v < .15:
                if veh.stop_time is None:
                    veh.stop_time = self.t
                if self.t - veh.stop_time >= 1.0:
                    veh.stopped_ok = True
        look = veh.v * veh.v / (2 * 2.0) + 25
        if dist > look:
            return dist if ctl == 'stop' else None
        # Commit (reserve conflict zones) at the comfortable braking point: past it the vehicle could no
        # longer stop comfortably, so the decision must already be final.
        brake = veh.v * veh.v / (2 * min(veh.b, 2.5)) + max(4., veh.v * .8)
        if self.can_enter(veh, conn, dist):
            if dist <= max(brake, 6.):
                self.commit(veh, conn)
            return None
        return dist

    # ------------------------------------------------------------------ lane changes
    def accel_with(self, veh, link, s, ignore=None):
        gap, vl, lead = self.leader(veh, link, s, exclude=ignore)
        v0 = link.speed_at(s) * veh.vf
        return _idm(veh.v, v0, gap, veh.v - vl, veh) if lead is not None else _idm(veh.v, v0, 1e9, 0, veh)

    def try_lane_change(self, veh):
        lane = veh.link
        if lane.kind != 'lane' or veh.lc_from is not None or veh.committed or veh.lc_cool > 0 or veh.exit_d is not None:
            return
        if getattr(self, 'ped_on_link', None) and self.ped_stop(veh) is not None:
            return          # crowds v4: yielding to a pedestrian window - no lane change around the stopped queue
        dist = lane.length - veh.s - veh.L / 2
        targets = self.target_lanes(lane, veh.plan, veh)
        if veh.bstop is not None and veh.bstop[3] is None:
            bl = veh.bstop[0]
            if bl is not lane and (veh.bstop[1] - veh.s < 30. or bl.edge != lane.edge or bl.direction != lane.direction):
                veh.bstop = None
            elif bl is not lane:
                targets = [bl]; dist = min(dist, veh.bstop[1] - veh.s)
        if veh.sink is not None:
            if veh.sink.lane is not lane and (veh.sink.out[1] - veh.s < 22. or veh.sink.lane.edge != lane.edge or veh.sink.lane.direction != lane.direction):
                veh.sink = None; self.stats['sinks_dropped'] = self.stats.get('sinks_dropped', 0) + 1
            elif veh.sink.lane is not lane:
                targets = [veh.sink.lane]; dist = min(dist, veh.sink.out[1] - veh.s)
        need = bool(targets) and lane not in targets
        # lateral motion is tied to forward travel (<= ~9 deg yaw): no sideways creeping in queues
        D = max(20., 2.8 * veh.v, 3.5 * veh.L if veh.L > LONG_M else 0.)
        can_change = veh.s >= veh.L / 2 + 4 and dist >= D + 6 and veh.v >= 2.5 and (need or dist >= 30)
        if need and not can_change and veh.v >= .8:
            # mandatory change in slow traffic (queue merge): shorter, slower lateral move, still tied to travel
            D = max(12., 2.8 * veh.v)
            can_change = veh.s >= veh.L / 2 + 4 and dist >= D + 4
        best = None
        a_cur = self.accel_with(veh, lane, veh.s) if can_change else 0.
        for side in (('left', 'right') if can_change else ()):
            new = getattr(lane, side)
            if new is None or new.id not in self.width_ok(veh.W, veh.L):
                continue
            idx = lane.index_at(veh.s); s_new = new.s_at_index(idx)
            if s_new < veh.L / 2 + 2 or s_new > new.length - veh.L / 2 - 6:
                continue
            gap, vl, lead = self.leader(veh, new, s_new, route=[new])
            if lead is not None and gap < 1.5 + veh.v * .3:
                continue
            if new.id in self.shadow and any(o is not veh and -((veh.L + o.L) / 2 + 2. + o.v * 1.5) < so - s_new < (veh.L + o.L) / 2 + 2.
                                             for so, o in self.shadow_occ(new, veh.W)):
                continue          # a vehicle on an overlapping carriageway (shadow lane) is alongside
            if veh.L > LONG_M:
                # a long body yaws while changing lanes: its corners sweep into the lanes beside both lanes
                busy = False
                for side_lane in {x for x in (new.left, new.right, lane.left, lane.right) if x is not None} - {lane, new}:
                    so_x = side_lane.s_at_index(idx)
                    for so, o in self.occ.get(side_lane.id, ()):
                        if abs(so - so_x) < (veh.L + o.L) / 2 + 2. + abs(o.v - veh.v) * 2.:
                            busy = True; break
                    if busy:
                        break
                if busy:
                    continue
            fol = None
            for so, o in self.occ.get(new.id, ()):
                if o is not veh and so < s_new and (fol is None or so > fol[0]):
                    fol = (so, o)
            a_fnew = 0.; a_fold = 0.
            if fol is not None:
                fgap = s_new - fol[0] - (veh.L + fol[1].L) / 2
                if fgap < 2.0 + fol[1].v * .4:
                    continue
                a_fnew = _idm(fol[1].v, new.speed_at(fol[0]) * fol[1].vf, fgap, fol[1].v - veh.v, fol[1])
                if a_fnew < -3.0:
                    continue
                g2, v2, l2 = self.leader(fol[1], new, fol[0], route=[new], exclude=veh)
                a_fold = _idm(fol[1].v, new.speed_at(fol[0]) * fol[1].vf, g2, fol[1].v - v2, fol[1]) if l2 else 0.
            a_new = _idm(veh.v, new.speed_at(s_new) * veh.vf, gap, veh.v - vl, veh) if lead else _idm(veh.v, new.speed_at(s_new) * veh.vf, 1e9, 0, veh)
            incentive = a_new - a_cur + veh.polite * (a_fnew - a_fold)
            bias = 0.
            if targets:
                in_target = new in targets
                if need:
                    # move toward the nearest target lane
                    order = [l.index for l in targets]
                    toward = (new.index - lane.index) * (min(order, key=lambda i: abs(i - lane.index)) - lane.index) > 0
                    bias = (4.0 if dist < 120 else 1.5) if toward else -5.
                elif not in_target:
                    bias = -3.0 if dist < 150 else -.4
            keep = .15 if side == ('right' if self.side == 'right' else 'left') else -.15   # keep-near-side bias
            score = incentive + bias + keep - .3
            if score > 0 and (best is None or score > best[0]):
                best = (score, new, s_new)
        if best is not None:
            _, new, s_new = best
            veh.lc_from = lane; veh.link = new; veh.s = s_new; veh.lc_prog = 0.
            veh.lc_s0 = s_new; veh.lc_D = D
            veh.lc_cool = 4.0
            self.stats['lane_changes'] += 1
        elif need and dist < D + 6:
            # cannot reach a lane for the planned movement: replan from the current lane
            opts = [c for c in lane.next if c.to_link.id in self.width_ok(veh.W, veh.L) and c.min_radius >= (max(3.2, .72 * veh.L) if veh.L < 7 else .95 * veh.L)]
            opts = opts or [c for c in lane.next if c.id in self.good and c.to_link.id in self.width_ok(veh.W, veh.L)]
            opts = [c for c in opts if veh.L <= SUPPORT_M or self.support_ok(c, veh.L, veh.W)]
            if opts:
                c = opts[self.rng.randrange(len(opts))]
                veh.plan = (c.movement, c.to_link.edge, c.to_link.direction)
                self.stats['replans'] += 1

    # ------------------------------------------------------------------ main loop
    def ped_stop(self, veh, horizon=60.):
        """Stop distance before the next reserved crosswalk on the planned path (crowds v4), or None."""
        now = self.t + self.ped_clock_shift; offset = 0.
        for k, L in enumerate(self.route(veh)):
            base = veh.s if k == 0 else 0.
            for s_in, s_out, ci in self.ped_on_link.get(L.id, ()):
                gap = offset + s_in - base - veh.L / 2 - PED_STOP_BEFORE_M
                if gap < -PED_STOP_BEFORE_M + .2:
                    # front already on the crosswalk: carry on, unless standing there (stop line / queue) while a window is open
                    if veh.v < 1. and offset + s_out - base + veh.L / 2 > 0 and any(t0 < now + .5 and t1 > now for t0, t1 in self.ped_windows[ci]):
                        return 0.
                    continue
                if gap > horizon:
                    continue
                eta = max(gap, 0.) / max(veh.v, 1.)
                if not any(t0 < now + eta + 2. and t1 > now for t0, t1 in self.ped_windows[ci]):
                    # keep the crosswalk clear: never queue onto it behind a slow / stopped leader
                    lg, lv, lead = self.leader(veh, veh.link, veh.s, horizon=gap + veh.L + 25.)
                    if lead is not None and lv < 2. and lg < gap + PED_STOP_BEFORE_M + (s_out - s_in) + veh.L + 2.5 and                             veh.v * veh.v / (2 * 3.0) < gap + .5:
                        self.stats['ped_keep_clear'] = self.stats.get('ped_keep_clear', 0) + 1
                        return max(gap, 0.)
                    continue
                if veh.v * veh.v / (2 * 3.0) > gap + .5:
                    self.stats['ped_cannot_stop'] = self.stats.get('ped_cannot_stop', 0) + 1
                    continue            # too close to stop comfortably: passes before the pedestrians start (they gap-accept)
                if veh.v < .3 and gap < 2.:
                    self.ped_yield_ticks[ci] = self.ped_yield_ticks.get(ci, 0) + 1
                return max(gap, 0.)
            offset += L.length - base
            if offset > horizon:
                break
        return None

    def step(self, record):
        self.occupancy()
        self.committed_on = {}
        for v in self.vehicles:
            if v.committed and v.conn is not None:
                self.committed_on.setdefault(v.conn.id, []).append(v)
            if v.pre is not None:
                self.committed_on.setdefault(v.pre.id, []).append(v)
        stops = {}
        for v in self.vehicles:
            stops[v.id] = self.junction(v)
        # long vehicles turning: their swept path is reserved; nobody else may advance into it meanwhile
        sweeps = []
        for v in self.vehicles:
            c = v.link if v.link.kind == 'connector' else (v.conn if v.committed else None)
            if v.L > LONG_M and c is not None and self.turning(c) and v.wait < 10. and (v.link is c or (v.link.length - v.s - v.L / 2 < 3. and v.v > .5)):
                poly = self.swept_polygon(c, v.L, v.W)
                sweeps.append((v, c, poly, poly.bounds))
            elif v.L > LONG_M and v.link.kind == 'connector' and c is not None and self.turning(c):
                # waiting long on its turning connector: the full sweep is released (no deadlock), but its current body
                # (+0.3 m) stays reserved - queued vehicles must not creep into a long vehicle standing across their path
                from shapely.geometry import Polygon
                q = v.link.point(v.s); f = v.link.heading(v.s); n = np.array([-f[1], f[0]]); hl, hw = v.L / 2 - .1, v.W / 2 - .1
                poly = Polygon([q + f * hl + n * hw, q + f * hl - n * hw, q - f * hl - n * hw, q - f * hl + n * hw]).buffer(.3)
                sweeps.append((v, c, poly, poly.bounds))
        accs = {}
        for v in self.vehicles:
            if v.exit_d is not None:
                continue
            if sweeps and v.v < 4. and self.into_sweep(v, sweeps):
                stops[v.id] = .35 - v.s0     # hard hold (gap ~5 cm): creeping on would put the body into the turning sweep
            if v.L > LONG_M and v.link.kind == 'connector' and self.body_ahead_blocked(v):
                stops[v.id] = .35 - v.s0     # long vehicle turning: never sweep into a vehicle standing in its path
            gap, vl, lead = self.leader(v, v.link, v.s)
            v0 = self.envelope(v)
            a = _idm(v.v, v0, gap, v.v - vl, v) if lead is not None else _idm(v.v, v0, 1e9, 0., v)
            st = stops[v.id]
            if st is None:
                st = self.ahead_stop(v)
            if getattr(self, 'ped_on_link', None):
                ps = self.ped_stop(v)
                if ps is not None and (st is None or ps < st):
                    st = ps
            if self.pinch:
                ps = self.pinch_stop(v)
                if ps is not None and (st is None or ps < st):
                    st = ps
            if st is not None:
                a = min(a, _idm(v.v, v0, st + v.s0 - .3, v.v, v))
            if v.lc_from is not None:   # also respect the vehicle ahead in the lane being left
                idx = v.link.index_at(v.s); so = v.lc_from.s_at_index(idx)
                g2, vl2, l2 = self.leader(v, v.lc_from, so, route=[v.lc_from])
                if l2 is not None:
                    a = min(a, _idm(v.v, v0, g2, v.v - vl2, v))
            accs[v.id] = max(-6.0, min(a, v.a_max))
        for v in self.vehicles:
            if v.exit_d is not None:      # leaving into a service way: scripted lead-out at manoeuvring speed
                dv = min(max(self.ACCESS_V - v.exit_v, -1.5 * DT), 1.5 * DT)
                v.exit_d += (v.exit_v + dv / 2) * DT; v.exit_v += dv; v.acc = dv / DT
                if v.exit_d >= len_path(v.sink.out[2]) - .3:
                    v.tick_end = self.tick + 1
                    self.stats['access_exited'] = self.stats.get('access_exited', 0) + 1
                continue
            a = accs[v.id]
            nv = v.v + a * DT
            if nv < 0:
                ds = v.v * v.v / (2 * max(-a, 1e-6)); nv = 0.
            else:
                ds = (v.v + nv) / 2 * DT
            v.acc = (nv - v.v) / DT; v.v = nv; v.s += ds
            v.lc_cool = max(0., v.lc_cool - DT)
            v.wait = v.wait + DT if nv < .3 else 0.
            if v.lc_from is not None:
                v.lc_prog = min(1., max(v.lc_prog, (v.s - v.lc_s0) / v.lc_D))
                if v.lc_prog >= 1:
                    v.lc_from = None; v.lc_prog = 1.
            if v.link.id in self.exits and v.s >= v.link.length - v.L / 2 - .3:
                v.tick_end = self.tick + 1
                continue
            if v.sink is not None and v.link is v.sink.lane and v.s >= v.sink.out[1] and self.diverge_clear(v):
                v.exit_v = max(v.v, .5); v.v = 0.; v.exit_d = 0.; v.lc_from = None; v.lc_prog = 1.
                v.sink.busy_until = max(v.sink.busy_until, self.t + len_path(v.sink.out[2]) / self.ACCESS_V + 1.)
                continue
            while v.s > v.link.length:
                over = v.s - v.link.length
                if v.link.kind == 'lane':
                    conn = v.conn if (v.committed and v.conn is not None and v.conn.from_link is v.link) else None
                    if conn is None:
                        forced = self.conn_for(v.link, v.plan, v)
                        if forced is not None and self.zone_free(v, forced):
                            self.commit(v, forced); conn = forced
                            self.stats['commit_overrides'] += 1
                        else:
                            self.stats['overrun_clamps'] += 1
                            self.stats.setdefault('overrun_examples', [])
                            if len(self.stats['overrun_examples']) < 6:
                                ctl, _, _ = self.control(v.link)
                                self.stats['overrun_examples'].append([round(self.t, 1), v.id, v.link.id, round(v.v, 2), ctl, forced.id if forced else None, v.plan[0] if v.plan else None])
                            v.s = v.link.length; v.v = 0.; break
                    if v.lc_from is not None:
                        v.lc_from = None; v.lc_prog = 1.
                    v.link = conn; v.s = over
                else:
                    nxt = v.link.to_link
                    v.link = nxt; v.s = over
                    v.ring_steps = v.ring_steps + 1 if nxt.edge in self.ring_of_edge else 0
                    v.committed = False; v.conn = None; v.stop_time = None; v.stopped_ok = False
                    if v.pre is not None and v.pre.from_link is nxt:
                        v.committed = True; v.conn = v.pre
                    v.pre = None
                    v.plan = v.next_plan if v.next_plan is not None and self.conn_options_ok(nxt, v.next_plan, v) else self.choose_plan(v)
                    v.next_plan = None
                    v.sink = None
                    self.maybe_sink(v)
                    self.maybe_bus_stop(v)
                    if v.plan is None:
                        self.stats['entered_exit_lane'] = self.stats.get('entered_exit_lane', 0) + 1
        left = [v for v in self.vehicles if v.tick_end is not None]
        if left:
            self.stats['exited'] = self.stats.get('exited', 0) + len(left)
            self.vehicles = [v for v in self.vehicles if v.tick_end is None]
        for v in self.vehicles:
            if (self.tick + v.id) % 5 == 0:
                self.occupancy()
                self.try_lane_change(v)
        self.occupancy()
        self.saturation_feedback()
        self.sink_feedback()
        self.spawn()
        self.t += DT; self.tick += 1
        if self.tick % 50 == 0:
            self.sample_state()
        for v in self.vehicles:
            if v.exit_d is not None:
                v.hist.append((-3, min(v.exit_d, len_path(v.sink.out[2])), -1, 1., v.exit_v, v.acc))
                continue
            v.hist.append((v.link.id, v.s, v.lc_from.id if v.lc_from is not None else -1, v.lc_prog, v.v, v.acc))


def simulate(net, scene, conv, seed=7, duration=150., warmup=WARMUP_S, vehicles=None, density_scale=1., hour=17., log=print,
             initial_share=.75, use_accesses=True, exclude_long_on_roundabouts=False, use_regional_mix=True,
             use_parking=True, traffic_v3=False, ped_yield=True):
    max_w = max([l.width for l in net.links if l.kind == 'lane'] + [3.0]) + .15
    sim = Sim(net, conv, seed, log)
    from vehicle_mix_v2 import CATALOG_V2, CATALOG_V3, CATALOG_V4, mix as regional_mix
    sim.v3 = bool(traffic_v3)
    if use_regional_mix and (CATALOG_V4 if traffic_v3 == 'v4' else CATALOG_V3 if traffic_v3 else CATALOG_V2).is_file():
        o = scene['origin']
        sim.mix = regional_mix(o['latitude'], o['longitude'], conv['driving_side'], max_w, excluded=EXCLUDED_MODELS, traffic_v3=traffic_v3)
        models = {}
        for b in sorted(sim.mix['by_body']):
            for m in sim.mix['by_body'][b]:
                models.setdefault(m['class'], []).append(m)
        catalog_sha = sim.mix['catalog_sha256']
        sim.stats['vehicle_mix'] = {'region': sim.mix['region'], 'body_share': {k: round(v, 3) for k, v in sim.mix['body_share'].items()},
                                    'models': sum(len(v) for v in sim.mix['by_body'].values()), 'catalog': sim.mix['catalog']}
        log('vehicle mix', json.dumps(sim.stats['vehicle_mix']))
    else:
        models, catalog_sha = catalog(max_width=max_w)
    if exclude_long_on_roundabouts and any(e['tags'].get('junction') in ('roundabout', 'circular') for e in net.edges):
        # lanes_v1 behaviour (no swept-path model): long vehicles excluded on roundabout networks
        models = {c: [m for m in ms if m['length'] <= 7.] for c, ms in models.items()}
        models = {c: ms for c, ms in models.items() if ms}
        sim.stats['long_vehicles_excluded'] = 'roundabout in network'
    sim.models = models
    sim.flow_scale = tod_factor(hour) * density_scale
    if getattr(sim, 'mix', None) and sim.mix.get('two_wheelers'):
        # traffic v3: the density/inflow priors are passenger-car units; two-wheelers occupy ~0.3 PCU each
        sim.flow_scale *= sim.mix['two_wheelers']['population_factor']
    sim.occupancy()
    sim.signal_shift = SIGNAL_EPOCH_S - warmup
    sim.freeze_at = max(0., warmup - min(60., .25 * warmup))
    sim.warmup = warmup
    from infra_crossings_v1 import holds as _rail_holds
    sim.rail_holds = _rail_holds(net, scene)          # infrastructure v2: level crossings closed by trains
    if ped_yield:
        sim.ped_crossings = pedestrian_crossings(net, seed, -warmup - 60., duration + 60.)
        sim.ped_windows = [c['windows'] for c in sim.ped_crossings]
        sim.ped_on_link = ped_intercepts([l for l in net.links if l.kind in ('lane', 'connector')], sim.ped_crossings)
        sim.ped_clock_shift = -warmup; sim.ped_yield_ticks = {}
        log('pedestrian yield crossings', len(sim.ped_crossings), 'links with intercepts', len(sim.ped_on_link))
    if scene.get('road_surfaces', {}).get('asphalt', {}).get('vertices'):
        sim.sampler = AsphaltSampler(scene['road_surfaces']['asphalt'])
    if sim.sampler is not None and use_accesses:
        from traffic_access_v2 import access_points
        sim.accesses, sim.stats['accesses'] = access_points(net, scene, sim.sampler)
        for acc in sim.accesses:
            sim.access_by_lane.setdefault(acc.lane.id, []).append(acc)
        sim.access_sources = [[acc, acc.rate * sim.flow_scale, sim.rng.expovariate(acc.rate * sim.flow_scale)] for acc in sim.accesses]
        log('accesses', json.dumps(sim.stats['accesses']))
    try:
        from osm_street_furniture_v1 import local_nodes
        furn = local_nodes(scene)
    except (OSError, ValueError, KeyError):
        furn = {'bus_stops': []}
    sim.bus_stop_nodes = furn.get('bus_stops', [])
    from traffic_access_v2 import _project
    lanes_good = [l for l in net.links if l.kind == 'lane' and l.id in net.good]
    for b in sim.bus_stop_nodes:
        q = np.array(b['position'], float); best = None
        for l in lanes_good:
            if l.p[:, 0].min() - 15 > q[0] or l.p[:, 0].max() + 15 < q[0] or l.p[:, 1].min() - 15 > q[1] or l.p[:, 1].max() + 15 < q[1]:
                continue
            d, s_ = _project(l, q)
            if d < l.width / 2 + 9. and (best is None or d < best[0]):
                best = (d, s_, l)
        if best is not None and 15. <= best[1] <= best[2].length - 14.:
            sim.bus_stops_by_lane.setdefault(best[2].id, []).append(best[1])
    sim.stats['bus_stops_on_lanes'] = sum(len(v) for v in sim.bus_stops_by_lane.values())
    # Demand reaches only lanes downstream of its sources (boundary entries, service-way accesses): lanes nobody can
    # drive onto are neither seeded nor counted in the density prior (they would drain irreversibly during the clip).
    sim.demand_lanes = sim.reachable_from_sources()
    lane_km = sum(l.length for l in net.links if l.kind == 'lane' and l.id in sim.demand_lanes) / 1000
    sim.stats['demand_lane_km'] = round(lane_km, 3)
    if vehicles is None:
        expected = sum(l.length / 1000 * DENSITY.get(l.rank, 5) for l in net.links if l.kind == 'lane' and l.id in sim.demand_lanes)
        vehicles = int(round(min(600, expected * sim.flow_scale)))
    vehicles = max(1, min(800, vehicles))
    # Start below the time-of-day prior; boundary inflow fills toward it unless the network gridlocks. The warm-up
    # (default WARMUP_S, several signal cycles) runs before the recording clock so queues, platoons and junction
    # occupancy are at steady state at t = 0. The signal controller clock does not depend on the warm-up length.
    sim.population_prior = vehicles
    sim.populate(max(1, int(round(vehicles * initial_share))), models)
    for v in sim.vehicles:
        sim.maybe_sink(v)
    for v in sim.vehicles:
        v.hist.append((v.link.id, v.s, -1, 1., v.v, 0.))
    log('populated', len(sim.vehicles), 'vehicles on', round(lane_km, 2), 'routable lane-km;', len(sim.sources), 'boundary sources')
    steps_warm = int(round(warmup / DT)); steps = int(round(duration / DT))
    for i in range(steps_warm):
        sim.step(False)
        if i % 300 == 0:
            log('warmup', round(sim.t, 1), 's active', len(sim.vehicles), json.dumps(sim.stats))
    sim.recording_from = sim.tick; sim.recorded = len(sim.vehicles)
    for i in range(steps):
        sim.step(True)
        if i % 300 == 0:
            log('record', round(sim.t - warmup, 1), 's active', len(sim.vehicles), json.dumps(sim.stats))
    sim.recording_to = sim.tick
    sim.parked = []
    if use_parking and getattr(sim, 'mix', None) and sim.sampler is not None:
        from parking_v2 import place
        excl = [(a.kerb, 9.) for a in sim.accesses] + [(c['position'], 10.) for c in net.osm.get('crossings', [])] +                [(b['position'], 22.) for b in getattr(sim, 'bus_stop_nodes', [])]
        sim.parked, sim.stats['parking'] = place(scene, net, conv, sim.mix, sim.sampler, seed, excl)
        log('parking', json.dumps(sim.stats['parking']))
    steady = steady_state_audit(sim.series)
    sim.steady_series = steady.pop('series', [])
    sim.stats['steady_state'] = steady
    log('steady state', json.dumps(steady))
    return finalize(sim, scene, net, conv, seed, duration, warmup, hour, density_scale, catalog_sha)


def steady_state_audit(series):
    """Is the recording clock (t = 0) inside the steady regime of the clip? Compares the state at t = 0 with the
    recording's own distribution (population and junction-approach occupancy, 5 s samples)."""
    rec = [r for r in series if r[0] >= -1e-6]
    warm = [r for r in series if r[0] < 0]
    if len(rec) < 4:
        return {'passed': False, 'reason': 'recording too short for the audit'}
    t0 = rec[0]
    out = {'samples_every_s': 5.0, 'fields': ['t_s', 'active', 'speed_ratio', 'stationary_share', 'junction_approach', 'junction_queued']}
    ok = True
    for i, name in ((1, 'active'), (4, 'junction_approach'), (2, 'speed_ratio')):
        vals = np.array([r[i] for r in rec], dtype=float)
        lo, hi = np.percentile(vals, 10), np.percentile(vals, 90); mean = float(vals.mean())
        v0 = t0[i]
        if name == 'speed_ratio':
            # network speed is instantaneous and swings with signal cycles / queue release (stop-and-go): the state at
            # the recording clock is its mean over the first 30 s (6 samples; congestion waves at saturated junctions and
            # roundabouts last 1-2 min), compared with the recording distribution
            v0 = round(float(np.mean(vals[:6])), 4)
        ratio = v0 / max(mean, 1e-9)
        band = (.6, 1.7) if name == 'speed_ratio' else (.8, 1.25)   # network speed oscillates with signal cycles/platoons
        # counts (vehicles, junction-approach occupancy) of a stationary small network fluctuate by ~sqrt(mean)
        # (Poisson counting noise: 30 % at a mean of 10); a warm-up transient is a deviation beyond that noise
        noise = 2. * math.sqrt(max(mean, 1.)) if name != 'speed_ratio' else 0.
        good = bool(band[0] <= ratio <= band[1] or lo <= v0 <= hi or abs(v0 - mean) <= noise)
        ok &= good
        out[name] = {'t0': v0, 'recording_mean': round(mean, 3), 'recording_p10': round(float(lo), 3), 'recording_p90': round(float(hi), 3),
                     't0_over_mean': round(ratio, 3), **({'counting_noise_2sigma': round(noise, 2)} if noise else {}), 'passed': good}
    # trend: last 60 s of warm-up vs first 60 s of recording (population)
    w60 = [r[1] for r in warm if r[0] >= -60]; r60 = [r[1] for r in rec if r[0] < 60]
    if w60 and r60:
        out['population_drift_warmup_last60_to_recording_first60'] = round(float(np.mean(r60) / max(np.mean(w60), 1) - 1), 4)
    stationary = float(np.mean([r[3] for r in rec]))
    out['moving'] = {'recording_mean_stationary_share': round(stationary, 3), 'passed': stationary < .8}
    ok &= stationary < .8
    out['passed'] = bool(ok)
    out['series'] = series
    out['scope'] = ('State at the recording clock t = 0 (speed ratio: first 30 s) vs the recording own 10-90 % range / mean (0.8-1.25; speed ratio 0.6-1.7; counts also '
                    'within 2 sqrt(mean) counting noise): population, junction-approach occupancy, speed ratio, moving share')
    return out


def finalize(sim, scene, net, conv, seed, duration, warmup, hour, density_scale, catalog_sha):
    links = net.links
    from grade_roads import GradedRoadHeight
    from refine_terrain_surface import terrain_heights
    if 'road_elevation' in scene:
        sampler = GradedRoadHeight(scene).height
    else:
        sampler = lambda pts: terrain_heights(scene['terrain'], np.asarray(pts))  # noqa: E731
    out = []
    r0, r1 = sim.recording_from, sim.recording_to
    ticks = r1 - r0 + 1
    for v in sim.all:
        hist, tick0 = v.hist, v.tick0
        if v.lead is not None:
            # pre-roll out of the service way at manoeuvring speed, ending exactly at the insertion point
            Llead = len_path(v.lead); n_pre = int(math.ceil(Llead / sim.ACCESS_V / DT))
            pre = [(-2, max(0., Llead - sim.ACCESS_V * (n_pre - j) * DT), -1, 1., sim.ACCESS_V, 0.) for j in range(n_pre)]
            hist, tick0 = pre + hist, tick0 - n_pre
        ka = max(tick0, r0); kb = min(tick0 + len(hist) - 1, r1)
        if kb - ka < 2:
            continue
        H = hist[ka - tick0:kb - tick0 + 1]
        pts = []; marks = []; cum = []

        def add(q):
            if not pts:
                pts.append(q); cum.append(0.)
            elif np.linalg.norm(q - pts[-1]) > 1e-4:
                cum.append(cum[-1] + float(np.linalg.norm(q - pts[-1]))); pts.append(q)
        post_base = None
        for k, (lid, s, lcf, prog, sp, ac) in enumerate(H):
            if lid == -2:                       # along the access lead-in path
                if not pts:
                    for q in v.lead:
                        add(q)
                marks.append(float(s)); continue
            if lid == -3:                       # along the access lead-out path
                lo_path = v.sink.out[2]
                if post_base is None and not pts:   # window starts while already leaving
                    for q in lo_path:
                        add(q)
                    post_base = (0., 0.)
                if post_base is None:
                    j = int(np.argmin(np.linalg.norm(lo_path - pts[-1], axis=1)))
                    off = len_path(lo_path[:j + 1]) if j > 0 else 0.
                    post_base = (cum[-1], off)
                    for q in lo_path[j + 1:]:
                        add(q)
                marks.append(post_base[0] + max(0., float(s) - post_base[1])); continue
            link = links[lid]; lc = links[lcf] if lcf >= 0 else None
            if k == 0:
                # lead-in so the path (and heading) is defined even for vehicles that never move (0.5 m samples like
                # the rest of the path: 2 m chords on a turning connector tilt a standing long body off the pavement)
                for d in np.arange(8., 0., -.5):
                    add(sim.pos(link, max(0., s - d), lc, prog))
                add(sim.pos(link, s, lc, prog))
                marks.append(cum[-1]); continue
            plid, ps, plcf, pprog, _, _ = H[k - 1]
            seq = []
            if plid == -2:                      # insertion point: end of the lead-in path
                seq.append(sim.pos(link, s, lc, prog))
            elif plid == lid:
                n = max(1, int(math.ceil(abs(s - ps) / .5)))
                for j in range(1, n + 1):
                    u = j / n
                    seq.append(sim.pos(link, ps + (s - ps) * u, lc, pprog + (prog - pprog) * u if lc is not None else 1.))
            elif link in links[plid].next or (links[plid].kind == 'connector' and links[plid].to_link is link):
                plink = links[plid]
                n1 = max(1, int(math.ceil((plink.length - ps) / .5)))
                for j in range(1, n1 + 1):
                    seq.append(sim.pos(plink, ps + (plink.length - ps) * j / n1, None, 1.))
                n2 = max(1, int(math.ceil(s / .5)))
                for j in range(1, n2 + 1):
                    seq.append(sim.pos(link, s * j / n2, lc, prog))
            else:   # lane change start: lateral interpolation between the two recorded positions
                a_ = pts[-1]; b_ = sim.pos(link, s, lc, prog)
                n = max(1, int(math.ceil(np.linalg.norm(b_ - a_) / .5)))
                for j in range(1, n + 1):
                    seq.append(a_ + (b_ - a_) * j / n)
            for q in seq:
                add(q)
            marks.append(cum[-1])
        # lead-out along the planned route (or straight on along the service way)
        lid, s, lcf, prog = H[-1][:4]
        ahead = []
        if lid in (-2, -3):
            d = pts[-1] - pts[-2]; d = d / max(np.linalg.norm(d), 1e-9)
            ahead = [pts[-1] + d * x for x in (2., 4., 6., 8.)]
        else:
            link = links[lid]; lc = links[lcf] if lcf >= 0 else None
            for d in np.arange(.5, 8. + 1e-9, .5):
                if s + d <= link.length:
                    ahead.append(sim.pos(link, s + d, lc, prog))
                else:
                    nxt = link.to_link if link.kind == 'connector' else (sim.conn_for(link, v.plan) or (link.next[0] if link.next else None))
                    if nxt is None:
                        break
                    ahead.append(sim.pos(nxt, min(nxt.length, s + d - link.length)))
        for q in ahead:
            if np.linalg.norm(q - pts[-1]) > 1e-3:
                add(q)
        P = np.array(pts)
        if len(P) < 2:
            raise ValueError(f'Vehicle {v.id} has a degenerate path')
        S = np.array(cum)
        s_out = np.array(marks)
        sim_d = np.r_[0, np.cumsum([(H[k][4] + H[k - 1][4]) / 2 * DT for k in range(1, len(H))])]
        v_sim = np.array([h[4] for h in H])
        stretch = np.ones(len(H))
        for k in range(1, len(H) - 1):
            dd = sim_d[k + 1] - sim_d[k - 1]
            if dd > .05:
                stretch[k] = (s_out[k + 1] - s_out[k - 1]) / dd
        from scipy.ndimage import median_filter
        v_out = v_sim * median_filter(np.clip(stretch, .5, 1.5), size=7, mode='nearest')   # path/sim metric ratio, de-spiked
        Z = sampler(P)
        # Only publish states whose whole body is inside the rendered terrain/pavement extent.
        terr = scene['terrain']; m = v.L / 2 + 4.
        x = np.interp(s_out, S, P[:, 0]); y = np.interp(s_out, S, P[:, 1])
        inside = (x > terr['west_m'] + m) & (x < terr['east_m'] - m) & (y > terr['south_m'] + m) & (y < terr['north_m'] - m)
        if inside.sum() < 3:
            continue
        s_full = np.full(ticks, -1.); v_full = np.zeros(ticks)
        s_full[ka - r0:kb - r0 + 1] = np.where(inside, s_out, -1.); v_full[ka - r0:kb - r0 + 1] = np.where(inside, v_out, 0.)
        act = np.flatnonzero(s_full >= 0)
        out.append({'veh': v, 'points': np.column_stack((P, Z)), 's': s_full, 'v': v_full,
                    'interval': (round(act[0] * DT, 6), round(act[-1] * DT, 6)),
                    **({'lamps': lamp_events(sim, H, ka - r0, act[0] * DT, act[-1] * DT)} if getattr(sim, 'v3', False) else {})})
    for pk in getattr(sim, 'parked', ()):
        # parked vehicles: static trips for the whole clip (tracked targets; lamps off natively)
        class _P:
            pass
        veh = _P(); veh.model = pk['model']; veh.cls = pk['cls']; veh.L = pk['L']; veh.W = pk['W']; veh.parked = True
        t = np.array([math.cos(pk['heading']), math.sin(pk['heading'])]); c = np.asarray(pk['position'])
        P = np.array([c - t * 4., c, c + t * 4.])
        out.append({'veh': veh, 'points': np.column_stack((P, sampler(P))), 's': np.full(ticks, 4.), 'v': np.zeros(ticks),
                    'interval': (0., round((ticks - 1) * DT, 6)), 'parked': True, 'body_type': pk['body_type']})
    audit = audit_motion(sim, out)
    if getattr(sim, 'ped_crossings', None) is not None:
        audit['pedestrian_yield'] = audit_ped_yield(sim, out, duration)
        audit['passed'] = audit['passed'] and audit['pedestrian_yield']['passed']
    if scene.get('road_surfaces', {}).get('asphalt', {}).get('vertices'):
        audit['road_support'] = audit_support(scene, out)
        audit['passed'] = audit['passed'] and audit['road_support']['passed']
    return {'sim': sim, 'tracks': out, 'audit': audit, 'seed': seed, 'duration': duration, 'warmup': warmup, 'hour': hour,
            'density_scale': density_scale, 'catalog_sha256': catalog_sha, 'conv': conv, 'net': net}


def audit_ped_yield(sim, tracks, duration, grace=3.0):
    """Moving vehicles (>= 0.5 m/s) whose body overlaps a reserved crosswalk zone more than `grace` s after its window opened
    (vehicles that could not stop when the window began must have cleared by then)."""
    import shapely as _sh
    zones = [_ped_zone(c) for c in sim.ped_crossings]
    if not zones:
        return {'crossings': 0, 'passed': True}
    tree = _sh.STRtree(zones); viol = 0; ex = []; samples = 0; excused = 0
    for tr in tracks:
        if tr.get('parked'):
            continue
        P = tr['points'][:, :2]; S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        hl = tr['veh'].L / 2 * .9
        inside_prev = set()
        for k in np.flatnonzero(tr['s'] >= 0):
            t = k * DT; s0 = tr['s'][k]
            pts = np.array([[np.interp(np.clip(s0 + d, 0, S[-1]), S, P[:, 0]), np.interp(np.clip(s0 + d, 0, S[-1]), S, P[:, 1])] for d in (-hl, 0., hl)])
            inside = set(tree.query(_sh.points(pts), predicate='intersects')[1].tolist())
            for z in inside - inside_prev:      # zone entries only (a vehicle already standing on it is held by ped_stop)
                if tr['v'][k] < .5 or k == np.flatnonzero(tr['s'] >= 0)[0]:
                    continue
                samples += 1
                hit = [(t0, t1) for t0, t1 in sim.ped_windows[z] if t0 + grace <= t <= t1]
                if not hit:
                    continue
                # excusable: spawned after the window opened, or could not stop comfortably (3 m/s2) when it opened
                k0 = max(0, int(round(hit[0][0] / DT)))
                if getattr(tr['veh'], 'tick0', None) is not None and tr['veh'].tick0 > sim.recording_from + k0 - 1:
                    excused += 1; continue
                if k0 < k and tr['s'][k0] >= 0 and tr['v'][k0] ** 2 / 6. > (tr['s'][k] - tr['s'][k0]) - 2.:
                    excused += 1; continue
                viol += 1
                if len(ex) < 8:
                    ex.append([round(t, 1), tr['veh'].model, sim.ped_crossings[z]['id'], round(float(tr['v'][k]), 2)])
            inside_prev = inside
    in_rec = sum(1 for w in sim.ped_windows for t0, t1 in w if t1 > 0 and t0 < duration)
    return {'crossings': len(zones), 'windows_in_recording': in_rec, 'moving_zone_samples': samples, 'violations': viol, 'excused_could_not_stop_at_window_start': excused, 'examples_t_model_crossing_v': ex,
            'yield_ticks_at_crosswalk': int(sum(sim.ped_yield_ticks.values())), 'cannot_stop_events': sim.stats.get('ped_cannot_stop', 0),
            'passed': viol == 0, 'scope': f'10 Hz: rear/centre/front points of every vehicle vs reserved crosswalk zones; violation = a moving vehicle entering a zone later than {grace:g} s after its window opened (unless it could not stop when the window opened or entered the scene later)'}


def pedestrian_crossings_key(sim, duration):
    """Scene key pedestrian_crossings_v1 (dataset clock, windows overlapping [0, duration])."""
    rows = []
    for c in getattr(sim, 'ped_crossings', []):
        a = c['centre'] + c['normal'] * c['half_length']; b = c['centre'] - c['normal'] * c['half_length']
        rows.append({'id': c['id'], 'osm_node': c['osm_node'], 'marking': c['marking'], 'road_rank': c['rank'], 'width_m': c['width'],
                     'centreline_enu': [[round(float(x), 3) for x in a], [round(float(x), 3) for x in b]],
                     'yield_windows': [[t0, t1] for t0, t1 in c['windows'] if t1 > 0 and t0 < duration]})
    return {'version': 1, 'source': 'tools/lane_traffic_v1.py pedestrian_crossings (crowds v4)', 'clock': 'dataset seconds from recording start (same as lane_traffic_v1 / traffic_signals_v1)',
            'duration_s': duration, 'crossings': rows,
            'model': 'Unsignalised marked OSM crossings on traffic roads; seeded pedestrian yield windows (mean gap by road rank, walking time at 1.2 m/s + 3 s); '
                     'vehicles able to stop at <= 3 m/s2 stop 1 m before the crosswalk while a window is active or opens before they arrive',
            'demand_prior_mean_gap_s_by_rank': {str(k): v for k, v in PED_GAP_S.items()},
            'limitations': ['Pedestrian demand at each crossing is a prior (no counts); the crowd layer recruits nearby walkers to use each window',
                            'Unmarked crossings and junction corners without mapped crossings get no reservation (pedestrians gap-accept there)']}


TURN_DEG = 30.          # heading change over a connector that counts as a turn (indicator)
TURN_SIGNAL_M = 35.     # indicator on within this distance of the stop line / connector start
LC_LEAD_S = 2.0         # indicator on this long before a lane change starts (decided by MOBIL at the start tick)
SIGNAL_TAIL_S = 1.0     # self-cancelling after the manoeuvre


def _heading(link, s):
    a = link.point(max(0., s - .75)); b = link.point(min(link.length, s + .75))
    return math.atan2(b[1] - a[1], b[0] - a[0])


def lamp_events(sim, H, k0, t_first, t_last):
    """traffic v3 turn-signal intervals [t_on, t_off, 'left'|'right'] in dataset seconds, derived from the recorded
    10 Hz states: turns = connectors whose heading changes by more than TURN_DEG (on from TURN_SIGNAL_M before the
    connector, off SIGNAL_TAIL_S after it), lane changes = lateral transitions (on LC_LEAD_S before the transition, off
    when it completes). Side from geometry (ENU cross product), so it is independent of the driving convention."""
    links = sim.net.links; ev = []
    n = len(H); k = 0
    while k < n:
        lid = H[k][0]
        if lid >= 0 and links[lid].kind == 'connector':
            j = k
            while j + 1 < n and H[j + 1][0] == lid:
                j += 1
            c = links[lid]
            d = math.remainder(_heading(c, c.length) - _heading(c, 0.), math.tau)
            if abs(d) > math.radians(TURN_DEG):
                a = k
                while a - 1 >= 0 and H[a - 1][0] >= 0 and links[H[a - 1][0]].kind == 'lane' and                         links[H[a - 1][0]].length - H[a - 1][1] <= TURN_SIGNAL_M and (a == k or H[a - 1][0] == H[a][0]):
                    a -= 1
                ev.append([(k0 + a) * DT, (k0 + j) * DT + SIGNAL_TAIL_S, 'left' if d > 0 else 'right'])
            k = j + 1; continue
        if lid >= 0 and H[k][2] >= 0:
            j = k
            while j + 1 < n and H[j + 1][2] == H[k][2] and H[j + 1][0] == lid:
                j += 1
            new, old = links[lid], links[H[k][2]]
            s = H[k][1]; p = new.point(s); q = old.point(old.s_at_index(new.index_at(s)))
            h = _heading(new, s); side = math.cos(h) * (p[1] - q[1]) - math.sin(h) * (p[0] - q[0])
            if abs(side) > .3:
                ev.append([(k0 + k) * DT - LC_LEAD_S, (k0 + j) * DT + .3, 'left' if side > 0 else 'right'])
            k = j + 1; continue
        k += 1
    out = []
    for t0, t1, sd in sorted(ev):
        t0, t1 = max(t0, t_first), min(t1, t_last)
        if t1 - t0 < .3:
            continue
        if out and out[-1][2] == sd and t0 <= out[-1][1] + .5:
            out[-1][1] = max(out[-1][1], t1)
        else:
            out.append([t0, t1, sd])
    return [[round(a, 3), round(b, 3), sd] for a, b, sd in out]


def audit_motion(sim, tracks):
    """Body-overlap, kinematic and continuity checks on the published 10 Hz states."""
    ticks = len(tracks[0]['s']) if tracks else 0
    overlaps = 0; minor = 0; worst = 0.; max_acc = 0.; max_jump = 0.; reverse = 0; examples = []
    rects = []
    for tr in tracks:
        P = tr['points'][:, :2]; S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        act = tr['s'] >= 0; s = np.where(act, tr['s'], 0.)
        x = np.interp(s, S, P[:, 0]); y = np.interp(s, S, P[:, 1])
        x2 = np.interp(np.minimum(s + .5, S[-1]), S, P[:, 0]); y2 = np.interp(np.minimum(s + .5, S[-1]), S, P[:, 1])
        x1 = np.interp(np.maximum(s - .5, 0), S, P[:, 0]); y1 = np.interp(np.maximum(s - .5, 0), S, P[:, 1])
        h = np.arctan2(y2 - y1, x2 - x1)
        rects.append((x, y, h, tr['veh'].L, tr['veh'].W, act))
        both = act[1:] & act[:-1]
        ds = np.diff(tr['s'])[both]
        if len(ds):
            max_jump = max(max_jump, float(np.max(np.abs(ds))))
            reverse += int(np.sum(ds < -1e-6))
        acc = (np.diff(tr['v']) / DT)[both]
        max_acc = max(max_acc, float(np.max(np.abs(acc))) if len(acc) else 0.)
    from shapely.geometry import Polygon as P2
    for k in range(0, ticks, 2):
        boxes = []
        for ti, (x, y, h, L, W, act) in enumerate(rects):
            if not act[k]:
                continue
            c, s = math.cos(h[k]), math.sin(h[k]); f = np.array([c, s]); n = np.array([-s, c]); o = np.array([x[k], y[k]])
            hl, hw = L / 2 - .1, W / 2 - .1
            boxes.append((o, P2([o + f * hl + n * hw, o + f * hl - n * hw, o - f * hl - n * hw, o - f * hl + n * hw]), ti))
        cells = {}
        for i, (o, b, _) in enumerate(boxes):
            cells.setdefault((int(o[0] // 12), int(o[1] // 12)), []).append(i)
        for (cx, cy), idx in cells.items():
            cand = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in cells.get((cx + dx, cy + dy), [])]
            for i in idx:
                for j in cand:
                    if j <= i:
                        continue
                    if boxes[i][1].intersects(boxes[j][1]):
                        area = boxes[i][1].intersection(boxes[j][1]).area
                        if area > .05:
                            overlaps += 1
                            if len(examples) < 12:
                                examples.append([round(k * DT, 1), boxes[i][2], boxes[j][2], round(float(boxes[i][0][0]), 1), round(float(boxes[i][0][1]), 1), round(area, 3)])
                        if area > 1e-3:
                            minor += 1; worst = max(worst, area)
    return {'body_overlap_samples': overlaps, 'contact_samples_under_0p05m2': minor - overlaps, 'worst_overlap_m2': round(worst, 4), 'checked_every_s': 2 * DT,
            'max_step_distance_m': round(max_jump, 3), 'max_abs_accel_mps2': round(max_acc, 3),
            'reverse_steps': reverse, 'overlap_examples_t_track_track_x_y_m2': examples, 'stats': sim.stats, 'passed': overlaps == 0 and max_jump < 6.0 and reverse == 0,
            'scope': 'Oriented body boxes (bounding dimensions incl. mirrors, shrunk 10 cm) of every active vehicle pair at 5 Hz; overlap > 0.05 m2 fails; step distance bounds teleports'}


HELMET_RATE = {'southeast_asia': .9, 'south_asia': .65, 'east_africa': .55, 'africa': .55, 'latin_america': .8, 'middle_east': .8,
               'southern_africa': .85, 'default': .97}   # coarse helmet-wearing priors (rider), not survey counts
HELMET_RGB = [[.02, .02, .022], [.75, .76, .76], [.45, .03, .02], [.04, .1, .3], [.25, .26, .27], [.6, .45, .05], [.05, .2, .08]]


def v3_rows(sim, tracks, rows, seed):
    """traffic v3 vehicle-row extras: turn-signal intervals, steering-side mirroring, seated rider for two-wheelers."""
    from prepare_human_population_clip import appearance
    mirror = {m['id'] for ms in sim.mix.get('by_body', {}).values() for m in ms if m.get('mirror')}
    region = sim.mix.get('region', 'default')
    for row, tr in zip(rows, tracks):
        row['lamps'] = {'indicator': tr.get('lamps', []), 'reverse': [], 'hazard': []}
        if row['model_id'] in mirror:
            row['steering_mirror'] = True
        if row['class'] == 'motorcycle' and not row.get('parked'):   # parked two-wheelers stand without a rider
            ident = 'rider_' + row['id']
            look = appearance(ident, seed)
            h = int(hashlib.sha256(f'{seed}/{ident}/helmet'.encode()).hexdigest()[:8], 16)
            helmet = (h % 1000) / 1000. < HELMET_RATE.get(region, HELMET_RATE['default'])
            row['rider'] = {'id': ident, 'stature_m': round(look['stature_m'], 4), 'palette': look['palette'], 'helmet': helmet,
                            **({'helmet_rgb': HELMET_RGB[(h >> 10) % len(HELMET_RGB)]} if helmet else {}),
                            'source': 'tools/prepare_human_population_clip.appearance (seeded adult 1.55-1.90 m, palette) + regional helmet prior'}


def write_binary(result, name):
    sim, tracks, net = result['sim'], result['tracks'], result['net']
    ticks = len(tracks[0]['s'])
    buf = bytearray(struct.pack('<4sIIId', b'TTL1', 1, len(tracks), ticks, DT))
    for tr in tracks:
        P = tr['points']
        buf += struct.pack('<I', len(P))
        buf += np.ascontiguousarray(P, dtype='<f8').tobytes()
        buf += np.ascontiguousarray(np.column_stack((tr['s'], tr['v'])), dtype='<f8').tobytes()
    digest = hashlib.sha256(buf).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{name}_{digest[:12]}.bin'
    path.write_bytes(bytes(buf))
    body = {m['id']: m.get('body_type') for ms in getattr(sim, 'mix', {}).get('by_body', {}).values() for m in ms} if getattr(sim, 'mix', None) else {}
    vehicles = [{'id': f'vehicle_{i:04d}', 'model_id': tr['veh'].model, 'class': tr['veh'].cls, **({'body_type': body[tr['veh'].model]} if tr['veh'].model in body else {}), 'length_m': round(tr['veh'].L, 4),
                 'width_m': round(tr['veh'].W, 4), 'active_s': list(tr['interval']), **({'parked': True, 'body_type': tr['body_type']} if tr.get('parked') else {})}
                for i, tr in enumerate(tracks)]
    if getattr(sim, 'v3', False):
        v3_rows(sim, tracks, vehicles, result['seed'])
    signals = signal_heads(net, result['duration'])
    return {'version': 1, 'file': path.relative_to(ROOT).as_posix(), 'sha256': digest, 'format': 'TTL1 little endian: magic, uint32 version, uint32 vehicles, uint32 ticks, float64 dt; per vehicle uint32 n, n*(x,y,z) float64 ENU path, ticks*(s,v) float64 along that path; s < 0 = not in the scene (before entry/after exit)',
            'vehicle_count': len(tracks), 'ticks': ticks, 'dt_s': DT, 'duration_s': result['duration'], 'warmup_s': result['warmup'],
            'seed': result['seed'], 'hour': result['hour'], 'density_scale': result['density_scale'],
            'ground_catalog_sha256': result['catalog_sha256'], 'vehicles': vehicles, 'signals': signals,
            **({'ground_catalog': sim.mix['catalog'], 'vehicle_mix': {k: v for k, v in sim.mix.items() if k not in ('by_body',)}} if getattr(sim, 'mix', None) else {}),
            'audit': result['audit'],
            'model': 'IDM car following, MOBIL lane changes, fixed-time signals with permissive turns, stop/yield/all-way-stop and priority gap acceptance, conflict-zone reservations; open boundary with seeded Poisson arrivals at extract-edge entries and exits',
            'limitations': ['Synthetic demand and turning shares; no calibrated counts or OD matrix',
                            'Signal plans and offsets are inferred (two/three-phase fixed time), not measured controller programs',
                            'Pedestrian interaction only through scheduled yield windows at unsignalised marked crossings (pedestrian_crossings_v1); no cyclists, parking manoeuvres, U-turns or emergency vehicles',
                            'Kinematic path following: no tyre/suspension dynamics']}


def signal_timelines(net, duration, epoch=SIGNAL_EPOCH_S):
    """Scene key traffic_signals_v1: controller groups and pedestrian WALK phases on the dataset clock."""
    from lane_network_v1 import arclen, normals, resample, smooth
    far = 'left' if net.side == 'right' else 'right'
    controllers = []

    def timeline(fn):
        out, last, t = [], None, 0.
        while t <= duration + 1e-9:
            st = fn(epoch + t)
            if st != last:
                out.append([round(t, 2), st]); last = st
            t = round(t + .1, 10)
        return out
    for cid in net.signals:
        c = net.clusters[cid]; sig = c['signal']
        groups = {}
        for key, ax in sig['axis'].items():
            groups.setdefault(ax, []).append(key)
        group_rows = []
        for ax, keys in sorted(groups.items()):
            k0 = keys[0]
            group_rows.append({'id': f'{cid}:{ax}', 'axis': ax, 'approaches': sorted(keys),
                               'through': timeline(lambda t, k=k0: {'Gp': 'G'}.get(net.signal_state(cid, k, 'through', t), net.signal_state(cid, k, 'through', t))),
                               f'{far}_turn': timeline(lambda t, k=k0: net.signal_state(cid, k, far, t))})
        crossings = []
        for e, end in c['ends']:
            key = f'{e}{end}'
            if key not in sig['axis'] or not net._crosswalk(net.edges[e], c):
                continue
            ax = sig['axis'][key]; other = [a for a in groups if a != ax]
            ed = net.edges[e]
            full = smooth(resample(ed['pts'], 1.)); fs = arclen(full); fn, _ = normals(full)
            st = (fs[-1] - ed['setback']['b'] + 2.5) if end == 'b' else (ed['setback']['a'] - 2.5)
            st = float(np.clip(st, 0, fs[-1]))
            p = np.array([np.interp(st, fs, full[:, 0]), np.interp(st, fs, full[:, 1])])
            n = np.array([np.interp(st, fs, fn[:, 0]), np.interp(st, fs, fn[:, 1])]); n /= max(np.linalg.norm(n), 1e-9)
            half = ed['width'] / 2
            if other:
                okey = groups[other[0]][0]

                def walk(t, okey=okey):
                    # pedestrians cross this arm while the parallel (other-axis) through movement has green;
                    # WALK for the first part of that green, then flashing DON'T WALK through green + yellow
                    s = net.signal_state(cid, okey, 'through', t)
                    if s in ('G', 'Gp'):
                        return 'WALK' if net.signal_state(cid, okey, 'through', t + 7.) in ('G', 'Gp') else 'FLASHING_DONT_WALK'
                    return 'FLASHING_DONT_WALK' if s == 'Y' else 'DONT_WALK'
                phases = timeline(walk)
            else:
                phases = [[0., 'DONT_WALK']]
            crossings.append({'id': f'{cid}:{key}', 'approach': key, 'width_m': net.crosswalk_depth,
                              'centreline_enu': [[round(float(v), 3) for v in p - n * half], [round(float(v), 3) for v in p + n * half]],
                              'pedestrian': phases})
        controllers.append({'id': cid, 'position_enu': [round(float(x), 3) for x in c['position']], 'cycle_s': sig['cycle_s'],
                            'offset_s': sig['offset_s'], 'phases': sig['phases'], 'groups': group_rows, 'crosswalks': crossings})
    return {'version': 1, 'source': 'tools/lane_traffic_v1.py (lanes_v1 network)', 'clock': 'dataset seconds from recording start (t = 0); identical to lane_traffic_v1 and native signal heads',
            'duration_s': duration, 'vehicle_states': 'R / Y / G; far-side turns use Gp for permissive (yield) green',
            'pedestrian_states': 'WALK / FLASHING_DONT_WALK / DONT_WALK; WALK while the parallel through movement is green, flashing from 7 s before its green ends',
            'state_encoding': 'Each timeline is [[t_s, state], ...]: the state holds from t_s until the next entry',
            'controllers': controllers}


SIGNAL_STYLES = {
    # mount, head orientation, housing / backplate / border linear RGB (border None = no backplate). Coarse regional
    # priors for the dominant installation type (US: span/mast arms with vertical heads; Japan/Korea: horizontal heads
    # on arms; elsewhere: kerb posts with black housings and white-bordered backplates, cantilever over wide roads).
    'mast_arm': {'mount': 'mast_arm', 'orientation': 'vertical', 'housing_rgb': [.42, .3, .015], 'backplate_rgb': [.012, .012, .013], 'border_rgb': [.5, .36, .02]},
    'horizontal': {'mount': 'mast_arm', 'orientation': 'horizontal', 'housing_rgb': [.3, .31, .32], 'backplate_rgb': None, 'border_rgb': None},
    'post': {'mount': 'post', 'orientation': 'vertical', 'housing_rgb': [.018, .019, .02], 'backplate_rgb': [.012, .012, .013], 'border_rgb': [.62, .62, .6]},
}
STYLE_BY_REGION = {'US_CA': 'mast_arm', 'US': 'mast_arm', 'CA': 'mast_arm', 'MX': 'mast_arm', 'JP': 'horizontal', 'KR': 'horizontal'}


def signal_style(conv):
    key = STYLE_BY_REGION.get(conv.get('region_code'), 'post')
    return dict(SIGNAL_STYLES[key], style=key, source='tools/lane_traffic_v1.py SIGNAL_STYLES by lanes_v1 region_code (documented prior)')


def signal_heads(net, duration, epoch=SIGNAL_EPOCH_S):
    """Signal head positions and state timelines (0=R,1=Y,2=G for the through movement) for the native visuals."""
    heads = []
    style = signal_style(net.conv)
    for cid in net.signals:
        c = net.clusters[cid]
        for e, end in c['ends']:
            lanes = net._approach_lanes(e, end, True)
            if not lanes:
                continue
            kerb = lanes[-1] if net.side == 'right' else lanes[0]
            p = kerb.p[-1]; d = kerb.heading(kerb.length)
            n = np.array([d[1], -d[0]]) if net.side == 'right' else np.array([-d[1], d[0]])
            pos = p + n * (kerb.width / 2 + 1.2) + d * .5
            key = f'{e}{end}'
            states = []; last = None
            t = 0.
            while t <= duration + 1e-9:
                st = net.signal_state(cid, key, 'through', epoch + t)
                code = {'R': 0, 'Y': 1, 'G': 2, 'Gp': 2}[st]
                if code != last:
                    states.append([round(t, 2), code]); last = code
                t += .1
            far_lanes = [l for l in lanes if l.allowed and l.allowed == {'left' if net.side == 'right' else 'right'}]
            arm = -n
            heads.append({'cluster': cid, 'approach': key, 'group': f"{cid}:{c['signal']['axis'].get(key, 0)}",
                          'arm_enu': [round(float(arm[0]), 4), round(float(arm[1]), 4)],
                          'position': [round(float(pos[0]), 3), round(float(pos[1]), 3)],
                          'facing_enu': [round(float(-d[0]), 4), round(float(-d[1]), 4)], 'states': states,
                          'span_m': round(float(sum(l.width for l in lanes)), 2), 'protected_turn_lanes': len(far_lanes),
                          'lanes': len(lanes), 'style': style})
    return heads


class AsphaltSampler:
    """Height of the rendered asphalt triangles (same mesh the native RoadSurface uses for vehicle support)."""

    def __init__(self, mesh, cell=4.):
        self.v = np.asarray(mesh['vertices'], dtype=float); self.f = np.asarray(mesh['triangles'], dtype=np.int64).reshape(-1, 3)
        self.cell = cell; self.grid = {}
        tri = self.v[self.f]
        lo = np.floor(tri[:, :, :2].min(axis=1) / cell).astype(int); hi = np.floor(tri[:, :, :2].max(axis=1) / cell).astype(int)
        for i, (a, b) in enumerate(zip(lo, hi)):
            for x in range(a[0], b[0] + 1):
                for y in range(a[1], b[1] + 1):
                    self.grid.setdefault((x, y), []).append(i)

    def at(self, x, y, zref):
        best = None
        for i in self.grid.get((int(math.floor(x / self.cell)), int(math.floor(y / self.cell))), ()):
            a, b, c = self.v[self.f[i]]
            det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(det) < 1e-12:
                continue
            u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / det
            w = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / det
            if u < -1e-8 or w < -1e-8 or u + w > 1 + 1e-8:
                continue
            z = a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2])
            if best is None or abs(z - zref) < abs(best - zref):
                best = z
        return best


def audit_support(scene, tracks, every=5, limit=.2):
    """Mirror of the native sampled road-plane support (GroundVehicleSupport.h): 4 inset footprint points must lie
    on asphalt and fit a plane within `limit` metres. Returns counts and worst cases."""
    sampler = AsphaltSampler(scene['road_surfaces']['asphalt'])
    bad = []; checked = 0; worst = 0.
    for idx, tr in enumerate(tracks):
        P = tr['points']; S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
        L, W = tr['veh'].L, tr['veh'].W
        hx, hy = L * .32, W * .35
        for k in range(0, len(tr['s']), every):
            s = tr['s'][k]
            if s < 0:
                continue
            x = np.interp(s, S, P[:, 0]); y = np.interp(s, S, P[:, 1]); z = np.interp(s, S, P[:, 2])
            x2 = np.interp(min(s + .5, S[-1]), S, P[:, 0]); y2 = np.interp(min(s + .5, S[-1]), S, P[:, 1])
            x1 = np.interp(max(s - .5, 0), S, P[:, 0]); y1 = np.interp(max(s - .5, 0), S, P[:, 1])
            h = math.atan2(y2 - y1, x2 - x1); f = np.array([math.cos(h), math.sin(h)]); n = np.array([-f[1], f[0]])
            hs = []
            for ox, oy in ((hx, hy), (hx, -hy), (-hx, -hy), (-hx, hy)):
                q = np.array([x, y]) + f * ox + n * oy
                hs.append(sampler.at(q[0], q[1], z))
            checked += 1
            if any(v is None for v in hs):
                bad.append((idx, round(k * DT, 2), round(float(x), 1), round(float(y), 1), 'off_asphalt')); continue
            twist = abs(hs[0] - hs[1] + hs[2] - hs[3]) / 2
            worst = max(worst, twist)
            if twist >= limit * .95:
                bad.append((idx, round(k * DT, 2), round(float(x), 1), round(float(y), 1), round(twist, 3)))
    return {'checked_samples': checked, 'failed_samples': len(bad), 'worst_twist_m': round(worst, 3), 'examples': bad[:12],
            'passed': not bad, 'scope': f'Every {every * DT:.1f} s: inset footprint (0.32 L, 0.35 W) on rendered asphalt; plane twist < 95% of the native {limit} m limit'}
