"""MIT. Lane-level road network from scene roads + preserved OSM nodes (signals, stops, crossings).

Pipeline (all ENU metres, deterministic):
  1. Traffic-eligible roads -> node incidence -> edges (chains between junction / transition / end nodes).
  2. Junction nodes closer than a width-aware join distance form one cluster (dual carriageways, offsets).
  3. Each edge end is set back from its cluster until its carriageway clears every other corridor; lanes
     are parallel offsets of the smoothed centreline (index-aligned, so lane changes map exactly).
  4. Movements (through/left/right; no U-turns) per approach, lane assignment from turn:lanes or regional
     defaults, cubic connectors through the junction, geometric conflict zones between connectors.
  5. Control per cluster: OSM traffic_signals -> two/three-phase fixed-time plan with seeded offsets;
     otherwise priority by road class (stop/yield prior per region, all-way stop for equal US classes).
No surveyed lane geometry exists in OSM; everything here is an explicit, documented inference.
"""
import hashlib
import math
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from lane_model_v1 import (lane_layout, lane_offsets, traffic_eligible, default_turns, turn_angle, movement_kind,
                           CLASS_RANK)

KEY = 100.  # node key resolution (1 cm)


def _key(p):
    return (round(p[0] * KEY), round(p[1] * KEY))


def resample(points, step=1.0):
    p = np.asarray(points, dtype=float)[:, :2]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-3]
    p = p[keep]
    if len(p) < 2:
        return p
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(2, int(math.ceil(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.column_stack((np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])))


def smooth(p, passes=3):
    p = p.copy()
    for _ in range(passes):
        if len(p) < 3:
            break
        p[1:-1] = p[:-2] * .25 + p[1:-1] * .5 + p[2:] * .25
    return p


def normals(p):
    d = np.zeros_like(p)
    d[1:-1] = p[2:] - p[:-2]
    d[0] = p[1] - p[0]
    d[-1] = p[-1] - p[-2]
    n = np.linalg.norm(d, axis=1)
    for i in np.flatnonzero(n < 1e-6):            # repeated points: borrow the nearest valid direction
        j = np.flatnonzero(n >= 1e-6)
        if len(j):
            d[i] = d[j[np.argmin(np.abs(j - i))]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.column_stack((d[:, 1], -d[:, 0])), d   # right normal, tangent


def arclen(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def curvature_speed(p, legal, lateral=2.0):
    """Per-point speed limit from local curvature (3-point circle), lateral acceleration bound."""
    v = np.full(len(p), float(legal))
    if len(p) >= 3:
        a, b, c = p[:-2], p[1:-1], p[2:]
        ab = np.linalg.norm(b - a, axis=1); bc = np.linalg.norm(c - b, axis=1); ca = np.linalg.norm(a - c, axis=1)
        area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        k = 2 * area2 / np.maximum(ab * bc * ca, 1e-9)
        v[1:-1] = np.minimum(legal, np.sqrt(lateral / np.maximum(k, 1e-6)))
        v[0] = v[1]; v[-1] = v[-2]
    return v


class Link:
    """A drivable lane or junction connector; vehicles move along `p` with arc length `s`."""
    __slots__ = ('id', 'kind', 'p', 's', 'length', 'vmax', 'width', 'edge', 'direction', 'index', 'lanes_side',
                 'next', 'left', 'right', 'cluster', 'movement', 'from_link', 'to_link', 'idx', 'min_radius',
                 'allowed', 'approach', 'conflicts', 'stop_control', 'signal_group', 'siblings', 'end_cluster', 'rank',
                 'start_cluster', 'tags_class', 'wide_conflicts')

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))
        if self.next is None:
            self.next = []
        if self.conflicts is None:
            self.conflicts = []
        if self.wide_conflicts is None:
            self.wide_conflicts = []

    def point(self, s):
        s = min(max(s, 0.), self.length)
        return np.array([np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])])

    def heading(self, s):
        i = int(np.clip(np.searchsorted(self.s, s), 1, len(self.s) - 1))
        d = self.p[i] - self.p[i - 1]
        return d / max(np.linalg.norm(d), 1e-9)

    def speed_at(self, s):
        return float(np.interp(s, self.s, self.vmax))

    def index_at(self, s):
        return float(np.interp(s, self.s, self.idx))

    def s_at_index(self, i):
        if self.idx[0] > self.idx[-1]:
            return float(np.interp(i, self.idx[::-1], self.s[::-1]))
        return float(np.interp(i, self.idx, self.s))


def osm_nodes(scene):
    """Traffic-control nodes from the preserved OSM XML, in scene ENU metres."""
    from prepare_scene import local_point
    src = scene.get('source', {})
    path = Path(src.get('raw_file', ''))
    result = {'signals': [], 'stops': [], 'give_way': [], 'crossings': []}
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']

    def add(node_id, lat, lon, tags):
        hw = tags.get('highway')
        e, n, _ = local_point(lat, lon, lat0, lon0)
        item = {'id': node_id, 'position': [e, n], 'tags': tags}
        if hw == 'traffic_signals':
            result['signals'].append(item)
        elif hw == 'stop':
            result['stops'].append(item)
        elif hw == 'give_way':
            result['give_way'].append(item)
        if hw == 'crossing' or (hw == 'traffic_signals' and tags.get('crossing')):
            result['crossings'].append(item)
    if not path.is_file():
        from osm_controls_v1 import load
        stored = load(scene)
        if stored is None:
            result['error'] = 'raw OSM unavailable and no data/osm_controls_v1 extract (run tools/osm_controls_v1.py)'
            return result
        for node in stored['nodes']:
            add(node['id'], node['lat'], node['lon'], node['tags'])
        result['source'] = {k: stored[k] for k in ('fetched_utc', 'osm_base_timestamp', 'payload_sha256', 'license', 'attribution')}
        return result
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != src.get('raw_sha256'):
        result['error'] = 'raw OSM checksum mismatch'
        return result
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        result['error'] = 'raw OSM is not XML'
        return result
    for node in root.iter('node'):
        tags = {t.get('k'): t.get('v') for t in node.findall('tag')}
        if not tags.get('highway') and 'crossing' not in tags:
            continue
        add(node.get('id'), float(node.get('lat')), float(node.get('lon')), tags)
    result['source'] = {'raw_sha256': src.get('raw_sha256')}
    return result


class Network:
    def __init__(self, scene, conv, seed=1, building_clearance=True):
        self.scene, self.conv, self.seed = scene, conv, seed
        self.side = conv['driving_side']
        self.links = []
        self.clusters = {}
        self.edges = []
        self.audit = {}
        self.osm = osm_nodes(scene)
        self._build_edges()
        self._cluster()
        self._controls()
        self._setbacks()
        self._lanes()
        self._connectors(building_clearance)
        self._conflicts()
        self._signal_plans()
        self._reachability()

    # ------------------------------------------------------------------ topology
    def _build_edges(self):
        roads = [r for r in self.scene['roads'] if traffic_eligible(r) and len(r['points']) >= 2]
        self.roads = roads
        incidence = defaultdict(int)
        for r in roads:
            keys = [_key(p) for p in r['points']]
            for i, k in enumerate(keys):
                incidence[k] += 1 if i in (0, len(keys) - 1) else 2
        self.incidence = incidence
        layouts = {r['id']: lane_layout(r, self.conv) for r in roads}
        self.layouts = layouts
        # Split each road at nodes whose incidence != 2 (junctions/ends). Degree-2 joins between
        # different ways are merged when their lane configuration matches, else kept as transitions.
        pieces = []
        for r in roads:
            pts = [p[:2] for p in r['points']]
            keys = [_key(p) for p in pts]
            start = 0
            for i in range(1, len(pts)):
                if i == len(pts) - 1 or incidence[keys[i]] != 2:
                    seg = pts[start:i + 1]
                    if len(seg) >= 2:
                        pieces.append({'road': r, 'pts': [list(map(float, q)) for q in seg], 'a': keys[start], 'b': keys[i]})
                    start = i
        # Merge chains through degree-2 nodes that join two pieces with the same configuration.
        def config(piece, reverse):
            L = layouts[piece['road']['id']]
            f, b = (L['backward'], L['forward']) if reverse else (L['forward'], L['backward'])
            return (L['oneway'], f, b, L['centre'], round(piece['road']['width_m'], 1), L['class'])
        ends = defaultdict(list)
        for i, pc in enumerate(pieces):
            ends[pc['a']].append(i); ends[pc['b']].append(i)
        used = [False] * len(pieces)
        edges = []
        for i, pc in enumerate(pieces):
            if used[i]:
                continue
            used[i] = True
            chain = [(i, False)]
            # extend forward from b
            for direction in (1, -1):
                while True:
                    j, rev = chain[-1] if direction == 1 else chain[0]
                    piece = pieces[j]
                    node = (piece['a'] if rev else piece['b']) if direction == 1 else (piece['b'] if rev else piece['a'])
                    if incidence[node] != 2 or len(ends[node]) != 2:
                        break
                    k = ends[node][0] if ends[node][1] == j else ends[node][1]
                    if used[k] or k == j:
                        break
                    other = pieces[k]
                    # orientation of `other` continuing the chain
                    if direction == 1:
                        orev = other['b'] == node and other['a'] != node
                    else:
                        orev = other['a'] == node and other['b'] != node
                    ref_rev = chain[0][1]
                    base = config(pieces[chain[0][0]], ref_rev)
                    if config(other, orev) != base:
                        break
                    L = layouts[other['road']['id']]
                    if L['oneway'] and orev:
                        break
                    used[k] = True
                    if direction == 1:
                        chain.append((k, orev))
                    else:
                        chain.insert(0, (k, orev))
            pts = []
            roads_in = []
            for j, rev in chain:
                seg = pieces[j]['pts'][::-1] if rev else pieces[j]['pts']
                pts.extend(seg if not pts else seg[1:])
                roads_in.append((pieces[j]['road'], rev))
            first_road, first_rev = roads_in[0]
            L = dict(layouts[first_road['id']])
            if first_rev:   # chain runs against the stored direction of its first road
                L['forward'], L['backward'] = L['backward'], L['forward']
                L['turn_forward'], L['turn_backward'] = L['turn_backward'], L['turn_forward']
                L['left_strip_m'], L['right_strip_m'] = L['right_strip_m'], L['left_strip_m']
            # Turn lanes only describe the approach at the far end of the *last* road of the chain.
            last_road, last_rev = roads_in[-1]
            LL = layouts[last_road['id']]
            L['turn_forward'] = (LL['turn_backward'] if last_rev else LL['turn_forward'])
            fr, frv = roads_in[0]
            LF = layouts[fr['id']]
            L['turn_backward'] = (LF['turn_forward'] if frv else LF['turn_backward'])
            if L['turn_forward'] is not None and len(L['turn_forward']) != L['forward']:
                L['turn_forward'] = None
            if L['turn_backward'] is not None and len(L['turn_backward']) != L['backward']:
                L['turn_backward'] = None
            speeds_f, speeds_b = [], []
            for road, rev in roads_in:
                tr = road.get('traffic', {})
                vf = tr.get('forward', {}).get('desired_speed_mps', road.get('speed_mps', 11.))
                vb = tr.get('backward', {}).get('desired_speed_mps', vf)
                speeds_f.append(vb if rev else vf); speeds_b.append(vf if rev else vb)
            key_a, key_b = _key(pts[0]), _key(pts[-1])
            edges.append({'id': len(edges), 'pts': np.array(pts), 'roads': [r['id'] for r, _ in roads_in], 'layout': L,
                          'width': first_road['width_m'], 'a': key_a, 'b': key_b, 'tags': first_road.get('tags', {}),
                          'speed_f': min(speeds_f), 'speed_b': min(speeds_b), 'rank': L['rank']})
        self.edges = [e for e in edges if np.linalg.norm(e['pts'][-1] - e['pts'][0]) > .5 or len(e['pts']) > 2]
        for i, e in enumerate(self.edges):
            e['id'] = i
            e['length'] = float(arclen(e['pts'])[-1])

    def _cluster(self):
        node_edges = defaultdict(list)
        for e in self.edges:
            node_edges[e['a']].append((e['id'], 'a'))
            node_edges[e['b']].append((e['id'], 'b'))
        self.node_edges = node_edges
        parent = {k: k for k in node_edges}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        junction = {k for k, v in node_edges.items() if len(v) >= 3}
        widths = {k: max(self.edges[i]['width'] for i, _ in v) for k, v in node_edges.items()}
        for e in self.edges:
            if e['a'] in junction and e['b'] in junction and e['a'] != e['b']:
                join = max(14., .5 * (widths[e['a']] + widths[e['b']]) + 5.)
                if e['length'] < join:
                    parent[find(e['a'])] = find(e['b'])
        clusters = defaultdict(list)
        for k in node_edges:
            clusters[find(k)].append(k)
        self.node_cluster = {}
        for root, nodes in clusters.items():
            cid = len(self.clusters)
            pos = np.mean([np.array(n) / KEY for n in nodes], axis=0)
            degree = sum(len(node_edges[n]) for n in nodes)
            internal = [e['id'] for e in self.edges if e['a'] in nodes and e['b'] in nodes]
            kind = 'junction' if any(n in junction for n in nodes) else ('end' if degree == 1 else 'transition')
            self.clusters[cid] = {'id': cid, 'nodes': nodes, 'position': pos.tolist(), 'internal': internal, 'kind': kind,
                                  'ends': []}
            for n in nodes:
                self.node_cluster[n] = cid
        internal_set = {i for c in self.clusters.values() for i in c['internal']}
        for e in self.edges:
            e['internal'] = e['id'] in internal_set
            e['ca'], e['cb'] = self.node_cluster[e['a']], self.node_cluster[e['b']]
            if not e['internal']:
                self.clusters[e['ca']]['ends'].append((e['id'], 'a'))
                self.clusters[e['cb']]['ends'].append((e['id'], 'b'))
        for c in self.clusters.values():
            if c['kind'] == 'transition' and len(c['ends']) != 2:
                c['kind'] = 'junction'
            if c['kind'] == 'junction' and len(c['ends']) <= 1:
                c['kind'] = 'end'

    def _end_dir(self, e, end):
        """Unit vector at an edge end pointing *into* the edge (away from the cluster)."""
        p = e['pts'] if end == 'a' else e['pts'][::-1]
        s = arclen(p)
        q = np.array([np.interp(min(8., s[-1]), s, p[:, 0]), np.interp(min(8., s[-1]), s, p[:, 1])])
        d = q - p[0]
        return d / max(np.linalg.norm(d), 1e-9)

    # ------------------------------------------------------------------ control
    def _controls(self):
        signals = [np.array(s['position']) for s in self.osm.get('signals', [])]
        stops = [np.array(s['position']) for s in self.osm.get('stops', [])]
        gives = [np.array(s['position']) for s in self.osm.get('give_way', [])]
        junctions = [c for c in self.clusters.values() if c['kind'] == 'junction']
        cpos = np.array([c['position'] for c in junctions]) if junctions else np.zeros((0, 2))
        for c in self.clusters.values():
            c['signalized'] = False; c['stop_nodes'] = []; c['yield_nodes'] = []
        self.audit['osm_signal_nodes'] = len(signals)
        assigned = 0
        for p in signals:
            if not len(cpos):
                break
            d = np.linalg.norm(cpos - p, axis=1); i = int(np.argmin(d))
            radius = 12 + max(self.edges[e]['width'] for e, _ in junctions[i]['ends']) * .5 + 15
            if d[i] < radius:
                junctions[i]['signalized'] = True; assigned += 1
        self.audit['osm_signal_nodes_assigned'] = assigned
        for group, field in ((stops, 'stop_nodes'), (gives, 'yield_nodes')):
            for p in group:
                if not len(cpos):
                    break
                d = np.linalg.norm(cpos - p, axis=1); i = int(np.argmin(d))
                if d[i] < 30:
                    junctions[i][field].append(p.tolist())
        # Approach control (per edge end): 'signal', 'stop', 'yield', 'priority'
        for c in junctions:
            ends = c['ends']
            ranks = {(e, end): self.edges[e]['rank'] for e, end in ends}
            dirs = {k: self._end_dir(self.edges[k[0]], k[1]) for k in ends}
            # Major road: the pair of approaches with the highest (lower rank, straightness).
            best = None
            for a in ends:
                for b in ends:
                    if a < b:
                        straight = -float(np.dot(dirs[a], dirs[b]))
                        score = (min(ranks[a], ranks[b]), max(ranks[a], ranks[b]), straight)
                        if straight > .5 and (best is None or score > best[0]):
                            best = (score, a, b)
            major = set(best[1:]) if best else {max(ends, key=lambda k: ranks[k])}
            equal = len(set(ranks.values())) == 1
            control = {}
            if c['signalized']:
                for k in ends:
                    control[k] = 'signal'
            elif equal and len(ends) >= 4 and self.conv['all_way_stop_prior'] and ranks[ends[0]] <= CLASS_RANK['tertiary']:
                for k in ends:
                    control[k] = 'stop'
                c['all_way'] = True
            elif equal and len(ends) >= 4:
                for k in ends:
                    control[k] = 'priority_near'    # uncontrolled: yield to the near-side approach
            else:
                for k in ends:
                    control[k] = 'priority' if k in major else self.conv['minor_control_prior']
            # Roundabouts: circulating traffic has priority (also where entries are signalised); entries give way.
            ring = {k for k in ends if self.edges[k[0]]['tags'].get('junction') in ('roundabout', 'circular')}
            if ring and len(ring) < len(ends):
                for k in ends:
                    if k in ring:
                        control[k] = 'priority'
                    elif control[k] != 'signal':
                        control[k] = 'yield'
            # OSM explicit stop/give-way nodes on an approach override the inference
            for k in ends:
                if c['signalized']:
                    break
                e = self.edges[k[0]]
                p0 = e['pts'][0] if k[1] == 'a' else e['pts'][-1]
                for q in c['stop_nodes']:
                    if np.linalg.norm(np.array(q) - p0) < 30 and self._near_edge(e, q, k[1]):
                        control[k] = 'stop'
                for q in c['yield_nodes']:
                    if np.linalg.norm(np.array(q) - p0) < 30 and self._near_edge(e, q, k[1]):
                        control[k] = 'yield'
            c['control'] = {f'{e}{end}': v for (e, end), v in control.items()}

    def _near_edge(self, e, q, end):
        line = LineString(e['pts'])
        return line.distance(Point(q)) < 3.

    def _incoming_lanes(self, e, end):
        L = e['layout']
        return L['forward'] if end == 'b' else L['backward']

    def _outgoing_lanes(self, e, end):
        L = e['layout']
        return L['forward'] if end == 'a' else L['backward']

    # ------------------------------------------------------------------ geometry
    def _setbacks(self):
        crosswalk_space = 4.6
        self.crosswalk_depth = 3.0
        for e in self.edges:
            e['setback'] = {'a': 0., 'b': 0.}
        for c in self.clusters.values():
            if c['kind'] == 'end':
                continue
            if c['kind'] == 'transition':
                (e1, n1), (e2, n2) = c['ends'][:2]
                counts = {self._incoming_lanes(self.edges[e1], n1) + self._outgoing_lanes(self.edges[e1], n1),
                          self._incoming_lanes(self.edges[e2], n2) + self._outgoing_lanes(self.edges[e2], n2)}
                widths = {round(self.edges[e1]['width'], 1), round(self.edges[e2]['width'], 1)}
                taper = 22. if len(counts) > 1 or len(widths) > 1 else 6.   # lane add/drop needs a real taper
                for e, end in c['ends']:
                    self.edges[e]['setback'][end] = min(taper, self.edges[e]['length'] * .3)
                continue
            corridors = {}
            for e, end in c['ends']:
                ed = self.edges[e]
                p = ed['pts'] if end == 'a' else ed['pts'][::-1]
                s = arclen(p)
                cut = p[s <= 60] if s[-1] > 60 else p
                if len(cut) < 2:
                    cut = p[:2]
                corridors[(e, end)] = LineString(cut).buffer(ed['width'] / 2 + 1.0, cap_style='flat')
            internal = [LineString(self.edges[i]['pts']).buffer(self.edges[i]['width'] / 2 + 1.0) for i in c['internal']]
            pts_cluster = [np.array(n) / KEY for n in c['nodes']]
            for e, end in c['ends']:
                ed = self.edges[e]
                others = unary_union([v for k, v in corridors.items() if k != (e, end)] + internal)
                p = ed['pts'] if end == 'a' else ed['pts'][::-1]
                s = arclen(p)
                half = ed['width'] / 2
                limit = min(40., ed['length'] * .45)
                setback = limit
                pr = resample(p, .5); sr = arclen(pr); nr, _ = normals(pr)
                for i in range(len(pr)):
                    if sr[i] > limit:
                        break
                    seg = LineString([pr[i] - nr[i] * half, pr[i] + nr[i] * half])
                    if others.is_empty or not seg.intersects(others):
                        setback = float(sr[i]); break
                ctl = c['control'].get(f'{e}{end}', 'priority')
                if ctl in ('signal', 'stop') or (ctl == 'yield' and self.conv['centre_colour'] == 'yellow'):
                    setback += crosswalk_space if self._crosswalk(ed, c) else 1.0
                else:
                    setback += 1.0
                # short links between junctions (roundabout rings, offset crossings) must keep a drivable lane
                ed['setback'][end] = min(setback, ed['length'] * .45, max(1., (ed['length'] - 5.) / 2))

    def _crosswalk(self, e, c):
        """Marked crosswalks at signalised/stop-controlled urban approaches with attached sidewalks."""
        if e['layout']['class'] in ('motorway', 'trunk', 'motorway_link', 'trunk_link'):
            return False
        if not c.get('signalized'):
            # unsignalised: only where OSM maps a marked crossing on this approach (no blanket paint at every corner)
            if not hasattr(self, '_marked_crossings'):
                self._marked_crossings = [np.array(n['position']) for n in self.osm.get('crossings', [])
                                          if n['tags'].get('crossing') in ('zebra', 'marked', 'uncontrolled', 'traffic_signals')
                                          or n['tags'].get('crossing:markings') not in (None, 'no')]
            end_pts = [e['pts'][0], e['pts'][-1]]
            near = [q for q in self._marked_crossings if min(np.linalg.norm(q - p) for p in end_pts) < 25
                    and LineString(e['pts']).distance(Point(q)) < 2.]
            if not near:
                return False
        tags = e['tags']
        if tags.get('sidewalk') in ('no', 'none', 'separate') and tags.get('sidewalk:both') in (None, 'no', 'separate'):
            return False
        return True

    def _lanes(self):
        conv = self.conv
        self.edge_lanes = {}
        for e in self.edges:
            if e['internal']:
                continue
            L = e['layout']
            sa, sb = e['setback']['a'], e['setback']['b']
            if e['length'] - sa - sb < 4.:
                e['too_short'] = True
                continue
            centre = smooth(resample(e['pts'], 1.0))
            s = arclen(centre)
            keep = (s >= sa - 1e-6) & (s <= s[-1] - sb + 1e-6)
            # exact trimmed endpoints
            t = np.r_[sa, s[keep], s[-1] - sb]
            t = np.unique(np.clip(t, sa, s[-1] - sb))
            t = t[np.r_[True, np.diff(t) > .25]]          # no near-duplicate stations (degenerate normals)
            if t[-1] < s[-1] - sb - 1e-6:
                t[-1] = s[-1] - sb
            c = np.column_stack((np.interp(t, s, centre[:, 0]), np.interp(t, s, centre[:, 1])))
            nrm, tan = normals(c)
            offs = lane_offsets(L, e['width'], conv)
            e['lane_offsets'] = offs
            e['centre'] = c
            e['station'] = t
            lanes = {'forward': [], 'backward': []}
            for direction in ('forward', 'backward'):
                turns = L['turn_forward'] if direction == 'forward' else L['turn_backward']
                legal = e['speed_f'] if direction == 'forward' else e['speed_b']
                for i, (off, w) in enumerate(offs[direction]):
                    p = c + nrm * off
                    idx = np.arange(len(p), dtype=float)
                    if direction == 'backward':
                        p = p[::-1]; idx = idx[::-1].copy()
                    link = Link(id=len(self.links), kind='lane', p=p, s=arclen(p), width=w, edge=e['id'], direction=direction,
                                index=i, idx=idx, rank=e['rank'], tags_class=L['class'],
                                start_cluster=e['ca'] if direction == 'forward' else e['cb'],
                                end_cluster=e['cb'] if direction == 'forward' else e['ca'],
                                allowed=set(turns[i]) if turns is not None else None)
                    link.length = float(link.s[-1])
                    link.vmax = np.minimum(curvature_speed(p, legal), legal)
                    self.links.append(link)
                    lanes[direction].append(link)
                for i, link in enumerate(lanes[direction]):
                    link.left = lanes[direction][i - 1] if i > 0 else None
                    link.right = lanes[direction][i + 1] if i + 1 < len(lanes[direction]) else None
            self.edge_lanes[e['id']] = lanes

    def _approach_lanes(self, eid, end, incoming):
        """Lanes of edge `eid` at cluster end `end`, ordered left->right in travel direction."""
        lanes = self.edge_lanes.get(eid)
        if not lanes:
            return []
        if incoming:
            return lanes['forward'] if end == 'b' else lanes['backward']
        return lanes['forward'] if end == 'a' else lanes['backward']

    def _cluster_reach(self, c):
        """Directed node reachability inside a cluster through internal edges (respecting oneway)."""
        adj = defaultdict(set)
        for i in c['internal']:
            e = self.edges[i]
            if e['layout']['forward'] > 0:
                adj[e['a']].add(e['b'])
            if e['layout']['backward'] > 0:
                adj[e['b']].add(e['a'])
        reach = {}
        for n in c['nodes']:
            seen = {n}; q = deque([n])
            while q:
                x = q.popleft()
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y); q.append(y)
            reach[n] = seen
        return reach

    def _connectors(self, building_clearance):
        side = self.side
        buildings = []
        if building_clearance:
            for b in self.scene.get('buildings', []):
                try:
                    poly = Polygon([q[:2] for q in b['footprint']])
                    if poly.is_valid and poly.area > 1:
                        buildings.append(poly)
                except (ValueError, TypeError):
                    pass
        btree = shapely.STRtree(buildings) if buildings else None
        rejected = defaultdict(int)
        self.movements = []
        for c in self.clusters.values():
            c['connectors'] = []
            if c['kind'] == 'end':
                continue
            reach = self._cluster_reach(c)
            ends = c['ends']
            for ein, end_in in ends:
                lin = self._approach_lanes(ein, end_in, True)
                if not lin:
                    continue
                e_in = self.edges[ein]
                node_in = e_in['b'] if end_in == 'b' else e_in['a']
                d_in = -self._end_dir(e_in, end_in)  # travel direction arriving
                moves = []
                for eout, end_out in ends:
                    if eout == ein:
                        continue
                    lout = self._approach_lanes(eout, end_out, False)
                    if not lout:
                        continue
                    e_out = self.edges[eout]
                    node_out = e_out['a'] if end_out == 'a' else e_out['b']
                    if node_out not in reach.get(node_in, {node_in}):
                        continue
                    d_out = self._end_dir(e_out, end_out)
                    kind = 'through' if c['kind'] == 'transition' else movement_kind(turn_angle(d_in, d_out))
                    if kind == 'uturn':
                        continue
                    moves.append((kind, eout, end_out, lout, turn_angle(d_in, d_out)))
                if not moves:
                    continue
                kinds = [m[0] for m in moves]
                explicit = lin[0].allowed is not None
                allowed = [l.allowed for l in lin] if explicit else default_turns(len(lin), kinds, side)
                if explicit and c['kind'] == 'transition':
                    allowed = [set(['through']) for _ in lin]
                for i, l in enumerate(lin):
                    if explicit:
                        a = set(allowed[i])
                        if not a or a <= {'merge_to_left', 'merge_to_right'}:
                            a = {'through'}
                        a.discard('merge_to_left'); a.discard('merge_to_right')
                        allowed[i] = a
                if e_in['tags'].get('junction') in ('roundabout', 'circular') and len(lin) > 1:
                    # Multi-lane ring: exits are taken from every circulating lane (spiral exit). Ring links between
                    # entries are too short for lane changes, so an outer-lane-only exit would trap inner-lane traffic.
                    for kind, eout, end_out, lout, ang in moves:
                        if self.edges[eout]['tags'].get('junction') not in ('roundabout', 'circular'):
                            allowed = [set(a) | {kind} for a in allowed]
                            self.audit['ring_spiral_exits'] = self.audit.get('ring_spiral_exits', 0) + 1
                # If several outgoing edges share a kind, every lane allowed that kind can reach all of them.
                for kind, eout, end_out, lout, ang in moves:
                    src = [l for l, a in zip(lin, allowed) if kind in a]
                    if not src and kind == 'through' and c['kind'] == 'transition':
                        src = lin
                    if not src:
                        rejected['no_lane_for_movement'] += 1
                        continue
                    pairs = self._pair_lanes(src, lout, kind)
                    for a, b in pairs:
                        conn = self._make_connector(a, b, c, kind, ang)
                        if conn is None:
                            rejected['degenerate'] += 1
                            continue
                        if btree is not None:
                            body = LineString(conn.p).buffer(1.3)
                            hits = btree.query(body, predicate='intersects')
                            if len(hits):
                                rejected['building'] += 1
                                continue
                        self.links.append(conn)
                        a.next.append(conn)
                        conn.next = [b]
                        c['connectors'].append(conn.id)
                        self.movements.append((c['id'], ein, end_in, eout, end_out, kind))
                for l, a in zip(lin, allowed):
                    l.allowed = a
        self.audit['rejected_connectors'] = dict(rejected)

    def _pair_lanes(self, src, dst, kind):
        n, m = len(src), len(dst)
        near = 'right' if self.side == 'right' else 'left'
        pairs = []
        if kind == 'through':
            # align on the kerb side; extra source lanes merge into the nearest destination lane
            if self.side == 'right':
                for i in range(n):
                    j = m - n + i
                    pairs.append((src[i], dst[min(max(j, 0), m - 1)]))
            else:
                for i in range(n):
                    pairs.append((src[i], dst[min(i, m - 1)]))
            if m > n and n == 1:   # a single lane widening: also feed the extra lanes (lane gain)
                pass
        elif kind == near:   # kerb-side turn: kerb lane to kerb lane
            if self.side == 'right':
                for i in range(n):
                    pairs.append((src[n - 1 - i], dst[max(m - 1 - i, 0)]))
            else:
                for i in range(n):
                    pairs.append((src[i], dst[min(i, m - 1)]))
        else:                # crossing turn: inside lane to inside lane
            if self.side == 'right':
                for i in range(n):
                    pairs.append((src[i], dst[min(i, m - 1)]))
            else:
                for i in range(n):
                    pairs.append((src[n - 1 - i], dst[max(m - 1 - i, 0)]))
        seen = set(); unique = []
        for a, b in pairs:
            if (a.id, b.id) not in seen:
                seen.add((a.id, b.id)); unique.append((a, b))
        return unique

    def _make_connector(self, a, b, c, kind, angle):
        p0 = a.p[-1]; p3 = b.p[0]
        d0 = a.heading(a.length); d3 = b.heading(0.)
        chord = float(np.linalg.norm(p3 - p0))
        if chord < .3:
            return None
        # control length from tangent intersection approximates a circular arc
        cross = d0[0] * d3[1] - d0[1] * d3[0]
        k0 = k3 = chord / 3
        if abs(cross) > .05:
            r = p3 - p0
            t0 = (r[0] * d3[1] - r[1] * d3[0]) / cross
            t3 = (d0[0] * r[1] - d0[1] * r[0]) / cross
            if t0 > .2 and t3 > .2:
                k0, k3 = .55 * t0, .55 * t3
        n = max(4, int(math.ceil(chord / .5)))
        u = np.linspace(0, 1, n + 1)[:, None]
        q1, q2 = p0 + d0 * k0, p3 - d3 * k3
        p = (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * q1 + 3 * (1 - u) * u ** 2 * q2 + u ** 3 * p3
        s = arclen(p)
        legal = min(a.speed_at(a.length), b.speed_at(0.))
        vmax = np.minimum(curvature_speed(p, legal, lateral=2.2), legal)
        if kind in ('left', 'right'):
            vmax = np.minimum(vmax, 6.5 if (kind == 'right') == (self.side == 'right') else 8.0)
        # minimum radius
        rmin = 1e9
        if len(p) >= 3:
            aa, bb, cc = p[:-2], p[1:-1], p[2:]
            ab = np.linalg.norm(bb - aa, axis=1); bc = np.linalg.norm(cc - bb, axis=1); ca = np.linalg.norm(aa - cc, axis=1)
            area2 = np.abs((bb[:, 0] - aa[:, 0]) * (cc[:, 1] - aa[:, 1]) - (bb[:, 1] - aa[:, 1]) * (cc[:, 0] - aa[:, 0]))
            k = 2 * area2 / np.maximum(ab * bc * ca, 1e-9)
            rmin = float(1 / max(k.max(), 1e-9))
        link = Link(id=len(self.links), kind='connector', p=p, s=s, length=float(s[-1]), vmax=vmax, width=min(a.width, b.width),
                    cluster=c['id'], movement=kind, from_link=a, to_link=b, min_radius=rmin, idx=np.linspace(0, len(p) - 1, len(p)),
                    rank=a.rank, approach=(a.edge, 'b' if a.direction == 'forward' else 'a'), tags_class=a.tags_class,
                    start_cluster=c['id'], end_cluster=c['id'])
        return link

    def _conflicts(self, threshold=3.4):
        def _turn(link):
            h0 = link.heading(0.); h1 = link.heading(link.length)
            return math.atan2(h0[0] * h1[1] - h0[1] * h1[0], h0 @ h1)
        count = 0
        for c in self.clusters.values():
            conns = [self.links[i] for i in c.get('connectors', [])]
            for i in range(len(conns)):
                for j in range(i + 1, len(conns)):
                    a, b = conns[i], conns[j]
                    same_start = a.from_link is b.from_link
                    same_end = a.to_link is b.to_link
                    if same_start and same_end:
                        continue
                    # pairwise distances (connectors are short: <= ~120 samples)
                    d = np.linalg.norm(a.p[:, None, :] - b.p[None, :, :], axis=2)
                    close = d < threshold
                    if not close.any():
                        continue
                    if not same_start and not same_end:
                        # Side-by-side connectors of adjacent lanes (e.g. parallel through movements) are not a
                        # conflict: where they come close they run parallel at least half the two lane widths
                        # apart, and every vehicle fits its lane width, so bodies cannot touch.
                        ii, jj = np.nonzero(close)
                        ta = np.gradient(a.p, axis=0)[ii]; tb = np.gradient(b.p, axis=0)[jj]
                        ta /= np.maximum(np.linalg.norm(ta, axis=1, keepdims=True), 1e-9)
                        tb /= np.maximum(np.linalg.norm(tb, axis=1, keepdims=True), 1e-9)
                        parallel = np.sum(ta * tb, axis=1) > math.cos(math.radians(15.))
                        straight = all(abs(_turn(x)) < math.radians(25.) for x in (a, b))   # turning bodies sweep wider
                        if straight and parallel.all() and d[ii, jj].min() >= .5 * (a.width + b.width) - .1:
                            self.audit['adjacent_parallel_pairs'] = self.audit.get('adjacent_parallel_pairs', 0) + 1
                            continue
                    ia = np.flatnonzero(close.any(axis=1)); ib = np.flatnonzero(close.any(axis=0))
                    za = (float(a.s[ia.min()]) - 1., float(a.s[ia.max()]) + 1.)
                    zb = (float(b.s[ib.min()]) - 1., float(b.s[ib.max()]) + 1.)
                    kind = 'diverge' if same_start else 'merge' if same_end else 'cross'
                    a.conflicts.append((b, za, zb, kind))
                    b.conflicts.append((a, zb, za, kind))
                    count += 1
            # Long vehicles (> 7.5 m) sweep beyond their path: connectors within a wider band conflict with them.
            for i in range(len(conns)):
                for j in range(i + 1, len(conns)):
                    a, b = conns[i], conns[j]
                    if a.from_link is b.from_link and a.to_link is b.to_link or any(x[0] is b for x in a.conflicts):
                        continue
                    d = np.linalg.norm(a.p[:, None, :] - b.p[None, :, :], axis=2)
                    close = d < threshold + 2.2
                    if not close.any():
                        continue
                    if a.from_link is not b.from_link and a.to_link is not b.to_link and all(abs(_turn(x)) < math.radians(25.) for x in (a, b)):
                        # straight movements of adjacent lanes: a long body following a straight path does not sweep
                        # wider than its lane (same exemption as the narrow side-by-side pairs above)
                        ii, jj = np.nonzero(close)
                        ta = np.gradient(a.p, axis=0)[ii]; tb = np.gradient(b.p, axis=0)[jj]
                        ta /= np.maximum(np.linalg.norm(ta, axis=1, keepdims=True), 1e-9)
                        tb /= np.maximum(np.linalg.norm(tb, axis=1, keepdims=True), 1e-9)
                        if (np.sum(ta * tb, axis=1) > math.cos(math.radians(15.))).all() and d.min() >= .5 * (a.width + b.width) - .1:
                            continue
                    ia = np.flatnonzero(close.any(axis=1)); ib = np.flatnonzero(close.any(axis=0))
                    za = (float(a.s[ia.min()]) - 1., float(a.s[ia.max()]) + 1.)
                    zb = (float(b.s[ib.min()]) - 1., float(b.s[ib.max()]) + 1.)
                    kind = 'diverge' if a.from_link is b.from_link else 'merge' if a.to_link is b.to_link else 'cross'
                    a.wide_conflicts.append((b, za, zb, kind)); b.wide_conflicts.append((a, zb, za, kind))
        self.audit['conflict_pairs'] = count

    def _signal_plans(self):
        """Fixed-time plans: approaches grouped into two axes; optional protected leading left phase."""
        rng_base = int(hashlib.sha256(f'{self.seed}'.encode()).hexdigest()[:8], 16)
        self.signals = []
        for c in self.clusters.values():
            if not c.get('signalized'):
                continue
            ends = [k for k in c['ends'] if c['control'].get(f'{k[0]}{k[1]}') == 'signal']
            ang = {}
            for e, end in ends:
                d = -self._end_dir(self.edges[e], end)
                ang[(e, end)] = math.atan2(d[1], d[0])
            # two axes by doubled angle (opposite approaches share an axis)
            items = sorted(ang.items(), key=lambda kv: kv[0])
            if not items:
                continue
            ref = items[0][1]
            axis = {}
            for k, a in items:
                diff = abs(((2 * (a - ref)) + math.pi) % (2 * math.pi) - math.pi) / 2
                axis[k] = 0 if diff < math.pi / 4 else 1
            if len(set(axis.values())) == 1:
                for k in axis:
                    axis[k] = 0
            importance = [0., 0.]
            for k, ax in axis.items():
                e = self.edges[k[0]]
                importance[ax] += e['rank'] * max(1, self._incoming_lanes(e, k[1]))
            prot = [False, False]
            for k, ax in axis.items():
                for l in self._approach_lanes(k[0], k[1], True):
                    far = 'left' if self.side == 'right' else 'right'
                    if l.allowed is not None and l.allowed == {far} and self.edges[k[0]]['rank'] >= 5:
                        prot[ax] = True
            total_green = 48. if max(importance) > 0 else 30.
            share0 = importance[0] / max(sum(importance), 1e-9) if importance[1] > 0 else 1.
            share0 = min(max(share0, .35), .65) if importance[1] > 0 else 1.
            phases = []
            for ax, share in ((0, share0), (1, 1 - share0)):
                if share <= 0:
                    continue
                g = max(12., total_green * share)
                if prot[ax]:
                    phases.append({'axis': ax, 'type': 'protected_turn', 'green': 8., 'yellow': 3., 'red': 1.})
                phases.append({'axis': ax, 'type': 'main', 'green': round(g, 1), 'yellow': 3.5, 'red': 1.5})
            cycle = sum(p['green'] + p['yellow'] + p['red'] for p in phases)
            offset = ((rng_base ^ (c['id'] * 2654435761)) % 1000) / 1000. * cycle
            c['signal'] = {'phases': phases, 'cycle_s': cycle, 'offset_s': round(offset, 3),
                           'axis': {f'{e}{end}': ax for (e, end), ax in axis.items()}}
            self.signals.append(c['id'])

    def signal_state(self, cid, approach_key, movement, t):
        """'G' (go), 'Gp' (permissive: yield to opposing), 'Y', 'R' for a movement at time t (s)."""
        sig = self.clusters[cid]['signal']
        ax = sig['axis'].get(approach_key, 0)
        tt = (t + sig['offset_s']) % sig['cycle_s']
        far = 'left' if self.side == 'right' else 'right'
        for ph in sig['phases']:
            span = ph['green'] + ph['yellow'] + ph['red']
            if tt < span:
                if ph['axis'] != ax:
                    return 'R'
                if ph['type'] == 'protected_turn':
                    if movement != far:
                        return 'R'
                    return 'G' if tt < ph['green'] else 'Y' if tt < ph['green'] + ph['yellow'] else 'R'
                state = 'G' if tt < ph['green'] else 'Y' if tt < ph['green'] + ph['yellow'] else 'R'
                if state == 'G' and movement == far:
                    return 'Gp'
                return state
            tt -= span
        return 'R'

    def _blocked_links(self):
        """Links no vehicle may use: >= 3 m of centreline inside a core building (OSM road drawn through a house or a
        building drawn over a road) or over a rendered water surface off a mapped bridge (winter ice roads on lakes,
        whose paved strip the runtime does not draw). tools/scene_qa_v1.py reports the same conditions
        (vehicle_in_building / vehicle_over_water). TT_LANES_OBSTACLES=0 disables (previous behaviour)."""
        import os
        self.audit['blocked_links'] = {'building': 0, 'water': 0}
        if os.environ.get('TT_LANES_OBSTACLES', '1') == '0':
            return set()
        from scene_qa_v1 import travel_blockers
        blocked_at = travel_blockers(self.scene)
        out = set()
        for l in self.links:
            ss = np.arange(0., l.length + 1e-9, 1.)
            if len(ss) < 3:
                continue
            bld, water = blocked_at(np.array([l.point(x) for x in ss]))
            e = self.edges[l.edge] if l.edge is not None and l.edge < len(self.edges) else None
            if e is not None and e.get('tags', {}).get('bridge', 'no') != 'no':
                bld = bld & False        # a deck passes over building-mapped supports / anchorages (lanes on decks: --keep-elevated)
            if bld.sum() >= 3 or water.sum() >= 3:
                out.add(l.id); self.audit['blocked_links']['building' if bld.sum() >= water.sum() else 'water'] += 1
        return out

    def _reachability(self):
        """Largest strongly connected component of the link graph (closed traffic population)."""
        blocked = self._blocked_links()
        graph = defaultdict(list)
        for l in self.links:
            if l.id in blocked:
                continue
            for n in l.next:
                if n.id not in blocked:
                    graph[l.id].append(n.id)
            if l.kind == 'lane':
                for side in (l.left, l.right):
                    if side is not None and side.id not in blocked:
                        graph[l.id].append(side.id)
        index = {}; low = {}; onstack = set(); stack = []; comps = []; counter = [0]
        for root in range(len(self.links)):
            if root in index:
                continue
            work = [(root, 0)]
            while work:
                v, i = work.pop()
                if i == 0:
                    index[v] = low[v] = counter[0]; counter[0] += 1; stack.append(v); onstack.add(v)
                recurse = False
                nbrs = graph[v]
                for j in range(i, len(nbrs)):
                    w = nbrs[j]
                    if w not in index:
                        work.append((v, j + 1)); work.append((w, 0)); recurse = True; break
                    elif w in onstack:
                        low[v] = min(low[v], index[w])
                if recurse:
                    continue
                if low[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop(); onstack.discard(w); comp.append(w)
                        if w == v:
                            break
                    comps.append(comp)
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[v])
        best = max(comps, key=lambda comp: sum(self.links[i].length for i in comp)) if comps else []
        self.scc = set(best)
        # Open boundary: extract-edge dead ends are sources/sinks; interior dead ends are avoided.
        R = float(self.scene.get('radius_m', 1e9))
        for c in self.clusters.values():
            c['boundary'] = c['kind'] == 'end' and float(np.hypot(*c['position'])) >= .95 * R
        self.exits = {l.id for l in self.links if l.kind == 'lane' and not l.next and self.clusters[l.end_cluster]['boundary'] and l.id not in blocked}
        self.entries = {l.id for l in self.links if l.kind == 'lane' and self.clusters[l.start_cluster]['boundary']}
        reverse = defaultdict(list)
        for a, outs in graph.items():
            for b in outs:
                reverse[b].append(a)
        good = set(self.scc) | set(self.exits)
        queue = deque(sorted(good))
        while queue:
            x = queue.popleft()
            for y in reverse[x]:
                if y not in good:
                    good.add(y); queue.append(y)
        # Prune trap lanes: a routable lane must itself have a routable connector (or be an exit), so a vehicle
        # never needs a lane change merely to avoid being stranded at a lane end.
        changed = True
        while changed:
            changed = False
            for l in self.links:
                if l.id not in good or l.id in self.exits:
                    continue
                if l.kind == 'connector':
                    ok = l.to_link.id in good
                else:
                    ok = any(c.id in good for c in l.next)
                if not ok:
                    good.discard(l.id); changed = True
        self.good = good
        self.audit['links'] = len(self.links)
        self.audit['lanes'] = sum(1 for l in self.links if l.kind == 'lane')
        self.audit['connectors'] = sum(1 for l in self.links if l.kind == 'connector')
        self.audit['scc_links'] = len(self.scc)
        self.audit['scc_lane_km'] = round(sum(l.length for l in self.links if l.id in self.scc and l.kind == 'lane') / 1000, 3)
        self.audit['routable_lane_km'] = round(sum(l.length for l in self.links if l.id in self.good and l.kind == 'lane') / 1000, 3)
        self.audit['boundary_entry_lanes'] = len(self.entries); self.audit['boundary_exit_lanes'] = len(self.exits)
        self.audit['clusters'] = {k: sum(1 for c in self.clusters.values() if c['kind'] == k) for k in ('junction', 'transition', 'end')}
        self.audit['signalized_clusters'] = len(self.signals)

    # ------------------------------------------------------------------ surfaces
    def junction_surfaces(self):
        """Asphalt polygons covering every connector sweep plus kerb-return fillets at junctions."""
        polys = []
        for c in self.clusters.values():
            if c['kind'] not in ('junction', 'transition'):   # transitions: lane add/drop tapers between widths
                continue
            sweeps = [LineString(self.links[i].p).buffer(self.links[i].width / 2 + .45, cap_style='flat')
                      for i in c.get('connectors', [])]
            arms = []
            for e, end in c['ends']:
                ed = self.edges[e]
                p = ed['pts'] if end == 'a' else ed['pts'][::-1]
                s = arclen(p)
                cut = p[s <= ed['setback'][end] + 2] if s[-1] > ed['setback'][end] + 2 else p
                if len(cut) < 2:
                    cut = p[:2]
                arms.append(LineString(cut).buffer(ed['width'] / 2, cap_style='flat'))
            for i in c['internal']:
                arms.append(LineString(self.edges[i]['pts']).buffer(self.edges[i]['width'] / 2))
            core = unary_union(arms + sweeps)
            if core.is_empty:
                continue
            radius = 4.0
            filled = core.buffer(radius, join_style='round').buffer(-radius, join_style='round')
            disk = Point(c['position']).buffer(max(18., max(self.edges[e]['setback'][end] for e, end in c['ends']) + 6))
            region = unary_union([core, filled.intersection(disk)]).buffer(0)
            for geom in getattr(region, 'geoms', [region]):
                if geom.geom_type == 'Polygon' and geom.area > 1:
                    polys.append(geom)
        # Every lane corridor too: smoothed lane centrelines can leave the raw-polyline road buffer on tight bends.
        lanes = unary_union([LineString(l.p).buffer(l.width / 2 + .35, cap_style='flat') for l in self.links
                             if l.kind == 'lane' and l.length > .5])
        for geom in getattr(lanes, 'geoms', [lanes]):
            if geom.geom_type == 'Polygon' and geom.area > 1:
                polys.append(geom)
        return polys
