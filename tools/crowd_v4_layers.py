"""MIT. Crowds v4 preparation layers, called by tools/prepare_crowd_v1.py (block `crowd_v4` of the crowd navigation file).

  yield     pedestrian yield windows: the scene key pedestrian_crossings_v1 (published by tools/lane_traffic_v1.py during traffic
            preparation) lists unsignalised marked crossings with windows in which the replayed vehicles stop for pedestrians.
            Crowd crossing edges that match a published crosswalk (parallel, within its width + 1 m) inherit its windows; published
            crosswalks missing from the walk graph are added by prepare_crowd_v1 (like signalised ones).
  cycling   cyclists on mapped cycling infrastructure (cached Overpass highway ways): highway=cycleway, footway/path with
            bicycle=designated (shared with pedestrians) and painted/separated bike lanes on roads (cycleway[:left|:right|:both]
            = lane/track/exclusive/advisory/opposite_lane/opposite_track), placed at the carriageway edge of the lanes_v1 lane
            layout (tools/lane_model_v1.py) in the driving direction. Directed lanes are resampled to <= 6 m segments; lane ends
            connect to lane starts within reach (junction turns <= 110 deg, no U-turns) with smooth connectors. Lane ends entering
            signalised junctions take the through-signal head of their approach (lane_traffic_v1.signals, dataset clock);
            every segment carries the time windows in which a moving replayed vehicle is within its half width + 0.7 m;
            intersections with crowd crossing edges let pedestrians gap-accept cyclists. Flow: national/subregion cycling
            share prior (data/crowd_v4/cycling_priors_v1.json) x reference flow, scaled at runtime by the time-of-day factor.
Nothing is keyed by scene or location name; every number comes from OSM tags, the lane layout, the traffic replay or the
documented priors.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
PRIORS = ROOT / 'data/crowd_v4/cycling_priors_v1.json'
CYC_KIND = {'cycleway': 0, 'road_lane': 1, 'shared_path': 2, 'connector': 3}
LANE_TAGS = ('lane', 'exclusive', 'advisory', 'track', 'opposite_lane', 'opposite_track')
SEG_M = 6.


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- priors
def cycling_priors(lat, lon):
    from country_lookup_v1 import country_info
    pri = json.loads(PRIORS.read_text(encoding='utf-8'))
    info = country_info(lat, lon) or {}
    iso = info.get('iso_a3'); sub = info.get('subregion')
    if iso in pri['countries']: row, basis = pri['countries'][iso], f'country {iso}'
    elif sub in pri['subregions']: row, basis = pri['subregions'][sub], f'subregion {sub}'
    else: row, basis = pri['subregions']['global'], 'global'
    v = pri['speed_mps']['mean']
    dens = pri['reference_flow_per_h'] * row['share'] / 3600. / v
    return dict(country=iso, subregion=sub, basis=basis, share=row['share'], helmet_rate=row['helmet'], reference_flow_per_h=pri['reference_flow_per_h'],
                density_per_m_midday=round(dens, 6), kind_factor=pri['kind_factor'], speed_mps=pri['speed_mps'],
                source=dict(file=PRIORS.relative_to(ROOT).as_posix(), sha256=sha(PRIORS), status=pri['status']))


# ----------------------------------------------------------------------------------------------- yield windows
def published_yield_crosswalks(scene):
    key = scene.get('pedestrian_crossings_v1')
    return key.get('crossings', []) if isinstance(key, dict) else []


def yield_windows(scene, nodes, edges):
    rows = published_yield_crosswalks(scene)
    if not rows: return None
    cross = [(i, np.array(nodes[a]), np.array(nodes[b])) for i, (a, b, e) in enumerate(edges) if e['kind'] == 'crossing' and not e.get('signal_id', -1) >= 0]
    out = []; matched = set()
    for i, A, B in cross:
        m = (A + B) / 2; d = (B - A) / max(1e-9, float(np.hypot(*(B - A))))
        best = None
        for k, r in enumerate(rows):
            a, b = np.array(r['centreline_enu'][0], float), np.array(r['centreline_enu'][1], float)
            wl = float(np.hypot(*(b - a))); wd = (b - a) / max(wl, 1e-9)
            tp = float(np.clip(np.dot(m - a, wd), 0, wl)); dist = float(np.hypot(*(m - (a + wd * tp))))
            if abs(float(np.dot(d, wd))) > .85 and dist < r.get('width_m', 3.) + 1. and (best is None or dist < best[0]): best = (dist, k)
        if best is None: continue
        matched.add(best[1])
        for t0, t1 in rows[best[1]]['yield_windows']: out.append([i, t0, t1])
    out.sort()
    key = scene['pedestrian_crossings_v1']
    return dict(source=dict(key='pedestrian_crossings_v1', duration_s=key.get('duration_s'), model=key.get('model'), clock=key.get('clock')),
                windows=out, published_crossings=len(rows), published_matched=len(matched), crowd_edges_with_windows=len({w[0] for w in out}),
                behaviour='Pedestrians at a crossing with windows wait for the next window if it opens within 25 s (vehicles stop), else gap-accept; '
                          'the runtime recruits a nearby walker for each window that nobody is heading to.')


# ----------------------------------------------------------------------------------------------- cycling network
def _resample(line, step=SEG_M):
    L = line.length
    n = max(1, int(math.ceil(L / step)))
    return [tuple(line.interpolate(L * i / n).coords[0][:2]) for i in range(n + 1)]


def _road_lanes(scene, conv, core, blocked):
    """Directed bike-lane polylines on roads from OSM cycleway tags, at the carriageway edge of the lane layout."""
    from lane_model_v1 import lane_layout, lane_offsets
    out = []
    for r in scene.get('roads', []):
        tags = r.get('tags') or {}
        if tags.get('bridge', 'no') != 'no' or tags.get('tunnel', 'no') != 'no' or len(r.get('points', [])) < 2: continue
        sides = {}; oneway_tag = bool(r.get('oneway')) or tags.get('oneway') in ('yes', '-1', '1')
        for side in ('left', 'right'):
            v = tags.get(f'cycleway:{side}') or tags.get('cycleway:both')
            if v is None and tags.get('cycleway') in LANE_TAGS:
                # untagged side: both sides on two-way roads, the driving side only on one-way roads
                if not oneway_tag or side == conv['driving_side']: v = tags['cycleway']
            if v in LANE_TAGS: sides[side] = v
        if not sides: continue
        layout = lane_layout(r, conv); width = float(r.get('width_m', 6.))
        offs = lane_offsets(layout, width, conv); le, re_ = offs['carriageway']
        reversed_way = tags.get('oneway') == '-1'
        oneway = layout['oneway']
        line = LineString([p[:2] for p in r['points']])
        for side, v in sides.items():
            stored = side if not reversed_way else ('left' if side == 'right' else 'right')
            off = re_ + .8 if stored == 'right' else le - .8          # + = right of the stored direction
            if oneway: forward = not v.startswith('opposite')
            else: forward = (stored == 'right') == (conv['driving_side'] == 'right')
            g = line.offset_curve(-off, join_style='round')
            if g.is_empty or g.geom_type != 'LineString' or g.length < 5: continue
            coords = list(g.coords)
            if not forward: coords = coords[::-1]
            out.append(dict(pts=coords, kind='road_lane', way=r.get('id'), tag=v))
    return out


def _osm_paths(osm, local, lat0, lon0, conv):
    out = []
    if not osm: return out
    use = {}
    for el in osm['elements']:
        if el.get('type') != 'way' or 'geometry' not in el: continue
        t = el.get('tags', {}); hw = t.get('highway')
        if t.get('indoor') == 'yes' or t.get('tunnel', 'no') not in ('no', None) or t.get('bridge', 'no') not in ('no', None): continue
        if str(t.get('layer', '0')) not in ('0', '') or t.get('access') in ('private', 'no') or t.get('bicycle') in ('no', 'dismount'): continue
        if hw == 'cycleway': kind = 'shared_path' if t.get('foot') in ('yes', 'designated') and t.get('segregated') != 'yes' else 'cycleway'
        elif hw in ('footway', 'path', 'pedestrian') and t.get('bicycle') == 'designated': kind = 'shared_path'
        else: continue
        use[el['id']] = (el, kind)
    count = {}
    for el, _ in use.values():
        for nid in el.get('nodes') or []: count[nid] = count.get(nid, 0) + 1
    for el, kind in use.values():
        t = el['tags']; ids = el.get('nodes') or [None] * len(el['geometry'])
        pts = [local(p['lat'], p['lon'], lat0, lon0, None)[:2] for p in el['geometry']]
        # split at nodes shared with other cycle ways (junctions)
        cuts = [0] + [i for i in range(1, len(pts) - 1) if ids[i] is not None and count.get(ids[i], 0) > 1] + [len(pts) - 1]
        oneway = t.get('oneway') in ('yes', '1') or t.get('oneway:bicycle') == 'yes'
        for a, b in zip(cuts[:-1], cuts[1:]):
            seg = pts[a:b + 1]
            if len(seg) < 2 or LineString(seg).length < 2: continue
            line = LineString(seg)
            if oneway: out.append(dict(pts=seg, kind=kind, way=el['id'])); continue
            keep = .45 if conv['driving_side'] == 'right' else -.45  # keep to the driving side of the path centre
            for direction in (1, -1):
                g = line.offset_curve(-keep if direction == 1 else keep)
                if g.is_empty or g.geom_type != 'LineString': continue
                c = list(g.coords)
                out.append(dict(pts=c if direction == 1 else c[::-1], kind=kind, way=el['id']))
    return out


def cycle_network(scene, osm, core, blocked, conv, local, log):
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']
    lanes = _road_lanes(scene, conv, core, blocked) + _osm_paths(osm, local, lat0, lon0, conv)
    # Trim road lanes inside connected junction surfaces (the connectors cross the junction box).
    junc = []
    for js in scene.get('connected_junction_surfaces') or []:
        ex = js.get('exterior') if isinstance(js, dict) else None
        if ex and len(ex) >= 3:
            try: junc.append(Polygon([q[:2] for q in ex]).buffer(0))
            except Exception: pass
    jun = shapely.union_all(junc) if junc else None
    pieces = []
    for ln in lanes:
        g = LineString(ln['pts'])
        if ln['kind'] == 'road_lane' and jun is not None: g = g.difference(jun)
        g = g.intersection(core)
        for part in getattr(g, 'geoms', [g]):
            if part.is_empty or part.geom_type != 'LineString' or part.length < 4: continue
            # drop pieces through buildings / water
            if blocked.contains(np.array([part.interpolate(f, normalized=True).coords[0][:2] for f in (.1, .3, .5, .7, .9)])).any(): continue
            pieces.append(dict(ln, pts=list(part.coords)))
    nodes = []; edges = []; lane_ends = []
    def node(xy): nodes.append([round(float(xy[0]), 3), round(float(xy[1]), 3)]); return len(nodes) - 1
    for li, ln in enumerate(pieces):
        pts = _resample(LineString(ln['pts']))
        ids = [node(p) for p in pts]
        for a, b in zip(ids[:-1], ids[1:]): edges.append([a, b, CYC_KIND[ln['kind']], -1])
        d0 = np.subtract(pts[1], pts[0]); d1 = np.subtract(pts[-1], pts[-2])
        lane_ends.append(dict(first=ids[0], last=ids[-1], d0=d0 / max(np.hypot(*d0), 1e-9), d1=d1 / max(np.hypot(*d1), 1e-9), kind=ln['kind'], way=ln.get('way')))
    # Connectors: lane end -> lane start (junction turns, joins between ways).
    starts = np.array([nodes[l['first']] for l in lane_ends]) if lane_ends else np.zeros((0, 2))
    conn = 0
    for i, le in enumerate(lane_ends):
        E = np.array(nodes[le['last']]); reach = 14. if le['kind'] == 'road_lane' else 6.
        if not len(starts): break
        d = np.hypot(*(starts - E).T); cand = []
        for j in np.argsort(d):
            if d[j] > reach: break
            if j == i: continue
            ls = lane_ends[j]
            ang = math.degrees(math.acos(float(np.clip(np.dot(le['d1'], ls['d0']), -1, 1))))
            if ang > 110: continue
            S = np.array(nodes[ls['first']])
            if d[j] > 1.5:
                # reject reversing connectors (start behind the end) and ones through buildings
                if np.dot(S - E, le['d1']) < -.5 or blocked.contains(np.array([E + (S - E) * f for f in (.25, .5, .75)])).any(): continue
            cand.append((d[j] + ang * .05, j, ang))
        for _, j, ang in sorted(cand)[:3]:
            ls = lane_ends[j]; S = np.array(nodes[ls['first']]); L = float(np.hypot(*(S - E)))
            if L < .3:
                edges.append([le['last'], ls['first'], CYC_KIND['connector'], -1]); conn += 1; continue
            # quadratic Bezier through the intersection of the two direction rays (bounded), resampled at <= 3 m
            c = (E + S) / 2
            den = le['d1'][0] * ls['d0'][1] - le['d1'][1] * ls['d0'][0]
            if abs(den) > .1:
                tt = ((S - E)[0] * ls['d0'][1] - (S - E)[1] * ls['d0'][0]) / den
                if 0 < tt < L: c = E + le['d1'] * tt
            n = max(1, int(math.ceil(L / 3.)))
            prev = le['last']
            for k in range(1, n):
                u = k / n; p = (1 - u) ** 2 * E + 2 * (1 - u) * u * c + u * u * S
                cur = node(p); edges.append([prev, cur, CYC_KIND['connector'], -1]); prev = cur
            edges.append([prev, ls['first'], CYC_KIND['connector'], -1]); conn += 1
    # Interior dead ends / sources (cyclists would vanish or appear mid-scene): first try a looser connector (<= 25 m, <= 150 deg),
    # then prune the remaining interior dead-end and source chains, so cyclists enter and leave only near the scene boundary.
    rim = core.boundary
    def interior(n): return rim.distance(Point(nodes[n])) > 20.
    outd = {}
    for e in edges: outd[e[0]] = outd.get(e[0], 0) + 1
    for i, le in enumerate(lane_ends):
        if outd.get(le['last'], 0) or not interior(le['last']) or not len(starts): continue
        E = np.array(nodes[le['last']]); d = np.hypot(*(starts - E).T)
        for j in np.argsort(d):
            if d[j] > 25: break
            ls = lane_ends[j]
            if j == i or np.dot(le['d1'], ls['d0']) < math.cos(math.radians(150)): continue
            S = np.array(nodes[ls['first']])
            if blocked.contains(np.array([E + (S - E) * f for f in (.25, .5, .75)])).any(): continue
            n = max(1, int(math.ceil(float(d[j]) / 3.))); prev = le['last']
            for k in range(1, n): cur = node(E + (S - E) * k / n); edges.append([prev, cur, CYC_KIND['connector'], -1]); prev = cur
            edges.append([prev, ls['first'], CYC_KIND['connector'], -1]); conn += 1; outd[le['last']] = 1; break
    pruned = 0
    while True:
        o, i_ = {}, {}
        for a, b, _, _ in edges: o[a] = o.get(a, 0) + 1; i_[b] = i_.get(b, 0) + 1
        keep = [e for e in edges if not ((o.get(e[1], 0) == 0 and interior(e[1])) or (i_.get(e[0], 0) == 0 and interior(e[0])))]
        if len(keep) == len(edges): break
        pruned += len(edges) - len(keep); edges = keep
    used = sorted({n for e in edges for n in e[:2]}); remap = {o_: k for k, o_ in enumerate(used)}
    nodes = [nodes[n] for n in used]; edges = [[remap[a], remap[b], k, s_] for a, b, k, s_ in edges]
    lane_ends = [dict(le, first=remap[le['first']], last=remap[le['last']]) for le in lane_ends if le['first'] in remap and le['last'] in remap]
    log(f'v4 cycling network pruned interior dead-end/source segments={pruned}')
    log(f'v4 cycling network lanes={len(pieces)} nodes={len(nodes)} edges={len(edges)} connectors={conn} '
        f'kinds={ {k: sum(1 for e in edges if e[2] == v) for k, v in CYC_KIND.items()} }')
    return nodes, edges, lane_ends


def cycle_signals(scene, nodes, edges, lane_ends):
    """Lane ends entering signalised junctions: through-signal head of the approach (same timelines as the rendered heads)."""
    lt = scene.get('lane_traffic_v1') or {}; heads = lt.get('signals') or []
    ctrl = {c['id']: float(c['cycle_s']) for c in (scene.get('traffic_signals_v1') or {}).get('controllers', [])}
    if not heads: return []
    signals = []; by_head = {}
    last_edge = {e[1]: k for k, e in enumerate(edges) if e[2] != CYC_KIND['connector']}
    for le in lane_ends:
        if le['kind'] != 'road_lane': continue
        E = np.array(nodes[le['last']]); best = None
        for hi, h in enumerate(heads):
            pos = np.array(h['position'][:2]); f = np.array(h['facing_enu'][:2])
            dist = float(np.hypot(*(pos - E)))
            if dist < 25 and np.dot(f, le['d1']) < -.6 and (best is None or dist < best[0]): best = (dist, hi)
        if best is None or le['last'] not in last_edge: continue
        hi = best[1]
        if hi not in by_head:
            h = heads[hi]; cyc = ctrl.get(h.get('cluster'))
            st = h['states']
            if cyc and lt.get('duration_s', 0) >= cyc: tl = [[t, s] for t, s in st if t < cyc] or [[0., st[0][1]]]
            else: tl = st; cyc = max(float(lt.get('duration_s', 150.)), 1.)
            by_head[hi] = len(signals); signals.append(dict(cycle_s=cyc, timeline=tl, head=h.get('approach'), cluster=h.get('cluster')))
        edges[last_edge[le['last']]][3] = by_head[hi]
    return signals


def cycle_conflicts(scene, nodes, edges, log):
    """Per cycle segment: windows in which a moving replayed vehicle (3 discs, radius half width) is within half width + 0.7 m."""
    from crowd_v3_layers import read_ttl1, runs
    lt = scene.get('lane_traffic_v1')
    if not isinstance(lt, dict) or not lt.get('file'): return None
    path = ROOT / lt['file']
    if not path.is_file() or sha(path) != lt.get('sha256'): return None
    tracks, ticks, dt = read_ttl1(path); meta = lt.get('vehicles') or []
    lines = shapely.linestrings([[nodes[a], nodes[b]] for a, b, _, _ in edges]); tree = shapely.STRtree(lines)
    occ = {}
    for vi, (P, SV) in enumerate(tracks):
        m = meta[vi] if vi < len(meta) else {}
        if m.get('parked'): continue
        s = SV[:, 0]; v = SV[:, 1]; live = np.where((s >= 0) & (v >= .5))[0]
        if not len(live): continue
        seg = np.hypot(*np.diff(P[:, :2], axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)])
        half_l = float(m.get('length_m', 4.5)) / 2; r = float(m.get('width_m', 1.9)) / 2
        for off in (-half_l * .8, 0., half_l * .8):
            sv = np.clip(s[live] + off, 0, cum[-1])
            pts = shapely.points(np.interp(sv, cum, P[:, 0]), np.interp(sv, cum, P[:, 1]))
            qi, ei = tree.query(pts, predicate='dwithin', distance=r + .7)
            for q, e in zip(qi, ei): occ.setdefault(int(e), set()).add(int(live[q]))
    windows = []
    for e, tk in occ.items():
        for t0, t1 in runs(sorted(tk)):
            windows.append([e, -1e6 if t0 == 0 else round(t0 * dt - dt, 2), 1e6 if t1 >= ticks - 1 else round(t1 * dt + dt, 2)])
    windows.sort()
    log(f'v4 cycling vehicle windows={len(windows)} segments_with_traffic={len(occ)}/{len(edges)}')
    return dict(source=dict(file=lt['file'], sha256=lt['sha256'], duration_s=lt.get('duration_s'), dt_s=dt), windows=windows)


def ped_cycle_intersections(nodes, edges, cnodes, cedges):
    """(crowd crossing edge, cycle edge, distance along the cycle edge) for every crossing that cuts a cycle segment."""
    if not cedges: return []
    cl = shapely.linestrings([[cnodes[a], cnodes[b]] for a, b, _, _ in cedges]); tree = shapely.STRtree(cl)
    out = []
    for i, (a, b, e) in enumerate(edges):
        if e['kind'] != 'crossing': continue
        line = LineString([nodes[a], nodes[b]])
        for j in tree.query(line, predicate='intersects'):
            p = line.intersection(cl[j])
            if p.is_empty or p.geom_type != 'Point': continue
            s = float(np.hypot(p.x - cnodes[cedges[j][0]][0], p.y - cnodes[cedges[j][0]][1]))
            out.append([i, int(j), round(s, 3)])
    return out


def cycling_layer(scene, osm, core, blocked, conv, local, lat0, lon0, log):
    """Network part (needed before the height raster); conflicts/signals/intersections are added by finish_cycling."""
    pri = cycling_priors(lat0, lon0)
    nodes, edges, ends = cycle_network(scene, osm, core, blocked, conv, local, log)
    return dict(priors=pri, nodes=nodes, edges=edges, _ends=ends)


def finish_cycling(layer, scene, nodes, edges, log):
    cn, ce = layer['nodes'], layer['edges']
    signals = cycle_signals(scene, cn, ce, layer.pop('_ends'))
    conf = cycle_conflicts(scene, cn, ce, log) if ce else None
    inter = ped_cycle_intersections(nodes, edges, cn, ce)
    length = {k: round(sum(math.dist(cn[a], cn[b]) for a, b, kk, _ in ce if kk == v), 1) for k, v in CYC_KIND.items()}
    pri = layer['priors']
    expected = sum(length[k] * pri['kind_factor'].get(k, 0.) for k in length) * pri['density_per_m_midday']
    layer.update(edge_fields=['a', 'b', 'kind (0 cycleway, 1 road lane, 2 shared path, 3 connector)', 'signal (-1 none)'], kinds=CYC_KIND,
                 signals=signals, signal_states='0 red, 1 yellow, 2 green (through head of the approach); timeline folded to one controller cycle',
                 vehicles=conf, ped_crossings=inter, length_m=length, expected_cyclists_midday=round(expected, 2),
                 limitations=['Cyclists only use mapped dedicated infrastructure (no mixed traffic in car lanes, no pavement cycling unless designated)',
                              'Vehicles do not react to cyclists; cyclists wait for gaps in the replayed traffic at conflict points and obey the approach signal',
                              'Bicycle steering is not articulated (the whole bike + rider leans in turns); pedalling cadence follows travelled distance'])
    return layer
