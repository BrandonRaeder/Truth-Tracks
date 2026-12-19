"""MIT. Infrastructure v1 trains: deterministic moving consists on the prepared railway graph (tools/infra_rail_v1.py),
level-crossing closures from their schedules, block signals, and the replay record the native layer animates
(Source/TruthTracks/TruthInfrastructure.cpp) and tracks (class `train`, tracks.csv -> STANAG 4676 / CoT / MOT ...).

Rolling stock (v3 binaries): tools/rolling_stock_v1.py chooses each train's consist (EMU / DMU / bilevel push-pull / loco +
coaches / high-speed / freight / metro / LRV / tram), liveries, running gear and pantographs; `legacy=True` keeps the v2
box-kit consists below.
Routes: tracks chained through shared OSM end nodes, preferring the straightest continuation; routes >= 300 m inside
the feature area carry trains. Type (deterministic per route): railway=tram -> tram (2-3 sections), light_rail -> LRV
(2 x 13.5 m articulated pair), subway (overground) -> metro EMU (4 x 19 m), rail: electrified passenger lines (platforms
on the route, or usage main / branch without freight service) -> commuter EMU (Americas 6-8 x 25.9 m, elsewhere 4-6) or
loco-hauled coaches; usage=freight / industrial / no platforms -> freight (1-2 diesel or electric locomotives + 12-30 mixed
wagons). Kinematics on a 0.1 s clock over [-warmup, duration]: max speed by type and `maxspeed` tag, curvature
(a_lat <= 0.8 m/s2), accelerations EMU 1.0 / LRV 1.2 / freight 0.3 m/s2, service braking 0.9 / 1.1 / 0.35 m/s2, stops
(passenger trains) at platforms along the route (dwell 25-40 s), following trains keep the braking distance + 300 m (block
signal ahead red while the block is occupied). Level crossings close 25 s before the head arrives (>= 20 s warning) and
open 4 s after the tail clears; road traffic (tools/lane_traffic_v1.py) stops at closed crossings.
"""
import math

import numpy as np

from infrastructure_v1 import at_s, cumlen

DT = .1
LIVERIES = {'emu': [(.55, .56, .58), (.62, .05, .04), (.05, .18, .45), (.70, .65, .10), (.10, .35, .20)],
            'loco': [(.05, .12, .30), (.55, .06, .04), (.80, .55, .05), (.15, .15, .15), (.05, .30, .15)],
            'wagon': [(.35, .12, .07), (.18, .20, .22), (.30, .28, .25), (.05, .10, .25), (.45, .40, .32)]}


def _chains(tracks):
    """Routes: maximal chains through end nodes shared by exactly two tracks (or the straightest continuation)."""
    from collections import defaultdict
    ends = defaultdict(list)
    for i, tr in enumerate(tracks):
        ends[tr.nodes[0]].append((i, 0)); ends[tr.nodes[-1]].append((i, -1))
    used = set(); routes = []
    order = sorted(range(len(tracks)), key=lambda i: -tracks[i].s[-1])
    for i0 in order:
        if i0 in used:
            continue
        chain = [(i0, False)]; used.add(i0)
        for direction in (1, -1):                       # extend forward from the end, backward from the start
            cur, rev = i0, False
            while True:
                tr = tracks[cur]
                node = tr.nodes[-1] if (direction == 1) != rev else tr.nodes[0]
                tdir = _end_dir(tr, -1 if (direction == 1) != rev else 0)
                cands = [(j, e) for j, e in ends[node] if j != cur and j not in used]
                if not cands:
                    break
                best = max(cands, key=lambda je: float(_start_dir(tracks[je[0]], je[1]) @ tdir))
                if float(_start_dir(tracks[best[0]], best[1]) @ tdir) < .85:
                    break
                j, e = best; used.add(j)
                nrev = e == -1
                if direction == 1:
                    chain.append((j, nrev))
                else:
                    chain.insert(0, (j, not nrev))
                cur, rev = j, (nrev if direction == 1 else not nrev)
        routes.append(chain)
    out = []
    for chain in routes:
        pts = []; kinds = []
        for j, rev in chain:
            tr = tracks[j]
            P = np.column_stack([tr.P, tr.rail_top])
            if rev:
                P = P[::-1]
            if pts and np.linalg.norm(pts[-1][-1][:2] - P[0][:2]) < 1.:
                P = P[1:]
            pts.append(P); kinds.append(tr)
        P = np.vstack(pts)
        if len(P) >= 2:
            out.append(dict(P=P, s=cumlen(P), tracks=kinds))
    return out


def _end_dir(tr, end):
    a, b = (tr.P[-2], tr.P[-1]) if end == -1 else (tr.P[1], tr.P[0])
    d = b - a; return d / max(np.linalg.norm(d), 1e-9)


def _start_dir(tr, end):
    a, b = (tr.P[0], tr.P[1]) if end == 0 else (tr.P[-1], tr.P[-2])
    d = b - a; return d / max(np.linalg.norm(d), 1e-9)


def consist_for(route, rng, americas, has_platforms):
    tr = max(route['tracks'], key=lambda t: t.s[-1])
    kind = tr.kind; usage = tr.tags.get('usage', ''); elec = any(t.elec for t in route['tracks'])
    if kind == 'tram' or tr.tram:
        n = int(rng.integers(2, 4)); return 'tram', ['car_tram'] * n, 14., 1.2, 1.3
    if kind == 'light_rail':
        return 'lrv', ['car_lrv'] * 2 * int(rng.integers(1, 3)), 22., 1.2, 1.2
    if kind == 'subway':
        return 'metro', ['car_metro'] * 4, 25., 1.0, 1.1
    passenger = has_platforms or (elec and usage in ('main', 'branch', '') and tr.tags.get('railway:traffic_mode') != 'freight')
    if usage in ('industrial', 'freight') or tr.tags.get('railway:traffic_mode') == 'freight' or not passenger:
        loco = 'car_loco_electric' if (elec and not americas) else 'car_loco_diesel'
        wag = ['car_boxcar', 'car_hopper', 'car_tank', 'car_flat_container']
        n = int(rng.integers(12, 31)); cars = [loco] * int(rng.integers(1, 3)) + [wag[int(rng.integers(0, 4))] for _ in range(n)]
        return 'freight', cars, 22., .3, .35
    if elec:
        n = int(rng.integers(6, 9)) if americas else int(rng.integers(4, 7))
        return 'emu', ['car_emu'] + ['car_coach'] * (n - 2) + ['car_emu'], 35. if americas else 33., 1.0, .9
    return 'loco_coaches', ['car_loco_diesel'] + ['car_coach'] * int(rng.integers(3, 7)), 30., .5, .7


def car_length(name):
    from infrastructure_kit_v1 import CARS
    return CARS[name][0] + .9                        # + coupler gap


def speed_limits(route, vmax):
    P, s = route['P'], route['s']
    tg = np.gradient(P[:, :2], axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    ang = np.unwrap(np.arctan2(tg[:, 1], tg[:, 0])); curv = np.abs(np.gradient(ang)) / np.maximum(np.gradient(s), 1e-6)
    from scipy.ndimage import uniform_filter1d
    curv = uniform_filter1d(curv, 9)
    v = np.minimum(vmax, np.sqrt(.8 / np.maximum(curv, 1e-6)))
    ms = [t.tags.get('maxspeed') for t in route['tracks'] if t.tags.get('maxspeed')]
    if ms:
        from infrastructure_v1 import num
        x = num(str(ms[0]).replace('mph', ''))
        if x:
            v = np.minimum(v, x * (.447 if 'mph' in str(ms[0]) else 1 / 3.6))
    return np.maximum(v, 4.)


def simulate(routes, platforms, crossings, scene, duration, warmup, seed=7, log=print, legacy=False):
    import rolling_stock_v1 as RS
    americas = -170 < scene['origin']['longitude'] < -30
    from shapely.geometry import LineString, Point
    routes = sorted(routes, key=lambda r: -r['s'][-1])
    for i, r in enumerate(routes):            # alternate running directions (parallel tracks carry opposing traffic)
        if i % 2 == 1:
            r['P'] = r['P'][::-1].copy(); r['s'] = cumlen(r['P'])
    centre = np.zeros(2)
    trains = []; t0 = -warmup; ticks = int(round((duration - t0) / DT)) + 1
    times = t0 + np.arange(ticks) * DT
    k = 0
    for ri, route in enumerate(routes):
        L = float(route['s'][-1])
        if L < 300:
            continue
        # seeded by the route's OSM way ids (stable per place, different between places) + the route index
        way_key = sum(int(str(getattr(t, 'id', '')).split('_')[-1]) % 1000003 if str(getattr(t, 'id', '')).split('_')[-1].isdigit() else 0 for t in route['tracks']) % 1000003
        rng = np.random.default_rng([seed, ri, way_key])
        line = LineString(route['P'][:, :2])
        stops = []
        for pl in platforms:
            if line.distance(pl) < 6.:
                stops.append(float(line.project(pl.centroid)))
        # departures: one train per direction-agnostic route, sometimes two (headway); each train draws its own consist
        # (tools/rolling_stock_v1.py: family from tags / platforms / region, cars, liveries, running gear, pantographs)
        nrun = 1 if L < 1500 else 2
        pr = RS.route_profile(route, americas, bool(stops))
        # the head passes the point nearest the scene centre at a seeded time inside the recording (cruise estimate)
        s_c = float(line.project(Point(centre)))
        for j in range(nrun):
            if legacy:
                kind, cars, vmax, acc, dec = consist_for(route, rng, americas, bool(stops)); stop_here = kind != 'freight'
                lens = [car_length(c) for c in cars]; recs = None
                base = LIVERIES['emu' if kind in ('emu', 'metro', 'lrv', 'tram') else 'loco'][int(rng.integers(0, 5))]
                cols = [LIVERIES['wagon'][int(rng.integers(0, 5))] if c.startswith(('car_boxcar', 'car_hopper', 'car_tank', 'car_flat')) else base for c in cars]
            else:
                c = RS.consist(pr, rng); kind, vmax, acc, dec, stop_here = c['kind'], c['vmax'], c['acc'], c['dec'], c['stops']
                recs = RS.realise(c, pr, rng)
                cars = [r['part'] for r in recs]; lens = [r['pitch'] for r in recs]; cols = [r['rgb'] for r in recs]
            Lc = float(sum(lens))
            vlim = speed_limits(route, vmax)
            t_pass = float(rng.uniform(.15, .75)) * duration + j * 45.
            start_s = s_c - .85 * min(vmax, float(np.median(vlim))) * (t_pass - t0) - .5 * Lc
            if j and trains and trains[-1]['route'] == ri:  # a follower departs behind the leader's tail + braking distance + 300 m
                prev = trains[-1]
                start_s = min(start_s, prev['start_s'] - prev['Lc'] - 300. - prev['v0'] ** 2 / (2 * dec))
            trains.append(dict(id=f'train_{k:02d}', kind=kind, cars=cars, lens=lens, cols=cols, route=ri, vlim=vlim, acc=acc, dec=dec,
                               stops=sorted(set(round(x, 1) for x in stops)) if stop_here else [], start_s=start_s, Lc=Lc,
                               v0=float(min(vlim.min(), vmax) * .8), rs=recs))
            k += 1
    # kinematics (all trains on one clock; followers keep braking distance + 300 m on the same route)
    by_route = {}
    for tr in trains:
        by_route.setdefault(tr['route'], []).append(tr)
    for ri, group in by_route.items():
        route = routes[ri]; s_r = route['s']; L = float(s_r[-1])
        for tr in group:
            tr['s'] = np.zeros(ticks); tr['v'] = np.zeros(ticks); tr['dwell'] = {}
        state = [[tr['start_s'], tr['v0'], None, 0] for tr in group]     # s, v, dwell_end, next stop index
        for n in range(ticks):
            t = times[n]
            for gi, tr in enumerate(group):
                s, v, dwell_end, si = state[gi]
                if dwell_end is not None:
                    if t < dwell_end:
                        tr['s'][n] = s; tr['v'][n] = 0.; continue
                    state[gi][2] = None; dwell_end = None
                vl = float(np.interp(np.clip(s, 0, L), s_r, tr['vlim']))
                target = vl; stop_at = None
                if si < len(tr['stops']):
                    stop_at = tr['stops'][si] + tr['Lc'] / 2           # head position for a centred stop
                for other_i, other in enumerate(group):
                    if other is tr:
                        continue
                    so = state[other_i][0] - other['Lc']
                    if s < so:
                        gap = so - s - 300.
                        stop_at = min(stop_at, s + max(gap, 0.)) if stop_at is not None else s + max(gap, 0.)
                if stop_at is not None:
                    d = stop_at - s
                    if d < .8 and v < .05 and si < len(tr['stops']) and abs(stop_at - (tr['stops'][si] + tr['Lc'] / 2)) < .6:
                        state[gi] = [s, 0., t + float(25 + (int(tr['id'][-2:]) * 7) % 15), si + 1]
                        tr['s'][n] = s; tr['v'][n] = 0.; tr['dwell'][round(t, 1)] = tr['stops'][si]; continue
                    target = min(target, math.sqrt(max(0., 2 * tr['dec'] * max(d - .3, 0.))))
                a = np.clip((target - v) / DT, -tr['dec'] * 1.6, tr['acc'] * (1 - v / max(tr['vlim'].max(), 1.) * .5))
                v = max(0., v + a * DT); s = s + v * DT
                state[gi][0], state[gi][1] = s, v
                tr['s'][n] = s; tr['v'][n] = v
    # level crossing closures (recording clock; warm-up included so road traffic sees them before t = 0)
    sorted_routes = routes
    for c in crossings:
        c['closures'] = []
        pc = Point(c['xy'])
        for tr in trains:
            route = sorted_routes[tr['route']]; line = LineString(route['P'][:, :2])
            if line.distance(pc) > 4.:
                continue
            sc = float(line.project(pc))
            head = tr['s']; tail = head - tr['Lc']
            inside = (head >= sc - 1.) & (tail <= sc + 1.)
            arrive = np.flatnonzero(head >= sc)
            if not len(arrive):
                continue
            ta = times[arrive[0]]; tt = times[np.flatnonzero(tail <= sc + 1.)[-1]] if inside.any() else ta
            c['closures'].append([round(float(ta - 25.), 1), round(float(max(tt, ta) + 4.), 1), tr['id']])
        c['closures'].sort()
    signals = []
    log(f'trains: {len(trains)} on {len(by_route)} routes, {sum(1 for c in crossings if c["closures"])} crossings close')
    return trains, times, sorted_routes


def generate(out, F, env, scene, tracks, duration=150., warmup=60., log=print):
    """Trains on the prepared tracks -> out.trains (replay), out.crossings (closures)."""
    from shapely.geometry import LineString, Polygon
    from infrastructure_v1 import num
    draw = [tr for tr in tracks if tr.mode in ('formation', 'bridge', 'embedded') and tr.kind in ('rail', 'light_rail', 'subway', 'tram', 'narrow_gauge')
            and not tr.secondary]
    routes = _chains(draw)
    platforms = []
    for w in F.ways:
        t = w['tags']
        if t.get('railway') == 'platform' or (t.get('public_transport') == 'platform' and (t.get('train') == 'yes' or t.get('tram') == 'yes')):
            try:
                g = Polygon(w['pts']).buffer(0) if w['closed'] else LineString(w['pts']).buffer(2.)
                if not g.is_empty:
                    platforms.append(g)
            except Exception:
                pass
    crossings = getattr(out, 'crossings', [])
    trains, times, routes = simulate(routes, platforms, crossings, scene, duration, warmup, log=log)
    out.trains = dict(trains=trains, times=times, routes=routes, dt=DT)
    gid0 = len(out.structures)
    rec = dict(trains=len(trains), routes=len(routes), kinds={k: sum(1 for t in trains if t['kind'] == k) for k in set(t['kind'] for t in trains)},
               cars=sum(len(t['cars']) for t in trains), crossings_closing=sum(1 for c in crossings if c.get('closures')),
               platform_stops=sum(len(t['dwell']) for t in trains), max_speed_mps=round(max((float(t['v'].max()) for t in trains), default=0), 1))
    return rec
