"""MIT. Prepare a pedestrian crowd navigation layer (crowd_navigation_v1) for a prepared scene.

Usage: .venv/Scripts/python.exe tools/prepare_crowd_v1.py <scene_name> [--scene-directory data/scenes] [--fetch-pois]

Output (scene file is never modified; the runtime binds to its exact SHA-256):
  data/crowds/<scene>_crowd_v1.json        footway graph, destinations, idle spots, signals, obstacles, density
  data/crowds/<scene>_crowd_v1_height.bin  float32 walking-surface heights (max of rendered terrain, asphalt, sidewalk)

Sources, in order of preference:
  * Mapped OSM footways/sidewalks/crossings/pedestrian areas with node topology, from the scene's cached
    Overpass paving/highway response (data/cache/http; no network unless --fetch-pois).
  * Rendered sidewalk strips of the scene (road_surfaces.sidewalk, 1.5 m) where no mapped footway runs alongside,
    with synthetic crossings at road ends that meet other roads.
Walkable corridors exclude building footprints (+0.25 m), water and (except crossings) rendered asphalt.
Destinations: building entrances from facade_detail entry edges (the rendered doors), pedestrian plazas and boundary
exits. Signals: scene-provided timing if a supported key exists, else synthetic two-phase junction cycles for
crossings OSM tags as signalised (or across primary/secondary roads near junctions).

v2 additions (crowds v2):
  * traffic_signals_v1 (published by tools/prepare_lanes_v1.py / lane_traffic_v1.py in <scene>_lanes_v1 scenes): every crowd
    crossing that matches a published crosswalk (or lies at that controller, parallel to one of its crosswalks) gets the exact
    pedestrian WALK / FLASHING / DONT_WALK timeline on the dataset clock, folded to one controller cycle, so pedestrians cross on
    the same phases the vehicles respect. Without the key: v1 behaviour (synthetic timing), recorded as signal_source.
  * Point features (OSM nodes; cached Overpass POI response, fetched only with --fetch-pois): bus/tram stops, platforms and
    stations become 'transit' destinations (wait, then board); benches become idle spots; shop/amenity nodes raise the weight
    of the nearest rendered entrance.
  * crowd_v3 block (tools/crowd_v3_layers.py): regional appearance, CC0 benches/cafe sets beside corridors with seats ('seat'
    destinations), transit queue slots, vehicle conflict windows per crossing and bus dwells from the lane_traffic_v1 replay.
  * crowd_v4 block (tools/crowd_v4_layers.py): pedestrian yield windows of unsignalised marked crossings (scene key
    pedestrian_crossings_v1 from the traffic preparation; missing crosswalks are added to the walk graph) and the cycling
    network (OSM cycleways / designated shared paths / road bike lanes, signals, vehicle conflict windows, crossing intersections,
    national cycling-share prior). The height raster covers the cycling network too.
  * climate: Koppen-Geiger class at the scene origin from the scene's ecology evidence -> class-typical coldest/warmest month
    temperatures used by the runtime clothing mix (no per-location tables).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Point, Polygon, box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from grade_roads import render_terrain  # noqa: E402
from prepare_scene import local_point  # noqa: E402
from rendered_terrain_height import RenderedHeight  # noqa: E402

CELL_M = .5
KIND = {'sidewalk': 0, 'strip': 1, 'footway': 2, 'plaza': 3, 'crossing': 4, 'link': 5, 'steps': 6}
CAP_HALF_W = {0: 2.5, 1: .7, 2: 1.6, 3: 3.0, 4: 1.6, 5: .9, 6: 1.0}
SIGNAL_KEYS = ('traffic_signals_v1', 'traffic_signals', 'signals_v1')


def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return sha_bytes(Path(p).read_bytes())


def hash01(*parts):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, parts)).encode()).digest()[:8], 'big') / 2**64


# ----------------------------------------------------------------------------------------------- OSM source
def preserved_overpass():
    """(request url, file, size) of Overpass responses preserved outside the disposable HTTP cache: the context-feature sources
    (data/context_features/*.json source.osm) and the urban-paving sources (data/urban_paving/*/preparation_report.json). The HTTP
    cache evicts least-recently-used blobs (2 GiB budget); crowd files prepared after an eviction silently lost every mapped
    footway / sidewalk / crossing (strip-only 1 m corridors; crowds v6 part 1)."""
    out = []
    for f in sorted((ROOT / 'data/context_features').glob('*.json')):
        try: o = (json.loads(f.read_text(encoding='utf-8')).get('source') or {}).get('osm') or {}
        except (OSError, ValueError, AttributeError): continue
        if isinstance(o, dict) and o.get('request') and o.get('file'): out.append((o['request'], ROOT / o['file']))
    for f in sorted((ROOT / 'data/urban_paving').glob('*/preparation_report.json')):
        try: rep = json.loads(f.read_text(encoding='utf-8'))
        except (OSError, ValueError): continue
        url = None
        stack = [rep]
        while stack and url is None:
            o = stack.pop()
            if isinstance(o, dict):
                if isinstance(o.get('request_url'), str) and 'overpass' in o['request_url']: url = o['request_url']
                stack.extend(v for v in o.values() if isinstance(v, (dict, list)))
            elif isinstance(o, list): stack.extend(v for v in o if isinstance(v, (dict, list)))
        for src in sorted((f.parent / 'source').glob('*.json')) if url else []: out.append((url, src))
    return [(u, p, p.stat().st_size) for u, p in out if p.is_file()]


def cached_overpass(scene):
    """Find an Overpass response (way[highway] included) whose bbox covers the scene core: HTTP cache first, then the preserved
    copies (preserved_overpass); smallest covering response, ties by url / file (deterministic)."""
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']
    t = scene['terrain']; r = min(float(scene['radius_m']), 0.5 * min(t['east_m'] - t['west_m'], t['north_m'] - t['south_m']))
    db = sqlite3.connect(ROOT / 'data/cache/http/index.sqlite')
    cands = [(url, ROOT / 'data/cache/http/blobs' / sha, size, 'data/cache/http') for url, sha, size in db.execute("select url,sha,size from artifacts where url like '%overpass%'")]
    db.close()
    cands += [(url, p, size, p.relative_to(ROOT).as_posix()) for url, p, size in preserved_overpass()]
    covering = []
    for url, path, size, where in cands:
        q = urllib.parse.unquote(url.split('data=', 1)[1]) if 'data=' in url else url
        if 'way["highway"]' not in q or '[out:json]' not in q: continue
        try:
            bb = q.split('way["highway"](', 1)[1].split(')', 1)[0]; s, w, n, e = map(float, bb.split(','))
        except (IndexError, ValueError): continue
        sw = local_point(s, w, lat0, lon0, None); ne = local_point(n, e, lat0, lon0, None)
        if sw[0] <= -r + 1 and sw[1] <= -r + 1 and ne[0] >= r - 1 and ne[1] >= r - 1 and path.is_file(): covering.append((size, url, where, path))
    for size, url, where, path in sorted(covering, key=lambda c: c[:3]):
        payload = path.read_bytes()
        try: data = json.loads(payload)
        except ValueError: continue
        if not isinstance(data, dict) or 'remark' in data or not any(el.get('type') == 'way' and 'geometry' in el for el in data.get('elements', [])): continue
        return data, dict(provider='OpenStreetMap contributors', license='ODbL-1.0', request_url=url,
                          sha256=sha_bytes(payload), bytes=len(payload), cache=where)
    return None, None


def fetch_pois(scene, network=True):
    """OSM point features around the scene (cached Overpass response; network only when allowed)."""
    from download_cache import DownloadCache
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']; r = float(scene['radius_m'])
    dy = r / 111000; dx = r / (111000 * math.cos(math.radians(lat0)))
    bb = f'{lat0-dy},{lon0-dx},{lat0+dy},{lon0+dx}'
    q = (f'[out:json][timeout:40];(node["highway"~"^(bus_stop|crossing|traffic_signals)$"]({bb});node["public_transport"]({bb});'
         f'node["railway"~"^(tram_stop|station|subway_entrance)$"]({bb});node["shop"]({bb});node["amenity"]({bb});node["entrance"]({bb}););out;')
    cache = DownloadCache(ROOT / 'data/cache/http', 8 * 1024**3)
    url = 'https://overpass-api.de/api/interpreter?' + urllib.parse.urlencode({'data': q})
    hit = cache.get(url)
    if hit is None and not network: return None, None
    path, _ = hit if hit is not None else cache.fetch(url, max_bytes=32 * 1024**2)
    payload = path.read_bytes()
    return json.loads(payload), dict(provider='OpenStreetMap contributors', license='ODbL-1.0', request_url=url, sha256=sha_bytes(payload),
                                     bytes=len(payload), cache='data/cache/http')


# Koppen-Geiger class -> class-typical (coldest, warmest) monthly mean air temperature, degC. Values sit inside each class
# definition (A: coldest >= 18; C: coldest -3..18; D: coldest < -3; a: warmest >= 22; b: >= 4 months > 10; c/d cold summers;
# E: warmest < 10). Used only as a clothing prior; recorded in the crowd file.
KOPPEN = {1: ('Af', 25, 28), 2: ('Am', 24, 29), 3: ('Aw', 22, 29), 4: ('BWh', 14, 34), 5: ('BWk', 0, 26), 6: ('BSh', 14, 31), 7: ('BSk', -2, 23),
          8: ('Csa', 9, 25), 9: ('Csb', 8, 19), 10: ('Csc', 2, 13), 11: ('Cwa', 8, 27), 12: ('Cwb', 10, 18), 13: ('Cwc', 3, 12), 14: ('Cfa', 4, 26),
          15: ('Cfb', 3, 17), 16: ('Cfc', 0, 12), 17: ('Dsa', -5, 24), 18: ('Dsb', -6, 18), 19: ('Dsc', -12, 13), 20: ('Dsd', -40, 12),
          21: ('Dwa', -10, 25), 22: ('Dwb', -14, 19), 23: ('Dwc', -25, 14), 24: ('Dwd', -42, 12), 25: ('Dfa', -6, 24), 26: ('Dfb', -10, 18),
          27: ('Dfc', -20, 14), 28: ('Dfd', -40, 13), 29: ('ET', -15, 5), 30: ('EF', -30, -5)}


def scene_climate(scene):
    eco = scene.get('ecology') or {}
    f = ROOT / str(eco.get('file', ''))
    if not eco.get('file') or not f.is_file() or sha_file(f) != eco.get('sha256'): return None
    g = json.loads(f.read_text())['grid']; w, s_, e, n = g['bounds_lon_lat']
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    i = min(g['width'] - 1, max(0, int((lon - w) / (e - w) * g['width']))); j = min(g['height'] - 1, max(0, int((n - lat) / (n - s_) * g['height'])))
    cls = int(g['classes'][j][i])
    if cls not in KOPPEN:
        vals = [c for row in g['classes'] for c in row if c in KOPPEN]
        if not vals: return None
        cls = max(set(vals), key=vals.count)
    code, cold, warm = KOPPEN[cls]
    return dict(koppen_class=cls, koppen_code=code, coldest_month_c=cold, warmest_month_c=warm, diurnal_half_range_c=6.5 if code[0] == 'B' else 4. if code[0] in 'CD' else 3.,
                hemisphere='north' if scene['origin']['latitude'] >= 0 else 'south', source=dict(file=eco['file'], sha256=eco['sha256'], doi=eco.get('source_doi')),
                model='class-typical monthly means inside the Koppen-Geiger class definition; not measured station climate')


PED = {'WALK': 1, 'FLASHING_DONT_WALK': 2, 'DONT_WALK': 0}


def pedestrian_timeline(entries, cycle, duration):
    """Fold a dataset-clock pedestrian timeline to one cycle [0, cycle); verify periodicity inside the published window."""
    def at(t):
        st = entries[0][1]
        for t0, v in entries:
            if t0 <= t + 1e-9: st = v
            else: break
        return st
    n = 0; bad = 0; t = 0.
    while t + cycle <= duration - 1e-6:
        n += 1; bad += at(t) != at(t + cycle); t += .25
    out = []; last = None; t = 0.
    while t < cycle - 1e-9:
        v = PED[at(t)]
        if v != last: out.append([round(t, 3), v]); last = v
        t += .05
    return out, dict(checked=n, mismatched=bad)


DECKS = False   # infrastructure v2: the scene draws bridge decks (infrastructure_v1) -> bridge footways join the walk graph


def walk_way(tags):
    hw = tags.get('highway')
    deck = DECKS and tags.get('bridge', 'no') not in ('no', None)
    if tags.get('indoor') == 'yes' or tags.get('tunnel', 'no') not in ('no', None) or (tags.get('bridge', 'no') not in ('no', None) and not deck): return None
    if (str(tags.get('layer', '0')) not in ('0', '') and not deck) or str(tags.get('level', '0')) not in ('0', '0;1', ''): return None
    if tags.get('access') in ('private', 'no') or tags.get('foot') in ('no', 'private'): return None
    if hw == 'footway':
        fw = tags.get('footway')
        if fw == 'crossing': return 'crossing'
        if fw == 'sidewalk': return 'sidewalk'
        return 'footway'
    if hw == 'pedestrian': return 'plaza' if tags.get('area') == 'yes' else 'footway'
    if hw in ('path', 'corridor'): return 'footway'
    if hw == 'steps': return 'steps'
    if hw == 'cycleway' and tags.get('foot') in ('yes', 'designated'): return 'footway'
    if hw == 'crossing': return 'crossing'
    return None


def signalised(tags):
    return tags.get('crossing') in ('traffic_signals', 'pelican', 'toucan', 'puffin') or tags.get('crossing:signals') == 'yes' \
        or tags.get('crossing_ref') in ('pelican', 'toucan', 'puffin')


# ----------------------------------------------------------------------------------------------- geometry helpers
class Blocked:
    def __init__(self, polygons):
        self.geoms = np.array([g for g in polygons if g is not None and not g.is_empty], dtype=object)
        self.tree = shapely.STRtree(self.geoms) if len(self.geoms) else None
        self.union = shapely.union_all(self.geoms) if len(self.geoms) else Polygon()

    def contains(self, pts):
        if self.tree is None: return np.zeros(len(pts), bool)
        sh = shapely.points(pts); idx = self.tree.query(sh, predicate='intersects')
        out = np.zeros(len(pts), bool); out[idx[0]] = True
        return out

    def side_clearance(self, a, b, side, cap):
        """Free half width on one side (+1 left, -1 right) of segment a-b: distance from the segment to the blocking geometry
        inside the single-sided strip of width cap (cap if nothing blocks)."""
        if self.tree is None: return cap
        seg = LineString([tuple(a), tuple(b)])
        strip = seg.buffer(side * cap, single_sided=True, cap_style='flat')
        hits = self.tree.query(strip, predicate='intersects')
        if not len(hits): return cap
        inter = shapely.intersection(strip, shapely.union_all(self.geoms[hits]))
        return float(min(cap, seg.distance(inter))) if not inter.is_empty else cap

    def clearance(self, p, direction, cap):
        if self.tree is None: return cap
        ray = LineString([p, (p[0] + direction[0] * cap, p[1] + direction[1] * cap)])
        hits = self.tree.query(ray, predicate='intersects')
        if not len(hits): return cap
        inter = shapely.intersection(ray, shapely.union_all(self.geoms[hits]))
        return float(min(cap, Point(p).distance(inter))) if not inter.is_empty else cap


def mesh_triangles(mesh):
    v = np.asarray(mesh.get('vertices', []), float); f = np.asarray(mesh.get('triangles', []), int)
    if not len(f): return np.zeros((0, 3, 3))
    t = v[f.reshape(-1, 3)]
    a = t[:, 1, :2] - t[:, 0, :2]; b = t[:, 2, :2] - t[:, 0, :2]
    return t[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-10]


def raster_triangles(z, x0, y0, cell, tris, lift=0.):
    """z[j,i] = max(z, triangle plane) for cell centres inside each triangle."""
    H, W = z.shape
    for t in tris:
        xs, ys = t[:, 0], t[:, 1]
        i0 = max(0, int(math.floor((xs.min() - x0) / cell - .5))); i1 = min(W - 1, int(math.ceil((xs.max() - x0) / cell - .5)))
        j0 = max(0, int(math.floor((ys.min() - y0) / cell - .5))); j1 = min(H - 1, int(math.ceil((ys.max() - y0) / cell - .5)))
        if i1 < i0 or j1 < j0: continue
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        px = x0 + (ii + .5) * cell; py = y0 + (jj + .5) * cell
        a = t[1, :2] - t[0, :2]; b = t[2, :2] - t[0, :2]; den = a[0] * b[1] - a[1] * b[0]
        dx = px - t[0, 0]; dy = py - t[0, 1]
        u = (dx * b[1] - dy * b[0]) / den; v = (a[0] * dy - a[1] * dx) / den
        inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        if not inside.any(): continue
        h = t[0, 2] + u * (t[1, 2] - t[0, 2]) + v * (t[2, 2] - t[0, 2]) + lift
        sub = z[j0:j1 + 1, i0:i1 + 1]
        sub[inside] = np.maximum(sub[inside], h[inside])


# ----------------------------------------------------------------------------------------------- graph
class Graph:
    def __init__(self):
        self.nodes = []; self.key = {}; self.edges = {}  # (a,b)->dict

    def node(self, xy, key=None):
        if key is not None and key in self.key: return self.key[key]
        self.nodes.append((float(xy[0]), float(xy[1])))
        i = len(self.nodes) - 1
        if key is not None: self.key[key] = i
        return i

    def add(self, a, b, kind, **attrs):
        if a == b: return
        k = (min(a, b), max(a, b))
        if k in self.edges:
            if KIND[kind] == KIND['crossing']: self.edges[k].update(kind=kind, **attrs)
            return
        self.edges[k] = dict(kind=kind, **attrs)

    def length(self, k):
        a, b = self.nodes[k[0]], self.nodes[k[1]]
        return math.hypot(b[0] - a[0], b[1] - a[1])


def split_long(graph, max_len=12.):
    for k in list(graph.edges):
        L = graph.length(k)
        if L <= max_len: continue
        e = graph.edges.pop(k); n = math.ceil(L / max_len)
        a, b = np.array(graph.nodes[k[0]]), np.array(graph.nodes[k[1]]); prev = k[0]
        for i in range(1, n + 1):
            cur = k[1] if i == n else graph.node(a + (b - a) * i / n)
            graph.edges[(min(prev, cur), max(prev, cur))] = dict(e); prev = cur


def components(nodes_n, edges):
    parent = list(range(nodes_n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in edges: parent[find(a)] = find(b)
    return [find(i) for i in range(nodes_n)]


DEBUG_PLOT = None


def debug_plot(path, asphalt, sidewalk, buildings, nodes, edges, dests, idle, plazas):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(18, 18), dpi=110)
    def fill(geom, color):
        for g in getattr(geom, 'geoms', [geom]):
            if g.is_empty or g.geom_type != 'Polygon': continue
            ax.fill(*g.exterior.xy, color=color, lw=0)
            for h in g.interiors: ax.fill(*h.xy, color='white', lw=0)
    fill(asphalt, '#9a9a9a'); fill(sidewalk, '#d8cfa0')
    for b in buildings: fill(b, '#5a4a6a')
    for _, poly in plazas: ax.plot(*poly.exterior.xy, color='#2a8', lw=.8)
    colors = {0: '#1c7', 1: '#27f', 2: '#0a4', 3: '#2a8', 4: '#f80', 5: '#c3c', 6: '#a50'}
    for a, b, e in edges:
        ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color=colors[KIND[e['kind']]], lw=1.4 if e['kind'] != 'crossing' else 2.2)
    for d in dests: ax.plot(d['xy'][0], d['xy'][1], 'o', ms=4, color={'entrance': 'red', 'plaza': 'green', 'boundary': 'black', 'waypoint': 'blue', 'transit': 'magenta'}[d['kind']])
    for d in idle: ax.plot(d['xy'][0], d['xy'][1], 's', ms=4, color='yellow')
    ax.set_aspect('equal'); fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def prepare(scene_name, scene_dir, fetch=False, log=print):  # noqa: C901
    t0 = time.time()
    path = (scene_dir / f'{scene_name}.json').resolve(); raw = path.read_bytes(); scene = json.loads(raw)
    global DECKS
    DECKS = bool(scene.get('infrastructure_v1'))
    scene_sha = sha_bytes(raw)
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']
    terrain = render_terrain(scene); height = RenderedHeight(terrain, native=False)
    t = terrain; margin = 8.
    core = box(t['west_m'] + margin, t['south_m'] + margin, t['east_m'] - margin, t['north_m'] - margin)
    core = core.intersection(Point(0, 0).buffer(float(scene['radius_m']) - margin, 64))
    log(f'scene {scene_name} loaded {time.time()-t0:.1f}s')

    rs = scene.get('road_surfaces', {})
    asphalt_tris = mesh_triangles(rs.get('asphalt', {})); sidewalk_tris = mesh_triangles(rs.get('sidewalk', {}))
    asphalt = shapely.union_all(shapely.polygons(asphalt_tris[:, :, :2])) if len(asphalt_tris) else Polygon()
    sidewalk_poly = shapely.union_all(shapely.polygons(sidewalk_tris[:, :, :2])) if len(sidewalk_tris) else Polygon()
    # Connected junction surfaces (lanes_v1 scenes render them separately from road_surfaces.asphalt) are carriageway too.
    junctions = []
    for js in scene.get('connected_junction_surfaces') or []:
        ex = js.get('exterior') if isinstance(js, dict) else None
        if ex and len(ex) >= 3:
            try: junctions.append(Polygon([q[:2] for q in ex], [[q[:2] for q in h] for h in js.get('interiors', []) if len(h) >= 3]).buffer(0))
            except Exception: pass
    if junctions: asphalt = shapely.union_all([asphalt, *junctions])
    buildings = []; building_rows = []
    for b in scene.get('buildings', []):
        pts = [p[:2] for p in b.get('footprint', [])]
        if len(pts) < 3: continue
        poly = Polygon(pts)
        if not poly.is_valid: poly = poly.buffer(0)
        if poly.is_empty: continue
        buildings.append(poly.buffer(.25, join_style='mitre')); building_rows.append((b, poly))
    water = []
    for wp in scene.get('coast', {}).get('water_polygons', []):
        if isinstance(wp, list) and len(wp) >= 3 and isinstance(wp[0], list):
            try: water.append(Polygon([p[:2] for p in wp]).buffer(0))
            except Exception: pass
    for body in scene.get('inland_water', {}).get('bodies', []):
        for region in body.get('regions', []):
            ex = region.get('exterior', []) if isinstance(region, dict) else []
            if len(ex) >= 3: water.append(Polygon([p[:2] for p in ex]).buffer(.5))
    hard = Blocked(buildings + water)
    soft = Blocked(buildings + water + ([asphalt.buffer(.1)] if not asphalt.is_empty else []))
    log(f'surfaces asphalt={len(asphalt_tris)} junction_surfaces={len(junctions)} sidewalk={len(sidewalk_tris)} buildings={len(buildings)} {time.time()-t0:.1f}s')

    # ------------------------------------------------------------------ mapped OSM footways
    osm, osm_source = cached_overpass(scene)
    if osm is None: log('WARNING no Overpass response (way[highway]) covers the scene core: walk network = rendered sidewalk strips only '
                        '(no mapped footways / sidewalk=separate ways / pedestrian areas); see limitations')
    g = Graph(); way_tags = {}
    mapped_lines = []; plazas = []
    crossing_meta = {}
    if osm:
        for el in osm['elements']:
            if el.get('type') != 'way' or 'geometry' not in el: continue
            tags = el.get('tags', {}); kind = walk_way(tags)
            if kind is None:
                if tags.get('place') == 'square' or tags.get('area:highway') == 'pedestrian': kind = 'plaza'
                else: continue
            pts = [local_point(p['lat'], p['lon'], lat0, lon0, None)[:2] for p in el['geometry']]
            ids = el.get('nodes') or [None] * len(pts)
            closed = len(pts) > 3 and ids[0] == ids[-1] and ids[0] is not None
            if kind == 'plaza' and closed:
                poly = Polygon(pts).buffer(0)
                if poly.area > 60: plazas.append((el['id'], poly))
                kind = 'footway'  # the boundary ring itself is walkable too
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                if not (core.contains(Point(a)) and core.contains(Point(b))): continue
                na = g.node(a, ('osm', ids[i]) if ids[i] is not None else None)
                nb = g.node(b, ('osm', ids[i + 1]) if ids[i + 1] is not None else None)
                width = None
                try: width = float(str(tags.get('width', '')).replace('m', '').strip())
                except ValueError: pass
                g.add(na, nb, kind, way=el['id'], width_tag=width, signal=signalised(tags) if kind == 'crossing' else False)
                if kind != 'crossing': mapped_lines.append(LineString([a, b]))
            way_tags[el['id']] = tags
    mapped_count = len(g.edges)
    moved = 0
    if not asphalt.is_empty and g.nodes:
        crossing_nodes = {i for k, e in g.edges.items() if e['kind'] == 'crossing' for i in k}
        clear = asphalt.buffer(.45)
        bldg = shapely.union_all(buildings) if buildings else Polygon()
        for i, xy in enumerate(g.nodes):
            if i in crossing_nodes: continue
            p = Point(xy)
            if not clear.contains(p): continue
            local = clear.intersection(p.buffer(4.))
            q = shapely.ops.nearest_points(local.boundary, p)[0]
            v = np.array([q.x - xy[0], q.y - xy[1]]); d = float(np.hypot(*v))
            if d < 1e-6 or d > 3.5: continue
            new = (q.x + v[0] / d * .1, q.y + v[1] / d * .1)
            if clear.contains(Point(new)) or bldg.buffer(.25).contains(Point(new)): continue
            g.nodes[i] = new; moved += 1
    log(f'mapped edges {mapped_count} plazas {len(plazas)} moved_nodes={moved} source={bool(osm)} {time.time()-t0:.1f}s')

    # ------------------------------------------------------------------ plazas: interior grid
    for pid, poly in plazas:
        area = poly.intersection(core).difference(hard.union)
        if area.is_empty: continue
        step = 6.; minx, miny, maxx, maxy = area.bounds; grid = {}
        for ix, x in enumerate(np.arange(minx + step / 2, maxx, step)):
            for iy, y in enumerate(np.arange(miny + step / 2, maxy, step)):
                if area.buffer(-1.).contains(Point(x, y)): grid[(ix, iy)] = g.node((x, y))
        for (ix, iy), n in grid.items():
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                m = grid.get((ix + dx, iy + dy))
                if m is not None and area.contains(LineString([g.nodes[n], g.nodes[m]])): g.add(n, m, 'plaza', plaza=pid)

    # ------------------------------------------------------------------ rendered sidewalk strips (fallback / gaps)
    mapped_tree = shapely.STRtree(mapped_lines) if mapped_lines else None
    strip_ends = []
    road_lines = [LineString([q[:2] for q in r['points']]) for r in scene.get('roads', [])]
    road_tree = shapely.STRtree(road_lines)
    for ri, road in enumerate(scene.get('roads', [])):
        tags = road.get('tags', {})
        if tags.get('bridge', 'no') != 'no' or tags.get('tunnel', 'no') != 'no': continue
        line = LineString([p[:2] for p in road['points']])
        if line.length < 6: continue
        w = float(road.get('width_m', 6))
        for sign in (1, -1):
            off = line.offset_curve(sign * (w / 2 + .75), join_style='round')
            if off.is_empty or off.geom_type != 'LineString' or off.length < 4: continue
            n = max(1, math.ceil(off.length / 6.)); prev = None; prev_ok = False; prev_xy = None
            for i in range(n + 1):
                p = off.interpolate(i / n, normalized=True); xy = (p.x, p.y)
                ok = core.contains(p) and sidewalk_poly.buffer(.05).contains(p)
                if ok and mapped_tree is not None:
                    near = mapped_tree.query(p.buffer(4.5), predicate='intersects')
                    ok = not len(near)
                cur = g.node(xy) if ok else None
                if cur is not None and prev is not None and prev_ok:
                    if sidewalk_poly.buffer(.3).contains(LineString([prev_xy, xy])): g.add(prev, cur, 'strip', road=road['id'])
                prev, prev_ok, prev_xy = cur, ok, xy
            # Synthetic crossing near each road end that touches another road (a junction).
        for end in (0, 1):
            p_end = Point(line.coords[0 if end == 0 else -1])
            touching = [scene['roads'][j] for j in road_tree.query(p_end.buffer(1.5), predicate='intersects') if j != ri]
            if not touching: continue
            other_w = max(float(r.get('width_m', 6)) for r in touching)
            d = other_w / 2 + 2.5
            if line.length < d + 2: continue
            s = d if end == 0 else line.length - d
            c = line.interpolate(s); c2 = line.interpolate(min(line.length, s + .5) if end == 0 else max(0, s - .5))
            vx, vy = c2.x - c.x, c2.y - c.y; L = math.hypot(vx, vy) or 1; nx, ny = -vy / L, vx / L
            a = (c.x + nx * (w / 2 + .75), c.y + ny * (w / 2 + .75)); b = (c.x - nx * (w / 2 + .75), c.y - ny * (w / 2 + .75))
            if mapped_tree is not None and len(mapped_tree.query(Point(c.x, c.y).buffer(w / 2 + 5), predicate='intersects')): continue
            if not (sidewalk_poly.buffer(.3).contains(Point(a)) and sidewalk_poly.buffer(.3).contains(Point(b))): continue
            strip_ends.append((a, b, road, c))
    for a, b, road, c in strip_ends:
        na, nb = g.node(a), g.node(b)
        g.add(na, nb, 'crossing', synthetic=True, road=road['id'],
              signal=road.get('tags', {}).get('highway') in ('primary', 'secondary', 'trunk'))
    # Published signalised crosswalks (traffic_signals_v1): add any kerb-to-kerb crosswalk the walk graph does not already have.
    tsv0 = scene.get('traffic_signals_v1'); added_cw = 0
    if isinstance(tsv0, dict):
        have = [(np.array(g.nodes[k[0]]), np.array(g.nodes[k[1]])) for k, e in g.edges.items() if e['kind'] == 'crossing']
        for c in tsv0.get('controllers', []):
            for cw in c.get('crosswalks', []):
                a_, b_ = np.array(cw['centreline_enu'][0], float), np.array(cw['centreline_enu'][-1], float); m = (a_ + b_) / 2
                d = (b_ - a_) / max(1e-9, float(np.hypot(*(b_ - a_))))
                if any(float(np.hypot(*((p0 + p1) / 2 - m))) < 3. and abs(float(np.dot(d, (p1 - p0) / max(1e-9, float(np.hypot(*(p1 - p0))))))) > .85 for p0, p1 in have): continue
                if not (core.contains(Point(*a_)) and core.contains(Point(*b_))): continue
                # Kerb ends sit on the road edge: extend 0.6 m onto the footway so the ends join walkable corridors.
                ea, eb = a_ - d * .6, b_ + d * .6
                g.add(g.node(tuple(ea)), g.node(tuple(eb)), 'crossing', synthetic=True, signal=True, crosswalk=cw['id'], width_tag=float(cw.get('width_m', 3.)))
                added_cw += 1
    # crowds v4: unsignalised crosswalks with vehicle yield windows (pedestrian_crossings_v1 from the traffic preparation).
    import crowd_v4_layers as v4
    added_yield = 0
    for r in v4.published_yield_crosswalks(scene):
        have = [(np.array(g.nodes[k[0]]), np.array(g.nodes[k[1]])) for k, e in g.edges.items() if e['kind'] == 'crossing']
        a_, b_ = np.array(r['centreline_enu'][0], float), np.array(r['centreline_enu'][-1], float); m = (a_ + b_) / 2
        d = (b_ - a_) / max(1e-9, float(np.hypot(*(b_ - a_))))
        if any(float(np.hypot(*((p0 + p1) / 2 - m))) < 3. and abs(float(np.dot(d, (p1 - p0) / max(1e-9, float(np.hypot(*(p1 - p0))))))) > .85 for p0, p1 in have): continue
        if not (core.contains(Point(*a_)) and core.contains(Point(*b_))): continue
        ea, eb = a_ - d * .6, b_ + d * .6
        g.add(g.node(tuple(ea)), g.node(tuple(eb)), 'crossing', synthetic=True, signal=False, yield_crossing=r['id'], width_tag=float(r.get('width_m', 3.)))
        added_yield += 1
    log(f'graph after strips nodes={len(g.nodes)} edges={len(g.edges)} published_crosswalks_added={added_cw} yield_crosswalks_added={added_yield} {time.time()-t0:.1f}s')

    # ------------------------------------------------------------------ snap near-coincident nodes, link strips
    P = np.array(g.nodes)
    deg = defaultdict(int)
    for a, b in g.edges: deg[a] += 1; deg[b] += 1
    tree = shapely.STRtree(shapely.points(P))
    for i in range(len(P)):
        if deg[i] > 1: continue
        near = tree.query(Point(P[i]).buffer(4.0))
        best = None
        for j in near:
            if j == i or (min(i, j), max(i, j)) in g.edges: continue
            d = float(np.hypot(*(P[j] - P[i])))
            if d < .05: d = .05
            seg = LineString([P[i], P[j]])
            if soft.contains(np.array([P[i] + (P[j] - P[i]) * f for f in (.25, .5, .75)])).any(): continue
            if best is None or d < best[0]: best = (d, j)
        if best: g.add(i, best[1], 'link')

    # ------------------------------------------------------------------ validate edges & measure corridor widths
    split_long(g, 10.)
    P = np.array(g.nodes); keep = {}
    rejected = defaultdict(int)
    deck_area = None
    if DECKS:                                     # infrastructure v2: deck walkways are walkable over water / roads below
        from infrastructure_v1 import deck_walk_triangles
        _dt = deck_walk_triangles(scene)
        if len(_dt):
            deck_area = shapely.union_all(shapely.polygons(_dt[:, :, :2])).buffer(.3)
    for k, e in g.edges.items():
        a, b = P[k[0]], P[k[1]]; L = float(np.hypot(*(b - a)))
        if L < .05: rejected['short'] += 1; continue
        n = max(2, math.ceil(L / .5) + 1); s = np.linspace(0, 1, n)[:, None]; pts = a + (b - a) * s
        crossing = e['kind'] == 'crossing'
        blk = hard if crossing else soft
        inside = blk.contains(pts)
        if deck_area is not None:
            inside = inside & ~shapely.contains_xy(deck_area, pts[:, 0], pts[:, 1])
        if inside[1:-1].any() if n > 2 else inside.any():
            # Mapped sidewalks drawn over the rendered road: keep only when the violation is tiny at the ends.
            rejected['blocked_' + e['kind']] += 1; continue
        d = (b - a) / L; left = (-d[1], d[0]); right = (d[1], -d[0])
        cap = CAP_HALF_W[KIND[e['kind']]]
        if e.get('width_tag'): cap = min(cap, max(.6, e['width_tag'] / 2))
        lw = blk.side_clearance(a, b, 1, cap); rw = blk.side_clearance(a, b, -1, cap)  # exact (v4: sampled rays missed corners)
        if deck_area is not None and shapely.contains_xy(deck_area, pts[:, 0], pts[:, 1]).all():
            # on a deck walkway: clearance to the walkway edges (railings), not to the water / road below
            edge = deck_area.boundary; m_ = (a + b) / 2
            half = float(edge.distance(shapely.Point(m_)))
            lw = min(cap, half); rw = min(cap, half)
        if lw + rw < .9: rejected['narrow_' + e['kind']] += 1; continue
        keep[k] = dict(e, lw=round(lw, 3), rw=round(rw, 3), length=L)
    g.edges = keep
    log(f'validated edges {len(keep)} rejected {dict(rejected)} {time.time()-t0:.1f}s')

    # ------------------------------------------------------------------ keep sizeable connected components
    comp = components(len(g.nodes), list(g.edges))
    comp_len = defaultdict(float)
    for k, e in g.edges.items(): comp_len[comp[k[0]]] += e['length']
    good = {c for c, L in comp_len.items() if L >= 40}
    g.edges = {k: e for k, e in g.edges.items() if comp[k[0]] in good}
    used = sorted({i for k in g.edges for i in k}); remap = {o: n for n, o in enumerate(used)}
    nodes = [g.nodes[i] for i in used]
    edges = [(remap[a], remap[b], e) for (a, b), e in g.edges.items()]
    P = np.array(nodes)
    # True free-disc radius at every node (joins corridors at corners): clearance to buildings/water, and to rendered
    # asphalt unless the node belongs to a crossing.
    cross_nodes = {i for a, b, e in edges if e['kind'] == 'crossing' for i in (a, b)}
    node_radius = []
    for i, xy in enumerate(nodes):
        pt = Point(xy); r = 3.0
        for blk in ((hard,) if i in cross_nodes else (soft,)):
            if blk.tree is not None:
                near = blk.tree.query(pt.buffer(3.0))
                if len(near): r = min(r, float(shapely.union_all(blk.geoms[near]).distance(pt)))
        node_radius.append(round(r, 3))
    total_len = sum(e['length'] for _, _, e in edges)
    log(f'final graph nodes={len(nodes)} edges={len(edges)} length_m={total_len:.0f} components={len(good)}')
    if len(edges) < 4: raise ValueError('Scene has too little walkable network for a crowd')
    edge_lines = shapely.linestrings([[nodes[a], nodes[b]] for a, b, _ in edges]); etree = shapely.STRtree(edge_lines)

    # ------------------------------------------------------------------ crowds v4 cycling network (before the raster: cyclists need heights)
    conv = (scene.get('lanes_v1') or {}).get('conventions')
    if conv is None:
        from lane_model_v1 import conventions
        conv = conventions(lat0, lon0)
    cyc = v4.cycling_layer(scene, osm, core, hard, conv, local_point, lat0, lon0, log)
    PB = np.vstack([P, np.array(cyc['nodes'])]) if cyc['nodes'] else P

    # ------------------------------------------------------------------ height raster
    pad = 6.; x0 = math.floor(PB[:, 0].min() - pad); y0 = math.floor(PB[:, 1].min() - pad)
    W = int(math.ceil((PB[:, 0].max() + pad - x0) / CELL_M)); H = int(math.ceil((PB[:, 1].max() + pad - y0) / CELL_M))
    gx = x0 + (np.arange(W) + .5) * CELL_M; gy = y0 + (np.arange(H) + .5) * CELL_M
    xx, yy = np.meshgrid(gx, gy)
    z = height.height(np.column_stack((xx.ravel(), yy.ravel()))).reshape(H, W).astype(np.float64)
    terr = z.copy()
    # drawn tops (TruthRoads.cpp): asphalt baked z + 4 cm; sidewalk = street_ground_v1 layer (kerb reveal, drop kerbs) when
    # present, else baked z + 18 cm. Feet stand on the surface people see (no sinking into the sidewalk slab).
    import street_ground_v1 as SGv
    raster_triangles(z, x0, y0, CELL_M, asphalt_tris, lift=SGv.ASPHALT_OFFSET_M)
    sw_top = SGv.drawn_sidewalk_triangles(scene)
    if len(sw_top):
        a_ = sw_top[:, 1, :2] - sw_top[:, 0, :2]; b_ = sw_top[:, 2, :2] - sw_top[:, 0, :2]
        sw_top = sw_top[np.abs(a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]) > 1e-10]
    raster_triangles(z, x0, y0, CELL_M, sw_top)
    if DECKS:                                     # infrastructure v2: walkway tops on bridge decks (feet on the deck)
        from infrastructure_v1 import deck_walk_triangles
        raster_triangles(z, x0, y0, CELL_M, deck_walk_triangles(scene))
    zf = z.astype('<f4')
    log(f'height raster {W}x{H} lifted_cells={(z>terr+.01).sum()} {time.time()-t0:.1f}s')

    def zat(xy):
        i = min(W - 1, max(0, int((xy[0] - x0) / CELL_M))); j = min(H - 1, max(0, int((xy[1] - y0) / CELL_M)))
        return float(z[j, i])

    # ------------------------------------------------------------------ destinations & idle spots
    def snap(xy, maxd=25.):
        p = Point(xy); i, = etree.query_nearest(p, max_distance=maxd, all_matches=False) if True else (None,)
        return int(i)
    dests = []; idle = []
    use_w = {'commercial': 4., 'retail': 5., 'hotel': 3., 'office': 3., 'university': 3., 'school': 2., 'apartments': 2., 'civic': 2.,
             'public': 2., 'residential': 1., 'house': .5, 'church': 1.5, 'train_station': 6., 'transportation': 4.}
    commercial_pts = []
    for b, poly in building_rows:
        if not core.contains(poly.centroid): continue
        fd = b.get('facade_detail') or {}; ring = (b.get('roof_detail') or {}).get('wall_ring')
        i = fd.get('entry_edge', -1)
        try: i = int(i)
        except (TypeError, ValueError): i = -1
        if fd.get('use') in ('canopy', 'industrial', 'parking', 'garage') or not ring or i < 0 or i >= len(ring): continue
        a, c = ring[i], ring[(i + 1) % len(ring)]
        mx, my = (a[0] + c[0]) / 2, (a[1] + c[1]) / 2; L = math.hypot(c[0] - a[0], c[1] - a[1]) or 1
        nx, ny = (c[1] - a[1]) / L, -(c[0] - a[0]) / L
        if poly.contains(Point(mx + nx * .5, my + ny * .5)): nx, ny = -nx, -ny
        door = (mx + nx * .9, my + ny * .9)
        if hard.contains(np.array([door]))[0]: continue
        try: e = snap(door, 30.)
        except ValueError: continue
        ea, eb, ed = edges[e]; A, B = np.array(nodes[ea]), np.array(nodes[eb]); AB = B - A
        tproj = float(np.clip(np.dot(np.array(door) - A, AB) / max(1e-9, AB @ AB), 0, 1)); foot = A + AB * tproj
        link_ok = not hard.contains(np.array([np.array(door) + (foot - np.array(door)) * f for f in (.3, .6, .9)])).any()
        if not link_ok: continue
        btype = (b.get('tags') or {}).get('building', 'yes'); use = fd.get('use', 'unknown')
        tags = b.get('tags') or {}
        wgt = use_w.get(btype, use_w.get(use, 1.)) * math.sqrt(max(1., float(fd.get('floors') or 1)))
        if 'shop' in tags or 'amenity' in tags: wgt *= 2
        dests.append(dict(kind='entrance', xy=[round(door[0], 3), round(door[1], 3)], z=round(zat(door), 3), edge=e, t=round(tproj, 4),
                          weight=round(wgt, 3), building=str(b.get('id')), use=use, facing=round(math.atan2(-ny, -nx), 4)))
        if use in ('commercial',) or btype in ('retail', 'commercial', 'hotel', 'office'):
            commercial_pts.append(door)
            if hash01(scene_name, 'idle', b.get('id')) < .55:
                ix, iy = door[0] + nx * 1.6 + ny * 1.2, door[1] + ny * 1.6 - nx * 1.2
                if not soft.contains(np.array([[ix, iy]]))[0]:
                    idle.append(dict(xy=[round(ix, 3), round(iy, 3)], z=round(zat((ix, iy)), 3), radius=1.2, weight=round(wgt, 3), kind='storefront'))
    for pid, poly in plazas:
        c = poly.representative_point()
        try: e = snap((c.x, c.y), 15.)
        except ValueError: continue
        dests.append(dict(kind='plaza', xy=[round(c.x, 3), round(c.y, 3)], z=round(zat((c.x, c.y)), 3), edge=e, t=.5, weight=2., building=None, use='plaza', facing=0.))
        for k in range(4):
            q = poly.buffer(-2).representative_point() if k == 0 else Point(c.x + 4 * math.cos(k * 2.1), c.y + 4 * math.sin(k * 2.1))
            if poly.contains(q) and not soft.contains(np.array([[q.x, q.y]]))[0]:
                idle.append(dict(xy=[round(q.x, 3), round(q.y, 3)], z=round(zat((q.x, q.y)), 3), radius=1.6, weight=4., kind='plaza'))
    # Boundary exits: dead-end nodes near the core edge.
    degree = defaultdict(int)
    for a, b, _ in edges: degree[a] += 1; degree[b] += 1
    edge_of = {}
    for ei, (a, b, _) in enumerate(edges): edge_of.setdefault(a, ei); edge_of.setdefault(b, ei)
    boundary = core.boundary
    for n, d in degree.items():
        if d == 1 and boundary.distance(Point(nodes[n])) < 20:
            ei = edge_of[n]; a, b, _ = edges[ei]
            dests.append(dict(kind='boundary', xy=[round(nodes[n][0], 3), round(nodes[n][1], 3)], z=round(zat(nodes[n]), 3), edge=ei, t=0. if a == n else 1.,
                              weight=3., building=None, use='exit', facing=0.))
    # Pass-through waypoints spread trips over the whole network (people walking somewhere off-scene / along blocks).
    acc = 0.
    for ei, (a, b, e) in enumerate(edges):
        if e['kind'] not in ('sidewalk', 'strip', 'footway', 'plaza'): continue
        acc += e['length']
        if acc < 45: continue
        acc = 0.; xy = ((nodes[a][0] + nodes[b][0]) / 2, (nodes[a][1] + nodes[b][1]) / 2)
        dests.append(dict(kind='waypoint', xy=[round(xy[0], 3), round(xy[1], 3)], z=round(zat(xy), 3), edge=ei, t=.5, weight=1.2, building=None, use='waypoint', facing=0.))
    # ------------------------------------------------------------------ OSM point features (transit stops, benches, shops)
    pois, poi_source = fetch_pois(scene, network=fetch)
    poi_stats = defaultdict(int)
    if pois:
        ent = [d for d in dests if d['kind'] == 'entrance']; etree_d = shapely.STRtree(shapely.points(np.array([d['xy'] for d in ent]))) if ent else None
        for el in pois.get('elements', []):
            if el.get('type') != 'node': continue
            tags = el.get('tags', {}); xy = local_point(el['lat'], el['lon'], lat0, lon0, None)[:2]
            if not core.contains(Point(xy)): continue
            transit = tags.get('highway') == 'bus_stop' or tags.get('public_transport') in ('platform', 'station') or \
                tags.get('railway') in ('tram_stop', 'station', 'halt', 'subway_entrance') or tags.get('amenity') in ('bus_station', 'ferry_terminal')
            if transit:
                if hard.contains(np.array([xy]))[0]: poi_stats['transit_blocked'] += 1; continue
                try: e = snap(xy, 20.)
                except ValueError: poi_stats['transit_unreachable'] += 1; continue
                ea, eb, ed = edges[e]; A, B = np.array(nodes[ea]), np.array(nodes[eb]); AB = B - A
                tp = float(np.clip(np.dot(np.array(xy) - A, AB) / max(1e-9, AB @ AB), 0, 1)); foot = A + AB * tp
                if float(np.hypot(*(foot - np.array(xy)))) > 12: poi_stats['transit_far'] += 1; continue
                big = tags.get('railway') in ('station', 'subway_entrance') or tags.get('public_transport') == 'station' or tags.get('amenity') == 'bus_station'
                # Waiting spot on the walkway next to the stop; riders face the nearest rendered road.
                face = 0.
                near = road_tree.query_nearest(Point(*foot), all_matches=False)
                if len(near):
                    q = shapely.ops.nearest_points(road_lines[int(near[0])], Point(*foot))[0]; face = math.atan2(q.y - foot[1], q.x - foot[0])
                dests.append(dict(kind='transit', xy=[round(float(foot[0]), 3), round(float(foot[1]), 3)], z=round(zat(foot), 3), edge=e, t=round(tp, 4),
                                  weight=6. if big else 3.5, building=None, use='transit', facing=round(face, 4), osm_node=el['id']))
                poi_stats['transit'] += 1
            elif tags.get('amenity') == 'bench' or tags.get('leisure') == 'picnic_table':
                if soft.contains(np.array([xy]))[0]: poi_stats['bench_blocked'] += 1; continue
                if not len(etree.query(Point(xy).buffer(6.))): poi_stats['bench_far'] += 1; continue
                idle.append(dict(xy=[round(xy[0], 3), round(xy[1], 3)], z=round(zat(xy), 3), radius=.9, weight=1.5, kind='bench'))
                poi_stats['bench'] += 1
            elif ('shop' in tags or tags.get('amenity') in ('cafe', 'restaurant', 'fast_food', 'bar', 'pub', 'bank', 'pharmacy', 'library', 'cinema', 'theatre')) and etree_d is not None:
                i = etree_d.query_nearest(Point(xy), max_distance=25., all_matches=False)
                if len(i): ent[int(i[0])]['weight'] = round(min(ent[int(i[0])]['weight'] * 1.5, 60.), 3); poi_stats['poi_boosted_entrances'] += 1
    if not dests: raise ValueError('No reachable destinations')
    log(f'destinations {len(dests)} idle {len(idle)} pois={dict(poi_stats)} {time.time()-t0:.1f}s')

    # ------------------------------------------------------------------ edge density weights (land use)
    ctree = shapely.STRtree(shapely.points(np.array(commercial_pts))) if commercial_pts else None
    weights = []
    for (a, b, e), line in zip(edges, edge_lines):
        m = line.interpolate(.5, normalized=True)
        w = 1.
        if ctree is not None: w += 1.5 * min(6, len(ctree.query(m.buffer(40))))
        if e['kind'] in ('plaza',): w += 1
        if e['kind'] in ('crossing', 'link', 'steps'): w *= .3
        weights.append(round(w, 3))

    # ------------------------------------------------------------------ signals
    scene_signals = None; signal_source = 'synthetic_two_phase'
    for key in SIGNAL_KEYS:
        if isinstance(scene.get(key), list): scene_signals = scene[key]; signal_source = 'scene:' + key; break
    signals = []; crossings = [i for i, (_, _, e) in enumerate(edges) if e['kind'] == 'crossing']
    sig_cross = [i for i in crossings if edges[i][2].get('signal')]
    groups = []
    if sig_cross:
        mids = np.array([[(nodes[edges[i][0]][0] + nodes[edges[i][1]][0]) / 2, (nodes[edges[i][0]][1] + nodes[edges[i][1]][1]) / 2] for i in sig_cross])
        label = -np.ones(len(sig_cross), int); nxt = 0
        for i in range(len(sig_cross)):
            if label[i] >= 0: continue
            stack = [i]; label[i] = nxt
            while stack:
                j = stack.pop()
                for k in np.where((label < 0) & (np.hypot(*(mids - mids[j]).T) < 28))[0]: label[k] = nxt; stack.append(k)
            nxt += 1
        for c in range(nxt):
            members = [sig_cross[i] for i in np.where(label == c)[0]]
            centre = mids[label == c].mean(0)
            axes = [math.atan2(nodes[edges[i][1]][1] - nodes[edges[i][0]][1], nodes[edges[i][1]][0] - nodes[edges[i][0]][0]) % math.pi for i in members]
            ref = axes[0]
            cycle = 80. if len(members) >= 3 else 60.; offset = round(hash01(scene_name, 'signal', c) * cycle, 3)
            timing = dict(cycle_s=cycle, offset_s=offset, phases=[dict(walk_start_s=0., walk_s=cycle * .3, flash_s=cycle * .12),
                                                                   dict(walk_start_s=cycle * .5, walk_s=cycle * .3, flash_s=cycle * .12)])
            if scene_signals is not None:
                timing['source'] = signal_source  # adapter: scene timing (if parseable) overrides synthetic values below
            sid = len(signals); signals.append(dict(id=sid, centre=[round(float(centre[0]), 2), round(float(centre[1]), 2)], **timing))
            for i, ax in zip(members, axes):
                dlt = abs(math.remainder(ax - ref, math.pi))
                edges[i][2]['signal_id'] = sid; edges[i][2]['phase'] = 0 if dlt < math.pi / 4 else 1
    if isinstance(scene_signals, list):
        for s in signals:
            best = None
            for item in scene_signals:
                pos = item.get('position') or item.get('position_enu_m') or item.get('xy') if isinstance(item, dict) else None
                if not pos: continue
                d = math.hypot(pos[0] - s['centre'][0], pos[1] - s['centre'][1])
                if d < 40 and (best is None or d < best[0]): best = (d, item)
            if best:
                it = best[1]
                for f in ('cycle_s', 'offset_s'):
                    if isinstance(it.get(f), (int, float)): s[f] = float(it[f])
                s['source'] = signal_source
    # traffic_signals_v1: exact pedestrian timelines of the traffic controllers (shared dataset clock).
    tsv = scene.get('traffic_signals_v1')
    signal_audit = {}
    if isinstance(tsv, dict) and not any(c.get('crosswalks') for c in tsv.get('controllers', [])):
        signal_audit = dict(note='traffic_signals_v1 present but publishes no crosswalks; synthetic pedestrian timing kept', controllers=len(tsv.get('controllers', [])))
    if isinstance(tsv, dict) and any(c.get('crosswalks') for c in tsv.get('controllers', [])):
        walks = []
        for c in tsv['controllers']:
            for cw in c.get('crosswalks', []):
                tl, chk = pedestrian_timeline(cw['pedestrian'], float(c['cycle_s']), float(tsv.get('duration_s', c['cycle_s'])))
                a_, b_ = np.array(cw['centreline_enu'][0]), np.array(cw['centreline_enu'][-1])
                walks.append(dict(controller=c['id'], id=cw['id'], a=a_, b=b_, width=float(cw.get('width_m', 3.)), timeline=tl, check=chk,
                                  cycle=float(c['cycle_s']), centre=np.array(c['position_enu'][:2], float)))
        signals = []; matched = derived = 0; by_walk = {}
        for i in crossings:
            e = edges[i][2]; A, B = np.array(nodes[edges[i][0]]), np.array(nodes[edges[i][1]]); m = (A + B) / 2; d = (B - A) / max(1e-9, np.hypot(*(B - A)))
            best = None
            for k, w in enumerate(walks):
                wd = (w['b'] - w['a']); wl = max(1e-9, float(np.hypot(*wd))); wd = wd / wl
                tproj = float(np.clip(np.dot(m - w['a'], wd), 0, wl)); dist = float(np.hypot(*(m - (w['a'] + wd * tproj))))
                par = abs(float(np.dot(d, wd)))
                if par > .85 and dist < max(3., w['width'] + 1.) and (best is None or dist < best[0]): best = (dist, k, 'matched')
            if best is None:
                for k, w in enumerate(walks):
                    wd = (w['b'] - w['a']); wd = wd / max(1e-9, float(np.hypot(*wd))); par = abs(float(np.dot(d, wd)))
                    dc = float(np.hypot(*(m - w['centre'])))
                    if par > .85 and dc < 35. and (best is None or (best[2] == 'derived' and dc < best[0])): best = (dc, k, 'derived')
            for key in ('signal_id', 'phase'): e.pop(key, None)
            if best is None: continue
            k = best[1]
            if k not in by_walk:
                w = walks[k]; by_walk[k] = len(signals)
                signals.append(dict(id=len(signals), centre=[round(float(w['centre'][0]), 2), round(float(w['centre'][1]), 2)], cycle_s=w['cycle'], offset_s=0.,
                                    phases=[], timeline=w['timeline'], source='scene:traffic_signals_v1', controller=w['controller'], crosswalk=w['id']))
            e['signal_id'] = by_walk[k]; e['phase'] = 0
            matched += best[2] == 'matched'; derived += best[2] == 'derived'
        signal_source = 'scene:traffic_signals_v1'
        sig_cross = [i for i in crossings if 'signal_id' in edges[i][2]]
        signal_audit = dict(crosswalks_published=len(walks), crossings_matched=matched, crossings_parallel_at_controller=derived,
                            periodicity_checks=sum(w['check']['checked'] for w in walks), periodicity_mismatches=sum(w['check']['mismatched'] for w in walks),
                            clock=tsv.get('clock'))
    log(f'signals {len(signals)} signalised_crossings {len(sig_cross)} unsignalised {len(crossings)-len(sig_cross)} source={signal_source} {signal_audit}')

    # ------------------------------------------------------------------ static obstacles (trunks, poles) near corridors
    obstacles = []
    def add_obstacle(xy, r, kind):
        p = Point(xy)
        if not etree.query(p.buffer(r + 3.), predicate='intersects').size: return
        obstacles.append([round(xy[0], 3), round(xy[1], 3), r, kind])
    for tr in scene.get('vegetation', {}).get('instances', []):
        pos = tr.get('position')
        if pos and core.contains(Point(pos[:2])): add_obstacle(pos[:2], .35, 0)
    for f in scene.get('street_lighting', {}).get('fixtures', []):
        pos = f.get('position')
        if pos: add_obstacle(pos[:2], .15, 1)
    for f in scene.get('utilities', {}).get('poles', []):
        pos = f.get('position') or f.get('position_enu_m')
        if pos: add_obstacle(pos[:2], .18, 2)
    # street furniture v1 (tools/prepare_street_furniture_v1.py): bins, racks, shelters, posts, parked two-wheelers, street trees
    for o in (scene.get('street_furniture_v1') or {}).get('obstacles') or []:
        if core.contains(Point(o[0], o[1])): add_obstacle(o[:2], float(o[2]), 3)

    # ------------------------------------------------------------------ crowds v3 layers (appearance, seating, queues, vehicles)
    import crowd_v3_layers as v3
    from regional_appearance_v1 import appearance_for
    v3_block = dict(schema_version=1, appearance=appearance_for(lat0, lon0))
    props, seats, seat_dests, seat_stats = v3.place_props(pois, lat0, lon0, local_point, core, nodes, edges, node_radius, etree, edge_lines, soft, zat, log)
    first_seat_dest = len(dests); dests.extend(seat_dests)
    walk_union = v3.corridor_polys(nodes, edges, node_radius).buffer(-.3)
    queues = {str(k): v3.queue_slots(d, nodes, edges, lambda q: walk_union.contains(Point(float(q[0]), float(q[1])))) for k, d in enumerate(dests) if d['kind'] == 'transit'}
    v3_block.update(seating=dict(props=props, seats=seats, first_seat_destination=first_seat_dest, stats=seat_stats,
                                 meshes='CC0 procedural bench / cafe_chair / cafe_table (tools/bake_crowd_v3_blender.py)'),
                    queues=dict(slots=queues, spacing_m=.75), vehicles=v3.vehicle_layers(scene, nodes, edges, dests, log))
    log(f'v3 queues at {len(queues)} stops; appearance {v3_block["appearance"]["country"]}')
    v4_block = dict(schema_version=1, yield_crossings=v4.yield_windows(scene, nodes, edges), cycling=v4.finish_cycling(cyc, scene, nodes, edges, log))
    log(f'v4 yield {(v4_block["yield_crossings"] or {}).get("crowd_edges_with_windows")} crossings; cycling share {cyc["priors"]["share"]} '
        f'({cyc["priors"]["basis"]}) expected midday cyclists {v4_block["cycling"]["expected_cyclists_midday"]}')

    # ------------------------------------------------------------------ recommended population
    commercial = sum(1 for d in dests if d['kind'] == 'entrance' and d['use'] == 'commercial')
    density = .05 + .1 * min(1., commercial / 60.)  # people per metre of walkway at midday
    recommended = int(min(3000, max(60, total_len * density)))

    out_dir = ROOT / 'data/crowds'; out_dir.mkdir(parents=True, exist_ok=True)
    hpath = out_dir / f'{scene_name}_crowd_v1_height.bin'
    tmp = hpath.with_name(hpath.name + '.tmp'); tmp.write_bytes(zf.tobytes()); os.replace(tmp, hpath)  # atomic (runtime / renders read it)
    gen = Path(__file__)
    doc = dict(schema_version=2, model='crowd_navigation_v1', scene=dict(name=scene_name, sha256=scene_sha, file=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)),
               generator=dict(file='tools/prepare_crowd_v1.py', sha256=sha_file(gen)), osm_source=osm_source,
               height=dict(file=hpath.relative_to(ROOT).as_posix(), sha256=sha_file(hpath), x0=x0, y0=y0, cell_m=CELL_M, width=W, height=H,
                           model='max(rendered runtime terrain, asphalt mesh, sidewalk mesh) at cell centres, float32 little-endian, row 0 = south'),
               nodes=[[round(x, 3), round(y, 3)] for x, y in nodes],
               edges=[[a, b, KIND[e['kind']], e['lw'], e['rw'], e.get('signal_id', -1), e.get('phase', -1)] for a, b, e in edges],
               node_radius=node_radius,
               edge_fields=['a', 'b', 'kind', 'left_half_width_m', 'right_half_width_m', 'signal_id', 'signal_phase'],
               kinds={k: v for k, v in KIND.items()}, edge_weights=weights, destinations=dests, idle_spots=idle, signals=signals,
               signal_source=signal_source, signal_audit=signal_audit, climate=scene_climate(scene), crowd_v3=v3_block, crowd_v4=v4_block, poi_source=poi_source, poi_stats=dict(poi_stats), obstacles=obstacles, obstacle_fields=['x', 'y', 'radius_m', 'kind(0 tree,1 light,2 pole,3 street furniture)'],
               population=dict(recommended=recommended, density_per_m_midday=round(density, 4), walkway_length_m=round(total_len, 1)),
               stats=dict(mapped_edges=mapped_count, rejected=dict(rejected), plazas=len(plazas), commercial_entrances=commercial,
                          signalised_crossings=len(sig_cross), crossings=len(crossings)),
               limitations=['Mapped OSM footways are trusted where they clear rendered asphalt/buildings; edges drawn over rendered road surface are dropped.',
                            'Synthetic signal timings unless the scene provides a supported signal key; no actuated or vehicle-coupled control.',
                            'Entrances are the rendered procedural doors (facade_detail entry edge), not surveyed entrances.',
                            'Steps/levels/indoor/bridge/tunnel footways are excluded.']
                           + ([] if osm else ['No OSM highway response covers the scene: only rendered sidewalk strips are walkable (narrow corridors, '
                                              'no separately mapped sidewalks, footways or pedestrian areas).']))
    if DEBUG_PLOT:
        debug_plot(DEBUG_PLOT, asphalt, sidewalk_poly, buildings, nodes, edges, dests, idle, plazas)
    out = out_dir / f'{scene_name}_crowd_v1.json'
    tmp = out.with_name(out.name + '.tmp'); tmp.write_text(json.dumps(doc, separators=(',', ':')) + '\n'); os.replace(tmp, out)  # atomic
    log(f'wrote {out} ({out.stat().st_size/1e6:.1f} MB) recommended={recommended} {time.time()-t0:.1f}s')
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('scene'); p.add_argument('--scene-directory', type=Path, default=ROOT / 'data/scenes')
    p.add_argument('--fetch-pois', action='store_true'); p.add_argument('--debug-plot', type=Path)
    a = p.parse_args(); DEBUG_PLOT = a.debug_plot; prepare(a.scene, a.scene_directory, a.fetch_pois)
