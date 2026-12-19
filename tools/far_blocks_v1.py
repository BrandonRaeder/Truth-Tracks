"""MIT. Far city ring: plain OSM building blocks beyond the surrounding-building collar, for wide city flyovers.

The collar (prepare_context_features*, surroundings.features) carries detailed display buildings to its feature radius.
This optional layer adds simpler blocks from there out to --radius-km (default 8 km), or further inside an optional view
wedge (--wedge AZIMUTH HALF_WIDTH RADIUS_KM; azimuth in degrees clockwise from north) for one-direction flyovers:

  * buildings and building parts (parts replace outlines) from one bulk read of a pinned Overture Maps buildings release
    (--source overture, default; ODbL, includes OSM) or from tiled Overpass (--source osm; failed tiles recorded as missing);
  * footprints simplified for distance (no courtyards), mapped height / levels / min_height, else an explicit 8 m prior;
  * bases on the displayed surroundings terrain (context_features.SurfaceSampler); blocks off the terrain are dropped;
  * a display budget (blocks / vertices) filled tallest-and-largest first (score = height * sqrt(area)), so a budget cut
    removes small low buildings that are sub-pixel at that range and already visible in the imagery;
  * compact binary blocks (TTFB v1) read by Source/TruthTracks/TruthFarBlocks.cpp; same material as the collar.

Display only: no collision, traffic, labels or surveyed facades. Location-independent; nothing is tuned to a city.

  python tools/far_blocks_v1.py SCENE.json [SCENE2.json ...] [--radius-km 8] [--wedge 200 35 15]
"""
import argparse
import hashlib
import json
import math
import struct
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, box, Point

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from context_features import buildings, SurfaceSampler, digest  # noqa: E402
from prepare_scene import number  # noqa: E402
from download_cache import DownloadCache  # noqa: E402
import osm_tiled_overpass_v1 as tiled  # noqa: E402

SCHEMA = 1
DEFAULT_HEIGHT_M = 8.0
LEVEL_M = 3.2
MAX_BLOCK_VERTS = 64


def query(bbox):
    s, w, n, e = bbox; bb = ','.join('%.7f' % v for v in (s, w, n, e))
    return ('[out:json][timeout:180];(way["building"](%s);way["building:part"](%s);relation["building"]["type"="multipolygon"](%s);'
            'relation["building:part"]["type"="multipolygon"](%s););out geom;' % (bb, bb, bb, bb))


def fetch(bbox, cache, state, log, depth=0):
    """Elements of one tile from Overpass with backoff; split into quarters twice at most; None when unavailable."""
    for attempt in range(4):
        for endpoint in tiled.ENDPOINTS:
            url = endpoint + '?' + urllib.parse.urlencode({'data': query(bbox)})
            try:
                path, meta = tiled.http_get(cache, url, 96 * 1024**2, state)
                raw = json.loads(path.read_bytes())
                if raw.get('remark') or not isinstance(raw.get('elements'), list):
                    raise ValueError('Incomplete Overpass response: ' + str(raw.get('remark'))[:120])
                log.append({'bbox': bbox, 'depth': depth, 'endpoint': endpoint, 'sha256': meta['sha256'], 'elements': len(raw['elements'])})
                return raw['elements']
            except Exception as error:  # 429 / 504 / timeout / size / remark
                last = type(error).__name__ + ': ' + str(error)[:160]
                if 'exceeds' in last or 'Incomplete' in last or 'runtime' in last.lower():
                    break  # too dense for one request: split
        else:
            time.sleep(20 * (attempt + 1)); continue
        break
    if depth < 2:
        s, w, n, e = bbox; my, mx = (s + n) / 2, (w + e) / 2
        out = []
        for sub in ((s, w, my, mx), (s, mx, my, e), (my, w, n, mx), (my, mx, n, e)):
            got = fetch(sub, cache, state, log, depth + 1)
            if got is None:
                return None
            out += got
        return out
    log.append({'bbox': bbox, 'depth': depth, 'status': 'missing', 'error': last})
    return None


OVERTURE_RELEASE = '2026-10-21.0'   # pinned Overture Maps release (buildings theme, ODbL-1.0; OSM + other open sources)
OVERTURE_ROOT = 's3://overturemaps-us-west-2/release/%s/theme=buildings/type=%s/*'


def to_local(lon, lat, lat0, lon0):
    """Vectorised prepare_scene.local_point (WGS84 curvature at the origin)."""
    a, e2 = 6378137.0, 6.69437999014e-3; phi = math.radians(lat0)
    n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2); m = a * (1 - e2) / (1 - e2 * math.sin(phi) ** 2) ** 1.5
    return np.radians(lon - lon0) * n * math.cos(phi), np.radians(lat - lat0) * m


def overture_records(lat, lon, far):
    """Records like context_features.buildings from one bulk Overture read: buildings plus their parts (parts replace
    outlines), Overture height / num_floors / min_height / min_floor as OSM-style tags."""
    import duckdb
    ky = 111000.0; kx = ky * math.cos(math.radians(lat)); dy = (far + 100) / ky; dx = (far + 100) / kx
    c = duckdb.connect(); c.execute("INSTALL httpfs;LOAD httpfs;INSTALL spatial;LOAD spatial;SET s3_region='us-west-2';")
    where = 'bbox.xmin>%r AND bbox.xmax<%r AND bbox.ymin>%r AND bbox.ymax<%r' % (lon - dx, lon + dx, lat - dy, lat + dy)
    cols = 'id, ST_AsWKB(geometry) AS wkb, height, num_floors, min_height, min_floor'
    rows = {}
    for kind, extra in (('building', ', has_parts, is_underground'), ('building_part', ', building_id')):
        cur = c.execute('SELECT %s%s FROM read_parquet(%r, hive_partitioning=1) WHERE %s' % (cols, extra, OVERTURE_ROOT % (OVERTURE_RELEASE, kind), where))
        rows[kind] = sorted(cur.fetchall(), key=lambda r: r[0])  # deterministic output across reads
    with_parts = {r[6] for r in rows['building_part']}
    records = []
    for kind, data in rows.items():
        for r in data:
            if kind == 'building' and (r[7] or (r[6] and r[0] in with_parts)):
                continue  # underground, or outline replaced by its parts
            geom = shapely.from_wkb(bytes(r[1]))
            def local(g):
                xy = shapely.get_coordinates(g); x, y = to_local(xy[:, 0], xy[:, 1], lat, lon)
                return shapely.set_coordinates(g, np.column_stack([x, y]))
            geom = local(geom)
            if geom.is_empty or geom.geom_type not in ('Polygon', 'MultiPolygon'):
                continue
            tags = {k: str(v) for k, v in (('height', r[2]), ('building:levels', r[3]), ('min_height', r[4]), ('building:min_level', r[5])) if v is not None}
            records.append({'id': 'overture_' + str(r[0]), 'geometry': geom, 'tags': tags, 'part': kind == 'building_part'})
    return records, {'parts': len(rows['building_part']), 'buildings': len(rows['building'])}


ROAD_WIDTH_M = {'motorway': 24, 'trunk': 18, 'primary': 14, 'secondary': 12, 'tertiary': 10, 'residential': 8, 'unclassified': 8, 'service': 6}
TOWER_DEFAULTS = {'communication_tower': (60, 8), 'mobile_phone_tower': (30, 4), 'power_tower': (35, 8), 'observation': (50, 14),
                  'lighting': (25, 2), 'bell_tower': (25, 6), 'water_tower': (30, 12), 'storage_tank': (12, None), 'chimney': (60, 5)}
GREY = [.46, .46, .45]; DECK = [.30, .30, .30]


def _flag_ranges(rules, flag):
    """Fractional [a, b] ranges of a segment carrying `flag` (Overture *_flags rules; between None = whole segment)."""
    out = []
    for r in rules or []:
        if flag in (r.get('values') or []):
            b = r.get('between'); out.append((b[0], b[1]) if b else (0.0, 1.0))
    return out


def add_infrastructure(lat, lon, far, collar, radius, wedge_m, sampler, emit):
    """Raised roads / rail (bridge or level > 0 parts) as decks on piers, plus towers and storage tanks, from the same
    pinned Overture release, emitted as plain blocks. Deck height interpolates the ground at the raised part's two ends,
    with a clearance floor mid-span (no mapped deck elevation exists); unmapped tower heights use per-class defaults."""
    import duckdb
    from shapely.ops import substring
    ky = 111000.0; kx = ky * math.cos(math.radians(lat)); dy = (far + 100) / ky; dx = (far + 100) / kx
    c = duckdb.connect(); c.execute("INSTALL httpfs;LOAD httpfs;INSTALL spatial;LOAD spatial;SET s3_region='us-west-2';")
    where = 'bbox.xmin>%r AND bbox.xmax<%r AND bbox.ymin>%r AND bbox.ymax<%r' % (lon - dx, lon + dx, lat - dy, lat + dy)
    root = 's3://overturemaps-us-west-2/release/%s/' % OVERTURE_RELEASE

    def local(g):
        xy = shapely.get_coordinates(g); x, y = to_local(xy[:, 0], xy[:, 1], lat, lon)
        return shapely.set_coordinates(g, np.column_stack([x, y]))

    def ring_of(poly):
        poly = shapely.geometry.polygon.orient(poly.simplify(.5, preserve_topology=True), 1)
        return list(poly.exterior.coords)[:-1], poly

    def outside(g):
        q = g.representative_point()
        return not collar.contains(q) and in_domain(q.x, q.y, radius, wedge_m)

    def ground(points):
        z = sampler.sample(np.asarray(points, dtype=float))
        return np.where(np.isfinite(z), z, 0.0)  # water / off-terrain: sea level

    report = {'deck_pieces': 0, 'piers': 0, 'towers': 0, 'tanks': 0}
    segs = c.execute("SELECT ST_AsWKB(geometry), subtype, class, road_flags, rail_flags, level_rules FROM read_parquet(%r, hive_partitioning=1) "
                     "WHERE %s AND (road_flags IS NOT NULL OR rail_flags IS NOT NULL OR level_rules IS NOT NULL) ORDER BY id"
                     % (root + 'theme=transportation/type=segment/*', where)).fetchall()
    for wkb, subtype, cls, road_flags, rail_flags, level_rules in segs:
        width = 8.0 if subtype == 'rail' else ROAD_WIDTH_M.get(cls)
        if not width:
            continue
        ranges = _flag_ranges(road_flags, 'is_bridge') + _flag_ranges(rail_flags, 'is_bridge')
        ranges += [(r['between'][0], r['between'][1]) if r.get('between') else (0.0, 1.0) for r in (level_rules or []) if (r.get('value') or 0) > 0]
        if not ranges:
            continue
        line = local(shapely.from_wkb(bytes(wkb)))
        if line.geom_type != 'LineString' or line.length < 5:
            continue
        for a, b in ranges:
            part = substring(line, a, b, normalized=True)
            if part.geom_type != 'LineString' or part.length < 5 or not outside(part):
                continue
            ends = ground([part.coords[0][:2], part.coords[-1][:2]])
            pieces = max(1, math.ceil(part.length / 30.0))
            for k in range(pieces):
                piece = substring(part, k / pieces, (k + 1) / pieces, normalized=True)
                if piece.geom_type != 'LineString' or piece.length < 1:
                    continue
                centre = piece.interpolate(.5, normalized=True); mid = (k + .5) / pieces
                g = float(ground([centre.coords[0][:2]])[0])
                deck = ends[0] + (ends[1] - ends[0]) * mid
                if pieces > 2 and 0 < k < pieces - 1:
                    deck = max(deck, g + 6.0)  # interior of a raised span clears the ground / water below
                poly = piece.buffer(width / 2, cap_style='flat')
                if poly.geom_type != 'Polygon':
                    continue
                ring, poly = ring_of(poly)
                if emit(poly, ring, deck - 1.8, deck, 600.0, DECK, DECK):
                    report['deck_pieces'] += 1
                if k % 2 == 1 and deck - 1.8 > g + 4:
                    ring, pier = ring_of(box(centre.x - 1.5, centre.y - 1.5, centre.x + 1.5, centre.y + 1.5))
                    if emit(pier, ring, g - 2.0, deck - 1.8, 600.0, GREY, GREY):
                        report['piers'] += 1
    rows = c.execute("SELECT ST_AsWKB(geometry), class, height, source_tags FROM read_parquet(%r, hive_partitioning=1) WHERE %s AND class IN (%s) ORDER BY id"
                     % (root + 'theme=base/type=infrastructure/*', where, ','.join(repr(k) for k in TOWER_DEFAULTS))).fetchall()
    for wkb, cls, height, tags in rows:
        g = local(shapely.from_wkb(bytes(wkb)))
        if g.is_empty or not outside(g):
            continue
        default_h, side = TOWER_DEFAULTS[cls]
        h = height if height else number((dict(tags) if tags else {}).get('height'), math.nan)
        h = h if math.isfinite(h) else default_h
        if g.geom_type == 'Point':
            g = g.buffer((side or 15) / 2, quad_segs=4 if cls == 'storage_tank' else 2)
        elif g.geom_type == 'MultiPolygon':
            g = max(shapely.get_parts(g), key=lambda q: q.area)
        elif g.geom_type != 'Polygon':
            continue
        ring, poly = ring_of(Polygon(g.exterior))
        if not 3 <= len(ring) <= 64:
            continue
        z = sampler.sample(np.asarray(ring))
        if not np.isfinite(z).all():
            continue
        if emit(poly, ring, float(z.min()), float(z.min()) + min(max(h, 3.0), 650.0), 600.0, GREY, GREY):
            report['tanks' if cls == 'storage_tank' else 'towers'] += 1
    return report


def heights(record):
    tags = record['tags']; parent = record.get('parent_tags') or {}
    top = number(tags.get('height'), math.nan)
    if not math.isfinite(top):
        top = number(tags.get('building:height'), math.nan)
    levels = number(tags.get('building:levels'), math.nan)
    if not math.isfinite(top) and math.isfinite(levels):
        top = levels * LEVEL_M + number(tags.get('roof:levels'), 0) * LEVEL_M
    if not math.isfinite(top) and not record['part']:
        top = number(parent.get('height'), math.nan)
    source = 'mapped' if math.isfinite(top) else 'prior'
    if not math.isfinite(top):
        top = DEFAULT_HEIGHT_M
    base = number(tags.get('min_height'), math.nan)
    if not math.isfinite(base):
        base = number(tags.get('building:min_level'), 0) * LEVEL_M
    top = min(max(top, 2.0), 600.0); base = min(max(base, 0.0), top - 1.0)
    return base, top, source


def tone(identity, tags, salt, lo, hi):
    h = int(hashlib.sha256((identity + salt).encode()).hexdigest()[:8], 16) / 0xffffffff
    g = lo + (hi - lo) * h
    warm = 0.02 * ((h * 7) % 1 - .5)
    return [min(1, max(0, g + warm)), min(1, max(0, g)), min(1, max(0, g - warm))]


def in_domain(x, y, radius, wedge):
    d = math.hypot(x, y)
    if d <= radius:
        return True
    if not wedge:
        return False
    az, half, far = wedge
    a = math.degrees(math.atan2(x, y)) % 360
    return d <= far and abs((a - az + 180) % 360 - 180) <= half


def prepare(scenes, radius_km, wedge, max_blocks, max_vertices, tile_km, cache_gib, source='osm', infrastructure=True):
    source_name = source
    first = json.loads(Path(scenes[0]).read_text(encoding='utf-8'))
    sur = first.get('surroundings') or {}
    features = sur.get('features')
    if not features:
        raise ValueError('Far blocks need the surrounding-building collar (surroundings.features)')
    inner = float(features['radius_m'])
    radius = radius_km * 1000.0
    far = max(radius, wedge[2] * 1000.0 if wedge else 0)
    limit = float(sur['radius_m']) - 100
    if far > limit:
        raise ValueError('Far blocks reach %.0f m beyond the displayed terrain (%.0f m)' % (far, limit))
    if radius <= inner and not wedge:
        raise ValueError('Far ring radius must exceed the collar radius %.0f m' % inner)
    wedge_m = (wedge[0], wedge[1], wedge[2] * 1000.0) if wedge else None
    lat, lon = first['origin']['latitude'], first['origin']['longitude']
    ky = 111000.0; kx = ky * math.cos(math.radians(lat))
    collar = box(-inner, -inner, inner, inner)
    n = math.ceil(2 * far / (tile_km * 1000))
    step = 2 * far / n
    tiles = []
    for iy in range(n):
        for ix in range(n):
            x0, y0 = -far + ix * step, -far + iy * step; cell = box(x0, y0, x0 + step, y0 + step)
            if collar.contains(cell):
                continue
            cx = min(max(0, x0), x0 + step); cy = min(max(0, y0), y0 + step)  # nearest point of the cell to the origin
            corners = [(x0, y0), (x0 + step, y0), (x0, y0 + step), (x0 + step, y0 + step), (x0 + step / 2, y0 + step / 2), (cx, cy)]
            if not any(in_domain(x, y, radius, wedge_m) for x, y in corners):
                continue
            tiles.append((lat + y0 / ky, lon + x0 / kx, lat + (y0 + step) / ky, lon + (x0 + step) / kx))
    log = []; missing = 0
    if source == 'overture':
        t0 = time.time(); records, counts = overture_records(lat, lon, far)
        provenance = {'source': 'Overture Maps Foundation buildings release ' + OVERTURE_RELEASE + ' (ODbL-1.0; includes OpenStreetMap contributors)',
                      'overture': {'release': OVERTURE_RELEASE, **counts, 'seconds': round(time.time() - t0, 1)}}
        print('FAR BLOCKS overture records', len(records), counts, flush=True)
    else:
        cache = DownloadCache(ROOT / 'data/cache/http', int(cache_gib * 1024**3))
        state = {'map_calls': 0, 'last': 0.0, 'deadline': time.time() + 1e9}; seen = {}
        try:
            for i, t in enumerate(tiles):
                got = fetch(t, cache, state, log)
                if got is None:
                    missing += 1
                else:
                    for el in got:
                        seen[(el['type'], el['id'])] = el
                print('FAR BLOCKS tile %d/%d elements %d missing %d' % (i + 1, len(tiles), len(seen), missing), flush=True)
        finally:
            cache.close()
        records, omitted = buildings({'elements': sorted(seen.values(), key=lambda e: (e['type'], e['id']))}, lat, lon)
        provenance = {'source': 'OpenStreetMap contributors, ODbL-1.0'}
    sampler = SurfaceSampler(first)
    candidates = []
    for record in records:
        for polygon in shapely.get_parts(record['geometry']):
            if not isinstance(polygon, Polygon) or polygon.area < 20:
                continue
            c = polygon.centroid
            if collar.contains(c) or not in_domain(c.x, c.y, radius, wedge_m):
                continue
            base, top, source = heights(record)
            dist = math.hypot(c.x, c.y)
            p = Polygon(polygon.exterior).simplify(.75 if dist < 6000 else 1.5, preserve_topology=True)
            if p.is_empty or not p.is_valid or p.geom_type != 'Polygon':
                continue
            if len(p.exterior.coords) - 1 > MAX_BLOCK_VERTS:
                p = p.simplify(4.0, preserve_topology=True)
                if len(p.exterior.coords) - 1 > MAX_BLOCK_VERTS:
                    p = p.convex_hull
            ring = list(shapely.geometry.polygon.orient(p, 1).exterior.coords)[:-1]
            if len(ring) < 3:
                continue
            candidates.append((top * math.sqrt(p.area), record, p, ring, base, top, source))
    candidates.sort(key=lambda r: -r[0])
    chosen = []; verts = 0
    for score, record, p, ring, base, top, source in candidates:
        cost = 6 * len(ring) + 3 * (len(ring) - 2)
        if len(chosen) >= max_blocks or verts + cost > max_vertices:
            continue
        chosen.append((record, p, ring, base, top, source)); verts += cost
    # Bases: lowest displayed terrain under the footprint (no floating corners); drop blocks off the terrain (water).
    payload = bytearray(); counts = {'kept': 0, 'vertices': 0}

    def emit(p, ring, base_z, top_z, floor_m, wall, roof):
        nonlocal payload
        if not top_z > base_z or not 3 <= len(ring) <= 256:
            return False
        tris = shapely.constrained_delaunay_triangles(p)
        index = {(round(x, 3), round(y, 3)): i for i, (x, y) in enumerate(ring)}
        triangles = []
        for tri in shapely.get_parts(tris):
            ids = [index.get((round(x, 3), round(y, 3))) for x, y in list(tri.exterior.coords)[:3]]
            if None not in ids and len(set(ids)) == 3:
                (ax, ay), (bx, by), (cx, cy) = (ring[i] for i in ids)
                if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0:
                    ids = [ids[0], ids[2], ids[1]]  # CCW (upward roof) for the Unreal loader
                triangles.append(ids)
        if not triangles or len(triangles) > len(ring):
            return False
        payload += struct.pack('<fffBBBBBBHHH', base_z, top_z, floor_m, *[int(round(255 * v)) for v in wall + roof], len(ring), len(triangles), 0)
        payload += struct.pack('<%df' % (2 * len(ring)), *[v for xy in ring for v in xy])
        payload += struct.pack('<%dH' % (3 * len(triangles)), *[i for t in triangles for i in t])
        counts['kept'] += 1; counts['vertices'] += 6 * len(ring) + 3 * len(triangles)
        return True

    off_terrain = 0; mapped = 0
    for record, p, ring, base, top, source in chosen:
        z = sampler.sample(np.asarray(ring))
        if not np.isfinite(z).all():
            off_terrain += 1; continue
        ground = float(z.min())
        wall = tone(record['id'], record['tags'], '/wall', .34, .62); roof = tone(record['id'], record['tags'], '/roof', .22, .40)
        if emit(p, ring, ground + base, ground + top, LEVEL_M, wall, roof):
            mapped += source == 'mapped'
    buildings_kept = counts['kept']
    infra_report = None
    if source_name == 'overture' and infrastructure:
        infra_report = add_infrastructure(lat, lon, far, collar, radius, wedge_m, sampler, emit)
    kept = counts['kept']; vertex_total = counts['vertices']
    data = b'TTFB' + struct.pack('<II', SCHEMA, kept) + bytes(payload)
    if len(data) > 192 * 1024**2:
        raise ValueError('Far block file exceeds 192 MiB')
    sha = hashlib.sha256(data).hexdigest()
    out = ROOT / 'data/context_features' / ('far_blocks_' + sha[:20] + '.bin'); out.write_bytes(data)
    spec = {'schema_version': SCHEMA, 'file': out.relative_to(ROOT).as_posix(), 'sha256': sha, 'bytes': len(data),
            'inner_half_width_m': inner, 'radius_m': radius, 'wedge': {'azimuth_deg': wedge[0], 'half_width_deg': wedge[1], 'radius_m': wedge[2] * 1000} if wedge else None,
            'blocks': kept, 'building_blocks': buildings_kept, 'infrastructure': infra_report, 'vertices': vertex_total, 'mapped_height_share': round(mapped / max(1, buildings_kept), 4),
            'budget': {'max_blocks': max_blocks, 'max_vertices': max_vertices, 'candidates': len(candidates), 'budget_dropped': len(candidates) - len(chosen), 'off_terrain': off_terrain},
            'tiles': len(tiles), 'tiles_missing': missing, 'osm_tile_requests': [r for r in log if 'sha256' in r][:2000],
            'generator': 'tools/far_blocks_v1.py', 'generator_sha256': digest(Path(__file__)),
            **provenance, 'display_only': True,
            'limitations': ['Plain extruded blocks: simplified footprints without courtyards, flat roofs, generic window pattern.',
                            'Unmapped heights use an explicit 8 m prior; budget keeps the tallest and largest buildings first.',
                            'Tiles Overpass could not deliver are missing (counted), not filled.']}
    for path in scenes:
        path = Path(path); scene = json.loads(path.read_text(encoding='utf-8'))
        if scene['origin'] != first['origin'] or scene['surroundings']['features']['sha256'] != features['sha256']:
            raise ValueError('Scenes differ in origin or collar: ' + str(path))
        scene['surroundings']['far_blocks'] = spec
        tmp = path.with_suffix('.farblocks.tmp'); tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); tmp.replace(path)
    print(json.dumps({k: v for k, v in spec.items() if k != 'osm_tile_requests'}, indent=1), flush=True)
    return spec


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scenes', nargs='+', type=Path)
    p.add_argument('--radius-km', type=float, default=8.0)
    p.add_argument('--wedge', type=float, nargs=3, metavar=('AZIMUTH_DEG', 'HALF_WIDTH_DEG', 'RADIUS_KM'))
    p.add_argument('--max-blocks', type=int, default=250000)
    p.add_argument('--max-vertices', type=int, default=12000000)
    p.add_argument('--tile-km', type=float, default=1.5)
    p.add_argument('--cache-gib', type=float, default=64)
    p.add_argument('--source', choices=('overture', 'osm'), default='overture', help='overture: one bulk read of the pinned Overture buildings release (fast); osm: tiled Overpass')
    p.add_argument('--no-infrastructure', action='store_true', help='buildings only (overture source)')
    p.add_argument('--best-effort', action='store_true', help='chain step: fit the radius to the displayed terrain; on any failure keep the scene unchanged and exit 0')
    a = p.parse_args()
    if not (1 <= a.radius_km <= 30 and 1000 <= a.max_blocks <= 1000000 and 100000 <= a.max_vertices <= 40000000 and .5 <= a.tile_km <= 4):
        p.error('Out-of-range far-block parameters')
    if a.wedge and not (0 <= a.wedge[1] <= 90 and a.radius_km < a.wedge[2] <= 30):
        p.error('Wedge half-width 0-90 deg and radius beyond --radius-km, up to 30 km')
    if not a.best_effort:
        prepare(a.scenes, a.radius_km, tuple(a.wedge) if a.wedge else None, a.max_blocks, a.max_vertices, a.tile_km, a.cache_gib, a.source, not a.no_infrastructure)
        return
    try:
        sur = json.loads(Path(a.scenes[0]).read_text(encoding='utf-8')).get('surroundings') or {}
        if not sur.get('features'):
            print('FAR BLOCKS skipped: no surrounding-building collar', flush=True); return
        radius_km = min(a.radius_km, (float(sur['radius_m']) - 100) / 1000.0)
        if radius_km * 1000 <= float(sur['features']['radius_m']) + 200:
            print('FAR BLOCKS skipped: displayed terrain ends at the collar', flush=True); return
        prepare(a.scenes, radius_km, None, a.max_blocks, a.max_vertices, a.tile_km, a.cache_gib, a.source, not a.no_infrastructure)
    except Exception as error:  # noqa: BLE001 - optional display layer must never fail a location build
        print('FAR BLOCKS skipped:', type(error).__name__, str(error)[:300], flush=True)


if __name__ == '__main__':
    main()
