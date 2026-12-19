"""MIT. Tiled / paged Overpass acquisition of surrounding OSM buildings + highways for dense megacities.

context_features.acquire (hash-locked) sends ONE query for the whole feature square ([timeout:45], 32 MiB cap); a
3 km square of a dense megacity exceeds both, and its map-API fallback is capped at 2 km. This module:
  * one whole-square request first; on failure it pages into tiles of <= TILE_M (default 1.25 km), one polite
    sequential Overpass request each ([timeout:120], 48 MiB per response, 200 s socket timeout, >= 1 s between
    requests, second endpoint on failure), a failing tile split once into four;
  * Overpass gets a total wall-time budget (15 min, the public servers queue heavy queries); remaining tiles use the
    OSM map API (tools/osm_context_fallback.merge_xml, split further if a rectangle is too dense), <= 64 map calls;
  * merges elements by (type, id) - `out geom` returns complete way/relation geometry, so cross-tile duplicates are
    identical;
  * fits the display budget of prepare_context_features (<= 30,000 structures, <= 2 M building vertices) by
    shrinking the feature radius (>= 1 km, 100 m steps) to the largest square that fits, and drops elements outside it.
Same element schema as one Overpass `out geom` response; provenance lists every tile request and its sha256.
Location-independent; nothing is tuned to a city.
"""
import hashlib
import json
import math
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENDPOINTS = ('https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter')
TILE_M = 1250.0
MAX_STRUCTURES = 28000          # prepare_context_features refuses > 30,000
MAX_BUILDING_VERTICES = 1600000  # prepare_context_features refuses > 2,000,000 (walls ~6 per ring node + roof)
MAX_MAP_CALLS = 64
SCHEMA = 1


def query(bbox):
    s, w, n, e = bbox; bb = ','.join('%.7f' % v for v in (s, w, n, e))
    body = ''.join(kind + '["' + tag + '"](' + bb + ');' for tag in ('building', 'building:part') for kind in ('way', 'relation'))
    return '[out:json][timeout:120];(' + body + 'way["highway"](' + bb + '););out geom;'


OVERPASS_BUDGET_S = 900.0        # total Overpass wall time per acquisition; afterwards remaining tiles use the map API
REQUEST_TIMEOUT_S = 200          # Overpass may queue a heavy query > 60 s before sending (shared fetch_bytes uses 60 s)


def http_get(cache, url, max_bytes, state):
    """Cached bounded GET with a long socket timeout. Rate limiting (HTTP 429) and transient network loss (DNS / connection)
    wait and retry (30 s .. 4 min, ~10 min in total) instead of failing a long location build when parallel builds share
    the public quota; any other failure is one attempt (the caller decides what to try next)."""
    hit = cache.get(url)
    if hit:
        return hit
    import urllib.error
    for attempt in range(5):
        try:
            return _http_get_once(cache, url, max_bytes, state)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503) or attempt == 4:
                raise
        except urllib.error.URLError as error:
            if not isinstance(error.reason, OSError) or attempt == 4:
                raise
        time.sleep(min(240, 30 * 2 ** attempt))


def _http_get_once(cache, url, max_bytes, state):
    import urllib.request
    wait = 1.0 - (time.time() - state['last'])
    if wait > 0:
        time.sleep(wait)
    state['last'] = time.time()
    request = urllib.request.Request(url, headers={'User-Agent': 'TruthTracks/0.1 bounded geospatial acquisition'})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        payload = response.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError('Response exceeds %d MiB' % (max_bytes // 1024**2))
    return cache.put(url, payload, {'fetched_unix_s': time.time()})


def overpass_elements(bbox, cache, log, depth, state):
    errors = []
    if time.time() > state['deadline']:
        return None, ['Overpass time budget exhausted']
    for endpoint in ENDPOINTS:
        url = endpoint + '?' + urllib.parse.urlencode({'data': query(bbox)})
        try:
            path, meta = http_get(cache, url, 48 * 1024**2, state)
            raw = json.loads(path.read_bytes())
            if raw.get('remark') or not isinstance(raw.get('elements'), list):
                raise ValueError('Incomplete Overpass response: ' + str(raw.get('remark'))[:160])
            log.append({'bbox': bbox, 'depth': depth, 'endpoint': endpoint, 'sha256': meta['sha256'], 'bytes': meta['bytes'],
                        'elements': len(raw['elements'])})
            return raw['elements'], errors
        except Exception as error:  # size cap, timeout, HTTP error, remark
            errors.append(endpoint + ': ' + (type(error).__name__ + ': ' + str(error))[:200])
            if time.time() > state['deadline']:
                break
    return None, errors


def map_elements(bbox, cache, log, depth, state, errors):
    from osm_context_fallback import merge_xml
    if state['map_calls'] >= MAX_MAP_CALLS:
        raise ValueError('Overpass unavailable and map-API budget exhausted: ' + ' | '.join(errors[-4:]))
    s, w, n, e = bbox
    url = 'https://api.openstreetmap.org/api/0.6/map?' + urllib.parse.urlencode({'bbox': ','.join(map(str, [w, s, e, n]))})
    state['map_calls'] += 1
    path, meta = http_get(cache, url, 32 * 1024**2, state)
    merged = merge_xml([path.read_bytes()])
    log.append({'bbox': bbox, 'depth': depth, 'endpoint': 'osm_map_api', 'sha256': meta['sha256'], 'bytes': meta['bytes'],
                'elements': len(merged['elements']), 'overpass_errors': errors[-4:]})
    return merged['elements']


def fetch_tile(bbox, cache, log, depth=0, state=None):
    """Elements of one (s, w, n, e) tile: Overpass (within the time budget), split once on failure, else the map API
    (split again when the map API refuses an over-dense rectangle)."""
    state = state if state is not None else {'map_calls': 0, 'last': 0.0, 'deadline': time.time() + OVERPASS_BUDGET_S}
    elements, errors = overpass_elements(bbox, cache, log, depth, state)
    if elements is not None:
        return elements
    s, w, n, e = bbox; my, mx = (s + n) / 2, (w + e) / 2
    quarters = ((s, w, my, mx), (s, mx, my, e), (my, w, n, mx), (my, mx, n, e))
    if depth < 1 and time.time() <= state['deadline']:
        return [el for sub in quarters for el in fetch_tile(sub, cache, log, depth + 1, state)]
    try:
        return map_elements(bbox, cache, log, depth, state, errors)
    except Exception as error:
        if depth >= 3 or 'budget exhausted' in str(error):
            raise
        errors.append('osm_map_api: ' + (type(error).__name__ + ': ' + str(error))[:200])
        return [el for sub in quarters for el in fetch_tile(sub, cache, log, depth + 1, state)]


def fetch_whole(bbox, cache, log, state):
    """Single Overpass request for the whole square; ValueError if no endpoint delivers it complete."""
    elements, errors = overpass_elements(bbox, cache, log, -1, state)
    if elements is None:
        log.append({'bbox': bbox, 'depth': -1, 'status': 'failed; paging into tiles', 'errors': errors})
        raise ValueError(' | '.join(errors))
    return elements


def element_bounds(element):
    pts = list(element.get('geometry') or [])
    for m in element.get('members') or []:
        pts += m.get('geometry') or []
    if not pts:
        b = element.get('bounds')
        return (b['minlat'], b['minlon'], b['maxlat'], b['maxlon']) if b else None
    lats = [p['lat'] for p in pts if p]; lons = [p['lon'] for p in pts if p]
    return (min(lats), min(lons), max(lats), max(lons)) if lats else None


def fit_radius(elements, lat, lon, radius, max_structures=None, max_vertices=None):
    """Largest square radius (>= 1 km, 100 m steps) whose buildings fit the structure / vertex budget."""
    ky = 111000.0; kx = ky * math.cos(math.radians(lat)); rows = []
    for el in elements:
        tags = el.get('tags') or {}
        if not ('building' in tags or 'building:part' in tags):
            continue
        b = element_bounds(el)
        if not b:
            continue
        d = max(abs((b[0] + b[2]) / 2 - lat) * ky, abs((b[1] + b[3]) / 2 - lon) * kx)
        nodes = len(el.get('geometry') or []) + sum(len(m.get('geometry') or []) for m in el.get('members') or [])
        rows.append((d, nodes))
    rows.sort()
    max_structures = MAX_STRUCTURES if max_structures is None else max_structures
    max_vertices = MAX_BUILDING_VERTICES if max_vertices is None else max_vertices
    count = 0; verts = 0; limit = radius
    for d, nodes in rows:
        if d > radius:
            break
        count += 1; verts += 8 * nodes
        if count > max_structures or verts > max_vertices:
            limit = d; break
    if limit >= radius:
        return radius, count
    fitted = max(1000.0, math.floor(limit / 100.0) * 100.0)
    return fitted, sum(1 for d, _ in rows if d <= fitted)


def acquire(lat, lon, radius, cache, tile_m=TILE_M, max_structures=None, max_vertices=None):
    """(raw, source_metadata, fitted_radius). raw = {'elements': [...]} like one Overpass response."""
    dy = radius / 111000; dx = dy / math.cos(math.radians(lat))
    # A non-default (city) budget covers up to ~6x the area: give Overpass proportionally longer before the map-API fallback.
    overpass_s = OVERPASS_BUDGET_S * (1 if max_structures is None and max_vertices is None else 6)
    n = max(1, math.ceil(2 * radius / tile_m)); log = []; state = {'map_calls': 0, 'last': 0.0, 'deadline': time.time() + overpass_s}
    seen = {}
    # One whole-square request first (fast for ordinary towns); page into tiles only when it fails.
    whole = (lat - dy, lon - dx, lat + dy, lon + dx)
    try:
        elements = fetch_whole(whole, cache, log, state)
        for el in elements:
            seen[(el['type'], el['id'])] = el
        n = 1
    except ValueError:
        elements = None
    for iy in range(n if elements is None else 0):
        for ix in range(n):
            bbox = (lat - dy + 2 * dy * iy / n, lon - dx + 2 * dx * ix / n, lat - dy + 2 * dy * (iy + 1) / n, lon - dx + 2 * dx * (ix + 1) / n)
            for el in fetch_tile(bbox, cache, log, 0, state):
                key = (el['type'], el['id'])
                if key not in seen or len(json.dumps(el)) > len(json.dumps(seen[key])):
                    seen[key] = el
    elements = sorted(seen.values(), key=lambda el: (el['type'], el['id']))
    fitted, structures = fit_radius(elements, lat, lon, radius, max_structures, max_vertices)
    if fitted < radius:
        fy = (fitted + 50) / 111000; fx = fy / math.cos(math.radians(lat))
        keep = []
        for el in elements:
            b = element_bounds(el)
            if b and b[0] <= lat + fy and b[2] >= lat - fy and b[1] <= lon + fx and b[3] >= lon - fx:
                keep.append(el)
        elements = keep
    raw = {'elements': elements}
    payload = json.dumps(raw, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    request = {'schema': SCHEMA, 'lat': lat, 'lon': lon, 'radius_m': radius, 'tile_m': tile_m,
               'tiles': [t['sha256'] for t in log if 'sha256' in t]}
    if max_structures is not None or max_vertices is not None:  # non-default budget crops differently: distinct cache key
        request['budget'] = [max_structures, max_vertices]
    key = 'truthtracks://osm-tiled-overpass-v1/' + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    meta = {'provider': 'OpenStreetMap contributors', 'license': 'ODbL-1.0', 'attribution_url': 'https://www.openstreetmap.org/copyright',
            'acquisition': 'tools/osm_tiled_overpass_v1.py', 'acquisition_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'requested_radius_m': radius, 'fitted_radius_m': fitted, 'structures_within_fitted_radius': structures,
            'tile_m': tile_m, 'tile_grid': n, 'tile_requests': log, 'query_template': query((0, 0, 0, 0)),
            'budget': {'max_structures': MAX_STRUCTURES if max_structures is None else max_structures,
                       'max_building_vertices_estimate': MAX_BUILDING_VERTICES if max_vertices is None else max_vertices},
            'limitations': 'Tiles are merged by OSM type/id (complete `out geom` geometry). The feature radius is reduced only '
                           'when the mapped structures exceed the display budget; elements beyond it are dropped. '
                           'Map-API fallback tiles may omit relations whose members lie outside the rectangle.'}
    path, meta = cache.put(key, payload, meta)
    return raw, meta, fitted
