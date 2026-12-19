"""MIT. OSM street-furniture evidence for street furniture v1 (tools/prepare_street_furniture_v1.py).

Broader than tools/osm_street_furniture_v1.py (bus stops + manholes for traffic v2, unchanged): every tagged node that
can be street furniture or drives its density (traffic signs, stop / give-way / crossings, waste baskets, bollards,
bicycle parking, fire hydrants, post boxes, vending machines, street cabinets, trees, shops / amenities, bus stops,
advertising, power poles) plus tree_row / power line ways.

Source order (no network when local data exists):
  1. the scene's preserved full OSM map extract (source.preserved_file / source.raw_file, sha256 = source.raw_sha256),
  2. a cached / fetched Overpass extract (tools/download_cache.py, bounded) around the scene core.
Output: data/osm_street_furniture_v2/<scene name>.json (ODbL-1.0, attribution 'OpenStreetMap contributors').
Usage: osm_street_furniture_v2.py data/scenes/<scene>.json [--network]
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
OUT = ROOT / 'data/osm_street_furniture_v2'
NODE_KEYS = ('amenity', 'emergency', 'barrier', 'man_made', 'natural', 'traffic_sign', 'shop', 'vending', 'street_cabinet',
             'advertising', 'leisure', 'power', 'public_transport', 'highway', 'traffic_calming', 'office', 'craft', 'tourism')
HIGHWAY_NODES = ('stop', 'give_way', 'traffic_signals', 'crossing', 'bus_stop', 'street_lamp', 'speed_camera', 'milestone')
WAY_FILTER = (('natural', 'tree_row'), ('power', 'line'), ('power', 'minor_line'), ('communication', 'line'))


def wanted_node(tags):
    if not tags:
        return False
    if tags.get('highway') in HIGHWAY_NODES or 'traffic_sign' in tags or 'crossing' in tags:
        return True
    return any(k in tags for k in NODE_KEYS if k != 'highway')


def wanted_way(tags):
    return any(tags.get(k) == v for k, v in WAY_FILTER)


def path_for(scene):
    return OUT / f"{scene['name']}.json"


def _from_osm_xml(payload):
    root = ET.fromstring(payload)
    coords, nodes, ways = {}, [], []
    for n in root.iter('node'):
        lat, lon = float(n.get('lat')), float(n.get('lon'))
        coords[n.get('id')] = (lat, lon)
        tags = {t.get('k'): t.get('v') for t in n.findall('tag')}
        if wanted_node(tags):
            nodes.append({'id': n.get('id'), 'lat': lat, 'lon': lon, 'tags': tags})
    for w in root.iter('way'):
        tags = {t.get('k'): t.get('v') for t in w.findall('tag')}
        if not wanted_way(tags):
            continue
        geom = [coords[nd.get('ref')] for nd in w.findall('nd') if nd.get('ref') in coords]
        if len(geom) >= 2:
            ways.append({'id': w.get('id'), 'tags': tags, 'geometry': [[a, b] for a, b in geom]})
    return nodes, ways


def _local_source(scene):
    src = scene.get('source') or {}
    want = src.get('raw_sha256')
    for key in ('preserved_file', 'raw_file'):
        p = src.get(key)
        if not p:
            continue
        path = Path(p) if Path(p).is_absolute() else ROOT / p
        if path.is_file():
            payload = path.read_bytes()
            if want and hashlib.sha256(payload).hexdigest() == want:
                return payload, path
    if want:
        for path in (ROOT / 'data/osm_sources' / f'{want}.xml', ROOT / 'data/cache/http/blobs' / want):
            if path.is_file():
                payload = path.read_bytes()
                if hashlib.sha256(payload).hexdigest() == want:
                    return payload, path
    return None, None


def overpass_query(scene):
    lat, lon, radius = scene['origin']['latitude'], scene['origin']['longitude'], float(scene['radius_m']) * 1.1
    dy = radius / 111000; dx = dy / math.cos(math.radians(lat))
    bb = f'{lat-dy:.6f},{lon-dx:.6f},{lat+dy:.6f},{lon+dx:.6f}'
    parts = [f'node["{k}"]({bb});' for k in NODE_KEYS if k != 'highway']
    parts.append(f'node["highway"~"^({"|".join(HIGHWAY_NODES)})$"]({bb});')
    parts += [f'way["{k}"="{v}"]({bb});' for k, v in WAY_FILTER]
    return f'[out:json][timeout:90];({"".join(parts)});out geom;', bb


def build(scene, network=False, endpoint='https://overpass-api.de/api/interpreter'):
    payload, path = _local_source(scene)
    if payload is not None:
        nodes, ways = _from_osm_xml(payload)
        source = {'kind': 'scene_osm_extract', 'file': path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                  'sha256': hashlib.sha256(payload).hexdigest(), 'request_url': (scene.get('source') or {}).get('request_url')}
    else:
        from download_cache import DownloadCache
        q, bb = overpass_query(scene)
        cache = DownloadCache(ROOT / 'data/cache/http', 8 * 1024**3)
        endpoints = [endpoint] + [e for e in ('https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter') if e != endpoint]
        urls = [e + '?' + urllib.parse.urlencode({'data': q}) for e in endpoints]
        hit = next((h for h in (cache.get(u) for u in urls) if h is not None), None)
        if hit is None and not network:
            raise SystemExit(f"{scene['name']}: no local OSM extract and --network not given")
        url, errors = urls[0], []
        if hit is None:  # same query, next public Overpass instance when one is unreachable
            for url in urls:
                try:
                    hit = cache.fetch(url, max_bytes=64 * 1024**2); break
                except Exception as error:
                    errors.append(f'{url.split("?")[0]}: {type(error).__name__}: {error}'[:200])
            if hit is None:
                raise SystemExit(f"{scene['name']}: Overpass unavailable: " + ' | '.join(errors))
        p, _ = hit
        payload = Path(p).read_bytes()
        data = json.loads(payload)
        nodes = [{'id': str(e['id']), 'lat': e['lat'], 'lon': e['lon'], 'tags': e.get('tags', {})}
                 for e in data.get('elements', []) if e.get('type') == 'node' and wanted_node(e.get('tags', {}))]
        ways = [{'id': str(e['id']), 'tags': e.get('tags', {}), 'geometry': [[g['lat'], g['lon']] for g in e.get('geometry', [])]}
                for e in data.get('elements', []) if e.get('type') == 'way' and wanted_way(e.get('tags', {})) and len(e.get('geometry', [])) >= 2]
        source = {'kind': 'overpass', 'request_url': url, 'bbox_s_w_n_e': bb, 'sha256': hashlib.sha256(payload).hexdigest(),
                  'osm_base_timestamp': data.get('osm3s', {}).get('timestamp_osm_base')}
    record = {'schema_version': 1, 'scene': scene['name'], 'built_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
              'license': 'ODbL-1.0', 'attribution': 'OpenStreetMap contributors', 'source': source,
              'nodes': sorted(nodes, key=lambda n: int(n['id'])), 'ways': sorted(ways, key=lambda w: int(w['id']))}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path_for(scene).with_suffix('.tmp'); tmp.write_text(json.dumps(record, separators=(',', ':')), encoding='utf-8'); tmp.replace(path_for(scene))
    return record


def load(scene, build_if_missing=True, network=False):
    p = path_for(scene)
    if p.is_file():
        return json.loads(p.read_text(encoding='utf-8'))
    return build(scene, network) if build_if_missing else None


def local(scene, record):
    """Nodes / ways in scene ENU metres: ([{'id','xy','tags'}], [{'id','xy' (n x 2),'tags'}])."""
    from prepare_scene import local_point
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']
    nodes = [{'id': n['id'], 'xy': local_point(n['lat'], n['lon'], lat0, lon0, None)[:2], 'tags': n['tags']} for n in record['nodes']]
    ways = [{'id': w['id'], 'tags': w['tags'], 'xy': [local_point(a, b, lat0, lon0, None)[:2] for a, b in w['geometry']]} for w in record['ways']]
    return nodes, ways


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scene', type=Path); ap.add_argument('--network', action='store_true')
    a = ap.parse_args()
    sc = json.loads(a.scene.read_text(encoding='utf-8'))
    r = build(sc, a.network)
    print(json.dumps({'scene': r['scene'], 'nodes': len(r['nodes']), 'ways': len(r['ways']), 'source': r['source']['kind'], 'file': str(path_for(sc))}))
