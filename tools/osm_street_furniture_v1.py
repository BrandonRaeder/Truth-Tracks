"""MIT. Fetch and persist OSM street nodes used by traffic v2: bus stops / platforms / stop positions and manholes.

Same pattern as tools/osm_controls_v1.py: a small, dated Overpass extract under
data/osm_street_furniture_v1/<scene>.json (ODbL, attribution 'OpenStreetMap contributors'). Consumers snap nodes to
the scene's own road geometry and ignore nodes that no longer match.
Usage: osm_street_furniture_v1.py data/scenes/<scene>.json [--endpoint URL]
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
OUT = ROOT / 'data/osm_street_furniture_v1'


def path_for(scene):
    return OUT / f"{scene['name']}.json"


def fetch(scene, endpoint='https://overpass-api.de/api/interpreter'):
    from download_cache import fetch_bytes
    lat, lon, radius = scene['origin']['latitude'], scene['origin']['longitude'], scene['radius_m'] * 1.3
    dy = radius / 111000; dx = dy / math.cos(math.radians(lat))
    bbox = f'{lat-dy},{lon-dx},{lat+dy},{lon+dx}'
    query = (f'[out:json][timeout:40];(node["highway"="bus_stop"]({bbox});node["public_transport"~"^(platform|stop_position)$"]({bbox});'
             f'node["man_made"="manhole"]({bbox});node["manhole"]({bbox}););out;')
    payload, meta = fetch_bytes(endpoint + '?' + urllib.parse.urlencode({'data': query}), 8 * 1024**2)
    data = json.loads(payload)
    nodes = [{'id': str(el['id']), 'lat': el['lat'], 'lon': el['lon'], 'tags': el.get('tags', {})}
             for el in data.get('elements', []) if el.get('type') == 'node']
    record = {'schema_version': 1, 'scene': scene['name'], 'bbox_s_w_n_e': bbox, 'endpoint': endpoint,
              'fetched_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'osm_base_timestamp': data.get('osm3s', {}).get('timestamp_osm_base'),
              'license': 'ODbL-1.0', 'attribution': 'OpenStreetMap contributors', 'nodes': nodes,
              'payload_sha256': hashlib.sha256(payload).hexdigest()}
    OUT.mkdir(parents=True, exist_ok=True)
    path_for(scene).write_text(json.dumps(record, indent=1))
    return record


def load(scene):
    path = path_for(scene)
    return json.loads(path.read_text()) if path.is_file() else None


def local_nodes(scene):
    """{'bus_stops': [...], 'manholes': [...]} in scene ENU metres (empty lists if no extract)."""
    from prepare_scene import local_point
    rec = load(scene)
    out = {'bus_stops': [], 'manholes': [], 'source': None}
    if rec is None:
        return out
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']
    for n in rec['nodes']:
        e, nn, _ = local_point(n['lat'], n['lon'], lat0, lon0)
        t = n['tags']
        item = {'id': n['id'], 'position': [e, nn], 'tags': t}
        if t.get('highway') == 'bus_stop' or (t.get('public_transport') in ('platform', 'stop_position') and t.get('bus') != 'no'
                                               and t.get('railway') is None and t.get('tram') != 'yes'):
            out['bus_stops'].append(item)
        if t.get('man_made') == 'manhole' or t.get('manhole'):
            out['manholes'].append(item)
    out['source'] = {k: rec[k] for k in ('fetched_utc', 'osm_base_timestamp', 'payload_sha256', 'license', 'attribution')}
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('scene', type=Path); p.add_argument('--endpoint', default='https://overpass-api.de/api/interpreter')
    a = p.parse_args()
    scene = json.loads(a.scene.read_text(encoding='utf-8'))
    r = fetch(scene, a.endpoint)
    loc = local_nodes(scene)
    print(json.dumps({'scene': r['scene'], 'nodes': len(r['nodes']), 'bus_stops': len(loc['bus_stops']), 'manholes': len(loc['manholes']),
                      'file': str(path_for(scene))}))
