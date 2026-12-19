"""MIT. Fetch and persist OSM traffic-control nodes (signals, stop/give-way, crossings) for a scene extent.

Scene packs keep road ways but not control nodes, and the raw OSM blob lives in a disposable cache.
This stores a small, dated Overpass extract under data/osm_controls_v1/<scene>.json (ODbL, attribution
'OpenStreetMap contributors'). It may be newer than the scene snapshot; consumers snap nodes to the
scene's own road geometry and ignore nodes that no longer match.
Usage: osm_controls_v1.py data/scenes/<scene>.json [--endpoint URL]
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
OUT = ROOT / 'data/osm_controls_v1'


def path_for(scene):
    return OUT / f"{scene['name']}.json"


def fetch(scene, endpoint='https://overpass-api.de/api/interpreter'):
    from download_cache import fetch_bytes
    lat, lon, radius = scene['origin']['latitude'], scene['origin']['longitude'], scene['radius_m'] * 1.3
    dy = radius / 111000; dx = dy / math.cos(math.radians(lat))
    bbox = f'{lat-dy},{lon-dx},{lat+dy},{lon+dx}'
    query = (f'[out:json][timeout:40];(node["highway"~"^(traffic_signals|stop|give_way|crossing)$"]({bbox});'
             f'node["crossing"]({bbox}););out;')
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


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('scene', type=Path); p.add_argument('--endpoint', default='https://overpass-api.de/api/interpreter')
    a = p.parse_args()
    scene = json.loads(a.scene.read_text())
    r = fetch(scene, a.endpoint)
    kinds = {}
    for n in r['nodes']:
        k = n['tags'].get('highway', 'crossing'); kinds[k] = kinds.get(k, 0) + 1
    print(json.dumps({'scene': r['scene'], 'nodes': len(r['nodes']), 'kinds': kinds, 'file': str(path_for(scene))}))
