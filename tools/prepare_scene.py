"""Fetch a bounded OSM extract and prepare a documented, cached scene pack.

Only public map coordinates are sent to Overpass. Source responses are cached.
Ground-area retention uses the project geospatial runtime; no executable downloads.
"""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from geometry import clean_ring, triangulate
from download_cache import DownloadCache

ROOT = Path(__file__).resolve().parents[1]
ROAD_SPEEDS = {'motorway': 29.06, 'trunk': 24.59, 'primary': 17.88, 'secondary': 13.41, 'tertiary': 11.18, 'residential': 11.18, 'service': 5.36, 'unclassified': 8.94, 'living_street': 4.47}

def local_point(latitude, longitude, lat0, lon0, digits=4):
    # WGS84 curvature at origin. Valid for the bounded <= 2 km prototype extracts.
    a, e2 = 6378137.0, 6.69437999014e-3
    phi = math.radians(lat0)
    n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    m = a * (1-e2) / (1-e2 * math.sin(phi) ** 2) ** 1.5
    e,north=math.radians(longitude-lon0)*n*math.cos(phi),math.radians(latitude-lat0)*m
    return [e if digits is None else round(e,digits),north if digits is None else round(north,digits),0.0]

def number(value, default):
    try:
        match = re.fullmatch(r'\s*([0-9]+(?:\.[0-9]+)?)\s*(m|ft|mph|km/h)?\s*', str(value))
        if not match:
            return default
        n = float(match[1])
        return n * .3048 if match[2] == 'ft' else n
    except (ValueError, TypeError):
        return default

def speed(tags):
    fallback = ROAD_SPEEDS.get(tags.get('highway'), 8.94)
    raw = tags.get('maxspeed', '')
    v = number(raw, -1)
    return fallback if v <= 0 else min(55.0, v * .44704 if 'mph' in raw else v / 3.6)

def convert(raw, name, lat, lon, radius):
    roads, buildings = [], []
    unsupported = {'multipolygon_buildings': 0, 'missing_geometry': 0, 'invalid_building_rings': 0}
    for el in raw['elements']:
        tags = el.get('tags', {})
        if el['type'] == 'relation':
            if 'building' in tags:
                unsupported['multipolygon_buildings'] += 1
            continue
        geom = el.get('geometry', [])
        if not geom:
            unsupported['missing_geometry'] += 1
            continue
        pts = [local_point(p['lat'], p['lon'], lat, lon) for p in geom]
        if tags.get('highway') in ROAD_SPEEDS and tags.get('access') not in {'no', 'private'} and tags.get('area') != 'yes':
            if tags.get('oneway') == '-1':
                pts.reverse()
            roads.append({'id': f"osm_way_{el['id']}", 'points': pts, 'speed_mps': speed(tags), 'tags': tags, 'width_m': number(tags.get('width'), 7.4), 'oneway': tags.get('oneway') in {'yes', '1', '-1'}})
        if 'building' in tags and tags['building'] != 'no' and len(pts) >= 4 and pts[0] == pts[-1]:
            ring=clean_ring(pts)
            try:
                roof=triangulate(ring)
            except ValueError:
                unsupported['invalid_building_rings']+=1
                continue
            default = max(3.0, number(tags.get('building:levels'), 2) * 3.1)
            height = max(2.0, min(400.0, number(tags.get('height'), default)))
            buildings.append({'id': f"osm_way_{el['id']}", 'footprint': ring, 'roof_triangles': roof, 'height_m': height, 'height_source': 'osm_height' if 'height' in tags else 'osm_levels' if 'building:levels' in tags else 'inferred', 'tags': tags})
    from urban_paving import retain_ground_surface_areas
    ground_areas, ground_evidence = retain_ground_surface_areas(raw, lat, lon)
    return {'ground_surface_areas': ground_areas, 'ground_surface_evidence': ground_evidence, 'schema_version': 1, 'name': name, 'origin': {'latitude': lat, 'longitude': lon, 'altitude_m': 0, 'vertical_datum': 'flat prototype plane; not surveyed elevation'}, 'radius_m': radius, 'coordinate_frame': 'local east,north,up metres (WGS84 curvature approximation)', 'source': {'provider': 'OpenStreetMap contributors', 'license': 'ODbL-1.0', 'attribution_url': 'https://www.openstreetmap.org/copyright', 'fetched_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}, 'limitations': ['flat terrain', 'building heights inferred where absent', 'multipolygon buildings omitted and counted', 'road connectivity and driving rules not yet modeled'], 'unsupported': unsupported, 'roads': roads, 'buildings': buildings}

def from_xml(payload):
    root = ET.fromstring(payload)
    nodes = {n.attrib['id']: {'lat': float(n.attrib['lat']), 'lon': float(n.attrib['lon'])} for n in root.findall('node')}
    elements = []
    for kind in ('way', 'relation'):
        for el in root.findall(kind):
            row = {'type': kind, 'id': int(el.attrib['id']), 'tags': {t.attrib['k']: t.attrib['v'] for t in el.findall('tag')}}
            if kind == 'relation':
                row['members'] = [dict(m.attrib) for m in el.findall('member')]
            refs = [n.attrib['ref'] for n in el.findall('nd')]
            if refs and all(ref in nodes for ref in refs):
                row['geometry'] = [nodes[ref] for ref in refs]
            elements.append(row)
    return {'elements': elements}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='denver_urban')
    p.add_argument('--latitude', type=float, default=39.7486)
    p.add_argument('--longitude', type=float, default=-104.9950)
    p.add_argument('--radius', type=float, default=450)
    p.add_argument('--endpoint', default='https://overpass-api.de/api/interpreter')
    p.add_argument('--input', type=Path)
    p.add_argument('--output', type=Path, help='Destination scene pack; default is data/scenes/<name>.json')
    p.add_argument('--osm-api', action='store_true', help='Use small-area OSM XML API instead of Overpass')
    p.add_argument('--cache-gib', type=float, default=2)
    args = p.parse_args()
    if not (-85 <= args.latitude <= 85 and -180 <= args.longitude <= 180 and 50 <= args.radius <= 2000):
        p.error('latitude must be -85..85, longitude -180..180, radius 50..2000 metres')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.name):
        p.error('name must contain only letters, digits, underscores, and hyphens')
    dy = args.radius / 111000
    dx = dy / math.cos(math.radians(args.latitude))
    bbox = f'{args.latitude-dy},{args.longitude-dx},{args.latitude+dy},{args.longitude+dx}'
    query = f'[out:json][timeout:40];(way["highway"]({bbox});way["building"]({bbox});relation["building"]({bbox});way["natural"]({bbox});relation["natural"="water"]({bbox});relation["landuse"="reservoir"]({bbox});way["landuse"]({bbox});way["waterway"]({bbox});way["amenity"="parking"]({bbox});relation["amenity"="parking"]({bbox});way["surface"]({bbox});relation["surface"]({bbox});node["highway"="street_lamp"]({bbox});node["power"="pole"]({bbox});way["power"~"^(line|minor_line|cable)$"]({bbox}););out geom;'
    url = args.endpoint+'?'+urllib.parse.urlencode({'data': query})
    if args.osm_api:
        if args.radius > 795:
            p.error('OSM map API fallback is limited to <=795 metre radius (tools/prepare_location.py MAX_RADIUS_M)')
        query = f'{args.longitude-dx},{args.latitude-dy},{args.longitude+dx},{args.latitude+dy}'
        url = 'https://api.openstreetmap.org/api/0.6/map?bbox='+query
    if not math.isfinite(args.cache_gib) or args.cache_gib <= 0:
        p.error('Cache budget must be positive and finite')
    cache = DownloadCache(ROOT / 'data/cache/http', int(args.cache_gib*1024**3))
    if args.input:
        source, metadata = args.input, {'fetched_unix_s': None, 'request': 'local input'}
    else:
        source, metadata = cache.fetch(url, max_bytes=64*1024**2)
    payload = source.read_bytes()
    raw = from_xml(payload) if payload.lstrip().startswith(b'<') else json.loads(payload)
    if 'remark' in raw:
        raise RuntimeError('Incomplete Overpass response: '+str(raw['remark']))
    scene = convert(raw, args.name, args.latitude, args.longitude, args.radius)
    scene['source']['raw_sha256'] = hashlib.sha256(payload).hexdigest()
    scene['source']['fetched_utc'] = datetime.datetime.fromtimestamp(metadata['fetched_unix_s'], datetime.timezone.utc).isoformat() if metadata.get('fetched_unix_s') else None
    scene['source']['raw_file'] = str(source.resolve())
    scene['source']['request_url'] = metadata['request']
    scene['source']['query'] = query
    # Preserve source bytes required by retained area IDs/tags/holes outside
    # the disposable HTTP cache. Existing legacy source fields stay unchanged.
    source_folder = ROOT/'data/osm_sources'
    source_folder.mkdir(parents=True, exist_ok=True)
    preserved = source_folder/(scene['source']['raw_sha256']+('.xml' if payload.lstrip().startswith(b'<') else '.json'))
    if preserved.exists() and preserved.read_bytes() != payload:
        raise ValueError('Preserved OSM source hash collision')
    if not preserved.exists(): preserved.write_bytes(payload)
    scene['source']['preserved_file'] = preserved.relative_to(ROOT).as_posix()
    scene['ground_surface_evidence']['source'] = {
        'provider': 'OpenStreetMap contributors', 'license': 'ODbL-1.0',
        'attribution_url': 'https://www.openstreetmap.org/copyright',
        'file': preserved.relative_to(ROOT).as_posix(),
        'sha256': scene['source']['raw_sha256'], 'bytes': len(payload),
        'fetched_utc': scene['source']['fetched_utc'], 'request_url': metadata['request']}
    target = args.output or ROOT / 'data/scenes' / (args.name+'.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(scene, indent=2), encoding='utf-8')
    print(json.dumps({'path': str(target), 'roads': len(scene['roads']), 'buildings': len(scene['buildings']), 'unsupported': scene['unsupported']}))

if __name__ == '__main__':
    main()
