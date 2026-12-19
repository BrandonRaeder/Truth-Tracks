"""Clip geographic features and derive land/water from directed OSM coastlines.

Requires Shapely. A coast must divide the requested rectangle; incomplete or
contradictory topology is reported instead of inventing water from elevation.
"""
import argparse
import hashlib
import json
from pathlib import Path
from shapely.geometry import LineString, Polygon, box
from shapely.ops import polygonize, unary_union
from shapely.geometry.polygon import orient
from prepare_scene import local_point, from_xml
from geometry import clean_ring, triangulate


def parts(geometry, kind):
    if geometry.geom_type == kind:
        return [geometry]
    return [p for g in getattr(geometry, 'geoms', []) for p in parts(g, kind)]


def classify_coast(boundary, directed_lines):
    segments = [(a, b) for line in directed_lines for a, b in zip(line.coords, list(line.coords)[1:]) if a != b]
    clipped = [line.intersection(boundary) for line in directed_lines]
    cells = list(polygonize(unary_union([boundary.boundary] + clipped)))
    land, water = [], []
    if len(cells) < 2:
        return [], [], 'Coastline does not partition the tile; water remains unresolved'
    for cell in cells:
        p = cell.representative_point()
        a, b = min(segments, key=lambda ab: LineString(ab).distance(p))
        cross = (b[0]-a[0])*(p.y-a[1]) - (b[1]-a[1])*(p.x-a[0])
        (land if cross > 0 else water).append(orient(cell, sign=1))
    if not land or not water:
        return [], [], 'Coastline directions are inconsistent or incomplete'
    return land, water, None


def ring(poly):
    return [[round(x, 4), round(y, 4), 0] for x, y in list(poly.exterior.coords)[:-1]]


def enrich(scene, raw):
    terrain = scene.get('terrain')
    r = scene['radius_m']
    bounds = box(terrain['west_m'], terrain['south_m'], terrain['east_m'], terrain['north_m']) if terrain else box(-r, -r, r, r)
    clipped_roads = []
    for road in scene['roads']:
        geom = LineString([p[:2] for p in road['points']]).intersection(bounds)
        for i, line in enumerate(parts(geom, 'LineString')):
            if line.length < 1:
                continue
            clipped_roads.append(dict(road, id=f"{road['id']}_clip{i}", points=[[x, y, 0] for x, y in line.coords]))
    # Keep complete buildings that fit in the tile; edge cut buildings would
    # create fictitious facades. A later tiled importer assigns them to one owner.
    buildings = [b for b in scene['buildings'] if bounds.covers(Polygon([p[:2] for p in b['footprint']]))]
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    coast, cover = [], []
    for element in raw['elements']:
        tags = element.get('tags', {})
        points = [local_point(p['lat'], p['lon'], lat, lon)[:2] for p in element.get('geometry', [])]
        if len(points) < 2:
            continue
        if tags.get('natural') == 'coastline':
            coast.append(LineString(points))
        if len(points) >= 4 and points[0] == points[-1] and ('landuse' in tags or tags.get('natural') in {'wood', 'scrub', 'grassland', 'water', 'sand', 'beach', 'bare_rock', 'scree', 'glacier'}):
            polygon = Polygon(points)
            if polygon.is_valid:
                for p in parts(polygon.intersection(bounds), 'Polygon'):
                    if not p.interiors:
                        cover.append({'id': str(element['id']), 'footprint': ring(p), 'tags': tags})
    land, water, error = classify_coast(bounds, coast) if coast else ([], [], 'No coastline geometry in this extract')
    # Mapped buildings / roads inside the derived sea mean the partition is wrong: re-vote and refine with the DEM.
    from coast_sanity_v1 import check_and_repair
    land, water, error, sanity = check_and_repair(dict(scene, roads=clipped_roads, buildings=buildings), bounds, coast, land, water, error)
    scene['roads'], scene['buildings'] = clipped_roads, buildings
    scene['landcover'] = cover
    scene['coast'] = {'status': 'resolved' if not error else 'unresolved', 'diagnostic': error, 'land_polygons': [ring(p) for p in land], 'water_polygons': [ring(p) for p in water], 'source': 'OSM directed coastline: land left, water right', 'water_surface_local_m': -scene['origin'].get('altitude_m', 0), 'vertical_limitations': 'Approximate zero source-datum elevation; no tidal datum transformation or tide prediction'}
    if sanity is not None:
        scene['coast']['sanity_v1'] = sanity
        if sanity.get('method'):
            scene['coast']['source'] += f" (repaired: {sanity['method']}; mapped land features were inside the coastline water)"
    scene['coast']['water_regions'] = [
        {'exterior': ring(p), 'holes': [[[round(x, 4), round(y, 4), 0] for x, y in list(h.coords)[:-1]] for h in p.interiors]}
        for p in water]
    return scene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scene', type=Path)
    parser.add_argument('--raw', type=Path)
    args = parser.parse_args()
    scene = json.loads(args.scene.read_text())
    source = args.raw or Path(scene['source'].get('raw_file', ''))
    if not source.is_file():
        matches = [p for p in (Path(__file__).resolve().parents[1]/'data/cache/osm').glob('*.json') if hashlib.sha256(p.read_bytes()).hexdigest() == scene['source']['raw_sha256']]
        if not matches:
            parser.error('Raw OSM response unavailable; supply --raw or fetch it again')
        source = matches[0]
    payload = source.read_bytes()
    raw = from_xml(payload) if payload.lstrip().startswith(b'<') else json.loads(payload)
    scene = enrich(scene, raw)
    args.scene.write_text(json.dumps(scene, indent=2), encoding='utf-8')
    print(json.dumps({'roads': len(scene['roads']), 'buildings': len(scene['buildings']), 'landcover': len(scene['landcover']), 'coast_status': scene['coast']['status'], 'land_polygons': len(scene['coast']['land_polygons'])}))


if __name__ == '__main__':
    main()
