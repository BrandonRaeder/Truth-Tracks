"""Bounded runtime coastal water geometry; never infer water from DEM height.

Native Water actors remain available in authored maps. This mesh supplies the
runtime Single Layer Water adapter for newly prepared locations. Holes/islands
are retained; the waves and optical properties are procedural preview priors.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
from generate_road_surfaces import mesh
from coastal_terrain_cuts import shore_cuts


def terrain_exclusions(terrain, water):
    """Run-length encode terrain quads fully covered by mapped water.

    A terrestrial DEM's sea-surface fill is not bathymetry. Excluding it avoids
    intersecting waves with a fictitious flat floor; coastal partial quads stay.
    """
    width, height = terrain['width'], terrain['height']
    x = np.linspace(terrain['west_m'], terrain['east_m'], width)
    y = np.linspace(terrain['north_m'], terrain['south_m'], height)
    mask = np.zeros((height-1, width-1), dtype=bool)
    for row in range(height-1):
        mask[row] = shapely.covers(water, shapely.box(x[:-1], y[row+1], x[1:], y[row]))
    transitions = np.diff(np.r_[False, mask.ravel(), False].astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return {'width': width, 'height': height, 'runs': [[int(a), int(b-a)] for a,b in zip(starts,ends)]}


def surfaces(scene):
    coast = scene.get('coast', {})
    result = {'version': 1, 'vertices': [], 'triangles': [], 'shore_fade': [],
              'source': coast.get('source', 'No resolved coastline'),
              'limitations': 'Coastal surface only; no tides, bathymetry, breaking waves, wakes, or hydrodynamic coupling. Approximate source-datum zero sea level.'}
    if coast.get('status') != 'resolved':
        return result
    coastal=scene.get('coastal_surface',{})
    regions = coastal.get('water_regions',coast.get('water_regions'))
    if regions is None:
        regions = [{'exterior': p, 'holes': []} for p in coast.get('water_polygons', [])]
    polygons = [Polygon([p[:2] for p in region['exterior']],
                        [[p[:2] for p in hole] for hole in region['holes']]) for region in regions]
    if any(not p.is_valid for p in polygons):
        raise ValueError('Invalid coastal water polygon; refusing to flood land')
    water = unary_union(polygons)
    result.update(mesh(water, step=2))
    if len(result['vertices']) > 1000000:
        raise ValueError('Runtime water mesh exceeds vertex budget')
    if result['vertices']:
        xy = np.asarray(result['vertices'])[:, :2]
        # Fade displacement at all domain boundaries, including islands. The
        # tile edge also fades until neighboring tiles can share their domain.
        distances = shapely.distance(shapely.points(xy), water.boundary)
        result['shore_fade'] = np.minimum(distances/8, 1).round(6).tolist()
        z = float(coast['water_surface_local_m'])
        for point in result['vertices']:
            point[2] = z
    result['area_m2'] = water.area
    result['grid_step_m'] = 2
    if scene.get('terrain'):
        retained=unary_union([Polygon([p[:2] for p in r['exterior']],[[p[:2] for p in h] for h in r['holes']]) for r in coastal.get('retained_terrain_regions',[])])
        result['terrain_quad_exclusions'] = terrain_exclusions(scene['terrain'], water.difference(retained))
        result['terrain_shore_cuts'] = shore_cuts(scene['terrain'],water.difference(retained))
    if coastal:
        result['source']+='; mapped intertidal terrain retained and natural coastal-cover water domain'
        result['limitations']='Tide-controlled base plane intersecting existing terrain within mapped coastal cover. Procedural waves; no hydrodynamic flow, erosion, wave runup, wakes or vessel coupling.'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene', type=Path)
    args = parser.parse_args()
    scene = json.loads(args.scene.read_text())
    scene['water_surfaces'] = surfaces(scene)
    args.scene.write_text(json.dumps(scene, indent=2), encoding='utf-8')
    print(json.dumps({'water_vertices': len(scene['water_surfaces']['vertices']),
                      'water_triangles': len(scene['water_surfaces']['triangles'])//3}))
