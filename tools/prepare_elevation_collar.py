"""Replace a bounded continuous-land collar, preserving the core and far terrain."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import shapely
from shapely.geometry import box, Polygon
from context_features import ROOT, SurfaceSampler, buildings, structure, digest
from prepare_surroundings import triangulate_context, conform_edges, save_mesh, raster_terrain, curvature
from grade_roads import render_terrain
from refine_terrain_surface import terrain_heights


def read_mesh(spec):
    path = ROOT / spec['file']
    if digest(path) != spec['sha256']:
        raise ValueError('Display mesh identity mismatch')
    data = path.read_bytes()
    magic, version, count, length = struct.unpack('<4sIII', data[:16])
    if magic != b'TTC1' or version != 1 or len(data) != 16 + count * 16 + length * 4:
        raise ValueError('Unsupported mesh encoding')
    return (np.frombuffer(data, dtype='<f4', count=count * 4, offset=16).reshape(-1, 4)[:, :3].astype(float),
            np.frombuffer(data, dtype='<u4', count=length, offset=16 + count * 16).reshape(-1, 3))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def blend_heights(old, target, weight):
    result = target.copy()
    transition = weight < 1
    # Fully replaced vertices need only the new source. NaN*0 from an old
    # quantized boundary query must not poison their valid target elevation.
    if not np.isfinite(old[transition]).all() or not np.isfinite(target).all():
        raise ValueError('Height blend lacks required source support')
    result[transition] = old[transition] * (1 - weight[transition]) + target[transition] * weight[transition]
    return result


class CollarUnsupported(ValueError):
    """Valid source geometry needs a collar treatment not implemented here."""


def collar_domain(vertices, faces, bounds, radius):
    triangles = vertices[faces, :2]
    inside = (np.abs(triangles) <= radius + 1e-5).all(axis=(1, 2))
    outside = (np.abs(triangles.mean(axis=1)) >= radius - 1e-5).any(axis=1)
    if np.any(~inside & ~outside):
        raise CollarUnsupported('Patch would cut an existing coarse triangle')
    removed = shapely.coverage_union_all(shapely.polygons(triangles[inside]))
    expected = box(-radius, -radius, radius, radius).difference(box(*bounds))
    if removed.symmetric_difference(expected).area > .1:
        raise CollarUnsupported('Coastal or other cut land boundary needs a constrained collar')
    return inside, removed


def choose_spacing(area, old_vertex_count, source_spacing):
    # Reserve headroom for clipped core boundaries and conforming seam nodes.
    # Coarse geometry is retained, so account for it before choosing a grid.
    for step in (2, 3, 4, 5, 6, 8):
        if step >= source_spacing and old_vertex_count + area / step**2 + 10000 <= 950000:
            return step
    raise CollarUnsupported('Fine collar would exceed the bounded mesh budget')


def reanchor(scene, original_features):
    spec = scene['surroundings']['features']
    data = copy.deepcopy(original_features)
    sampler = SurfaceSampler(scene)
    xy = np.asarray([t['position'][:2] for t in data['trees']], dtype=float).reshape(-1, 2)
    heights = sampler.sample(xy)
    if not np.isfinite(heights).all():
        raise ValueError('Tree left the new display surface')
    for tree, z in zip(data['trees'], heights):
        tree['position'][2] = float(z)
    raw_spec = data['source']['osm']
    if digest(ROOT / raw_spec['file']) != raw_spec['sha256']:
        raise ValueError('Structure source identity mismatch')
    records, _ = buildings(json.loads((ROOT / raw_spec['file']).read_bytes()), scene['origin']['latitude'], scene['origin']['longitude'])
    by_id = {}
    for record in records:
        for index, polygon in enumerate(shapely.get_parts(record['geometry'])):
            identity = record['id'] + (f'/island_{index}' if record['geometry'].geom_type == 'MultiPolygon' else '')
            if isinstance(polygon, Polygon):
                by_id[identity] = (record, polygon)
    rebuilt = []
    for old in data['buildings']:
        if old['id'] not in by_id:
            raise ValueError('Cannot recover original building source: ' + old['id'])
        record, polygon = by_id[old['id']]
        new = structure(record, polygon, sampler)
        new['id'] = old['id']
        for key in ('id', 'is_part', 'height_m', 'min_height_m', 'height_source', 'roof_shape',
                    'wall_colour', 'roof_colour', 'floor_height_m', 'bay_width_m'):
            if new[key] != old[key]:
                raise ValueError('Reanchoring changed structure identity/appearance: ' + key)
        rebuilt.append(new)
    data['buildings'] = rebuilt
    budget = sum(6 * sum(len(r) for r in b['wall_rings']) + len(b['roof_triangles']) + len(b['underside_vertices']) for b in rebuilt)
    if budget > 2000000:
        raise ValueError('Reanchored structures exceed the existing geometry budget')
    data['audit']['building_vertex_budget'] = budget
    data['source']['terrain_collar_update'] = {'previous_features_sha256': spec['sha256'],
        'previous_land_mesh_sha256': data['source']['land_mesh_sha256'],
        'generator_sha256': digest(__file__), 'scope': 'Only vertical tree anchors and terrain-supported structure geometry regenerated.'}
    data['source']['land_mesh_sha256'] = scene['surroundings']['meshes']['land']['sha256']
    base = {k: v for k, v in scene['surroundings'].items() if k != 'features'}
    data['source']['context_sha256'] = hashlib.sha256(json.dumps(base, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    payload = json.dumps(data, separators=(',', ':')).encode()
    if len(payload) > 48 * 1024**2:
        raise ValueError('Reanchored features exceed the existing file budget')
    sha = hashlib.sha256(payload).hexdigest()
    path = ROOT / 'data/context_features' / (sha[:20] + '.json')
    path.write_bytes(payload)
    scene['surroundings']['features'] = {**spec, 'file': path.relative_to(ROOT).as_posix(), 'sha256': sha, 'bytes': len(payload)}


def prepare(scene, source, step=None):
    original = scene
    scene = copy.deepcopy(scene)
    context = scene['surroundings']
    if source['origin'] != scene['origin'] or source['core_bounds_m'] != context['core_bounds_m']:
        raise ValueError('Elevation collar does not match scene coordinates')
    if (step is not None and not 2 <= step <= 8) or digest(ROOT / source['file']) != source['sha256']:
        raise ValueError('Invalid collar spacing or source identity')
    old_v, old_f = read_mesh(context['meshes']['land'])
    bounds = context['core_bounds_m']
    # Align the patch to existing coarse grid edges. No triangles may straddle
    # the cut; this keeps the retained distant surface exactly recoverable.
    outer_step = context['grid_spacing_m']
    extent = source['extent_m']
    radius = np.floor(min(-extent['west_m'], extent['east_m'], -extent['south_m'], extent['north_m']) / outer_step) * outer_step
    if radius - max(map(abs, bounds)) < 300:
        raise ValueError('Source collar is too narrow for a bounded outer transition')
    inside, removed = collar_domain(old_v, old_f, bounds, radius)
    automatic_spacing = step is None
    if automatic_spacing:
        step = choose_spacing(removed.area, len(old_v), max(source['output_pixel_spacing_m']))
    print(json.dumps({'stage': 'triangulate collar', 'radius_m': radius, 'step_m': step}), flush=True)
    near_v, near_f = triangulate_context(removed, step)
    outer_f = old_f[~inside]
    combined = np.vstack((near_v, old_v))
    faces = np.vstack((near_f, outer_f + len(near_v)))
    # Reuse shared XY vertices; preserve the already-conforming internal
    # triangulations and only split faces adjacent to the patch interface.
    xy, inverse = np.unique(combined[:, :2], axis=0, return_inverse=True)
    faces = inverse[faces]
    vertices = np.column_stack((xy, np.zeros(len(xy))))
    touching = np.isclose(np.abs(vertices[faces, :2]), radius, atol=1e-5, rtol=0).any(axis=(1, 2))
    seam_faces = faces[touching]
    ids, seam_inverse = np.unique(seam_faces, return_inverse=True)
    seam_v, seam_f = conform_edges(vertices[ids], seam_inverse.reshape(-1, 3))
    extra = seam_v[len(ids):]
    remap = np.r_[ids, np.arange(len(vertices), len(vertices) + len(extra))]
    vertices = np.vstack((vertices, extra))
    faces = np.vstack((faces[~touching], remap[seam_f])).astype(np.uint32)
    if len(vertices) > 1000000 or faces.size > 6000000:
        raise ValueError('Fine collar exceeds the existing mesh budget; increase spacing')
    print(json.dumps({'stage': 'sample elevations', 'vertices': len(vertices), 'triangles': len(faces)}), flush=True)
    old_sampler = SurfaceSampler(original)
    old_z = old_sampler.sample(vertices[:, :2])
    fine, _ = raster_terrain(ROOT / source['file'], source['metadata'], scene['origin']['latitude'], scene['origin']['longitude'])
    core = render_terrain(scene)
    active = (np.abs(vertices[:, :2]) <= radius + 1e-5).all(axis=1)
    p = vertices[active, :2]
    edge = np.clip(p, bounds[:2], bounds[2:])
    distance = np.max(abs(p - edge), axis=1)

    def source_height(points):
        return terrain_heights(fine, points) - scene['origin']['altitude_m'] - curvature(points, scene['origin']['latitude'])

    target = source_height(p)
    # Correct only the small mismatch at the core edge, rather than extending
    # clamped edge heights outwards and flattening the actual slope.
    correction = terrain_heights(core, edge) - source_height(edge)
    target += correction * (1 - smooth(distance / 20))
    weight = smooth((radius - np.abs(p).max(axis=1)) / 180)
    vertices[:, 2] = old_z
    vertices[active, 2] = blend_heights(old_z[active], target, weight)
    if not np.isfinite(vertices).all():
        raise ValueError('New collar lacks complete displayed/source height support')
    key = hashlib.sha256((source['sha256'] + context['meshes']['land']['sha256'] + str(step) + digest(__file__)).encode()).hexdigest()[:20]
    folder = ROOT / 'data/surroundings' / ('relief_' + key)
    folder.mkdir(parents=True, exist_ok=True)
    old_mesh = context['meshes']['land']
    context['meshes']['land'] = save_mesh(folder / 'land.bin', vertices, faces, np.zeros(len(vertices)))
    context['fine_elevation_collar'] = {'source': source, 'mesh_spacing_m': step, 'automatic_mesh_spacing': automatic_spacing, 'patch_radius_m': float(radius),
        'outer_blend_m': 180, 'core_offset_blend_m': 20, 'previous_land_mesh': old_mesh,
        'generator_sha256': digest(__file__), 'scope': 'Continuous-land display collar. Core and far surface retained; no new collision or simulation extent.'}
    context['fine_elevation_status'] = {
        'status': 'prepared', 'code': 'fine_collar', 'message': 'Detailed surrounding terrain collar prepared.',
        'mesh_spacing_m': step, 'source_output_spacing_m': source['output_pixel_spacing_m'],
        'scope': 'Bounded continuous-land display collar; distant geometry remains coarse.'}
    if 'features' in context:
        spec = context['features']
        if digest(ROOT / spec['file']) != spec['sha256']:
            raise ValueError('Original features identity mismatch')
        reanchor(scene, json.loads((ROOT / spec['file']).read_bytes()))
    print(json.dumps({'stage': 'prepared', 'mesh': context['meshes']['land'], 'features': context.get('features', {}).get('file')}), flush=True)
    return scene


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path)
    p.add_argument('elevation', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--spacing', type=float, help='Explicit 2–8 m grid; omitted selects a bounded grid from source spacing and area')
    a = p.parse_args()
    result = prepare(json.loads(a.scene.read_bytes()), json.loads(a.elevation.read_bytes()), a.spacing)
    temporary = a.output.with_suffix('.collar.tmp')
    temporary.write_text(json.dumps(result, separators=(',', ':')))
    temporary.replace(a.output)
