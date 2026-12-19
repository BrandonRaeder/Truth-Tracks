"""Continue the core candidate lattice, thinning gradually into distant stands."""
import hashlib
import math
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Polygon
from context_features import ROOT, SurfaceSampler
from generate_vegetation import generate
from prepare_scene import local_point, number


def outside_distance(x, y, bounds):
    return math.hypot(max(bounds[0] - x, 0, x - bounds[2]),
                      max(bounds[1] - y, 0, y - bounds[3]))


def retention(distance, near_spacing, far_spacing, transition_m):
    t = min(1., max(0., distance / transition_m))
    blend = t * t * (3 - 2 * t)
    return 1 - blend * (1 - (near_spacing / far_spacing) ** 2)


def retain(tree, bounds, near_spacing, far_spacing, transition_m):
    # Independent of the shape RNG and input iteration order; expanding the
    # context extent retains identical decisions at shared coordinates.
    score = int.from_bytes(hashlib.sha256(('context-density-v1:' + tree['id']).encode()).digest()[:8], 'big') / 2**64
    return score < retention(outside_distance(*tree['position'][:2], bounds), near_spacing, far_spacing, transition_m)


def budgeted_candidates(candidates,bounds,near_spacing,far_spacing,transition_m,budget=120000):
    selected=[t for t in candidates if retain(t,bounds,near_spacing,far_spacing,transition_m)]
    while len(selected)>budget and far_spacing<30:
        far_spacing=min(30,far_spacing+2)
        selected=[t for t in candidates if retain(t,bounds,near_spacing,far_spacing,transition_m)]
    if len(selected)>budget:raise ValueError('Tree instance budget exceeded even at maximum distant spacing; use a smaller radius')
    return selected,far_spacing


def prepare_trees(scene, raw, records, raster, radius, far_spacing, transition_m=400):
    core_model = scene.get('vegetation', {})
    near_spacing = float(core_model.get('candidate_spacing_m', 8))
    seed = int(core_model.get('seed', 42))
    if not (5 <= near_spacing <= far_spacing <= 30) or not 50 <= transition_m <= 1000:
        raise ValueError('Context spacing must be at least the core spacing (5–30 m); transition must be 50–1000 m')
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    roads = []
    for element in raw['elements']:
        tags, points = element.get('tags', {}), element.get('geometry', [])
        if element['type'] == 'way' and 'highway' in tags and len(points) > 1:
            roads.append({'points': [local_point(p['lat'], p['lon'], lat, lon) for p in points],
                          'width_m': number(tags.get('width'), 8 if tags['highway'] in ('primary', 'secondary', 'trunk', 'motorway') else 4)})
    exclusions = []
    for record in records:
        for polygon in shapely.get_parts(record['geometry']):
            if isinstance(polygon, Polygon):
                exclusions.append({'footprint': [[x, y, 0] for x, y in polygon.exterior.coords]})
    plant_scene = {'origin': scene['origin'], 'radius_m': radius / 1.25,
                   'landcover_raster': raster, 'buildings': exclusions, 'roads': roads}
    for name in ('ecology', 'canopy_evidence', 'forest_type', 'coast', 'inland_water','wetland_evidence'):
        if scene.get(name):
            plant_scene[name] = scene[name]
    with Image.open(ROOT / raster['file']) as classes:
        model = generate(plant_scene, classes, seed, near_spacing)
    candidates = model.pop('instances')
    bounds = scene['surroundings']['core_bounds_m']
    candidates = [t for t in candidates if max(map(abs, t['position'][:2])) <= radius
                  and outside_distance(*t['position'][:2], bounds) > 0]
    requested_spacing=far_spacing
    # Keep dense, location-anchored near trees; smoothly thin distant stands to
    # fit the existing display budget instead of failing entire forest scenes.
    candidates,far_spacing=budgeted_candidates(candidates,bounds,near_spacing,far_spacing,transition_m)
    xy = np.asarray([t['position'][:2] for t in candidates], dtype=float).reshape(-1, 2)
    heights = SurfaceSampler(scene).sample(xy)
    old = core_model.get('instances', [])
    distances = cKDTree([t['position'][:2] for t in old]).query(xy)[0] if old and len(xy) else np.full(len(xy), math.inf)
    trees = [{**t, 'position': [float(xy[i, 0]), float(xy[i, 1]), float(heights[i])]}
             for i, t in enumerate(candidates) if np.isfinite(heights[i]) and distances[i] >= 3]
    if len(trees) > 120000:
        raise ValueError('Tree instance budget exceeded; use wider spacing or a smaller radius')
    model['context_density'] = {
        'version': 'shared_lattice_smooth_thinning_v1', 'core_candidate_spacing_m': near_spacing,
        'far_equivalent_spacing_m': far_spacing, 'transition_m': transition_m,
        'requested_far_spacing_m':requested_spacing,'budget_adjusted':far_spacing!=requested_spacing,'maximum_instances':120000,
        'far_retention_probability': (near_spacing / far_spacing) ** 2,
        'core_seed': seed, 'core_spacing_was_defaulted': 'candidate_spacing_m' not in core_model,
        'distance': 'Euclidean distance outside the detailed terrain rectangle',
        'selection': 'Independent stable ID hash; cubic smoothstep in retention probability',
        'scope': 'Expected candidate density, not a measured forest density; masks, exclusions and canopy evidence further constrain actual counts.'}
    return trees, model
