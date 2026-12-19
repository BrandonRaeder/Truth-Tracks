"""Bounded physical ground coverage from retained context evidence.

The same classifiers and material palette as the core are used. This adds
appearance fields only; it never edits elevation, objects or simulation bounds.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from context_features import ROOT, SurfaceSampler, digest, buildings
from prepare_scene import local_point, number
from prepare_surface_mask import classify
from natural_surfaces import classify_natural
from forest_floor import prepare as prepare_forest


def generator_source_receipts():
    # A direct CLI invocation registers this producer as __main__, not under
    # its import name. Use its actual __file__ in both execution paths.
    return {name:digest(Path(__file__) if name=='prepare_context_ground.py' else Path(sys.modules[Path(name).stem].__file__))
            for name in ('prepare_context_ground.py','prepare_surface_mask.py','natural_surfaces.py','forest_floor.py')}


def verified(spec, path_key='file', hash_key='sha256'):
    path = ROOT/spec[path_key]
    if digest(path) != spec[hash_key]:
        raise ValueError('Context ground source hash mismatch: '+str(path))
    return path


def save_mask(image, role):
    folder = ROOT/'data/rasters'; folder.mkdir(exist_ok=True)
    path = folder/('context_'+role+'_'+hashlib.sha256(image.tobytes()).hexdigest()[:20]+'.png')
    Image.fromarray(image).save(path)
    return {'file': path.relative_to(ROOT).as_posix(), 'sha256': digest(path),
            'width': image.shape[1], 'height': image.shape[0], 'bytes': path.stat().st_size}


def mask_spacing(radius):
    if not math.isfinite(radius) or not 1 <= radius <= 5000:
        raise ValueError('Ground radius must be finite and within 1–5000 m')
    # nextafter avoids ceil rounding to 1537 in the shared classifier.
    return float(np.nextafter(2*radius/min(1536, math.ceil(radius)), math.inf))


def unsupported_pixels(unsupported, shape):
    height,width=unsupported.shape
    px=np.minimum(((np.arange(shape[1])+.5)/shape[1]*(width-1)).astype(int),width-2)
    py=np.minimum(((np.arange(shape[0])+.5)/shape[0]*(height-1)).astype(int),height-2)
    missing=binary_dilation(unsupported,iterations=2)
    return (missing[py[:,None],px] | missing[py[:,None]+1,px] |
            missing[py[:,None],px+1] | missing[py[:,None]+1,px+1])


def prepare(original):
    scene = copy.deepcopy(original)
    context = scene.get('surroundings', {})
    features = context.get('features')
    if not features:
        return scene
    data = json.loads(verified(features).read_bytes())
    if data['source']['land_mesh_sha256'] != context['meshes']['land']['sha256']:
        raise ValueError('Context ground features refer to different terrain')
    source = data['source']; cover = source['landcover']
    cover_path = verified({'file': cover['file'], 'sha256': cover['source']['sha256']})
    classes = np.asarray(Image.open(cover_path))
    if classes.shape != (cover['height'], cover['width']):
        raise ValueError('Context land-cover dimensions mismatch')
    raw = json.loads(verified(source['osm']).read_bytes())
    bounds = context['core_bounds_m']
    radius = min(features['radius_m'], max(map(abs, bounds))+600)
    # Around 2 m where possible; at most 1536 squared, independent of scene size.
    spacing = mask_spacing(radius)
    extent = dict(west_m=-radius, east_m=radius, south_m=-radius, north_m=radius)
    sampler = SurfaceSampler(scene)
    size = math.ceil(2*radius/4)+1
    x, y = np.meshgrid(np.linspace(-radius, radius, size), np.linspace(radius, -radius, size))
    heights = sampler.sample(np.column_stack((x.ravel(), y.ravel()))).reshape(size, size)
    # Missing land may border coasts. It is excluded from the appearance field;
    # zero storage values below are never used as geometric elevations.
    unsupported = ~np.isfinite(heights)
    terrain = {**extent, 'width': size, 'height': size, 'heights_m': np.nan_to_num(heights).ravel()}
    records, _ = buildings(raw, scene['origin']['latitude'], scene['origin']['longitude'])
    roads = []
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    for element in raw['elements']:
        tags = element.get('tags', {}); points = element.get('geometry', [])
        if element['type']=='way' and 'highway' in tags and len(points)>1:
            roads.append({'points': [local_point(p['lat'],p['lon'],lat,lon) for p in points],
                          'width_m': number(tags.get('width'), 8 if tags['highway'] in ('primary','secondary','trunk','motorway') else 4)})
    structures = []
    import shapely
    for record in records:
        for polygon in shapely.get_parts(record['geometry']):
            if polygon.geom_type == 'Polygon':
                structures.append({'footprint': [[x,y,0] for x,y in polygon.exterior.coords]})
    virtual = {'origin':scene['origin'], 'terrain':terrain, 'landcover_raster':cover,
               'landcover':scene.get('landcover', []), 'buildings':structures, 'roads':roads,
               'source': {'raw_sha256':source['osm']['sha256']}}
    for key in ('coast','inland_water','ecology','forest_type','canopy_evidence','precipitation','pedestrian_ground_exclusions','mapped_ground_surfaces','ground_surface_areas','ground_surface_evidence'):
        if scene.get(key):virtual[key]=scene[key]
    base, counts = classify(virtual, classes, spacing_m=spacing)
    shape = base.shape[:2]
    # Include gradient stencils, so missing coastal support cannot infer rock.
    blocked = unsupported_pixels(unsupported,shape)
    from prepare_surface_mask import ground_exclusions
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    exclusions = ground_exclusions(virtual)
    if exclusions:
        blocked |= rasterize([(p,1) for p in exclusions],out_shape=shape,
                   transform=from_bounds(-radius,-radius,radius,radius,shape[1],shape[0]),fill=0,dtype='uint8')>0
    base[blocked]=0
    natural, natural_counts = classify_natural(virtual,classes,shape,blocked)
    base_spec=save_mask(base,'ground'); natural_spec=save_mask(natural,'natural')
    virtual['ground_materials']={'mask_file':base_spec['file'],'mask_sha256':base_spec['sha256'],
        'extent_m':extent,'natural_surfaces':{'mask_file':natural_spec['file'],'sha256':natural_spec['sha256']}}
    forest=prepare_forest(virtual)
    forest_spec={key:forest[key] for key in ('file','sha256','width','height')}
    forest_spec['bytes']=(ROOT/forest_spec['file']).stat().st_size
    masks={}
    for role,spec in [('base',base_spec),('natural',natural_spec),('forest',forest_spec)]:
        target=ROOT/'data/surroundings'/('ground_'+spec['sha256'][:20]+'.png')
        target.write_bytes((ROOT/spec['file']).read_bytes())
        masks[role]={**spec,'file':target.relative_to(ROOT).as_posix()}
    features['ground_materials']={'schema_version':1,'extent_m':extent,'masks':masks,
        'source_features_sha256':features['sha256'],'source_land_mesh_sha256':context['meshes']['land']['sha256'],
        'source_landcover_sha256':cover['source']['sha256'],'source_osm_sha256':source['osm']['sha256'],
        'generator_sources':generator_source_receipts(),
        'output_spacing_m':[2*radius/shape[1],2*radius/shape[0]],'slope_sampling_m':2*radius/(size-1),
        'class_pixels_before_display_support':counts,'natural_counts':natural_counts,'unsupported_or_excluded_pixels':int(blocked.sum()),
        'forest_model':forest,'edge_fade_m':32,
        'scope':'Appearance only. Shared core physical palette and classifiers; no relief displacement or collision changes.',
        'limitations':['WorldCover retains 10 m source resolution and 2021 date; finer mask sampling adds no surveyed detail.',
            'Soil and slope-conditioned rock are appearance priors, not measured composition. Snow/ice is persistent cover, not current weather.',
            'Context OSM acquisition includes buildings and roads. Other explicit cover comes from the existing core query only.',
            'Unknown urban ground, cropland and unsupported areas retain imagery. Forest floor uses two scans and recorded climate priors.',
            'Coverage fades over 32 m at the bounded mask extent; camera-driven streaming and context grass geometry remain separate work.']}
    if scene.get('mapped_ground_surfaces') is not None:
        from mapped_ground_surfaces import proposals
        features['ground_materials']['mapped_surface_coverage']=proposals(virtual)[1]
        features['ground_materials']['generator_sources']['mapped_ground_surfaces.py']=digest(Path(sys.modules['mapped_ground_surfaces'].__file__))
    return scene


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    scene=prepare(json.loads(a.scene.read_bytes()));target=a.output or a.scene
    temporary=target.with_suffix('.ground.tmp');temporary.write_text(json.dumps(scene,separators=(',',':')));temporary.replace(target)
    print(json.dumps(scene.get('surroundings',{}).get('features',{}).get('ground_materials',{}),indent=2))
