"""Original MIT. Opt-in positive mapped surfaces; no unknown-parking inference.

Existing renderer roles are reused. A paver/brick surface uses a declared
concrete appearance proxy, never a claim of matching its actual finish.
"""
import hashlib
from pathlib import Path

import numpy as np
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_bounds

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
MODEL='positive_mapped_ground_surfaces_v1'
SOFT={'grass':('grass',1),'sand':('sand',3),'gravel':('gravel',4),
      'fine_gravel':('gravel',4),'pebblestone':('gravel',4),'shingle':('gravel',4),
      'ground':('soil',2),'earth':('soil',2),'dirt':('soil',2),'compacted':('soil',2)}
HARD={'paving_stones','bricks'}


def enabled(scene):
    declaration=scene.get('mapped_ground_surfaces')
    if declaration is None:return False
    source=scene.get('ground_surface_evidence',{}).get('source',{})
    if declaration!={'schema_version':1,'model':MODEL,'enabled':True,
                     'source_sha256':source.get('sha256')} or not source.get('sha256'):
        raise ValueError('Mapped ground declaration differs from its retained source')
    return True


def decision(tags):
    from urban_paving import _non_ground
    if _non_ground(tags):return None,'non_ground_or_covered'
    if any(tags.get(k,'no')!='no' for k in ('disused','abandoned','demolished','proposed','construction')):
        return None,'lifecycle_disabled'
    if tags.get('highway') in ('steps','crossing','construction','proposed') or tags.get('footway')=='crossing':
        return None,'steps_crossing_or_disabled'
    if tags.get('natural') in ('water','wood','scrub','wetland') or 'water' in tags:
        return None,'conflicting_water_or_woody_cover'
    # Never treat a closed linear road loop as its filled interior.
    if 'highway' in tags and tags.get('area')!='yes' and 'area:highway' not in tags and tags.get('type')!='multipolygon':
        return None,'linear_highway_not_ground_area'
    surface=tags.get('surface')
    if surface in SOFT:
        role,code=SOFT[surface]
        basis='mapped_surface_'+surface
        if surface in ('ground','earth','dirt','compacted'):
            basis+='__generic_soil_material_proxy'
        elif surface in ('fine_gravel','pebblestone','shingle'):
            basis+='__generic_rounded_gravel_material_proxy'
        return (role,code),basis
    if surface in HARD:
        # Restrict to an explicit ground-use area. Reuse the current hard
        # paving material rather than inventing a new native texture role.
        context=(tags.get('area')=='yes' or 'area:highway' in tags or
                 tags.get('leisure')=='pitch' or tags.get('place')=='square' or
                 tags.get('amenity')=='parking')
        if not context:return None,'hard_surface_without_ground_area_context'
        return ('concrete',255),'mapped_surface_'+surface+'__concrete_finish_proxy'
    return None,'no_supported_explicit_surface'


def proposals(scene,root=ROOT):
    if not enabled(scene):return [],None
    from urban_paving import _verify_retained_source
    _verify_retained_source(scene,Path(root).resolve())
    selected=[];held=[]
    for row in scene.get('ground_surface_areas',[]):
        assignment,basis=decision(row['tags'])
        if assignment is None:
            # Record only newly relevant surface families, not every unrelated
            # retained building/parking feature.
            if row['tags'].get('surface') in set(SOFT)|HARD:held.append({'id':row['id'],'reason':basis})
            continue
        polygons=[shapely.Polygon(r['exterior'],r['holes']) for r in row['regions']]
        if not polygons or any(not p.is_valid or p.is_empty for p in polygons):
            raise ValueError('Mapped ground source has invalid polygon/holes')
        area=sum(p.area for p in polygons)
        if not np.isfinite(area) or not 0<area<=50_000:
            held.append({'id':row['id'],'reason':'source_area_outside_0_to50000m2'});continue
        role,code=assignment
        selected.append({'id':row['id'],'source_type':row['source_type'],'source_id':row['source_id'],
                         'tags':row['tags'],'regions':row['regions'],'role':role,'code':code,
                         'basis':basis,'source_area_m2':area})
    if len(selected)>2048:raise ValueError('Mapped surface proposal budget exceeds2048 areas')
    selected.sort(key=lambda r:(-r['source_area_m2'],r['id']))
    proof={'schema_version':1,'model':MODEL,'source':scene['ground_surface_evidence']['source'],
           'selected':selected,'held':held,
           'source_sha256':{'mapped_ground_surfaces.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
           'priority':'Explicit area surfaces override base land-cover appearance inside retained source polygons/holes, before existing physical geometry exclusions. Smaller source areas take priority; stable source-ID tie break.',
           'scope':'OSM tags are mapped assertions, not surveyed composition. Reused soil/gravel/paver finish is labelled as a visual proxy. No unknown parking, landuse-only or colour-only material inference.'}
    return selected,proof


def overlay(scene,role,extent,*,root=ROOT):
    selected,proof=proposals(scene,root)
    if proof is None:return role,None,None
    height,width=role.shape
    if height*width>4_000_000:raise ValueError('Mapped ground grid exceeds4M pixels')
    transform=from_bounds(extent['west_m'],extent['south_m'],extent['east_m'],extent['north_m'],width,height)
    shapes=[]
    for row in selected:
        for r in row['regions']:shapes.append((shapely.Polygon(r['exterior'],r['holes']),row['code']))
    labels=rasterize(shapes,out_shape=role.shape,transform=transform,fill=0,dtype='uint8') if shapes else np.zeros(role.shape,'uint8')
    result=role.copy();result[labels>0]=np.where(labels[labels>0]==255,0,labels[labels>0])
    # Fresh mapped buildings/water may extend past the old core OSM bbox.
    # Never grow new ground appearance into them; ordinary roads/coast and
    # physical path masks are still applied by the existing classifier later.
    protected=[]
    for row in scene['ground_surface_evidence'].get('exclusion_areas',[]):
        if row['exclusion_kind'] not in ('building','water'):continue
        for r in row['regions']:
            p=shapely.Polygon(r['exterior'],r['holes'])
            if not p.is_valid:raise ValueError('Invalid fresh ground exclusion')
            protected.append(p.buffer(.75 if row['exclusion_kind']=='building' else .5))
    blocked=rasterize([(p,1) for p in protected],out_shape=role.shape,transform=transform,fill=0,dtype='uint8')>0 if protected else np.zeros(role.shape,bool)
    # This additional protection is restricted to the new mapped proposal;
    # unchanged baseline classes outside proposals are not rewritten here.
    result[(labels>0)&blocked]=0
    proof['raster_proposals']={'width':width,'height':height,
        'mapped_soft_pixels':int(np.count_nonzero((labels>0)&(labels<255))),
        'mapped_hard_pixels':int(np.count_nonzero(labels==255)),
        'fresh_building_water_excluded_pixels':int(np.count_nonzero((labels>0)&blocked)),
        'not_final_visible_coverage':True}
    # Existing classifier reapplies this after softening. This keeps hard
    # mapped areas and protected overlaps free of interpolated grass blades.
    return result,proof,((labels==255)|((labels>0)&blocked))
