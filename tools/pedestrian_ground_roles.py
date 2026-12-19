"""Original MIT. Retained appearance masks, independent of physical clearance.

No classification, imagery, geometry or vegetation field is changed. Original
pre-footway masks are admitted only against exact retained source/parent bytes.
"""
import copy,hashlib,json,os
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
MODEL='retained_pre_footway_ground_roles_v1'

def need(ok,message):
    if not ok:raise ValueError(message)

def path(name):
    p=Path(os.path.abspath(name if Path(name).is_absolute() else ROOT/name));need(p.is_relative_to(ROOT),'Ground role path leaves project');return p

def receipt(name):
    p=path(name);b=p.read_bytes();return dict(file=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))

def load(ref,limit):
    p=path(ref['file']);need(p.is_file() and 0<p.stat().st_size<=limit,'Ground role source size');b=p.read_bytes();need(hashlib.sha256(b).hexdigest()==ref['sha256'],'Ground role source SHA changed');return json.loads(b)

def sanitized(scene):
    value=dict(scene);value.pop('pedestrian_surfaces',None);value.pop('ground_albedo',None)
    if 'ground_materials' in value:value['ground_materials']=dict(value['ground_materials']);value['ground_materials'].pop('appearance_coverage',None)
    return value

def masks(scene,context=False):
    if context:
        g=scene.get('surroundings',{}).get('features',{}).get('ground_materials');return None if g is None else dict(extent_m=g['extent_m'],masks=copy.deepcopy(g['masks']))
    g=scene['ground_materials'];result={'base':dict(file=g['mask_file'],sha256=g['mask_sha256'],width=g['mask_width'],height=g['mask_height'])}
    for key,role,filekey in [('natural_surfaces','natural','mask_file'),('forest_floor','forest','file')]:
        if key in g:result[role]={**{k:g[key][k] for k in ('sha256','width','height')},'file':g[key][filekey]}
    return dict(extent_m=g['extent_m'],masks=result)

def read(scene,*,verify_sources=True):
    spec=scene.get('ground_materials',{}).get('appearance_coverage')
    if spec is None:return None
    need(spec['schema_version']==1 and spec['model']==MODEL,'Unsupported appearance coverage')
    proof=load(spec,2*1024**2);need(proof['schema_version']==1 and proof['model']==MODEL,'Ground role proof schema')
    if verify_sources:
        physical=load(proof['physical_parent'],128*1024**2);original=load(proof['original_scene'],128*1024**2);old=load(proof['previous_payload'],48*1024**2)
        need(old['parent_scene']==proof['physical_parent'] and old['geometry_source_scene']==proof['original_scene'],'Ground role source chain differs')
        need(sanitized(scene)==sanitized(physical),'Ground role composition changed physical/classification/vegetation inputs')
        need(physical['pedestrian_ground_exclusions']==proof['physical_exclusions'],'Conservative physical exclusion changed')
        for key in ('origin','terrain','terrain_bathymetry','inland_bathymetry','terrain_grading','buildings','roads','road_surfaces','vegetation','coast','inland_water','water_surfaces'):
            need(original.get(key)==physical.get(key),'Original appearance belongs to different geometry: '+key)
        def context_geometry(value):
            if value is None:return None
            obj=dict(value)
            if 'features' in obj:
                obj['features']=dict(obj['features'])
                for key in ('ground_materials','understory','forest_grass'):obj['features'].pop(key,None)
            return obj
        a,b=context_geometry(original.get('surroundings')),context_geometry(physical.get('surroundings'))
        need(a==b,'Original appearance belongs to different context geometry/source/tree rows')
        for flag in (False,True):
            key='context' if flag else 'core';need(proof.get(key)==masks(original,flag),'Retained mask fields differ from original source')
            want=masks(physical,flag);have=proof.get(key)
            need((want is None)==(have is None),'Ground role context presence differs')
            if want:
                need(want['extent_m']==have['extent_m'] and set(want['masks'])==set(have['masks']),'Ground role grid/role set differs')
                for role,r in have['masks'].items():
                    q=want['masks'][role];need((r['width'],r['height'])==(q['width'],q['height']),'Ground role mask dimensions differ')
    return proof

def dependencies(scene):
    proof=read(scene)
    if proof is None:return []
    refs=[receipt(scene['ground_materials']['appearance_coverage']['file'])]
    for key in ('core','context'):
        if proof.get(key):
            for r in proof[key]['masks'].values():
                p=path(r['file']);need(p.is_file() and p.stat().st_size<=32*1024**2,'Appearance mask size');ref=receipt(p);need(ref['sha256']==r['sha256'],'Appearance mask SHA differs');refs.append(ref)
    return list({r['file']:r for r in refs}.values())
