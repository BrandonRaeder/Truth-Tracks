"""Original MIT. Roof surfaces inside the immutable online scene transaction.

Run after wall/context structures and before context masks/dependent vegetation.
No source acquisition or asset authoring. Selected invalid contracts fail closed.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import uuid
from context_budget_v1 import HARD_CONTEXT_BYTES,HARD_RAW_OSM_BYTES
from prepare_urban_canopy_optional import path,receipt as source_receipt,snapshot,ROOT

MODEL='shared_roof_surface_v1'
CATALOG='data/assets/buildings/roof_surface_materials_v1.json'
ROLES={'membrane','shingle','slate','metal','grass','glass'}


def receipt(file):
    row=source_receipt(file)
    return {**row,'bytes':path(file).stat().st_size}


def checked(spec,maximum):
    if not isinstance(spec,dict) or set(('file','sha256','bytes'))-set(spec):
        raise ValueError('Incomplete roof source receipt')
    actual=receipt(spec['file'])
    if actual!=spec or actual['bytes']>maximum:
        raise ValueError('Roof source receipt changed or exceeds its bound')
    return path(spec['file'])


def appearance(row):
    a=row.get('roof_appearance',{});colour=a.get('albedo_linear')
    return (a.get('schema_version')==1 and a.get('model')==MODEL and a.get('role') in ROLES
            and isinstance(colour,list) and len(colour)==3
            and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and 0<=v<=1 for v in colour))


def requested_cache_ready(scene):
    """Validate selected preparation, without rehashing the texture corpus.

    Actual UMaterial/package/default checks remain the strict native initializer.
    This verifies exact retained producer/source/catalog and core/context recipe.
    """
    try:
        declaration=scene['building_roof_surface'];proof=dict(declaration);recipe=proof.pop('recipe_sha256')
        if declaration['schema_version']!=1 or declaration['model']!=MODEL or len(recipe)!=64:return False
        canonical=json.dumps(proof,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        if hashlib.sha256(canonical).hexdigest()!=recipe:return False
        if declaration['material_catalog']['file']!=CATALOG:return False
        catalog=json.loads(checked(declaration['material_catalog'],2*1024**2).read_bytes())
        if (catalog.get('passed') is not True or catalog.get('schema_version')!=1 or catalog.get('model')!=MODEL
            or len(catalog['materials'])!=6 or {r['role'] for r in catalog['materials']}!=ROLES):return False
        for key,maximum in (('source_scene',256*1024**2),('producer',8*1024**2),('colour_parser',8*1024**2),('source_parser',8*1024**2)):
            checked(declaration[key],maximum)
        if declaration['producer']['file']!='tools/roof_surface_appearance.py':return False
        buildings=scene['buildings']
        if declaration['core_buildings']!=len(buildings) or not all(appearance(r) for r in buildings):return False
        spec=scene.get('surroundings',{}).get('features')
        if spec:
            checked(declaration['source_context'],HARD_CONTEXT_BYTES);checked(declaration['mapped_context_source'],HARD_RAW_OSM_BYTES)
            context=json.loads(checked({k:spec[k] for k in ('file','sha256','bytes')},HARD_CONTEXT_BYTES).read_bytes())
            return (context.get('building_roof_surface',{}).get('recipe_sha256')==recipe
                    and declaration['context_buildings']==len(context['buildings'])
                    and all(appearance(r) for r in context['buildings']))
        return declaration['context_buildings']==0 and declaration['source_context'] is None
    except (OSError,ValueError,TypeError,KeyError,OverflowError):
        return False


def apply(scene_file,*,output_dir=None):
    scene=path(scene_file);original=receipt(scene);document=json.loads(scene.read_bytes())
    if 'building_roof_surface' in document:
        if not requested_cache_ready(document):raise ValueError('Existing roof surface preparation is invalid; retain the previous scene and prepare a fresh location')
        return dict(passed=True,already_prepared=True,published_scene=original,message='Roof surfaces already prepared.')
    features=document.get('surroundings',{}).get('features',{})
    if any(k in features for k in ('ground_materials','understory','forest_grass')):
        raise ValueError('Prepare roof surfaces before context ground and dependent vegetation; use the full location transaction')
    folder=path(output_dir or ('data/preparation/building_roofs/'+uuid.uuid4().hex))
    if folder.exists() or not folder.resolve().is_relative_to(ROOT):raise ValueError('Fresh project-local roof products directory required')
    folder.mkdir(parents=True);parent=folder/'source_scene.json';mode=snapshot(scene,parent);source=receipt(parent)
    if source!=dict(original,file=parent.relative_to(ROOT).as_posix()):raise ValueError('Scene changed while retaining roof parent')
    from roof_surface_appearance import prepare
    result=prepare(parent,folder/'products',publish_context=True)
    if result.get('passed') is not True or result.get('native_ready') is not True:raise ValueError('Roof producer did not return an admitted scene')
    child=result['scene'];checked(child,256*1024**2)
    if not requested_cache_ready(json.loads(path(child['file']).read_bytes())):raise ValueError('Prepared roof source/catalog/core/context contract failed')
    temporary=scene.with_name(scene.name+'.roofs-'+uuid.uuid4().hex+'.tmp')
    try:
        # Copy, never hardlink, the producer output: downstream steps may write
        # the published working scene in place while products must stay frozen.
        with path(child['file']).open('rb') as incoming,temporary.open('xb') as outgoing:
            shutil.copyfileobj(incoming,outgoing,1024**2)
        if receipt(temporary)['sha256']!=child['sha256']:raise ValueError('Roof publication copy differs')
        if receipt(scene)!=original or receipt(parent)!=source:raise ValueError('Scene changed during roof transaction')
        os.replace(temporary,scene)
    finally:temporary.unlink(missing_ok=True)
    report=dict(passed=True,source_scene=source,snapshot_mode=mode,producer_report=receipt(folder/'products/preparation.json'),
                producer_output=child,published_scene=receipt(scene),wrapper=receipt(__file__),
                message='Roof surfaces prepared.',scope='Roof material/colour only. Existing geometry and tree rows unchanged; downstream dependent context masks must run next. Actual native assets/readbacks remain required.')
    (folder/'transaction.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene');p.add_argument('--output-dir');a=p.parse_args();print(json.dumps(apply(a.scene,output_dir=a.output_dir)))
