"""Original MIT. New immutable appearance parent/profile/final footway payload.

Retain original visible masks; preserve all conservative physical fields and
exact ribbon geometry. Historical producers remain identified as historical.
"""
import argparse,copy,hashlib,json
from pathlib import Path
from pedestrian_ground_roles import ROOT,MODEL,need,path,receipt,load,masks,read,sanitized

def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'

def compose(scene_file,folder,*,albedo=True,source_files=None,artifact_overlay=None):
    folder=path(folder);need(not folder.exists(),'Fresh composition folder required');scene_ref=receipt(scene_file);scene=json.loads(path(scene_file).read_bytes());need('appearance_coverage' not in scene['ground_materials'],'Existing appearance receipt must remain immutable')
    if 'pedestrian_surfaces' not in scene:return dict(passed=True,applicable=False,scene=scene_ref,reason='No admitted footway layer; keep all original fields and bytes')
    spec=scene['pedestrian_surfaces'];previous=receipt(spec['file']);need(previous['sha256']==spec['sha256'],'Previous exact payload changed');payload=load(previous,48*1024**2);physical=load(payload['parent_scene'],128*1024**2)
    need({k:v for k,v in scene.items() if k!='pedestrian_surfaces'}==physical,'Existing exact additive parent binding differs')
    original=load(payload['geometry_source_scene'],128*1024**2);proof=dict(schema_version=1,model=MODEL,original_scene=payload['geometry_source_scene'],physical_parent=payload['parent_scene'],previous_payload=previous,physical_exclusions=physical['pedestrian_ground_exclusions'],core=masks(original),context=masks(original,True),producer=receipt(__file__),scope='Exact retained original appearance roles only; conservative physical masks, inferred cover, stems and path geometry remain unchanged. Existing unknown stays unknown. Not measured ground reflectance or new surveyed classification.')
    folder.mkdir(parents=True);proof_file=folder/'appearance_proof.json';proof_file.write_bytes(canonical(proof));proof_ref=receipt(proof_file)
    new_parent=dict(physical);new_parent.pop('ground_albedo',None);new_parent['ground_materials']=dict(physical['ground_materials']);new_parent['ground_materials']['appearance_coverage']=dict(schema_version=1,model=MODEL,**proof_ref)
    read(new_parent) # Compare actual source files; do not accept caller-provided mask aliases.
    base_file=folder/'appearance_parent.json';base_file.write_bytes(canonical(new_parent));profile=None
    if albedo:
        need(spec['terrain_mode']=='runtime','Ground-albedo profile still requires runtime terrain')
        from prepare_ground_albedo import prepare
        profile=prepare(base_file,folder/'albedo_parent.json',source_files=source_files);parent_ref=profile['scene'];new_parent=load(parent_ref,128*1024**2)
    else:parent_ref=receipt(base_file)
    fresh=dict(payload);fresh['previous_final_payload']=previous;fresh['previous_final_producer']=fresh.get('final_producer');fresh['parent_scene']=parent_ref;fresh['final_producer']=receipt(__file__)
    fresh['ground_roles_composition']=dict(schema_version=1,proof=proof_ref,previous_scene=scene_ref,previous_physical_payload=previous,physical_fields_unchanged=True,exact_meshes_materials_support_unchanged=True,scope='Retained physical preparation, new appearance-only alias and optional fresh albedo profile. This composer does not claim to rerun historical terrain/understory/forestgrass producers.')
    need(fresh['meshes']==payload['meshes'] and fresh['materials']==payload['materials'] and fresh['support']==payload['support'],'Exact ribbon changed')
    need(sanitized(new_parent)==sanitized(physical),'Physical scene changed while composing appearance')
    data=canonical(fresh);digest=hashlib.sha256(data).hexdigest();logical='data/pedestrian_surfaces/'+digest[:24]+'.json';target=(path(artifact_overlay) if artifact_overlay else ROOT)/logical;target.parent.mkdir(parents=True,exist_ok=True)
    need(not target.exists() or target.read_bytes()==data,'Immutable payload collision')
    if not target.exists():target.write_bytes(data)
    child=dict(new_parent);child['pedestrian_surfaces']={**spec,'file':logical,'sha256':digest,'bytes':len(data)};output=folder/'scene.json';output.write_bytes(canonical(child))
    result=dict(passed=True,applicable=True,scene=receipt(output),parent=parent_ref,payload=dict(file=logical,sha256=digest,bytes=len(data)),staged_payload=receipt(target),appearance_proof=proof_ref,previous_scene=scene_ref,albedo_profile=profile['profile'] if profile else None,physical_masks_and_cover_unchanged=True,exact_ribbon_unchanged=True,tree_rows_unchanged=True)
    (folder/'composition.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');return result

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--scene',required=True);a.add_argument('--output-dir',required=True);a.add_argument('--artifact-overlay');a.add_argument('--no-albedo',action='store_true');v=a.parse_args();print(json.dumps(compose(v.scene,v.output_dir,albedo=not v.no_albedo,artifact_overlay=v.artifact_overlay),indent=2))
