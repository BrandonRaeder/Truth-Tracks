"""Original MIT. Explicit appearance-only transition, exact old mesh retained.

This is not physical regeneration. Historical producers/parents remain bound.
An existing V1 may be replaced only by the explicit --replace-v1 option and
its exact old profile is retained in the composition receipt.
"""
import argparse,copy,json,hashlib
from ground_appearance import ROOT,canonical,need,path,receipt
from prepare_ground_appearance import prepare
def compose(scene_file,folder,*,replace_v1=False,normalization=1,micro=.45,max_dimension=768,source_files=None,artifact_overlay=None):
    folder=path(folder);need(not folder.exists(),'Fresh appearance transition folder required');scene_ref=receipt(scene_file);scene=json.loads(path(scene_file).read_bytes())
    spec=scene.get('pedestrian_surfaces');payload=None;parent=scene;parent_ref=scene_ref;previous=None
    if spec:
        previous=receipt(spec['file'],spec['sha256'],48*1024**2);payload=json.loads(path(spec['file']).read_bytes());parent_ref=payload['parent_scene'];receipt(parent_ref['file'],parent_ref['sha256'],128*1024**2);parent=json.loads(path(parent_ref['file']).read_bytes())
        need({k:v for k,v in scene.items() if k!='pedestrian_surfaces'}==parent,'Existing exact additive parent differs')
    old=parent.get('ground_albedo');old_ref=None
    if old:
        need(replace_v1 and old.get('schema_version')==1,'An existing profile is immutable; only explicit V1-to-new-V2 transition is supported')
        old_ref=receipt(old['file'],old['sha256'],4*1024**2)
        from ground_albedo_replay import profile_check
        profile_check(json.loads(path(old['file']).read_bytes()),parent,check_files=True)
    folder.mkdir(parents=True);base=copy.deepcopy(parent);base.pop('ground_albedo',None);base_file=folder/'pre_appearance_parent.json';base_file.write_bytes(canonical(base))
    result=prepare(base_file,folder/'appearance_parent.json',terrain_mode=spec['terrain_mode'] if spec else 'runtime',normalization=normalization,micro=micro,max_dimension=max_dimension,source_files=source_files,pedestrian_payload=previous,known_role_albedo=old is not None)
    fresh_parent=json.loads(path(result['scene']['file']).read_bytes());need({k:v for k,v in fresh_parent.items() if k!='ground_albedo'}==base,'V2 preparation changed physical/classification/geometry/vegetation fields')
    transition=dict(schema_version=1,model='appearance_only_v1_to_v2_transition',previous_scene=scene_ref,previous_parent=parent_ref,previous_albedo=old_ref,new_profile=result['profile'],physical_fields_exact=True,source_geometry_exact=True,source_finalizer_historical=True)
    if payload:
        fresh=copy.deepcopy(payload);fresh['previous_final_payload']=previous;fresh['previous_final_producer']=fresh.get('final_producer');fresh['parent_scene']=result['scene'];fresh['final_producer']=receipt(__file__);fresh['appearance_v2_composition']=transition
        for k in ('meshes','materials','support','vegetation_regeneration'):
            need(fresh.get(k)==payload.get(k),'Appearance transition changed '+k)
        data=canonical(fresh);h=hashlib.sha256(data).hexdigest();logical='data/pedestrian_surfaces/'+h[:24]+'.json';target=(path(artifact_overlay) if artifact_overlay else ROOT)/logical;target.parent.mkdir(parents=True,exist_ok=True)
        need(not target.exists() or target.read_bytes()==data,'Immutable payload collision')
        if not target.exists():target.write_bytes(data)
        child=copy.deepcopy(fresh_parent);child['pedestrian_surfaces']={**spec,'file':logical,'sha256':h,'bytes':len(data)};result['payload']=dict(file=logical,sha256=h,bytes=len(data));result['staged_payload']=receipt(target)
    else:child=fresh_parent
    output=folder/'scene.json';output.write_bytes(canonical(child));result.update(scene=receipt(output),transition=transition,footway_refinalized=payload is not None,historical_inputs_mutated=False)
    (folder/'composition.json').write_bytes(canonical(result));return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--replace-v1',action='store_true');p.add_argument('--artifact-overlay');a=p.parse_args();print(json.dumps(compose(a.scene,a.output_dir,replace_v1=a.replace_v1,artifact_overlay=a.artifact_overlay),indent=2))
