"""Original MIT. New immutable V2 appearance parent; V1 is never overwritten.

Prepare after final physical/display masks and BEFORE canopy+footway sealing.
For an already bound footway scene use compose_ground_appearance_pedestrian.
"""
import argparse,copy,json,hashlib
from pathlib import Path
from ground_appearance import ROOT,MODEL,canonical,need,path,receipt,confidence,scan_prior
from ground_albedo import scan_contracts,source_references
from prepare_ground_albedo import scene_inputs,dependencies

SOURCES=('tools/ground_appearance.py','tools/prepare_ground_appearance.py','tools/ground_appearance_material.py')
SUPPORT_SOURCES=tuple('tools/'+n for n in ('ground_albedo.py','prepare_ground_albedo.py','ground_albedo_material.py','pedestrian_ground_roles.py','prepare_surface_mask.py','prepare_vegetation_evidence.py','people_context_obstacles.py','grade_roads.py','refine_terrain_surface.py','pedestrian_surface_exclusions.py'))
def prepare(scene_file,output,*,terrain_mode='runtime',normalization=1.,micro=.45,max_dimension=768,source_files=None,pedestrian_payload=None,known_role_albedo=False):
    need(terrain_mode in ('runtime','native'),'Explicit terrain mode required')
    need(0<=normalization<=1 and 0<=micro<=1,'Strengths outside[0,1]')
    need(type(known_role_albedo) is bool,'Explicit known-role appearance flag required')
    src=receipt(scene_file);scene=json.loads(path(scene_file).read_bytes())
    need('ground_albedo' not in scene,'V1/V2 are mutually exclusive; select an unchanged pre-albedo parent, never overwrite an admitted profile')
    need('pedestrian_surfaces' not in scene,'Use explicit appearance-only final-parent composer for a bound footway scene')
    out=path(output);need(not out.exists(),'Do not overwrite a scene');out.parent.mkdir(parents=True,exist_ok=True)
    image,report,extra=confidence(scene,max_dimension=max_dimension,pedestrian_payload=pedestrian_payload)
    from PIL import Image
    import io
    stream=io.BytesIO();Image.fromarray(image).save(stream,format='PNG');data=stream.getvalue();h=hashlib.sha256(data).hexdigest();mask=out.parent/'masks'/(h+'.png');mask.parent.mkdir(exist_ok=True)
    need(not mask.exists() or mask.read_bytes()==data,'Immutable mask collision')
    if not mask.exists():mask.write_bytes(data)
    prior=scan_prior();contracts=scan_contracts();roles=source_references(scene,contracts)
    known_deps=dependencies(scene);refs=known_deps+extra+[receipt(mask)]+list(prior['textures'].values())
    refs=list({r['file']:r for r in refs}.values());need(len(refs)<=96 and sum(r['bytes'] for r in refs)<=768*1024**2,'Appearance dependency budget exceeded')
    residual={**report,'mask':{**receipt(mask),'width':image.shape[1],'height':image.shape[0],'extent_m':report['extent_m'],'channels':{'r':'generated_appearance_confidence','g':'reserved_zero','b':'reserved_zero','a':'confidence_copy'}},
        'prior':prior,'normalization_strength':normalization,'micro_strength':micro,'method':'downward_only_half_log_v1','generated_label':'residual_builtup_appearance_prior','semantic_ground_truth_changed':False}
    profile=dict(schema_version=2,model=MODEL,terrain_mode=terrain_mode,source_scene=src,scene_inputs=scene_inputs(scene),dependencies=refs,roles=roles,known_role_albedo=known_role_albedo,residual_urban=residual,
        source_sha256=source_files or {n:receipt(n)['sha256'] for n in SOURCES},support_source_sha256={n:receipt(n)['sha256'] for n in SUPPORT_SOURCES},known_role_dependencies=known_deps,known_role_sources={n:receipt(n)['sha256'] for n in ('tools/ground_albedo.py','tools/ground_albedo_material.py','tools/prepare_ground_albedo.py')},
        scope='Generated appearance only. Existing grass/soil V1 math retained in new parents, no physical or semantic mask edits. Unknown stays unknown. Fixed source cohort, no camera/time dependency; no measured albedo or microgeometry claim.')
    data=canonical(profile);h=hashlib.sha256(data).hexdigest();f=out.parent/'profiles'/(h+'.json');f.parent.mkdir(exist_ok=True)
    need(not f.exists() or f.read_bytes()==data,'Immutable profile collision')
    if not f.exists():f.write_bytes(data)
    child=copy.deepcopy(scene);child['ground_albedo']=dict(schema_version=2,model=MODEL,terrain_mode=terrain_mode,**receipt(f));out.write_bytes(canonical(child))
    return dict(passed=True,native_ready=False,scene=receipt(out),profile=receipt(f),mask=receipt(mask),terrain_mode=terrain_mode,residual_enabled=report['enabled'],eligible_pixels=report['eligible_pixels'],eligible_area_m2=report['eligible_area_m2'],confidence_tier=report['confidence_tier'],known_roles={k:v['enabled'] and known_role_albedo for k,v in roles.items()},physical_inputs_equal={k:v for k,v in child.items() if k!='ground_albedo'}==scene,
        scope='CPU preparation only. New author/audit/native binding and actual image acceptance remain pending; native_ready false is deliberate until root gates.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',required=True);p.add_argument('--output',required=True);p.add_argument('--terrain-mode',choices=['runtime','native'],required=True);p.add_argument('--normalization',type=float,default=1);p.add_argument('--micro',type=float,default=.45);p.add_argument('--max-dimension',type=int,default=768);p.add_argument('--known-role-albedo',action='store_true');p.add_argument('--report');a=p.parse_args();r=prepare(a.scene,a.output,terrain_mode=a.terrain_mode,normalization=a.normalization,micro=a.micro,max_dimension=a.max_dimension,known_role_albedo=a.known_role_albedo)
    if a.report:path(a.report).write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(r,indent=2))
