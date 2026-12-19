"""Original MIT. Strict V2 profile/static saved binding proof, no art claims."""
import json,math,re,io,struct
from pathlib import Path
import numpy as np
from PIL import Image
from ground_appearance import ROOT,MODEL,need
from ground_albedo_replay import bound,inputs,f32,profile_check as known_check
from ground_appearance_graph import PATHS
OBJECT_PATHS={k:p+'.'+p.rsplit('/',1)[1] for k,p in PATHS.items()}
def profile_check(p,scene,*,root=ROOT,check_files=True,author=None):
    need(p.get('schema_version')==2 and p.get('model')==MODEL and p.get('terrain_mode') in ('runtime','native'),'Unsupported V2 profile')
    need(type(p.get('known_role_albedo')) is bool,'Missing explicit known-role appearance application flag')
    need(p['scene_inputs']==inputs(scene),'V2 imagery/masks/context/buildings differ')
    if check_files:
        source=json.loads(bound(root,p['source_scene']['file'],p['source_scene']['sha256'],128*1024**2))
        need({k:v for k,v in scene.items() if k not in ('ground_albedo','pedestrian_surfaces')}==source,'V2 physical/source scene changed')
    known=dict(schema_version=1,model='scan_anchored_macro_albedo_v1',terrain_mode='runtime',scene_inputs=p['scene_inputs'],roles=p['roles'],dependencies=p['known_role_dependencies'],source_sha256=p['known_role_sources'])
    result=known_check(known,scene,root=root,check_files=check_files,author=author)
    deps=p['dependencies'];need(isinstance(deps,list) and 0<len(deps)<=96 and len({r['file'] for r in deps})==len(deps),'V2 dependency count/uniqueness')
    total=0;lookup={}
    for r in deps:
        need(type(r['bytes']) is int and 0<r['bytes']<=256*1024**2,'V2 dependency bytes');total+=r['bytes'];lookup[r['file']]=r['sha256']
        if check_files:need(len(bound(root,r['file'],r['sha256']))==r['bytes'],'V2 dependency byte mismatch')
    need(total<=768*1024**2 and all(lookup.get(r['file'])==r['sha256'] for r in p['known_role_dependencies']),'V2 dependency aggregate/known inputs')
    r=p['residual_urban'];m=r['mask'];w,h=m['width'],m['height']
    need(type(w) is int and type(h) is int and 2<=w<=1024 and 2<=h<=1024 and m['extent_m']==scene['ground_materials']['extent_m'],'V2 confidence grid')
    need(m['channels']==dict(r='generated_appearance_confidence',g='reserved_zero',b='reserved_zero',a='confidence_copy'),'V2 appearance channels became semantic')
    need(lookup.get(m['file'])==m['sha256'],'V2 confidence omitted from dependencies')
    for k in ('normalization_strength','micro_strength'):need(isinstance(r[k],(int,float)) and math.isfinite(r[k]) and 0<=r[k]<=1,'V2 strength out of range')
    need(r['method']=='downward_only_half_log_v1' and r['semantic_ground_truth_changed'] is False and r['generated_label']=='residual_builtup_appearance_prior','V2 prior scope changed')
    need(r['enabled']==(r['cohort_samples']>=64) and 1e-6<=r['reference_luminance']<=1,'V2 enable/cohort/reference')
    need(set(p['source_sha256'])=={'tools/'+n for n in ('ground_appearance.py','prepare_ground_appearance.py','ground_appearance_material.py')},'V2 source map')
    if check_files:
        for f,sha in p['source_sha256'].items():bound(root,f,sha,4*1024**2)
        from prepare_ground_appearance import SUPPORT_SOURCES
        need(set(p['support_source_sha256'])==set(SUPPORT_SOURCES),'V2 support source map differs')
        for f,sha in p['support_source_sha256'].items():bound(root,f,sha,4*1024**2)
        mask=np.asarray(Image.open(io.BytesIO(bound(root,m['file'],m['sha256'],8*1024**2))).convert('RGBA'))
        need(mask.shape==(h,w,4) and not mask[:,:,1:3].any() and np.array_equal(mask[:,:,0],mask[:,:,3]),'V2 confidence channel accounting')
        need(not mask[0].any() and not mask[-1].any() and not mask[:,0].any() and not mask[:,-1].any(),'V2 confidence border')
        need(int(np.count_nonzero(mask[:,:,0]))==r['eligible_pixels'],'V2 eligible count differs')
    if author:need(author['prior']==r['prior'],'V2 prior differs from authored constants')
    return dict(passed=True,dependencies=len(deps),dependency_bytes=total,enabled=r['enabled'],eligible_pixels=r['eligible_pixels'],known_role_check=result)
def scalars(p):
    r=p['residual_urban'];v={'GroundAlbedoVersion':1.,'GroundAppearanceVersion':2.,'GroundAppearanceReference':f32(r['reference_luminance']),'GroundAppearanceNormalization':f32(r['normalization_strength']) if r['enabled'] else 0.,'GroundAppearanceMicro':f32(r['micro_strength']) if r['enabled'] else 0.}
    for role,title in [('grass','Grass'),('soil','Soil')]:v['Ground'+title+'AlbedoSourceLuma']=f32(p['roles'][role]['reference_luminance']);v['Ground'+title+'AlbedoEnabled']=float(p['roles'][role]['enabled'] and p['known_role_albedo'])
    return v
def validate(folder,*,root=ROOT,strict_current_assets=True):
    folder=Path(folder);scene=json.loads((folder/'scene.json').read_bytes());manifest=json.loads((folder/'manifest.json').read_bytes());spec=scene.get('ground_albedo');proof=manifest.get('ground_appearance_runtime')
    if not spec or spec.get('schema_version')!=2:
        need(proof is None,'Unexpected V2 proof');return dict(passed=True,applicable=False)
    need(proof and proof.get('version')=='truthtracks_ground_appearance_runtime_v2' and proof['terrain_mode']==spec['terrain_mode'],'V2 declared without correct actual mode/proof')
    need(proof['profile_sha256']==spec['sha256'],'V2 saved profile differs')
    p=json.loads(bound(folder,proof['profile_file'],proof['profile_sha256'],4*1024**2));author=json.loads(bound(folder,proof['material_proof_file'],proof['material_proof_sha256'],4*1024**2))
    need(author.get('passed') is True and author.get('version')=='truthtracks_ground_appearance_materials_v2' and set(author['materials'])==set(PATHS),'V2 author proof')
    check=profile_check(p,scene,root=root,check_files=strict_current_assets,author=author)
    mask=p['residual_urban']['mask'];bound(folder,proof['confidence_file'],mask['sha256'],8*1024**2)
    need(proof['source_scene_sha256']==p['source_scene']['sha256'],'V2 source scene receipt differs')
    original=json.loads(bound(folder,proof['source_scene_file'],proof['source_scene_sha256'],128*1024**2))
    need({k:v for k,v in scene.items() if k not in ('ground_albedo','pedestrian_surfaces')}==original,'V2 saved physical/source scene changed')
    rows=proof['bindings'];seen=set();native=[]
    for row in rows:
        role=row['consumer'];need(role not in seen,'Duplicate V2 binding');seen.add(role)
        m=row['material'];k=m['kind'];need(k in PATHS and m==author['materials'][k] and m['path']==OBJECT_PATHS[k] and row.get('passed') is True and row.get('texture_identity_matches') is True,'V2 actual parent/texture proof')
        need(row['actual_scalars']==scalars(p) and row['actual_width']==mask['width'] and row['actual_height']==mask['height'],'V2 actual scalar/grid mismatch')
        e=mask['extent_m'];want=list(map(f32,[e['west_m']*100,-e['north_m']*100,0,0]));size=list(map(f32,[(e['east_m']-e['west_m'])*100,(e['north_m']-e['south_m'])*100,1,1]));need(row['actual_origin_cm']==want and row['actual_size_cm']==size,'V2 actual UV extent')
        if role.startswith('core_native_'):native.append(role);need(row.get('current_native_mid_identity') is True,'V2 stale native MID')
        if strict_current_assets:bound(root,m['file'],m['sha256'],32*1024**2)
    context=bool(scene.get('surroundings',{}).get('features',{}).get('ground_materials'));expected_context={'context_runtime','context_seabed_runtime'} if context else set()
    if p['terrain_mode']=='runtime':need(seen=={'core_runtime'}|expected_context,'V2 runtime consumer set')
    else:need(native and seen==set(native)|expected_context and proof.get('native_material_bindings_complete') is True and proof.get('native_material_binding_count')==len(native),'V2 native MID coverage')
    if strict_current_assets:
        for f,h in {**author['source_sha256'],**proof['native_source_sha256']}.items():bound(root,f,h,8*1024**2)
    return dict(passed=True,applicable=True,bindings=len(rows),profile=check,scope='Static saved profile/confidence/package/scalar/actual MID identity only; no calibrated albedo, material truth, GPU cost or photorealism acceptance.')
