"""Original MIT. Independent saved profile/package/scalar binding checks.

No pixel-radiometry or performance acceptance is inferred from these readbacks.
"""
import argparse,hashlib,json,math,re,struct
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').exists())
PREFIX='/Game/Materials/GroundAlbedoV1/'
NAMES={k:'M_'+n+'AlbedoV1' for k,n in {'core':'GroundSurface','wet':'WetGround','context':'ContextSurface','core_urban':'GroundSurfaceUrban','wet_urban':'WetGroundUrban','context_urban':'ContextSurfaceUrban'}.items()}
PATHS={k:PREFIX+n+'.'+n for k,n in NAMES.items()}
NATIVE_FILES={'Source/TruthTracks/'+n for n in ('TruthGroundAlbedo.h','TruthGroundAlbedo.cpp','TruthGroundAlbedoIntegration.cpp','TruthTerrain.cpp','TruthSurroundings.cpp','TruthUrbanPaving.cpp','TruthSimulation.h','TruthSimulation.cpp')}
def need(ok,message):
    if not ok:raise ValueError(message)
def f32(v):return struct.unpack('<f',struct.pack('<f',v))[0]
def bound(root,file,sha,limit=256*1024**2):
    need(isinstance(file,str) and file and not Path(file).is_absolute() and '\\' not in file and ':' not in file and '..' not in Path(file).parts,'Unsafe artifact path')
    base=Path(root).resolve();p=(base/file).resolve();need(p.is_relative_to(base) and p.is_file() and 0<p.stat().st_size<=limit,'Missing/oversized artifact '+file)
    b=p.read_bytes();need(re.fullmatch('[0-9a-f]{64}',str(sha)) and hashlib.sha256(b).hexdigest()==sha,'Artifact SHA mismatch '+file);return b
def inputs(scene):
    result={k:scene[k] for k in ('origin','ground_materials')};result['buildings']=[{k:b[k] for k in ('id','footprint','footprint_holes') if k in b} for b in scene['buildings']];t=scene['terrain'];result['terrain']={k:t[k] for k in ('imagery_file','imagery_source','imagery_extent_m','west_m','east_m','south_m','north_m') if k in t}
    if 'surroundings' in scene:result['surroundings']={k:scene['surroundings'][k] for k in ('features','meshes','imagery_file','imagery_sha256','imagery_extent_m') if k in scene['surroundings']}
    return result
def profile_check(profile,scene,*,root=ROOT,check_files=True,author=None):
    need(profile.get('schema_version')==1 and profile.get('model')=='scan_anchored_macro_albedo_v1' and profile.get('terrain_mode')=='runtime','Unsupported albedo profile')
    need(profile['scene_inputs']==inputs(scene),'Profile is bound to different imagery/classes/buildings/context')
    deps=profile['dependencies'];need(isinstance(deps,list) and 0<len(deps)<=32 and len({r['file'] for r in deps})==len(deps),'Invalid dependency map')
    total=0
    for r in deps:
        need(type(r['bytes']) is int and 0<r['bytes']<=256*1024**2,'Invalid dependency size');total+=r['bytes']
        if check_files:need(len(bound(root,r['file'],r['sha256']))==r['bytes'],'Dependency size differs')
    need(total<=512*1024**2,'Dependency aggregate exceeds bound');lookup={r['file']:r['sha256'] for r in deps}
    required=[];t=scene['terrain'];g=scene['ground_materials'];required.extend([(t['imagery_file'],t['imagery_source']['sha256']),(g['mask_file'],g['mask_sha256'])])
    for k,f in [('natural_surfaces','mask_file'),('forest_floor','file')]:
        if k in g:required.append((g[k][f],g[k]['sha256']))
    s=scene.get('surroundings')
    if s:
        required.append((s['imagery_file'],s['imagery_sha256']));f=s.get('features')
        if f:
            required.extend([(f['file'],f['sha256']),(s['meshes']['land']['file'],s['meshes']['land']['sha256'])])
            if 'collar_imagery_file' in f:required.append((f['collar_imagery_file'],f['collar_imagery_sha256']))
            required.extend((m['file'],m['sha256']) for m in f.get('ground_materials',{}).get('masks',{}).values())
    need(all(lookup.get(f)==h for f,h in required),'Required scene source omitted from dependency map')
    roles=profile['roles'];need(set(roles)=={'grass','soil'},'Role set expanded')
    for role,r in roles.items():
        need(type(r['enabled']) is bool and type(r['cohort_samples']) is int and 0<=r['cohort_samples']<=65536,'Invalid role/cohort')
        count=r['cohort_samples'];clip=r['source_clipped_channel_fraction'];ref=r['reference_luminance']
        need(isinstance(clip,(int,float)) and math.isfinite(clip) and 0<=clip<=1 and r['enabled']==(count>=64 and clip<=.2),'Hold policy changed')
        need(isinstance(ref,(int,float)) and math.isfinite(ref) and 1e-6<=ref<=1,'Invalid reference luminance')
        need(lookup.get(r['scan_file'])==r['scan_sha256'],'Role scan omitted')
        need(r['enabled'] or ref==r['anchor_luminance'],'Held role reference differs from original default')
        if author:
            c=author['scan_contracts'][role];need(all(r.get(k)==v for k,v in c.items()),'Profile uses different authored scan constants')
    need(set(profile['source_sha256'])=={'tools/'+n for n in ('ground_albedo.py','ground_albedo_material.py','prepare_ground_albedo.py')},'Producer source map differs')
    if check_files:
        for f,h in profile['source_sha256'].items():bound(root,f,h,4*1024**2)
    return dict(passed=True,dependencies=len(deps),dependency_bytes=total,enabled_roles=[r for r in roles if roles[r]['enabled']],held_roles=[r for r in roles if not roles[r]['enabled']])

def validate(folder,*,root=ROOT,strict_current_assets=True):
    folder=Path(folder);scene=json.loads((folder/'scene.json').read_bytes());manifest=json.loads((folder/'manifest.json').read_bytes());spec=scene.get('ground_albedo');proof=manifest.get('ground_albedo_runtime')
    need((spec is None)==(proof is None),'Declared albedo layer lacks native proof')
    if spec is None:return dict(passed=True,applicable=False)
    need(proof.get('version')=='truthtracks_ground_albedo_runtime_v1' and proof.get('terrain_mode')=='runtime' and spec['terrain_mode']=='runtime','Wrong actual albedo/terrain mode')
    need(proof['profile_sha256']==spec['sha256'],'Saved/native profile differs from scene')
    profile=json.loads(bound(folder,proof['profile_file'],proof['profile_sha256'],4*1024**2));author=json.loads(bound(folder,proof['material_proof_file'],proof['material_proof_sha256'],4*1024**2))
    need(author.get('version')=='truthtracks_ground_albedo_materials_v1' and author.get('passed') is True and set(author['materials'])==set(PATHS),'Invalid new material proof')
    need(set(proof['native_source_sha256'])==NATIVE_FILES,'Native integration source receipts incomplete')
    check=profile_check(profile,scene,root=root,check_files=strict_current_assets,author=author)
    if strict_current_assets:
        for f,h in {**author['source_sha256'],**proof['native_source_sha256']}.items():bound(root,f,h,8*1024**2)
    expected={'core_runtime'}
    if scene.get('surroundings',{}).get('features',{}).get('ground_materials'):expected|={'context_runtime','context_seabed_runtime'}
    rows=proof['bindings'];need(isinstance(rows,list) and {r['consumer'] for r in rows}==expected and len(rows)==len(expected),'Incomplete/duplicate actual consumer bindings')
    for row in rows:
        m=row['material'];kind=m['kind'];need(kind in PATHS and m['path']==PATHS[kind] and m==author['materials'][kind] and row['passed'] is True and row['actual_material_instance'],'Actual material parent/package differs')
        need(kind.startswith('context')==row['consumer'].startswith('context'),'Wrong material consumer family')
        need(m.get('graph_readback') is True and m.get('normal_roughness_and_classification_unchanged') is True and m.get('albedo_custom_nodes')==2,'Graph contract missing')
        want={'GroundAlbedoVersion':1.}
        for r,title in [('grass','Grass'),('soil','Soil')]:want['Ground'+title+'AlbedoSourceLuma']=f32(profile['roles'][r]['reference_luminance']);want['Ground'+title+'AlbedoEnabled']=float(profile['roles'][r]['enabled'])
        need(row['actual_scalars']==want,'Actual scalar value differs from exact float32 profile')
        if strict_current_assets:bound(root,m['file'],m['sha256'],32*1024**2)
    return dict(passed=True,applicable=True,bindings=len(rows),**{k:v for k,v in check.items() if k!='passed'},scope='Preserved profile/graph/package and actual static scalar bindings. GPU appearance, reflectance calibration and frame cost require separate review.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');p.add_argument('--report');p.add_argument('--historical',action='store_true');a=p.parse_args();r=validate(a.run,strict_current_assets=not a.historical);text=json.dumps(r,indent=2)+'\n'
    if a.report:Path(a.report).write_text(text,encoding='utf-8')
    print(text)
