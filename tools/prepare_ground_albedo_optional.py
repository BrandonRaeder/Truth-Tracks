"""Original MIT. Opt-in transactional natural-ground appearance for GPS scenes.

Run last, after ground, paving, canopy and optional footway regeneration. Never
append a profile to an already bound footway scene; derive a truthful NEW final
parent/payload through the explicit composer. Existing published scene survives
source/package/profile failures. No classification or terrain-mode substitution.
"""
import argparse,json,os,shutil,sys,uuid
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').is_file())
if str(ROOT/'tools') not in sys.path:sys.path.append(str(ROOT/'tools'))
from prepare_ground_albedo import path,receipt,need,prepare as prepare_profile
from compose_ground_albedo_pedestrian import compose
from ground_albedo_replay import PATHS,bound,profile_check

VERSION=1
AUTHOR='data/assets/surfaces/ground_albedo_materials_v1.json'

def requested_cache_ready(scene,requested=True):
    if not requested:return True
    s=scene.get('ground_albedo') if isinstance(scene,dict) else None
    return isinstance(s,dict) and s.get('schema_version')==1 and s.get('model')=='scan_anchored_macro_albedo_v1' and s.get('terrain_mode')=='runtime' and isinstance(s.get('file'),str) and bool(s['file']) and isinstance(s.get('sha256'),str) and len(s['sha256'])==64 and all(c in '0123456789abcdef' for c in s['sha256'])

def material_inputs():
    author=json.loads(path(AUTHOR).read_bytes());need(author.get('version')=='truthtracks_ground_albedo_materials_v1' and author.get('passed') is True and set(author['materials'])==set(PATHS),'Natural ground material preparation is unavailable')
    for name,h in author['source_sha256'].items():bound(ROOT,name,h,8*1024**2)
    for kind,row in author['materials'].items():
        need(row['path']==PATHS[kind] and row.get('graph_readback') is True,'Natural ground material identity differs');bound(ROOT,row['file'],row['sha256'],32*1024**2)
    return author

def publish(source,target,original):
    temporary=target.with_name(target.name+'.ground-albedo-'+uuid.uuid4().hex+'.tmp')
    try:
        with source.open('rb') as incoming,temporary.open('xb') as outgoing:shutil.copyfileobj(incoming,outgoing,1024**2)
        need(receipt(target)['sha256']==original['sha256'],'GPS scene changed during natural ground preparation')
        need(receipt(temporary)['sha256']==receipt(source)['sha256'],'Natural ground publication copy differs')
        os.replace(temporary,target)
    finally:temporary.unlink(missing_ok=True)

def prepare(scene_file,*,terrain_mode='runtime',output_dir=None,artifact_overlay=None):
    need(terrain_mode=='runtime','Natural ground shading currently requires runtime terrain; native Landscape is unsupported')
    target=path(scene_file);original=receipt(target);scene=json.loads(target.read_bytes());author=material_inputs()
    folder=path(output_dir or ('data/preparation/ground_albedo/'+uuid.uuid4().hex));need(not folder.exists(),'Fresh natural ground transaction directory required');folder.mkdir(parents=True)
    source=folder/'source_scene.json'
    with target.open('rb') as incoming,source.open('xb') as outgoing:shutil.copyfileobj(incoming,outgoing,1024**2)
    need(receipt(source)['sha256']==original['sha256'],'Natural ground retained source differs')
    if 'ground_albedo' in scene:
        spec=scene['ground_albedo'];need(requested_cache_ready(scene),'Existing natural ground profile declaration is invalid')
        profile=json.loads(bound(ROOT,spec['file'],spec['sha256'],4*1024**2));profile_check(profile,scene,root=ROOT,check_files=True,author=author)
        result=dict(passed=True,status='already_prepared',scene=original,source_scene=receipt(source),profile=receipt(spec['file']),footway_refinalized=False)
    else:
        if scene.get('pedestrian_surfaces'):
            product=compose(source,folder/'composed',artifact_overlay=artifact_overlay);child=path(product['scene']['file']);refinalized=True
            need(product['physical_classification_and_cover_inputs_equal'] and product['path_geometry_equal'],'Natural ground footway composition changed geometry or cover')
        else:
            product=prepare_profile(source,folder/'products/scene.json');child=path(product['scene']['file']);refinalized=False
        accepted=json.loads(child.read_bytes());spec=accepted['ground_albedo'];profile=json.loads(bound(ROOT,spec['file'],spec['sha256'],4*1024**2));audit=profile_check(profile,accepted,root=ROOT,check_files=True,author=author)
        need(requested_cache_ready(accepted),'New natural ground result lacks its cache declaration')
        if refinalized:
            payload_ref=accepted['pedestrian_surfaces'];payload_root=path(artifact_overlay) if artifact_overlay else ROOT
            payload=json.loads(bound(payload_root,payload_ref['file'],payload_ref['sha256'],48*1024**2));parent=json.loads(bound(ROOT,payload['parent_scene']['file'],payload['parent_scene']['sha256'],128*1024**2))
            need({k:v for k,v in accepted.items() if k!='pedestrian_surfaces'}==parent,'New exact pedestrian parent is invalid')
            need({k:v for k,v in accepted.items() if k not in ('ground_albedo','pedestrian_surfaces')}=={k:v for k,v in scene.items() if k!='pedestrian_surfaces'},'Natural ground composition changed scene inputs')
        else:need({k:v for k,v in accepted.items() if k!='ground_albedo'}==scene,'Natural ground preparation changed scene inputs')
        publish(child,target,original)
        result=dict(passed=True,status='ready',scene=receipt(target),source_scene=receipt(source),profile=receipt(spec['file']),footway_refinalized=refinalized,producer_result=product,profile_check=audit)
    enabled=[role for role,r in profile['roles'].items() if r['enabled']]
    result.update(option_version=VERSION,terrain_mode='runtime',enabled_roles=enabled,held_roles=[r for r in profile['roles'] if r not in enabled],producer=receipt(__file__),message='Natural ground shading prepared.' if enabled else 'Natural ground shading checked; source imagery retained.')
    # Keep option status external: no post-hoc mutation of an admitted parent.
    (folder/'transaction.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene');p.add_argument('--terrain-mode',choices=['runtime'],required=True);p.add_argument('--output-dir');a=p.parse_args();print(json.dumps(prepare(a.scene,terrain_mode=a.terrain_mode,output_dir=a.output_dir),indent=2))
