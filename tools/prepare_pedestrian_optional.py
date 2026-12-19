"""Original MIT. Explicit optional runtime-footway transaction for GPS preparation.

Only retained mapped source is read. No eligible or supported geometry means no
mask/understory/forest-grass regeneration. A selected option with unavailable
contracts fails before publication, retaining the previous scene transaction.
"""
import argparse,copy,json,os,shutil,sys,uuid
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').is_file())
if str(ROOT/'tools') not in sys.path:sys.path.append(str(ROOT/'tools'))
import prepare_pedestrian_surfaces as geometry
from prepare_urban_canopy_optional import snapshot

VERSION=2


def publish(source,target,original):
    temporary=target.with_name(target.name+'.footways-'+uuid.uuid4().hex+'.tmp')
    try:
        with source.open('rb') as incoming,temporary.open('xb') as outgoing:shutil.copyfileobj(incoming,outgoing,1024**2)
        if geometry.sha(target)!=original['sha256']:raise ValueError('GPS scene changed during pedestrian preparation')
        if geometry.sha(temporary)!=geometry.sha(source):raise ValueError('Pedestrian publication copy differs')
        os.replace(temporary,target)
    finally:temporary.unlink(missing_ok=True)


def prepare(scene_file,*,terrain_mode='runtime',output_dir=None):
    if terrain_mode!='runtime':raise ValueError('Mapped footways currently require runtime terrain; native Landscape preparation is unsupported')
    scene_path=geometry.path(scene_file);original=geometry.receipt(scene_path);scene=json.loads(scene_path.read_bytes())
    folder=geometry.path(output_dir or ('data/preparation/pedestrian_surfaces/'+uuid.uuid4().hex))
    if folder.exists() or not folder.resolve().is_relative_to(ROOT):raise ValueError('Fresh project-local pedestrian transaction directory required')
    folder.mkdir(parents=True)
    if scene.get('pedestrian_surfaces'):
        spec=scene['pedestrian_surfaces']
        if spec.get('schema_version')!=1 or spec.get('model')!=geometry.MODEL or spec.get('terrain_mode')!='runtime':raise ValueError('Unsupported existing pedestrian preparation')
        geometry.receipt(spec['file'],spec['sha256'],48*1024**2)
        from pedestrian_ground_roles import read as read_appearance
        if read_appearance(scene) is None:
            from compose_pedestrian_ground_roles import compose as compose_appearance
            appearance=compose_appearance(scene_path,folder/'appearance',albedo=bool(scene.get('ground_albedo')))
            if not appearance.get('passed') or not appearance.get('applicable'):raise ValueError('Existing footway appearance upgrade failed')
            child=geometry.path(appearance['scene']['file']);geometry.receipt(child,appearance['scene']['sha256']);publish(child,scene_path,original)
            result=dict(passed=True,status='appearance_upgraded',ways=spec['ways'],mask_regeneration_performed=False,message='Existing mapped footways and physical clearance retained; original ground appearance restored.',appearance_composition=appearance,scene=geometry.receipt(scene_path))
        else:result=dict(passed=True,status='already_prepared',ways=spec['ways'],mask_regeneration_performed=False,message='Existing mapped footways and retained ground appearance verified.',scene=original)
    else:
        raw,source=geometry.retained_source(scene);t=geometry.render_terrain(scene)
        rows,held=geometry.selection(raw,scene['origin'],geometry.box(t['west_m'],t['south_m'],t['east_m'],t['north_m']))
        common=dict(schema_version=1,option_version=VERSION,requested=True,terrain_mode='runtime',source=source,producer=geometry.receipt(__file__),source_ways_selected=len(rows),held_source_counts=dict(held),input_scene_sha256=original['sha256'])
        proposal=None
        if rows:
            parent=folder/'source_scene.json';mode=snapshot(scene_path,parent)
            if geometry.receipt(parent)['sha256']!=original['sha256']:raise ValueError('Pedestrian retained parent changed')
            proposal=geometry.prepare(parent,folder/'proposal',regenerate_masks=True)
        if proposal and proposal['triangles']:
            # The exact same code/source-bound proposal is reused once. The
            # canonical producer owns all final physical-cover regeneration.
            from prepare_pedestrian_scene import prepare as prepare_final
            ready=prepare_final(parent,folder/'products',proposal_cache=folder/'proposal/preparation.json')
            if ready.get('passed') is not True or ready.get('native_ready') is not True:raise ValueError('Pedestrian producer did not return an admitted final scene')
            from compose_pedestrian_ground_roles import compose as compose_appearance
            physical_child=geometry.path(ready['scene']['file']);geometry.receipt(physical_child,ready['scene']['sha256'])
            appearance=compose_appearance(physical_child,folder/'appearance',albedo=bool(json.loads(physical_child.read_bytes()).get('ground_albedo')))
            if not appearance.get('passed') or not appearance.get('applicable'):raise ValueError('Footway original appearance composition failed')
            child=geometry.path(appearance['scene']['file']);geometry.receipt(child,appearance['scene']['sha256'])
            # Add no post-hoc top-level status to the admitted child: its exact
            # native additive-parent contract must remain intact.
            publish(child,scene_path,original)
            result=dict(passed=True,status='ready',ways=ready['ways'],triangles=ready['triangles'],mask_regeneration_performed=True,message=f"Prepared {ready['ways']} mapped footways for runtime terrain.",source_scene=geometry.receipt(parent),snapshot_mode=mode,producer_report=geometry.receipt(folder/'products/preparation.json'),appearance_composition=appearance,scene=geometry.receipt(scene_path))
        else:
            status='checked_no_supported_paths' if rows else 'checked_no_eligible_paths'
            receipt=dict(**common,status=status,ways=0,mask_regeneration_performed=False,message='Mapped footways checked; no supported concrete/asphalt paths in this area.')
            if proposal:receipt['geometry_report']=geometry.receipt(folder/'proposal/preparation.json')
            child=copy.deepcopy(scene);child['pedestrian_surface_preparation']=receipt
            accepted=folder/'accepted_scene.json';accepted.write_bytes(geometry.canonical(child)+b'\n')
            if {k:v for k,v in child.items() if k!='pedestrian_surface_preparation'}!=scene:raise ValueError('Empty footway check changed existing scene fields')
            publish(accepted,scene_path,original)
            result=dict(passed=True,status=status,ways=0,mask_regeneration_performed=False,message=receipt['message'],scene=geometry.receipt(scene_path))
    result.update(option_version=VERSION,terrain_mode='runtime',producer=geometry.receipt(__file__))
    (folder/'transaction.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene');p.add_argument('--terrain-mode',choices=['runtime'],required=True);p.add_argument('--output-dir');a=p.parse_args()
    print(json.dumps(prepare(a.scene,terrain_mode=a.terrain_mode,output_dir=a.output_dir),indent=2))
