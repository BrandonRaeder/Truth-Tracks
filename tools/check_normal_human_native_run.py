"""Independent original check of saved normal-human native skeletal playback.

Native log markers contain an aggregate bone-head error, not all actual bone
coordinates. This checker verifies their full clock/order/coverage and binds
saved inputs, then independently recomputes the exported landmark/track values.
"""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

from check_human_clip import validate as validate_clip
from check_human_native_run import evaluate

ROOT=Path(__file__).resolve().parents[1]
MARKER=re.compile(r'TRUTHTRACKS_HUMAN_SKIN_SAMPLE frame=(\d+) sample=(\d+) time=(\S+) actual=(\S+) id=(\S+) max_bone_head_error_m=(\S+) passed=([01])')
READY=re.compile(r'TRUTHTRACKS_HUMAN_SKELETAL_READY id=(\S+) bones=(\d+) reference_error_m=(\S+)')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bound(folder,relative):
    if not isinstance(relative,str) or Path(relative).is_absolute():raise ValueError('Unsafe human proof path')
    path=(Path(folder)/relative).resolve()
    if not path.is_relative_to(Path(folder).resolve()) or not path.is_file():raise ValueError('Missing/unsafe human proof file: '+relative)
    return path


def check_samples(text,clip,export):
    frames=export['actual_frames'];samples=export['temporal_samples'];fps=export['frame_rate_hz'];exposure=export['exposure_s']
    actors=clip['actors'];ids=[a['id'] for a in actors]
    ready=list(READY.finditer(text));latest={m[1]:(int(m[2]),float(m[3])) for m in ready}
    if set(latest)!=set(ids) or any(n!=19 or not math.isfinite(e) or e<0 or e>.005 for n,e in latest.values()):
        raise ValueError('Native19-bone/reference-pose readiness mismatch')
    rows=list(MARKER.finditer(text))
    if len(rows)!=frames*samples*len(actors):raise ValueError('Native human skin sample coverage differs')
    maximum_clock=0.;maximum_bone_error=0.
    for index,m in enumerate(rows):
        actor=index%len(actors);sample=(index//len(actors))%samples;frame=index//(len(actors)*samples)
        if (int(m[1]),int(m[2]),m[5])!=(frame,sample,ids[actor]):raise ValueError('Native human skin sample order differs')
        time,actual,error=map(float,(m[3],m[4],m[6]))
        if not all(math.isfinite(x) for x in (time,actual,error)):raise ValueError('Nonfinite native human skin readback')
        expected=frame/fps+(sample+.5)*exposure/samples
        if expected>clip['duration_s']+1e-10:raise ValueError('Native skin sample exceeds prepared clip coverage')
        maximum_clock=max(maximum_clock,abs(time-expected),abs(actual-expected))
        if maximum_clock>5.1e-10:raise ValueError('Native human skin shutter clock differs')
        if m[7]!='1' or error<0 or error>=1e-4:raise ValueError('Native human skin component readback refused')
        maximum_bone_error=max(maximum_bone_error,error)
    return dict(native_skin_samples=len(rows),maximum_shutter_clock_rounding_error_s=maximum_clock,
                maximum_native_bone_head_error_m=maximum_bone_error,
                maximum_native_reference_error_m=max(x[1] for x in latest.values()),native_ready_actors=len(latest))


def check_tracks(folder,manifest,clip):
    actors=clip['actors'];count=len(actors);frames=manifest['actual_frames'];pelvis=clip['joint_names'].index('pelvis')
    poses=[json.loads(line) for line in (folder/'human_poses.jsonl').read_text().splitlines()]
    if len(poses)!=frames*count:raise ValueError('Normal human joint track coverage differs')
    maximum_joint=0.
    for index,row in enumerate(poses):
        frame=index//count;actor=index%count;time=frame/30.
        if row['frame']!=frame or row['target_id']!=actors[actor]['id'] or abs(row['time_s']-time)>1e-10:
            raise ValueError('Normal human joint track clock/order differs')
        expected=evaluate(clip,actor,time)
        if row['state']!=expected['state'] or len(row['joints_enu_m'])!=15:raise ValueError('Normal human joint state/layout differs')
        maximum_joint=max(maximum_joint,max(math.dist(a,b) for a,b in zip(row['joints_enu_m'],expected['joints'])))
    if maximum_joint>1e-10:raise ValueError('Normal human exported joints differ')
    with (folder/'tracks.csv').open(newline='') as f:tracks=[r for r in csv.DictReader(f) if r['class']=='human']
    if len(tracks)!=frames*count:raise ValueError('Normal human main track coverage differs')
    maximum_pelvis=0.;maximum_velocity=0.
    for index,row in enumerate(tracks):
        frame=index//count;actor=index%count;time=frame/30.
        if int(row['frame'])!=frame or row['target_id']!=actors[actor]['id'] or abs(float(row['time_s'])-time)>5.1e-10:
            raise ValueError('Normal human main track clock/order differs')
        p=evaluate(clip,actor,time)['joints'][pelvis]
        maximum_pelvis=max(maximum_pelvis,math.dist(p,[float(row[x]) for x in ('east_m','north_m','up_m')]))
        lo=max(0,time-.001);hi=min(clip['duration_s'],time+.001)
        a=evaluate(clip,actor,lo)['joints'][pelvis];b=evaluate(clip,actor,hi)['joints'][pelvis]
        velocity=[(q-p)/(hi-lo) for p,q in zip(a,b)]
        maximum_velocity=max(maximum_velocity,math.dist(velocity,[float(row[x]) for x in ('velocity_east_mps','velocity_north_mps','velocity_up_mps')]))
    if maximum_pelvis>9e-7 or maximum_velocity>9e-7:raise ValueError('Normal human pelvis/velocity track differs')
    return dict(joint_pose_rows=len(poses),main_track_rows=len(tracks),maximum_exported_joint_error_m=maximum_joint,
                maximum_pelvis_track_rounding_error_m=maximum_pelvis,maximum_velocity_track_rounding_error_mps=maximum_velocity)


def validate(folder,log,strict_current_assets=False):
    folder=Path(folder).resolve();log=Path(log).resolve()
    manifest=json.loads((folder/'manifest.json').read_bytes());human=manifest['human_motion']
    export=manifest['image_export']
    expected_frames=math.ceil(manifest['duration_s']*export['frame_rate_hz']-1e-8)
    if manifest.get('status')!='complete' or export.get('status')!='complete' or export.get('actual_frames')!=expected_frames:
        raise ValueError('Normal human RGB export is not complete')
    if human.get('skeletal_source_package_hashes_verified') is not True:
        raise ValueError('Native normal human source package hash verification missing')
    clip_file=bound(folder,human['clip_file']);clip=json.loads(clip_file.read_bytes())
    if sha(clip_file)!=human['clip_sha256']:raise ValueError('Normal human preserved clip hash differs')
    if sha(folder/'scene.json')!=clip['scene_sha256']:raise ValueError('Normal human preserved scene hash differs')
    if sha(folder/'human_geometry.json')!=clip['asset_sha256']:raise ValueError('Normal human fallback geometry hash differs')
    clip_check=validate_clip(clip,root=ROOT)
    proof_file=folder/'human_skeletal_import.json';proof=json.loads(proof_file.read_bytes())
    if sha(proof_file)!=human['skeletal_import_proof_sha256'] or proof.get('passed') is not True:raise ValueError('Normal human preserved import proof differs')
    embedded=human['skeletal_asset']
    for name,value in proof.items():
        if embedded.get(name)!=value:raise ValueError('Normal human manifest differs from preserved import proof: '+name)
    if proof['mesh_path']!=proof['mesh']['path']:raise ValueError('Normal human mesh identity differs')
    if len(proof['actual_bone_names'])!=19 or len(set(proof['actual_bone_names']))!=19:raise ValueError('Normal human proof bone count differs')
    roles={'Skin','Shirt','Trousers','Hair','Shoes'}
    if {x['imported_slot'] for x in proof['slots']}!=roles or len(proof['slots'])!=5:raise ValueError('Normal human material slots differ')
    materials={x['role']:x['path'] for x in proof['materials']}
    if set(materials)!=roles or any(x['material']!=materials[x['imported_slot']] for x in proof['slots']):raise ValueError('Normal human assigned material identities differ')
    current_drift=[]
    for record in [proof['mesh'],proof['skeleton'],*proof['materials']]:
        package=record['path'].split('.')[0]
        expected='Content/'+package.removeprefix('/Game/')+'.uasset'
        if not package.startswith('/Game/Humans/Shared/') or record['file']!=expected:raise ValueError('Unsafe or inconsistent normal human package declaration')
        try:actual=sha(bound(ROOT,record['file']))
        except ValueError:actual=None
        if actual!=record['sha256']:current_drift.append(dict(file=record['file'],role='package',expected=record['sha256'],actual=actual))
    for file,digest in proof['source_sha256'].items():
        try:actual=sha(bound(ROOT,file))
        except ValueError:actual=None
        if actual!=digest:current_drift.append(dict(file=file,role='source',expected=digest,actual=actual))
    if strict_current_assets and current_drift:raise ValueError('Normal human current package/source identities differ')
    log_text=log.read_text(encoding='utf-8',errors='replace')
    footer=f'TRUTHTRACKS_IMAGES_FINISHED success=1 frames={expected_frames} expected={expected_frames}'
    if footer not in log_text:raise ValueError('Successful native RGB completion marker missing')
    images=sorted((folder/'images/rgb').glob('*.png'))
    if len(images)!=expected_frames or any(not p.stat().st_size for p in images):raise ValueError('Normal human RGB files incomplete')
    sample_check=check_samples(log_text,clip,export)
    track_check=check_tracks(folder,manifest,clip)
    return dict(schema_version=1,passed=True,run=str(folder),native_log=str(log),native_log_sha256=sha(log),
        bindings={name:sha(folder/name) for name in ('manifest.json','human_motion.json','human_geometry.json','human_skeletal_import.json','human_poses.jsonl','tracks.csv')},
        scene_sha256=clip['scene_sha256'],prepared_clip_check=clip_check,current_asset_and_source_drift=current_drift,
        current_asset_identity_matches=not current_drift,native_skin_audit=sample_check,independent_export_audit=track_check,
        image_file_count=len(images),image_endpoint_sha256={p.name:sha(p) for p in [images[0],images[-1]]},
        scope='Preserved scene/clip/geometry/import proof, declared current package/source identities and complete ordered native bone-head aggregate markers. Joint and main tracks independently evaluated from120Hz input. Aggregate logs do not expose individual actual bone positions; no GPU skin weights/silhouette/shoe-ground/occlusion or natural-motion acceptance is claimed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--log',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--strict-current-assets',action='store_true');args=p.parse_args()
    result=validate(args.run,args.log,args.strict_current_assets)
    args.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
