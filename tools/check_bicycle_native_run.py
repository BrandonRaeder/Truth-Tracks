"""Original MIT independent bicycle clip/native-readback checks.

No generator or native evaluator is imported. Existing independent asphalt
reconstruction/file readers are reused; kinematics and IK are recomputed here.
Actual GPU skinned contact and image/art acceptance remain outside this check.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'TruthTracks.uproject').is_file())
sys.path.insert(0,str(ROOT/'tools'))
from check_rider_native_run import Asphalt, need, safe, bound, sha, rows, lines, vector, rotation, NATIVE_SOURCES

ROLES=('Frame','FrontWheel','RearWheel','Crank','LeftPedal','RightPedal')
JOINTS=['ankle_left','ankle_right','elbow_left','elbow_right','hand_left','hand_right','head','hip_left','hip_right','knee_left','knee_right','neck','pelvis','shoulder_left','shoulder_right']


def knee(root,target,a,b,pole):
    root,target,pole=map(lambda x:np.asarray(x,float),(root,target,pole));delta=target-root;span=np.linalg.norm(delta)
    need(abs(a-b)+1e-8<=span<=a+b+1e-8,'Unreachable bicycle contact')
    direction=delta/span; perpendicular=pole-direction*(pole@direction)
    if np.linalg.norm(perpendicular)<1e-8:
        axis=np.eye(3)[np.argmin(abs(direction))];perpendicular=axis-direction*(axis@direction)
    perpendicular/=np.linalg.norm(perpendicular);projection=(a*a-b*b+span*span)/(2*span)
    return root+direction*projection+perpendicular*math.sqrt(max(0.,a*a-projection*projection))


def reference(profile,distance,stature):
    need(math.isfinite(distance) and 1.8<=stature<=2.,'Invalid bicycle distance/stature')
    pivots={k:vector(v)for k,v in profile['pivots_flu_m'].items()};need(set(pivots)==set(ROLES),'Wrong bicycle part set')
    radii=profile['wheel_radii_m'];angle=distance/radii['RearWheel']/profile['wheel_turns_per_crank_turn']
    crank_rotation=Rotation.from_rotvec([0.,angle,0.]);part_poses={k:(v,Rotation.identity())for k,v in pivots.items()}
    for k in ('FrontWheel','RearWheel'):part_poses[k]=(pivots[k],Rotation.from_rotvec([0.,distance/radii[k],0.]))
    part_poses['Crank']=(pivots['Crank'],crank_rotation)
    for k in ('LeftPedal','RightPedal'):part_poses[k]=(pivots['Crank']+crank_rotation.apply(pivots[k]-pivots['Crank']),Rotation.identity())
    scale=stature/1.75;anchors=profile['anchors'];lean=math.radians(profile['torso_lean_deg']);torso=np.array([math.sin(lean),0,math.cos(lean)])
    pelvis=vector(anchors['seat'])+[0,0,.1*scale];joints=dict(pelvis=pelvis,neck=pelvis+torso*.49*scale,head=pelvis+torso*.625*scale);feet=[];normals=[]
    for side,sign,part in [('left',1,'LeftPedal'),('right',-1,'RightPedal')]:
        contact=profile['pedal_contacts'][side];up=vector(contact['up_flu']);need(abs(up@up-1)<1e-5 and up[2]>.8,'Invalid measured pedal normal');up/=np.linalg.norm(up)
        sole=part_poses[part][0]+vector(contact['offset_flu_m']);hip=pelvis+[0,sign*.09*scale,0];ankle=sole+up*.08*scale
        shoulder=pelvis+torso*.435*scale+[0,sign*.19*scale,0];hand=vector(anchors[side+'_grip'])
        for name,value in [('hip',hip),('ankle',ankle),('knee',knee(hip,ankle,.46*scale,.46*scale,[1,0,0])),('shoulder',shoulder),('hand',hand),('elbow',knee(shoulder,hand,.3*scale,.28*scale,[0,sign,-.2]))]:joints[name+'_'+side]=value
        feet.append(sole);normals.append(up)
    return np.array([joints[k]for k in JOINTS]),np.array(feet),part_poses,np.array(normals)


def source_at(clip,time):
    need(-1e-10<=time<=clip['duration_s']+1e-10,'Bicycle source clock outside coverage')
    value=min(max(time,0.),clip['duration_s'])*clip['sample_hz'];i=min(math.floor(value),len(clip['frames'])-2);u=value-i
    a,b=[clip['frames'][n]['actors'][0]['vehicle_root']for n in (i,i+1)]
    point=(1-u)*vector(a['position_enu_m'])+u*vector(b['position_enu_m'])
    orient=Slerp([0.,1.],Rotation.from_quat([rotation(a['quaternion_xyzw']).as_quat(),rotation(b['quaternion_xyzw']).as_quat()]))([u])[0]
    distance=(1-u)*a['distance_m']+u*b['distance_m'];return point,orient,distance


def validate_clip(clip,profile,scene,model):
    need(clip['format']=='truthtracks_human_clip_v1'and clip['attachment_version']==1 and len(clip['actors'])==1,'One explicit bicycle attachment required')
    actor=clip['actors'][0];attachment=actor['attachment'];need(attachment['motion']=='bicycle_pedaling_v1'and attachment['kind']=='bicycle_articulated_visual','Wrong bicycle attachment mode')
    hz=clip['sample_hz'];need(hz in (60,120) and len(clip['frames'])==round(clip['duration_s']*hz)+1,'Incomplete bicycle source coverage')
    need(clip['joint_names']==JOINTS,'Wrong joint identity/order');road=Asphalt(scene['road_surfaces']['asphalt']);prior=None;maximum=0.
    for i,frame in enumerate(clip['frames']):
        need(abs(frame['time_s']-i/hz)<1e-12 and len(frame['actors'])==1,'Bicycle source order/time changed')
        pose=frame['actors'][0];root=pose['vehicle_root'];p=vector(root['position_enu_m']);q=rotation(root['quaternion_xyzw']);d=root['distance_m']
        if prior is None:need(abs(d)<1e-9,'Bicycle distance must start at zero')
        else:
            step=np.linalg.norm(p-prior[0]);need(abs(abs(d-prior[1])-step)<1e-5 and step*hz<=attachment['max_speed_mps']+1e-5,'Bicycle distance/root speed is inconsistent')
        prior=(p,d);expected,feet,_,_=reference(profile,d,actor['stature_m']);error=float(np.linalg.norm(vector(pose['joints'],(15,3))-expected,axis=1).max());maximum=max(maximum,error)
        need(error<1e-6 and pose['state']=='bicycle_pedaling','Bicycle landmark state/contact IK changed')
        for j,f in enumerate(pose['feet']):need(f['stance']is True and np.linalg.norm(vector(f['sole_enu_m'])-feet[j])<1e-6,'Wrong moving pedal contact')
        supported,sq=road.support(p,q,model['dimensions_m'],profile['wheelbase_m'])
        need(abs(p[2]-supported[2])<.03 and (sq.inv()*q).magnitude()<math.radians(1.),'Bicycle requested root leaves actual road support')
    return dict(passed=True,source_frames=len(clip['frames']),maximum_local_pose_error_m=maximum)


def validate(folder,root=ROOT,strict_current_sources=True):
    folder=Path(folder).resolve();root=Path(root).resolve();manifest=json.loads((folder/'manifest.json').read_bytes())
    need(manifest['status']=='complete'and manifest['image_export']['status']=='complete','Incomplete native bicycle run')
    human=manifest['human_motion'];clip=json.loads(bound(folder,human['clip_file'],human['clip_sha256']).read_bytes());need(len(clip['actors'])==1,'Mixed walkers/motorcycles are outside this focused bicycle check')
    actor=clip['actors'][0];a=actor['attachment'];proof=manifest['rider_attachments'];need(proof['schema_version']==1 and proof['bicycle_attachment_version']==1,'Missing bicycle native source proof')
    need(set(proof['native_source_sha256'])==NATIVE_SOURCES and set(proof['bicycle_native_source_sha256'])=={'Source/TruthTracks/TruthRiderParts.cpp'},'Incomplete rider/bicycle source identity')
    drift=[name for sources in (proof['native_source_sha256'],proof['bicycle_native_source_sha256'])for name,digest in sources.items()if sha(safe(root,name))!=digest]
    need(not strict_current_sources or not drift,'Current native bicycle source drift')
    need(len(proof['assignments'])==1 and proof['assignments'][0]['attachment']==a,'Changed bicycle attachment proof')
    assignment=proof['assignments'][0];preserved={r['source_file']:r for r in assignment['preserved_json']};need(len(preserved)==len(assignment['preserved_json']),'Duplicate preserved bicycle proof')
    decoded={}
    for key in ('catalog','prepared_manifest','import_report','contact_profile','admission'):
        name,digest=a[key+'_file'],a[key+'_sha256'];bound(root,name,digest);need(name in preserved,'Missing bicycle proof: '+key)
        item=preserved[name];need(item['sha256']==digest,'Changed saved bicycle proof');decoded[key]=json.loads(bound(folder,item['saved_file'],digest).read_bytes())
    for name,item in preserved.items():bound(root,name,item['sha256']);bound(folder,item['saved_file'],item['sha256'])
    catalog,prepared,imported,profile,admission=[decoded[k]for k in ('catalog','prepared_manifest','import_report','contact_profile','admission')]
    model=catalog['models'][a['model_id']];need(model==assignment['model']and catalog['runtime_ready']and model['runtime_ready']and model['vehicle_class']=='bicycle','Wrong parent bicycle admission')
    need(admission['schema']=='truthtracks_bicycle_pack_admission_v1'and admission['passed']and admission['runtime_scope']=='optional_articulated_bicycle'and admission['pack_id']==a['visual_pack_id'],'Missing separate pack admission')
    need(admission['prepared_manifest']['sha256']==a['prepared_manifest_sha256']and prepared['runtime_admission_allowed']and imported['runtime_admission_allowed']and imported['prepared_unreal_asset']and imported['passed']and 0<=imported['maximum_import_bound_error_m']<.001,'Unaccepted multipart runtime import')
    need(set(prepared['parts'])==set(imported['parts'])==set(ROLES),'Wrong part admission set')
    packages=a['package_sha256'];need(0<len(packages)<=128,'Missing/unbounded bicycle package map');prefix='Content/Vehicles/Shared/'+a['visual_pack_id']+'/'
    for name,digest in packages.items():need(name.startswith(prefix)and name.endswith('.uasset'),'Foreign bicycle package');bound(root,name,digest)
    for key,part in prepared['parts'].items():
        need(part['sha256']==imported['parts'][key]['sha256'],'Wrong native part source');bound(root,part['file'],part['sha256'])
        native=imported['parts'][key]
        for virtual in [native['path']]+[s['material']for s in native['static_material_readback']]:
            need(('Content/'+virtual.removeprefix('/Game/').split('.')[0]+'.uasset')in packages,'Missing imported mesh/material package')
    scene=json.loads((folder/'scene.json').read_bytes());source=validate_clip(clip,profile,scene,model);road=Asphalt(scene['road_surfaces']['asphalt'])
    need(manifest['human_target_count']==manifest['rider_vehicle_target_count']==1,'Incorrect bicycle/human target count')
    export=manifest['image_export'];count=math.ceil(manifest['duration_s']*export['frame_rate_hz']-1e-8);n=export['temporal_samples'];samples=rows(folder/'image_samples.csv');actual=lines(folder/'rider_render_samples.jsonl')
    need(len(samples)==len(actual)==count*n,'Incomplete bicycle shutter coverage');stats=dict(max_root_error_m=0.,max_root_angle_error_rad=0.,max_joint_error_m=0.,max_part_error_m=0.,max_part_angle_error_rad=0.,max_bone_contact_error_m=0.)
    def at(t):
        p,q,d=source_at(clip,t);p,q=road.support(p,q,model['dimensions_m'],profile['wheelbase_m']);j,f,parts,up=reference(profile,d,actor['stature_m']);return p,q,d,j,f,parts,up
    for index,(image,row)in enumerate(zip(samples,actual)):
        frame,sample=divmod(index,n);t=frame/export['frame_rate_hz']+(sample+.5)*export['exposure_s']/n
        need((int(image['frame']),int(image['temporal_sample']))==(frame,sample)and(row['frame'],row['sample'],row['target_id'],row['human_id'])==(frame,sample,a['target_id'],actor['id']),'Bicycle shutter order/IDs/duplicates changed')
        need(max(abs(float(image['time_s'])-t),abs(row['time_s']-t),abs(row['actual_time_s']-t))<5.1e-10 and row['passed']is True,'Bicycle actual shutter clock/refusal')
        p,q,d,joints,feet,parts,normals=at(t);ap=vector(row['actual_position_enu_m']);aq=rotation(row['actual_quaternion_xyzw']);pe=float(np.linalg.norm(ap-p));ae=float((aq.inv()*q).magnitude());stats['max_root_error_m']=max(stats['max_root_error_m'],pe);stats['max_root_angle_error_rad']=max(stats['max_root_angle_error_rad'],ae);need(pe<1e-6 and ae<1e-6,'Actual root differs from independent asphalt support')
        world=q.apply(joints)+p;wf=q.apply(feet)+p;je=float(np.linalg.norm(vector(row['joints_enu_m'],(15,3))-world,axis=1).max());stats['max_joint_error_m']=max(stats['max_joint_error_m'],je);need(je<1e-7 and np.linalg.norm(vector(row['pedal_contact_targets_enu_m'],(2,3))-wf,axis=1).max()<1e-7,'Actual source-distance rider IK/contact differs')
        need(abs(row['bicycle_distance_m']-d)<1e-9 and abs(row['crank_angle_unwrapped_rad']-d/profile['wheel_radii_m']['RearWheel']/profile['wheel_turns_per_crank_turn'])<1e-9,'Incorrect crank clock/gearing')
        need([r['role']for r in row['bicycle_parts']]==list(ROLES),'Missing/reordered/duplicate bicycle part readbacks');submitted={}
        for part in row['bicycle_parts']:
            key=part['role'];local,rotation_local=parts[key];expected=q.apply(local)+p;expected_q=q*rotation_local;actual_p=vector(part['actual_position_enu_m']);actual_q=rotation(part['actual_quaternion_xyzw']);error=float(np.linalg.norm(actual_p-expected));angle=float((actual_q.inv()*expected_q).magnitude());stats['max_part_error_m']=max(stats['max_part_error_m'],error);stats['max_part_angle_error_rad']=max(stats['max_part_angle_error_rad'],angle)
            need(part['passed']is True and part['mesh_path']==imported['parts'][key]['path']and error<1e-6 and angle<1e-6 and np.linalg.norm(vector(part['actual_scale_xyz'])-1)<1e-8,'Actual part clock/transform/identity mismatch');submitted[key]=(actual_p,actual_q)
        need(set(row['bicycle_foot_contacts'])=={'left','right'},'Missing actual foot contact readbacks')
        for side,key,i in [('left','LeftPedal',0),('right','RightPedal',1)]:
            part_p,part_q=submitted[key];contact=row['bicycle_foot_contacts'][side];offset=vector(profile['pedal_contacts'][side]['offset_flu_m']);up=part_q.apply(normals[i]);target=part_p+part_q.apply(offset);head=vector(contact['actual_foot_bone_head_enu_m']);derived=head-up*.08*actor['stature_m']/1.75;error=float(np.linalg.norm(derived-target));stats['max_bone_contact_error_m']=max(stats['max_bone_contact_error_m'],error)
            need(error<1e-4 and np.linalg.norm(vector(contact['bone_and_rig_offset_sole_enu_m'])-derived)<1e-8 and np.linalg.norm(vector(contact['pedal_surface_target_enu_m'])-target)<1e-8 and abs(contact['surrogate_contact_error_m']-error)<1e-8,'Actual bone-derived sole/part contact differs')
    track_count=math.ceil(manifest['duration_s']*manifest['sample_hz']-1e-8);bike=lines(folder/'rider_vehicle_poses.jsonl');people=lines(folder/'human_poses.jsonl');need(len(bike)==len(people)==track_count,'Incomplete bicycle/human pose tracks')
    tracks=rows(folder/'tracks.csv');selected=[r for r in tracks if r['target_id']in(a['target_id'],actor['id'])];need(len(selected)==2*track_count,'Incomplete bicycle main tracks')
    for i,(bp,hp)in enumerate(zip(bike,people)):
        t=i/manifest['sample_hz'];p,q,d,j,f,parts,up=at(t);world=q.apply(j)+p
        need(bp['frame']==hp['frame']==i and bp['target_id']==a['target_id']and hp['target_id']==actor['id']and hp['state']=='bicycle_pedaling','Wrong bicycle pose-track identity/state')
        need(abs(bp['time_s']-t)<5.1e-10 and abs(hp['time_s']-t)<5.1e-10 and np.linalg.norm(vector(bp['position_enu_m'])-p)<1e-7 and(rotation(bp['quaternion_xyzw']).inv()*q).magnitude()<1e-6 and np.linalg.norm(vector(hp['joints_enu_m'],(15,3))-world,axis=1).max()<1e-7,'Incorrect bicycle source-distance absolute pose tracks')
        for row,identity,kind,position in [(selected[2*i],a['target_id'],'bicycle',p),(selected[2*i+1],actor['id'],'human',world[JOINTS.index('pelvis')])]:
            need(int(row['frame'])==i and row['target_id']==identity and row['class']==kind and abs(float(row['time_s'])-t)<5.1e-10,'Wrong bicycle main track order/class/clock')
            need(np.linalg.norm(np.array([float(row[k+'_m'])for k in ('east','north','up')])-position)<9e-7,'Bicycle main track position mismatch')
    return dict(schema_version=1,passed=True,run=str(folder),source_clip=source,rgb_frames=count,actual_rider_shutter_rows=len(actual),actual_part_shutter_rows=6*len(actual),packages_verified=len(packages),current_native_source_drift=drift,**stats,
        scope='Ordered complete actual root/part transforms, independent supported-road and distance-driven rider IK, actual foot bone-head/rig-offset contact surrogate, absolute pose/main track positions and exact package/source hashes. No GPU skin/contact, tyre/balance dynamics or image/art certification.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--report',type=Path,required=True);a=p.parse_args();result=validate(a.run);a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
