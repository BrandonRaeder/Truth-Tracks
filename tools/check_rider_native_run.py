"""Original MIT independent native fixed-peg motorcycle/rider dataset audit.

Uses saved local landmarks, actual submitted bike components, raw bone-head
readbacks and an independent barycentric road-plane reconstruction. Does not
import the clip generator or native pose evaluator. Static bike geometry and
CPU bone heads do not certify rendered skin/peg contact or two-wheel physics.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
NATIVE_SOURCES = {
    'Source/TruthTracks/TruthRiders.cpp', 'Source/TruthTracks/RiderAttachmentData.h',
    'Source/TruthTracks/TruthHumans.cpp', 'Source/TruthTracks/TruthHumanSkeletal.cpp',
    'Source/TruthTracks/HumanPoseData.h', 'Source/TruthTracks/GroundVehicleSupport.h'}


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe(base, relative):
    p = Path(relative); base = Path(base).resolve()
    need(not p.is_absolute() and '..' not in p.parts, 'Unsafe relative evidence path')
    p = (base / p).resolve()
    need(p.is_relative_to(base) and p.is_file(), 'Missing evidence: ' + relative)
    return p


def bound(base, relative, expected):
    p = safe(base, relative)
    need(len(expected) == 64 and sha(p) == expected, 'Evidence SHA mismatch: ' + relative)
    return p


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def lines(path):
    result = []
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        need(bool(line.strip()), 'Empty JSONL row')
        result.append(json.loads(line))
    return result


def vector(value, shape=(3,)):
    v = np.asarray(value, dtype=float)
    need(v.shape == shape and np.isfinite(v).all(), 'Nonfinite or invalid vector layout')
    return v


def rotation(value):
    q = vector(value, (4,))
    need(abs(q @ q - 1) < 1e-8, 'Nonunit submitted quaternion')
    return Rotation.from_quat(q)


def unit(v):
    length = np.linalg.norm(v)
    need(np.isfinite(v).all() and length > 1e-12, 'Degenerate support vector')
    return v / length


class Asphalt:
    """Independent triangle lookup and least-squares inset-footprint support."""
    def __init__(self, data):
        need(data.get('baked_terrain_height') is True, 'Unverified non-baked road support')
        p = np.asarray(data['vertices'], dtype=float).copy()
        need(p.ndim == 2 and p.shape[1] == 3 and np.isfinite(p).all(), 'Invalid asphalt positions')
        indices = np.asarray(data['triangles'], dtype=np.int64)
        need(indices.ndim == 1 and len(indices) % 3 == 0 and indices.min() >= 0 and indices.max() < len(p), 'Invalid asphalt index buffer')
        # ContactRoad receives UE double positions before procedural upload.
        p[:, 0] = p[:, 0] * 100 / 100
        p[:, 1] = -(-p[:, 1] * 100) / 100
        p[:, 2] = (p[:, 2] * 100 + 4) / 100
        triangles = p[indices.reshape(-1, 3)]
        edges = triangles[:, 1:] - triangles[:, :1]
        cross = np.cross(edges[:, 0], edges[:, 1]); det = cross[:, 2]
        good = (np.abs(det) >= 1e-10) & (np.abs(cross[:, 2]) / np.maximum(np.linalg.norm(cross, axis=1), 1e-100) >= .1)
        self.triangles = triangles[good]
        self.tree = STRtree([Polygon(t[:, :2]) for t in self.triangles])

    def at(self, xy, reference_z):
        found = []
        for i in sorted(self.tree.query(Point(*xy)).tolist()):
            t = self.triangles[i]
            uv = np.linalg.solve((t[1:, :2]-t[:1, :2]).T, np.asarray(xy)-t[0, :2])
            if min(uv) >= -1e-8 and sum(uv) <= 1+1e-8:
                z = float(t[0, 2] + uv @ (t[1:, 2]-t[0, 2]))
                found.append((abs(z-reference_z), i, z))
        need(bool(found), 'Rider footprint lacks actual native asphalt support')
        return min(found)[2]

    def support(self, position, requested_rotation, dimensions, wheelbase):
        forward = unit(np.r_[requested_rotation.as_matrix()[:2, 0], 0.])
        left = np.array([-forward[1], forward[0], 0.])
        x = wheelbase / 2 if wheelbase > 0 else dimensions[0] * .32
        y = dimensions[1] * .35
        need(x >= .1 and y >= .08, 'Invalid inset footprint')
        offsets = np.array([[x,y], [x,-y], [-x,-y], [-x,y]])
        queries = position + offsets[:, :1]*forward + offsets[:, 1:]*left
        heights = np.array([self.at(p[:2], position[2]) for p in queries])
        # Four rectangular support points admit a least-squares height plane;
        # coefficients equal the orthogonal along/across slope estimates.
        _, along, across = np.linalg.lstsq(np.c_[np.ones(4), offsets], heights, rcond=None)[0]
        up = unit(np.array([0.,0.,1.])-along*forward-across*left)
        xaxis = unit(forward + np.array([0.,0.,along]))
        yaxis = unit(np.cross(up, xaxis)); xaxis = unit(np.cross(yaxis, up))
        matrix = np.column_stack((xaxis,yaxis,up))
        shifted = np.c_[offsets,np.zeros(4)] @ matrix.T
        roots = np.array([self.at((position+p)[:2], position[2])-p[2] for p in shifted])
        need(np.ptp(roots) < .20, 'Rider footprint plane exceeds native residual envelope')
        result = position.copy(); result[2] = max(roots) + .005
        return result, Rotation.from_matrix(matrix)


def local_at(clip, actor, time_s):
    need(-1e-10 <= time_s <= clip['duration_s']+1e-10, 'Clip lacks required sample coverage')
    sample = min(max(time_s,0),clip['duration_s'])*clip['sample_hz']
    lower = min(math.floor(sample),len(clip['frames'])-2); u = sample-lower
    a = clip['frames'][lower]['actors'][actor]; b = clip['frames'][lower+1]['actors'][actor]
    joints = (1-u)*vector(a['joints'],(15,3)) + u*vector(b['joints'],(15,3))
    feet = (1-u)*np.array([f['sole_enu_m'] for f in a['feet']]) + u*np.array([f['sole_enu_m'] for f in b['feet']])
    ap,bp = a['vehicle_root'],b['vehicle_root']
    p = (1-u)*vector(ap['position_enu_m']) + u*vector(bp['position_enu_m'])
    qa,qb = rotation(ap['quaternion_xyzw']),rotation(bp['quaternion_xyzw'])
    q = Slerp([0,1],Rotation.from_quat([qa.as_quat(),qb.as_quat()]))([u])[0]
    return joints,feet,p,q


def composed(clip, actor, time_s, position, orientation):
    joints,feet,_,_ = local_at(clip,actor,time_s)
    return orientation.apply(joints)+position,orientation.apply(feet)+position


def validate_bindings(folder, manifest, clip, root, strict_current_sources):
    need(clip.get('attachment_version') == 1 and clip['format'] == 'truthtracks_human_clip_v1', 'Unsupported rider clip')
    need(sha(folder/'scene.json') == clip['scene_sha256'], 'Saved scene hash mismatch')
    need(sha(folder/'human_geometry.json') == clip['asset_sha256'], 'Saved geometry hash mismatch')
    bound(root,clip['scene_file'],clip['scene_sha256']);bound(root,clip['asset_file'],clip['asset_sha256']);bound(root,clip['route_file'],clip['route_sha256'])
    proof = manifest['rider_attachments'];need(proof['schema_version'] == 1,'Unsupported rider proof')
    need(set(proof['native_source_sha256']) == NATIVE_SOURCES,'Incomplete native rider-source identity')
    drift = [name for name,digest in proof['native_source_sha256'].items() if sha(safe(root,name)) != digest]
    need(not strict_current_sources or not drift,'Current native rider source drift: '+str(drift))
    assignments=proof['assignments'];need(len(assignments)>0,'No explicit rider assignment')
    models=[]; package_count=0
    for entry in assignments:
        actor_index, = [i for i,a in enumerate(clip['actors']) if a['id'] == entry['human_id']]
        actor=clip['actors'][actor_index];a=actor['attachment'];need(entry['attachment'] == a,'Attachment proof changed')
        need(a['kind']=='ground_vehicle_visual' and a['coordinates']=='vehicle_flu_m' and a['motion']=='motorcycle_fixed_pegs','Unsupported rider mode')
        need(a['stature_min_m'] <= actor['stature_m'] <= a['stature_max_m'] and 1.4 <= actor['stature_m'] <= 2.05,'Unfit rider height')
        sources={r['source_file']:r for r in entry['preserved_json']};need(len(sources)==len(entry['preserved_json']),'Duplicate saved rider proof')
        decoded={}
        for field in ('catalog','contact_profile','prepared_manifest','import_report'):
            relative,expected=a[field+'_file'],a[field+'_sha256'];bound(root,relative,expected)
            need(relative in sources,'Missing preserved '+field)
            record=sources[relative];saved=bound(folder,record['saved_file'],record['sha256'])
            need(record['sha256']==expected,'Preserved '+field+' differs from exact input bytes')
            decoded[field]=json.loads(saved.read_bytes())
        catalog=decoded['catalog'];model=catalog['models'][a['model_id']]
        need(model==entry['model'] and catalog['passed'] and catalog['runtime_ready'] and model['runtime_ready'] and model['vehicle_class']=='motorcycle','Unready or mismatched motorcycle')
        prep,imported=decoded['prepared_manifest'],decoded['import_report']
        need(prep['passed'] and prep['runtime_admission_allowed'] and imported['passed'] and imported['prepared_unreal_asset'] and imported['runtime_admission_allowed'],'Unready motorcycle asset proof')
        need(0<=imported['maximum_import_bound_error_m']<.001,'Rejected native size proof')
        need(model['preparation_manifest']==a['prepared_manifest_file'] and model['preparation_sha256']==a['prepared_manifest_sha256'],'Preparation/catalog identity mismatch')
        need(model['import_report']==a['import_report_file'] and model['import_sha256']==a['import_report_sha256'],'Import/catalog identity mismatch')
        profile, = [r for r in decoded['contact_profile']['profiles'] if r['id']==a['contact_profile_id']==a['model_id']]
        need(profile['kind']=='motorcycle' and profile['anchors']==a['anchors'],'Changed fixed-contact profile')
        need(profile['manifest_file']==a['prepared_manifest_file'] and profile['manifest_sha256']==a['prepared_manifest_sha256'],'Wrong profile/preparation pairing')
        for body in (profile['body'],prep['parts']['Body'],imported['parts']['Body']):
            need(body['file']==a['body_file'] and body['sha256']==a['body_sha256'],'Wrong Body/profile pairing')
        bound(root,a['body_file'],a['body_sha256'])
        packages=a['package_sha256'];prefix='Content/Vehicles/Shared/'+a['model_id']+'/'
        need(bool(packages),'Missing actual model package identity')
        for relative,digest in packages.items():
            need(relative.startswith(prefix) and relative.endswith('.uasset'),'Foreign package identity')
            bound(root,relative,digest);package_count+=1
        for asset in [model['mesh_path']]+[s['material'] for s in imported['parts']['Body']['static_material_readback']]:
            need('Content/'+asset.split('.')[0][6:]+'.uasset' in packages,'Unbound native mesh/material package')
        models.append((actor_index,a,model,profile))
    need(len(models)==len({m[1]['target_id'] for m in models}),'Duplicate bike IDs')
    # Normal Mike packages and source preparation are separately imported;
    # their exact bytes must also match the native human proof, not merely names.
    human=manifest['human_motion'];need(human.get('skeletal_source_package_hashes_verified') is True,'Normal skeletal rider proof absent')
    skeletal_file=folder/'human_skeletal_import.json';need(sha(skeletal_file)==human['skeletal_import_proof_sha256'],'Normal-skin proof SHA mismatch')
    skin=json.loads(skeletal_file.read_bytes())
    for record in [skin['mesh'],skin['skeleton']]+skin['materials']:
        need(record['file'].startswith('Content/Humans/Shared/'),'Foreign human package')
        bound(root,record['file'],record['sha256']);package_count+=1
    bound(root,skin['preparation_file'],skin['preparation_sha256'])
    return models,package_count,drift


def validate_local_frames(clip,models):
    hz=clip['sample_hz'];need(hz in (30,60,120) and len(clip['frames'])==round(clip['duration_s']*hz)+1,'Invalid rider source cadence')
    names={name:i for i,name in enumerate(clip['joint_names'])};need(len(names)==15,'Invalid rider joint identities')
    for actor,a,model,profile in models:
        scale=clip['actors'][actor]['stature_m']/1.75;anchors=profile['anchors'];previous=None
        need(0<a['max_speed_mps']<=8 and 0<=a['contact_fit_max_error_m']<=.015,'Invalid explicit rider limits')
        for i,frame in enumerate(clip['frames']):
            need(abs(frame['time_s']-i/hz)<1e-7,'Rider source clock changed')
            pose=frame['actors'][actor];need(pose['state']=='motorcycle_seated','Unsupported seated source state')
            joints=vector(pose['joints'],(15,3));need(np.max(np.abs(joints))<3,'World coordinates supplied as local rider pose')
            for s,side in enumerate(('left','right')):
                foot=pose['feet'][s];need(foot['stance'] is True,'Motorcycle peg contact is not fixed')
                sole=vector(foot['sole_enu_m'])
                for actual,expected in ((joints[names['hand_'+side]],anchors[side+'_grip']),(sole,anchors[side+'_foot'])):
                    need(np.linalg.norm(actual-vector(expected))<=a['contact_fit_max_error_m']+1e-7,'Local contact differs from declared measured profile')
                need(np.linalg.norm(joints[names['ankle_'+side]]-sole-[0,0,.08*scale])<.015,'Wrong peg/ankle binding')
                for first,second,length in [('hip','knee',.46),('knee','ankle',.46),('shoulder','elbow',.30),('elbow','hand',.28)]:
                    need(abs(np.linalg.norm(joints[names[first+'_'+side]]-joints[names[second+'_'+side]])-length*scale)<.015,'Unfit local rider reach')
            need(np.linalg.norm(joints[names['pelvis']]-vector(anchors['seat'])-[0,0,.1*scale])<.015,'Wrong pelvis/seat binding')
            p=vector(pose['vehicle_root']['position_enu_m']);q=rotation(pose['vehicle_root']['quaternion_xyzw'])
            if previous is not None:
                need(np.linalg.norm(p-previous[0])*hz<=a['max_speed_mps']+1e-5 and (q.inv()*previous[1]).magnitude()*hz<=.5+1e-5,'Rider source root exceeds speed/turn envelope')
            previous=p,q


def check_shutters(clip,models,image_samples,actual,export,road):
    frames=export['actual_frames'];n=export['temporal_samples'];fps=export['frame_rate_hz'];exposure=export['exposure_s']
    expected_keys=[(f,s) for f in range(frames) for s in range(n)]
    need(len(image_samples)==len(expected_keys),'Incomplete image shutter coverage')
    need(len(actual)==len(expected_keys)*len(models),'Incomplete rider shutter coverage')
    stats=dict(max_clock_error_s=0.,max_supported_root_error_m=0.,max_supported_root_angle_error_rad=0.,max_absolute_joint_error_m=0.,max_peg_target_error_m=0.,max_actual_bone_head_error_m=0.)
    for i,((frame,sample),image) in enumerate(zip(expected_keys,image_samples)):
        need((int(image['frame']),int(image['temporal_sample']))==(frame,sample),'Image shutter order/duplicates differ')
        t=frame/fps+(sample+.5)*exposure/n
        need(abs(float(image['time_s'])-t)<5.1e-10,'Image shutter clock differs')
        for j,(actor,a,model,profile) in enumerate(models):
            row=actual[i*len(models)+j]
            need((row['frame'],row['sample'],row['target_id'],row['human_id'])==(frame,sample,a['target_id'],clip['actors'][actor]['id']),'Rider shutter order/IDs/duplicates differ')
            clock=max(abs(row['time_s']-t),abs(row['actual_time_s']-t));stats['max_clock_error_s']=max(stats['max_clock_error_s'],clock);need(clock<5.1e-10,'Rider shutter clock differs')
            need(row['passed'] is True,'Native rider component refused')
            actual_p=vector(row['actual_position_enu_m']);actual_q=rotation(row['actual_quaternion_xyzw'])
            _,_,requested_p,requested_q=local_at(clip,actor,t)
            p,q=road.support(requested_p,requested_q,model['dimensions_m'],model.get('wheelbase_m',0))
            pe=float(np.linalg.norm(actual_p-p));ae=float((actual_q.inv()*q).magnitude())
            stats['max_supported_root_error_m']=max(stats['max_supported_root_error_m'],pe);stats['max_supported_root_angle_error_rad']=max(stats['max_supported_root_angle_error_rad'],ae)
            need(pe<1e-6 and ae<1e-6,'Submitted bike differs from independently reconstructed actual-road support')
            need(abs(requested_p[2]-p[2])<=.03 and float((requested_q.inv()*q).magnitude())<=math.radians(1),'Requested motorcycle leaves support envelope')
            need(0<=row['component_position_error_m']<1e-6 and 0<=row['component_angle_error_rad']<1e-6,'Component/readback error exceeds native limit')
            need(abs(row['requested_support_position_error_m']-abs(requested_p[2]-p[2]))<1e-8,'Support-position diagnostic contradicts actual root')
            need(abs(row['requested_support_angle_error_rad']-float((requested_q.inv()*q).magnitude()))<1e-7,'Support-angle diagnostic contradicts actual root')
            joints,feet=composed(clip,actor,t,actual_p,actual_q)
            je=float(np.linalg.norm(vector(row['joints_enu_m'],(15,3))-joints,axis=1).max());fe=float(np.linalg.norm(vector(row['peg_contact_targets_enu_m'],(2,3))-feet,axis=1).max())
            stats['max_absolute_joint_error_m']=max(stats['max_absolute_joint_error_m'],je);stats['max_peg_target_error_m']=max(stats['max_peg_target_error_m'],fe)
            need(je<1e-7 and fe<1e-7,'Submitted absolute joints/peg targets differ from independent rigid composition')
            bone_error=0.
            need(set(row['actual_bone_heads_enu_m'])=={'pelvis','hand_left','hand_right'},'Missing actual rider contact bone heads')
            for name,point in row['actual_bone_heads_enu_m'].items():
                error=float(np.linalg.norm(vector(point)-joints[clip['joint_names'].index(name)]));bone_error=max(bone_error,error)
            stats['max_actual_bone_head_error_m']=max(stats['max_actual_bone_head_error_m'],bone_error)
            need(bone_error<1e-4 and abs(bone_error-row['maximum_checked_bone_head_error_m'])<1e-8,'Actual normal-skin hand/pelvis readback contradicts rigid rider pose')
    return stats


def check_tracks(clip,models,manifest,tracks,human_poses,bike_poses,road):
    count=math.ceil(manifest['duration_s']*manifest['sample_hz']-1e-8);need(manifest['sample_hz']==30 and manifest['actual_frames']==count,'Track clock/count differs')
    human_ids={clip['actors'][i]['id'] for i,*_ in models};bike_ids={a['target_id'] for _,a,*_ in models}
    selected=[r for r in tracks if r['target_id'] in human_ids|bike_ids]
    need(len(selected)==count*len(models)*2,'Incomplete human/bike main tracks')
    expected_order=[]
    for frame in range(count):
        expected_order.extend((frame,a['target_id']) for _,a,*_ in models)
        expected_order.extend((frame,clip['actors'][actor]['id']) for actor,*_ in models)
    need([(int(r['frame']),r['target_id']) for r in selected]==expected_order,'Main rider/bike track order changed')
    need(len(bike_poses)==count*len(models),'Incomplete bike pose coverage')
    attached_humans=[p for p in human_poses if p['target_id'] in human_ids]
    need(len(attached_humans)==count*len(models),'Incomplete attached-human absolute joint tracks')
    indexed={}
    for row in selected:
        key=(int(row['frame']),row['target_id']);need(key not in indexed,'Duplicate rider main track');indexed[key]=row
    stats=dict(max_track_position_rounding_error_m=0.,max_track_velocity_rounding_error_mps=0.,max_exported_joint_error_m=0.,max_exported_bike_pose_error_m=0.)
    def at(actor,model,t):
        _,_,p,q=local_at(clip,actor,t);p,q=road.support(p,q,model['dimensions_m'],model.get('wheelbase_m',0));joints,_=composed(clip,actor,t,p,q);return p,q,joints
    # Require the order each native writer actually emits, not just membership.
    for f in range(count):
        t=f/30
        for k,(actor,a,model,profile) in enumerate(models):
            index=f*len(models)+k;p,q,joints=at(actor,model,t)
            bp=bike_poses[index];hp=attached_humans[index]
            need((bp['frame'],bp['target_id'],bp['model_id'])==(f,a['target_id'],a['model_id']) and abs(bp['time_s']-t)<5.1e-10,'Bike pose track order/clock differs')
            need((hp['frame'],hp['target_id'],hp['state'])==(f,clip['actors'][actor]['id'],'motorcycle_seated') and abs(hp['time_s']-t)<5.1e-10,'Human pose track order/state/clock differs')
            be=float(np.linalg.norm(vector(bp['position_enu_m'])-p));need(be<1e-7 and (rotation(bp['quaternion_xyzw']).inv()*q).magnitude()<1e-6,'Exported bike pose differs from independent road support')
            je=float(np.linalg.norm(vector(hp['joints_enu_m'],(15,3))-joints,axis=1).max());need(je<1e-7,'Exported absolute rider joints differ')
            stats['max_exported_joint_error_m']=max(stats['max_exported_joint_error_m'],je);stats['max_exported_bike_pose_error_m']=max(stats['max_exported_bike_pose_error_m'],be)
            ta=max(0.,t-.001);tb=min(clip['duration_s'],t+.001);pa,qa,ja=at(actor,model,ta);pb,qb,jb=at(actor,model,tb)
            pelvis=clip['joint_names'].index('pelvis')
            for identity,kind,expected,va,vb in [(a['target_id'],'motorcycle',p,pa,pb),(clip['actors'][actor]['id'],'human',joints[pelvis],ja[pelvis],jb[pelvis])]:
                row=indexed[(f,identity)];need(row['class']==kind and abs(float(row['time_s'])-t)<5.1e-10,'Main rider track class/clock differs')
                actual=np.array([float(row[x+'_m']) for x in ('east','north','up')]);velocity=np.array([float(row['velocity_'+x+'_mps']) for x in ('east','north','up')])
                need(np.isfinite(actual).all() and np.isfinite(velocity).all(),'Nonfinite rider track')
                pe=float(np.linalg.norm(actual-expected));ve=float(np.linalg.norm(velocity-(vb-va)/(tb-ta)))
                stats['max_track_position_rounding_error_m']=max(stats['max_track_position_rounding_error_m'],pe);stats['max_track_velocity_rounding_error_mps']=max(stats['max_track_velocity_rounding_error_mps'],ve)
                need(pe<9e-7 and ve<9e-7,'Main rider/bike track position/velocity differs')
    return stats


def validate(folder,root=ROOT,strict_current_sources=True):
    folder=Path(folder).resolve();root=Path(root).resolve();manifest=json.loads((folder/'manifest.json').read_bytes())
    need(manifest['status']=='complete' and manifest['image_export']['status']=='complete','Native rider run incomplete')
    human=manifest['human_motion'];clip_file=bound(folder,human['clip_file'],human['clip_sha256']);clip=json.loads(clip_file.read_bytes())
    need(clip['duration_s']>=manifest['duration_s'],'Rider clip does not cover recording')
    models,packages,drift=validate_bindings(folder,manifest,clip,root,strict_current_sources)
    validate_local_frames(clip,models)
    need(manifest['human_target_count']==len(clip['actors']) and manifest['rider_vehicle_target_count']==len(models),'Incorrect human/bike target counts')
    fleet=len(manifest.get('fleet_provenance',{}).get('actors',[]));road_count=manifest['road_target_count']
    need(manifest['target_count']==road_count+fleet+len(clip['actors'])+len(models),'Incorrect total target count')
    scene=json.loads((folder/'scene.json').read_bytes());support=Asphalt(scene['road_surfaces']['asphalt'])
    export=manifest['image_export'];expected=math.ceil(manifest['duration_s']*export['frame_rate_hz']-1e-8)
    need(export['actual_frames']==expected,'Wrong RGB frame count')
    from PIL import Image
    image_frames=rows(folder/'image_frames.csv');need(len(image_frames)==expected,'Incomplete RGB frame manifest')
    need(len(list((folder/'images/rgb').glob('*.png')))==expected,'Actual RGB image count differs')
    for i,row in enumerate(image_frames):
        need(int(row['frame'])==i and abs(float(row['open_time_s'])-i/export['frame_rate_hz'])<1e-10,'RGB frame order/time differs')
        need(abs(float(row['close_time_s'])-float(row['open_time_s'])-export['exposure_s'])<1e-10,'RGB shutter duration differs')
        with Image.open(safe(folder,row['rgb_file'])) as image:
            need(image.size==(export['width'],export['height']),'RGB dimensions differ')
            need(np.asarray(image.convert('RGB'),dtype=float).std()>1,'Blank or constant rider RGB frame')
    image_samples=rows(folder/'image_samples.csv');samples=lines(folder/'rider_render_samples.jsonl')
    shutter=check_shutters(clip,models,image_samples,samples,export,support)
    tracks=rows(folder/'tracks.csv');need(len({r['target_id'] for r in tracks})==manifest['target_count'],'Main target set differs from manifest')
    track=check_tracks(clip,models,manifest,tracks,lines(folder/'human_poses.jsonl'),lines(folder/'rider_vehicle_poses.jsonl'),support)
    from validate_tracks import validate as validate_tracks
    track_check=validate_tracks(folder);need(track_check['passed'],'General track check rejected: '+str(track_check['errors']))
    return dict(schema_version=1,passed=True,run=str(folder),actors=len(models),rgb_frames=expected,temporal_samples_per_frame=export['temporal_samples'],actual_rider_shutter_rows=len(samples),
                packages_verified=packages,current_native_source_drift=drift,**shutter,**track,tracks=track_check,
                bindings={name:sha(folder/name) for name in ('manifest.json','scene.json','human_motion.json','human_geometry.json','human_skeletal_import.json','rider_render_samples.jsonl','rider_vehicle_poses.jsonl','human_poses.jsonl','tracks.csv','image_samples.csv','image_frames.csv')},
                scope='Exact saved scene/catalog/profile/Body/package identities; complete ordered shutter coverage; independent road-plane support and local-to-world pose composition; actual submitted bike transforms and normal-skin hand/pelvis bone-head readbacks; absolute joint/bike/main tracks. Static wheels, GPU skin/seat/shoe contact, traffic avoidance and two-wheel dynamics remain unverified. Image/art inspection is separate.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--report',type=Path,required=True);p.add_argument('--allow-source-drift',action='store_true');a=p.parse_args()
    result=validate(a.run,strict_current_sources=not a.allow_source_drift);a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
