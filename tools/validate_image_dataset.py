"""Check exported pixels, MRQ sample timing/projection and replay/track agreement."""
import argparse
import csv
import json
import math
from pathlib import Path
import struct
import numpy as np
from PIL import Image
from validate_tracks import validate as validate_tracks
from camera_path import at as camera_at, validate_path
from camera_render_precision import validate_transform


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))

def road_reference(folder,manifest,track_rows,count):
    """Index both native pose writers by frame/ID; never zip unrelated classes."""
    kinds={'car','van','truck','bus','ground_vehicle'}
    truth=[r for r in track_rows if r['class'] in kinds]
    ids={r['target_id'] for r in truth};assert len(ids)==count,'Road class/target count differs from replay'
    expected=math.ceil(manifest['duration_s']*manifest['sample_hz']-1e-8)
    assert manifest['sample_hz']==30
    truth_by_key={}
    for row in truth:
        key=(int(row['frame']),row['target_id']);assert key not in truth_by_key,'Duplicate road truth frame/ID'
        assert 0<=key[0]<expected and abs(float(row['time_s'])-key[0]/30.)<1e-8
        truth_by_key[key]=row
    assert set(truth_by_key)=={(f,identity) for f in range(expected) for identity in ids},'Incomplete road truth coverage'
    catalog=None
    if manifest.get('ground_vehicle_assets'):
        import hashlib
        proof=manifest['ground_vehicle_assets'];path=(folder/proof['catalog_file']).resolve()
        assert path.is_relative_to(folder.resolve()) and hashlib.sha256(path.read_bytes()).hexdigest()==proof['catalog_sha256'],'Saved ground catalog hash differs'
        catalog=json.loads(path.read_bytes())['models']
    poses={};model_by_id={}
    for name in ('vehicle_poses.csv','ground_vehicle_poses.csv'):
        path=folder/name
        if not path.exists():continue
        for row in rows(path):
            key=(int(row['frame']),row['target_id']);assert key not in poses,'Duplicate road pose binding across CSV files'
            assert key in truth_by_key,'Road pose has no corresponding truth frame/ID'
            track=truth_by_key[key];assert abs(float(row['time_s'])-float(track['time_s']))<1e-8
            numbers=np.asarray([float(row[x+'_m']) for x in ('east','north','up')]+[float(row[x]) for x in ('qx','qy','qz','qw')])
            assert np.isfinite(numbers).all() and abs(numbers[3:]@numbers[3:]-1)<1e-8,'Invalid road pose/quaternion'
            assert np.max(abs(numbers[:3]-np.array([float(track[x+'_m']) for x in ('east','north','up')])))<=1e-6,'Road pose differs from main track'
            if name=='ground_vehicle_poses.csv':
                assert row['road_support_valid']=='1' and 0<=float(row['sampled_plane_residual_m'])<.20,'Ground visual lacks valid sampled support'
                identity=row['model_id'];assert catalog is not None and identity in catalog,'Ground pose is not bound to saved catalog'
                assert catalog[identity]['vehicle_class']==track['class'],'Ground class differs from saved model'
                assert row['target_id'] not in model_by_id or model_by_id[row['target_id']]==identity,'Ground model changes within track'
                model_by_id[row['target_id']]=identity
            poses[key]=row
    assert set(poses)==set(truth_by_key),'Every road target/frame requires exactly one legacy or generic pose binding'
    by_target={}
    for identity in sorted(ids):
        values=[]
        for frame in range(expected):
            pose,track=poses[(frame,identity)],truth_by_key[(frame,identity)]
            values.append((float(pose['time_s']),np.array([float(pose[x+'_m']) for x in ('east','north','up')]),np.array([float(track['velocity_'+x+'_mps']) for x in ('east','north','up')]),np.array([float(pose[x]) for x in ('qx','qy','qz','qw')])))
        by_target[identity]=values
    return by_target


def validate(folder,log=None):
    tracks=validate_tracks(folder);assert tracks['passed'],tracks
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'));spec=manifest['image_export'];frames=rows(folder/'image_frames.csv');samples=rows(folder/'image_samples.csv')
    coastal=manifest.get('coastal_water_geometry',{})
    if coastal.get('applicable'):
        assert coastal['ready'] and coastal['uploaded_readback_valid'], 'Coastal mesh was not settled/read back before export'
        assert coastal['source_triangles']<=coastal['triangles']<=coastal['source_triangles']+coastal['extra_triangle_budget']
        assert coastal['maximum_upload_position_error_m']<.001 and coastal['maximum_upload_fade_error']<=1/255
    from vessel_wake_replay import validate as validate_wakes
    wake_validation=validate_wakes(folder,manifest,samples)
    from cloud_replay import validate as validate_clouds
    cloud_validation=validate_clouds(folder,manifest,samples)
    from storm_replay import validate as validate_storm
    storm_validation=validate_storm(folder,manifest,samples)
    from sea_spray_replay import validate as validate_spray
    spray_validation=validate_spray(folder,manifest,samples)
    from fleet_history_reuse_replay import validate as validate_history_reuse
    reuse_validation=validate_history_reuse(folder,manifest)
    appearance_spec=json.loads((folder/'scene.json').read_bytes()).get('ground_albedo',{})
    if appearance_spec.get('schema_version')==2:
        from ground_appearance_replay import validate as validate_ground_albedo
    else:
        from ground_albedo_replay import validate as validate_ground_albedo
    ground_albedo_validation=validate_ground_albedo(folder)
    assert spec['status']=='complete';expected=math.ceil(manifest['duration_s']*spec['frame_rate_hz']-1e-8)
    assert len(frames)==expected==spec['actual_frames'];assert len(samples)==expected*spec['temporal_samples']
    stats=[];previous=None;changes=[]
    for i,frame in enumerate(frames):
        assert int(frame['frame'])==i and abs(float(frame['open_time_s'])-i/spec['frame_rate_hz'])<1e-10
        assert abs(float(frame['close_time_s'])-float(frame['open_time_s'])-spec['exposure_s'])<1e-10
        path=folder/frame['rgb_file'];assert path.resolve().is_relative_to(folder.resolve())
        with Image.open(path) as image:
            assert image.size==(spec['width'],spec['height']);pixels=np.asarray(image.convert('RGB'),dtype=float)
        assert pixels.std()>1,'Image is empty or constant';stats.append({'mean':float(pixels.mean()),'std':float(pixels.std()),'bytes':path.stat().st_size})
        if previous is not None:changes.append(float(abs(pixels-previous).mean()))
        previous=pixels
    assert len(list((folder/'images/rgb').glob('*.png')))==expected
    k=np.asarray(spec['camera']['intrinsics_row_major']).reshape(3,3);expected_intrinsics=np.array([k[0,0],k[1,1],k[0,2],k[1,2]])
    extrinsics=np.asarray(spec['camera']['world_enu_m_to_camera_right_down_forward']).reshape(3,4);position=-extrinsics[:,:3].T @ extrinsics[:,3]
    assert np.max(abs(extrinsics[:,:3] @ extrinsics[:,:3].T-np.eye(3)))<1e-8
    path=spec.get('camera_path')
    if path:
        validate_path(path)
        assert abs(path['duration_s']-manifest['duration_s'])<1e-12
        initial_position,initial_extrinsics=camera_at(path,0,path['duration_s'])
        assert np.max(abs(initial_extrinsics-extrinsics))<1e-7
    actual_times={};intrinsic_error=0;origin_error=0;sequence_time_error=0;extrinsics_error=0;camera_precision={}
    for sample in samples:
        frame,index=int(sample['frame']),int(sample['temporal_sample']);key=(frame,index);assert key not in actual_times
        t=float(sample['time_s']);ideal=frame/spec['frame_rate_hz']+(index+.5)*spec['exposure_s']/spec['temporal_samples'];assert abs(t-ideal)<1e-10
        assert 0<=frame<expected and 0<=index<spec['temporal_samples'];actual_times[key]=t
        intrinsic_error=max(intrinsic_error,float(abs(np.array([float(sample[x]) for x in ['fx','fy','cx','cy']])-expected_intrinsics).max()))
        expected_position,expected_extrinsics=camera_at(path,t,path['duration_s']) if path else (position,extrinsics)
        actual_origin=np.array([float(sample[f'camera_{x}_m']) for x in ['east','north','up']])
        origin_error=max(origin_error,float(np.linalg.norm(actual_origin-expected_position)))
        if path or 'world_to_camera_00' in sample:
            actual_extrinsics=np.array([float(sample[f'world_to_camera_{r}{c}']) for r in range(3) for c in range(4)]).reshape(3,4)
            assert np.isfinite(actual_extrinsics).all()
            extrinsics_error=max(extrinsics_error,float(np.max(abs(actual_extrinsics-expected_extrinsics))))
            precision=validate_transform(expected_position,expected_extrinsics,actual_origin,actual_extrinsics,camera_path=path,time_s=t)
            for name,value in precision.items():camera_precision[name]=max(camera_precision.get(name,0.),value)
        sequence_time_error=max(sequence_time_error,abs(float(sample['engine_sequence_time_s'])-t))
    assert intrinsic_error<.002 and origin_error<.0001,(intrinsic_error,origin_error)
    replay=folder/'motion_replay.bin'
    with replay.open('rb') as stream:magic,count,hz,length=struct.unpack('<8siiq',stream.read(24))
    assert magic==b'TTRPLY01' and count==manifest.get('road_target_count',manifest['target_count']) and hz==120 and length==spec['replay_states']
    assert replay.stat().st_size==24+length*count*20==spec['replay_bytes']
    dtype=[('path','<i4'),('distance','<f8'),('speed','<f8')]
    data=np.memmap(replay,mode='r',dtype=dtype,offset=24,shape=(length,count)) if count else np.empty((length,0),dtype=dtype)
    assert np.isfinite(data['distance']).all() and np.isfinite(data['speed']).all()
    assert (np.diff(data['distance'],axis=0)>=-1e-8).all() and (data['speed']>=0).all()
    assert np.all(data['path']==data['path'][0])
    by_target=road_reference(folder,manifest,rows(folder/'tracks.csv'),count)
    fleet_ids={};fleet_values=None;fleet_error=0;fleet_angle_error=0
    if manifest.get('fleet_provenance'):
        from fleet_replay import load as load_fleet,at as fleet_at
        fleet_values,fleet_step=load_fleet(folder/'fleet.bin',manifest['fleet_provenance']['binary_sha256'])
        fleet_ids={actor['id']:i for i,actor in enumerate(manifest['fleet_provenance']['actors'])}
    articulations={a['id']:a for a in manifest.get('fleet_articulations',[])}
    from motor_replay import load_manifest as load_motors,articulation_angle
    motor_replay=load_motors(folder,manifest['fleet_provenance']) if manifest.get('fleet_provenance') else None
    articulation_error=0;articulation_angle_error=0;articulation_attachment_error=0
    if manifest.get('fleet_visual_catalog'):
        import hashlib
        assert hashlib.sha256((folder/manifest['fleet_visual_catalog']).read_bytes()).hexdigest()==manifest['fleet_visual_catalog_sha256']
    actor_validation=None
    if manifest.get('human_motion'):
        if manifest.get('rider_attachments'):
            if manifest['rider_attachments'].get('bicycle_attachment_version') == 1:
                from check_bicycle_native_run import validate as validate_riders
            else:
                from check_rider_native_run import validate as validate_riders
            actor_validation=validate_riders(folder)
            assert manifest['human_target_count']==len(manifest['rider_attachments']['assignments']), 'Mixed walkers/riders require separate ordinary-human coverage'
        elif manifest['human_motion'].get('skeletal_asset'):
            assert log is not None,'Actual native log is required for normal-human bone-head coverage'
            from check_normal_human_native_run import validate as validate_humans
            actor_validation=validate_humans(folder,Path(log),strict_current_assets=True)
        else:
            from check_human_native_run import validate as validate_humans
            actor_validation=validate_humans(folder)
        assert actor_validation['passed']
    # Native primitive audit covers road/fleet parts. People and attached
    # bikes must pass their independent full shutter audits above.
    native_target_count=count+len(fleet_ids)
    audit=rows(folder/'image_replay_audit.csv');assert len(audit)==len(samples)*(native_target_count+len(articulations))
    expected_primitive_ids=set(by_target)|set(fleet_ids)|set(articulations)
    expected_primitive_keys={(frame,sample,identity) for frame,sample in actual_times for identity in expected_primitive_ids}
    assert {(int(r['frame']),int(r['temporal_sample']),r['target_id']) for r in audit}==expected_primitive_keys,'Native primitive target/shutter set differs'
    audit_by_key={(int(r['frame']),int(r['temporal_sample']),r['target_id']):r for r in audit}
    position_error=0;orientation_error=0;seen=set()
    for item in audit:
        frame,index=int(item['frame']),int(item['temporal_sample']);t=float(item['time_s']);assert abs(t-actual_times[frame,index])<1e-10
        key=(frame,index,item['target_id']);assert key not in seen;seen.add(key)
        if item['target_id'] in articulations:
            from scipy.spatial.transform import Rotation
            a=articulations[item['target_id']];parent=fleet_at(fleet_values,fleet_step,fleet_ids[a['parent_id']],t)
            rotation=Rotation.from_quat(parent[6:10]);position=parent[:3]+rotation.apply(a['pivot_flu_m'])
            axis=np.asarray(a.get('axis_flu',[1,0,0]),dtype=float)
            expected_rotation=rotation*Rotation.from_rotvec(axis/np.linalg.norm(axis)*articulation_angle(a,t,motor_replay))
            actual_position=np.array([float(item[x+'_m']) for x in ['east','north','up']])
            actual_rotation=Rotation.from_quat([float(item[x]) for x in ['qx','qy','qz','qw']])
            error=float(np.linalg.norm(actual_position-position))
            # UE may retain nearly equal parent rotations. Propagate the same
            # 10 microradian parent acceptance bound to the offset part instead
            # of incorrectly demanding 1 micrometre at a 3.94 m lever arm.
            assert error<1e-6+np.linalg.norm(a['pivot_flu_m'])*1e-5,error
            articulation_error=max(articulation_error,error)
            rendered_parent=audit_by_key[frame,index,a['parent_id']]
            rp=np.array([float(rendered_parent[x+'_m']) for x in ['east','north','up']])
            rq=Rotation.from_quat([float(rendered_parent[x]) for x in ['qx','qy','qz','qw']])
            articulation_attachment_error=max(articulation_attachment_error,float(np.linalg.norm(actual_position-rp-rq.apply(a['pivot_flu_m']))))
            articulation_angle_error=max(articulation_angle_error,float((actual_rotation.inv()*expected_rotation).magnitude()))
            continue
        if item['target_id'] in fleet_ids:
            expected_pose=fleet_at(fleet_values,fleet_step,fleet_ids[item['target_id']],t)
            actual=np.array([float(item[x+'_m']) for x in ['east','north','up']]);q=np.array([float(item[x]) for x in ['qx','qy','qz','qw']])
            fleet_error=max(fleet_error,float(np.linalg.norm(actual-expected_pose[:3])))
            fleet_angle_error=max(fleet_angle_error,2*math.acos(min(1,abs(float(q@expected_pose[6:10])))))
            continue
        values=by_target[item['target_id']];j=min(int(t*30),len(values)-1);start,p0,v0,q0=values[j]
        if j+1<len(values):
            end,p1,v1,q1=values[j+1];u=(t-start)/(end-start);predicted=p0*(1-u)+p1*u
            if np.dot(q0,q1)<0:q1=-q1
            quat=q0*(1-u)+q1*u;quat/=np.linalg.norm(quat)
        else:predicted=p0+v0*(t-start);quat=q0
        actual=np.array([float(item[x+'_m']) for x in ['east','north','up']]);q=np.array([float(item[x]) for x in ['qx','qy','qz','qw']])
        position_error=max(position_error,float(np.linalg.norm(actual-predicted)));orientation_error=max(orientation_error,2*math.acos(min(1,abs(float(np.dot(q,quat))))))
    # A separate 30 Hz reference necessarily approximates subframe motion. The
    # final exposure extends past its last sample, using that sample's velocity.
    assert position_error<.02 and orientation_error<math.radians(1),(position_error,orientation_error)
    assert fleet_error<1e-6 and fleet_angle_error<1e-5,(fleet_error,fleet_angle_error)
    assert articulation_attachment_error<1e-6 and articulation_angle_error<1e-5,(articulation_attachment_error,articulation_angle_error)
    return {'passed':True,'run':str(folder),'frames':expected,'samples':len(samples),'resolution':[spec['width'],spec['height']],
            'vessel_wakes':wake_validation,'clouds':cloud_validation,'storm_effects':storm_validation,'sea_spray':spray_validation,'fleet_history_reuse':reuse_validation,'ground_albedo':ground_albedo_validation,
            'target_pose_validation_applicable':native_target_count>0,'target_pose_samples':len(audit),'separate_human_rider_audit':actor_validation,
            'maximum_intrinsics_error_px':intrinsic_error,'maximum_camera_origin_error_m':origin_error,'maximum_engine_sequence_time_difference_s':sequence_time_error,
            'moving_camera':bool(path and path['enabled']),'maximum_camera_extrinsics_error':extrinsics_error,
            'camera_precision':camera_precision,
            'maximum_articulation_position_error_m':articulation_error,'maximum_articulation_orientation_error_rad':articulation_angle_error,
            'maximum_articulation_attachment_error_m':articulation_attachment_error,
            'maximum_render_pose_vs_30hz_reference_error_m':position_error,'maximum_orientation_reference_error_rad':orientation_error,'maximum_fleet_render_pose_error_m':fleet_error,'maximum_fleet_render_orientation_error_rad':fleet_angle_error,'frame_pixel_statistics':stats,'adjacent_frame_mean_absolute_change':changes,'tracks':tracks,
            'scope':'Actual PNG decoding, exact submitted shutter sample times, renderer camera projection, and game-thread render-submission poses against independent 30 Hz tracks. Not optical/spectral calibration or GPU optical-flow ground truth.'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reports',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    results=[]
    for path in a.reports:
        report=json.loads(path.read_text());runs=report['runs']
        assert runs, 'Dataset report contains no runs'
        results.extend(validate(Path(run),log=Path(report['log']) if report.get('log') else None) for run in runs)
    a.output.write_text(json.dumps({'passed':True,'results':results},indent=2));print(json.dumps([{k:v for k,v in x.items() if k not in ['frame_pixel_statistics','adjacent_frame_mean_absolute_change','tracks']} for x in results],indent=2))
