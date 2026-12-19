"""Read and independently sample TTF1 for dataset acceptance checks."""
import hashlib
import json
import math
import re
import struct
import numpy as np
from fleet_articulations import validate_parts, rotor_parameters, articulation_id
from fleet_assets import CATALOG_BYTE_LIMIT,validate_ship_membership
from flight_geometry import validate_binding as validate_flight_geometry

def load(path,expected_hash=None):
    data=path.read_bytes()
    if expected_hash and hashlib.sha256(data).hexdigest()!=expected_hash:raise ValueError('Fleet replay checksum mismatch')
    if len(data)<24 or len(data)>512*1024**2:raise ValueError('Fleet binary size')
    magic,version,count,ticks,step=struct.unpack('<4sIIId',data[:24])
    if magic!=b'TTF1' or version!=1 or not 1<=count<=32 or not 2<=ticks<=432122 or not math.isfinite(step) or abs(step-1/120)>1e-14 or len(data)!=24+count*ticks*104:raise ValueError('Fleet replay header/length')
    values=np.frombuffer(data,dtype='<f8',offset=24).reshape(ticks,count,13)
    if not np.isfinite(values).all() or abs(np.linalg.norm(values[:,:,6:10],axis=2)-1).max()>1e-6:raise ValueError('Invalid fleet state')
    return values,step

def at(values,step,actor,time):
    if not math.isfinite(time) or time<0 or time>(len(values)-1)*step+1e-9:raise ValueError('Outside replay interval')
    f=min(time/step,len(values)-1);i=min(int(f),len(values)-2);u=f-i;a=values[i,actor];b=values[i+1,actor]
    result=a.copy()
    result[:3]=(2*u**3-3*u*u+1)*a[:3]+step*(u**3-2*u*u+u)*a[3:6]+(-2*u**3+3*u*u)*b[:3]+step*(u**3-u*u)*b[3:6]
    result[3:6]=((6*u*u-6*u)*a[:3]+step*(3*u*u-4*u+1)*a[3:6]+(-6*u*u+6*u)*b[:3]+step*(3*u*u-2*u)*b[3:6])/step
    q0=a[6:10];q1=b[6:10];dot=float(q0@q1)
    if dot<0:q1=-q1;dot=-dot
    if dot>.9995:q=q0*(1-u)+q1*u
    else:
        angle=math.acos(min(1,dot));q=(math.sin((1-u)*angle)*q0+math.sin(u*angle)*q1)/math.sin(angle)
    result[6:10]=q/np.linalg.norm(q);result[10:]=a[10:]*(1-u)+b[10:]*u
    return result

def validate_bindings(folder,manifest):
    """Compare preserved selection with the actual native component proof."""
    spec=manifest['fleet_provenance']
    if spec.get('schema_version') not in (2,3):
        if spec.get('schema_version')!=1:raise ValueError('Unsupported fleet schema')
        return {'schema':1,'legacy_inferred_models':True}
    raw=(folder/'fleet_visuals.json').read_bytes()
    if len(raw)>CATALOG_BYTE_LIMIT or hashlib.sha256(raw).hexdigest()!=spec['visual_catalog_sha256'] or spec['visual_catalog_sha256']!=manifest['fleet_visual_catalog_sha256']:raise ValueError('Fleet visual catalog checksum mismatch')
    models=json.loads(raw)['models'];membership=validate_ship_membership(spec,models)
    assignments={a['id']:a for a in manifest['fleet_visual_assignments']}
    if len(assignments)!=len(spec['actors']) or len(assignments)!=len(manifest['fleet_visual_assignments']):raise ValueError('Fleet visual assignment count')
    flight_models={};library=None
    if spec['flight_models']:
        from flight_profiles import FILE as profile_file
        if 'flight_profile_library_file' in spec:
            if spec['flight_profile_library_file']!='flight_profile_library.json':raise ValueError('Flight profile snapshot path')
            profile_file=folder/spec['flight_profile_library_file']
        raw_library=profile_file.read_bytes()
        if len(raw_library)>1024*1024 or hashlib.sha256(raw_library).hexdigest()!=spec['flight_profile_library_sha256']:raise ValueError('Flight profile library checksum mismatch')
        library=json.loads(raw_library)
        if not isinstance(library.get('profiles'),dict) or not 1<=len(library['profiles'])<=512:raise ValueError('Flight profile registry count')
    for item in spec['flight_models']:
        sha=item['model_xml_sha256'];relative=item['model_xml_file'];profile=item['profile'];pid=item['profile_id']
        if not re.fullmatch('[0-9a-f]{64}',sha) or relative!='flight_models/'+sha+'.xml':raise ValueError('Flight XML snapshot path')
        data=(folder/relative).read_bytes()
        if len(data)>65536 or hashlib.sha256(data).hexdigest()!=sha:raise ValueError('Flight XML checksum mismatch')
        if pid in flight_models or profile['id']!=pid or profile['library_sha256']!=spec['flight_profile_library_sha256']:raise ValueError('Flight profile identity mismatch')
        from flight_profiles import validate as validate_profile
        expected=dict(library['profiles'][pid],id=pid,library_sha256=spec['flight_profile_library_sha256'])
        if profile!=expected:raise ValueError('Flight profile differs from preserved library')
        validate_profile(profile);flight_models[pid]=item
    propellers={};used_profiles=set();roles={}
    for actor in spec['actors']:
        model_id=actor['visual_model'];model=models[model_id];assignment=assignments[actor['id']]
        selected=(membership[actor['id']]['model_id'] if membership is not None and actor['class']=='ship' else spec['requested_models'][model['fleet_role']])
        if not model['geometry_ready'] or not model['playback_ready'] or model['class_name']!=actor['class'] or selected!=model_id or assignment['model_id']!=model_id:raise ValueError('Fleet model selection mismatch')
        low=.1 if actor['class']=='aircraft' else 2;high=300 if actor['class']=='aircraft' else 450
        if type(actor.get('length_m')) not in (int,float) or not low<=actor['length_m']<=high:raise ValueError('Fleet actor length outside class bounds')
        roles[model['fleet_role']]=roles.get(model['fleet_role'],0)+1
        if assignment['root_scale']!=[1,1,1]:raise ValueError('Fleet mesh was scaled at runtime')
        for field in ['length_m','beam_m','height_m']+(['draft_m'] if actor['class']=='ship' else []):
            if not math.isfinite(actor[field]) or abs(actor[field]-model[field])>1e-6:raise ValueError('Fleet model dimensions mismatch')
        if any(abs(assignment[k]-actor[k])>1e-6 for k in ['length_m','beam_m']):raise ValueError('Native fleet dimensions mismatch')
        parts={part['name']:part for part in assignment['parts']}
        if len(parts)!=len(assignment['parts']) or set(parts)!=set(model['parts']):raise ValueError('Native fleet part layout mismatch')
        for name,part in parts.items():
            declared=model['parts'][name]
            if part['mesh_path'].split('.')[0]!=declared['path'].split('.')[0]:raise ValueError('Native fleet mesh selection mismatch')
            for key,tolerance in [('position_flu_m',1e-9),('bounds_origin_cm',.1),('bounds_extent_cm',.1)]:
                values=np.asarray(part[key]);expected=np.asarray(declared[key])
                if values.shape!=(3,) or not np.isfinite(values).all() or abs(values-expected).max()>tolerance:raise ValueError('Native fleet mesh frame or bounds mismatch')
        validate_parts(model['parts'], actor['class']=='aircraft')
        if bool(assignment['propeller_active'])!=(len(parts)>1):raise ValueError('Unexpected native propeller')
        for name,part in model['parts'].items():
            if name=='Body':continue
            axis,rpm,phase=rotor_parameters(part, legacy=name=='Propeller')
            key=articulation_id(actor['id'],name)
            if key in propellers:raise ValueError('Duplicate articulation identity')
            propellers[key]=dict(parent_id=actor['id'],part_name=name,axis_flu=axis,rpm=rpm,phase_rad=phase,pivot_flu_m=part['position_flu_m'])
        if actor['class']=='aircraft':
            pid=actor['flight_profile_id'];item=flight_models[pid];profile=actor['flight_profile']
            if pid!=model['trajectory_profile'] or profile!=item['profile'] or actor['flight_model_xml_sha256']!=item['model_xml_sha256']:raise ValueError('Aircraft profile binding mismatch')
            validate_flight_geometry(profile,model)
            used_profiles.add(pid)
    articulations=manifest['fleet_articulations']
    from motor_replay import load_manifest as load_motors
    motor_replay=load_motors(folder,spec)
    motor_bindings={(r['actor_id'],r['part_name']):r['track_index'] for r in spec.get('motor_stream',{}).get('bindings',[])}
    if used_profiles!=set(flight_models) or set(propellers)!={a['id'] for a in articulations} or len(propellers)!=len(articulations):raise ValueError('Unused flight model or unexpected articulation')
    for actual in articulations:
        expected=propellers[actual['id']];legacy=expected['part_name']=='Propeller'
        if actual.get('parent_id')!=expected['parent_id'] or actual.get('part_name','Propeller' if legacy else None)!=expected['part_name']:raise ValueError('Articulation parent/part mismatch')
        axis,rpm,phase=rotor_parameters(dict(axis_flu=actual.get('axis_flu',[1,0,0] if legacy else None),spin_rpm=actual.get('rpm'),phase_rad=actual.get('phase_rad',0)))
        if axis!=expected['axis_flu'] or rpm!=expected['rpm'] or phase!=expected['phase_rad']:raise ValueError('Articulation axis/RPM/phase differs from catalog')
        key=(expected['parent_id'],expected['part_name'])
        if key in motor_bindings:
            if actual.get('motion_source')!='motor_stream' or actual.get('motor_track_index')!=motor_bindings[key] or axis!=[0,0,1]:raise ValueError('Dynamic motor articulation not bound to actual stream')
        elif actual.get('motion_source','constant_rpm')!='constant_rpm' or 'motor_track_index' in actual:raise ValueError('Unexpected dynamic motor articulation')
        pivot=np.asarray(actual.get('pivot_flu_m'),dtype=float)
        if pivot.shape!=(3,) or not np.isfinite(pivot).all() or abs(pivot-expected['pivot_flu_m']).max()>1e-9:raise ValueError('Articulation pivot differs from catalog')
    if any(roles.get(role,0)!=spec[key] for role,key in [('boat','ships'),('large_ship','large_ships'),('aircraft','aircraft')]):raise ValueError('Fleet role counts mismatch')
    return {'schema':spec['schema_version'],'models':sorted({a['visual_model'] for a in spec['actors']}),'flight_profiles':sorted(used_profiles),'propellers':len(propellers),'motor_tracks':len(motor_bindings),'actual_native_meshes_verified':True}

def validate_run(folder,manifest,tracks):
    import csv
    spec=manifest['fleet_provenance'];values,step=load(folder/'fleet.bin',spec['binary_sha256'])
    bindings=validate_bindings(folder,manifest)
    actors={actor['id']:(i,actor) for i,actor in enumerate(spec['actors'])}
    if values.shape[1]!=len(actors):raise ValueError('Fleet actor count mismatch')
    fleet=[row for row in tracks if row['class']!='car']
    with (folder/'fleet_poses.csv').open(encoding='utf-8-sig',newline='') as stream:poses=list(csv.DictReader(stream))
    if len(poses)!=len(fleet):raise ValueError('Fleet pose/track counts differ')
    for row,pose in zip(fleet,poses):
        if any(row[k]!=pose[k] for k in ('target_id','frame','time_s')):raise ValueError('Fleet pose identity/time mismatch')
        i,actor=actors[row['target_id']]
        if row['class']!=actor['class']:raise ValueError('Fleet class mismatch')
        # Native records at frame/sample_hz, then prints nine decimal places.
        # Reconstruct that exact clock: at 120 m/s the printed timestamp alone
        # introduces up to 60 nm of position error, exceeding the pose tolerance.
        time=int(row['frame'])/manifest['sample_hz']
        if abs(float(row['time_s'])-time)>5.01e-10:raise ValueError('Fleet track clock differs from exact frame time')
        expected=at(values,step,i,time)
        p=np.array([float(row[k+'_m']) for k in ('east','north','up')]);v=np.array([float(row['velocity_'+k+'_mps']) for k in ('east','north','up')])
        pp=np.array([float(pose[k+'_m']) for k in ('east','north','up')]);q=np.array([float(pose[k]) for k in ('qx','qy','qz','qw')]);w=np.array([float(pose['angular_'+k+'_rad_s']) for k in ('east','north','up')])
        if not all(np.isfinite(x).all() for x in (p,v,pp,q,w)) or abs(p-expected[:3]).max()>1e-6 or abs(pp-expected[:3]).max()>2e-8 or abs(v-expected[3:6]).max()>1e-6 or abs(w-expected[10:]).max()>2e-8 or abs(q-expected[6:10]).max()>2e-10:raise ValueError('Fleet track/pose differs from preserved replay')
    result={'actors':len(actors),'samples':len(fleet),'bindings':bindings,'passed':True}
    from flight_wind_replay import validate as validate_aircraft_wind
    result['aircraft_wind']=validate_aircraft_wind(folder,spec,values)
    if spec.get('seakeeping_mode')=='bem_linear' and spec['ships']+spec['large_ships']:
        if spec.get('seakeeping_environment_file')!='seakeeping_environment.json':raise ValueError('Invalid seakeeping environment snapshot path')
        from validate_seakeeping_clip import validate as validate_seakeeping
        result['seakeeping']=validate_seakeeping(folder,folder/spec['seakeeping_environment_file'],manifest)
    elif spec.get('seakeeping_mode')=='spectral_pressure' and spec['ships']+spec['large_ships']:
        from validate_spectral_pressure import validate as validate_spectral_pressure
        result['seakeeping']=validate_spectral_pressure(folder,manifest)
    return result
