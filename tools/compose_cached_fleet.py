"""Original MIT: regenerate aircraft while strictly reusing verified ship clips.

Parent files are never modified. A fresh child contains unchanged ship samples,
proofs and histories, a hash-linked parent snapshot, and explicit current
composition/reverification provenance. It is not a new ship-force integration.
"""
import argparse
import copy
from dataclasses import asdict
import datetime as dt
import hashlib
import importlib.metadata
import json
from pathlib import Path
import struct
import tempfile
import time

import numpy as np

from fleet_ship_cache import ROOT,VERSION,audit_parent,bound_file,digest


def copied(source,destination,expected):
    data=Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Parent changed before copy: '+str(source))
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(data)


def current_sources(wind):
    files=['compose_cached_fleet.py','fleet_ship_cache.py','prepare_fleet.py','flight_dynamics.py',
           'fleet_assets.py','fleet_articulations.py','flight_profiles.py','flight_geometry.py',
           'marine_dynamics.py','spectral_seakeeping.py','hydrodynamic_hull.py','ocean_fluid.py',
           'prepare_scene.py','grade_roads.py','refine_terrain_surface.py','validate_spectral_pressure.py',
           'spectral_ocean_replay.py','fleet_replay.py']
    if wind:files+=['flight_wind.py','flight_wind_replay.py']
    return {name:digest(ROOT/'tools'/name) for name in files}


def publish_stage(stage,output,intended_parent):
    """Bounded Windows sharing/access retry for the final same-parent rename.

    Windows rename refuses an existing destination. Recheck both resolved
    paths and destination absence before every attempt; never replace/delete
    another output or retry unrelated filesystem errors.
    """
    stage=Path(stage);output=Path(output);parent=Path(intended_parent).resolve(strict=True)
    if not parent.is_relative_to((ROOT/'Saved').resolve()):
        raise ValueError('Publish parent must stay inside the intended Saved workspace')
    delays=(.1,.25,.5)
    for attempt in range(4):
        source=stage.resolve(strict=True);destination=output.resolve()
        if source.parent!=parent or destination.parent!=parent or source==destination or not source.is_dir():
            raise ValueError('Publish requires distinct resolved directories inside the intended same parent')
        if output.exists() or output.is_symlink():
            raise FileExistsError('A child appeared before publication; refusing to overwrite: '+str(output))
        try:
            source.rename(destination)
            return
        except PermissionError as error:
            if getattr(error,'winerror',None) not in (5,32,33) or attempt==3:
                raise
            time.sleep(delays[attempt])


def compose(parent,output,scene_path,aircraft=None,aircraft_model=None,aircraft_altitude_m=None,aircraft_wind=None):
    """All parent ships are retained; only the supported aircraft family changes."""
    from fleet_assets import resolve,validate_ship_membership
    from prepare_fleet import aircraft_states,samples_from_poses,HZ
    from flight_profiles import FILE as profile_file
    from validate_spectral_pressure import validate
    output=Path(output).resolve();parent=Path(parent).resolve();scene_path=Path(scene_path).resolve()
    if (not output.is_relative_to(ROOT/'Saved') or output.is_relative_to(parent) or parent.is_relative_to(output) or output.exists()):
        raise ValueError('Use a fresh child directory under Saved, separate from the immutable parent')
    sources=current_sources(aircraft_wind is not None)
    checked=audit_parent(parent,scene_path);original=checked['manifest'];scene=json.loads(scene_path.read_bytes())
    aircraft=original['aircraft'] if aircraft is None else aircraft
    ship_actors=[copy.deepcopy(a) for a in original['actors'] if a['class']=='ship']
    if type(aircraft) is not int or not 0<=aircraft<=32-len(ship_actors):raise ValueError('Composed fleet actor count exceeds1-32')
    aircraft_model=aircraft_model or original['requested_models'].get('aircraft') or 'Aircraft'
    if aircraft_altitude_m is None:aircraft_altitude_m=original.get('scenario_metadata',{}).get('aircraft_altitude_override_asl_m')
    wind_parameters=None;wind=None
    if aircraft_wind is not None:
        if not aircraft:raise ValueError('Aircraft wind requires at least one aircraft')
        from flight_wind import config
        wind_parameters=asdict(config(aircraft_wind));wind=dict(wind_parameters)
        wind['utc_epoch_s']=dt.datetime.fromisoformat(original['utc'].replace('Z','+00:00')).timestamp()
    actors=list(ship_actors);results=[checked['states'][:,index].copy() for index,a in enumerate(original['actors']) if a['class']=='ship']
    models={}
    if aircraft:
        visual,profile=resolve(checked['catalog'],aircraft_model,'aircraft')
        if profile['integration'] in ('rotorcraft_powered_v1','multirotor_powered_v1'):
            raise ValueError('Cached composition currently supports fixed-wing aircraft only; use full prepare_fleet for rotor/motor streams')
        for index in range(aircraft):
            poses,metadata=aircraft_states(scene,checked['times'],index,aircraft,checked['rng'],visual,profile,aircraft_altitude_m,wind)
            if '_motor_records' in metadata:raise ValueError('Motor replay requires full preparation, not this fixed-wing composer')
            xml=metadata.pop('_flight_model_xml');xml_sha=metadata['flight_model_xml_sha256'];pid=metadata['flight_profile_id']
            if hashlib.sha256(xml).hexdigest()!=xml_sha:raise ValueError('Aircraft model XML checksum mismatch')
            if pid in models and models[pid]['model_xml_sha256']!=xml_sha:raise ValueError('Conflicting aircraft model definitions')
            models[pid]=dict(profile_id=pid,profile=profile,model_xml_file='flight_models/'+xml_sha+'.xml',model_xml_sha256=xml_sha,xml=xml)
            actors.append({'id':f'aircraft_{index:04d}','class':'aircraft','visual_model':aircraft_model,'fleet_role':'aircraft',**metadata})
            results.append(samples_from_poses(poses))
    samples=np.stack(results,axis=1)
    if (not np.isfinite(samples).all() or 24+samples.nbytes>512*1024**2 or abs(samples[:,:,:2]).max()>100000 or
        abs(samples[:,:,2]).max()>20000 or np.linalg.norm(samples[:,:,3:6],axis=2).max()>1000):raise ValueError('Composed state bounds exceeded')
    manifest=copy.deepcopy(original)
    for key in ['motor_stream','aircraft_wind','flight_profile_library_file','flight_profile_library_sha256']:
        manifest.pop(key,None)
    manifest.update(binary_file=str(output/'fleet.bin'),actors=actors,aircraft=aircraft,flight_models=[],
        visual_catalog_sha256=checked['catalog_sha'],visual_catalog_file='data/assets/vehicles/fleet_catalog.json')
    manifest['requested_models']['aircraft']=aircraft_model if aircraft else None
    manifest.setdefault('scenario_metadata',{}).pop('aircraft_altitude_override_asl_m',None)
    if aircraft_altitude_m is not None and aircraft:manifest['scenario_metadata']['aircraft_altitude_override_asl_m']=float(aircraft_altitude_m)
    if wind_parameters is not None:manifest['aircraft_wind']=wind_parameters
    manifest['limitations'].append('Ship histories are immutable parent integrations accepted by explicit current replan/pressure/history gates, not freshly integrated by this composition. Aircraft wind, when enabled, is an uncalibrated finite-band scenario field; see each aircraft wind_environment limitations.')
    manifest['generator_sources']=dict(sources)
    manifest['backend_provenance']['installed_versions'].update({name:importlib.metadata.version(name) for name in ['numpy','scipy','shapely','jsbsim']})
    manifest['audit']=dict(passed=True,finite_samples=int(samples.shape[0]*samples.shape[1]),
        max_speed_mps=float(np.linalg.norm(samples[:,:,3:6],axis=2).max()),max_angular_speed_rad_s=float(np.linalg.norm(samples[:,:,10:13],axis=2).max()),
        minimum_quaternion_norm=float(np.linalg.norm(samples[:,:,6:10],axis=2).min()))
    validate_ship_membership(manifest,checked['catalog']['models'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cached_fleet_',dir=output.parent) as temporary:
        stage=Path(temporary)
        for relative,h in checked['files'].items():
            copied(parent/relative,stage/'ship_cache_parent'/relative,h)
            if relative.startswith(('spectral_response/','hydrodynamic_hulls/')) or relative==original['seakeeping_environment_file']:
                copied(parent/relative,stage/relative,h)
        (stage/'ship_cache_parent/fleet_visuals.json').write_bytes(checked['parent_catalog_bytes'])
        current_catalog=(ROOT/'data/assets/vehicles/fleet_catalog.json').read_bytes()
        if hashlib.sha256(current_catalog).hexdigest()!=checked['catalog_sha']:raise ValueError('Visual catalog changed during composition')
        (stage/'fleet_visuals.json').write_bytes(current_catalog)
        payload=struct.pack('<4sIIId',b'TTF1',1,len(actors),len(samples),1/HZ)+samples.astype('<f8').tobytes()
        (stage/'fleet.bin').write_bytes(payload);manifest['binary_sha256']=hashlib.sha256(payload).hexdigest()
        if aircraft:
            library=profile_file.read_bytes();(stage/'flight_profile_library.json').write_bytes(library)
            manifest.update(flight_profile_library_file='flight_profile_library.json',flight_profile_library_sha256=hashlib.sha256(library).hexdigest())
        for model in models.values():
            destination=stage/model['model_xml_file'];destination.parent.mkdir(exist_ok=True);destination.write_bytes(model.pop('xml'))
            manifest['flight_models'].append(model)
        if wind is not None:
            from flight_wind import preserve_aircraft_wind
            preserve_aircraft_wind(stage,actors)
            from flight_wind_replay import validate as validate_wind
            wind_check=validate_wind(stage,manifest,samples)
        else:wind_check=dict(enabled=False)
        # The validator's in-memory binary address is a location-only staging
        # override. Saved physical data, proofs and history hashes are unchanged.
        staged=copy.deepcopy(manifest);staged['binary_file']=str(stage/'fleet.bin')
        child_check=validate(stage,staged,pressure_probes=False)
        cache=checked['report'];cache.update(parent_directory=str(parent),parent_generator_sources=original['generator_sources'],
            composition_sources=sources,child_ship_history_validation=child_check,child_aircraft_wind_validation=wind_check,
            child_ship_samples_byte_identical=all(samples[:,i].astype('<f8').tobytes()==checked['states'][:,i].astype('<f8').tobytes() for i in range(len(ship_actors))))
        if not cache['child_ship_samples_byte_identical']:raise ValueError('Ship state bytes changed during composition')
        cache_bytes=(json.dumps(cache,indent=2,allow_nan=False)+'\n').encode();(stage/'ship_cache_reuse.json').write_bytes(cache_bytes)
        manifest['ship_history_reuse']=dict(version=VERSION,passed=True,force_integration_reexecuted=False,
            proof_file='ship_cache_reuse.json',proof_sha256=hashlib.sha256(cache_bytes).hexdigest(),
            parent_manifest_file='ship_cache_parent/manifest.json',parent_manifest_sha256=checked['files']['manifest.json'],
            parent_binary_sha256=original['binary_sha256'],reused_ship_ids=[a['id'] for a in ship_actors],
            scope='Immutable parent ship states/proofs/histories reused after strict current serial-plan, loading, geometry, planar, full-history and independent pressure checks; only aircraft were newly integrated.')
        if current_sources(wind is not None)!=sources:raise ValueError('Composition source changed while work was running')
        for relative,h in checked['files'].items():bound_file(parent,relative,h,512*1024**2)
        (stage/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (stage/'status.json').write_text(json.dumps(dict(status='complete',message='Verified immutable ship reuse and fresh aircraft integration'))+'\n')
        publish_stage(stage,output,output.parent)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True);parser.add_argument('--scene',type=Path,required=True)
    parser.add_argument('--output',type=Path);parser.add_argument('--audit-only',action='store_true');parser.add_argument('--report',type=Path)
    parser.add_argument('--aircraft',type=int);parser.add_argument('--aircraft-model');parser.add_argument('--aircraft-altitude',type=float)
    parser.add_argument('--aircraft-wind-config',type=Path,help='Strict flight_wind.WindConfig JSON; no ocean/ship forcing override')
    args=parser.parse_args()
    if args.audit_only:
        if args.output is not None or args.report is None:parser.error('--audit-only requires --report and no --output')
        result=audit_parent(args.parent,args.scene)['report']
        args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print(json.dumps(dict(passed=result['passed'],ships=len(result['plans']),report=str(args.report))))
    else:
        if args.output is None:parser.error('--output is required for composition')
        wind=json.loads(args.aircraft_wind_config.read_bytes()) if args.aircraft_wind_config else None
        result=compose(args.parent,args.output,args.scene,args.aircraft,args.aircraft_model,args.aircraft_altitude,wind)
        print(json.dumps(dict(passed=True,actors=len(result['actors']),ships=result['ships']+result['large_ships'],aircraft=result['aircraft'],output=str(args.output))))


if __name__=='__main__':main()
