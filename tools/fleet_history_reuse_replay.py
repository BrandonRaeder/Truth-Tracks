"""MIT: verify preserved ship-cache ancestry without requiring today's sources.

Checks immutable recorded files, source-role cross-bindings and every ship's
13-double state bytes. Saved pressure-validation reports are bound evidence,
not an independently repeated ocean/pressure integration or GPU proof.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from fleet_replay import load

ROOT=Path(__file__).resolve().parents[1]
VERSION='truthtracks_verified_ship_history_reuse_v1'
MIB=1024**2
FORCE_FILES={'Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h',
    'Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanFluid.h','tools/ocean_fluid.cpp',
    'tools/ocean_fluid.py','tools/spectral_seakeeping.py','tools/hydrodynamic_hull.py',
    'tools/marine_dynamics.py','tools/marine_hull_profiles.py'}


def digest(payload):return hashlib.sha256(payload).hexdigest()


def sha(value):
    if not isinstance(value,str) or not re.fullmatch('[a-f0-9]{64}',value):raise ValueError('Invalid reuse SHA256')
    return value


def relative(value):
    if (not isinstance(value,str) or not 0<len(value)<=256 or '\\' in value or ':' in value or
        value.startswith('/') or any(part in ('','.','..') for part in value.split('/'))):raise ValueError('Unsafe reuse path')
    return value


def source_map(value,flat=False):
    if not isinstance(value,dict) or not 1<=len(value)<=64:raise ValueError('Invalid reuse source map')
    for name,h in value.items():
        relative(name);sha(h)
        if flat and ('/' in name or not name.endswith('.py')):raise ValueError('Invalid composition source name')
    return value


def current_sources(maps):
    combined={}
    for mapping,prefix in maps:
        for name,h in mapping.items():
            key=prefix+name
            if key in combined and combined[key]!=h:raise ValueError('Recorded source-role checksum conflict')
            combined[key]=h
    rows=[]
    for name,h in sorted(combined.items()):
        path=ROOT/name;available=path.is_file() and path.stat().st_size<=MIB
        rows.append(dict(file=name,current_available=available,current_sha256_matches=available and digest(path.read_bytes())==h))
    return dict(all_current_sources_match=all(row['current_sha256_matches'] for row in rows),files=rows,
        scope='Current workspace drift is reported only; recorded sources need not match a later workspace for historical replay acceptance.')


def validate(folder,manifest,values=None):
    folder=Path(folder).resolve();spec=manifest.get('fleet_provenance',manifest);reuse=spec.get('ship_history_reuse')
    if reuse is None:
        if (folder/'ship_cache_reuse.json').exists():raise ValueError('Undeclared ship reuse proof')
        return dict(applicable=False)
    if (reuse['version']!=VERSION or reuse['passed'] is not True or reuse['force_integration_reexecuted'] is not False or
        reuse['proof_file']!='ship_cache_reuse.json' or reuse['parent_manifest_file']!='ship_cache_parent/manifest.json'):
        raise ValueError('Invalid ship history reuse declaration')
    aggregate=0;verified={}
    def read(name,h,limit):
        nonlocal aggregate
        relative(name);sha(h);path=(folder/name).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or not 0<path.stat().st_size<=limit:raise ValueError('Missing/unsafe/oversized reuse file: '+name)
        payload=path.read_bytes()
        if digest(payload)!=h:raise ValueError('Reuse file checksum differs: '+name)
        if name not in verified:aggregate+=len(payload)
        if aggregate>1024*MIB:raise ValueError('Reuse aggregate budget exceeded')
        verified[name]=h;return payload
    raw=read(reuse['proof_file'],reuse['proof_sha256'],32*MIB);proof=json.loads(raw)
    if proof['version']!=VERSION or proof['passed'] is not True or proof['child_ship_samples_byte_identical'] is not True:
        raise ValueError('Invalid preserved reuse acceptance')
    if (proof['parent_manifest_sha256']!=reuse['parent_manifest_sha256'] or
        proof['current_catalog_sha256']!=spec['visual_catalog_sha256'] or proof['scene_sha256']!=spec['scene_sha256']):raise ValueError('Reuse parent/scene/catalog binding differs')
    composition=source_map(proof['composition_sources'],flat=True)
    if composition!=source_map(spec['generator_sources'],flat=True):raise ValueError('Composition source map differs from child generator provenance')
    recheck=source_map(proof['reverification_source_sha256'])
    parent_files=proof['parent_files']
    if not isinstance(parent_files,dict) or not 3<=len(parent_files)<=100:raise ValueError('Invalid reuse parent file map')
    for name,h in parent_files.items():relative(name);sha(h)
    if parent_files.get('manifest.json')!=reuse['parent_manifest_sha256'] or parent_files.get('fleet.bin')!=reuse['parent_binary_sha256']:
        raise ValueError('Parent manifest/binary map binding differs')
    parent=json.loads(read('ship_cache_parent/manifest.json',reuse['parent_manifest_sha256'],4*MIB))
    if ('ship_history_reuse' in parent or parent['binary_sha256']!=reuse['parent_binary_sha256'] or
        proof['parent_generator_sources']!=parent['generator_sources'] or parent['visual_catalog_sha256']!=proof['source_catalog_sha256']):raise ValueError('Original integrated parent provenance differs')
    for key in ['schema_version','seakeeping_mode','sample_hz','duration_s','clip_duration_s','scene_sha256','utc','static_water','seed','ocean_forcing','ship_fleet','ships','large_ships','seakeeping_environment_file','seakeeping_environment_sha256']:
        if parent[key]!=spec[key]:raise ValueError('Parent/child physical ship setting differs: '+key)
    ships=[a for a in spec['actors'] if a['class']=='ship'];ids=[a['id'] for a in ships]
    if not 1<=len(ships)<=32 or len(set(ids))!=len(ids) or spec['actors'][:len(ships)]!=ships or reuse['reused_ship_ids']!=ids:
        raise ValueError('Reused family actor identity/order differs')
    if parent['actors'][:len(ships)]!=ships:raise ValueError('Reused ship metadata differs from original parent')
    if len(proof['plans'])!=len(ships):raise ValueError('Replanned ship count differs')
    for key in ['independent_pressure_history','child_ship_history_validation']:
        if proof[key]['passed'] is not True:raise ValueError('Missing accepted pressure/history report')
    old_catalog=json.loads(read('ship_cache_parent/fleet_visuals.json',proof['source_catalog_sha256'],4*MIB))
    new_catalog=json.loads(read('fleet_visuals.json',spec['visual_catalog_sha256'],4*MIB))
    for ship in ships:
        if old_catalog['models'][ship['visual_model']]!=new_catalog['models'][ship['visual_model']]:raise ValueError('Historical/current selected ship record differs')
    expected={'manifest.json','fleet.bin',parent['seakeeping_environment_file']}
    environment=parent['seakeeping_environment_file']
    if environment!='seakeeping_environment.json' or parent_files.get(environment)!=parent['seakeeping_environment_sha256']:raise ValueError('Parent environment binding differs')
    read('ship_cache_parent/'+environment,parent_files[environment],131072)
    all_force_sources=None;history_files=0
    for ship,plan in zip(ships,proof['plans'],strict=True):
        if plan['actor_id']!=ship['id'] or plan['model_id']!=ship['visual_model'] or plan['force_sources_current'] is not True:raise ValueError('Replan actor identity differs')
        context=plan['context'];actual=digest(json.dumps(context,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
        if actual!=sha(plan['context_sha256']):raise ValueError('Typed serial context fingerprint differs')
        if (context['model_id']!=ship['visual_model'] or context['hz']!=spec['sample_hz'] or context['duration_s']!=spec['clip_duration_s'] or
            context['forcing']!=spec['ocean_forcing'] or context['visual_dimensions_m']!=[ship['length_m'],ship['beam_m']] or
            context['speed']!=ship['speed_command_mps'] or context['reserve']!=ship['vertical_motion_reserve_m'] or context['radius']!=ship['clearance_disc_radius_m']):raise ValueError('Saved serial context differs from physical ship settings')
        response=ship['spectral_response'];force_file=response['forcing_file'];hull_file=response['hull_file']
        if force_file!='spectral_response/'+ship['id']+'.json' or hull_file!='hydrodynamic_hulls/'+sha(response['hull_sha256'])+'.json':raise ValueError('Unexpected preserved ship force/hull path')
        force_raw=read('ship_cache_parent/'+force_file,response['forcing_sha256'],MIB);force=json.loads(force_raw)
        if read(force_file,response['forcing_sha256'],MIB)!=force_raw:raise ValueError('Child force proof bytes differ')
        read('ship_cache_parent/'+hull_file,response['hull_sha256'],MIB);read(hull_file,response['hull_sha256'],MIB)
        history=force['force_history'];history_file=history['file']
        if history_file!='spectral_response/'+ship['id']+'.bin':raise ValueError('Unexpected preserved ship history path')
        history_raw=read('ship_cache_parent/'+history_file,history['sha256'],64*MIB)
        if read(history_file,history['sha256'],64*MIB)!=history_raw:raise ValueError('Child force history bytes differ')
        for name,h in [(force_file,response['forcing_sha256']),(hull_file,response['hull_sha256']),(history_file,history['sha256'])]:
            if parent_files.get(name)!=h:raise ValueError('Parent file map differs from selected actor proof')
            expected.add(name)
        sources=source_map(force['source_sha256'])
        if set(sources)!=FORCE_FILES or any(recheck.get(name)!=h for name,h in sources.items()):raise ValueError('Historical force/reverification source roles differ')
        if all_force_sources is not None and all_force_sources!=sources:raise ValueError('Ships used inconsistent force kernels')
        all_force_sources=sources;history_files+=1
        if force['ocean_forcing']!=spec['ocean_forcing'] or context['warmup']!=force['warmup_s']:raise ValueError('Parent forcing/warmup differs')
    if 'fleet_visuals.json' in parent_files:
        if parent_files['fleet_visuals.json']!=proof['source_catalog_sha256']:raise ValueError('Parent catalog map differs')
        expected.add('fleet_visuals.json')
    if set(parent_files)!=expected:raise ValueError('Unexpected/missing parent snapshot file set')
    parent_raw=read('ship_cache_parent/fleet.bin',parent['binary_sha256'],512*MIB)
    parent_values,parent_step=load(folder/'ship_cache_parent/fleet.bin',parent['binary_sha256'])
    child_raw=read('fleet.bin',spec['binary_sha256'],512*MIB)
    child_values,child_step=load(folder/'fleet.bin',spec['binary_sha256'])
    if values is not None and not np.array_equal(values,child_values):raise ValueError('Caller fleet samples differ from preserved child')
    if parent_step!=child_step or len(parent_values)!=len(child_values) or child_values.shape[1]!=len(spec['actors']):raise ValueError('Parent/child replay layout differs')
    for index in range(len(ships)):
        if parent_values[:,index].astype('<f8').tobytes()!=child_values[:,index].astype('<f8').tobytes():raise ValueError('Reused ship state bytes differ from original parent')
    maps=[(composition,'tools/'),(recheck,''),(all_force_sources,'')]
    status=current_sources(maps)
    return dict(applicable=True,passed=True,ships=len(ships),rows=len(child_values),ship_state_bytes_verified=len(ships)*len(child_values)*104,
        parent_files=len(parent_files),verified_files=len(verified),verified_bytes=aggregate,
        parent_manifest_sha256=reuse['parent_manifest_sha256'],parent_binary_sha256=digest(parent_raw),child_binary_sha256=digest(child_raw),
        source_roles=status,force_history_files=history_files,
        scope='Preserved parent/child source-role and payload checksums, typed serial plans, identical ship metadata/force proofs/history files and every13-double ship state. Current workspace drift is reported without invalidating historical records. No new pressure integration, GPU reconstruction or measured physical calibration.')
