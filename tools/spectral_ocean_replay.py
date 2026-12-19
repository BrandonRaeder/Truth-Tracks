"""Validate spectral model metadata and native per-shutter material bindings."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import struct

RENDERER_NAMES=('r.Water.SingleLayer.Reflection','r.Water.SingleLayer.DistanceFieldShadow','r.Water.SingleLayer.VSMFiltering',
                'r.Water.SingleLayerWater.SupportCloudShadow','r.VolumetricCloud.ShadowMap')


def micro_wavelengths(version=2):
    if version==1:return [.045*1.52**i for i in range(8)]
    assert version==2
    result=[]
    for i in range(8):
        for j in range(4):
            r=math.modf((4*i+j+1)*.4142135623730951+.29)[0]
            result.append(.045*1.52**(i+.25*(j-1.5)+.12*(r-.5)))
    return result


def micro_phases(time,version=2):
    result=[]
    for wavelength in micro_wavelengths(version):
        k=2*math.pi/wavelength;omega=math.sqrt(9.80665*k+.000074*k*k*k)
        result.append(struct.unpack('<f',struct.pack('<f',math.fmod(omega*time,2*math.pi)))[0])
    return result


def checked_micro_values(actual,time,version):
    wavelengths=micro_wavelengths(version);assert len(actual)==len(wavelengths)
    expected=micro_phases(time,version);maximum=0.
    for a,e,wavelength in zip(actual,expected,wavelengths,strict=True):
        assert math.isfinite(a) and abs(a)<=2*math.pi+5e-7
        k=2*math.pi/wavelength;omega=math.sqrt(9.80665*k+.000074*k*k*k)
        # Allow native/libm double roundoff at very long clocks, plus float
        # serialization precision. This is tiny at ordinary capture times.
        tolerance=max(3e-7,32*math.ulp(omega*time))
        error=abs(math.remainder(a-e,2*math.pi));assert error<tolerance,(time,error,tolerance)
        maximum=max(maximum,error)
    return maximum


def validate_ship_forcing(proof,fleet,directory=None):
    """Refuse legacy or stale ship motion, even if the water itself rendered."""
    ships=[actor for actor in fleet.get('actors',[]) if actor['class']=='ship']
    if not ships:
        assert proof['ship_forcing_integrated'] is False
        return dict(ships=0,files_verified=0)
    assert proof['version']==2 and proof['ship_forcing_integrated'] is True
    assert fleet.get('seakeeping_mode')=='spectral_pressure' and fleet.get('audit',{}).get('passed') is True
    ocean=fleet['ocean_forcing']
    assert ocean['model']==proof['model'] and ocean['spatial_sampling']==proof['spatial_sampling']
    assert ocean['ship_response']=='incident_pressure_hull_v1'
    for key in ['grid','wind_u10_mps','fetch_m','wind_from_deg','seed']:assert ocean[key]==proof[key],key
    files=0;balance_error=0
    def verified(relative,digest,json_document=True):
        nonlocal files
        assert re.fullmatch('[a-f0-9]{64}',digest)
        if directory is None:return None
        root=Path(directory).resolve();path=(root/relative).resolve()
        assert path.is_relative_to(root) and path.stat().st_size<=(1024*1024 if json_document else 64*1024*1024)
        payload=path.read_bytes();assert hashlib.sha256(payload).hexdigest()==digest
        files+=1;return json.loads(payload) if json_document else payload
    assert fleet['seakeeping_environment_file']=='seakeeping_environment.json'
    environment=verified(fleet['seakeeping_environment_file'],fleet['seakeeping_environment_sha256'])
    if environment is not None:
        assert environment['kind']=='truthtracks_spectral_seakeeping_environment_v1'
        assert environment['scene_sha256']==fleet['scene_sha256'] and environment['ocean_forcing']==ocean
    for actor in ships:
        if actor.get('seakeeping_mode')=='kinematic_planing_v1':
            # ocean dataset v2: prescribed planing path (tools/ship_manoeuvres_v2.py), no pressure force history to verify
            assert (actor.get('planing') or {}).get('model')=='kinematic_planing_v1' and re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}',actor['id'])
            continue
        assert actor.get('seakeeping_mode')=='spectral_pressure'
        response=actor['spectral_response'];assert response['model']=='incident_pressure_hull_v1'
        assert re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,63}',actor['id'])
        assert response['hull_file']==f"hydrodynamic_hulls/{response['hull_sha256']}.json"
        assert response['forcing_file']==f"spectral_response/{actor['id']}.json"
        verified(response['hull_file'],response['hull_sha256'])
        forcing=verified(response['forcing_file'],response['forcing_sha256'])
        if forcing is not None:
            assert forcing['model']==response['model'] and forcing['ocean_forcing']==ocean
            assert forcing['actor_id']==actor['id']
            assert forcing['hull_sha256']==response['hull_sha256'] and forcing['audit']['passed'] is True
            for key in ['Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h','Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanFluid.h',
                        'tools/ocean_fluid.cpp','tools/ocean_fluid.py','tools/spectral_seakeeping.py','tools/hydrodynamic_hull.py','tools/marine_dynamics.py']:
                assert re.fullmatch('[a-f0-9]{64}',forcing['source_sha256'][key])
            history=forcing['force_history'];assert history['file']==f"spectral_response/{actor['id']}.bin"
            assert history['columns']==13 and isinstance(history['rows'],int) and 2<=history['rows']<=432010
            assert history['fields']==['time_s','heave_m','roll_rad','pitch_rad','heave_velocity_mps','roll_rate_rad_s','pitch_rate_rad_s','heave_acceleration_mps2','roll_acceleration_rad_s2','pitch_acceleration_rad_s2','force_up_n','roll_moment_nm','pitch_moment_nm']
            assert fleet['sample_hz']==120 and history['rows']==round(fleet['clip_duration_s']*120)+1
            payload=verified(history['file'],history['sha256'],json_document=False);assert len(payload)==history['rows']*13*8
            inertia=forcing['effective_inertia_diagonal'];damping=forcing['damping_matrix_prior']
            assert len(inertia)==len(damping)==3 and all(math.isfinite(v) and v>0 for v in inertia)
            assert all(len(row)==3 and all(math.isfinite(v) for v in row) for row in damping)
            for index,row in enumerate(struct.iter_unpack('<13d',payload)):
                assert all(math.isfinite(v) for v in row) and abs(row[0]-index/120)<1e-9
                for dof in range(3):
                    inertial=inertia[dof]*row[7+dof];damped=sum(damping[dof][j]*row[4+j] for j in range(3))
                    load=row[10+dof];error=abs(inertial+damped-load)/max(1,abs(load),abs(inertial),abs(damped))
                    assert error<1e-8;balance_error=max(balance_error,error)
    return dict(ships=len(ships),files_verified=files,maximum_force_balance_relative_error=balance_error,
                scope='Parameter and immutable provenance binding for prepared incident-pressure hull clips; no claim of calibrated hydrodynamics or breaking-wave forces.')


def _validate_sample_segment(text,manifest,samples,directory=None):
    proof=manifest['spectral_ocean'];assert proof['version'] in [1,2] and proof['requested']
    if not proof['applied']:
        assert 'TRUTHTRACKS_SPECTRAL_OCEAN_SAMPLE' not in text
        return dict(passed=True,applied=False,sample_bindings=0)
    assert proof['model']==f"truthtracks_deep_water_jonswap_fft_v{proof['version']}"
    if proof['version']==2:
        assert proof['spatial_sampling']=='fft_nodes_iL_over_N_bilinear_periodic' and proof['uv_half_texel_correction'] is True
    grid=proof['grid'];assert isinstance(grid,int) and 64<=grid<=512 and not grid&(grid-1)
    assert 0<=proof['wind_u10_mps']<=35 and 100<=proof['fetch_m']<=1e6 and 0<=proof['wind_from_deg']<360
    assert isinstance(proof['seed'],int) and -(2**31)<=proof['seed']<2**31
    assert proof['lengths_m']==[47.3,211.7,947.9,4273.1]
    assert all(math.isfinite(proof[k]) and proof[k]>=0 for k in ['expected_represented_hs_m','realized_mode_energy_hs_m'])
    assert proof['phase_block_s']==32
    assert proof['photorealism_accepted'] is False
    ship_forcing=validate_ship_forcing(proof,manifest.get('fleet_provenance',{}),directory)
    ids=[];textures=None;geometry=proof.get('geometry_lod');geometry_flags={}
    appearance=proof.get('appearance');micro_version=appearance.get('micro_phase_version',1) if appearance else None
    assert micro_version is None or type(micro_version) is int and micro_version in [1,2]
    micro_count=8 if micro_version==2 else 2 if micro_version==1 else None;micro_error=0.
    if micro_version==2:
        assert appearance['micro_direction_bank']=='wind_spread_stratified_radial32_v2'
        assert appearance['micro_phase_vector_count']==8 and appearance['micro_mode_count']==32
        actual_wavelengths=appearance['micro_wavelengths_m'];expected_wavelengths=micro_wavelengths(2)
        assert len(actual_wavelengths)==32 and len(set(actual_wavelengths))==32
        assert all(math.isfinite(a) and abs(a-e)<1e-12 for a,e in zip(actual_wavelengths,expected_wavelengths,strict=True))
        assert math.isfinite(appearance['micro_phase_time_s'])
    elif micro_version==1:
        assert appearance.get('micro_direction_bank') in [None,'wind_spread_32_modes_v1']
        if 'micro_phase_vector_count' in appearance:assert appearance['micro_phase_vector_count']==2
        if 'micro_wavelengths_m' in appearance:
            assert len(appearance['micro_wavelengths_m'])==8
            assert all(abs(a-b)<1e-12 for a,b in zip(appearance['micro_wavelengths_m'],micro_wavelengths(1),strict=True))
    renderer=proof.get('renderer_controls');renderer_expected=None
    if renderer:
        assert renderer['version']==1 and set(renderer['values'])==set(RENDERER_NAMES)
        renderer_expected=[renderer['values'][name] for name in RENDERER_NAMES]
        assert all(type(v) is int for v in renderer_expected) and 0<=renderer_expected[0]<=3
        assert all(v in [0,1] for v in renderer_expected[1:])
    if geometry:
        assert geometry['model']=='vertex_incident_edge_lowpass_v1'
        assert geometry['full_source_field_unchanged'] is True
        assert isinstance(geometry['diagnostic_disabled'],bool)
    for material in proof['materials']:
        ids.append(material['id']);assert material['path'].endswith('_Spectral')
        if geometry:
            ready=material['geometry_spacing_ready'];assert isinstance(ready,bool)
            assert material['id'] in ['core_runtime','context_runtime','core_native']
            if material['id']=='core_native':assert ready is False
            expected=int(ready and not geometry['diagnostic_disabled'])
            assert material['geometry_lod_enabled']==expected
            geometry_flags[material['id']]=str(expected)
        fields=material['fields'];assert len(fields)==4
        if geometry:
            assert all(f['filter_readback']=='trilinear' and f['mips_enabled_readback'] is True and f['mip_generation_filter_readback']=='bilinear' and f['address_readback']=='wrap' for f in fields)
        assert [f['cascade'] for f in fields]==list(range(4)) and all(f['size']==grid for f in fields)
        names=[f['texture'] for f in fields];assert len(set(names))==4
        if micro_version==2:micro_error=max(micro_error,checked_micro_values(material['micro_phase_values'],appearance['micro_phase_time_s'],2))
        if textures is None:textures=names
        else:assert textures==names
    assert ids and len(ids)==len(set(ids))
    times={(int(row['frame']),int(row['temporal_sample'])):float(row['time_s']) for row in samples};assert len(times)==len(samples)
    records=re.findall(r'TRUTHTRACKS_SPECTRAL_OCEAN_SAMPLE frame=(\d+) sample=(\d+) time=([\d.]+) material=(\w+) effective_time=([\d.]+) textures=(\d+)(?: micro_phases=(\d+))?(?: geometry_lod=(\d+))?(?: micro_phase_values=([^\s]+))?(?: renderer_controls=([^\s]+))?',text)
    expected=Counter((f,s,m) for f,s in times for m in ids);actual=[];error=0
    for frame,sample,time,material,effective,count,micro,lod,micro_values,renderer_values in records:
        key=(int(frame),int(sample));assert key in times and material in ids and count=='4'
        assert abs(float(time)-times[key])<1e-10
        clock_error=abs(float(effective)-times[key]);assert clock_error<2e-6;error=max(error,clock_error)
        if appearance:assert micro==str(micro_count)
        if micro_version==2:
            assert micro_values;micro_error=max(micro_error,checked_micro_values([float(v) for v in micro_values.split(',')],float(time),2))
        elif micro_values:
            assert micro_version==1;micro_error=max(micro_error,checked_micro_values([float(v) for v in micro_values.split(',')],float(time),1))
        if renderer_expected is not None:
            assert renderer_values and [int(v) for v in renderer_values.split(',')]==renderer_expected
        else:assert not renderer_values
        if geometry:assert lod==geometry_flags[material]
        actual.append((*key,material))
    assert Counter(actual)==expected
    return dict(passed=True,applied=True,grid=grid,materials=ids,shutter_samples=len(samples),sample_bindings=len(records),maximum_clock_quantization_s=error,ship_forcing=ship_forcing,
                geometry_lod_flags=geometry_flags,micro_phase_version=micro_version,micro_phase_vector_count=micro_count,maximum_micro_phase_error_rad=micro_error,renderer_controls_verified=renderer_expected is not None,
                scope='Native actual texture bindings and submitted effective compute time at every shutter sample. Separate GPU field/mip validation covers the compute outputs.')


def _capture_segments(text):
    starts=list(re.finditer(r'TruthTracks: Recording to ([^\r\n]+)',text))
    if not starts:return []
    assert 'TRUTHTRACKS_SPECTRAL_OCEAN_SAMPLE' not in text[:starts[0].start()]
    names=set();groups=[]
    for index,start in enumerate(starts):
        body=text[start.start():starts[index+1].start() if index+1<len(starts) else len(text)]
        output=start.group(1).strip();name=output.replace('\\','/').rstrip('/').split('/')[-1]
        assert re.fullmatch(r'\d{8}T\d{6}_[0-9a-fA-F]{8}',name) and name.casefold() not in names
        names.add(name.casefold())
        completed=list(re.finditer(r'TRUTHTRACKS_IMAGES_FINISHED success=(\d+) frames=(\d+) expected=(\d+)',body))
        saved=list(re.finditer(r'TruthTracks: Dataset saved: (\d+)/(\d+) RGB frames, tracks and camera metadata in ([^\r\n]+)',body))
        truth=list(re.finditer(r'TRUTHTRACKS_RUN_FINISHED complete=(\d+) write_error=(\d+) frames=(\d+) targets=(\d+) output=([^\r\n]+)',body))
        assert len(completed)==len(saved)==len(truth)==1
        done=completed[0];image=saved[0];track=truth[0]
        frames=int(done.group(2));assert done.group(1)=='1' and frames>0 and frames==int(done.group(3))
        assert int(image.group(1))==int(image.group(2))==frames
        assert track.group(1)=='1' and track.group(2)=='0' and int(track.group(3))>0
        normalized=output.replace('\\','/').rstrip('/').casefold()
        assert image.group(3).strip().replace('\\','/').rstrip('/').casefold()==normalized
        assert track.group(5).strip().replace('\\','/').rstrip('/').casefold()==normalized
        assert track.end()<image.start()<done.start()
        assert 'TRUTHTRACKS_SPECTRAL_OCEAN_SAMPLE' not in body[:track.end()]
        assert 'TRUTHTRACKS_SPECTRAL_OCEAN_SAMPLE' not in body[image.start():]
        groups.append(dict(name=name,output=output,text=body,frames=frames))
    return groups


def _logged_output_matches(output,directory):
    normalized=output.replace('\\','/').rstrip('/')
    while normalized.startswith('../'):normalized=normalized[3:]
    aliases=[Path(directory).absolute()]
    # Runs may be reached through the approved C: junction or directly on D:.
    alias=Path(__file__).resolve().parents[1]/'Saved/Runs'/Path(directory).name
    if alias.exists() and alias.resolve()==Path(directory).resolve():aliases.append(alias)
    return any(path.as_posix().casefold()==normalized.casefold() or path.as_posix().casefold().endswith('/'+normalized.casefold()) for path in aliases)


def _spectral_snapshot(proof):
    keys=['version','requested','applied','model','grid','wind_u10_mps','fetch_m','wind_from_deg','seed',
          'spatial_sampling','uv_half_texel_correction','lengths_m','phase_block_s','appearance','geometry_lod','materials','renderer_controls']
    return {key:proof[key] for key in keys if key in proof}


def validate_samples(text,manifest,samples,directory=None):
    """Check every bounded capture in a repeated-export log, then select by run.

    A duplicate inside a capture remains an error. Completed captures are not
    collapsed by frame number: each has its own directory, manifest, samples,
    completion markers, and full set of field/micro-phase binding records.
    """
    groups=_capture_segments(text)
    if not groups:
        result=_validate_sample_segment(text,manifest,samples,directory)
        result['log_segmentation']='single_unmarked_segment'
        return result
    assert directory is not None or len(groups)==1,'A repeated capture log requires its recording directory'
    selected=Path(directory).name.casefold() if directory is not None else groups[0]['name'].casefold()
    assert sum(group['name'].casefold()==selected for group in groups)==1
    audits=[];result=None;snapshot=None
    for group in groups:
        chosen=group['name'].casefold()==selected
        folder=(Path(directory).parent/group['name']) if directory is not None else None
        if folder is not None:assert _logged_output_matches(group['output'],folder),'Log output does not identify the preserved recording directory'
        if chosen:recorded,shutters=manifest,samples
        else:
            assert folder is not None
            recorded=json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))
            with (folder/'image_samples.csv').open(encoding='utf-8-sig',newline='') as stream:shutters=list(csv.DictReader(stream))
        image=recorded['image_export']
        assert image['status']=='complete' and image['actual_frames']==image['expected_frames']==group['frames']
        assert {int(row['frame']) for row in shutters}==set(range(group['frames']))
        current=_spectral_snapshot(recorded['spectral_ocean'])
        if snapshot is None:snapshot=current
        else:assert current==snapshot,'Repeated exports changed their spectral field or appearance snapshot'
        audit=_validate_sample_segment(group['text'],recorded,shutters,folder)
        audits.append(dict(run=group['name'],frames=group['frames'],sample_bindings=audit['sample_bindings'],passed=audit['passed']))
        if chosen:result=audit
    assert result is not None
    result.update(log_segmentation='recording_directory_and_successful_completion_markers',selected_log_run=next(group['name'] for group in groups if group['name'].casefold()==selected),
                  log_runs_verified=len(groups),repeat_capture_audits=audits,spectral_snapshots_identical=True)
    return result


def validate_reflection_views(text,samples,expected):
    """Read final view settings; these are not a GPU pass-selection capture."""
    names=['frame','sample','reflection_method','gi_method','lumen_flag','ssr_flag','water_mode','lumen_allowed','lumen_screen_traces','ssr_quality']
    pattern='TRUTHTRACKS_WATER_REFLECTION_VIEW '+' '.join(name+r'=(-?\d+)' for name in names)
    records=[dict(zip(names,map(int,row))) for row in re.findall(pattern,text)]
    frames={int(row['frame']) for row in samples}
    output=[row for row in records if row['frame'] in frames]
    assert Counter((row['frame'],row['sample']) for row in output)==Counter((int(row['frame']),int(row['temporal_sample'])) for row in samples)
    for row in output:
        for name,value in expected.items():assert row[name]==value,(name,row[name],value)
    return dict(passed=True,output_view_records=len(output),non_output_view_records=len(records)-len(output),
                states=[dict(zip(names[2:],v)) for v in sorted({tuple(row[name] for name in names[2:]) for row in output})],
                scope='Actual final-view settings and console values; no claim that this alone proves which GPU reflection pass ran.')
