"""Check recorded native cloud phase/binding/history policy at shutter times.

This verifies saved settings and submitted native parameters independently of
the cloud density evaluator. It is not a radiometric, microphysics or GPU
image-determinism certification.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import struct

PERIODS=(32768.,4096.,512.)


def hash32(value):
    value&=0xffffffff;value^=value>>16;value=(value*0x7feb352d)&0xffffffff
    value^=value>>15;value=(value*0x846ca68b)&0xffffffff;return value^(value>>16)


def phases(proof,time,latitude,longitude):
    lat=math.radians(latitude);lon=math.radians(longitude);radius=6371000.
    anchor=(radius*math.cos(lat)*math.cos(lon),radius*math.cos(lat)*math.sin(lon),radius*math.sin(lat)+proof['origin_altitude_asl_m'])
    direction=math.radians(proof['wind_from_deg_true']);velocity=(-proof['wind_mps']*math.sin(direction),-proof['wind_mps']*math.cos(direction),0.)
    result=[]
    for band,period in enumerate(PERIODS):
        for axis in range(3):
            key=(proof['seed']&0xffffffff)^hash32((band*3+axis)*0x9e3779b9+0xa511e9b3)
            offset=(hash32(key)+.5)/4294967296.
            a,v=anchor,velocity
            diagnostic=proof.get('lattice_diagnostic')
            if diagnostic is not None and diagnostic['orientation']==1 and band>0:
                # Independently reconstruct Rz23 Ry37 Rx19 from angles rather than stored matrix.
                z,y,x=map(math.radians,(23.,37.,19.));cz,sz,cy,sy,cx,sx=math.cos(z),math.sin(z),math.cos(y),math.sin(y),math.cos(x),math.sin(x)
                matrix=((cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx),(sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx),(-sy,cy*sx,cy*cx))
                a=tuple(sum(r[j]*anchor[j] for j in range(3)) for r in matrix);v=tuple(sum(r[j]*velocity[j] for j in range(3)) for r in matrix)
            value=(a[axis]-v[axis]*time)/period+offset;value-=math.floor(value)
            value=struct.unpack('<f',struct.pack('<f',value))[0]
            result.append(0. if value>=1 else value)
    return result


def fiber_direction(wind_from_deg):
    """Independent re-derivation of truthcloud::fiber_direction (V2 cirrus fibre axis index)."""
    enu=(450.-(wind_from_deg+180.)%360.)%180.
    angles=[math.degrees(math.atan2(b,a))%180. for a,b in [(1,0),(2,1),(1,1),(1,2),(0,1),(-1,2),(-1,1),(-2,1)]]
    errors=[min(abs(enu-x),180.-abs(enu-x)) for x in angles];return errors.index(min(errors))


def checked_json(folder,relative,digest):
    assert relative=='cloud_material_spec.json' and re.fullmatch('[a-f0-9]{64}',digest)
    payload=(folder/relative).read_bytes();assert 0<len(payload)<=131072 and hashlib.sha256(payload).hexdigest()==digest
    return json.loads(payload)


def validate_renderer_ownership(manifest):
    sources=manifest.get('clouds',{}).get('native_source_sha256',{})
    files={'Source/TruthTracks/TruthAtmosphereGameOverrides.h','Source/TruthTracks/TruthAtmosphereGameOverrides.cpp'}
    if not files.intersection(sources) and 'atmosphere_pipeline' not in manifest:return dict(applicable=False,reason='Earlier native recording predates explicit nested MRQ ownership proof')
    if files.intersection(sources):assert files<=set(sources)
    pipeline=manifest['atmosphere_pipeline']
    assert pipeline['version']==1 and pipeline['model']=='truthtracks_owned_mrq_atmosphere_guard_v1'
    assert pipeline['setup_readback_valid'] is True and pipeline['teardown_completed'] is True and pipeline['teardown_readback_valid'] is True
    expected={'r.VolumetricRenderTarget':0.,'r.VolumetricCloud.ShadowMap.TemporalFiltering.NewFrameWeight':1.,'r.SkyLight.RealTimeReflectionCapture.TimeSlice':0.} if manifest.get('clouds',{}).get('enabled') else {}
    if manifest.get('fog_layer',{}).get('enabled'):expected['r.VolumetricFog.TemporalReprojection']=0.
    diagnostic=manifest.get('clouds',{}).get('sampling_diagnostic')
    if diagnostic is not None:
        maximum=diagnostic['requested_primary_max'];assert type(maximum) is int and maximum in (192,768)
        expected.update({'r.VolumetricCloud.ViewRaySampleMaxCount':maximum,'r.VolumetricCloud.DistanceToSampleMaxCount':15.,
            'r.VolumetricCloud.SampleMinCount':2.,'r.VolumetricCloud.StepSizeOnZeroConservativeDensity':1.})

    restoration=manifest['atmosphere_restore'] if expected else manifest.get('atmosphere_restore',dict(version=1,passed=True,cvars=[]))
    assert restoration['version']==1 and restoration['passed'] is True
    job={row['name']:row for row in pipeline['cvars']};outer={row['name']:row for row in restoration['cvars']}
    assert set(job)==set(outer)==set(expected) and len(job)==len(pipeline['cvars']) and len(outer)==len(restoration['cvars'])
    temp=0x0f000000;console=0x10000000;external=0
    equal=lambda a,b:math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b))<1e-6
    for name,value in expected.items():
        j=job[name];o=outer[name]
        assert equal(j['outer_value'],value) and j['outer_priority'] in (temp,console)
        assert j['job_owned_priority']==j['applied_priority']==console and equal(j['applied_value'],value)
        assert equal(j['after_super_setup_value'],1. if name=='r.VolumetricRenderTarget' else value)
        if j.get('external_change_preserved'):
            assert equal(j['restored_value'],j['external_value']) and j['restored_priority']==j['external_priority'];external+=1
        else:
            assert j['restored_to_outer'] is True and equal(j['after_super_teardown_value'],value) and j['after_super_teardown_priority']==console
            assert equal(j['restored_value'],value) and j['restored_priority']==j['outer_priority']
        assert o['owned_priority']==j['outer_priority']
        if o.get('external_change_detected'):
            assert o['external_change_preserved'] is True and equal(o['actual_value'],o['external_value']) and o['actual_priority']==o['external_priority'];external+=1
        else:
            assert o['restored_to_baseline'] is True and equal(o['actual_value'],o['baseline_value']) and o['actual_priority']==o['baseline_priority']
    return dict(applicable=True,passed=True,job_cvars=len(job),outer_cvars=len(outer),external_changes_preserved=external,
        scope='Actual boundary readbacks prove engine overrides unwind into the owned job guard, the guard into the outer policy, and the outer policy into the saved baseline, or explicitly preserved external changes.')


def validate_sky_ambient_occlusion(proof,rows):
    ao=proof.get('sky_ambient_occlusion')
    if ao is None:
        assert all('sky_cloud_ao_enabled' not in row and 'sky_cloud_ao_lights' not in row for row in rows)
        return dict(applicable=False,reason='Earlier recording predates explicit sky-cloud ambient occlusion proof')
    assert ao['version']==1 and ao['readback_valid'] is True
    assert isinstance(ao['enabled'],bool) and isinstance(ao['diagnostic_disabled'],bool)
    assert ao['enabled']==(not ao['diagnostic_disabled'])
    assert isinstance(ao['renderer_cvar'],int) and (not ao['enabled'] or ao['renderer_cvar']>0)
    lights=ao['skylights'];assert 1<=len(lights)<=16
    assert len({light['component'] for light in lights})==len(lights)
    for light in lights:
        assert isinstance(light['component'],str) and light['component']
        assert light['enabled'] is ao['enabled'] and light['realtime_capture'] is True
        # Installed UE5.8.3 SkyLightComponent constructor defaults; strength1
        # is the explicit integration policy, not a fitted brightness control.
        for key,value in [('strength',1.),('extent_km',150.),('resolution_scale',1.),('aperture_scale',.05)]:
            assert math.isfinite(light[key]) and abs(light[key]-value)<1e-7
    for row in rows:
        assert row['sky_cloud_ao_enabled']==str(int(ao['enabled']))
        assert row['sky_cloud_ao_lights']==str(len(lights))
    return dict(applicable=True,passed=True,enabled=ao['enabled'],skylights=len(lights),
        scope='Actual registered skylight/CVar settings and per-shutter native checks; GPU shadow/ambient radiometry remains separate.')


def validate(folder,manifest,image_samples):
    proof=manifest.get('clouds')
    if proof is None:return dict(applicable=False,reason='Earlier recording has no explicit cloud provenance')
    assert proof['version']==1 and isinstance(proof['enabled'],bool) and proof['photorealism_accepted'] is False
    density_model=proof.get('density_model',1);assert density_model in (1,2,3,4)
    assert isinstance(proof['preset'],int) and 0<=proof['preset']<=(7 if density_model>=2 else 4) and proof['enabled']==(proof['preset']>0)
    if not proof['enabled']:
        assert 'sample_file' not in proof
        return dict(applicable=False,enabled=False,preset=0,renderer_ownership=validate_renderer_ownership(manifest))
    folder=Path(folder)
    diagnostic=proof.get('sampling_diagnostic')
    expected_material='/Game/Materials/M_TruthClouds.M_TruthClouds'
    expected_package='Content/Materials/M_TruthClouds.uasset'
    if diagnostic is not None:
        assert diagnostic['version']==1 and diagnostic['model']=='fixed_primary_filter_sampling_v1'
        maximum=diagnostic['requested_primary_max'];assert type(maximum) is int and maximum in (192,768)
        assert diagnostic['fixed_filter_step_m']==78.125 and diagnostic['primary_component_scale']==maximum/96.
        assert proof['effective_view_sample_scale']==maximum/96.
        expected_material='/Game/Materials/Diagnostics/M_TruthCloudSamplingV1.M_TruthCloudSamplingV1'
        expected_package='Content/Materials/Diagnostics/M_TruthCloudSamplingV1.uasset'
    lattice=proof.get('lattice_diagnostic')
    if lattice is not None:
        assert diagnostic is not None and maximum==768 and proof['preset']==1
        assert lattice['version']==1 and lattice['model']=='shape_erosion_orthonormal_lattice_v1'
        orientation=lattice['orientation'];assert type(orientation) is int and orientation in (0,1)
        assert lattice['phase_model']=='unwrapped_anchor_and_wind_then_wrap_v1'
        z,y,x=map(math.radians,(23.,37.,19.));cz,sz,cy,sy,cx,sx=math.cos(z),math.sin(z),math.cos(y),math.sin(y),math.cos(x),math.sin(x)
        matrix=((cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx),(sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx),(-sy,cy*sx,cy*cx)) if orientation else ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
        assert len(lattice['rotation_enu'])==3 and all(len(r)==3 for r in lattice['rotation_enu'])
        assert all(abs(a-b)<1e-15 for r,s in zip(lattice['rotation_enu'],matrix) for a,b in zip(r,s))
        expected_material='/Game/Materials/Diagnostics/M_TruthCloudLatticeV1.M_TruthCloudLatticeV1'
        expected_package='Content/Materials/Diagnostics/M_TruthCloudLatticeV1.uasset'
    weather_depth=proof.get('weather_depth_diagnostic')
    if weather_depth is not None:
        assert diagnostic is not None and maximum==768 and proof['preset']==1 and lattice is None
        assert weather_depth['version']==1 and weather_depth['model']=='altitude_sheared_weather_domain_v1'
        weather_mode=weather_depth['mode'];assert type(weather_mode) is int and weather_mode in (0,1)
        assert weather_depth['height_anchor']=='main_cloud_base_asl_m'
        assert weather_depth['shear_east_north_m_per_m']==([1.5,.75] if weather_mode else [0.,0.])
        assert weather_depth['actual_main_base_asl_m']==struct.unpack('<f',struct.pack('<f',proof['base_altitude_asl_m']))[0]
        assert math.isfinite(weather_depth['actual_origin_asl_m']) and abs(weather_depth['actual_origin_asl_m']-proof['origin_altitude_asl_m'])<1e-8
        expected_material='/Game/Materials/Diagnostics/M_TruthCloudWeatherDepthV1.M_TruthCloudWeatherDepthV1'
        expected_package='Content/Materials/Diagnostics/M_TruthCloudWeatherDepthV1.uasset'
    volume_weather=proof.get('volume_weather_diagnostic')
    if volume_weather is not None:
        assert diagnostic is not None and maximum==768 and proof['preset']==1 and lattice is None and weather_depth is None
        assert volume_weather['version']==1 and volume_weather['model']=='shape128_g_broad_volume_weather_v1'
        volume_mode=volume_weather['mode'];assert type(volume_mode) is int and volume_mode in (0,1)
        assert volume_weather['texture_parameter']=='CloudShapeNoise128' and volume_weather['channel']=='g' and volume_weather['period_m']==32768. and volume_weather['explicit_lod']==0
        assert volume_weather['actual_main_base_asl_m']==struct.unpack('<f',struct.pack('<f',proof['base_altitude_asl_m']))[0]
        assert math.isfinite(volume_weather['actual_origin_asl_m']) and abs(volume_weather['actual_origin_asl_m']-proof['origin_altitude_asl_m'])<1e-8
        expected_material='/Game/Materials/Diagnostics/M_TruthCloudVolumeWeatherV1.M_TruthCloudVolumeWeatherV1'
        expected_package='Content/Materials/Diagnostics/M_TruthCloudVolumeWeatherV1.uasset'
    if density_model>=2:
        assert diagnostic is None and lattice is None and weather_depth is None and volume_weather is None,'Diagnostics are V1-only'
        version=f'V{density_model}'
        expected_material=f'/Game/Materials/M_TruthClouds{version}.M_TruthClouds{version}';expected_package=f'Content/Materials/M_TruthClouds{version}.uasset'
        assert proof['model']==f'truthtracks_native_procedural_cloud_v{density_model}' and proof['material']==expected_material
        assert type(proof['cirrus_fiber_direction']) in (int,float) and proof['cirrus_fiber_direction']==fiber_direction(proof['wind_from_deg_true'])
    else:assert proof['model']=='truthtracks_native_procedural_cloud_v1' and proof['material']==expected_material
    assert isinstance(proof['quality'],int) and 0<=proof['quality']<=2 and isinstance(proof['seed'],int) and -(2**31)<=proof['seed']<2**31
    assert proof['noise_periods_m']==list(PERIODS)
    for key,low,high in [('coverage',0,1),('base_altitude_asl_m',0,20000),('thickness_m',100,20000),('extinction_per_m',0,.15),
                         ('wind_mps',0,100),('wind_from_deg_true',0,360),('origin_altitude_asl_m',-1500,12000),('planet_radius_km',6000,7000),
                         ('cirrus_coverage',0,1),('cirrus_base_asl_m',1000,24000),('cirrus_thickness_m',100,10000)]:
        value=proof[key];assert math.isfinite(value) and low<=value<=high,key
    spec=checked_json(folder,proof['spec_file'],proof['spec_sha256']);assert spec==proof['spec'] and spec['passed'] is True
    assert spec['material']['path']==proof['material'] and spec['material']['file']==expected_package
    assert re.fullmatch('[a-f0-9]{64}',spec['material']['sha256'])
    if diagnostic is not None:
        assert spec['sampling_diagnostic']==dict(version=1,model='fixed_primary_filter_sampling_v1',filter_step_m=78.125)
        expected_sampling={'r.VolumetricCloud.ViewRaySampleMaxCount':maximum,'r.VolumetricCloud.DistanceToSampleMaxCount':15.,
            'r.VolumetricCloud.SampleMinCount':2.,'r.VolumetricCloud.StepSizeOnZeroConservativeDensity':1.}
        assert diagnostic['sample_clamp_owned'] is False
        clamp=diagnostic['renderer_cvars']['r.VolumetricCloud.SampleClampCount'];assert type(clamp) is int and clamp>=maximum
        expected_sampling['r.VolumetricCloud.SampleClampCount']=clamp
        assert diagnostic['renderer_cvars']==expected_sampling

    if lattice is not None:
        assert spec['lattice_diagnostic']==dict(version=1,model='shape_erosion_orthonormal_lattice_v1',rotation_degrees_zyx=[23.,37.,19.])
    else:assert 'lattice_diagnostic' not in spec,'Undeclared lattice material cannot be accepted as canonical'

    if weather_depth is not None:
        assert spec['weather_depth_diagnostic']==dict(version=1,model='altitude_sheared_weather_domain_v1',shear_east_north_m_per_m=[1.5,.75],height_anchor='main_cloud_base_asl_m')
    else:assert 'weather_depth_diagnostic' not in spec,'Undeclared weather-depth material'

    if volume_weather is not None:
        actual=spec['volume_weather_diagnostic']
        assert actual['version']==1 and actual['model']=='shape128_g_broad_volume_weather_v1' and actual['texture_parameter']=='CloudShapeNoise128' and actual['channel']=='g' and actual['period_m']==32768. and actual['explicit_lod']==0
        assert actual['mapping']=='empirical_piecewise_linear_11_quantiles_v1'
        assert actual['input_knots']==[0.0741862794308976, 0.25023156617627, 0.3306668192244594, 0.40770340316793235, 0.47802628717057455, 0.5544003125743445, 0.6334505576633962, 0.7110163782446854, 0.7996213022632722, 0.8807101822232655, 0.9725493250280148] and actual['output_knots']==[0.0, 0.0, 0.11529281377330015, 0.21956825728987242, 0.32098756451436494, 0.4483149364976466, 0.5784526213621786, 0.6919246035367327, 0.800261058713364, 0.914593975245309, 1.0]
    else:assert 'volume_weather_diagnostic' not in spec,'Undeclared volume-weather material'

    textures={row['parameter']:row for row in proof['textures']};assert len(textures)==len(proof['textures'])==2
    assert set(textures)==set(spec['textures'])=={'CloudShapeNoise128','CloudErosionNoise32'}
    for name,size in [('CloudShapeNoise128',128),('CloudErosionNoise32',32)]:
        actual=textures[name];declared=spec['textures'][name]
        assert actual['path']==declared['path'] and actual['dimensions']==declared['dimensions']==[size]*3 and actual['srgb'] is False
        assert actual['path'].startswith(('/Game/Atmosphere/','/Game/Materials/'))
        package=actual['path'].split('.')[0];assert declared['file']=='Content/'+package[6:]+'.uasset'
        assert re.fullmatch('[a-f0-9]{64}',declared['sha256'])
    for sources in [spec['source_sha256'],proof['native_source_sha256']]:
        assert sources and len(sources)<=32
        for path,digest in sources.items():assert not Path(path).is_absolute() and '..' not in path and '\\' not in path and ':' not in path and re.fullmatch('[a-f0-9]{64}',digest)
    bottom=proof['base_altitude_asl_m'];top=bottom+proof['thickness_m']
    if (density_model>=2 or proof['preset']<4) and proof['cirrus_coverage']>0:
        bottom=min(bottom,proof['cirrus_base_asl_m']);top=max(top,proof['cirrus_base_asl_m']+proof['cirrus_thickness_m'])
    f32=lambda value:struct.unpack('<f',struct.pack('<f',value))[0]
    assert abs(proof['layer_bottom_asl_km']-f32(bottom/1000))<1e-8 and abs(proof['layer_height_km']-f32((top-bottom)/1000))<1e-8
    assert proof['per_sample_atmospheric_transmittance'] is True and proof['dataset_history_policy_configured'] is True
    assert proof['effective_view_sample_scale']>=2 and proof['effective_reflection_sample_scale']>=.75 and proof['effective_shadow_sample_scale']>=2
    expected_cvars={'r.VolumetricRenderTarget':0,'r.VolumetricCloud.ShadowMap.TemporalFiltering.NewFrameWeight':1,'r.SkyLight.RealTimeReflectionCapture.TimeSlice':0}
    for key,value in expected_cvars.items():assert proof['renderer_cvars'][key]==value,key
    assert proof['sample_file']=='cloud_samples.csv'
    with (folder/proof['sample_file']).open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    times={(int(row['frame']),int(row['temporal_sample'])):float(row['time_s']) for row in image_samples}
    assert len(times)==len(image_samples)==len(rows)
    seen=set();max_error=0.
    fields=[band+'_'+axis for band in ['weather','shape','erosion'] for axis in ['x','y','z']]
    for row in rows:
        key=int(row['frame']),int(row['temporal_sample']);assert key in times and key not in seen;seen.add(key)
        time=times[key];assert abs(float(row['time_s'])-time)<1e-9
        actual=[float(row[name]) for name in fields];expected=phases(proof,time,manifest['latitude'],manifest['longitude'])
        for a,e in zip(actual,expected,strict=True):
            assert math.isfinite(a) and 0<=a<1
            error=abs(math.remainder(a-e,1));assert error<2e-7;max_error=max(max_error,error)
        assert float(row['render_target'])==0 and float(row['shadow_new_frame_weight'])==1 and float(row['skylight_timeslice'])==0
        assert float(row['fog_reprojection'])==proof['renderer_cvars']['r.VolumetricFog.TemporalReprojection']
        assert row['sun_cloud_shadow']==row['moon_cloud_shadow']=='1'
        if diagnostic is not None:
            for name,value in [('sampling_max',maximum),('sampling_component_scale',maximum/96.),('sampling_filter_step_m',78.125),
                ('sampling_distance_to_max_km',15.),('sampling_min_count',2.),('sampling_clamp_count',clamp),('sampling_empty_step',1.)]:
                assert float(row[name])==value,'Diagnostic cloud sampling readback changed: '+name
        else:assert 'sampling_max' not in row,'Historical/canonical cloud proof must not silently accept diagnostic readbacks'
        if lattice is not None:assert row['lattice_orientation']==str(orientation),'Cloud lattice orientation drift'
        else:assert 'lattice_orientation' not in row,'Undeclared lattice readback'
        if weather_depth is not None:
            assert row['weather_depth_mode']==str(weather_mode),'Cloud weather-depth mode drift'
            for name,value in [('weather_main_base_asl_m',weather_depth['actual_main_base_asl_m']),('weather_origin_asl_m',weather_depth['actual_origin_asl_m']),
                ('weather_shear_east',weather_depth['shear_east_north_m_per_m'][0]),('weather_shear_north',weather_depth['shear_east_north_m_per_m'][1])]:
                assert math.isfinite(float(row[name])) and abs(float(row[name])-value)<1e-9,'Cloud weather-depth datum/slope drift: '+name
        else:assert 'weather_depth_mode' not in row,'Undeclared weather-depth readback'
        if volume_weather is not None:
            assert row['volume_weather_mode']==str(volume_mode),'Cloud volume-weather mode drift'
            for name,value in [('volume_weather_period_m',32768.),('volume_weather_base_asl_m',volume_weather['actual_main_base_asl_m']),('volume_weather_origin_asl_m',volume_weather['actual_origin_asl_m'])]:
                assert math.isfinite(float(row[name])) and abs(float(row[name])-value)<1e-9,'Cloud volume-weather period/datum drift: '+name
        else:assert 'volume_weather_mode' not in row,'Undeclared volume-weather readback'



    assert seen==set(times)
    ownership=validate_renderer_ownership(manifest)
    sky_ao=validate_sky_ambient_occlusion(proof,rows)
    return dict(applicable=True,passed=True,preset=proof['preset'],shutter_samples=len(rows),texture_bindings=2,phase_vectors=3,
                maximum_wrapped_float_phase_error=max_error,configured_direct_cloud_trace=True,renderer_ownership=ownership,sky_ambient_occlusion=sky_ao,
                scope='Preserved material/noise bindings, altitude shell, renderer history controls and native per-shutter phase/scalar/texture/light readbacks. Independent geographic wind-phase reconstruction; no claim of measured clouds, calibrated radiometry or identical GPU images.')
