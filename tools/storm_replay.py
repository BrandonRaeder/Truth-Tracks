"""MIT. Validate actual native storm shutter submissions and preserved provenance.

The pulse reference is independent Python math. Section hashes/counts and native
parameter readbacks do not constitute independent vertex or GPU image readback,
measured rainfall/lightning physics, calibrated radiometry or shelter validation.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import struct

ROOT=Path(__file__).resolve().parents[1]
MODEL='truthtracks_world_lattice_rain_seeded_lightning_v1'
PATHS={'rain':'/Game/Materials/M_TruthRain.M_TruthRain','lightning':'/Game/Materials/M_TruthLightning.M_TruthLightning'}
NATIVE_FILES={'Source/TruthTracks/'+name for name in ('TruthStorm.cpp','TruthStormEffects.cpp','TruthStormEffects.h','TruthStormMath.h','TruthClouds.cpp','TruthDataset.cpp')}
AUTHOR_FILES={'tools/'+name for name in ('storm_material.py','author_storm_materials.py','audit_storm_materials.py')}
EMPTY_HASH=hashlib.sha256(b'').hexdigest()
MASK=(1<<64)-1


def number(value,low,high):
    assert type(value) in (int,float) and math.isfinite(value) and low<=value<=high,('finite_bounded_number',value,low,high)
    return float(value)


def integer(value,low,high):
    assert type(value) in (int,float) and math.isfinite(value) and int(value)==value and low<=value<=high,('bounded_integer',value)
    return int(value)


def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]


def hash64(x):
    x=(x+0x9e3779b97f4a7c15)&MASK;x=((x^(x>>30))*0xbf58476d1ce4e5b9)&MASK
    x=((x^(x>>27))*0x94d049bb133111eb)&MASK;return x^(x>>31)


def unit(key):return ((hash64(key)>>11)+.5)/9007199254740992.


def event_time(event,rate,seed):return (.8+event+.12*unit(hash64(event)^hash64(seed&0xffffffff)))/rate


def pulse_mean(time,bin_width,start):
    result=0.
    for offset,duration,weight in ((0.,.075,1.),(.115,.045,.55),(.195,.06,.28)):
        if bin_width==0:
            x=(time-start-offset)/duration
            value=.5-.5*math.cos(2*math.pi*x) if 0<x<1 else 0.
        else:
            a=max(0.,min(duration,time-bin_width*.5-start-offset))
            b=max(0.,min(duration,time+bin_width*.5-start-offset))
            # Integral of a raised cosine, independently expressed over [a,b].
            value=(.5*(b-a)-duration/(4*math.pi)*(math.sin(2*math.pi*b/duration)-math.sin(2*math.pi*a/duration)))/bin_width
        result+=weight*value
    return max(0.,min(1.,result))


def flash_reference(config,time,bin_width):
    best,event=0.,-1
    if config['lightning_enabled'] and config['lightning_rate_hz']>0:
        rate=config['lightning_rate_hz'];centre=math.floor(time*rate)
        for candidate in range(centre-2,centre+2):
            if candidate<0:continue
            value=pulse_mean(time,bin_width,event_time(candidate,rate,config['seed']))
            if value>best:best,event=value,candidate
    return best,event


def flash_position(config,event):
    key=hash64(event^hash64(config['seed']&0xffffffff));bearing=unit(key^11)*2*math.pi;distance=450+900*unit(key^12)
    bottom=[distance*math.cos(bearing),distance*math.sin(bearing),-config['origin_altitude_asl_m']]
    top_delta=[80*(unit(key^13)-.5),80*(unit(key^14)-.5),max(800.,config['cloud_base_asl_m']+600.)]
    p=[a+.65*b for a,b in zip(bottom,top_delta)]
    return [p[0],-p[1],p[2]]


def safe_path(path):
    assert isinstance(path,str) and path and not path.startswith('/') and not any(x in path for x in ('..','\\',':'))
    assert not Path(path).is_absolute()
    return path


def digest(value):assert isinstance(value,str) and re.fullmatch('[a-f0-9]{64}',value);return value


def hashes(mapping):
    assert isinstance(mapping,dict) and 1<=len(mapping)<=64
    for path,value in mapping.items():safe_path(path);digest(value)
    return mapping


def vector(value,size,limit=1e9):
    assert isinstance(value,list) and len(value)==size
    return [number(v,-limit,limit) for v in value]


def same_vector(actual,expected,tolerance=1e-7):
    a=vector(actual,len(expected));assert max(abs(x-y) for x,y in zip(a,expected))<=tolerance,('vector_mismatch',a,expected)


def config_checked(row):
    assert row['version']==1 and row['model']==MODEL and row['enabled'] is True and row['ready'] is True
    for key,low,high in [('rain_amount',0,1),('wind_mps',0,60),('wind_from_deg_true',0,360),('lightning_rate_hz',0,1),('origin_altitude_asl_m',-1500,12000),('cloud_base_asl_m',0,20000)]:number(row[key],low,high)
    integer(row['seed'],-2**31,2**31-1);assert type(row['lightning_enabled']) is bool
    assert row['maximum_streaks']==4096 and row['patch_radius_m']==36 and row['patch_half_height_m']==18 and row['prescribed_fall_speed_mps']==9
    assert row['materials']==PATHS and row['material_radiance_readback_valid'] is True


def geometry_checked(row,streaks,flash):
    for kind,count in [('rain',streaks),('lightning',50 if flash>0 else 0)]:
        g=row['geometry'][kind];assert type(g['visible']) is bool and g['visible']==(count>0)
        assert integer(g['vertices'],0,16384)==4*count and integer(g['triangles'],0,8192)==2*count
        h=digest(g['sha256'])
        if count==0:assert h==EMPTY_HASH
    assert set(row['geometry'])=={'rain','lightning'}


def material_checked(folder,proof):
    assert proof['material_spec_file']=='storm_material_spec.json'
    payload=(folder/'storm_material_spec.json').read_bytes();assert 0<len(payload)<=131072
    spec=json.loads(payload);assert spec==proof['material_spec'] and spec['schema_version']==1 and spec['passed'] is True
    assert set(spec['materials'])==set(PATHS)
    assets=proof['assets'];assert assets['rain_material']==PATHS['rain'] and assets['bolt_material']==PATHS['lightning'] and assets['depth_test_enabled'] is True
    asset_hashes=hashes(assets['sha256']);native=hashes(proof['native_source_sha256']);assert NATIVE_FILES<=set(native)
    source=hashes(spec['source_sha256']);assert AUTHOR_FILES<=set(source)
    for kind,path in PATHS.items():
        row=spec['materials'][kind];file='Content/'+path.split('.')[0][6:]+'.uasset'
        assert row['path']==path and row['file']==file and 0<integer(row['bytes'],1,4*1024**2)
        assert digest(row['sha256'])==asset_hashes[file]
        assert row['material_domain']=='surface' and row['shading']=='unlit' and row['blend']==('translucent' if kind=='rain' else 'opaque')
        assert row['two_sided'] is True and row['depth_test'] is True and row['material_time'] is False and row['textures']==0
        assert row['radiance_parameter']==('StormRainRadiance' if kind=='rain' else 'StormBoltRadiance') and row['radiance_default']==(1 if kind=='rain' else 0)
    assert spec['rain_depth_fade_cm']==15;digest(spec['rain_mask_code_sha256'])
    for path in ('Source/TruthTracks/TruthStormEffects.h','Source/TruthTracks/TruthStormEffects.cpp','Source/TruthTracks/TruthStormMath.h'):assert asset_hashes[path]==native[path]
    combined={}
    for mapping in (native,source,asset_hashes):
        for path,h in mapping.items():
            if path in combined:assert combined[path]==h
            combined[path]=h
    current=[]
    for path,h in combined.items():
        p=ROOT/path;exists=p.is_file()
        current.append(dict(file=path,current_available=exists,current_sha256_matches=exists and hashlib.sha256(p.read_bytes()).hexdigest()==h))
    return dict(spec_sha256=hashlib.sha256(payload).hexdigest(),recorded_files=len(combined),current_workspace_hashes=current,
                all_current_workspace_hashes_match=all(row['current_sha256_matches'] for row in current),
                scope='Preserved spec equality and cross-bound package/native/authoring hashes. Current workspace equality is reported separately so historical recordings survive later source/material changes; source/package bytes are not all bundled in this recording.')


def validate(folder,manifest,image_samples):
    proof=manifest.get('storm_effects')
    if proof is None:return dict(applicable=False,reason='Recording predates explicit storm provenance')
    assert type(proof['enabled']) is bool
    if not proof['enabled']:
        assert 'sample_file' not in proof
        return dict(applicable=False,enabled=False)
    folder=Path(folder);config_checked(proof);materials=material_checked(folder,proof)
    assert proof['sample_file']=='storm_samples.jsonl'
    file=folder/proof['sample_file'];assert 0<file.stat().st_size<=128*1024**2
    rows=[]
    with file.open(encoding='utf-8-sig') as stream:
        for line in stream:
            assert 0<len(line)<=65536 and line.strip(),'Invalid storm JSONL row'
            rows.append(json.loads(line))
    export=manifest['image_export'];frames=math.ceil(manifest['duration_s']*export['frame_rate_hz']-1e-8);quality=integer(export['temporal_samples'],1,64)
    expected_keys=[(frame,sample) for frame in range(frames) for sample in range(quality)]
    image_keys=[(int(r['frame']),int(r['temporal_sample'])) for r in image_samples]
    keys=[(integer(r['frame'],0,frames-1),integer(r['temporal_sample'],0,quality-1)) for r in rows]
    assert keys==image_keys==expected_keys,'Storm/image shutter rows must be complete, unique and ordered'
    assert len(rows)==len(image_samples)==frames*quality
    width=export['exposure_s']/quality;number(width,0,1)
    config_keys=('rain_amount','wind_mps','wind_from_deg_true','seed','lightning_enabled','lightning_rate_hz','origin_altitude_asl_m','cloud_base_asl_m')
    clouds_on=manifest.get('clouds',{}).get('enabled',False);flash_rows=0;maximum_mean_error=0.;maximum_streaks=0
    sun=f32(number(manifest['celestial_lighting']['sun_directional_lux'],0,120000));moon=f32(number(manifest['celestial_lighting']['moon_directional_lux'],0,10))
    for row,image in zip(rows,image_samples,strict=True):
        config_checked(row);assert all(row[key]==proof[key] for key in config_keys)
        assert row['assets']==proof['assets']
        time=number(row['time_s'],0,1e9);bin_width=number(row['sample_bin_s'],0,1)
        assert abs(time-float(image['time_s']))<1e-10 and abs(bin_width-width)<1e-12
        ideal=int(image['frame'])/export['frame_rate_hz']+(int(image['temporal_sample'])+.5)*width
        assert abs(time-ideal)<1e-10
        assert type(row['cloud_glow_bound']) is bool and (not clouds_on or row['cloud_glow_bound'] is True)
        flash=number(row['flash_mean'],0,1);event=integer(row['bolt_event'],-1,2**53-1)
        expected,event_ref=flash_reference(proof,time,bin_width)
        # Cancellation/subtraction error scales with clock ULP and sub-bin width.
        tolerance=128*math.ulp(max(1.,time))/max(bin_width,1e-9)
        error=abs(flash-expected);assert error<=tolerance,('flash_reference_mismatch',flash,expected,tolerance)
        assert event==event_ref,('lightning_event_mismatch',event,event_ref)
        maximum_mean_error=max(maximum_mean_error,error)
        streaks=integer(row['rain_streaks'],0,4096);candidates=integer(row['rain_candidates'],0,13*13*9*6);clipped=integer(row['rain_floor_clipped'],0,candidates)
        assert streaks+clipped<=candidates
        if proof['rain_amount']==0:assert streaks==candidates==clipped==0
        geometry_checked(row,streaks,flash);maximum_streaks=max(maximum_streaks,streaks)
        radiance=number(row['rain_radiance_proxy'],0,64);bolt=number(row['bolt_radiance'],0,50000)
        assert math.isclose(bolt,50000*flash,rel_tol=1e-12,abs_tol=1e-10)
        assert row['rain_radiance_readback']==f32(radiance) and row['bolt_radiance_readback']==f32(bolt)
        light=row['point_light'];assert light['intensity_units']=='candelas' and light['casts_shadows'] is True and light['inverse_squared_falloff'] is True
        assert light['attenuation_radius_m']==2500 and light['volumetric_scattering_intensity']==1 and type(light['visible']) is bool and light['visible']==(flash>0)
        intensity=f32(3e8*flash);assert row['point_light_candela']==light['intensity']==intensity
        if flash>0:
            flash_rows+=1;position=flash_position(proof,event);same_vector(light['position_enu_m'],position,1e-7)
            same_vector(row['cloud_lightning_position_enu_radius_m'],[f32(v) for v in position]+[2500.],1e-7)
            same_vector(row['cloud_lightning_emission_per_m'],[f32(scale*flash) for scale in (1400,1600,2000)]+[0.],1e-7)
        else:
            position=[0.,0.,0.];same_vector(light['position_enu_m'],position,0);same_vector(row['cloud_lightning_position_enu_radius_m'],[0.]*4,0);same_vector(row['cloud_lightning_emission_per_m'],[0.]*4,0)
        camera=[float(image['camera_'+axis+'_m']) for axis in ('east','north','up')]
        distance2=max(10000.,sum((a-b)**2 for a,b in zip(camera,position)))
        rain_ref=min(64.,max(0.,.0004*sun+.04*moon+.002*3e8*flash/distance2+.0001)) if proof['rain_amount']>0 else 0.
        assert math.isclose(radiance,rain_ref,rel_tol=1e-9,abs_tol=1e-8),('rain_radiance_proxy_mismatch',radiance,rain_ref)
    return dict(applicable=True,passed=True,shutter_samples=len(rows),flash_shutter_samples=flash_rows,maximum_streaks=maximum_streaks,
                maximum_independent_flash_mean_error=maximum_mean_error,cloud_binding_required=bool(clouds_on),materials=materials,
                scope='Saved native ordered shutter submissions, immutable material/source binding, finite bounded section counts/hashes and actual material/point-light/cloud-emission readbacks against an independent seeded analytic pulse reference. Geometry payloads and GPU/radiometry/rainfall/collision shelter are not independently reconstructed.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    manifest=json.loads((args.folder/'manifest.json').read_bytes())
    with (args.folder/'image_samples.csv').open(encoding='utf-8-sig',newline='') as stream:samples=list(csv.DictReader(stream))
    result=validate(args.folder,manifest,samples);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
