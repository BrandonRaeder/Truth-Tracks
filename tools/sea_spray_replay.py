"""MIT: validate saved optical spray submissions against RGB shutter records.

Recorded section hashes/counts are game-thread geometry readbacks. The payload
is not bundled, so these checks are not independent geometry/GPU/CFD proof or
calibrated droplet, breaking-wave, radiometric or photorealism acceptance.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
MODEL='truthtracks_birth_field_crest_curtains_v1'
PATH='/Game/Materials/M_TruthSeaSpray.M_TruthSeaSpray'
PACKAGE='Content/Materials/M_TruthSeaSpray.uasset'
SPECTRUM='Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h'
NATIVE_FILES={'Source/TruthTracks/'+name for name in ('TruthOceanBreakers.h','TruthOceanBreakers.cpp','TruthBreakerMath.h','TruthOceanBreakersIntegration.cpp')}
ASSET_FILES=(NATIVE_FILES-{'Source/TruthTracks/TruthOceanBreakersIntegration.cpp'})|{SPECTRUM,PACKAGE}
AUTHOR_FILES={'tools/'+name for name in ('sea_spray_material.py','author_sea_spray_material.py','audit_sea_spray_material.py')}
EMPTY_HASH=hashlib.sha256(b'').hexdigest()


def number(value,low,high):
    assert type(value) in (int,float) and math.isfinite(value) and low<=value<=high,('finite_number',value,low,high)
    return float(value)


def integer(value,low,high):
    value=number(value,low,high);assert value==int(value),('integer',value)
    return int(value)


def digest(value):
    assert isinstance(value,str) and re.fullmatch('[a-f0-9]{64}',value),('sha256',value)
    return value


def hashes(mapping,files):
    assert isinstance(mapping,dict) and set(mapping)==files,('source_file_set',mapping)
    for path,value in mapping.items():digest(value)
    return mapping


def vector(value,size,limit=1e9):
    assert isinstance(value,list) and len(value)==size
    return [number(item,-limit,limit) for item in value]


def same(a,b,tolerance=1e-9):
    assert math.isclose(number(a,-1e9,1e9),number(b,-1e9,1e9),rel_tol=0,abs_tol=tolerance),('number_mismatch',a,b)


def geometry_checked(row):
    ribbons=integer(row['ribbons'],0,2048)
    geometry=row['geometry'];assert isinstance(geometry,dict)
    assert integer(geometry['vertices'],0,8192)==4*ribbons
    assert integer(geometry['triangles'],0,4096)==2*ribbons
    assert type(geometry['visible']) is bool and geometry['visible']==(ribbons>0)
    h=digest(geometry['sha256'])
    if not ribbons:assert h==EMPTY_HASH
    else:assert h!=EMPTY_HASH
    candidates=integer(row['candidates'],0,39*39*8)
    births=integer(row['crest_births'],0,candidates)
    submerged=integer(row['submerged_fragments_rejected'],0,2*births)
    assert ribbons+submerged<=2*births
    integer(row['cached_birth_frames'],0,8)
    integer(row['cpu_frames_built_last_update'],0,9)
    return ribbons


def config_checked(row,ocean):
    assert row['version']==1 and row['model']==MODEL and row['enabled'] is True and row['ready'] is True
    assert row['material_readback_valid'] is True and row['material']==PATH
    number(row['strength'],0,2);assert row['strength']>0
    grid=integer(row['grid'],64,512);assert not grid&(grid-1) and grid==ocean['grid']
    # Spectrum stores uint32, while the UI/export manifest preserves signed int32.
    assert integer(row['seed'],0,2**32-1)==integer(ocean['seed'],-2**31,2**31-1)&0xffffffff
    for name,low,high in [('wind_u10_mps',0,35),('fetch_m',100,1e6),('wind_from_deg',0,360)]:
        number(row[name],low,high);assert row[name]==ocean[name]
    assert row['wind_from_deg']<360
    assert row['lengths_m']==ocean['lengths_m']==[47.3,211.7,947.9,4273.1]
    same(row['realized_mode_energy_hs_m'],ocean['realized_mode_energy_hs_m'],1e-8)
    assert row['maximum_ribbons']==2048 and row['radius_m']==250 and row['lattice_cell_m']==14
    assert row['birth_bucket_s']==.25 and row['lifetime_s']==2
    number(row['time_s'],0,86400);number(row['sample_bin_s'],0,.25)
    number(row['water_local_m'],-20000,20000)
    vector(row['camera_enu_m'],3,50000)
    geometry_checked(row)


def material_checked(folder,proof,ocean):
    assert proof['material_spec_file']=='sea_spray_material_spec.json'
    payload=(folder/proof['material_spec_file']).read_bytes();assert 0<len(payload)<=131072
    spec=json.loads(payload);assert spec==proof['material_spec'] and spec['passed'] is True and spec['schema_version']==1
    material=spec['material'];assert material['path']==PATH and material['file']==PACKAGE
    integer(material['bytes'],1,4*1024**2);digest(material['sha256'])
    expected=dict(material_domain='surface',shading='default_lit',blend='translucent',lighting_mode='surface_per_pixel_lighting',
        translucency_pass='before_dof',two_sided=True,depth_test=True,per_pixel_fog=True,cloud_fogging=True,
        vertex_fog=True,velocity_output=False,emissive=False,material_time=False,textures=0,
        roughness=.7,specular=.2,depth_fade_cm=35.)
    # Recorded v1 graphs predate the world-anchored sparse mask. Accept their
    # exact old graph contract rather than applying today's source to old runs.
    model=material.get('mask_model')
    assert model in (None,'sparse_world_plumes_v2'),('mask_model',model)
    expected['input_names']=['UV','Alpha'] if model is None else ['UV','Alpha','World']
    for key,value in expected.items():
        assert (material[key] is value if type(value) is bool else material[key]==value),('material_contract',key,material[key],value)
    digest(material['mask_code_sha256'])
    classes=dict(MaterialExpressionVertexColor=1,MaterialExpressionConstant=2,
        MaterialExpressionTextureCoordinate=1,MaterialExpressionCustom=1,MaterialExpressionDepthFade=1)
    if model is not None:classes['MaterialExpressionWorldPosition']=1
    assert material['graph_node_classes']==classes
    source=hashes(spec['source_sha256'],AUTHOR_FILES)
    native=hashes(proof['native_source_sha256'],NATIVE_FILES)
    assert proof['assets']['material']==PATH
    asset=hashes(proof['assets']['sha256'],ASSET_FILES)
    assert material['sha256']==asset[PACKAGE]
    assert asset[SPECTRUM]==digest(ocean['source_sha256'][SPECTRUM])
    for path in NATIVE_FILES&ASSET_FILES:assert native[path]==asset[path]
    combined={}
    for mapping in (source,native,asset):
        for path,h in mapping.items():
            if path in combined:assert combined[path]==h
            combined[path]=h
    current=[]
    for path,h in combined.items():
        file=ROOT/path;exists=file.is_file()
        current.append(dict(file=path,current_available=exists,current_sha256_matches=exists and hashlib.sha256(file.read_bytes()).hexdigest()==h))
    return dict(spec_sha256=hashlib.sha256(payload).hexdigest(),recorded_files=len(combined),
        current_workspace_hashes=current,all_current_workspace_hashes_match=all(item['current_sha256_matches'] for item in current),
        scope='Saved spec equality and recorded native/package/author source hash cross-binding. Workspace drift is reported without rejecting historical recordings; original source/package bytes are not all bundled.')


def validate(folder,manifest,image_samples):
    folder=Path(folder);ocean=manifest.get('spectral_ocean',{});proof=ocean.get('wave_breakers')
    if proof is None:
        assert not (folder/'ocean_breaker_samples.jsonl').exists(),'Spray samples exist without their declared provenance'
        return dict(applicable=False,reason='Recording predates optical spray provenance or has no applied spectral ocean')
    assert type(proof['enabled']) is bool
    if not proof['enabled']:
        assert proof['strength']==0 and 'sample_file' not in proof
        assert not (folder/'ocean_breaker_samples.jsonl').exists()
        return dict(applicable=False,enabled=False)
    assert ocean['applied'] is True and ocean['model']=='truthtracks_deep_water_jonswap_fft_v2'
    config_checked(proof,ocean);material=material_checked(folder,proof,ocean)
    assert proof['sample_file']=='ocean_breaker_samples.jsonl'
    file=folder/proof['sample_file'];assert 0<file.stat().st_size<=128*1024**2
    rows=[]
    with file.open(encoding='utf-8-sig') as stream:
        for line in stream:
            assert 0<len(line)<=65536 and line.strip(),'Invalid spray JSONL row'
            rows.append(json.loads(line))
    export=manifest['image_export'];quality=integer(export['temporal_samples'],1,64)
    fps=number(export['frame_rate_hz'],1,120);duration=number(manifest['duration_s'],.1,3600)
    exposure=number(export['exposure_s'],.00001,1/fps+1e-9);width=exposure/quality
    frames=math.ceil(duration*fps-1e-8)
    expected=[(frame,sample) for frame in range(frames) for sample in range(quality)]
    actual=[(integer(row['frame'],0,frames-1),integer(row['temporal_sample'],0,quality-1)) for row in rows]
    image=[(int(row['frame']),int(row['temporal_sample'])) for row in image_samples]
    assert actual==image==expected,'Spray/image shutter rows must be complete, unique and ordered'
    maximum=0
    for row,sample in zip(rows,image_samples,strict=True):
        config_checked(row,ocean)
        assert row['strength']==proof['strength'] and row['assets']==proof['assets']
        if manifest.get('water_level_model',{}).get('mode')=='static':same(row['water_local_m'],proof['water_local_m'],1e-9)
        time=float(sample['time_s']);ideal=int(sample['frame'])/fps+(int(sample['temporal_sample'])+.5)*width
        same(row['time_s'],time,1e-10);same(time,ideal,1e-10);same(row['sample_bin_s'],width,1e-12)
        expected_camera=[float(sample[key]) for key in ['camera_east_m','camera_north_m','camera_up_m']]
        camera=vector(row['camera_enu_m'],3,50000)
        assert max(abs(a-b) for a,b in zip(camera,expected_camera))<1e-7
        maximum=max(maximum,int(row['ribbons']))
    return dict(applicable=True,passed=True,shutter_samples=len(rows),maximum_ribbons=maximum,material=material,
        scope='Exact ordered RGB shutter centres/bin widths, actor readiness, wave forcing, camera and recorded section-count/hash/provenance consistency. Geometry payload and GPU pixels are not independently reconstructed; no CFD, droplet radiometry or photorealism acceptance.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    manifest=json.loads((args.directory/'manifest.json').read_text(encoding='utf-8-sig'))
    with (args.directory/'image_samples.csv').open(encoding='utf-8-sig',newline='') as stream:samples=list(csv.DictReader(stream))
    result=validate(args.directory,manifest,samples)
    args.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
