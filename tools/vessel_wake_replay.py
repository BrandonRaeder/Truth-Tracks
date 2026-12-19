"""Independent checks of the actual material parameters submitted for RGB samples."""
import csv,hashlib,json
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation
from fleet_replay import load,at

def validate_material_binding(kernel,material,spectral_applied):
    families={'core_runtime':'runtime','context_runtime':'runtime','core_native':'native'}
    base=families[material['id']];kind=base+('_spectral' if spectral_applied else '')
    assert material['kind']==kind
    name=('M_NativeWater' if base=='native' else 'M_RuntimeWater')+('_Spectral' if spectral_applied else '_VesselWakes')
    expected_path=f'/Game/Materials/{name}.{name}';expected_file=f'Content/Materials/{name}.uasset'
    declared=kernel['materials'][kind]
    assert material['path']==declared['path']==expected_path and declared['file']==expected_file
    assert declared['kernel_code_sha256']==kernel['kernel_code_sha256']
    assert re.fullmatch('[a-f0-9]{64}',declared['sha256']) and declared['native_water_usage'] is (base=='native')
    required=['UV','Clock','WakeCount']+[field+str(index) for index in range(32) for field in ['WakePose','WakeShape']]
    assert declared['input_names']==required
    return kind


def validate(folder,manifest,image_samples):
    proof=manifest.get('vessel_wakes')
    if proof is None:return {'applicable':False,'reason':'Earlier recording has no vessel-wake field'}
    spec=manifest.get('fleet_provenance',{});ships=[(i,a) for i,a in enumerate(spec.get('actors',[])) if a['class']=='ship']
    assert proof['version']==1 and proof['optical_only'] is True
    assert proof['source_count']==len(ships) and proof['active_source_count']==(len(ships) if proof['enabled'] else 0)
    materials={m['id']:m for m in proof['materials']};assert len(materials)==len(proof['materials'])
    if not materials:
        assert not ships or not proof['enabled'];return {'applicable':False,'enabled':proof['enabled'],'sources':len(ships),'reason':'No wake-enabled water material bound'}
    assert proof['spec_file']=='vessel_wake_spec.json';raw=(folder/proof['spec_file']).read_bytes()
    assert len(raw)<131072 and hashlib.sha256(raw).hexdigest()==proof['spec_sha256']
    kernel=json.loads(raw);assert kernel==proof['spec'] and kernel['passed'] and kernel['max_sources']==32
    assert hashlib.sha256(kernel['kernel_hlsl'].encode()).hexdigest()==kernel['kernel_code_sha256']
    spectral_applied=manifest.get('spectral_ocean',{}).get('applied',False)
    for material in materials.values():
        validate_material_binding(kernel,material,spectral_applied)
        assert material['initial_source_count']==proof['active_source_count']
    assert proof['sample_file']=='vessel_wake_samples.csv'
    with (folder/proof['sample_file']).open(newline='') as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==len(image_samples)*len(materials)*max(1,len(ships))
    times={(int(r['frame']),int(r['temporal_sample'])):float(r['time_s']) for r in image_samples};seen=set();max_error=0
    if ships:values,step=load(folder/'fleet.bin',spec['binary_sha256'])
    def within_float32(actual,expected):
        expected=np.asarray(expected);actual=np.asarray(actual);error=abs(actual-expected)
        allowance=.51*abs(np.spacing(expected.astype(np.float32)).astype(float))+2e-9
        assert np.isfinite(actual).all() and (error<=allowance).all(),(actual,expected,error,allowance)
        return float(error.max(initial=0))
    for row in rows:
        frame,sample,slot=int(row['frame']),int(row['temporal_sample']),int(row['slot']);time=times[frame,sample]
        key=(frame,sample,row['material_id'],slot);assert key not in seen and row['material_id'] in materials;seen.add(key)
        assert abs(float(row['time_s'])-time)<1e-11 and float(row['source_count'])==proof['active_source_count']
        within_float32([float(row['material_clock_s'])],[time])
        pose=[float(row[k]) for k in ['east_m','south_m','heading_east','heading_south']]
        shape=[float(row[k]) for k in ['length_m','beam_m','speed_mps','draft_m']]
        if not ships:
            assert slot==-1 and row['target_id']=='none' and pose==[0,0,0,0] and shape==[0,0,0,0];continue
        assert 0<=slot<len(ships);i,actor=ships[slot];assert row['target_id']==actor['id']
        state=at(values,step,i,time);heading=Rotation.from_quat(state[6:10]).apply([1,0,0])[:2];heading/=np.linalg.norm(heading)
        expected_pose=[state[0],-state[1],heading[0],-heading[1]]
        expected_shape=[actor['length_m'],actor['beam_m'],np.linalg.norm(state[3:5]),actor['draft_m']]
        max_error=max(max_error,within_float32(pose,expected_pose),within_float32(shape,expected_shape))
    return dict(applicable=True,passed=True,enabled=proof['enabled'],sources=len(ships),materials=len(materials),material_kinds=sorted({m['kind'] for m in materials.values()}),spectral_composition=spectral_applied,sample_rows=len(rows),maximum_uniform_rounding_error=max_error,
        scope='Actual submitted material source/count/clock parameters against the preserved fleet clip, checked within float32 parameter precision. Not GPU fluid-force or radiometric validation.')
