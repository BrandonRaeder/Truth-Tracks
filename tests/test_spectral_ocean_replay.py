import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import struct
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from spectral_ocean_replay import validate_samples,micro_wavelengths,micro_phases,RENDERER_NAMES


class SpectralOceanReplayTests(unittest.TestCase):
    def micro32_fixture(self):
        manifest=copy.deepcopy(self.manifest);proof=manifest['spectral_ocean'];time=.00390625
        proof['appearance']=dict(micro_phase_version=2,micro_phase_vector_count=8,micro_mode_count=32,
            micro_direction_bank='wind_spread_stratified_radial32_v2',micro_wavelengths_m=micro_wavelengths(2),micro_phase_time_s=time)
        proof['renderer_controls']=dict(version=1,values=dict(zip(RENDERER_NAMES,[3,1,1,1,1])))
        for material in proof['materials']:material['micro_phase_values']=micro_phases(time,2)
        samples=[dict(frame='0',temporal_sample=str(i),time_s=str(t)) for i,t in enumerate([time,31.9999,32.0001,86399.8,1e9])]
        lines=[]
        for sample in samples:
            t=float(sample['time_s']);values=','.join(format(v,'.9g') for v in micro_phases(t,2))
            for material in proof['materials']:
                lines.append(f"TRUTHTRACKS_SPECTRAL_OCEAN_SAMPLE frame=0 sample={sample['temporal_sample']} time={t:.12f} material={material['id']} effective_time={t:.12f} textures=4 micro_phases=8 micro_phase_values={values} renderer_controls=3,1,1,1,1")
        return manifest,samples,'\n'.join(lines)

    def test_unique_micro_frequencies_clock_wrap_and_old_record_compatibility(self):
        wavelengths=micro_wavelengths(2);self.assertEqual(len(set(wavelengths)),32)
        self.assertTrue(all(b>a for a,b in zip(wavelengths,wavelengths[1:])))
        # Each old band's four directions shared one frequency; new adjacent
        # directions have distinct dispersion frequencies, including band seams.
        for i in range(8):self.assertEqual(len(set(micro_phases(.123,2)[i*4:i*4+4])),4)
        manifest,samples,lines=self.micro32_fixture();result=validate_samples(lines,manifest,samples)
        self.assertEqual(result['micro_phase_version'],2);self.assertEqual(result['micro_phase_vector_count'],8)
        self.assertTrue(result['renderer_controls_verified'])
        historical=validate_samples(self.lines,self.manifest,self.samples)
        self.assertTrue(historical['passed']);self.assertFalse(historical['renderer_controls_verified'])
        legacy=copy.deepcopy(self.manifest);legacy['spectral_ocean']['appearance']=dict(micro_phase_version=1,micro_phase_vector_count=2)
        self.assertTrue(validate_samples(self.lines.replace('textures=4','textures=4 micro_phases=2'),legacy,self.samples)['passed'])

    def test_micro_phase_metadata_missing_and_corrupt_bindings_are_refused(self):
        manifest,samples,lines=self.micro32_fixture()
        for text in [lines.replace('micro_phases=8','micro_phases=2'),lines.replace('micro_phase_values=','wrong_field='),
                     lines.replace('renderer_controls=3,1,1,1,1','renderer_controls=1,1,1,1,1')]:
            with self.assertRaises(AssertionError):validate_samples(text,manifest,samples)
        for key,value in [('micro_direction_bank','wind_spread_32_modes_v1'),('micro_phase_vector_count',2),('micro_phase_version',True)]:
            bad=copy.deepcopy(manifest);bad['spectral_ocean']['appearance'][key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):validate_samples(lines,bad,samples)
        bad=copy.deepcopy(manifest);bad['spectral_ocean']['appearance']['micro_wavelengths_m'][7]*=1.01
        with self.assertRaises(AssertionError):validate_samples(lines,bad,samples)
        bad=copy.deepcopy(manifest);del bad['spectral_ocean']['appearance']['micro_phase_version']
        with self.assertRaises(AssertionError):validate_samples(lines,bad,samples)
        bad=copy.deepcopy(manifest);bad['spectral_ocean']['materials'][0]['micro_phase_values'][3]+=.1
        with self.assertRaises(AssertionError):validate_samples(lines,bad,samples)
        pieces=lines.splitlines();first=pieces[0].split('micro_phase_values=')[1].split()[0];values=first.split(',');values[17]=str(float(values[17])+.1)
        pieces[0]=pieces[0].replace(first,','.join(values))
        with self.assertRaises(AssertionError):validate_samples('\n'.join(pieces),manifest,samples)

    def test_renderer_controls_changed_once_mid_capture_or_missing_proof_are_refused(self):
        manifest,samples,lines=self.micro32_fixture();records=lines.splitlines()
        records[len(records)//2]=records[len(records)//2].replace('renderer_controls=3,1,1,1,1','renderer_controls=2,1,1,1,1')
        with self.assertRaises(AssertionError):validate_samples('\n'.join(records),manifest,samples)
        legacy=self.manifest.copy();self.assertFalse(validate_samples(self.lines,legacy,self.samples)['renderer_controls_verified'])
        missing=copy.deepcopy(manifest);del missing['spectral_ocean']['renderer_controls']
        with self.assertRaises(AssertionError):validate_samples(lines,missing,samples)
    def setUp(self):
        fields=[dict(cascade=i,texture=f'field_{i}',size=128) for i in range(4)]
        proof=dict(version=1,requested=True,applied=True,model='truthtracks_deep_water_jonswap_fft_v1',
                   grid=128,wind_u10_mps=5,fetch_m=20000,wind_from_deg=270,seed=42,
                   expected_represented_hs_m=.47,realized_mode_energy_hs_m=.5,phase_block_s=32,
                   lengths_m=[47.3,211.7,947.9,4273.1],ship_forcing_integrated=False,photorealism_accepted=False,
                   materials=[dict(id=name,path='/Game/M_Water_Spectral',fields=copy.deepcopy(fields))
                              for name in ['core_runtime','context_runtime']])
        self.manifest=dict(spectral_ocean=proof,fleet_provenance=dict(actors=[]))
        self.samples=[dict(frame='0',temporal_sample='0',time_s='0.00390625')]
        self.lines='\n'.join(f'TRUTHTRACKS_SPECTRAL_OCEAN_SAMPLE frame=0 sample=0 time=0.003906250000 material={name} effective_time=0.003906250000 textures=4'
                             for name in ['core_runtime','context_runtime'])

    def test_shared_bindings_at_subframe_time(self):
        result=validate_samples(self.lines,self.manifest,self.samples)
        self.assertEqual(result['sample_bindings'],2)
        self.assertEqual(result['maximum_clock_quantization_s'],0)

    def test_geometry_lod_actual_binding_and_native_fallback(self):
        proof=self.manifest['spectral_ocean']
        proof['geometry_lod']=dict(model='vertex_incident_edge_lowpass_v1',full_source_field_unchanged=True,diagnostic_disabled=False)
        for material in proof['materials']:
            material.update(geometry_spacing_ready=True,geometry_lod_enabled=1)
            for field in material['fields']:field.update(filter_readback='trilinear',mips_enabled_readback=True,mip_generation_filter_readback='bilinear',address_readback='wrap')
        lines=self.lines.replace('textures=4','textures=4 geometry_lod=1')
        self.assertEqual(validate_samples(lines,self.manifest,self.samples)['geometry_lod_flags'],dict(core_runtime='1',context_runtime='1'))
        for changed in [lines.replace('geometry_lod=1','geometry_lod=0'),self.lines]:
            with self.assertRaises(AssertionError):validate_samples(changed,self.manifest,self.samples)
        proof['materials'][0].update(id='core_native',geometry_spacing_ready=False,geometry_lod_enabled=0)
        lines=lines.replace('material=core_runtime','material=core_native').replace('material=core_native effective_time=0.003906250000 textures=4 geometry_lod=1','material=core_native effective_time=0.003906250000 textures=4 geometry_lod=0')
        self.assertTrue(validate_samples(lines,self.manifest,self.samples)['passed'])
        proof['geometry_lod']['diagnostic_disabled']=True
        proof['materials'][1]['geometry_lod_enabled']=0
        self.assertTrue(validate_samples(lines.replace('geometry_lod=1','geometry_lod=0'),self.manifest,self.samples)['passed'])
        proof['materials'][0]['geometry_spacing_ready']=True
        with self.assertRaises(AssertionError):validate_samples(lines,self.manifest,self.samples)

    def test_version_two_requires_centred_spatial_mapping(self):
        proof=self.manifest['spectral_ocean'];proof.update(version=2,model='truthtracks_deep_water_jonswap_fft_v2',spatial_sampling='fft_nodes_iL_over_N_bilinear_periodic',uv_half_texel_correction=True)
        self.assertTrue(validate_samples(self.lines,self.manifest,self.samples)['passed'])
        proof['uv_half_texel_correction']=False
        with self.assertRaises(AssertionError):validate_samples(self.lines,self.manifest,self.samples)

    def test_changed_clock_missing_duplicate_and_wrong_material(self):
        for text in [self.lines.replace('effective_time=0.003906250000','effective_time=0.1'),
                     self.lines.splitlines()[0],self.lines+'\n'+self.lines.splitlines()[0],
                     self.lines.replace('context_runtime','core_native')]:
            with self.subTest(text=text),self.assertRaises(AssertionError):validate_samples(text,self.manifest,self.samples)

    def test_ship_cannot_use_uncoupled_surface(self):
        altered=copy.deepcopy(self.manifest);altered['fleet_provenance']['actors']=[dict(**{'class':'ship'})]
        with self.assertRaises(AssertionError):validate_samples(self.lines,altered,self.samples)

    def spectral_ship(self,directory):
        manifest=copy.deepcopy(self.manifest);proof=manifest['spectral_ocean']
        proof.update(version=2,model='truthtracks_deep_water_jonswap_fft_v2',spatial_sampling='fft_nodes_iL_over_N_bilinear_periodic',uv_half_texel_correction=True,ship_forcing_integrated=True)
        ocean={key:proof[key] for key in ['model','spatial_sampling','grid','wind_u10_mps','fetch_m','wind_from_deg','seed']};ocean['ship_response']='incident_pressure_hull_v1'
        def write(relative,data):
            payload=json.dumps(data,sort_keys=True).encode();path=Path(directory)/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
            return hashlib.sha256(payload).hexdigest()
        hull={'original_generic_hull':True};hull_hash=hashlib.sha256(json.dumps(hull,sort_keys=True).encode()).hexdigest()
        hull_file=f'hydrodynamic_hulls/{hull_hash}.json';write(hull_file,hull)
        forcing=dict(model='incident_pressure_hull_v1',actor_id='ship0',hull_sha256=hull_hash,ocean_forcing=ocean,audit=dict(passed=True),
                     source_sha256={name:'1'*64 for name in ['Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h','Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanFluid.h',
                         'tools/ocean_fluid.cpp','tools/ocean_fluid.py','tools/spectral_seakeeping.py','tools/hydrodynamic_hull.py','tools/marine_dynamics.py']})
        history_payload=b''.join(struct.pack('<13d',i/120,*([0.]*12)) for i in range(5))
        history_file='spectral_response/ship0.bin';history_path=Path(directory)/history_file;history_path.parent.mkdir(exist_ok=True);history_path.write_bytes(history_payload)
        forcing['force_history']=dict(file=history_file,sha256=hashlib.sha256(history_payload).hexdigest(),rows=5,columns=13,
            fields=['time_s','heave_m','roll_rad','pitch_rad','heave_velocity_mps','roll_rate_rad_s','pitch_rate_rad_s','heave_acceleration_mps2','roll_acceleration_rad_s2','pitch_acceleration_rad_s2','force_up_n','roll_moment_nm','pitch_moment_nm'])
        forcing['effective_inertia_diagonal']=[1,1,1];forcing['damping_matrix_prior']=[[0,0,0] for _ in range(3)]
        forcing_file='spectral_response/ship0.json';forcing_hash=write(forcing_file,forcing)
        response=dict(model='incident_pressure_hull_v1',hull_file=hull_file,hull_sha256=hull_hash,forcing_file=forcing_file,forcing_sha256=forcing_hash)
        fleet=dict(seakeeping_mode='spectral_pressure',audit=dict(passed=True),ocean_forcing=ocean,scene_sha256='2'*64,sample_hz=120,clip_duration_s=4/120,
                   actors=[dict(id='ship0',**{'class':'ship'},seakeeping_mode='spectral_pressure',spectral_response=response)],
                   seakeeping_environment_file='seakeeping_environment.json')
        fleet['seakeeping_environment_sha256']=write(fleet['seakeeping_environment_file'],dict(kind='truthtracks_spectral_seakeeping_environment_v1',scene_sha256=fleet['scene_sha256'],ocean_forcing=ocean))
        manifest['fleet_provenance']=fleet;return manifest

    def test_matching_pressure_clip_and_preserved_hull_forcing_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest=self.spectral_ship(directory)
            result=validate_samples(self.lines,manifest,self.samples,directory)
            self.assertEqual(result['ship_forcing']['ships'],1)
            self.assertEqual(result['ship_forcing']['files_verified'],4)

    def test_pressure_clip_different_ocean_or_legacy_mode_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest=self.spectral_ship(directory)
            for key,value in [('grid',64),('wind_u10_mps',12),('fetch_m',100000),('wind_from_deg',90),('seed',3)]:
                altered=copy.deepcopy(manifest);altered['fleet_provenance']['ocean_forcing'][key]=value
                with self.subTest(key=key),self.assertRaises(AssertionError):validate_samples(self.lines,altered,self.samples,directory)
            manifest['fleet_provenance']['seakeeping_mode']='bem_linear'
            with self.assertRaises(AssertionError):validate_samples(self.lines,manifest,self.samples,directory)

    def test_changed_provenance_bytes_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest=self.spectral_ship(directory)
            response=manifest['fleet_provenance']['actors'][0]['spectral_response']
            path=Path(directory)/response['forcing_file'];path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaises(AssertionError):validate_samples(self.lines,manifest,self.samples,directory)

    def test_rehashed_force_history_must_still_balance_mass_damping_and_load(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest=self.spectral_ship(directory)
            response=manifest['fleet_provenance']['actors'][0]['spectral_response'];proof_path=Path(directory)/response['forcing_file'];forcing=json.loads(proof_path.read_bytes())
            history=forcing['force_history'];history_path=Path(directory)/history['file'];values=list(struct.unpack('<65d',history_path.read_bytes()));values[7]=1.
            payload=struct.pack('<65d',*values);history_path.write_bytes(payload);history['sha256']=hashlib.sha256(payload).hexdigest()
            payload=json.dumps(forcing,sort_keys=True).encode();proof_path.write_bytes(payload);response['forcing_sha256']=hashlib.sha256(payload).hexdigest()
            with self.assertRaises(AssertionError):validate_samples(self.lines,manifest,self.samples,directory)

    def repeated_captures(self,root):
        paths=[Path(root)/name for name in ['20261017T120000_12345678','20261017T120001_87654321']];parts=[];manifests=[]
        for path in paths:
            path.mkdir();manifest=copy.deepcopy(self.manifest);manifest['image_export']=dict(status='complete',actual_frames=1,expected_frames=1)
            manifest['spectral_ocean']['appearance']=dict(model='truthtracks_crest_foam_frozen_band_history_v1')
            (path/'manifest.json').write_text(json.dumps(manifest))
            with (path/'image_samples.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(self.samples[0]));writer.writeheader();writer.writerows(self.samples)
            lines=self.lines.replace('textures=4','textures=4 micro_phases=2')
            parts.append(f'TruthTracks: Recording to {path}\nTRUTHTRACKS_RUN_FINISHED complete=1 write_error=0 frames=1 targets=0 output={path}\n{lines}\nTruthTracks: Dataset saved: 1/1 RGB frames, tracks and camera metadata in {path}\nTRUTHTRACKS_IMAGES_FINISHED success=1 frames=1 expected=1\n')
            manifests.append(manifest)
        return ''.join(parts),paths,manifests,parts

    def test_repeated_capture_log_binds_every_complete_group_to_its_directory(self):
        with tempfile.TemporaryDirectory() as root:
            text,paths,manifests,_=self.repeated_captures(root)
            result=validate_samples(text,manifests[0],self.samples,paths[0])
            self.assertEqual(result['log_runs_verified'],2)
            self.assertEqual(result['sample_bindings'],2)
            self.assertEqual(result['selected_log_run'],paths[0].name)
            with self.assertRaises(AssertionError):validate_samples(text,manifests[0],self.samples)

    def test_repeat_group_duplicates_missing_completion_and_wrong_identity_are_refused(self):
        with tempfile.TemporaryDirectory() as root:
            text,paths,manifests,parts=self.repeated_captures(root)
            duplicate=parts[1].replace('TruthTracks: Dataset saved:',self.lines.splitlines()[0]+' micro_phases=2\nTruthTracks: Dataset saved:')
            variants=[parts[0]+duplicate,text.rsplit('TRUTHTRACKS_IMAGES_FINISHED',1)[0],
                      parts[0]+parts[1].replace('success=1','success=0'),text.replace(str(paths[1]),str(paths[0])),
                      parts[0]+parts[1].replace('micro_phases=2','micro_phases=1')]
            for variant in variants:
                with self.subTest(text=variant[-90:]),self.assertRaises(AssertionError):validate_samples(variant,manifests[0],self.samples,paths[0])

    def test_repeat_group_changed_field_snapshot_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            text,paths,manifests,_=self.repeated_captures(root)
            manifests[1]['spectral_ocean']['materials'][0]['fields'][0]['texture']='another_generated_field'
            (paths[1]/'manifest.json').write_text(json.dumps(manifests[1]))
            with self.assertRaises(AssertionError):validate_samples(text,manifests[0],self.samples,paths[0])

    def test_context_cannot_bind_different_generated_field(self):
        altered=copy.deepcopy(self.manifest);altered['spectral_ocean']['materials'][1]['fields'][0]['texture']='another_field'
        with self.assertRaises(AssertionError):validate_samples(self.lines,altered,self.samples)

    def test_cascade_order_and_texture_resolution(self):
        for key,value in [('cascade',3),('size',64)]:
            altered=copy.deepcopy(self.manifest);altered['spectral_ocean']['materials'][0]['fields'][0][key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):validate_samples(self.lines,altered,self.samples)

    def test_invalid_or_overstated_model_metadata(self):
        for key,value in [('grid',127),('seed',2**32),('lengths_m',[50,200,1000,4000]),
                          ('expected_represented_hs_m',float('nan')),('photorealism_accepted',True),
                          ('ship_forcing_integrated',True),('model','calibrated_ocean')]:
            altered=copy.deepcopy(self.manifest);altered['spectral_ocean'][key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):validate_samples(self.lines,altered,self.samples)

    def test_inland_nonapplication_requires_no_coastal_records(self):
        altered=copy.deepcopy(self.manifest);altered['spectral_ocean']['applied']=False
        self.assertFalse(validate_samples('',altered,self.samples)['applied'])
        with self.assertRaises(AssertionError):validate_samples(self.lines,altered,self.samples)


if __name__=='__main__':unittest.main()
