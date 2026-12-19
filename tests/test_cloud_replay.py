import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from cloud_replay import PERIODS,phases,validate,validate_renderer_ownership,validate_sky_ambient_occlusion


class CloudReplayTests(unittest.TestCase):
    def test_sky_cloud_ambient_occlusion_readbacks_and_diagnostic_are_consistent(self):
        proof=dict(sky_ambient_occlusion=dict(version=1,readback_valid=True,enabled=True,diagnostic_disabled=False,renderer_cvar=1,
            skylights=[dict(component='/Game/Maps/Test.SkyLight.Light',enabled=True,realtime_capture=True,strength=1.,extent_km=150.,resolution_scale=1.,aperture_scale=.05)]))
        rows=[dict(sky_cloud_ao_enabled='1',sky_cloud_ao_lights='1') for _ in range(3)]
        self.assertTrue(validate_sky_ambient_occlusion(proof,rows)['passed'])
        for field,value in [('enabled',False),('readback_valid',False),('renderer_cvar',0)]:
            bad=copy.deepcopy(proof);bad['sky_ambient_occlusion'][field]=value
            with self.subTest(field=field),self.assertRaises(AssertionError):validate_sky_ambient_occlusion(bad,rows)
        bad=copy.deepcopy(proof);bad['sky_ambient_occlusion']['skylights'][0]['extent_km']=0
        with self.assertRaises(AssertionError):validate_sky_ambient_occlusion(bad,rows)
        badrows=copy.deepcopy(rows);badrows[1]['sky_cloud_ao_enabled']='0'
        with self.assertRaises(AssertionError):validate_sky_ambient_occlusion(proof,badrows)
        off=copy.deepcopy(proof);off['sky_ambient_occlusion'].update(enabled=False,diagnostic_disabled=True);off['sky_ambient_occlusion']['skylights'][0]['enabled']=False
        self.assertFalse(validate_sky_ambient_occlusion(off,[dict(sky_cloud_ao_enabled='0',sky_cloud_ao_lights='1')])['enabled'])
        with self.assertRaises(AssertionError):validate_sky_ambient_occlusion({},rows)

    def test_nested_mrq_and_outer_priorities_must_restore_or_preserve_external_change(self):
        temp=0x0f000000;console=0x10000000
        names={'r.VolumetricRenderTarget':0.,'r.VolumetricCloud.ShadowMap.TemporalFiltering.NewFrameWeight':1.,'r.SkyLight.RealTimeReflectionCapture.TimeSlice':0.}
        job=[];outer=[]
        for name,value in names.items():
            job.append(dict(name=name,outer_value=str(value),outer_priority=temp,job_owned_priority=console,
                after_super_setup_value='1' if name=='r.VolumetricRenderTarget' else str(value),applied_value=str(value),applied_priority=console,
                after_super_teardown_value=str(value),after_super_teardown_priority=console,restored_to_outer=True,restored_value=str(value),restored_priority=temp))
            outer.append(dict(name=name,owned_priority=temp,baseline_value='1',baseline_priority=0,restored_to_baseline=True,actual_value='1',actual_priority=0))
        manifest=dict(clouds=dict(enabled=True,native_source_sha256={name:'1'*64 for name in ['Source/TruthTracks/TruthAtmosphereGameOverrides.h','Source/TruthTracks/TruthAtmosphereGameOverrides.cpp']}),
            atmosphere_pipeline=dict(version=1,model='truthtracks_owned_mrq_atmosphere_guard_v1',setup_readback_valid=True,teardown_completed=True,teardown_readback_valid=True,cvars=job),
            atmosphere_restore=dict(version=1,passed=True,cvars=outer))
        self.assertTrue(validate_renderer_ownership(manifest)['passed'])
        for group,column,value in [('atmosphere_pipeline','restored_priority',console),('atmosphere_pipeline','after_super_teardown_value','1'),('atmosphere_restore','actual_priority',temp)]:
            changed=copy.deepcopy(manifest);changed[group]['cvars'][0][column]=value
            with self.subTest(group=group,column=column),self.assertRaises(AssertionError):validate_renderer_ownership(changed)
        changed=copy.deepcopy(manifest);changed['atmosphere_pipeline']['cvars'].pop()
        with self.assertRaises(AssertionError):validate_renderer_ownership(changed)
        changed=copy.deepcopy(manifest)
        changed['atmosphere_pipeline']['cvars'][0].update(external_change_preserved=True,external_value='1',external_priority=console,restored_value='1',restored_priority=console)
        changed['atmosphere_restore']['cvars'][0].update(external_change_detected=True,external_change_preserved=True,external_value='1',external_priority=console,actual_value='1',actual_priority=console)
        self.assertEqual(validate_renderer_ownership(changed)['external_changes_preserved'],2)
        changed['atmosphere_restore']['cvars'][0]['external_change_preserved']=False
        with self.assertRaises(AssertionError):validate_renderer_ownership(changed)
        # Fog-only exports still need the nested ownership proof even though
        # they have no enabled-cloud shader/phase sample file.
        fog=copy.deepcopy(manifest);fog['clouds']=dict(enabled=False);fog['fog_layer']=dict(enabled=True)
        fog['atmosphere_pipeline']['cvars']=[dict(job[0],name='r.VolumetricFog.TemporalReprojection',after_super_setup_value='0')]
        fog['atmosphere_restore']['cvars']=[dict(outer[0],name='r.VolumetricFog.TemporalReprojection')]
        self.assertEqual(validate_renderer_ownership(fog)['job_cvars'],1)
        fog['atmosphere_restore']['cvars'][0]['actual_priority']=console
        with self.assertRaises(AssertionError):validate_renderer_ownership(fog)
        empty=copy.deepcopy(manifest);empty['clouds']=dict(enabled=False);empty['atmosphere_pipeline']['cvars']=[];del empty['atmosphere_restore']
        self.assertEqual(validate_renderer_ownership(empty)['job_cvars'],0)

    def fixture(self,directory):
        folder=Path(directory)
        spec=dict(passed=True,material=dict(path='/Game/Materials/M_TruthClouds.M_TruthClouds',file='Content/Materials/M_TruthClouds.uasset',sha256='1'*64),textures={},source_sha256={'tools/original_clouds.py':'2'*64})
        textures=[]
        for name,size in [('CloudShapeNoise128',128),('CloudErosionNoise32',32)]:
            path=f'/Game/Atmosphere/{name}.{name}'
            spec['textures'][name]=dict(path=path,file=f'Content/Atmosphere/{name}.uasset',sha256='3'*64,dimensions=[size]*3)
            textures.append(dict(parameter=name,path=path,dimensions=[size]*3,srgb=False))
        payload=json.dumps(spec).encode();(folder/'cloud_material_spec.json').write_bytes(payload)
        proof=dict(version=1,enabled=True,photorealism_accepted=False,preset=1,quality=1,seed=42,noise_periods_m=list(PERIODS),
            coverage=.45,base_altitude_asl_m=1500,thickness_m=2500,extinction_per_m=.02,wind_mps=10,wind_from_deg_true=270,
            origin_altitude_asl_m=2100,planet_radius_km=6371,cirrus_coverage=0,cirrus_base_asl_m=8000,cirrus_thickness_m=1200,
            model='truthtracks_native_procedural_cloud_v1',material=spec['material']['path'],spec_file='cloud_material_spec.json',spec_sha256=hashlib.sha256(payload).hexdigest(),spec=spec,textures=textures,
            native_source_sha256={'Source/TruthTracks/TruthClouds.cpp':'4'*64},layer_bottom_asl_km=1.5,layer_height_km=2.5,
            per_sample_atmospheric_transmittance=True,dataset_history_policy_configured=True,effective_view_sample_scale=2,
            effective_reflection_sample_scale=.75,effective_shadow_sample_scale=2,sample_file='cloud_samples.csv',renderer_cvars={
                'r.VolumetricRenderTarget':0,'r.VolumetricCloud.ShadowMap.TemporalFiltering.NewFrameWeight':1,
                'r.SkyLight.RealTimeReflectionCapture.TimeSlice':0,'r.VolumetricFog.TemporalReprojection':0})
        manifest=dict(clouds=proof,latitude=47.5792,longitude=-122.4093)
        samples=[dict(frame=0,temporal_sample=i,time_s=time) for i,time in enumerate([0.,.005,86399.8])]
        rows=[];names=[band+'_'+axis for band in ['weather','shape','erosion'] for axis in ['x','y','z']]
        for sample in samples:
            rows.append(dict(**sample,**dict(zip(names,phases(proof,sample['time_s'],manifest['latitude'],manifest['longitude']))),
                             render_target=0,shadow_new_frame_weight=1,fog_reprojection=0,skylight_timeslice=0,sun_cloud_shadow=1,moon_cloud_shadow=1))
        self.write_rows(folder,rows);return manifest,samples,rows

    def write_rows(self,folder,rows):
        with (Path(folder)/'cloud_samples.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

    def test_geographic_cloud_phases_obey_physical_wind_and_altitude_shifts(self):
        proof=dict(seed=-17,wind_mps=20,wind_from_deg_true=270,origin_altitude_asl_m=100.)
        before=phases(proof,86399.8,47.,-122.);after=phases(proof,86399.9,47.,-122.)
        for band,period in enumerate(PERIODS):
            self.assertAlmostEqual(math.remainder(after[3*band]-before[3*band],1),-2/period,delta=1e-7)
            self.assertAlmostEqual(math.remainder(after[3*band+1]-before[3*band+1],1),0,delta=1e-7)
        higher=phases(dict(proof,origin_altitude_asl_m=2100),86399.8,47.,-122.)
        for band,period in enumerate(PERIODS):self.assertAlmostEqual(math.remainder(higher[3*band+2]-before[3*band+2]-2000/period,1),0,delta=1e-7)

    def test_recorded_phases_materials_datum_and_history_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest,samples,_=self.fixture(directory);result=validate(Path(directory),manifest,samples)
            self.assertTrue(result['passed']);self.assertEqual(result['shutter_samples'],3)
            changed=copy.deepcopy(manifest);changed['clouds']['layer_bottom_asl_km']=3.6
            with self.assertRaises(AssertionError):validate(Path(directory),changed,samples)
            changed=copy.deepcopy(manifest);changed['clouds']['renderer_cvars']['r.VolumetricRenderTarget']=1
            with self.assertRaises(AssertionError):validate(Path(directory),changed,samples)

    def test_wrong_wind_clock_or_reprojected_samples_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest,samples,rows=self.fixture(directory)
            for column,value in [('weather_x',.123),('time_s',.01),('render_target',1),('shadow_new_frame_weight',.1)]:
                changed=copy.deepcopy(rows);changed[0][column]=value;self.write_rows(directory,changed)
                with self.subTest(column=column),self.assertRaises(AssertionError):validate(Path(directory),manifest,samples)


if __name__=='__main__':unittest.main()
