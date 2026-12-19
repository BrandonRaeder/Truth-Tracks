"""Synthetic validator corruption fixtures; not native GPU/appearance evidence."""
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from storm_replay import (AUTHOR_FILES,EMPTY_HASH,MODEL,NATIVE_FILES,PATHS,flash_position,
                          flash_reference,f32,pulse_mean,validate)


class StormReplayTests(unittest.TestCase):
    def setUp(self):
        parent=Path(__file__).resolve().parents[1]/'Saved/Diagnostics';parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent);self.folder=Path(self.temp.name)
        native={path:'1'*64 for path in NATIVE_FILES};assets={p:native[p] for p in native if p.endswith(('TruthStormEffects.h','TruthStormEffects.cpp','TruthStormMath.h'))}
        materials={}
        for kind,path in PATHS.items():
            file='Content/'+path.split('.')[0][6:]+'.uasset';assets[file]='2'*64
            materials[kind]=dict(path=path,file=file,bytes=100,sha256='2'*64,material_domain='surface',shading='unlit',blend='translucent' if kind=='rain' else 'opaque',two_sided=True,depth_test=True,material_time=False,textures=0,radiance_parameter='StormRainRadiance' if kind=='rain' else 'StormBoltRadiance',radiance_default=1 if kind=='rain' else 0)
        spec=dict(schema_version=1,passed=True,materials=materials,source_sha256={p:'3'*64 for p in AUTHOR_FILES},rain_depth_fade_cm=15,rain_mask_code_sha256='4'*64)
        proof=dict(version=1,model=MODEL,enabled=True,ready=True,rain_amount=.75,wind_mps=18,wind_from_deg_true=270,seed=42,lightning_enabled=True,lightning_rate_hz=1.,origin_altitude_asl_m=5.,cloud_base_asl_m=700.,maximum_streaks=4096,patch_radius_m=36,patch_half_height_m=18,prescribed_fall_speed_mps=9,materials=PATHS,material_radiance_readback_valid=True,assets=dict(rain_material=PATHS['rain'],bolt_material=PATHS['lightning'],depth_test_enabled=True,sha256=assets),material_spec_file='storm_material_spec.json',material_spec=spec,native_source_sha256=native,sample_file='storm_samples.jsonl')
        self.manifest=dict(storm_effects=proof,clouds=dict(enabled=True),duration_s=2.,image_export=dict(frame_rate_hz=2,temporal_samples=4,exposure_s=.5),celestial_lighting=dict(sun_directional_lux=120000.,moon_directional_lux=0.))
        self.samples=[];self.rows=[]
        for frame in range(4):
            for sample in range(4):
                time=frame*.5+(sample+.5)*.125;flash,event=flash_reference(proof,time,.125);active=flash>0
                camera=[0.,0.,15.];position=flash_position(proof,event) if active else [0.]*3
                distance2=max(10000.,sum((a-b)**2 for a,b in zip(camera,position)));radiance=min(64.,48+.002*3e8*flash/distance2+.0001)
                image=dict(frame=frame,temporal_sample=sample,time_s=time,camera_east_m=camera[0],camera_north_m=camera[1],camera_up_m=camera[2]);self.samples.append(image)
                row={k:copy.deepcopy(v) for k,v in proof.items() if k not in ('material_spec_file','material_spec','native_source_sha256','sample_file')}
                row.update(frame=frame,temporal_sample=sample,time_s=time,sample_bin_s=.125,cloud_glow_bound=True,rain_streaks=10,rain_candidates=20,rain_floor_clipped=2,rain_radiance_proxy=radiance,bolt_radiance=50000*flash,flash_mean=flash,bolt_event=event,point_light_candela=f32(3e8*flash),rain_radiance_readback=f32(radiance),bolt_radiance_readback=f32(50000*flash),
                    geometry=dict(rain=dict(vertices=40,triangles=20,sha256='5'*64,visible=True),lightning=dict(vertices=200 if active else 0,triangles=100 if active else 0,sha256='6'*64 if active else EMPTY_HASH,visible=active)),
                    point_light=dict(visible=active,intensity=f32(3e8*flash),intensity_units='candelas',attenuation_radius_m=2500,casts_shadows=True,inverse_squared_falloff=True,volumetric_scattering_intensity=1,position_enu_m=position),
                    cloud_lightning_position_enu_radius_m=[f32(v) for v in position]+[2500.] if active else [0.]*4,
                    cloud_lightning_emission_per_m=[f32(scale*flash) for scale in (1400,1600,2000)]+[0.] if active else [0.]*4)
                self.rows.append(row)

    def tearDown(self):self.temp.cleanup()

    def run_fixture(self,manifest=None,rows=None):
        manifest=manifest or self.manifest;rows=self.rows if rows is None else rows
        (self.folder/'storm_material_spec.json').write_text(json.dumps(manifest['storm_effects']['material_spec']))
        (self.folder/'storm_samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return validate(self.folder,manifest,self.samples)

    def test_complete_actual_schema_with_flash_and_no_flash_bins(self):
        result=self.run_fixture();self.assertTrue(result['passed']);self.assertGreater(result['flash_shutter_samples'],0)
        self.assertLess(result['flash_shutter_samples'],len(self.rows));self.assertEqual(result['shutter_samples'],16)

    def test_independent_pulse_integral_matches_numerical_subbin_quadrature(self):
        start=.823;centre=.94;width=.125;n=20000;step=width/n
        reference=0.
        for i in range(n):
            t=centre-width/2+(i+.5)*step
            for offset,duration,weight in ((0.,.075,1.),(.115,.045,.55),(.195,.06,.28)):
                phase=(t-start-offset)/duration
                if 0<phase<1:reference+=weight*(.5-.5*math.cos(2*math.pi*phase))/n
        self.assertAlmostEqual(pulse_mean(centre,width,start),reference,delta=2e-9)

    def test_missing_duplicate_and_reordered_rows_are_rejected(self):
        for rows in (self.rows[:-1],self.rows[:-1]+[self.rows[0]],list(reversed(self.rows))):
            with self.subTest(count=len(rows)),self.assertRaises(AssertionError):self.run_fixture(rows=rows)

    def test_wrong_clock_bin_and_config_are_rejected(self):
        for key,value in (('time_s',.01),('sample_bin_s',.5),('wind_mps',19.)):
            rows=copy.deepcopy(self.rows);rows[0][key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):self.run_fixture(rows=rows)

    def test_readiness_binding_and_geometry_corruption_are_rejected(self):
        mutations=[lambda r:r.update(ready=False),lambda r:r.update(cloud_glow_bound=False),lambda r:r['geometry']['rain'].update(vertices=44),lambda r:r['geometry']['rain'].update(sha256='not-a-hash'),lambda r:r.update(rain_candidates=-1)]
        for mutate in mutations:
            rows=copy.deepcopy(self.rows);mutate(rows[0])
            with self.assertRaises(AssertionError):self.run_fixture(rows=rows)

    def test_wrong_light_emission_and_native_material_readbacks_are_rejected(self):
        index=next(i for i,r in enumerate(self.rows) if r['flash_mean']>0)
        mutations=[lambda r:r.update(point_light_candela=3),lambda r:r['point_light'].update(intensity=3),lambda r:r['cloud_lightning_emission_per_m'].__setitem__(0,0),lambda r:r.update(material_radiance_readback_valid=False),lambda r:r.update(rain_radiance_readback=0),lambda r:r.update(flash_mean=0)]
        for mutate in mutations:
            rows=copy.deepcopy(self.rows);mutate(rows[index])
            with self.assertRaises(AssertionError):self.run_fixture(rows=rows)

    def test_malformed_material_and_source_provenance_is_rejected(self):
        mutations=[lambda p:p['material_spec']['materials']['rain'].update(depth_test=False),lambda p:p['material_spec']['materials']['rain'].update(file='../other.uasset'),lambda p:p['native_source_sha256'].update({'Source/TruthTracks/TruthStormMath.h':'bad'}),lambda p:p['assets']['sha256'].update({'Content/Materials/M_TruthRain.uasset':'9'*64})]
        for mutate in mutations:
            manifest=copy.deepcopy(self.manifest);mutate(manifest['storm_effects'])
            with self.assertRaises(AssertionError):self.run_fixture(manifest=manifest)

    def test_earlier_or_disabled_records_remain_explicitly_inapplicable(self):
        self.assertFalse(validate(self.folder,{},[])['applicable'])
        self.assertFalse(validate(self.folder,dict(storm_effects=dict(enabled=False)),[])['applicable'])
        with self.assertRaises(AssertionError):validate(self.folder,dict(storm_effects=dict(enabled=False,sample_file='storm_samples.jsonl')),[])


if __name__=='__main__':unittest.main()
