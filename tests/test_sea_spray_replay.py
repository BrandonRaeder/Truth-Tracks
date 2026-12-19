"""MIT: synthetic native-schema fixtures and four focused corruption groups."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from sea_spray_replay import ASSET_FILES,AUTHOR_FILES,MODEL,NATIVE_FILES,PACKAGE,PATH,SPECTRUM,validate


class SeaSprayReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'Saved/Diagnostics',prefix='sea_spray_replay_test_')
        self.folder=Path(self.temp.name)
        material=dict(path=PATH,file=PACKAGE,sha256='2'*64,bytes=100,
            material_domain='surface',shading='default_lit',blend='translucent',lighting_mode='surface_per_pixel_lighting',
            translucency_pass='before_dof',two_sided=True,depth_test=True,per_pixel_fog=True,cloud_fogging=True,
            vertex_fog=True,velocity_output=False,emissive=False,material_time=False,textures=0,roughness=.7,specular=.2,
            depth_fade_cm=35.,input_names=['UV','Alpha'],mask_code_sha256='4'*64,
            graph_node_classes=dict(MaterialExpressionVertexColor=1,MaterialExpressionConstant=2,
                MaterialExpressionTextureCoordinate=1,MaterialExpressionCustom=1,MaterialExpressionDepthFade=1))
        spec=dict(schema_version=1,passed=True,material=material,source_sha256={path:'3'*64 for path in AUTHOR_FILES})
        assets={path:'1'*64 for path in ASSET_FILES};assets[PACKAGE]='2'*64
        proof=dict(version=1,model=MODEL,enabled=True,ready=True,strength=1.2,time_s=0,sample_bin_s=0,water_local_m=0,
            grid=128,seed=4294967284,wind_u10_mps=33.,wind_from_deg=270.,fetch_m=400000.,lengths_m=[47.3,211.7,947.9,4273.1],
            realized_mode_energy_hs_m=14.,radius_m=250.,lattice_cell_m=14.,birth_bucket_s=.25,lifetime_s=2.,maximum_ribbons=2048,
            candidates=10,crest_births=4,submerged_fragments_rejected=2,ribbons=4,cached_birth_frames=8,cpu_frames_built_last_update=1,
            camera_enu_m=[0.,0.,25.],material_readback_valid=True,material=PATH,
            geometry=dict(vertices=16,triangles=8,sha256='5'*64,visible=True),assets=dict(material=PATH,sha256=assets),
            material_spec=spec,material_spec_file='sea_spray_material_spec.json',
            native_source_sha256={path:'1'*64 for path in NATIVE_FILES},sample_file='ocean_breaker_samples.jsonl')
        ocean=dict(applied=True,model='truthtracks_deep_water_jonswap_fft_v2',grid=128,seed=-12,wind_u10_mps=33.,wind_from_deg=270.,fetch_m=400000.,
            lengths_m=proof['lengths_m'],realized_mode_energy_hs_m=14.,source_sha256={SPECTRUM:'1'*64},wave_breakers=proof)
        self.manifest=dict(spectral_ocean=ocean,duration_s=2.,image_export=dict(frame_rate_hz=2.,temporal_samples=2,exposure_s=.25),water_level_model=dict(mode='static'))
        self.samples=[];self.rows=[]
        for frame in range(4):
            for sample in range(2):
                time=frame*.5+(sample+.5)*.125
                self.samples.append(dict(frame=frame,temporal_sample=sample,time_s=time,camera_east_m=0.,camera_north_m=0.,camera_up_m=25.))
                row={key:copy.deepcopy(value) for key,value in proof.items() if key not in ['material_spec','material_spec_file','native_source_sha256','sample_file']}
                row.update(frame=frame,temporal_sample=sample,time_s=time,sample_bin_s=.125)
                self.rows.append(row)

    def tearDown(self):self.temp.cleanup()

    def run_fixture(self,manifest=None,rows=None):
        manifest=self.manifest if manifest is None else manifest;rows=self.rows if rows is None else rows
        proof=manifest['spectral_ocean']['wave_breakers']
        (self.folder/'sea_spray_material_spec.json').write_text(json.dumps(proof['material_spec']))
        (self.folder/'ocean_breaker_samples.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        return validate(self.folder,manifest,self.samples)

    def test_complete_schema_negative_seed_and_historical_or_disabled_runs(self):
        proof=self.run_fixture();self.assertTrue(proof['passed']);self.assertEqual(proof['shutter_samples'],8)
        self.assertFalse(proof['material']['all_current_workspace_hashes_match'])
        # Current workspace hashes intentionally differ from synthetic recorded
        # hashes; that is reported and must not invalidate an older recording.
        (self.folder/'ocean_breaker_samples.jsonl').unlink()
        self.assertFalse(validate(self.folder,{},[])['applicable'])
        self.assertFalse(validate(self.folder,dict(spectral_ocean=dict(wave_breakers=dict(enabled=False,strength=0))),[])['applicable'])

    def test_sparse_v2_material_and_historical_v1_have_distinct_exact_graphs(self):
        manifest=copy.deepcopy(self.manifest)
        material=manifest['spectral_ocean']['wave_breakers']['material_spec']['material']
        material.update(mask_model='sparse_world_plumes_v2',input_names=['UV','Alpha','World'])
        material['graph_node_classes']['MaterialExpressionWorldPosition']=1
        self.assertTrue(self.run_fixture(manifest=manifest)['passed'])
        del material['graph_node_classes']['MaterialExpressionWorldPosition']
        with self.assertRaises(AssertionError):self.run_fixture(manifest=manifest)
        material['graph_node_classes']['MaterialExpressionWorldPosition']=1
        material['mask_model']='unknown_shape'
        with self.assertRaises(AssertionError):self.run_fixture(manifest=manifest)

    def test_missing_duplicate_reordered_clock_bin_or_camera_rows_are_refused(self):
        for rows in [self.rows[:-1],self.rows[:-1]+[self.rows[0]],list(reversed(self.rows))]:
            with self.assertRaises(AssertionError):self.run_fixture(rows=rows)
        for key,value in [('time_s',.1),('sample_bin_s',.25),('camera_enu_m',[1.,0.,25.]),('ready',False),('material_readback_valid',False)]:
            rows=copy.deepcopy(self.rows);rows[0][key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):self.run_fixture(rows=rows)

    def test_any_changed_forcing_or_actor_capacity_is_refused(self):
        changes=[('grid',64),('seed',12),('wind_u10_mps',32.),('fetch_m',500000.),('wind_from_deg',260.),
            ('lengths_m',[47.3,211.7,947.9,4200.]),('realized_mode_energy_hs_m',15.),('strength',1.1),
            ('cached_birth_frames',9),('cpu_frames_built_last_update',10),('ribbons',2049)]
        for key,value in changes:
            rows=copy.deepcopy(self.rows);rows[0][key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):self.run_fixture(rows=rows)

    def test_material_source_binding_and_geometry_corruption_are_refused(self):
        changes=[lambda row:row['geometry'].update(vertices=20),lambda row:row['geometry'].update(triangles=10),
            lambda row:row['geometry'].update(sha256='not-a-hash'),lambda row:row['geometry'].update(visible=False),
            lambda row:row['assets']['sha256'].update({PACKAGE:'9'*64})]
        for mutate in changes:
            rows=copy.deepcopy(self.rows);mutate(rows[0])
            with self.assertRaises(AssertionError):self.run_fixture(rows=rows)
        changes=[lambda proof:proof['material_spec']['material'].update(shading='unlit'),
            lambda proof:proof['material_spec']['material'].update(depth_test=False),
            lambda proof:proof['material_spec']['material'].update(file='../other.uasset'),
            lambda proof:proof['native_source_sha256'].update({'Source/TruthTracks/TruthBreakerMath.h':'9'*64}),
            lambda proof:proof['assets']['sha256'].update({SPECTRUM:'9'*64}),
            lambda proof:proof['material_spec']['source_sha256'].update({'../unsafe.py':'9'*64})]
        for mutate in changes:
            manifest=copy.deepcopy(self.manifest);mutate(manifest['spectral_ocean']['wave_breakers'])
            with self.assertRaises(AssertionError):self.run_fixture(manifest=manifest)


if __name__=='__main__':unittest.main()
