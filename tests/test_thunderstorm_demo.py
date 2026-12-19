"""MIT: command-only full mixed fleet storm plan; never starts Unreal/FFmpeg."""
import copy
import hashlib
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from run_thunderstorm_demo import build_plan


class LaunchIntercept(Exception):
    def __init__(self,command):self.command=command


class ThunderstormDemoTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'Saved/Diagnostics',prefix='storm_plan_test_')
        self.folder=Path(self.temp.name);self.scenes=self.folder/'scenes';self.scenes.mkdir()
        self.scene=self.scenes/'generic_fixture.json';self.scene.write_text('{"original_mock_scene":true}\n')
        self.fleet=dict(ships=8,large_ships=9,aircraft=1,duration_s=12,static_water=True,
            utc='2026-01-15T22:00:00Z',scene_sha256=hashlib.sha256(self.scene.read_bytes()).hexdigest(),
            requested_models=dict(aircraft='BlendSwap_MQ9_Reaper'),
            ocean_forcing=dict(grid=256,wind_u10_mps=33.,fetch_m=400000.,wind_from_deg=270.,seed=42),
            actors=[dict(id=f'ship_{i:04d}',**{'class':'ship'},visual_model=f'Ship_Fixture{i}') for i in range(17)]
                +[dict(id='aircraft_0000',**{'class':'aircraft'},visual_model='BlendSwap_MQ9_Reaper')])
        (self.folder/'camera_all_ships_low.json').write_text(json.dumps(dict(camera_model=dict(focal_length_mm=28))))
        self.save_fleet()
        self.args=SimpleNamespace(tag='unit_storm',fleet_folder=self.folder,camera='camera_all_ships_low.json',
            scene=None,scene_directory=self.scenes,iso=100.,aperture=22.,fog_range=1800.,fog_height=350.,
            ocean_water_darkening=3.,ocean_breakers=1.4,final=False)

    def tearDown(self):self.temp.cleanup()
    def save_fleet(self):(self.folder/'manifest.json').write_text(json.dumps(self.fleet))
    def option(self,command,name):return command[command.index(name)+1]

    def test_17_ships_and_mq9_share_exact_scene_utc_and_optical_controls(self):
        plan=build_plan(self.args);command=plan['command']
        for flag,value in [('--ships','8'),('--large-ships','9'),('--aircraft','1'),('--aircraft-model','BlendSwap_MQ9_Reaper'),
            ('--utc','2026-01-15T22:00:00Z'),('--scene','generic_fixture'),('--fog-range','1800.0'),('--fog-height','350.0'),
            ('--ocean-water-darkening','3.0'),('--ocean-breakers','1.4')]:self.assertEqual(self.option(command,flag),value)
        self.assertEqual(Path(self.option(command,'--scene-directory')),self.scenes)
        self.assertEqual(len(plan['models']),18)
        self.assertIn('--static-water',command)
        # Run the real export parser with process launch intercepted. This
        # proves every produced flag is accepted without invoking UE.
        def intercept(command,**unused):raise LaunchIntercept(command)
        with patch.object(sys,'argv',command[1:]),patch('subprocess.Popen',side_effect=intercept):
            with self.assertRaises(LaunchIntercept) as launched:
                runpy.run_path(str(ROOT/'tools/run_dataset_export.py'),run_name='__main__')
        self.assertIn('-TTAircraft=1',launched.exception.command)
        self.assertIn('-TTAircraftModel=BlendSwap_MQ9_Reaper',launched.exception.command)

    def test_preview_and_final_preserve_camera_scene_duration_and_shutter(self):
        preview=build_plan(self.args);self.args.final=True;final=build_plan(self.args)
        self.assertEqual((preview['fps'],preview['samples'],preview['resolution']),(12,4,[960,540]))
        self.assertEqual((final['fps'],final['samples'],final['resolution']),(24,8,[1280,720]))
        for key in ['scene_file','scene_sha256','utc','models','duration_s','aircraft_model']:self.assertEqual(preview[key],final[key])
        for flag in ['--exposure','--camera-path','--focal-length','--fog-range','--fog-height']:
            self.assertEqual(self.option(preview['command'],flag),self.option(final['command'],flag))

    def test_prepared_wind_settings_reach_native_parser(self):
        self.fleet['aircraft_wind']=dict(u10_mps=33.,from_deg=270.,roughness_m=.0002,turbulence_rms_mps=2.,seed=42,warmup_s=20.,max_crab_deg=50.)
        self.save_fleet();plan=build_plan(self.args);command=plan['command']
        def intercept(command,**unused):raise LaunchIntercept(command)
        with patch.object(sys,'argv',command[1:]),patch('subprocess.Popen',side_effect=intercept):
            with self.assertRaises(LaunchIntercept) as launched:
                runpy.run_path(str(ROOT/'tools/run_dataset_export.py'),run_name='__main__')
        native=launched.exception.command
        for option in ['-TTAircraftWind','-TTAircraftWindU10=33.0','-TTAircraftWindFrom=270.0','-TTAircraftWindRoughness=0.0002',
            '-TTAircraftTurbulenceRMS=2.0','-TTAircraftWindSeed=42','-TTAircraftWindWarmup=20.0','-TTAircraftMaxCrab=50.0']:
            self.assertIn(option,native)

    def test_reflection_and_microdetail_reach_actual_export_parser(self):
        self.args.water_reflections=3;self.args.ocean_micro_detail=.65
        plan=build_plan(self.args);command=plan['command']
        self.assertEqual(self.option(command,'--water-reflections'),'3')
        self.assertEqual(self.option(command,'--ocean-micro-detail'),'0.65')
        self.assertEqual(plan['render_settings']['water_reflections'],3)
        def intercept(command,**unused):raise LaunchIntercept(command)
        with patch.object(sys,'argv',command[1:]),patch('subprocess.Popen',side_effect=intercept):
            with self.assertRaises(LaunchIntercept) as launched:
                runpy.run_path(str(ROOT/'tools/run_dataset_export.py'),run_name='__main__')
        native=launched.exception.command
        self.assertIn('-TTOceanMicroDetail=0.65',native)
        self.assertTrue(any('r.Water.SingleLayer.Reflection 3' in value for value in native))
        self.args.water_reflections=4
        with self.assertRaisesRegex(ValueError,'water-reflections'):build_plan(self.args)
        self.args.water_reflections=0;self.args.ocean_micro_detail=2.01
        with self.assertRaisesRegex(ValueError,'ocean-micro-detail'):build_plan(self.args)
        self.args.ocean_micro_detail=None
        self.assertEqual(self.option(build_plan(self.args)['command'],'--water-reflections'),'0')

    def test_stale_scene_or_aircraft_binding_refused_before_launch(self):
        self.args.scene='generic_fixture';self.scene.write_text('{"changed":true}')
        with self.assertRaises(ValueError):build_plan(self.args)
        self.scene.write_text('{"original_mock_scene":true}\n')
        self.fleet['requested_models']['aircraft']='Aircraft';self.save_fleet()
        with self.assertRaises(ValueError):build_plan(self.args)
        self.fleet['requested_models']['aircraft']='BlendSwap_MQ9_Reaper';self.fleet['aircraft']=0;self.save_fleet()
        with self.assertRaises(ValueError):build_plan(self.args)

    def test_no_aircraft_or_tides_keeps_actual_clip_configuration(self):
        self.fleet['aircraft']=0;self.fleet['actors']=self.fleet['actors'][:-1];self.fleet['static_water']=False;self.save_fleet()
        plan=build_plan(self.args)
        self.assertEqual(self.option(plan['command'],'--aircraft'),'0')
        self.assertNotIn('--aircraft-model',plan['command']);self.assertNotIn('--static-water',plan['command'])


if __name__=='__main__':unittest.main()
