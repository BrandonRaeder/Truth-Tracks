"""Original MIT wind input/closed-loop integration checks, no rendered proof."""
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from flight_wind import FlightWind,WindConfig,crab_heading,HISTORY_COLUMNS
from flight_dynamics import Aircraft,create_aircraft
from fleet_assets import load_catalog,resolve
from prepare_fleet import ROOT,aircraft_states,prepare


class WindTests(unittest.TestCase):
    def test_world_field_replay_finite_band_solenoidal_and_mean(self):
        field=FlightWind(WindConfig(u10_mps=33,from_deg=270));other=FlightWind(field.config)
        self.assertAlmostEqual(field.mean_speed(10),33);self.assertEqual(field.mean_speed(200),field.mean_speed(20000))
        self.assertAlmostEqual(float(np.sum(field.amplitude**2)/2),4,places=12)
        self.assertLess(abs(np.sum(field.k*field.amplitude,axis=1)).max(),1e-16)
        point=(1770000000.,300.,-200.,120.,120.)
        sample=field.sample(*point);np.testing.assert_array_equal(sample['total_enu_mps'],other.sample(*point)['total_enu_mps'])
        field.sample(1770000500.,-1000,2000,100,100)
        np.testing.assert_array_equal(sample['total_enu_mps'],field.sample(*point)['total_enu_mps'])
        self.assertGreater(sample['mean_enu_mps'][0],40)
        self.assertNotEqual(field.mode_sha256,FlightWind(WindConfig(u10_mps=33,seed=43)).mode_sha256)
        for settings in [dict(u10_mps=float('nan')),dict(roughness_m=0),dict(seed=True),dict(turbulence_rms_mps=11),dict(profile_top_m=1000)]:
            with self.assertRaises(ValueError):WindConfig(**settings)
        with self.assertRaisesRegex(ValueError,'crab'):crab_heading(0,20,[0,30,0],50)
        with self.assertRaisesRegex(ValueError,'Headwind'):crab_heading(0,20,[-30,0,0],50)

    def test_actual_jsbsim_head_cross_gust_and_calm_backwards_path(self):
        cases=[]
        for name,u10,direction,rms in [('calm',0,0,0),('head',15,0,0),('cross',15,270,0),('gust',15,270,2)]:
            plane=Aircraft(47.5,-126,500,wind=FlightWind(WindConfig(u10_mps=u10,from_deg=direction,turbulence_rms_mps=rms)))
            try:
                first=plane.state();self.assertAlmostEqual(first['airspeed_mps'],58,places=9);self.assertAlmostEqual(first['alpha_rad'],.025,places=9)
                self.assertAlmostEqual(first['time_s'],0)
                states=[plane.step() for _ in range(3600)]
                self.assertLess(max(abs(s['alpha_rad']) for s in states),.15)
                self.assertLess(max(abs(s['rpy_rad'][0]) for s in states),math.radians(35))
                self.assertLess(max(s['wind']['air_ground_closure_error_mps'] for s in states),1e-6)
                self.assertLess(abs(states[-1]['altitude_m']-500),6)
                track=math.atan2(states[-1]['velocity_ned_mps'][1],states[-1]['velocity_ned_mps'][0])
                self.assertLess(abs(track),.05)
                if name=='cross':self.assertGreater(abs(states[-1]['wind']['commanded_crab_rad']),.2)
                if name=='head':self.assertLess(states[-1]['wind']['groundspeed_mps'],45)
                if name=='gust':self.assertGreater(np.std([s['wind']['total_ned_mps'][0] for s in states]),.1)
                cases.append(dict(name=name,final_altitude_m=states[-1]['altitude_m'],final_groundtrack_rad=track,
                    final_groundspeed_mps=states[-1]['wind']['groundspeed_mps'],maximum_closure_mps=max(s['wind']['air_ground_closure_error_mps'] for s in states)))
            finally:plane.close()
        # None does not enter any wind initialization/controller branch.
        old=Aircraft(47.5,-126,500);explicit=Aircraft(47.5,-126,500,wind=None)
        try:
            for _ in range(120):
                a,b=old.step(),explicit.step();np.testing.assert_array_equal(a['velocity_ned_mps'],b['velocity_ned_mps']);np.testing.assert_array_equal(a['rpy_rad'],b['rpy_rad'])
                self.assertNotIn('wind',a)
        finally:old.close();explicit.close()
        (ROOT/'reports/flight_wind_actual_jsbsim_cases.json').write_text(json.dumps(dict(passed=True,cases=cases),indent=2)+'\n')

    def test_unsupported_families_fail_before_backend_dispatch(self):
        for p in [dict(integration='multirotor_powered_v1'),dict(integration='rotorcraft_powered_v1'),dict(propulsion='unpowered_glider')]:
            with self.assertRaisesRegex(ValueError,'powered fixed-wing'):create_aircraft(47,-126,500,profile=p,wind=FlightWind(WindConfig()))

    def test_actual_registered_mq9_storm_and_saved_input_history(self):
        visual,profile=resolve(load_catalog()[0],'BlendSwap_MQ9_Reaper','aircraft')
        scene=json.loads((ROOT/'data/scenes/open_ocean_alaska_extreme.json').read_bytes());times=np.arange(1447)/120
        settings=dict(u10_mps=33,from_deg=270,turbulence_rms_mps=2,utc_epoch_s=1768514400.)
        poses,metadata=aircraft_states(scene,times,0,1,np.random.default_rng(42),visual,profile,120,settings)
        history=metadata['_wind_history'];columns={n:i for i,n in enumerate(HISTORY_COLUMNS)}
        self.assertEqual(history.shape,(1447,len(HISTORY_COLUMNS)));self.assertGreater(poses[:,2].min(),100)
        self.assertLess(metadata['wind_environment']['audit']['maximum_air_ground_closure_error_mps'],1e-9)
        self.assertLess(np.max(abs(history[:,columns['state_absolute_time_s']]-history[:,columns['wind_sample_absolute_time_s']]-1/120)),2e-6)
        repeat,_=aircraft_states(scene,times,0,1,np.random.default_rng(42),visual,profile,120,settings)
        np.testing.assert_array_equal(poses,repeat)
        proof=dict(passed=True,model='BlendSwap_MQ9_Reaper',profile_id=profile['id'],sample_hz=120,samples=len(poses),duration_s=float(times[-1]),
            altitude_plan=metadata['altitude_plan'],wind_environment=metadata['wind_environment'],maximum_abs_alpha_rad=metadata['max_abs_alpha_rad'])
        (ROOT/'reports/flight_wind_mq9_storm_actual.json').write_text(json.dumps(proof,indent=2)+'\n')
        with tempfile.TemporaryDirectory(prefix='flight_wind_',dir=ROOT/'Saved/Diagnostics') as tmp:
            folder=Path(tmp);path=folder/'scene.json';path.write_text(json.dumps(scene))
            manifest=prepare(path,folder/'clip',ships=0,aircraft=1,duration=.2,aircraft_model='BlendSwap_MQ9_Reaper',aircraft_altitude_m=120,
                aircraft_wind={k:v for k,v in settings.items() if k!='utc_epoch_s'})
            stream=manifest['actors'][0]['wind_environment']['history'];self.assertTrue((folder/'clip'/stream['file']).is_file())
            self.assertIn('flight_wind.py',manifest['generator_sources']);self.assertEqual(stream['columns'],HISTORY_COLUMNS)
            self.assertNotIn('_wind_history',manifest['actors'][0]);self.assertEqual(manifest['aircraft_wind']['u10_mps'],33)
            from fleet_replay import load
            from flight_wind_replay import validate
            values,_=load(folder/'clip/fleet.bin');self.assertTrue(validate(folder/'clip',manifest,values)['passed'])
            bad=copy.deepcopy(manifest);bad['utc']='2026-01-15T22:00:00Z'
            with self.assertRaisesRegex(ValueError,'UTC'):validate(folder/'clip',bad,values)
            payload=(folder/'clip'/stream['file']).read_bytes();corrupt=bytearray(payload)
            corrupt[12+7*8]^=128;(folder/'clip'/stream['file']).write_bytes(corrupt)
            with self.assertRaisesRegex(ValueError,'checksum'):validate(folder/'clip',manifest,values)
            (folder/'clip'/stream['file']).write_bytes(payload)
            moved=values.copy();moved[0,0,0]+=.01
            with self.assertRaisesRegex(ValueError,'position'):validate(folder/'clip',manifest,moved)


if __name__=='__main__':unittest.main()
