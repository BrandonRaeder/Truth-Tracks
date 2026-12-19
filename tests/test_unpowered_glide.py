import copy,math,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from flight_dynamics import Aircraft,G
from flight_profiles import validate
from glider_priors import astir_scenario

class UnpoweredGlideTests(unittest.TestCase):
    def test_no_engine_profile_or_altitude_hold_can_be_smuggled_into_glide(self):
        p=astir_scenario();self.assertEqual(validate(p)['propulsion'],'unpowered_glider')
        for key in ['power_w','propulsive_efficiency','maximum_thrust_n','density_lapse_exponent']:
            with self.subTest(key=key),self.assertRaises(ValueError):validate(dict(p,**{key:1.}))
        with self.assertRaises(ValueError):validate(dict(p,controller='coordinated_energy_v4'))
        with self.assertRaises(ValueError):validate(dict(p,propulsion='power_prior',power_w=10000,propulsive_efficiency=.8))
        a=Aircraft(47.5,-122.4,500,profile=p)
        try:
            with self.assertRaises(ValueError):a.step(altitude_m=500)
            a.controls[3]=1.;a.apply_forces()
            self.assertEqual(a.state()['thrust_n'],0.);self.assertEqual(a.available_thrust(25,400),0.)
        finally:a.close()

    def test_steady_glide_loses_energy_by_drag_and_responds_to_speed_change(self):
        p=astir_scenario();a=Aircraft(47.5,-122.4,500,profile=p);states=[]
        try:
            for i in range(10800):states.append(a.step(speed_mps=32 if i>=3600 else p['nominal_speed_mps']))
        finally:a.close()
        self.assertTrue(all(s['thrust_n']==0. and s['propulsion_power_w']==0. for s in states))
        self.assertLess(abs(states[-1]['airspeed_mps']-32),.1)
        self.assertGreater(states[3600]['altitude_m']-states[-1]['altitude_m'],60.)
        energy=np.array([s['specific_mechanical_energy_j_per_kg'] for s in states]);drag_work=np.array([s['aerodynamic_drag_n']*s['airspeed_mps']/p['mass_kg']/120 for s in states])
        observed=energy[2400]-energy[-1];predicted=drag_work[2401:].sum()
        self.assertGreater(observed,500.);self.assertLess(abs(observed-predicted)/predicted,.02)
        self.assertLess(np.diff(energy[2400:]).max(),1e-5)
        self.assertLess(max(abs(s['alpha_rad']) for s in states),.15)

    def test_repeatable_gliding_turn_and_braking_without_engine(self):
        ends=[]
        for _ in range(2):
            a=Aircraft(47.5,-122.4,500,profile=astir_scenario());maximum_bank=0
            try:
                for i in range(7200):
                    s=a.step(heading_rad=.7 if i>=1200 else 0,speed_mps=23 if i>=2400 else 95/3.6)
                    maximum_bank=max(maximum_bank,abs(s['rpy_rad'][0]));self.assertEqual(s['thrust_n'],0.)
                self.assertLess(abs(s['rpy_rad'][2]-.7),.01);self.assertLess(abs(s['airspeed_mps']-23),.2)
                self.assertLess(maximum_bank,math.radians(35));self.assertLess(s['altitude_m'],480.)
                ends.append([s['latitude'],s['longitude'],s['altitude_m'],*s['rpy_rad']])
            finally:a.close()
        np.testing.assert_array_equal(ends[0],ends[1])

    def test_scene_clip_preserves_descent_zero_thrust_audit_and_body_orientation(self):
        from prepare_fleet import aircraft_states
        scene=dict(origin=dict(latitude=47.5,longitude=-122.4,altitude_m=0),
            terrain=dict(width=3,height=3,west_m=-1000,east_m=1000,south_m=-1000,north_m=1000,heights_m=[0.]*9),buildings=[])
        times=np.arange(1201)/120;profile=astir_scenario()
        poses,meta=aircraft_states(scene,times,0,1,np.random.default_rng(7),profile=profile)
        self.assertEqual(meta['motion_family'],'unpowered_glider');self.assertEqual(meta['unpowered_audit']['samples'],len(times))
        self.assertEqual(meta['unpowered_audit']['maximum_thrust_n'],0.);self.assertEqual(meta['unpowered_audit']['maximum_propulsion_power_w'],0.)
        self.assertLess(meta['unpowered_audit']['specific_mechanical_energy_change_j_per_kg'],0.)
        self.assertGreater(poses[0,2]-poses[-1,2],6.);self.assertLess(poses[0,2]-poses[-1,2],9.)
        np.testing.assert_allclose(np.linalg.norm(poses[:,3:],axis=1),1.,atol=1e-12)

if __name__=='__main__':unittest.main()
