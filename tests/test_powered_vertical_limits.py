import copy,json,math,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from flight_dynamics import Aircraft
from flight_profiles import validate
from glider_priors import astir_scenario

class PoweredVerticalLimitsTests(unittest.TestCase):
    def profile(self):return json.loads((ROOT/'data/dynamics/candidate_flight_profiles/bleriotxi_cruise_prior_v1.json').read_bytes())

    def test_limits_require_powered_profiles_and_defaults_preserve_replay(self):
        profile=self.profile()
        for key in ['maximum_climb_mps','maximum_descent_mps']:
            for value in [0,-1,float('nan'),31]:
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate(dict(profile,**{key:value}))
            with self.assertRaises(ValueError):validate(dict(astir_scenario(),**{key:1.}))
        base=copy.deepcopy(profile);base.pop('maximum_climb_mps');base.pop('maximum_descent_mps');results=[]
        for p in [base,dict(base,maximum_climb_mps=3.,maximum_descent_mps=3.)]:
            a=Aircraft(47.5,-122.4,500,profile=p)
            try:
                states=[a.step(altitude_m=520,heading_rad=.2) for _ in range(1200)]
                results.append([[s['altitude_m'],s['airspeed_mps'],*s['rpy_rad'],*s['controls']] for s in states])
            finally:a.close()
        np.testing.assert_array_equal(results[0],results[1])

    def test_low_power_aircraft_keeps_bounded_attitude_during_large_altitude_requests(self):
        profile=self.profile()
        for altitude,request,sign in [(500,1500,1),(1500,500,-1)]:
            a=Aircraft(47.5,-122.4,altitude,profile=profile)
            try:
                states=[a.step(altitude_m=request) for _ in range(7200)]
            finally:a.close()
            change=sign*(states[-1]['altitude_m']-altitude)
            self.assertGreater(change,10.);self.assertLess(change,60.)
            self.assertLess(max(abs(s['alpha_rad']) for s in states),.15)
            self.assertTrue(all(16<s['airspeed_mps']<20 for s in states))
            self.assertTrue(all(0<=s['controls'][3]<=1 for s in states))

if __name__=='__main__':unittest.main()
