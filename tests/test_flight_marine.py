import math
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from marine_dynamics import Vessel,visual_waves
try:
    from flight_dynamics import Aircraft
except ImportError:Aircraft=None

class MarineTests(unittest.TestCase):
    def test_long_heading_response(self):
        for length,beam,draft in [(18,5,1.5),(150,24,7)]:
            vessel=Vessel(length,beam,draft);maximum=0
            for _ in range(360*60):
                vessel.step(1/60,.6,3);maximum=max(maximum,abs(vessel.state[2]))
            self.assertLess(abs(vessel.state[2]-.6),.08)
            self.assertLess(maximum,1.0)
            self.assertGreater(vessel.state[3],2)
    def test_rate_limits_and_step_convergence(self):
        finals=[]
        for dt in [1/60,1/120]:
            vessel=Vessel();rudder=0
            for _ in range(round(30/dt)):
                vessel.step(dt,.5,4)
                self.assertLessEqual(abs(vessel.rudder-rudder),math.radians(5)*dt+1e-12);rudder=vessel.rudder
                self.assertLess(abs(vessel.rudder),math.radians(30)+1e-12)
            finals.append(vessel.state)
        self.assertLess(np.linalg.norm(finals[0][:2]-finals[1][:2]),.03)
        self.assertGreater(finals[1][2],0)
    def test_wave_derivatives(self):
        for e,n,t in [(0,0,0),(150,-72,3)]:
            z,gradient,v=visual_waves(e,n,t);h=1e-4
            self.assertAlmostEqual((visual_waves(e+h,n,t)[0]-visual_waves(e-h,n,t)[0])/(2*h),gradient[0],places=7)
            self.assertAlmostEqual((visual_waves(e,n+h,t)[0]-visual_waves(e,n-h,t)[0])/(2*h),gradient[1],places=7)
            self.assertAlmostEqual((visual_waves(e,n,t+h)[0]-visual_waves(e,n,t-h)[0])/(2*h),v,places=7)

@unittest.skipIf(Aircraft is None,'Optional JSBSim backend not installed')
class FlightTests(unittest.TestCase):
    def test_sustained_turn_uses_body_rates_and_bank_projection(self):
        from validate_coordinated_flight import run_case
        case=run_case('test',16764,172.34444444444443,'coordinated_body_rates_v2')
        self.assertLess(case['steady_height_error_max_m'],2)
        self.assertLess(case['steady_turn_rate_relative_error'],.04)
        self.assertLess(case['steady_maximum_absolute_sideslip_deg'],.25)
        self.assertLess(case['maximum_absolute_alpha_rad'],.15)
    def test_nonfinite_and_out_of_envelope_flight_commands_fail_closed(self):
        from flight_profiles import load
        aircraft=Aircraft(47.5,-122.4,500,profile=load('hale_jet_prior_v1'))
        try:
            for command in [dict(heading_rad=float('nan')),dict(altitude_m=float('inf')),dict(speed_mps=10)]:
                with self.assertRaises(ValueError):aircraft.step(**command)
        finally:aircraft.close()
    def test_heading_climb_and_repeatability(self):
        endpoints=[]
        for _ in range(2):
            plane=Aircraft(47.5792,-122.4093,500);maximum_bank=0
            for i in range(7200):
                s=plane.step(heading_rad=.6 if i>1200 else 0,altitude_m=520 if i>2400 else 500)
                self.assertTrue(np.isfinite(s['rpy_rad']).all());self.assertLess(abs(s['alpha_rad']),.15)
                maximum_bank=max(maximum_bank,abs(s['rpy_rad'][0]))
            self.assertLess(abs(s['altitude_m']-520),3);self.assertLess(abs(s['rpy_rad'][2]-.6),.01);self.assertLess(maximum_bank,math.radians(35))
            endpoints.append([s['latitude'],s['longitude'],s['altitude_m'],*s['rpy_rad']])
        np.testing.assert_array_equal(endpoints[0],endpoints[1])
