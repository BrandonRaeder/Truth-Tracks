"""Independent auxiliary jets must produce forces without changing prop-only replay."""
import copy
import math
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from flight_dynamics import Aircraft,FT,LBF
from flight_profiles import validate


def profile():
    return dict(integration='parametric_generic_v1',controller='coordinated_energy_v4',reference_length_m=8.,wing_span_m=11.,
        wing_area_m2=16.,mass_kg=1200.,inertia_kg_m2=[1300.,1800.,2500.],lift_alpha_per_rad=5.,induced_drag_k=.045,
        nominal_speed_mps=58.,accepted_speed_range_mps=[45.,80.],minimum_clearance_m=300.,propulsion='mixed_power_thrust_prior',
        power_w=180000.,propulsive_efficiency=.8,maximum_thrust_n=1800.,density_lapse_exponent=.8,
        initial_jet_throttle=0.,jet_throttle_slew_per_s=.25)


class MixedPropulsionTests(unittest.TestCase):
    def test_independent_jet_force_reaches_jsbsim_acceleration(self):
        planes=[Aircraft(47.5,-122.4,500.,profile=profile()) for _ in range(2)]
        try:
            for i,plane in enumerate(planes):
                plane.controls[3]=.4;plane.jet_throttle=float(i);plane.apply_forces()
            no_jet,boosted=planes
            sample=boosted.submitted_propulsion
            speed=boosted.fdm['velocities/vtrue-fps']*FT;qbar=boosted.fdm['aero/qbar-psf']*LBF/FT**2
            density=2*qbar/speed**2
            expected_jet=1800.*min(1.,max(.08,density/1.225)**.8)
            self.assertAlmostEqual(sample['propeller_thrust_n'],.4*180000.*.8/speed,places=8)
            self.assertAlmostEqual(sample['jet_thrust_n'],expected_jet,places=8)
            self.assertAlmostEqual(boosted.fdm['truth/thrust-lbs']*LBF-no_jet.fdm['truth/thrust-lbs']*LBF,expected_jet,places=8)
            for plane in planes:self.assertTrue(plane.fdm.run())
            self.assertAlmostEqual((boosted.fdm['forces/fbx-total-lbs']-no_jet.fdm['forces/fbx-total-lbs'])*LBF,expected_jet,places=8)
            mass=boosted.fdm['inertia/mass-slugs']*LBF/FT
            self.assertAlmostEqual(mass,1200.,places=4)
            self.assertAlmostEqual((boosted.fdm['accelerations/udot-ft_sec2']-no_jet.fdm['accelerations/udot-ft_sec2'])*FT,expected_jet/mass,places=9)
            # JSBSim advances velocity from acceleration history; a new force
            # appears in acceleration before the next propagated velocity.
            for plane in planes:self.assertTrue(plane.fdm.run())
            delta=(boosted.fdm['velocities/u-fps']-no_jet.fdm['velocities/u-fps'])*FT
            self.assertGreater(delta,0)
        finally:
            for plane in planes:plane.close()

    def test_zero_auxiliary_jets_preserve_power_only_trajectory_exactly(self):
        mixed=profile();power=copy.deepcopy(mixed);power['propulsion']='power_prior'
        for key in ['maximum_thrust_n','density_lapse_exponent','initial_jet_throttle','jet_throttle_slew_per_s']:power.pop(key)
        planes=[Aircraft(47.5,-122.4,500.,profile=p) for p in [power,mixed]]
        try:
            for i in range(2400):
                states=[p.step(heading_rad=.25 if i>600 else 0.,altitude_m=515. if i>1200 else 500.) for p in planes]
                for field in ['latitude','longitude','altitude_m','airspeed_mps','rpy_rad','controls']:
                    np.testing.assert_array_equal(states[0][field],states[1][field])
        finally:
            for plane in planes:plane.close()

    def test_slew_limited_jet_pulse_is_compensated_by_propeller_control(self):
        plane=Aircraft(47.5,-122.4,500.,profile=profile());previous=0.;heights=[];speeds=[];propeller=[]
        try:
            for i in range(14400):
                state=plane.step(jet_throttle=.4 if 2400<=i<8400 else 0.);sample=state['submitted_propulsion']
                self.assertLessEqual(abs(sample['jet_throttle']-previous),.25/120+1e-12);previous=sample['jet_throttle']
                self.assertAlmostEqual(sample['total_thrust_n'],sample['jet_thrust_n']+sample['propeller_thrust_n'],places=10)
                self.assertGreaterEqual(sample['propeller_shaft_power_w'],0.);self.assertLessEqual(sample['propeller_shaft_power_w'],180000.)
                self.assertLessEqual(sample['jet_thrust_n'],sample['jet_available_thrust_n']+1e-10)
                heights.append(state['altitude_m']);speeds.append(state['airspeed_mps']);propeller.append(state['controls'][3])
            self.assertLess(max(abs(h-500.) for h in heights),2.)
            self.assertLess(max(abs(v-58.) for v in speeds),2.)
            self.assertLess(np.mean(propeller[6000:7200]),np.mean(propeller[1200:2400])-.1)
            self.assertEqual(previous,0.)
        finally:plane.close()

    def test_invalid_commands_and_profiles_fail_before_mutation(self):
        for key,bad in [('initial_jet_throttle',-1),('jet_throttle_slew_per_s',0),('maximum_thrust_n',float('nan')),('controller','coordinated_body_rates_v3')]:
            p=profile();p[key]=bad
            with self.assertRaises(ValueError):validate(p)
        plane=Aircraft(47.5,-122.4,500.,profile=profile())
        try:
            for value in [float('inf'),float('nan'),-1.,1.01,True]:
                before=plane.state()
                with self.assertRaises(ValueError):plane.step(heading_rad=.5,jet_throttle=value)
                self.assertEqual(plane.heading,0.);self.assertEqual(before['time_s'],plane.state()['time_s']);self.assertEqual(plane.commanded_jet_throttle,0.)
        finally:plane.close()
        plane=Aircraft(47.5,-122.4,500.)
        try:
            with self.assertRaises(ValueError):plane.step(jet_throttle=.2)
        finally:plane.close()


if __name__=='__main__':unittest.main()
