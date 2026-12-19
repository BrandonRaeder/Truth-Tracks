"""Narrow-envelope commands and low-speed climb/descent energy regression."""
import math
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from flight_dynamics import Aircraft
from validate_aircraft_candidate import bounded_speed_change


class EnergyControlTests(unittest.TestCase):
    def test_speed_case_respects_slow_aircraft_envelope(self):
        self.assertAlmostEqual(bounded_speed_change(dict(nominal_speed_mps=35.55,accepted_speed_range_mps=[28,39])),1.725)
        self.assertEqual(bounded_speed_change(dict(nominal_speed_mps=100,accepted_speed_range_mps=[80,150])),7.5)

    def test_climb_and_descent_preserve_cruise_speed(self):
        profile=dict(integration='parametric_generic_v1',controller='coordinated_energy_v4',
            reference_length_m=10.5,wing_span_m=14.,wing_area_m2=35.7,mass_kg=1650.,
            inertia_kg_m2=[6500.,5500.,11400.],lift_alpha_per_rad=5.2,induced_drag_k=.073,
            nominal_speed_mps=35.55,accepted_speed_range_mps=[28.,39.],minimum_clearance_m=300.,
            propulsion='power_prior',power_w=162000.,propulsive_efficiency=.8)
        for altitude_change in [150.,-100.]:
            plane=Aircraft(47.5,-122.4,1500.,profile=profile)
            speeds=[]
            try:
                for i in range(14400):
                    state=plane.step(altitude_m=1500.+(altitude_change if i>=2400 else 0))
                    speeds.append(state['airspeed_mps'])
                    self.assertLess(abs(state['alpha_rad']),.15)
                self.assertLess(max(abs(v-35.55) for v in speeds),2.)
                self.assertLess(abs(state['altitude_m']-(1500.+altitude_change)),5.)
            finally:
                plane.close()


if __name__=='__main__':unittest.main()
