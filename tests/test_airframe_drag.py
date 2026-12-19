"""Airframe parasite drag must agree in trim and the integrated force model."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from flight_profiles import load, validate
from flight_dynamics import Aircraft, LBF, FT


class AirframeDragTests(unittest.TestCase):
    def test_trim_and_applied_drag_use_same_airframe_coefficient(self):
        base=load('hale_jet_prior_v1');aircraft=[]
        try:
            for cd0 in [.015,.025]:
                profile=copy.deepcopy(base);profile['zero_lift_drag_coefficient']=cd0
                aircraft.append(Aircraft(47.5,-122.4,500,profile=profile))
            low,high=aircraft
            qbar=low.fdm['aero/qbar-psf']*LBF/FT**2
            expected=qbar*base['wing_area_m2']*.01
            force_delta=(high.fdm['truth/drag-lbs']-low.fdm['truth/drag-lbs'])*LBF
            trim_delta=(high.trim_throttle-low.trim_throttle)*low.available_thrust(low.speed,qbar)
            self.assertAlmostEqual(force_delta,expected,places=6)
            self.assertAlmostEqual(trim_delta,expected,places=6)
        finally:
            for model in aircraft:model.close()

    def test_rejects_invalid_drag_coefficient(self):
        for value in [0,-.01,.21,float('nan'),True,'0.015']:
            profile=load('hale_jet_prior_v1');profile['zero_lift_drag_coefficient']=value
            with self.subTest(value=value),self.assertRaises(ValueError):validate(profile)


if __name__=='__main__':unittest.main()
