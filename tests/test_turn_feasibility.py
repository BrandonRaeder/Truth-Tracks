from pathlib import Path
import sys
import unittest
import numpy as np
from shapely.geometry import box
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from turn_feasibility import plan,offset_path


class TurnFeasibilityTests(unittest.TestCase):
    def test_straight_feasible_path_remains_unchanged(self):
        r=plan([[-20,0],[0,0]],[[0,0],[20,0]],[[20,0],[40,0]],box(-40,-2,50,2))
        self.assertTrue(r['accepted']);self.assertEqual(r['maximum_path_shift_m'],0)
        self.assertLess(r['candidate']['maximum_steering_deg'],1e-8)

    def test_narrow_pavement_rejected_without_expanding_it(self):
        road=box(-40,-.5,50,.5);before=road.wkb
        r=plan([[-20,0],[0,0]],[[0,0],[20,0]],[[20,0],[40,0]],road)
        self.assertFalse(r['accepted']);self.assertEqual(road.wkb,before)

    def test_offset_preserves_end_positions_and_tangents(self):
        p=np.column_stack((np.linspace(0,20,2001),np.zeros(2001)));q=offset_path(p,1.,.5)
        np.testing.assert_allclose(q[[0,-1]],p[[0,-1]],atol=1e-12)
        self.assertLess(abs((q[1,1]-q[0,1])/.01),2e-6)
        self.assertLess(abs((q[-1,1]-q[-2,1])/.01),2e-6)

    def test_extended_plan_keeps_context_and_checks_fine_samples(self):
        r=plan([[-20,0],[0,0]],[[0,0],[20,0]],[[20,0],[40,0]],box(-40,-2,50,2),3,3)
        self.assertTrue(r['accepted']);self.assertEqual(r['verification_step_m'],.025)
        np.testing.assert_allclose(r['points'][0],[-3,0]);np.testing.assert_allclose(r['points'][-1],[23,0])


if __name__=='__main__':unittest.main()
