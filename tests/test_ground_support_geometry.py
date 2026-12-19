import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from ground_support_geometry import ground_support_pose


class GroundSupportGeometryTests(unittest.TestCase):
    def tyres(self,angle=0):
        theta=np.linspace(0,2*np.pi,65)[:-1]
        circle=np.column_stack((.2*np.cos(theta),np.zeros(len(theta)),.2*np.sin(theta)))
        a=np.radians(angle);r=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
        return {name:(circle+centre)@r.T for name,centre in [('left',[-2,1,.2]),('right',[-2,-1,.2]),('tail',[3,0,.2])]}

    def test_recovers_rigid_reference_with_both_pitch_signs(self):
        for angle in (-12,0,17):
            points=self.tyres(angle);before={n:p.copy() for n,p in points.items()}
            result=ground_support_pose(points,list(points),[['left','right'],['tail']])
            self.assertTrue(result['passed']);self.assertAlmostEqual(result['angle_source_y_deg'],-angle,places=9)
            self.assertLess(result['tyre_contact_spread_source_units'],1e-10)
            for n in points:np.testing.assert_array_equal(points[n],before[n])

    def test_rejects_unbracketed_supports(self):
        points=self.tyres();points['tail'][:,2]+=10
        self.assertFalse(ground_support_pose(points,list(points),[['left','right'],['tail']])['passed'])

    def test_rejects_asymmetric_pitch_only_support(self):
        points=self.tyres();points['left'][:,2]+=.05
        self.assertFalse(ground_support_pose(points,list(points),[['left','right'],['tail']])['passed'])

    def test_rejects_duplicate_or_nonfinite_supports(self):
        points=self.tyres()
        with self.assertRaises(ValueError):ground_support_pose(points,list(points),[['left'],['left']])
        points['tail'][0,0]=np.nan
        with self.assertRaises(ValueError):ground_support_pose(points,list(points),[['left','right'],['tail']])


if __name__=='__main__':unittest.main()
