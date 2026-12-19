"""Original MIT. Independent analytic support-plane and input-bound checks."""
import math
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_rider_clip import RoadSupport, quaternion, project_file


def asphalt(along=.08,across=-.03,z=2.):
    points=[[-10,-10], [10,-10], [10,10], [-10,10]]
    return dict(baked_terrain_height=True,vertices=[[x,y,z+along*x+across*y]for x,y in points],triangles=[0,1,2,0,2,3])


class RiderRoadPlane(unittest.TestCase):
    def test_analytic_plane_height_normal_and_reserves(self):
        road=RoadSupport(asphalt());pose=road.pose([1,2,0],[1,0,0],[2.191,.9687,1.276],1.492)
        self.assertAlmostEqual(pose['position_enu_m'][2],2+.08*1-.03*2+.04+.005,places=12)
        self.assertLess(pose['support_residual_m'],1e-12)
        x,y,z,w=pose['quaternion_xyzw']
        up=np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
        normal=np.array([-.08,.03,1]);normal/=np.linalg.norm(normal)
        np.testing.assert_allclose(up,normal,atol=1e-14)

    def test_layer_selection_uses_nearest_reference_height(self):
        data=asphalt(0,0,0);upper=asphalt(0,0,5)
        data['vertices']+=upper['vertices'];data['triangles'] += [4,5,6,4,6,7]
        road=RoadSupport(data)
        self.assertAlmostEqual(road.height(0,0,4.9)[0],5.04)
        self.assertAlmostEqual(road.height(0,0,.1)[0],.04)

    def test_missing_footprint_and_unverified_terrain_reject(self):
        road=RoadSupport(asphalt())
        with self.assertRaises(ValueError):road.pose([10,10,0],[1,0,0],[2.,1.,1.])
        data=asphalt();data['baked_terrain_height']=False
        with self.assertRaises(ValueError):RoadSupport(data)
        data=asphalt();data['triangles'][0]=10
        with self.assertRaises(ValueError):RoadSupport(data)

    def test_rotations_and_evidence_paths(self):
        angle=math.radians(170);matrix=np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1.]])
        q=quaternion(matrix)
        self.assertAlmostEqual(np.linalg.norm(q),1)
        self.assertAlmostEqual(abs(q[2]),math.sin(angle/2))
        for value in ('../outside.json','C:/Windows/system.ini'):
            with self.assertRaises(ValueError):project_file(value)


if __name__=='__main__':unittest.main()
