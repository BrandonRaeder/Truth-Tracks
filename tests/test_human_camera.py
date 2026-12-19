"""Original focused camera containment and extruded-volume LOS cases."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_human_camera import SceneOcclusion


class HumanCameraTests(unittest.TestCase):
    def setUp(self):
        self.scene=dict(terrain=dict(width=2,height=2,west_m=-10.,east_m=10.,south_m=-10.,north_m=10.,heights_m=[0.]*4),
            buildings=[dict(id='test',footprint=[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],height_m=2.)])
        self.query=SceneOcclusion(self.scene)

    def test_camera_inside_building_refuses_and_rays_respect_height(self):
        self.assertIsNone(self.query.camera_ground(np.array([0.,0.])))
        self.assertEqual(self.query.building_blockers(np.array([-2.,0.,1.]),np.array([[2.,0.,1.]])),['test'])
        self.assertEqual(self.query.building_blockers(np.array([-2.,0.,5.]),np.array([[2.,0.,5.]])),[])

    def test_native_terrain_ray_checks_triangle_boundaries(self):
        clear,probes=self.query.terrain_clearance(np.array([-4.,3.,2.3]),np.array([[4.,3.,.1]]))
        self.assertGreaterEqual(clear,.0999);self.assertGreater(probes,2)
        blocked,_=self.query.terrain_clearance(np.array([-4.,3.,2.3]),np.array([[4.,3.,-.2]]))
        self.assertLess(blocked,0.)


if __name__=='__main__':unittest.main()
