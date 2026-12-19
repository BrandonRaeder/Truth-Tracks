import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_deadwood import rotation,fit_height,terrain_digest,prepare

class Plane:
    def height(self,xy):return xy[:,0]*.1+xy[:,1]*.2

class DeadwoodTests(unittest.TestCase):
    def test_support_and_penetration_on_sloping_plane(self):
        xy=np.array([[-2,-.2],[-2,.2],[2,-.2],[2,.2]])
        v=np.column_stack((xy,Plane().height(xy)+1))
        fit=fit_height(v,xy[:,0],Plane(),.3)
        self.assertIsNotNone(fit);self.assertAlmostEqual(fit[0],-1.03)
        np.testing.assert_allclose(fit[1],[-.03,-.03]);self.assertEqual(fit[2],1)

    def test_single_central_fulcrum_is_not_distributed_support(self):
        class Bump:
            def height(self,xy):return np.where(abs(xy[:,0])<.1,1.,0.)
        v=np.array([[-2,0,0],[0,0,0],[2,0,0]],float)
        self.assertIsNone(fit_height(v,v[:,0],Bump(),.3))

    def test_orientation_preserves_geometry_and_aligns_up(self):
        r=rotation(.1,.2,57)
        np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12)
        normal=np.array([-.1,.2,1.]);normal/=np.linalg.norm(normal)
        np.testing.assert_allclose(r[:,2],normal,atol=1e-12);self.assertAlmostEqual(np.linalg.det(r),1)

    def test_source_signature_includes_bounds_and_every_height(self):
        t=dict(width=2,height=2,west_m=0,east_m=1,south_m=0,north_m=1,heights_m=[0,1,2,3])
        self.assertNotEqual(terrain_digest(t),terrain_digest({**t,'heights_m':[0,1,2,3.01]}))
        self.assertNotEqual(terrain_digest(t),terrain_digest({**t,'east_m':1.01}))
        for limit in (0,2001):
            with self.assertRaises(ValueError):prepare({},limit=limit)

if __name__=='__main__':unittest.main()
