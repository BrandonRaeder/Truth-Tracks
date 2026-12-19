import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from wetland_crown import generate

class WetlandCrownTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tree=generate(12,1903)

    def test_geometry_indices_and_rigid_foliage_frames_are_valid(self):
        t=self.tree;v=np.asarray(t['vertices']);uv=np.asarray(t['uv'])
        self.assertTrue(np.isfinite(v).all());self.assertEqual(uv.shape,(len(v),2));self.assertTrue(np.isfinite(uv).all())
        self.assertTrue(all(len(f)>=3 and min(f)>=0 and max(f)<len(v) for f in t['faces']))
        basis=np.asarray([n['basis'] for n in t['nodes']]);np.testing.assert_allclose(np.linalg.det(basis),1,atol=1e-12)
        np.testing.assert_allclose(np.einsum('nji,njk->nik',basis,basis),np.broadcast_to(np.eye(3),basis.shape),atol=1e-12)
        p=np.asarray([n['position'] for n in t['nodes']]);self.assertGreater(np.linalg.det(np.cov(p.T)),.1)
        self.assertGreater(p[:,2].min(),12*.35);self.assertGreater(np.ptp(p[:,2]),12*.3)

    def test_branch_children_start_on_the_submitted_parent_polylines(self):
        for a in self.tree['attachments']:
            if a['parent']!='primary':continue
            path=np.asarray(a['path']);f=a['t']*(len(path)-1);i=min(int(f),len(path)-2)
            np.testing.assert_allclose(a['point'],path[i]+(path[i+1]-path[i])*(f-i),atol=1e-12)

    def test_shape_is_deterministic_varied_by_seed_and_rejects_bad_authoring_scale(self):
        a=generate(6,1902);b=generate(6,1902);self.assertEqual(a,b)
        self.assertNotEqual(a['nodes'][0]['position'],generate(6,1905)['nodes'][0]['position'])
        for height in [float('nan'),0,50]:
            with self.assertRaises(ValueError):generate(height,1)

if __name__=='__main__':unittest.main()
