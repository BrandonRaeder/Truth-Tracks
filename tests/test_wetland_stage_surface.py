import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from wetland_stage_surface import offset,height
from prepare_surroundings import curvature

class StageDisplayTests(unittest.TestCase):
    def fixture(self):
        return {'origin':{'latitude':26.,'altitude_m':3.},'surroundings':{
            'coordinate_model':'Core local east/north approximation; WGS84 directional second-order curvature outside a 120 m seam blend. Orthometric datum/geoid approximation; not geodetic ground truth.',
            'core_bounds_m':[-750,-750,750,750]}}

    def test_flat_core_and_curved_context_preserve_source_head(self):
        s=self.fixture();p=np.array([[0,0],[750,750],[4000,3000.]])
        class Stage:
            def sample(self,p):return np.full(len(p),2.8)
        actual=height(s,p,Stage());np.testing.assert_allclose(actual[:2],-.2,atol=1e-12)
        self.assertAlmostEqual(actual[2],-.2-curvature(p[-1:],26.)[0]);self.assertLess(actual[2],-2.)

    def test_fine_collar_coordinate_blend_is_continuous_at_core_and_outer_join(self):
        s=self.fixture();s['surroundings']['fine_elevation_collar']={'patch_radius_m':1320,'outer_blend_m':180,'core_offset_blend_m':20}
        p=np.array([[750.,0],[750.00001,0],[770.,0],[1320.,0],[1320.00001,0]])
        z=offset(s,p);self.assertEqual(z[0],0);self.assertLess(abs(z[1]-z[0]),1e-8)
        self.assertAlmostEqual(z[2],-curvature(p[2:3],26.)[0]);self.assertLess(abs(z[3]-z[4]),1e-8)
        self.assertTrue((z<=0).all())
        s['surroundings']['fine_elevation_collar']['core_offset_blend_m']=40
        with self.assertRaisesRegex(ValueError,'collar'):offset(s,p)

    def test_unknown_display_convention_is_rejected_without_guessing(self):
        s=self.fixture();s['surroundings']['coordinate_model']='unknown'
        with self.assertRaisesRegex(ValueError,'coordinate model'):offset(s,[[1000,0]])
        s.pop('surroundings');np.testing.assert_array_equal(offset(s,[[1000,0]]),0)

if __name__=='__main__':unittest.main()
