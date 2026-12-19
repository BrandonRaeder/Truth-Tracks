"""Original rain mask contract and fixed source invariants, without UE imports."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from storm_material import RAIN_MASK_CODE,RADIANCE_PARAMETERS,PATHS


class StormMaterialTests(unittest.TestCase):
    def test_rain_profile_is_bounded_and_has_soft_cross_edges(self):
        x,y=np.meshgrid(np.linspace(0,1,37),np.linspace(0,1,29));cross=np.clip(1-np.abs(x*2-1),0,1)
        def smooth(v):
            t=np.clip(v/.08,0,1);return t*t*(3-2*t)
        mask=cross*cross*smooth(y)*smooth(1-y)
        assert np.all((mask>=0)&(mask<=1))
        assert not mask[:,0].any() and not mask[:,-1].any() and not mask[0].any() and not mask[-1].any()
        self.assertGreater(mask[14,18],.99)

    def test_hdr_bolt_uses_scalar_not_clamped_vertex_colour(self):
        self.assertEqual(RADIANCE_PARAMETERS['lightning'],('StormBoltRadiance',0.))
        self.assertEqual(RADIANCE_PARAMETERS['rain'],('StormRainRadiance',1.))
        self.assertEqual(set(PATHS),{'rain','lightning'})
        self.assertNotIn('Time',RAIN_MASK_CODE)


if __name__=='__main__':unittest.main()
