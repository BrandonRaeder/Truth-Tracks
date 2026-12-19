import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from grass_appearance import appearance_field


class GrassAppearanceTests(unittest.TestCase):
    def field(self,colour,support=255):
        return appearance_field(np.tile(colour,(40,40,1)),np.full((40,40),support),(2.,2.))

    def test_green_and_dry_endpoints(self):
        self.assertEqual(int(self.field([60,140,45])[20,20,0]),255)
        self.assertEqual(int(self.field([150,130,90])[20,20,0]),0)

    def test_exposure_scale_does_not_change_mixture(self):
        a=self.field([80,100,60]);b=self.field([40,50,30])
        np.testing.assert_array_equal(a,b)

    def test_unsupported_and_black_are_invalid(self):
        self.assertFalse(self.field([80,100,60],0)[:,:,1].any())
        self.assertFalse(self.field([0,0,0])[:,:,1].any())

    def test_excluded_pavement_does_not_tint_grass(self):
        support=np.full((40,40),255);support[:,:20]=0
        a=np.tile([80,100,60],(40,40,1));b=a.copy();b[:,:20]=[255,0,255]
        np.testing.assert_array_equal(appearance_field(a,support,(2.,2.)),appearance_field(b,support,(2.,2.)))

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):self.field([np.nan,0,0])

    def test_deterministic_bounded_field(self):
        a=self.field([80,100,60]);np.testing.assert_array_equal(a,self.field([80,100,60]))
        self.assertEqual(a.dtype,np.uint8);self.assertEqual(a.shape,(40,40,4))


if __name__=='__main__':unittest.main()
