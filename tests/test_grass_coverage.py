import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from grass_coverage import compose
from prepare_surface_mask import inspection_points

class GrassCoverageTests(unittest.TestCase):
    def test_rock_and_snow_replace_grass_but_unknown_does_not(self):
        ground=np.zeros((1,4,4),dtype=np.uint8);ground[:,:,0]=255
        natural=np.zeros_like(ground);natural[0,0,0]=255;natural[0,1,1]=255
        natural[0,2,:2]=[128,127]
        np.testing.assert_array_equal(compose(ground,natural),[[0,0,0,255]])

    def test_partial_coverage_preserves_only_remaining_grass_fraction(self):
        ground=np.zeros((1,3,4),dtype=np.uint8);ground[:,:,0]=[255,100,2]
        natural=np.zeros_like(ground);natural[:,:,0]=[128,51,64]
        np.testing.assert_array_equal(compose(ground,natural),[[127,80,1]])

    def test_overlapping_rounded_natural_weights_cannot_wrap(self):
        ground=np.full((1,1,4),255,dtype=np.uint8);natural=ground.copy();natural[0,0,:2]=[128,128]
        self.assertEqual(int(compose(ground,natural)[0,0]),0)

    def test_legacy_masks_are_unchanged_and_grid_mismatch_rejected(self):
        ground=np.arange(24,dtype=np.uint8).reshape(2,3,4)
        np.testing.assert_array_equal(compose(ground),ground[:,:,0])
        with self.assertRaises(ValueError):compose(ground,np.zeros((3,2,4),dtype=np.uint8))

    def test_grass_inspection_avoids_mapped_bare_rock(self):
        scene={'terrain':dict(west_m=0,east_m=40,south_m=0,north_m=40)}
        ground=np.zeros((20,20,4),dtype=np.uint8);ground[:,:,0]=ground[:,:,3]=255
        natural=np.zeros_like(ground);natural[:,:15,0]=255
        self.assertGreater(inspection_points(scene,ground,natural)['grass'][0],30)

    def test_grass_inspection_rejects_steep_grassland(self):
        scene={'terrain':dict(west_m=0,east_m=40,south_m=0,north_m=40,width=3,height=3,heights_m=[0,20,40]*3)}
        ground=np.zeros((20,20,4),dtype=np.uint8);ground[:,:,0]=ground[:,:,3]=255
        self.assertNotIn('grass',inspection_points(scene,ground))

if __name__=='__main__':unittest.main()
