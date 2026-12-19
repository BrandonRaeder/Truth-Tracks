import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from ground_macro import coverage,filter_taps,KERNEL

class GroundMacroTests(unittest.TestCase):
    def test_other_surfaces_cannot_bleed_into_soil(self):
        colours=np.array([[.1,.15,.08],[1,1,1],[.9,.8,.6],[.3,.3,.3],[.1,.15,.08]])
        masks=np.array([[0,1,0,1],[0,0,0,0],[0,0,1,1],[0,0,0,0],[0,1,0,1]])
        np.testing.assert_allclose(filter_taps(colours,coverage(masks))[1],colours[0],atol=1e-12)

    def test_natural_priority_blocks_grass_colour(self):
        base=np.tile([1.,0,0,1],(5,1));natural=np.zeros((5,2));natural[1:]=[1,0]
        colours=np.ones((5,3));colours[0]=[.02,.08,.01]
        np.testing.assert_allclose(filter_taps(colours,coverage(base,natural))[0],colours[0],atol=1e-12)

    def test_uniform_coverage_retains_existing_kernel(self):
        rgb=np.arange(15).reshape(5,3)/20
        masks=np.tile([1.,0,0,1],(5,1))
        np.testing.assert_allclose(filter_taps(rgb,coverage(masks))[0],KERNEL@rgb,atol=1e-6)

    def test_distant_colour_and_unsupported_fallback_are_exact(self):
        rgb=np.arange(15).reshape(5,3)/20
        np.testing.assert_allclose(filter_taps(rgb,np.zeros((5,6))),np.tile(rgb[0],(6,1)))
        np.testing.assert_allclose(filter_taps(rgb,np.ones((5,6)),fade=0),np.tile(rgb[0],(6,1)))

    def test_quantized_overlapping_weights_remain_bounded(self):
        weights=coverage([[.7,.7,0,1]],[[.7,.7]])
        np.testing.assert_allclose(weights,[[0,0,0,0,.5,.5]])
        np.testing.assert_allclose(coverage([[0,0,0,1]],gravel=False),np.zeros((1,6)))

if __name__=='__main__':unittest.main()
