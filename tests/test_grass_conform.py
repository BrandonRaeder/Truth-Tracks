import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from verify_grass_conform import shader_height,triangle_height

class GrassConformTests(unittest.TestCase):
    def test_opposite_diagonals_on_saddle(self):
        grid=np.array([[0,0],[0,100]],dtype=np.float32);extent=dict(west_m=0,east_m=1,south_m=0,north_m=1)
        point=np.array([[.25,.75]])
        self.assertAlmostEqual(float(shader_height(grid,extent,point,False)[0]),0)
        self.assertAlmostEqual(float(shader_height(grid,extent,point,True)[0]),.25)
        for native in (False,True):np.testing.assert_allclose(shader_height(grid,extent,point,native),triangle_height(grid,extent,point,native),atol=1e-6)
    def test_random_root_samples_match_triangle_planes(self):
        rng=np.random.default_rng(20261011);grid=rng.uniform(-200,200,(29,37)).astype(np.float32)
        extent=dict(west_m=-501.7,east_m=499.3,south_m=-497.1,north_m=502.9)
        xy=rng.uniform([-501.7,-497.1],[499.3,502.9],(10000,2))
        for native in (False,True):np.testing.assert_allclose(shader_height(grid,extent,xy,native),triangle_height(grid,extent,xy,native),atol=3e-5,rtol=0)
    def test_flat_surface_including_grid_edges(self):
        grid=np.full((3,3),-123.5,dtype=np.float32);extent=dict(west_m=-1,east_m=1,south_m=-1,north_m=1)
        xy=np.array([[-1,1],[1,1],[-1,-1],[1,-1],[0,0]])
        for native in (False,True):np.testing.assert_allclose(shader_height(grid,extent,xy,native),-1.235,atol=1e-6)

if __name__=='__main__':unittest.main()
