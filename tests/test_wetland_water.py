import sys,unittest
from pathlib import Path
import numpy as np
from shapely.geometry import Point
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_wetland_water import grid_mesh,wet_regions,encode,decode

class WetlandWaterTests(unittest.TestCase):
    def test_linear_slope_shore_matches_exact_triangle_intersection(self):
        v=np.array([[0,0,0],[2,0,2],[0,2,0],[2,2,2]],float);f=np.array([[0,1,2],[1,3,2]])
        water,audit=wet_regions(v,f,np.ones(4))
        self.assertAlmostEqual(water.area,2.,places=10);self.assertEqual(water.bounds,(0.,0.,1.,2.))
        self.assertTrue(water.covers(Point(.5,1)));self.assertFalse(water.covers(Point(1.5,1)))

    def test_native_and_runtime_diagonal_change_real_inundation_geometry(self):
        terrain=dict(width=2,height=2,west_m=0.,east_m=2.,north_m=2.,south_m=0.,heights_m=[0.,2.,2.,0.])
        # Use the source two-triangle quad for an independent saddle example.
        v=np.array([[0,2,0],[2,2,2],[0,0,2],[2,0,0]],float)
        runtime,_=wet_regions(v,[[0,1,2],[1,3,2]],np.ones(4))
        native,_=wet_regions(v,[[0,1,3],[0,3,2]],np.ones(4))
        self.assertAlmostEqual(runtime.area,1.);self.assertAlmostEqual(native.area,3.)
        self.assertFalse(runtime.covers(Point(1,1)));self.assertTrue(native.covers(Point(1,1)))

    def test_dry_island_and_missing_support_are_not_filled(self):
        terrain=dict(width=5,height=5,west_m=0.,east_m=4.,north_m=4.,south_m=0.,heights_m=np.zeros(25))
        v,f,b=grid_mesh(terrain);v[12,2]=3;head=np.ones(25)
        water,_=wet_regions(v,f,head,b)
        self.assertFalse(water.covers(Point(2,2)));self.assertTrue(water.covers(Point(.5,.5)))
        v[12,2]=0;head[12]=np.nan
        water,_=wet_regions(v,f,head,b)
        self.assertFalse(water.covers(Point(2,2)));self.assertTrue(water.covers(Point(.5,.5)))

    def test_binary_codec_rejects_truncation_trailing_data_and_bad_indices(self):
        v=np.array([[0,0,1,0],[1,0,1,1],[0,1,1,1]],float);f=np.array([[0,1,2]])
        data=encode(v,f);actual,faces=decode(data);np.testing.assert_array_equal(actual,v);np.testing.assert_array_equal(faces,f)
        for bad in [data[:-1],data+b'extra']:
            with self.assertRaises(ValueError):decode(bad)
        with self.assertRaises(ValueError):encode(v,[[0,1,3]])

if __name__=='__main__':unittest.main()
