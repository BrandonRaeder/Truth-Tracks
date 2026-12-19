import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from horizon_elevation import grid,choose,fill_documented_ocean,parse_index

class HorizonEvidenceTests(unittest.TestCase):
    def test_public_gap_uses_global90_not_ocean(self):
        sources,ocean=choose([(28,-17),(28,-16),(27,-18)],{(28,-17):'fine'},
            {(28,-17):'coarse_a',(28,-16):'coarse_b'})
        self.assertEqual(sources,[((28,-17),30,'fine'),((28,-16),90,'coarse_b')])
        self.assertEqual(ocean,[(27,-18)])

    def test_land_nodata_is_never_invented(self):
        values=np.array([[np.nan,np.nan]],dtype=np.float32);indices=np.full((1,2),65535,dtype=np.uint16)
        with self.assertRaisesRegex(ValueError,'documented land tile'):
            fill_documented_ocean(values,indices,[0,0,2,1],[(0,0)])
        self.assertEqual(values[0,0],0)
        self.assertTrue(np.isnan(values[0,1]))

    def test_ocean_fill_preserves_measured_samples(self):
        values=np.array([[np.nan,12]],dtype=np.float32);indices=np.array([[65535,1]],dtype=np.uint16)
        self.assertEqual(fill_documented_ocean(values,indices,[0,0,2,1],[(0,0),(0,1)]),1)
        np.testing.assert_array_equal(values,[[0,12]]);np.testing.assert_array_equal(indices,[[0,1]])

    def test_budgets_and_wrapped_requests(self):
        bounds,size,cells=grid(28.272,-16.642,100000,250)
        self.assertEqual(size,800);self.assertLessEqual(len(cells),32)
        for args in [(0,179.9,100000,250),(0,0,150001,250),(0,0,150000,200),(81,0,100000,250),(0,0,float('nan'),250)]:
            with self.assertRaises(ValueError):grid(*args)

    def test_index_corruption_fails_closed(self):
        with self.assertRaisesRegex(ValueError,'Unexpected'):parse_index(b'not a tile',30)
        item=b'Copernicus_DSM_COG_10_N00_00_E006_00_DEM\n'
        with self.assertRaisesRegex(ValueError,'duplicate'):parse_index(item*2,30)
        with self.assertRaisesRegex(ValueError,'Incomplete'):parse_index(item,30)

if __name__=='__main__':unittest.main()
