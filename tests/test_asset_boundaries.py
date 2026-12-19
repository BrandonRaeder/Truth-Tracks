import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from asset_boundaries import boundary_loops

class BoundaryTests(unittest.TestCase):
    def test_welds_sharp_edge_duplicates_without_internal_diagonal(self):
        points=[(0,0,0),(1,0,0),(1,1,0),(0,0,0),(1,1,0),(0,1,0)]
        loops=boundary_loops(points,[[0,1,2],[3,4,5]])
        self.assertEqual(len(loops),1);self.assertEqual(len(loops[0]),4)
        self.assertEqual(set(loops[0]),{(0.,0.,0.),(1.,0.,0.),(1.,1.,0.),(0.,1.,0.)})
    def test_keeps_separate_openings(self):
        points=[(0,0,0),(1,0,0),(0,1,0),(3,0,0),(4,0,0),(3,1,0)]
        self.assertEqual(sorted(map(len,boundary_loops(points,[[0,1,2],[3,4,5]]))),[3,3])
    def test_rejects_touching_branched_rims(self):
        points=[(0,0,0),(1,0,0),(0,1,0),(-1,0,0),(0,-1,0)]
        with self.assertRaisesRegex(ValueError,'branches'):boundary_loops(points,[[0,1,2],[0,3,4]])
