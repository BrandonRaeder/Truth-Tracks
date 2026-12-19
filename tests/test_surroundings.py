import sys
from pathlib import Path
import unittest
import numpy as np
import shapely
from shapely.geometry import box,Polygon
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_surroundings import triangulate_context,conform_edges,connected_marine,curvature


class SurroundingsTests(unittest.TestCase):
    def test_island_and_inner_hole_preserved(self):
        region=box(-100,-100,100,100).difference(box(-12,-18,17,13)).difference(box(40,40,52,62))
        vertices,faces=triangulate_context(region,25)
        polys=shapely.polygons(vertices[faces,:2])
        self.assertLess(abs(float(shapely.area(polys).sum())-region.area),1e-7)
        self.assertTrue(np.all(shapely.covers(region,polys)))

    def test_terrain_t_junction_is_split(self):
        v=np.array([[0,0,0],[10,0,0],[0,10,0],[5,0,0],[0,-10,0]],dtype=float)
        f=np.array([[0,1,2],[0,4,3],[3,4,1]],dtype=np.uint32)
        vertices,faces=conform_edges(v,f)
        edges={tuple(sorted((int(a),int(b)))) for face in faces for a,b in zip(face,np.roll(face,-1))}
        self.assertNotIn((0,1),edges)
        self.assertIn((0,3),edges);self.assertIn((1,3),edges)
        self.assertAlmostEqual(float(shapely.area(shapely.polygons(vertices[faces,:2])).sum()),100)

    def test_marine_seed_does_not_flood_lake_or_diagonal(self):
        classes=np.full((40,40),30,dtype=np.uint8);classes[10:30,:12]=80
        classes[9,12]=80;classes[18:22,26:30]=80
        extent={'west_m':0,'east_m':400,'south_m':0,'north_m':400}
        water,audit=connected_marine(classes,extent,box(10,120,100,270))
        self.assertEqual(audit['selected_water_pixels'],240);self.assertAlmostEqual(water.area,24000)
        self.assertFalse(water.intersects(box(260,180,300,220)))
        with self.assertRaises(ValueError):connected_marine(classes,extent,box(320,120,390,270))

    def test_earth_curvature_is_downward_and_origin_continuous(self):
        drop=curvature(np.array([[0.,0,0],[10000.,0,0],[0,10000.,0]]),47.5)
        self.assertEqual(drop[0],0)
        self.assertTrue(np.all((drop[1:]>7.8)&(drop[1:]<7.9)))


if __name__=='__main__':unittest.main()
