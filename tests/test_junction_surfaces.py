from pathlib import Path
import sys
import unittest
import numpy as np
from shapely.geometry import Polygon
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_road_surfaces import surfaces
from prepare_connected_scene import continuation_polygon


def mesh_area(mesh):
    v=np.array(mesh['vertices']);tri=np.array(mesh['triangles']).reshape(-1,3)
    if not len(tri):return 0.
    a=v[tri[:,1],:2]-v[tri[:,0],:2];b=v[tri[:,2],:2]-v[tri[:,0],:2]
    return np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()*.5


class JunctionSurfaceTests(unittest.TestCase):
    def test_junction_fills_area_beyond_individual_lane_corridors(self):
        scene={'roads':[{'points':[[-10,0,0],[10,0,0]],'width_m':6,'tags':{'highway':'residential'}}], 'connected_junction_surfaces':[{'exterior':[[-5,-5],[5,-5],[5,5],[-5,5]]}]}
        result=surfaces(scene)
        self.assertAlmostEqual(mesh_area(result['asphalt']),160.,places=5)
        for key in ['sidewalk','markings']:
            v=np.asarray(result[key]['vertices']);tri=np.asarray(result[key]['triangles']).reshape(-1,3)
            for face in tri:
                self.assertLess(Polygon(v[face,:2]).intersection(Polygon(scene['connected_junction_surfaces'][0]['exterior'])).area,1e-7)

    def test_explicit_junction_hole_is_preserved(self):
        scene={'roads':[],'connected_junction_surfaces':[{'exterior':[[0,0],[10,0],[10,10],[0,10]],'holes':[[[2,2],[8,2],[8,8],[2,8]]]}]}
        self.assertAlmostEqual(mesh_area(surfaces(scene)['asphalt']),64.,places=5)

    def test_invalid_junction_is_rejected(self):
        with self.assertRaises(ValueError):surfaces({'roads':[],'connected_junction_surfaces':[{'exterior':[[0,0],[10,10],[0,10],[10,0]]}]})

    def test_internal_vehicle_path_cannot_expand_pavement(self):
        scene={'roads':[],'connected_junction_surfaces':[{'exterior':[[0,0],[10,0],[10,10],[0,10]]}],'connected_lane_corridors':[{'points':[[0,0],[20,20]],'width_m':3.2,'internal':True}]}
        self.assertAlmostEqual(mesh_area(surfaces(scene)['asphalt']),100.,places=5)

    def test_short_straight_crossing_has_road_edge_continuity(self):
        p=continuation_polygon([[-10,0],[-1,0]],[[1,0],[10,0]],3.2,3.2)
        self.assertAlmostEqual(p.area,6.4)
        self.assertIsNone(continuation_polygon([[-10,0],[-1,0]],[[1,0],[1,10]],3.2,3.2))
        self.assertIsNone(continuation_polygon([[-10,0],[-1,0]],[[20,0],[30,0]],3.2,3.2))


if __name__=='__main__':unittest.main()
