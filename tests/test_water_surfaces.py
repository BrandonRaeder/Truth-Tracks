import sys
import unittest
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from generate_water_surfaces import surfaces, terrain_exclusions


class WaterTests(unittest.TestCase):
    def test_only_fully_water_terrain_quads_removed(self):
        terrain={'width':5,'height':5,'west_m':0,'east_m':4,'south_m':0,'north_m':4}
        # Coast crosses column 1. Keep the partial coast quads, exclude 2 and 3.
        water=Polygon([(1.5,0),(4,0),(4,4),(1.5,4)])
        result=terrain_exclusions(terrain,water)
        self.assertEqual(result['runs'],[[2,2],[6,2],[10,2],[14,2]])

    def test_island_holes_area_and_boundary_wave_fade(self):
        outer=[[-12,-12,0],[12,-12,0],[12,12,0],[-12,12,0]]
        hole=[[-3,-3,0],[3,-3,0],[3,3,0],[-3,3,0]]
        result=surfaces({'coast': {'status':'resolved','water_regions':[{'exterior':outer,'holes':[hole]}], 'water_surface_local_m':-7.3}})
        vertices=np.asarray(result['vertices'])
        total=0
        domain=Polygon(np.asarray(outer)[:,:2],[np.asarray(hole)[:,:2]])
        for indices in np.asarray(result['triangles']).reshape(-1,3):
            triangle=Polygon(vertices[indices,:2])
            self.assertTrue(domain.covers(triangle))
            total+=triangle.area
        self.assertAlmostEqual(total,domain.area)
        self.assertTrue(np.all(vertices[:,2]==-7.3))
        self.assertEqual(len(vertices),len(result['shore_fade']))
        for p,fade in zip(vertices,result['shore_fade']):
            if max(abs(p[0]),abs(p[1]))==12:self.assertEqual(fade,0)
        self.assertGreater(max(result['shore_fade']),0)

    def test_unresolved_coast_has_no_invented_water(self):
        self.assertEqual(surfaces({'coast':{'status':'unresolved'}})['triangles'],[])

    def test_invalid_polygon_fails(self):
        with self.assertRaises(ValueError):
            surfaces({'coast':{'status':'resolved','water_polygons':[[[0,0,0],[4,4,0],[0,4,0],[4,0,0]]], 'water_surface_local_m':0}})
