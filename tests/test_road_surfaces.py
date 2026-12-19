import sys
from pathlib import Path
import unittest
from shapely.geometry import Polygon, box, Point
from shapely.ops import unary_union
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_road_surfaces import mesh, surfaces, sidewalk_sides


def triangles(data):
    return [Polygon([data['vertices'][j][:2] for j in data['triangles'][i:i+3]]) for i in range(0,len(data['triangles']),3)]


class RoadSurfacesTests(unittest.TestCase):
    def test_directional_sidewalks_and_oneway_reversal(self):
        for value,ys in [('left',(4.5,)),('right',(-4.5,)),('both',(4.5,-4.5))]:
            for reversed_way in (False,True):
                tags={'highway':'primary','sidewalk':value}
                points=[[-25,0,0],[25,0,0]]
                if reversed_way:tags['oneway']='-1';points.reverse()
                result=surfaces({'roads':[{'points':points,'width_m':8,'tags':tags}]})
                sidewalk=unary_union(triangles(result['sidewalk']))
                for y in (-4.5,4.5):self.assertEqual(sidewalk.covers(Point(0,y)),y in ys)
                self.assertAlmostEqual(sidewalk.area,75*len(ys),places=5)

    def test_sidewalk_precedence_and_separate_geometry(self):
        base={'highway':'residential','sidewalk':'both'}
        for absent in ('no','none','separate','lane','unknown'):
            self.assertEqual(sidewalk_sides({**base,'sidewalk':absent}),(False,False))
        self.assertEqual(sidewalk_sides({**base,'sidewalk:both':'separate','sidewalk:left':'yes'}),(True,False))
        self.assertEqual(sidewalk_sides({**base,'sidewalk:both':'yes','sidewalk:right':'no'}),(True,False))
        self.assertEqual(sidewalk_sides({'highway':'service','sidewalk:right':'yes'}),(False,True))
        self.assertEqual(sidewalk_sides({'highway':'residential'}),(True,True))
        self.assertEqual(sidewalk_sides({'highway':'track'}),(False,False))

    def test_constrained_mesh_preserves_holes_and_area(self):
        source=box(-15,-15,15,15).difference(box(-3,-4,3,4))
        faces=triangles(mesh(source));joined=unary_union(faces)
        self.assertAlmostEqual(sum(p.area for p in faces),source.area,places=6)
        self.assertLess(joined.symmetric_difference(source).area,1e-6)
        self.assertFalse(joined.covers(Point(0,0)))

    def test_crossing_has_no_sidewalk_or_paint_obstacles(self):
        roads=[{'points':[[-25,0,0],[25,0,0]],'width_m':8,'tags':{'highway':'residential'}},{'points':[[0,-25,0],[0,25,0]],'width_m':8,'tags':{'highway':'residential'}}]
        result=surfaces({'roads':roads})
        asphalt=unary_union(triangles(result['asphalt']))
        sidewalk=unary_union(triangles(result['sidewalk']))
        paint=unary_union(triangles(result['markings']))
        self.assertTrue(asphalt.covers(box(-4,-4,4,4)))
        self.assertLess(asphalt.intersection(sidewalk).area,1e-6)
        self.assertAlmostEqual(sum(p.area for p in triangles(result['sidewalk'])),sidewalk.area,places=6)
        self.assertLess(paint.intersection(box(-4,-4,4,4)).area,1e-6)
        self.assertGreater(paint.area,0)

    def test_osm_conversion_and_clipping_retain_physical_side(self):
        from prepare_scene import convert
        from enrich_geography import enrich
        raw={'elements':[{'type':'way','id':123,'tags':{'highway':'primary','sidewalk':'left','oneway':'-1'},
                          'geometry':[{'lat':0,'lon':-.001},{'lat':0,'lon':.001}]}]}
        scene=enrich(convert(raw,'direction_test',0,0,50),raw)
        result=surfaces(scene)
        sidewalk=unary_union(triangles(result['sidewalk']))
        self.assertTrue(sidewalk.covers(Point(0,4.2)))
        self.assertFalse(sidewalk.covers(Point(0,-4.2)))
        self.assertAlmostEqual(sidewalk.area,150,places=5)
