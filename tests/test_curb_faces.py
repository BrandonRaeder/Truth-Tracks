import copy
import sys
from pathlib import Path
import unittest
import numpy as np
from shapely.geometry import box,Point,Polygon
from shapely.ops import unary_union
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_road_surfaces import mesh, surfaces
from generate_curb_faces import generate, boundary_loops
from refine_terrain_surface import terrain_heights


class CurbFacesTests(unittest.TestCase):
    def scene(self,geometry):
        terrain={'west_m':-20,'east_m':20,'south_m':-20,'north_m':20,'width':3,'height':3,
                 'heights_m':[2,3,4,1,2,3,0,1,2]}
        return {'terrain':terrain,'road_surfaces':{'sidewalk':mesh(geometry)}}

    def test_faces_close_only_outer_and_hole_boundaries(self):
        area=box(-10,-10,10,10).difference(box(-3,-3,3,3));scene=self.scene(area)
        before=copy.deepcopy(scene);faces=generate(scene)
        self.assertEqual(scene,before)
        self.assertEqual(faces['audit']['loops'],2)
        self.assertAlmostEqual(faces['audit']['boundary_length_m'],area.length,places=6)
        v=np.asarray(faces['vertices'])
        for i in range(0,len(v),4):
            a,b,c,d=v[i:i+4];mid=(a[:2]+d[:2])/2
            self.assertLess(area.boundary.distance(Point(mid)),1e-6)
            normal=np.cross(b-a,c-a);normal/=np.linalg.norm(normal)
            self.assertFalse(area.contains(Point(mid+normal[:2]*.001)))
            self.assertTrue(area.contains(Point(mid-normal[:2]*.001)))
        self.assertEqual(len(faces['triangles']),faces['audit']['boundary_edges']*6)

    def test_sloped_terrain_contact_and_physical_uv_scale(self):
        scene=self.scene(box(-8,-8,8,8));result=generate(scene)
        v=np.asarray(result['vertices']);uv=np.asarray(result['uv_m'])
        for i in range(0,len(v),4):
            a,b,c,d=v[i:i+4]
            self.assertAlmostEqual(a[2],terrain_heights(scene['terrain'],a)+.18)
            self.assertAlmostEqual(b[2],terrain_heights(scene['terrain'],b)-.02)
            self.assertAlmostEqual(np.linalg.norm(d[:2]-a[:2]),uv[i+3,0]-uv[i,0])
            self.assertAlmostEqual(a[2]-b[2],uv[i+1,1]-uv[i,1])

    def test_point_touching_islands_keep_separate_loops(self):
        scene=self.scene(unary_union([box(0,0,5,5),box(5,5,10,10)]))
        result=generate(scene)
        self.assertEqual(result['audit']['loops'],2)
        self.assertAlmostEqual(result['audit']['boundary_length_m'],40)

    def test_collapsed_sliver_does_not_create_an_internal_wall(self):
        scene=self.scene(box(0,0,10,10));sidewalk=scene['road_surfaces']['sidewalk']
        expected=generate(scene)['audit']['boundary_length_m']
        sidewalk['triangles'] += [0,0,1]
        self.assertAlmostEqual(generate(scene)['audit']['boundary_length_m'],expected)

    def test_baked_grade_top_preserved_and_base_embedded(self):
        scene=self.scene(box(0,0,5,5));walk=scene['road_surfaces']['sidewalk']
        walk['baked_terrain_height']=True
        for v in walk['vertices']:v[2]=10
        result=generate(scene);v=np.asarray(result['vertices'])
        self.assertTrue(np.all(v[::4,2]==10.18))
        self.assertTrue(np.all(v[1::4,2] < terrain_heights(scene['terrain'],v[1::4])))
        self.assertGreater(result['audit']['max_face_height_m'],5)

    def test_crossroads_remain_open(self):
        scene=self.scene(box(0,0,1,1));scene['roads']=[
            {'points':[[-18,0,0],[18,0,0]],'width_m':8,'tags':{'highway':'residential'}},
            {'points':[[0,-18,0],[0,18,0]],'width_m':8,'tags':{'highway':'residential'}}]
        result=surfaces(scene);v=np.asarray(result['curbs']['vertices'])
        for i in range(0,len(v),4):
            midpoint=(v[i]+v[i+3])/2
            self.assertFalse(box(-3.99,-3.99,3.99,3.99).contains(Point(midpoint[:2])))


if __name__=='__main__':unittest.main()
