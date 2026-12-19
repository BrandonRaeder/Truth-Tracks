import collections
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
from shapely.geometry import Polygon,box,Point
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from refine_terrain_surface import refine,terrain_heights
from generate_road_surfaces import conformed_paint

class TerrainSurfaceTests(unittest.TestCase):
    def setUp(self):
        y,x=np.mgrid[0:11,0:11]
        self.terrain={'width':11,'height':11,'west_m':0,'east_m':10,'south_m':0,'north_m':10,'heights_m':(.6*np.exp(-((x-5)**2+(y-5)**2)/3)).ravel().tolist()}
        self.mesh={'vertices':[[0,0,0],[10,0,0],[10,10,0],[0,10,0]],'triangles':[0,1,2,0,2,3]}
    def test_refinement_preserves_area_and_shared_edges(self):
        original=copy.deepcopy(self.terrain);result=refine(self.mesh,self.terrain)
        self.assertEqual(original,self.terrain);self.assertGreater(len(result['vertices']),4)
        self.assertLessEqual(result['terrain_refinement']['max_probe_error_m'],.015)
        v=np.asarray(result['vertices']);faces=np.asarray(result['triangles']).reshape(-1,3)
        self.assertAlmostEqual(sum(Polygon(v[f,:2]).area for f in faces),100,places=7)
        edges=collections.Counter(tuple(sorted((a,b))) for f in faces for a,b in zip(f,np.roll(f,-1)))
        for (a,b),count in edges.items():
            self.assertIn(count,(1,2))
            if count==1:
                p=(v[a]+v[b])*.5
                self.assertTrue(any(abs(p[axis]-boundary)<1e-8 for axis in (0,1) for boundary in (0,10)),'Interior T-junction/crack')
    def test_paint_matches_host_triangle_surface(self):
        road=refine(self.mesh,self.terrain);paint=conformed_paint(box(2,4.94,8,5.06),road,self.terrain)
        v=np.asarray(road['vertices']);faces=np.asarray(road['triangles']).reshape(-1,3);z=terrain_heights(self.terrain,v)
        polygons=[Polygon(v[f,:2]) for f in faces];pv=np.asarray(paint['vertices']);pf=np.asarray(paint['triangles']).reshape(-1,3)
        self.assertAlmostEqual(sum(Polygon(pv[f,:2]).area for f in pf),.72,places=6)
        for f in pf:
            centre=pv[f].mean(axis=0);host=next(i for i,p in enumerate(polygons) if p.buffer(1e-9).covers(Point(*centre[:2])))
            a,b,c=v[faces[host],:2];u,w=np.linalg.solve(np.column_stack((b-a,c-a)),centre[:2]-a)
            za,zb,zc=z[faces[host]];self.assertAlmostEqual(centre[2],za+u*(zb-za)+w*(zc-za),places=6)

    def test_edge_bound_samples_long_flat_slivers_and_remains_conforming(self):
        mesh={'vertices':[[0,0,0],[100,0,0],[100,.01,0],[0,.01,0]],'triangles':[0,1,2,0,2,3]}
        result=refine(mesh,self.terrain,height_sampler=lambda p:np.zeros(p.shape[:-1]),max_edge_length=20)
        v=np.asarray(result['vertices']);faces=np.asarray(result['triangles']).reshape(-1,3)
        self.assertLessEqual(result['terrain_refinement']['max_edge_length_m'],20)
        self.assertAlmostEqual(sum(Polygon(v[f,:2]).area for f in faces),1.,places=10)
        edges=collections.Counter(tuple(sorted((a,b))) for f in faces for a,b in zip(f,np.roll(f,-1)))
        for (a,b),count in edges.items():
            self.assertIn(count,(1,2))
            if count==1:
                p=(v[a]+v[b])*.5
                self.assertTrue(abs(p[0])<1e-10 or abs(p[0]-100)<1e-10 or abs(p[1])<1e-10 or abs(p[1]-.01)<1e-10)

if __name__=='__main__':unittest.main()
