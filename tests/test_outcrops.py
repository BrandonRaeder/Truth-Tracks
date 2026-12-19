import copy
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rendered_terrain_height import RenderedHeight
from generate_outcrops import support_geometry,fit_surface,generate
from test_rocks import scene,mask

def grid():
    return {'width':64,'height':64,'west_m':0,'east_m':63,'south_m':0,'north_m':63,'heights_m':np.zeros(64*64)}
def cap():
    return {'vertices_ue_local_m':[[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0],[0,0,1]],
            'triangles':[0,1,4,1,2,4,2,3,4,3,0,4]}

class OutcropTests(unittest.TestCase):
    def test_runtime_and_native_diagonals_are_distinct(self):
        t=grid();t['heights_m'][6*64+6]=1
        p=np.array([[5.25,63-5.5],[5.75,63-5.75]])
        np.testing.assert_allclose(RenderedHeight(t).height(p),[0,.5])
        np.testing.assert_allclose(RenderedHeight(t,True).height(p),[.25,.75])

    def test_edge_extrema_include_interior_valley(self):
        t=grid();t['heights_m'][5*64+31]=-1
        edge=np.array([[[0,57.75,0],[63,57.75,0]]])
        for native in (False,True):
            terrain=RenderedHeight(t,native);clearance,count=terrain.edge_clearance(edge)
            self.assertGreater(count,100);self.assertLess(clearance.min(),-.5)
            dense=np.linspace(edge[0,0],edge[0,1],100001)
            self.assertAlmostEqual(clearance.min(),terrain.height(dense[:,:2]).min(),delta=.001)

    def test_native_resampling_quantization_at_nodes(self):
        t=scene()['terrain'];t['heights_m']=np.tile(np.linspace(-.1,.1,t['width']),t['height'])
        h=RenderedHeight(t,True);p=np.array([[0,0],[-100,100],[100,-100]])
        np.testing.assert_allclose(h.height(p),[0,-.1015625,.1015625])

    def test_flat_cap_boundary_is_buried_and_interior_exposed(self):
        t=scene()['terrain'];terrains=[RenderedHeight(t,n) for n in (False,True)]
        v,f,b,a=support_geometry(cap())
        item,points=fit_surface(v,f,b,a,np.array([0.,0.,1.]),17.,1.,np.array([0.,0.]),terrains)
        np.testing.assert_allclose(item['boundary_clearance_m'],[.03,.03],atol=1e-12)
        self.assertAlmostEqual(item['maximum_exposed_relief_m'],.97)
        self.assertAlmostEqual(item['exposed_area_fraction'],1)
        for terrain in terrains:self.assertGreaterEqual(terrain.edge_clearance(points[b])[0].min(),.03-1e-10)

    def test_sloping_cap_is_supported_in_both_representations(self):
        t=scene()['terrain'];t['heights_m']=np.tile(np.linspace(-20,20,201),201)
        terrains=[RenderedHeight(t,n) for n in (False,True)];v,f,b,a=support_geometry(cap())
        normal=np.array([-.2,0,1]);normal/=np.linalg.norm(normal)
        item,points=fit_surface(v,f,b,a,normal,131.,1.1,np.array([0.,0.]),terrains)
        self.assertGreater(item['exposed_area_fraction'],.5)
        for terrain in terrains:self.assertGreaterEqual(terrain.edge_clearance(points[b])[0].min(),.03-1e-10)

    def test_deterministic_bounded_and_source_unchanged(self):
        s=scene();saved=copy.deepcopy(s);catalog={'dimensions_m':[4,4,1]}
        a=generate(s,mask(),catalog,cap(),maximum=4);b=generate(s,mask(),catalog,cap(),maximum=4)
        self.assertEqual(a,b);self.assertEqual(s,saved);self.assertEqual(len(a['instances']),4)
        for item in a['instances']:self.assertGreaterEqual(min(item['boundary_clearance_m']),.03-1e-10)

    def test_unsupported_and_snow_masks_are_omitted(self):
        for m in (np.zeros((200,200,4),np.uint8),np.full((200,200,4),255,np.uint8)):
            self.assertEqual(generate(scene(),m,{},cap(),maximum=4)['instances'],[])

    def test_multiple_scans_are_stable_and_keep_disjoint_footprints(self):
        s=scene();a=cap();b=copy.deepcopy(a)
        for p in b['vertices_ue_local_m']:p[0]*=.6
        catalogs=[{'dimensions_m':[4,4,1]},{'dimensions_m':[2.4,4,1]}]
        options=dict(maximum=16,alternatives=[(catalogs[1],b)])
        first=generate(s,mask(),catalogs[0],a,**options)
        self.assertEqual(first,generate(s,mask(),catalogs[0],a,**options))
        self.assertEqual(first['version'],2);self.assertEqual(first['variants'],catalogs)
        self.assertEqual({i['variant'] for i in first['instances']},{0,1})
        from shapely import MultiPoint
        shapes=[]
        for item in first['instances']:
            source=[a,b][item['variant']];v,_,_,_=support_geometry(source)
            from audit_outcrops import pose
            shape=MultiPoint(pose(v,item)[:,:2]).convex_hull
            self.assertTrue(all(shape.distance(other)>=.3-1e-8 for other in shapes));shapes.append(shape)

    def test_steep_scan_fit_buries_every_boundary(self):
        s=scene();t=s['terrain'];t['heights_m']=np.tile(np.linspace(-250,250,t['width']),t['height'])
        terrains=[RenderedHeight(t,n) for n in (False,True)];v,f,b,a=support_geometry(cap())
        normal=np.array([-2.5,0,1]);normal/=np.linalg.norm(normal)
        item,points=fit_surface(v,f,b,a,normal,91.,1.,np.array([0.,0.]),terrains)
        self.assertLess(normal[2],.5);self.assertGreater(item['exposed_area_fraction'],.12)
        for terrain in terrains:self.assertGreaterEqual(terrain.edge_clearance(points[b])[0].min(),.03-1e-10)

if __name__=='__main__':unittest.main()
