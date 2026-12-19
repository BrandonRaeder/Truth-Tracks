import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import shapely
from shapely import affinity
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rock_clusters import add_clusters,projected_footprint
from test_rocks import scene,mask

VARIANTS=[{'mesh':'/Game/Nature/Rocks/SM_'+name,'dimensions_m':dims} for name,dims in
          [('Boulder01',[1.3,1.8,1.]),('Rock07',[.17,.32,.14]),('Rock09',[.07,.14,.033])]]
def layer():
    return {'version':1,'instances':[{'id':str(i),'position_enu_m':[x,-20,6.75],
            'normal_enu':[0,0,1],'scale':1.,'yaw_deg':10.,'footprint_radius_m':1.1,'terrain_fit_max_error_m':0.}
            for i,x in enumerate((-20.,20.))], 'inspection':{'camera_enu_m':[-24,-24,8.7],'look_at_enu_m':[-20,-20,7.3]}}

class RockClusterTests(unittest.TestCase):
    def test_deterministic_preserves_sources_and_primary_transforms(self):
        s=scene();base=layer();saved=copy.deepcopy((s,base));a=add_clusters(s,base,mask(),VARIANTS);b=add_clusters(s,base,mask(),VARIANTS)
        self.assertEqual(a,b);self.assertEqual((s,base),saved);self.assertGreater(a['clusters']['added_instances'],20)
        self.assertEqual(a['inspection'],base['inspection'])
        for old,new in zip(base['instances'],a['instances']):
            self.assertEqual({k:v for k,v in old.items() if k!='footprint_radius_m'},{k:v for k,v in new.items() if k not in ('variant','footprint_radius_m')})
            self.assertGreaterEqual(new['footprint_radius_m'],old['footprint_radius_m'])
        self.assertEqual({i['variant'] for i in a['instances']},{0,1,2})
        self.assertEqual(len({i['id'] for i in a['instances']}),len(a['instances']))

    def test_budget_is_deterministic_and_geographically_distributed(self):
        a=add_clusters(scene(),layer(),mask(),VARIANTS,maximum_instances=12)
        self.assertEqual(len(a['instances']),12);self.assertTrue(a['clusters']['budget_reached'])
        self.assertEqual({i['parent_id'] for i in a['instances'][2:]},{'0','1'})
        with self.assertRaises(ValueError):add_clusters(scene(),layer(),mask(),VARIANTS,maximum_instances=1)

    def test_no_pairwise_projected_box_overlap(self):
        items=add_clusters(scene(),layer(),mask(),VARIANTS)['instances']
        polygons=[]
        for item in items:
            x,y,_=VARIANTS[item['variant']]['dimensions_m'];x*=item['scale'];y*=item['scale']
            rectangle=shapely.box(-x/2,-y/2,x/2,y/2)
            rectangle=affinity.rotate(rectangle,-item['yaw_deg'],origin=(0,0))
            polygons.append(affinity.translate(rectangle,*item['position_enu_m'][:2]))
        for j,a in enumerate(items):
            for k in range(j+1,len(items)):self.assertGreaterEqual(polygons[j].distance(polygons[k]),.025-1e-9)

    def test_tilted_bounds_include_height_projection(self):
        item={'normal_enu':[.6,0,.8],'position_enu_m':[2,3,4],'scale':2,'yaw_deg':0}
        # Rotation about Y: x'=.8*x+.6*z, y'=y; all eight box corners.
        np.testing.assert_allclose(projected_footprint(item,[1,2,3]).bounds,[1.2,1.,6.4,5.],atol=1e-12)

    def test_supported_flat_terrain_embedding(self):
        items=add_clusters(scene(),layer(),mask(),VARIANTS)['instances'][2:]
        for item in items:
            dims=VARIANTS[item['variant']]['dimensions_m']
            self.assertAlmostEqual(item['position_enu_m'][2],7-.25*dims[2]*item['scale'])
            np.testing.assert_allclose(item['normal_enu'],[0,0,1],atol=1e-12)
            self.assertGreaterEqual(item['footprint_radius_m'],max(dims)*.5*item['scale'])

    def test_unsupported_or_snow_areas_get_no_new_stones(self):
        for m in (np.zeros((200,200,4),np.uint8),np.full((200,200,4),255,np.uint8)):
            result=add_clusters(scene(),layer(),m,VARIANTS)
            self.assertEqual(result['clusters']['added_instances'],0)

    def test_exclusion_geometry_applies_to_entire_child_footprint(self):
        s=scene();s['roads']=[{'points':[[-100,-22,7],[100,-22,7]],'width_m':1}]
        water={'exterior':[[19,-18],[90,-18],[90,90],[19,90],[19,-18]],'holes':[]}
        s['inland_water']={'bodies':[{'regions':[water]}]}
        result=add_clusters(s,layer(),mask(),VARIANTS);self.assertGreater(result['clusters']['added_instances'],0)
        for i in result['instances'][2:]:
            e,n,_=i['position_enu_m'];r=i['footprint_radius_m']
            self.assertGreater(abs(n+22),r+.5)
            self.assertFalse(shapely.Polygon(water['exterior']).intersects(shapely.Point(e,n).buffer(r)))

    def test_slope_normal_and_embedding_follow_terrain(self):
        s=scene();s['terrain']['heights_m']=np.tile(np.linspace(-20,20,201),201).tolist();base=layer()
        normal=np.array([-.2,0,1]);normal/=np.linalg.norm(normal)
        for p in base['instances']:
            p['normal_enu']=normal.tolist();p['position_enu_m'][2]=p['position_enu_m'][0]*.2-.25
        result=add_clusters(s,base,mask(),VARIANTS);self.assertGreater(result['clusters']['added_instances'],0)
        for i in result['instances'][2:]:
            np.testing.assert_allclose(i['normal_enu'],normal,atol=1e-12)
            p=np.array(i['position_enu_m']);height=VARIANTS[i['variant']]['dimensions_m'][2]*i['scale']
            anchor=p+normal*.25*height
            self.assertAlmostEqual(anchor[2],anchor[0]*.2)

if __name__=='__main__':unittest.main()
