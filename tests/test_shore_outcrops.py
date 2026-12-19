import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import shapely
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_shore_outcrops import generate
from audit_outcrops import pose
from generate_outcrops import support_geometry
from test_outcrops import cap
from test_rocks import scene,mask

def lake_scene():
    s=scene();s['inland_water']={'bodies':[{'regions':[{'exterior':[[-30,-30],[30,-30],[30,30],[-30,30]],'holes':[]}]}]}
    return s

class ShoreOutcropTests(unittest.TestCase):
    def test_deterministic_budget_prefix_and_source_unchanged(self):
        s=lake_scene();saved=copy.deepcopy(s);c={'dimensions_m':[4,4,1]}
        a=generate(s,mask(),c,cap(),maximum=12);b=generate(s,mask(),c,cap(),maximum=12)
        self.assertEqual(a,b);self.assertEqual(s,saved);self.assertEqual(len(a['instances']),12)
        self.assertEqual(generate(s,mask(),c,cap(),maximum=5)['instances'],a['instances'][:5])
        for i in a['instances']:self.assertGreaterEqual(min(i['boundary_clearance_m']),.03-1e-10)

    def test_water_roads_buildings_and_other_outcrops_excluded(self):
        s=lake_scene();s['roads']=[{'points':[[-100,35,7],[100,35,7]],'width_m':6}]
        s['buildings']=[{'footprint':[[-40,-40,7],[0,-40,7],[0,-30,7],[-40,-30,7]]}]
        catalog={'dimensions_m':[4,4,1]}
        occupied=generate(s,mask(),catalog,cap(),maximum=1)['instances'][0]
        s['outcrops']={'instances':[occupied]}
        a=generate(s,mask(),catalog,cap(),maximum=64);self.assertGreater(len(a['instances']),10)
        v,*_=support_geometry(cap());polygons=[]
        blocked=shapely.union_all([shapely.box(-30,-30,30,30),shapely.box(-100,32,100,38),shapely.box(-40,-40,0,-30),shapely.MultiPoint(pose(v,occupied)[:,:2]).convex_hull])
        for item in a['instances']:
            p=shapely.MultiPoint(pose(v,item)[:,:2]).convex_hull
            self.assertFalse(p.intersects(blocked));self.assertTrue(all(p.distance(q)>=.2-1e-8 for q in polygons));polygons.append(p)

    def test_no_lake_unsupported_snow_or_steep_ground(self):
        self.assertEqual(generate(scene(),mask(),{},cap())['instances'],[])
        for m in (np.zeros((200,200,4),np.uint8),np.full((200,200,4),255,np.uint8)):
            self.assertEqual(generate(lake_scene(),m,{},cap())['instances'],[])
        s=lake_scene();s['terrain']['heights_m']=np.tile(np.linspace(-200,200,201),201).tolist()
        self.assertEqual(generate(s,mask(),{},cap())['instances'],[])

    def test_island_shores_supported_without_water_placement(self):
        s=lake_scene();s['inland_water']['bodies'][0]['regions'][0]={'exterior':[[-90,-90],[90,-90],[90,90],[-90,90]],'holes':[[[-20,-20],[20,-20],[20,20],[-20,20]]]}
        a=generate(s,mask(),{},cap(),maximum=128)
        self.assertTrue(any(abs(i['position_enu_m'][0])<20 and abs(i['position_enu_m'][1])<20 for i in a['instances']))
        for i in a['instances']:self.assertTrue(.5<=i['shore_distance_m']<=12)

    def test_invalid_budgets_and_spacing(self):
        for kw in ({'maximum':0},{'maximum':513},{'spacing':float('nan')},{'spacing':1}):
            with self.assertRaises(ValueError):generate(scene(),mask(),{},cap(),**kw)

if __name__=='__main__':unittest.main()
