import copy
import math
from pathlib import Path
import sys
import unittest
from shapely.geometry import Polygon,box
from shapely.affinity import rotate,translate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_building_details import detail as roof_detail
from generate_facades import detail as facade_detail
from generate_facade_interiors import enrich

class InteriorTests(unittest.TestCase):
    def scene(self,ring,glass=False):
        b=roof_detail({'id':'test','footprint':[[x,y,0] for x,y in ring],'roof_triangles':[0,1,2],'height_m':9.,'height_source':'osm','tags':{'building':'commercial','building:levels':'3','building:material':'glass' if glass else 'brick'}})
        b['facade_detail']=facade_detail(b,None)
        return {'buildings':[b],'roads':[]}

    def check_rooms(self,s):
        count=0
        for b in s['buildings']:
            ring=b['roof_detail']['wall_ring'];polygon=Polygon([p[:2] for p in b['footprint']]);rooms=[]
            for index,edge in enumerate(b['facade_detail']['edges']):
                a=ring[index];end=ring[(index+1)%len(ring)];angle=math.atan2(end[1]-a[1],end[0]-a[0])
                for o in edge['openings']:
                    if 'room' not in o:continue
                    r=o['room'];count+=1;poly=translate(rotate(box(r['x0'],.18,r['x1'],.18+r['depth_m']),angle,origin=(0,0),use_radians=True),a[0],a[1])
                    self.assertTrue(polygon.covers(poly));self.assertLessEqual(r['x0'],o['x0']);self.assertGreaterEqual(r['x1'],o['x1'])
                    self.assertLessEqual(r['z0'],o['z0']);self.assertGreaterEqual(r['z1'],o['z1']);self.assertLessEqual(r['z1'],min(edge['top_a_m'],edge['top_b_m']))
                    if not r.get('owner',True):continue
                    for other,z0,z1 in rooms:
                        if min(r['z1'],z1)>max(r['z0'],z0):self.assertLess(poly.intersection(other).area,1e-7)
                    rooms.append((poly,r['z0'],r['z1']))
        return count

    def test_concave_and_narrow_buildings_keep_rooms_inside(self):
        for ring in [[(0,0),(12,0),(12,9),(0,9)],[(0,0),(15,0),(15,3),(3,3),(3,15),(0,15)],[(0,0),(12,0),(12,1),(0,1)]]:
            self.assertGreater(self.check_rooms(enrich(self.scene(ring))),0)

    def test_curtain_layout_has_contained_rooms_and_no_overlapping_holes(self):
        s=enrich(self.scene([(0,0),(36.251531369722855,0),(36.251531369722855,12),(0,12)],True));self.check_rooms(s)
        f=s['buildings'][0]['facade_detail'];self.assertEqual(f['system'],'curtain_wall')
        for e in f['edges']:
            holes=[box(o['x0'],o['z0'],o['x1'],o['z1']) for o in e['openings']]
            for i,h in enumerate(holes):self.assertTrue(all(h.intersection(other).area<1e-8 for other in holes[i+1:]))

    def test_preserves_mapped_building_envelope_and_punched_layout(self):
        original=self.scene([(0,0),(12,0),(12,9),(0,9)]);s=enrich(copy.deepcopy(original));b=s['buildings'][0]
        for key,value in original['buildings'][0].items():
            if key!='facade_detail':self.assertEqual(b[key],value)
        for old,new in zip(original['buildings'][0]['facade_detail']['edges'],b['facade_detail']['edges']):
            self.assertEqual(old['openings'],[{k:v for k,v in o.items() if k!='room'} for o in new['openings']])

    def test_deterministic_and_idempotent(self):
        s=self.scene([(0,0),(12,0),(12,9),(0,9)],True);a=enrich(copy.deepcopy(s));self.assertEqual(a,enrich(copy.deepcopy(s)));self.assertEqual(a,enrich(copy.deepcopy(a)))

if __name__=='__main__':unittest.main()
