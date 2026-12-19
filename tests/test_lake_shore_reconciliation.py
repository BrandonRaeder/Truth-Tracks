import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import shapely
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from reconcile_lake_shore import reconcile,regions,domain


def fixture():
    x,y=np.meshgrid(np.linspace(-50,50,101),np.linspace(50,-50,101))
    # 1m of level DEM fill outside a 30m-radius mapped lake, then a rising bank.
    z=7+np.maximum(np.hypot(x,y)-31,0)
    water=shapely.Point(0,0).buffer(30,quad_segs=32)
    body={'id':'test_lake','regions':regions(water),'area_m2':water.area,'estimated_level_local_m':7.,'water_level_local_m':7.04}
    return {'terrain':{'width':101,'height':101,'west_m':-50,'east_m':50,'north_m':50,'south_m':-50,'heights_m':z.ravel().tolist()},
            'inland_water':{'bodies':[body],'source_dem_sha256':hashlib.sha256(z.astype('<f8').tobytes()).hexdigest(),
                            'terrain_node_holes':{'width':101,'height':101,'runs':[]}}}


class ReconciliationTests(unittest.TestCase):
    def test_connected_fill_bounded_and_source_preserved(self):
        s=fixture();terrain=copy.deepcopy(s['terrain']);b=s['inland_water']['bodies'][0];mapped=copy.deepcopy(b['regions']);before=domain(b)
        reconcile(s);b=s['inland_water']['bodies'][0];after=domain(b)
        self.assertEqual(s['terrain'],terrain);self.assertEqual(b['mapped_regions'],mapped)
        self.assertEqual(b['estimated_level_local_m'],7);self.assertEqual(b['water_level_local_m'],7.04)
        self.assertGreater(after.area,before.area+10);self.assertLess(after.area,before.area*1.1)
        self.assertLess(after.difference(before.buffer(4)).area,1e-8);self.assertLess(before.difference(after).area,1e-8)
        v=np.asarray(b['vertices']);f=np.asarray(b['triangles']).reshape(-1,3)
        rendered=shapely.union_all(shapely.polygons(v[f,:2]));self.assertLess(rendered.symmetric_difference(after).area,.001)
        self.assertTrue(np.all(v[:,2]==7.04));self.assertGreater(sum(n for _,n in s['inland_water']['terrain_node_holes']['runs']),100)

    def test_manmade_surfaces_and_islands_protected(self):
        s=fixture();b=s['inland_water']['bodies'][0];water=domain(b).difference(shapely.Point(0,0).buffer(4))
        b.update(regions=regions(water),area_m2=water.area)
        building=shapely.box(29.5,-2,33,2);s['buildings']=[{'footprint':list(building.exterior.coords)}]
        reconcile(s);result=domain(s['inland_water']['bodies'][0]);added=result.difference(water)
        self.assertLess(added.intersection(building.buffer(.5)).area,1e-8)
        self.assertFalse(result.covers(shapely.Point(0,0)))

    def test_flat_terrestrial_area_is_not_unbounded_flood(self):
        s=fixture();z=np.full((101,101),7.);s['terrain']['heights_m']=z.ravel().tolist();s['inland_water']['source_dem_sha256']=hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()
        before=domain(s['inland_water']['bodies'][0]);reconcile(s);b=s['inland_water']['bodies'][0]
        self.assertTrue(b['shore_reconciliation']['rejected_excessive_area']);self.assertLess(domain(b).symmetric_difference(before).area,1e-8)

    def test_stale_dem_and_repeat_rejected(self):
        s=fixture();s['terrain']['heights_m'][0]+=1
        with self.assertRaisesRegex(ValueError,'DEM changed'):reconcile(s)
        s=fixture();reconcile(s)
        with self.assertRaisesRegex(ValueError,'Already reconciled'):reconcile(s)

    def test_deterministic_and_stale_wetness_removed(self):
        a=fixture();b=copy.deepcopy(a);a['lake_wetness']={'stale':True};reconcile(a);reconcile(b)
        self.assertEqual(a,b);self.assertNotIn('lake_wetness',a)

    def test_disconnected_flat_patch_not_water(self):
        s=fixture();z=np.asarray(s['terrain']['heights_m']).reshape(101,101).copy();z[49:52,83:85]=7
        s['terrain']['heights_m']=z.ravel().tolist();s['inland_water']['source_dem_sha256']=hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()
        reconcile(s);self.assertFalse(domain(s['inland_water']['bodies'][0]).covers(shapely.Point(33.5,0)))

    def test_other_lake_level_and_separation_preserved(self):
        s=fixture();other=shapely.box(32,-1,34,1)
        s['inland_water']['bodies'].append({'id':'upper_lake','regions':regions(other),'area_m2':other.area,'estimated_level_local_m':10.,'water_level_local_m':10.04})
        reconcile(s);a,b=s['inland_water']['bodies'];self.assertEqual(b['water_level_local_m'],10.04)
        self.assertLess(domain(a).intersection(domain(b)).area,1e-8);self.assertGreater(domain(a).distance(domain(b)),.24)


if __name__=='__main__':unittest.main()
