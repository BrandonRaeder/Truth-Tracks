import copy
import hashlib
import math
from pathlib import Path
import sys
import unittest
import numpy as np
import shapely
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_lake_visibility import prepare,guard_distance
from prepare_inland_water import runs
from audit_lake_visibility import evaluate


def fixture():
    w,h=101,87;x,y=np.meshgrid(np.linspace(-50,50,w),np.linspace(43,-43,h));z=np.full((h,w),7.)
    water=shapely.Polygon([(-30.3,-25.2),(31.7,-21.3),(24.1,28.7),(-29.2,22.5)]).difference(shapely.Point(0,0).buffer(3))
    body={'estimated_level_local_m':7.,'water_level_local_m':7.04,'regions':[{'exterior':list(p.exterior.coords),'holes':[list(r.coords) for r in p.interiors]} for p in shapely.get_parts(water)]}
    mask=shapely.contains_xy(water,x,y)
    return {'terrain':{'width':w,'height':h,'west_m':-50,'east_m':50,'south_m':-43,'north_m':43,'heights_m':z.ravel().tolist()},
            'inland_water':{'bodies':[body],'source_dem_sha256':hashlib.sha256(z.astype('<f8').tobytes()).hexdigest(),'terrain_node_holes':{'width':w,'height':h,'runs':runs(mask)}}}


class LakeVisibilityTests(unittest.TestCase):
    def test_oblique_boundary_gap_corrected_in_both_grids(self):
        s=fixture();before=copy.deepcopy(s)
        self.assertGreater(evaluate(s)['half_threshold_boundary_outside_water_m'],1)
        prepare(s)
        self.assertEqual(s['terrain'],before['terrain']);self.assertEqual(s['inland_water']['bodies'],before['inland_water']['bodies'])
        for native in (False,True):self.assertTrue(evaluate(s,native)['passed'])

    def test_island_guard_and_lower_bed_preserved(self):
        s=fixture();w=s['terrain']['width'];index=25*w+40;s['terrain']['heights_m'][index]=3
        s['inland_water']['source_dem_sha256']=hashlib.sha256(np.asarray(s['terrain']['heights_m'],dtype='<f8').tobytes()).hexdigest()
        prepare(s);mask=np.zeros(w*87,bool)
        for start,count in s['inland_water']['terrain_node_holes']['runs']:mask[start:start+count]=True
        self.assertFalse(mask[index]);self.assertFalse(mask[43*w+50]);self.assertGreater(mask.sum(),100)

    def test_idempotent_and_stale_dem_rejected(self):
        s=fixture();prepare(s);before=copy.deepcopy(s);prepare(s);self.assertEqual(s,before)
        s['terrain']['heights_m'][0]+=1
        with self.assertRaisesRegex(ValueError,'DEM changed'):prepare(s)

    def test_native_coarse_cap_included_in_guard(self):
        t={'width':8193,'height':8193,'west_m':0,'east_m':8192,'south_m':0,'north_m':8192}
        self.assertGreater(guard_distance(t),math.sqrt(2)*8192/2016)


if __name__=='__main__':unittest.main()
