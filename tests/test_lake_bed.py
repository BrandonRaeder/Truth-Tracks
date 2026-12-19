import copy
import hashlib
from pathlib import Path
import sys
import unittest
import numpy as np
import shapely
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_lake_bed import prepare
from grade_roads import render_terrain
from test_lake_visibility import fixture


class LakeBedTests(unittest.TestCase):
    def source(self):
        s=fixture();s['inland_water']['bodies'][0]['id']='lake';return s

    def test_original_sources_and_levels_preserved(self):
        s=self.source();before=copy.deepcopy(s);prepare(s)
        self.assertEqual(s['terrain'],before['terrain']);self.assertEqual(s['inland_water']['bodies'],before['inland_water']['bodies'])
        self.assertEqual(s['inland_water']['terrain_node_holes']['runs'],[]);self.assertEqual(s['inland_bathymetry']['status'],'synthetic_unmeasured')
        self.assertGreater(len(s['inland_bathymetry']['vertex_overrides']),100)
        delta=np.asarray(s['terrain']['heights_m'])-np.asarray(render_terrain(s)['heights_m'])
        self.assertGreater(delta.max(),1);self.assertLessEqual(delta.max(),6.0000001);self.assertGreaterEqual(delta.min(),0)

    def test_land_island_and_known_bed_untouched(self):
        s=self.source();s['terrain']['heights_m'][25*101+40]=3
        s['inland_water']['source_dem_sha256']=hashlib.sha256(np.asarray(s['terrain']['heights_m'],dtype='<f8').tobytes()).hexdigest()
        prepare(s);changes=dict(s['inland_bathymetry']['vertex_overrides'])
        for index in (0,43*101+50,25*101+40):self.assertNotIn(index,changes)
        body=s['inland_water']['bodies'][0];water=shapely.union_all([shapely.Polygon(r['exterior'],r['holes']) for r in body['regions']])
        ids=np.asarray(list(changes));self.assertTrue(shapely.contains_xy(water,-50+ids%101,43-ids//101).all())

    def test_building_protection_and_determinism(self):
        s=self.source();p=shapely.box(-12,-12,-8,-8);s['buildings']=[{'footprint':list(p.exterior.coords)}];other=copy.deepcopy(s)
        prepare(s);prepare(other);self.assertEqual(s,other)
        ids=np.asarray([i for i,z in s['inland_bathymetry']['vertex_overrides']]);self.assertFalse(shapely.intersects(shapely.points(-50+ids%101,43-ids//101),p).any())

    def test_stale_wetness_removed_and_source_change_rejected(self):
        s=self.source();s['lake_wetness']={'stale':True};prepare(s);self.assertNotIn('lake_wetness',s)
        s=self.source();s['terrain']['heights_m'][0]+=1
        with self.assertRaisesRegex(ValueError,'DEM changed'):prepare(s)


if __name__=='__main__':unittest.main()
