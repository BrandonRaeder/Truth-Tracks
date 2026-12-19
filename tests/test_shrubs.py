import copy
import sys
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_shrubs import generate

class ShrubTests(unittest.TestCase):
    def setUp(self):
        extent=dict(west_m=-20,east_m=20,south_m=-20,north_m=20)
        self.scene={'origin':{'latitude':47.,'longitude':-122.},'radius_m':12,'buildings':[],'roads':[],
            'terrain':dict(**extent,width=3,height=3,heights_m=[0.]*9),
            'landcover_raster':dict(**extent,source={'sha256':'test'}),'source':{'raw_sha256':'test'},
            'ground_materials':{'extent_m':extent}}
        self.cover=Image.fromarray(np.full((20,20),20,dtype='uint8'))
        self.assets=[{'height_m':1.,'footprint_radius_m':.6} for _ in range(8)]

    def test_determinism_and_no_tree_mutation(self):
        before=copy.deepcopy(self.scene)
        a=generate(self.scene,self.cover,self.assets);b=generate(self.scene,self.cover,self.assets)
        self.assertEqual(a,b);self.assertEqual(before,self.scene)
        self.assertGreater(len(a['instances']),10)
        self.assertEqual(len(a['instances']),len({i['id'] for i in a['instances']}))

    def test_no_shrubs_on_other_landcover(self):
        for value in (10,30,40,50,60,70,80,100):
            self.assertEqual(generate(self.scene,Image.fromarray(np.full((20,20),value,dtype='uint8')),self.assets)['instances'],[])

    def test_explicit_scrub_can_supplement_cover(self):
        self.scene['landcover']=[{'tags':{'natural':'scrub'},'footprint':[[-10,-10,0],[10,-10,0],[10,10,0],[-10,10,0]]}]
        values=generate(self.scene,Image.fromarray(np.zeros((20,20),dtype='uint8')),self.assets)['instances']
        self.assertGreater(len(values),0);self.assertTrue(all(v['evidence']=='osm_scrub' for v in values))

    def test_building_footprints_exclude_shrubs(self):
        self.scene['buildings']=[{'footprint':[[-20,-20,0],[20,-20,0],[20,20,0],[-20,20,0]]}]
        self.assertEqual(generate(self.scene,self.cover,self.assets)['instances'],[])

    def test_rock_and_snow_exclude_shrubs(self):
        for channel in (0,1):
            natural=np.zeros((20,20,4),dtype='uint8');natural[:,:,channel]=255
            self.assertEqual(generate(self.scene,self.cover,self.assets,natural=natural)['instances'],[])

    def test_height_tracks_asset_scale_and_wind_clearance(self):
        for item in generate(self.scene,self.cover,self.assets)['instances']:
            asset=self.assets[item['variant']]
            self.assertAlmostEqual(item['height_m'],asset['height_m']*item['scale'])
            self.assertAlmostEqual(item['footprint_radius_m'],asset['footprint_radius_m']*item['scale']+.05)

if __name__=='__main__':unittest.main()
