import copy,sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from open_conifer import Neighborhood,form,supports
from generate_vegetation import generate

class OpenConiferTests(unittest.TestCase):
    def test_conflicting_leaf_type_height_wetland_and_missing_evidence(self):
        tree=dict(kind='conifer',forest_type_code=1,height_m=15.)
        evidence=dict(tree_fraction=.5,valid_fraction=1.,full_neighborhood=True)
        self.assertTrue(supports({**tree,**form(tree,evidence)}))
        for change in [dict(forest_type_code=3),dict(kind='broadleaf'),dict(height_m=40),dict(visual_form='warm_needleleaf_wetland')]:self.assertIsNone(form({**tree,**change},evidence))
        for change in [dict(tree_fraction=.9),dict(valid_fraction=.6),dict(full_neighborhood=False)]:self.assertIsNone(form(tree,{**evidence,**change}))
        self.assertIsNone(form(tree,None))

    def test_crop_consistency_and_incomplete_nodata_neighborhood(self):
        values=np.full((40,40),30,np.uint8);values[:,20:]=10
        raster=dict(west_m=-200,east_m=200,south_m=-200,north_m=200)
        full=Neighborhood(Image.fromarray(values),raster)
        cropped=Neighborhood(Image.fromarray(values[5:35,5:35]),dict(west_m=-150,east_m=150,south_m=-150,north_m=150))
        self.assertEqual(full.at(.5,.5),cropped.at(.5,.5));self.assertIsNone(full.at(.01,.01))
        values[17:24,17:24]=0;self.assertLess(Neighborhood(Image.fromarray(values),raster).at(.5,.5)['valid_fraction'],.95)

    def test_shape_inference_does_not_change_placement_or_rng(self):
        scene=dict(origin=dict(latitude=0,longitude=0),radius_m=80,buildings=[],roads=[],forest_type={'test':True},
                   landcover_raster=dict(west_m=-120,east_m=120,south_m=-120,north_m=120,source={}))
        values=np.full((24,24),30,np.uint8);values[:,12:]=10;classes=Image.fromarray(values)
        with patch('generate_vegetation.ForestTypeSampler',return_value=SimpleNamespace(at=lambda *a:1)):
            actual=generate(scene,classes)
            with patch('generate_vegetation.open_conifer_form',return_value=None):baseline=generate(scene,classes)
        fields=['id','position','kind','variant','height_m','yaw_deg','width_scale']
        self.assertEqual([[t[k] for k in fields] for t in actual['instances']],[[t[k] for k in fields] for t in baseline['instances']])
        self.assertGreater(actual['open_conifer_forms'],0)

    def test_nonfinite_evidence_and_unresolved_leaf_type_cannot_force_form(self):
        tree=dict(kind='conifer',forest_type_code=255,height_m=15.)
        evidence=dict(tree_fraction=.5,valid_fraction=1.,full_neighborhood=True)
        self.assertIsNone(form(tree,evidence))
        for field in ['tree_fraction','valid_fraction']:
            self.assertIsNone(form({**tree,'forest_type_code':1},{**evidence,field:float('nan')}))

    def test_coarse_legacy_crop_retains_ordinary_vegetation(self):
        scene=dict(origin=dict(latitude=0,longitude=0),radius_m=50,buildings=[],roads=[],forest_type={'test':True},
                   landcover_raster=dict(west_m=-100,east_m=100,south_m=-100,north_m=100,source={}))
        with patch('generate_vegetation.ForestTypeSampler',return_value=SimpleNamespace(at=lambda *a:1)):
            result=generate(scene,Image.new('L',(4,4),10))
        self.assertTrue(result['instances']);self.assertEqual(result['open_conifer_forms'],0)
