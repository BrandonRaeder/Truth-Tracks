import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import grass_forms
from prepare_scene import local_point

class GrassFormsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        (self.root/'data/rasters').mkdir(parents=True)
        extent=dict(west_m=-20,east_m=20,south_m=-20,north_m=20)
        mask=np.zeros((20,20,4),dtype=np.uint8);mask[:,:,0]=255;mask[:,:,3]=255
        self.scene={'origin':{'latitude':48,'longitude':8},'source':{'raw_sha256':'a'*64},'landcover':[],
            'landcover_raster':{**extent,'file':'data/rasters/cover.png','source':{}},
            'ground_materials':{'extent_m':extent,'mask_file':'data/rasters/mask.png'}}
        self.scene['ground_materials']['mask_sha256']=self.save('mask',mask)
        self.cover(np.full((20,20),30,dtype=np.uint8))
    def save(self,name,pixels):
        path=self.root/f'data/rasters/{name}.png';Image.fromarray(pixels).save(path);return hashlib.sha256(path.read_bytes()).hexdigest()
    def cover(self,pixels):self.scene['landcover_raster']['source']['sha256']=self.save('cover',pixels)
    def render(self):
        spec=grass_forms.prepare(self.scene,self.root)
        return np.asarray(Image.open(self.root/spec['file'])),spec
    def test_landcover_does_not_turn_crops_or_forest_into_lawn(self):
        self.cover(np.tile(np.repeat([30,50,40,10],5),(20,1)).astype(np.uint8))
        field,_=self.render()
        np.testing.assert_array_equal(field[0,:,0],np.repeat([3,1,0,0],5))
    def test_wetland_form_is_distinct_from_meadow_and_woody_cover(self):
        self.cover(np.tile(np.repeat([90,30,95,10],5),(20,1)).astype(np.uint8))
        field,spec=self.render();np.testing.assert_array_equal(field[0,:,0],np.repeat([4,3,0,0],5))
        self.assertEqual(spec['schema_version'],2)
        self.cover(np.zeros((20,20),dtype=np.uint8))
        self.scene['landcover']=[{'tags':{'natural':'wetland','wetland':'marsh'},'footprint':[[-20,-20],[0,-20],[0,20],[-20,20]]}]
        field,_=self.render();np.testing.assert_array_equal(field[0,:,0],np.repeat([4,0],10))

    def test_natural_rock_removes_form_support(self):
        mask=np.zeros((20,20,4),dtype=np.uint8);mask[:,:,0]=255
        digest=self.save('natural',mask);self.scene['ground_materials']['natural_surfaces']={'mask_file':'data/rasters/natural.png','sha256':digest}
        field,spec=self.render();self.assertFalse(field[:,:,0].any());self.assertEqual(spec['source_natural_mask_sha256'],digest)
    def test_managed_grass_overrides_cold_prior_but_park_does_not(self):
        self.scene['ecology']={'sha256':'b'*64}
        polygon=[[-20,-20,0],[0,-20,0],[0,20,0],[-20,20,0]]
        self.scene['landcover']=[{'footprint':polygon,'tags':{'landuse':'grass'}}]
        class Cold:
            def __init__(self,ref):pass
            def at(self,lon,lat):return 29,'native_cell'
        with patch.object(grass_forms,'ClimateSampler',Cold):
            field,_=self.render();np.testing.assert_array_equal(field[0,:,0],np.repeat([1,2],10))
            self.scene['landcover'][0]['tags']={'leisure':'park'}
            field,_=self.render();self.assertTrue(np.all(field[:,:,0]==2))
    def test_coordinate_inverse_matches_scene_frame(self):
        self.scene['ecology']={'sha256':'b'*64};coords=[]
        class Sample:
            def __init__(self,ref):pass
            def at(self,lon,lat):coords.append(local_point(lat,lon,48,8,digits=None));return 15,'native_cell'
        with patch.object(grass_forms,'ClimateSampler',Sample):self.render()
        np.testing.assert_allclose(coords[0],[-19,19,0],atol=1e-8);np.testing.assert_allclose(coords[-1],[19,-19,0],atol=1e-8)
    def test_hash_failure_is_rejected(self):
        self.scene['ground_materials']['mask_sha256']='0'*64
        with self.assertRaises(AssertionError):self.render()
    def test_repeat_is_deterministic_and_preserves_other_scene_fields(self):
        before=json.loads(json.dumps(self.scene));a,x=self.render();b,y=self.render()
        self.assertEqual(x,y);np.testing.assert_array_equal(a,b)
        self.scene['ground_materials'].pop('grass_forms');self.assertEqual(self.scene,before)

if __name__=='__main__':unittest.main()
