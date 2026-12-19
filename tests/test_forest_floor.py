import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import forest_floor
from prepare_scene import local_point


class ForestFloorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        (self.root/'data/rasters').mkdir(parents=True)
        extent=dict(west_m=-20,east_m=20,south_m=-20,north_m=20)
        base=np.zeros((20,20,4),np.uint8);base[:,:,1]=255;base[:,:,3]=255
        self.scene={'origin':{'latitude':48,'longitude':8},'source':{'raw_sha256':'a'*64},'landcover':[],
            'landcover_raster':{**extent,'file':'data/rasters/cover.png','source':{}},
            'ground_materials':{'extent_m':extent,'mask_file':'data/rasters/base.png','mask_sha256':self.save('base',base)}}
        self.cover(np.full((20,20),10,np.uint8))
    def save(self,name,pixels):
        path=self.root/f'data/rasters/{name}.png';Image.fromarray(pixels).save(path);return hashlib.sha256(path.read_bytes()).hexdigest()
    def cover(self,pixels):self.scene['landcover_raster']['source']['sha256']=self.save('cover',pixels)
    def render(self):
        spec=forest_floor.prepare(self.scene,self.root)
        return np.asarray(Image.open(self.root/spec['file'])),spec
    def polygon(self,tags):
        return {'tags':tags,'footprint':[[-20,-20,0],[20,-20,0],[20,20,0],[-20,20,0]]}
    def test_nonwoodland_classes_and_generic_parks_do_not_create_floor(self):
        self.cover(np.tile(np.repeat([20,30,40,50,60],4),(20,1)).astype(np.uint8))
        for tags in ({'natural':'scrub'},{'landuse':'orchard'},{'leisure':'park'}):
            self.scene['landcover']=[self.polygon(tags)]
            field,_=self.render();self.assertFalse(field[:,:,0].any())
    def test_explicit_woodland_and_leaf_type_override(self):
        self.cover(np.zeros((20,20),np.uint8))
        for tag,value in [('broadleaved',0),('needleleaved',255),('mixed',128)]:
            self.scene['landcover']=[self.polygon({'natural':'wood','leaf_type':tag})]
            field,_=self.render();self.assertTrue(np.all(field[:,:,0]==255));self.assertTrue(np.all(field[:,:,1]==value));self.assertTrue(np.all(field[:,:,2]==3))
    def test_conflicting_tags_are_order_independent_mixed_prior(self):
        self.scene['landcover']=[self.polygon({'landuse':'forest','leaf_type':v}) for v in ('needleleaved','broadleaved')]
        a,_=self.render();self.scene['landcover'].reverse();b,_=self.render()
        np.testing.assert_array_equal(a,b);self.assertTrue(np.all(a[:,:,1]==128))
    def test_climate_mixture_and_coordinate_frame(self):
        self.scene['ecology']={'sha256':'b'*64};coords=[]
        class Climate:
            def __init__(self,ref):pass
            def at(self,lon,lat):coords.append(local_point(lat,lon,48,8,digits=None));return (27 if lon<8 else 1),'native_cell'
        with patch.object(forest_floor,'ClimateSampler',Climate):field,spec=self.render()
        np.testing.assert_allclose(coords[0],[-19,19,0],atol=1e-8);np.testing.assert_allclose(coords[-1],[19,-19,0],atol=1e-8)
        np.testing.assert_array_equal(field[0,:,1],np.repeat([204,0],10));self.assertEqual(spec['source_climate_sha256'],'b'*64)
    def test_unknown_fallback_and_no_scene_mutation(self):
        before=copy.deepcopy(self.scene);a,spec=self.render();b,again=self.render()
        self.assertEqual(spec,again);np.testing.assert_array_equal(a,b);self.assertTrue(np.all(a[:,:,1]==102));self.assertFalse(a[:,:,2].any())
        self.scene['ground_materials'].pop('forest_floor');self.assertEqual(self.scene,before)
    def test_mapped_woodland_overrides_coarse_polar_no_tree_prior(self):
        self.scene['ecology']={'sha256':'b'*64}
        class Polar:
            def __init__(self,ref):pass
            def at(self,lon,lat):return 29,'native_cell'
        with patch.object(forest_floor,'ClimateSampler',Polar):
            field,spec=self.render();self.assertTrue(np.all(field[:,:,1]==204));self.assertEqual(spec['coarse_polar_woodland_override']['pixels'],400)
            self.scene['landcover']=[self.polygon({'natural':'wood','leaf_type':'broadleaved'})]
            field,_=self.render();self.assertFalse(field[:,:,1].any())
    def test_outside_cover_does_not_clamp_woodland_across_scene(self):
        self.scene['landcover_raster'].update(west_m=100,east_m=140)
        field,_=self.render();self.assertFalse(field[:,:,0].any())
    def test_source_hash_and_natural_grid_failures(self):
        self.scene['ground_materials']['mask_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'hash mismatch'):self.render()
        self.scene['ground_materials']['mask_sha256']=hashlib.sha256((self.root/'data/rasters/base.png').read_bytes()).hexdigest()
        self.scene['ground_materials']['natural_surfaces']={'mask_file':'data/rasters/natural.png','sha256':self.save('natural',np.zeros((10,10,4),np.uint8))}
        with self.assertRaisesRegex(ValueError,'grids must match'):self.render()
    def test_large_scene_is_bounded(self):
        self.scene['ground_materials']['extent_m'].update(west_m=-10000,east_m=10000,south_m=-5000,north_m=5000)
        field,spec=self.render();self.assertEqual(field.shape,(512,512,4));self.assertLess((self.root/spec['file']).stat().st_size,2*1024**2)

    def test_leaf_data_and_explicit_tags_take_precedence(self):
        self.scene['forest_type']={'sha256':'f'*64}
        class Leaves:
            def __init__(self,ref):pass
            def at(self,lon,lat):return 1 if lon<8 else 2
        with patch.object(forest_floor,'ForestTypeSampler',Leaves):
            field,spec=self.render();np.testing.assert_array_equal(field[0,:,1],np.repeat([255,0],10))
            self.assertTrue(np.all(field[:,:,2]==4));self.assertEqual(spec['source_forest_type_sha256'],'f'*64)
            self.scene['landcover']=[self.polygon({'natural':'wood','leaf_type':'broadleaved'})]
            field,_=self.render();self.assertFalse(field[:,:,1].any());self.assertTrue(np.all(field[:,:,2]==3))

    def test_habitat_responds_to_climate_and_canopy_not_woodland_alone(self):
        self.scene['ecology']={'sha256':'b'*64};self.scene['canopy_evidence']={'tiles':[{'sha256':'c'*64}]}
        class Climate:
            def __init__(self,ref):pass
            def at(self,lon,lat):return 15,'native_cell'
        class Canopy:
            def __init__(self,ref):pass
            def at(self,lon,lat):return 25 if lon<8 else 0
        with patch.object(forest_floor,'ClimateSampler',Climate),patch.object(forest_floor,'CanopySampler',Canopy):
            field,spec=self.render();self.assertGreater(field[:,:10,3].min(),field[:,10:,3].max())
            self.assertEqual(spec['source_canopy_tiles'],['c'*64]);self.assertEqual(spec['schema_version'],2)
        self.scene.pop('ecology');self.scene.pop('canopy_evidence');field,_=self.render();self.assertFalse(field[:,:,3].any())

    def test_geographic_patch_is_continuous_and_bounded(self):
        lat=np.linspace(-60,60,100);lon=np.linspace(-170,170,100)
        a=forest_floor.geographic_patch(lon,lat);b=forest_floor.geographic_patch(lon+1e-10,lat)
        self.assertTrue(((a>=0)&(a<=1)).all());np.testing.assert_allclose(a,b,atol=1e-5)
        self.assertGreater(forest_floor.humid_prior(15),forest_floor.humid_prior(9));self.assertEqual(forest_floor.humid_prior(0),0)


if __name__=='__main__':unittest.main()
