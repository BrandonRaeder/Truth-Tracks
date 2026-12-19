import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from download_cache import DownloadCache
from global_rasters import asset_resolution,clear_pixels,conus,grid_dimensions,public_asset,read_asset,search,validate_bbox,download_global

class GlobalRasterTests(unittest.TestCase):
    def test_mask_exclusions_have_no_imagery_claim_or_cache_collision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);cache=DownloadCache(root/'cache')
            items=[{'id':'a','properties':{'datetime':'2025-06-01T00:00:00Z','eo:cloud_cover':0},'assets':{'visual':{'href':'a','gsd':10},'scl':{'href':'a','gsd':20}}}]
            def asset(spec,kind,bbox,width,height,bands,nearest=False):
                return np.full((1 if nearest else 3,10,10),4 if nearest else 100,dtype=float),{},'a'
            first=np.zeros((10,10),bool);first[:,0]=True;second=np.roll(first,1,axis=1)
            with patch('global_rasters.__file__',str(root/'tools/global_rasters.py')),patch('global_rasters.search',return_value=(items,[])) as search_mock,patch('global_rasters.grid_dimensions',return_value=(10,10,[10,10])),patch('global_rasters.read_asset',side_effect=asset):
                a,ma=download_global('imagery',[0,0,.001,.001],10,cache,2025,required_mask=first)
                b,mb=download_global('imagery',[0,0,.001,.001],10,cache,2025,required_mask=second)
                download_global('imagery',[0,0,.001,.001],10,cache,2025,required_mask=first)
            self.assertEqual(search_mock.call_count,2)
            self.assertNotEqual(ma['required_mask_sha256'],mb['required_mask_sha256'])
            rgb=np.asarray(Image.open(a));quality=np.asarray(Image.open(root/ma['quality_mask']['file']))
            self.assertTrue((rgb[first]==100).all());self.assertTrue((rgb[~first]==0).all())
            self.assertTrue((quality[first]==255).all());self.assertTrue((quality[~first]==0).all())
            self.assertEqual(ma['sources'][0]['contributed_pixels'],10);cache.close()

    def test_ambiguity_limit_applies_to_required_land(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);cache=DownloadCache(root/'cache')
            items=[{'id':'a','properties':{'datetime':'2025-06-01T00:00:00Z','eo:cloud_cover':0},'assets':{'visual':{'href':'a','gsd':10},'scl':{'href':'a','gsd':20}}}]
            required=np.zeros((10,10),bool);required[0,:4]=True
            def asset(spec,kind,bbox,width,height,bands,nearest=False):
                value=np.full((1 if nearest else 3,10,10),4 if nearest else 100,dtype=float)
                if nearest:value[0,0,3]=7
                return value,{},'a'
            with patch('global_rasters.__file__',str(root/'tools/global_rasters.py')),patch('global_rasters.search',return_value=(items,[])),patch('global_rasters.grid_dimensions',return_value=(10,10,[10,10])),patch('global_rasters.read_asset',side_effect=asset),patch('global_rasters.clear_pixels',side_effect=lambda a,s,allow_ambiguous=False:np.isin(a,[4,7] if allow_ambiguous else [4])):
                with self.assertRaisesRegex(ValueError,'20%'):download_global('imagery',[0,0,.001,.001],10,cache,2025,required_mask=required)
            cache.close()

    def test_older_clear_observation_fills_gap_without_replacing_primary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);cache=DownloadCache(root/'cache')
            def catalog(collection,bbox,cache,year):
                return ([{'id':str(year),'properties':{'datetime':f'{year}-06-01T00:00:00Z','eo:cloud_cover':0},'assets':{'visual':{'href':str(year),'gsd':10},'scl':{'href':str(year),'gsd':20}}}],[])
            def asset(spec,kind,bbox,width,height,bands,nearest=False):
                values=np.full((1 if nearest else 3,10,10),4 if nearest else (100 if spec['href']=='2025' else 200),dtype=float)
                if nearest and spec['href']=='2025':values[:,:,-1]=8
                return values,{},spec['href']
            with patch('global_rasters.__file__',str(root/'tools/global_rasters.py')),patch('global_rasters.search',side_effect=catalog) as search_mock,patch('global_rasters.grid_dimensions',return_value=(10,10,[10,10])),patch('global_rasters.read_asset',side_effect=asset),patch('global_rasters.clear_pixels',side_effect=lambda a,*args,**kwargs:a==4):
                path,metadata=download_global('imagery',[0,0,.001,.001],10,cache,2025)
            rgb=np.asarray(Image.open(path));self.assertTrue((rgb[:,:9]==100).all());self.assertTrue((rgb[:,9]==200).all())
            self.assertEqual(metadata['searched_acquisition_years'],[2025,2024]);self.assertEqual(search_mock.call_count,2)
            self.assertEqual([s['contributed_pixels'] for s in metadata['sources']],[90,10]);cache.close()

    def test_classification_follows_selected_rgb_including_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);cache=DownloadCache(root/'cache')
            items=[{'id':name,'properties':{'datetime':f'2025-0{index+1}-01T00:00:00Z','eo:cloud_cover':index},
                    'assets':{'visual':{'href':name,'gsd':10},'scl':{'href':name,'gsd':20}}} for index,name in enumerate(('a','b'))]
            def asset(spec,kind,bbox,width,height,bands,nearest=False):
                if nearest:
                    values=np.full((1,10,10),7 if spec['href']=='a' else 0,dtype=float)
                    if spec['href']=='a':values[:,:,:5]=11
                    else:values[:,:,5:9]=5
                else:values=np.full((3,10,10),100 if spec['href']=='a' else 200,dtype=float)
                return values,{},spec['href']
            def clear(values,spacing,allow_ambiguous=False):return np.isin(values,[4,5,6,11,7] if allow_ambiguous else [4,5,6,11])
            with patch('global_rasters.__file__',str(root/'tools/global_rasters.py')),patch('global_rasters.search',return_value=(items,[])),patch('global_rasters.grid_dimensions',return_value=(10,10,[10,10])),patch('global_rasters.read_asset',side_effect=asset),patch('global_rasters.clear_pixels',side_effect=clear):
                path,metadata=download_global('imagery',[0,0,.001,.001],10,cache,2025)
            rgb=np.asarray(Image.open(path));classes=np.asarray(Image.open(root/metadata['scene_classification']['file']))
            self.assertTrue((classes[:,:5]==11).all());self.assertTrue((rgb[:,:5]==100).all())
            self.assertTrue((classes[:,5:9]==5).all());self.assertTrue((rgb[:,5:9]==200).all())
            self.assertTrue((classes[:,9]==7).all());self.assertTrue((rgb[:,9]==100).all())
            self.assertEqual(metadata['scene_classification']['snow_ice_pixels'],50)
            self.assertEqual(metadata['quality_mask']['ambiguous_pixels'],10)
            cache.close()

    def test_unwrapped_bounded_geography(self):
        validate_bbox([36,-2,36.01,-1.99])
        for bbox in ([179,0,-179,1],[0,85,1,86],[0,0,float('nan'),1],[0,0,10,1]):
            with self.assertRaises(ValueError):validate_bbox(bbox)
        self.assertTrue(conus(39.7,-105));self.assertFalse(conus(-1.2,36.8))

    def test_no_artificial_resolution_gain_and_display_cap(self):
        w,h,spacing=grid_dimensions([36,-2,36.01,-1.99],4096,10)
        self.assertLess(w,120);self.assertLess(h,120)
        w,h,spacing=grid_dimensions([36,-2,36.4,-1.6],2048,10)
        self.assertEqual((w,h),(2048,2048));self.assertGreater(min(spacing),20)

    def test_snow_is_valid_not_a_cloud(self):
        self.assertTrue(clear_pixels(np.full((10,10),11),10).all())
        for value in (0,1,2,3,7,8,9,10):self.assertFalse(clear_pixels(np.full((10,10),value),10).any())

    def test_ambiguous_is_explicit_and_still_excludes_known_cloud(self):
        self.assertTrue(clear_pixels(np.full((10,10),7),10,True).all())
        self.assertTrue(clear_pixels(np.full((10,10),2),10,True).all())
        self.assertFalse(clear_pixels(np.full((10,10),9),10,True).any())
        values=np.full((11,11),4);values[5,5]=9
        mask=clear_pixels(values,10)
        self.assertFalse(mask[5,3]);self.assertTrue(mask[5,2])
        values[5,5]=7;mask=clear_pixels(values,10)
        self.assertFalse(mask[5,5]);self.assertTrue(mask[5,4])

    def test_metadata_generations_and_asset_hosts(self):
        self.assertEqual(asset_resolution({'gsd':10}),10)
        self.assertEqual(asset_resolution({'proj:transform':[20,0,100,0,-20,200]}),20)
        with self.assertRaises(ValueError):asset_resolution({'proj:transform':[20,1,100,0,-20,200]})
        self.assertEqual(public_asset('s3://copernicus-dem-30m/tile/test.tif','dem'),'https://copernicus-dem-30m.s3.amazonaws.com/tile/test.tif')
        for url in ('file:///tmp/test.tif','https://other.invalid/test.tif','https://copernicus-dem-30m.s3.amazonaws.com/../test.tif'):
            with self.assertRaises(ValueError):public_asset(url,'dem')

    def test_dem_zero_is_valid_but_outside_coverage_is_not_zero(self):
        with MemoryFile() as memory:
            with memory.open(driver='GTiff',width=4,height=4,count=1,dtype='float32',crs='EPSG:4326',transform=from_origin(0,4,1,1)) as dataset:
                dataset.write(np.zeros((1,4,4),np.float32))
            with patch('global_rasters.public_asset',return_value=memory.name):
                result,_,_=read_asset({'href':'unused'},'dem',[-1,0,4,4],5,4,[1])
            self.assertTrue(np.isnan(result[:,:,0]).all());self.assertTrue((result[:,:,1:]==0).all())

    def test_catalog_pagination_not_silently_truncated(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'page.json'
            class Cache:
                def __init__(self):self.calls=0
                def fetch(self,url,**kwargs):
                    self.calls+=1
                    next_link=[{'rel':'next','href':'https://earth-search.aws.element84.com/v1/search?page=2'}] if self.calls==1 else []
                    path.write_text(json.dumps({'features':[{'id':str(self.calls),'collection':'cop-dem-glo-30'}],'links':next_link}))
                    return path,{'sha256':str(self.calls)}
            items,pages=search('cop-dem-glo-30',[36,-2,36.01,-1.99],Cache())
            self.assertEqual(len(items),2);self.assertEqual(len(pages),2)

if __name__=='__main__':unittest.main()
