import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.enums import Resampling

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from download_cache import DownloadCache
from prepare_ecology import RangeArchive,crop,MAX_TRANSFER
from ecology import ClimateSampler,profile
from generate_vegetation import generate
from prepare_canopy import read_window,tiles


class Response(io.BytesIO):
    def __init__(self,data,status,headers):super().__init__(data);self.status=status;self.headers=headers


class EcologyTests(unittest.TestCase):
    def test_zip_range_member_and_cache_roundtrip(self):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('classes.tif',b'bounded data'*1000)
        payload=stream.getvalue();calls=[]
        def opener(request,**kwargs):
            start,end=map(int,request.headers['Range'][6:].split('-'));calls.append((start,end))
            return Response(payload[start:end+1],206,{'Content-Range':f'bytes {start}-{end}/{len(payload)}','ETag':'"test"'})
        with tempfile.TemporaryDirectory() as directory:
            cache=DownloadCache(directory)
            for _ in range(2):
                reader=RangeArchive('https://example.invalid/source',len(payload),'test',cache,opener)
                with zipfile.ZipFile(reader) as z:self.assertEqual(z.read('classes.tif'),b'bounded data'*1000)
                if _==0:first=len(calls)
                else:self.assertEqual(len(calls),first);self.assertEqual(reader.transferred,0)
            cache.close()

    def test_server_ignored_range_changed_etag_and_truncated_body_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            cache=DownloadCache(directory)
            for status,headers,payload in [(200,{},b'large body'),(206,{'Content-Range':'bytes 0-1/10','ETag':'changed'},b'ab'),
                                           (206,{'Content-Range':'bytes 0-1/10','ETag':'ok'},b'a')]:
                with self.assertRaises(ValueError):RangeArchive('https://example.invalid',10,'ok',cache,lambda *a,**k:Response(payload,status,headers)).read(2)
            r=RangeArchive('unused',MAX_TRANSFER*2,'ok',cache)
            with self.assertRaises(ValueError):r.read(MAX_TRANSFER+1)
            cache.close()

    def test_native_categorical_crop_and_unknown_code(self):
        with MemoryFile() as memory:
            with memory.open(driver='GTiff',width=3,height=2,count=1,dtype='uint8',crs='EPSG:4326',transform=from_origin(0,1,1/120,1/120)) as source:
                source.write(np.array([[[1,3,29],[7,9,30]]],dtype=np.uint8))
            grid=crop(memory.name,[.001,.985,.024,.999]);self.assertEqual(grid['classes'],[[1,3,29],[7,9,30]])

    def test_sampler_coastline_mask_nearest_limit_and_integrity(self):
        with tempfile.TemporaryDirectory() as directory,patch('ecology.ROOT',Path(directory)):
            folder=Path(directory)/'data/ecology';folder.mkdir(parents=True)
            values=[[0]*6 for _ in range(6)];values[0][0]=29
            data={'grid':{'classes':values,'width':6,'height':6,'bounds_lon_lat':[0,0,.05,.05]}}
            payload=json.dumps(data).encode();path=folder/'test.json';path.write_bytes(payload)
            ref={'file':'data/ecology/test.json','sha256':hashlib.sha256(payload).hexdigest()}
            sampler=ClimateSampler(ref)
            self.assertEqual(sampler.at(.004,.046),(29,'native_cell'))
            self.assertEqual(sampler.at(.012,.046),(29,'nearest_land_cell_within_2km'))
            self.assertEqual(sampler.at(.046,.004),(0,'unresolved'))
            with self.assertRaises(ValueError):sampler.at(1,1)
            path.write_bytes(payload+b' ')
            with self.assertRaises(ValueError):ClimateSampler(ref)

    def test_polar_candidates_and_tropical_functional_types(self):
        scene={'origin':{'latitude':0,'longitude':0},'radius_m':50,'buildings':[],'roads':[],
               'ecology':{},'landcover_raster':{'west_m':-50,'east_m':50,'south_m':-50,'north_m':50,'source':{}}}
        classes=Image.new('L',(10,10),10)
        old=generate(scene,classes);self.assertTrue(old['instances'])
        scene['ecology']={'file':'fixture'}
        with patch('generate_vegetation.ClimateSampler') as mock:
            mock.return_value.at.return_value=(29,'native_cell')
            polar=generate(scene,classes);self.assertEqual(polar['instances'],[])
            self.assertEqual(polar['polar_tree_candidates_omitted'],len(old['instances']))
            mock.return_value.at.return_value=(1,'native_cell')
            tropical=generate(scene,classes)
            self.assertEqual({t['id'] for t in old['instances']},{t['id'] for t in tropical['instances']})
            self.assertTrue(all(t['kind']=='broadleaf' and 10<=t['height_m']<=25 for t in tropical['instances']))
            self.assertEqual(tropical,generate(scene,classes))
            self.assertFalse(generate(scene,Image.new('L',(10,10),80))['instances'])

    def test_every_official_class_has_explicit_policy(self):
        for code in range(31):self.assertIn('trees',profile(code,0))
        with self.assertRaises(ValueError):profile(31,0)

    def test_canopy_zero_valid_cloud_mask_and_overview_budget(self):
        with MemoryFile() as memory:
            with memory.open(driver='GTiff',width=4,height=4,count=1,dtype='uint8',crs='EPSG:3857',transform=from_origin(0,4,1,1)) as source:
                source.write(np.array([[[0,2,8,9],[0,0,9,9],[2,2,10,10],[2,2,10,10]]],dtype=np.uint8))
                mask=np.full((4,4),255,dtype=np.uint8);mask[0,0]=0;source.write_mask(mask)
                source.build_overviews([2],Resampling.nearest)
            with memory.open() as source:
                # Projection envelope includes all sixteen source pixels.
                height,valid,transform,count,_,factor=read_window(source,[-.00001,-.00001,.0001,.0001],100)
                self.assertEqual(count,16);self.assertEqual(factor,1)
                self.assertFalse(valid[0,0]);self.assertTrue(valid[1,0]);self.assertEqual(height[1,0],0)
                height,valid,transform,count,_,factor=read_window(source,[-.00001,-.00001,.0001,.0001],4)
                self.assertEqual(count,4);self.assertEqual(factor,2);self.assertEqual(transform.a,2)

    def test_canopy_can_override_coarse_polar_class_but_not_invent_low_trees(self):
        scene={'origin':{'latitude':0,'longitude':0},'radius_m':50,'buildings':[],'roads':[],
               'ecology':{'fixture':1},'canopy_evidence':{'tiles':[]},
               'landcover_raster':{'west_m':-50,'east_m':50,'south_m':-50,'north_m':50,'source':{}}}
        with patch('generate_vegetation.ClimateSampler') as climate,patch('generate_vegetation.CanopySampler') as canopy:
            climate.return_value.at.return_value=(29,'native_cell');canopy.return_value.at.return_value=12
            result=generate(scene,Image.new('L',(10,10),10))
            self.assertTrue(result['instances']);self.assertTrue(all(t['height_m']==12 for t in result['instances']))
            self.assertEqual(result['canopy_candidate_counts']['coarse_polar_override'],len(result['instances']))
            canopy.return_value.at.return_value=0
            self.assertFalse(generate(scene,Image.new('L',(10,10),10))['instances'])
            canopy.return_value.at.return_value=None
            self.assertGreater(generate(scene,Image.new('L',(10,10),10))['canopy_candidate_counts']['unavailable_prior_fallback'],0)

    def test_canopy_quadkeys_are_geographic_and_bounded(self):
        self.assertIn('0231010210',tiles([-105.88,39.66,-105.87,39.67]))
        with self.assertRaises(ValueError):tiles([179,-1,-179,1])


if __name__=='__main__':unittest.main()
