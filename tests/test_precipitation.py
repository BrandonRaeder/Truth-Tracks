import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import rasterio
from rasterio.transform import from_origin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from bounded_cog import BoundedCOG
from download_cache import DownloadCache
from precipitation import PrecipitationSampler,habitat
from prepare_precipitation import crop


class PrecipitationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
    def test_native_scale_missing_and_units(self):
        path=self.root/'rain.tif';a=np.full((8,8),123,np.uint16);a[3,3]=65535
        spec=dict(code='bio14',scale=.1,offset=0,nodata=65535,source_units='kg m-2 month-1')
        with rasterio.open(path,'w',driver='GTiff',width=8,height=8,count=1,dtype='uint16',crs=4326,transform=from_origin(10,20,1/120,1/120),nodata=65535) as out:
            out.write(a,1);out.scales=(.1,);out.update_tags(variable='bio14',datetime='1981-2010',version='2.1',variable_unit=spec['source_units'])
        with rasterio.open(path) as src:
            r=crop(src,[10.02,19.95,10.04,19.98],spec);v=r['values']
            self.assertTrue(any(x is None for row in v for x in row));self.assertAlmostEqual(next(x for row in v for x in row if x is not None),12.3)
            with self.assertRaisesRegex(ValueError,'encoding'):crop(src,[10.02,19.95,10.04,19.98],{**spec,'scale':1})
    def test_bilinear_missing_and_exact_cell_sampling(self):
        folder=self.root/'data/ecology';folder.mkdir(parents=True)
        field={'width':2,'height':2,'bounds_lon_lat':[0,0,2,2],'values':[[100,200],[300,None]]}
        data={'schema_version':1,'source':{'period':'1981-2010'},'fields':{'annual_mm':field,'driest_month_mm':field}}
        path=folder/'rain.json';path.write_text(json.dumps(data));ref={'file':'data/ecology/rain.json','sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        s=PrecipitationSampler(ref,self.root);self.assertEqual(s.at(.5,1.5),(100,100));self.assertEqual(s.at(1,1),(None,None));self.assertEqual(s.at(0,1),(None,None))
        self.assertEqual(s.at(1,1.5),(150,150))
        with self.assertRaisesRegex(ValueError,'hash'):PrecipitationSampler({**ref,'sha256':'0'*64},self.root)
    def test_wet_coast_differs_from_dry_climate_fallback(self):
        self.assertGreater(habitat(3000,65,.35),.9);self.assertLess(habitat(400,0,.8),.2)
        self.assertEqual(habitat(None,None,.35),.35)
        self.assertGreater(habitat(2000,100,0),habitat(2000,0,0))
        with self.assertRaises(ValueError):habitat(-1,0,0)
    def source(self,status=206,etag='"v1"',range_header=None,limit=16):
        cache=DownloadCache(self.root/'cache',1024);self.addCleanup(cache.close);calls=[]
        def open_request(request,timeout):
            value=request.headers['Range'];start,end=map(int,value[6:].split('-'));calls.append((start,end))
            response=io.BytesIO(bytes(range(32))[start:end+1]);response.status=status
            response.headers={'ETag':etag,'Content-Range':range_header or f'bytes {start}-{end}/32'};return response
        return BoundedCOG('https://example.test/rain.tif',32,'"v1"',cache,max_bytes=limit,block_size=8,opener=open_request),calls
    def test_range_cache_and_hard_budget(self):
        source,calls=self.source();f=source.open(source.url)
        self.assertEqual(f.read(10),bytes(range(10)));f.seek(4);self.assertEqual(f.read(3),bytes(range(4,7)))
        self.assertEqual(calls,[(0,7),(8,15)]);self.assertEqual(source.transferred,16)
        f.seek(16)
        with self.assertRaisesRegex(ValueError,'budget'):f.read(1)
        f.seek(0)
        with self.assertRaisesRegex(ValueError,'Unbounded'):f.read()
    def test_full_response_changed_etag_and_wrong_range_are_rejected(self):
        for kwargs in ({'status':200},{'etag':'"changed"'},{'range_header':'bytes 1-8/32'}):
            with self.subTest(kwargs=kwargs):
                source,_=self.source(**kwargs)
                with self.assertRaisesRegex(ValueError,'identity'):source.open(source.url).read(1)


if __name__=='__main__':unittest.main()
