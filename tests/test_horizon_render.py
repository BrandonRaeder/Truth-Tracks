import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from bounded_cog import BoundedCOG
from download_cache import DownloadCache
from prepare_horizon import context_boundary
from raster_budget import RasterBudget
from global_rasters import appearance_fill_plan
from global_rasters import DATUM
from prepare_horizon_auto import upgrade

class HorizonRenderTests(unittest.TestCase):
    def test_optional_preparation_restores_the_scene_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'scene.json';original=json.dumps({'origin':{'vertical_datum':DATUM},'surroundings':{'unchanged':True}}).encode();path.write_bytes(original)
            def failed(*args,**kwargs):path.write_text('{broken');raise ValueError('fixture failure')
            with patch('horizon_elevation.acquire',return_value=(Path('unused'),None)),patch('prepare_horizon_auto.prepare',side_effect=failed):
                result=upgrade(path,100)
                self.assertEqual(result['surroundings'],{'unchanged':True});self.assertEqual(result['distant_horizon_status']['status'],'retained')
                path.write_bytes(original)
                with self.assertRaises(ValueError):upgrade(path,100,required=True)
                self.assertEqual(path.read_bytes(),original)

    def test_appearance_inference_is_tiny_and_local(self):
        required=np.ones((50,50),bool);known=required.copy();known[25,25]=False
        plan=appearance_fill_plan(required,known,[100,100],250)
        self.assertIsNotNone(plan);holes,nearest,distance=plan
        self.assertEqual(int(holes.sum()),1);self.assertEqual(distance[25,25],100)
        self.assertTrue(known[nearest[0,25,25],nearest[1,25,25]])
        known[20:30,20:30]=False;self.assertIsNone(appearance_fill_plan(required,known,[100,100],250))
        required[:]=False;required[:20,:]=True;required[-1,-1]=True;known=required.copy();known[-1,-1]=False
        self.assertIsNone(appearance_fill_plan(required,known,[100,100],250))
    def test_boundary_preserves_height_and_outward_gradient(self):
        x,y=np.meshgrid(np.arange(-2,3),np.arange(-2,3));vertices=np.column_stack((x.ravel(),y.ravel(),(.3*x+.7*y).ravel()))
        faces=[]
        for row in range(4):
            for col in range(4):
                a=row*5+col;faces.extend([[a,a+1,a+5],[a+1,a+6,a+5]])
        faces=np.array(faces)
        context={'meshes':{'land':{'kind':'land'},'water':{'kind':'water'}}}
        def read(spec):return (vertices,faces) if spec['kind']=='land' else (np.empty((0,3)),np.empty((0,3),int))
        with patch('prepare_horizon.read_mesh',side_effect=read):boundary,height,bounds=context_boundary(context)
        self.assertAlmostEqual(boundary.area,16);self.assertEqual(bounds,[-2,-2,2,2])
        points=np.array([[-3,0],[0,3],[3,3],[.5,-2],[-2,.25]])
        np.testing.assert_allclose(height(points),.3*points[:,0]+.7*points[:,1],atol=1e-12)

    def test_shared_budget_caps_two_real_geotiff_reads(self):
        with MemoryFile() as memory:
            with memory.open(driver='GTiff',width=256,height=256,count=1,dtype='float32',crs=4326,transform=from_origin(0,1,.001,.001)) as writer:writer.write(np.ones((1,256,256),np.float32))
            payload=memory.read()
        with tempfile.TemporaryDirectory() as temporary:
            cache=DownloadCache(Path(temporary)/'cache')
            def opener(request,timeout):
                lo,hi=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',request.get_header('Range')).groups())
                response=io.BytesIO(payload[lo:hi+1]);response.status=206
                response.headers={'ETag':'"fixed"','Content-Range':f'bytes {lo}-{hi}/{len(payload)}'}
                return response
            budget=RasterBudget(cache,maximum=384*1024,per_asset=512*1024)
            for suffix in ('a','b'):
                url=f'https://example.test/{suffix}.tif';budget.readers[url]=BoundedCOG(url,len(payload),'"fixed"',cache,max_bytes=512*1024,opener=opener)
            with budget.open('https://example.test/a.tif') as source:np.testing.assert_array_equal(source.read(1),1)
            with self.assertRaises((ValueError,rasterio.errors.RasterioError)):
                with budget.open('https://example.test/b.tif') as source:source.read(1)
            self.assertLessEqual(budget.used,budget.maximum);cache.close()

if __name__=='__main__':unittest.main()
