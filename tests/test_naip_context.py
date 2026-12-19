import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from naip_context import discover,download,ordered_items,STAC,has_uncovered_pixels

def item(name,gsd=.3,date='2023-09-01T00:00:00Z',bbox=None):
    return {'id':name,'bbox':bbox or [0,0,1,1],'properties':{'gsd':gsd,'datetime':date},
            'assets':{'image':{'href':'https://naipeuwest.blob.core.windows.net/naip/'+name+'.tif'}}}

class Cache:
    def __init__(self,folder,responses=None):self.folder=Path(folder);self.responses=responses or {};self.puts=[]
    def get(self,key):return None
    def fetch(self,url,**kwargs):
        data=json.dumps(self.responses[url]).encode();p=self.folder/hashlib.sha256(url.encode()).hexdigest();p.write_bytes(data)
        return p,{'sha256':hashlib.sha256(data).hexdigest()}
    def put(self,key,payload,meta):
        p=self.folder/'result.png';p.write_bytes(payload);meta={**meta,'sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload)}
        self.puts.append(key);return p,meta

class NaipContextTests(unittest.TestCase):
    def test_skip_only_fully_covered_candidate_bounds(self):
        covered=np.ones((20,20),dtype=bool);covered[2,16]=False
        self.assertFalse(has_uncovered_pixels([0,0,.5,1],[0,0,1,1],covered))
        self.assertTrue(has_uncovered_pixels([.5,0,1,1],[0,0,1,1],covered))
        covered[10,10]=False
        self.assertTrue(has_uncovered_pixels([0,0,.5,1],[0,0,1,1],covered))

    def test_resolution_precedes_recency_and_duplicate_items_do_not_repeat(self):
        a=item('old_fine',.3,'2021-01-01T00:00:00Z');b=item('new_coarse',.6,'2025-01-01T00:00:00Z');c=item('new_fine')
        self.assertEqual([x['id'] for x in ordered_items([b,a,c,a],[0,0,1,1])],['new_fine','old_fine','new_coarse'])
        with self.assertRaisesRegex(ValueError,'Conflicting'):ordered_items([a,{**a,'properties':c['properties']}],[0,0,1,1])

    def test_nonoverlap_and_undocumented_spacing_cannot_supply_pixels(self):
        with self.assertRaisesRegex(ValueError,'No documented'):ordered_items([item('outside',bbox=[2,2,3,3]),item('unknown',gsd=0)],[0,0,1,1])
        bad=item('bad');bad['assets']['image']['href']='https://example.com/file.tif'
        with self.assertRaisesRegex(ValueError,'source URL'):ordered_items([bad],[0,0,1,1])

    def test_pagination_reads_every_page_and_rejects_a_loop(self):
        import urllib.parse
        first=STAC+'/search?'+urllib.parse.urlencode({'collections':'naip','bbox':'0,0,1,1','limit':100})
        second=STAC+'/search?token=page2'
        license={'rel':'license','title':'Public Domain','href':'https://www.fsa.usda.gov/help/policies-and-links/'}
        responses={STAC+'/collections/naip':{'links':[license]},first:{'type':'FeatureCollection','features':[item('old',date='2021-01-01T00:00:00Z')],'links':[{'rel':'next','href':second}]},second:{'type':'FeatureCollection','features':[item('new')],'links':[]}}
        with tempfile.TemporaryDirectory() as folder:
            cache=Cache(folder,responses);items,meta=discover([0,0,1,1],cache)
            self.assertEqual([i['id'] for i in items],['new','old']);self.assertEqual(len(meta['catalog_pages']),2)
            responses[second]['links']=[{'rel':'next','href':first}]
            with self.assertRaisesRegex(ValueError,'pagination'):discover([0,0,1,1],cache)

    def test_black_rgb_is_valid_and_coarser_source_fills_only_uncovered_pixels(self):
        self.check_window(True)

    def test_partial_coverage_does_not_publish_a_product(self):
        self.check_window(False)

    def check_window(self,complete):
        files={};memories=[]
        for name,bounds,value in [('fine',[0,0,.5,1],0),('coarse',[0,0,1,1],100)]:
            mem=MemoryFile();memories.append(mem)
            with mem.open(driver='GTiff',height=4,width=4,count=3,dtype='uint8',crs='EPSG:4326',transform=from_bounds(*bounds,4,4)) as dst:
                dst.write(np.full((3,4,4),value,np.uint8))
            files[name]=mem
        candidates=[item('fine',bbox=[0,0,.5,1])]+([item('coarse',gsd=.6)] if complete else [])
        def sign(request,**kwargs):
            import urllib.parse
            href=urllib.parse.parse_qs(urllib.parse.urlsplit(request).query)['href'][0]
            return io.BytesIO(json.dumps({'href':href+'?sig=synthetic-test'}).encode())
        def open_source(url):return files[Path(url.split('?')[0]).stem].open()
        try:
            with tempfile.TemporaryDirectory() as folder,patch('naip_context.discover',return_value=(candidates,{})),patch('naip_context.urllib.request.urlopen',side_effect=sign),patch('naip_context.rasterio.open',side_effect=open_source):
                cache=Cache(folder)
                if not complete:
                    with self.assertRaisesRegex(RuntimeError,'no product published'):download([0,0,1,1],4,cache)
                    self.assertEqual(cache.puts,[])
                else:
                    path,meta=download([0,0,1,1],4,cache);pixels=np.asarray(Image.open(path))
                    self.assertTrue((pixels[:,:2]==0).all());self.assertTrue((pixels[:,2:]==100).all())
                    self.assertEqual([s['contributed_pixels'] for s in meta['sources']],[8,8])
                    self.assertNotIn('synthetic-test',json.dumps(meta));self.assertEqual(len(cache.puts),1)
        finally:
            for mem in memories:mem.close()

if __name__=='__main__':unittest.main()
