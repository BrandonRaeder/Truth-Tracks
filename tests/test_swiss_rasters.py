import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from download_cache import DownloadCache
import swiss_rasters as swiss

def item(year,resolution=.5):
    name=f'swissalti3d_{year}_2671-1158';file=f'{name}_{resolution}_2056_5728.tif'
    return {'id':name,'collection':swiss.COLLECTIONS['dem'],'properties':{'datetime':f'{year}-01-01T00:00:00Z'},
            'geometry':{'type':'Polygon','coordinates':[[[8,46],[9,46],[9,47],[8,47],[8,46]]]},
            'assets':{file:{'href':f'https://data.geo.admin.ch/{swiss.COLLECTIONS["dem"]}/{name}/{file}',
                            'gsd':resolution,'proj:epsg':2056,'type':'image/tiff; profile=cloud-optimized'}}}

class SwissRasterTests(unittest.TestCase):
    def test_priority_uses_finest_grid_then_product_year(self):
        choices=swiss.candidates('dem',[item(2026,2),item(2019),item(2024)])
        self.assertEqual([(x['resolution'],x['date'][:4]) for x in choices],[(.5,'2024'),(.5,'2019'),(2,'2026')])

    def test_reject_untrusted_asset_or_missing_spacing(self):
        for field,value in [('href','https://example.com/a.tif'),('gsd',float('nan')),('type','image/tiff')]:
            candidate=item(2024);next(iter(candidate['assets'].values()))[field]=value
            with self.assertRaises(ValueError):swiss.candidates('dem',[candidate])

    def test_context_year_preference_never_overrides_finer_grid(self):
        items=[]
        for year,resolution in ((2025,.1),(2023,.1),(2023,2)):
            candidate=item(year,resolution)
            # Selection test uses imagery-shaped assets and collection URLs.
            candidate['id']=candidate['id'].replace('swissalti3d','swissimage-dop10')
            candidate['collection']=swiss.COLLECTIONS['imagery']
            assets={}
            for name,asset in candidate['assets'].items():
                name=name.replace('swissalti3d','swissimage-dop10').replace('_5728','')
                asset['href']='https://data.geo.admin.ch/'+candidate['collection']+'/'+candidate['id']+'/'+name
                assets[name]=asset
            candidate['assets']=assets;items.append(candidate)
        chosen=swiss.candidates('imagery',items,2023)
        self.assertEqual([(x['resolution'],x['date'][:4]) for x in chosen],[(.1,'2023'),(.1,'2025'),(2,'2023')])

    def test_incomplete_national_footprint_is_explicit(self):
        with patch.object(swiss,'discover',return_value=([item(2024)],[])):
            with self.assertRaises(swiss.CoverageUnavailable):swiss.coverage('dem',[7.9,46.1,8.2,46.2],None)
            self.assertTrue(swiss.coverage('dem',[8.1,46.1,8.2,46.2],None)[0])

    def test_output_cap_does_not_claim_native_resolution(self):
        w,h,spacing=swiss.dimensions([8.38,46.57,8.39,46.58],256,.1)
        self.assertEqual((w,h),(256,256));self.assertGreater(min(spacing),.1)

    def test_real_cog_window_mosaic_preserves_datum_and_rejects_nodata(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=DownloadCache(root/'cache');files={}
            choices=swiss.candidates('dem',[item(2019),item(2024)])
            bbox=list(transform_bounds('EPSG:2056','EPSG:4326',2671001,1158996,2671004,1158999))
            for choice,value in zip(choices,(400,300)):
                path=root/(choice['item']['id']+'.tif');files[choice['asset']['href']]=path
                with rasterio.open(path,'w',driver='GTiff',width=10,height=10,count=1,dtype='float32',crs='EPSG:2056',
                                   transform=from_origin(2671000,1159000,.5,.5),nodata=-9999) as target:
                    target.write(np.full((1,10,10),value,dtype=np.float32))
            native_open=rasterio.open
            def local_open(url,*a,**kw):return native_open(files.get(url,url),*a,**kw)
            with patch.object(swiss,'coverage',return_value=(choices,[])),patch.object(swiss.rasterio,'open',side_effect=local_open):
                path,meta=swiss.download_swiss('dem',bbox,8,cache)
                np.testing.assert_allclose(np.asarray(Image.open(path)),400)
                self.assertEqual(meta['vertical_datum'],swiss.DATUM)
                self.assertEqual(len(meta['sources']),1);self.assertIn('2024',meta['sources'][0]['id'])
                with native_open(files[choices[0]['asset']['href']],'r+') as target:
                    target.build_overviews([2,4],rasterio.enums.Resampling.average)
                path,meta=swiss.download_swiss('dem',bbox,2,cache)
                np.testing.assert_allclose(np.asarray(Image.open(path)),400)
                self.assertEqual(meta['sources'][0]['raster']['read_overview_factor'],2)
                self.assertLessEqual(meta['sources'][0]['raster']['read_pixel_spacing_m'],min(meta['output_spacing_m']))
                # A missing recent survey must use genuine older observations.
                with native_open(files[choices[0]['asset']['href']],'r+') as target:target.write(np.full((1,10,10),-9999,dtype=np.float32))
                path,meta=swiss.download_swiss('dem',bbox,7,cache)
                np.testing.assert_allclose(np.asarray(Image.open(path)),300)
                self.assertIn('2019',meta['sources'][0]['id'])
                with native_open(files[choices[1]['asset']['href']],'r+') as target:target.write(np.full((1,10,10),-9999,dtype=np.float32))
                with self.assertRaises(swiss.CoverageUnavailable):swiss.download_swiss('dem',bbox,6,cache)
            cache.close()

if __name__=='__main__':unittest.main()
