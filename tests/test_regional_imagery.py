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
import rasterio
from rasterio.enums import ColorInterp
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from regional_imagery import LICENSE_URL, catalog_covers, discover, fill_from_reference, inspect_grid, mosaic, output_grid, source_url
from prepare_surface_mask import vegetation_proxy


class RegionalImageryTests(unittest.TestCase):
    def test_gap_uses_real_hashed_reference_without_changing_regional_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=root/'source.png';Image.new('RGB',(2,2),(10,20,30)).save(path)
            bbox=[0,0,.001,.001]
            reference={'path':path,'metadata':{'provider':'USDA NAIP via Microsoft Planetary Computer',
                        'crop':{'bbox':bbox,'size':[2,2]},'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'output_spacing_target_m':.3}}
            pixels=np.full((64,64,3),200,np.uint8);covered=np.ones((64,64),bool);covered[30,30]=False
            with patch('regional_imagery.ROOT',root):
                result=fill_from_reference(pixels,covered,reference,bbox)
                self.assertEqual(result['contributed_pixels'],1);self.assertTrue(covered.all())
                self.assertEqual(pixels[30,30].tolist(),[10,20,30]);self.assertEqual(pixels[29,30].tolist(),[200]*3)
                covered[30,30]=False;path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'hash mismatch'):fill_from_reference(pixels,covered,reference,bbox)
                self.assertIsNone(fill_from_reference(pixels,np.zeros((64,64),bool),reference,bbox))

    def test_catalog_corner_roundoff_does_not_hide_eligible_coverage(self):
        self.assertTrue(catalog_covers([[0,0,.5,1],[.5+5e-12,0,1,1]],[.1,.1,.9,.9]))
        self.assertFalse(catalog_covers([[0,0,.5,1],[.50001,0,1,1]],[.1,.1,.9,.9]))

    def test_independent_vegetation_reference_is_hashed_and_geographically_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);payload=io.BytesIO()
            np.savez_compressed(payload,red=np.full((2,2),20,np.uint8),nir=np.full((2,2),100,np.uint8),valid=np.ones((2,2),bool))
            (root/'evidence.npz').write_bytes(payload.getvalue());(root/'reference.png').write_bytes(b'matching reference')
            rgb_hash=hashlib.sha256(b'matching reference').hexdigest();extent={'west_m':0,'east_m':2,'south_m':0,'north_m':2}
            scene={'origin':{'latitude':39.,'longitude':-105.},'terrain':{'imagery_source':{'sha256':'new regional RGB'}},
                   'vegetation_evidence':{'status':'ready','source':{'rgb_sha256':rgb_hash},'file':'evidence.npz',
                      'sha256':hashlib.sha256(payload.getvalue()).hexdigest(),'height':2,'width':2,'extent_m':extent}}
            with patch('prepare_surface_mask.ROOT',root):
                with self.assertRaises(ValueError):vegetation_proxy(scene)
                reference={'file':'reference.png','sha256':rgb_hash,'latitude':39.,'longitude':-105.,'extent_m':extent}
                scene['vegetation_evidence']['reference_imagery']=reference
                self.assertTrue(vegetation_proxy(scene)['confidence'].all())
                scene['origin']['latitude']=40.
                with self.assertRaisesRegex(ValueError,'coordinate frame'):vegetation_proxy(scene)
                scene['origin']['latitude']=39.;(root/'reference.png').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'hash mismatch'):vegetation_proxy(scene)

    def test_public_asset_boundary(self):
        source_url('https://drapparchive.s3.amazonaws.com/2022/N1E190a.tif')
        for url in ['file:///tmp/a.tif','https://other.invalid/a.tif','https://drapparchive.s3.amazonaws.com/2022/../secret.tif']:
            with self.assertRaises(ValueError):source_url(url)

    def test_survey_feet_are_converted_not_treated_as_metres(self):
        with MemoryFile() as memory:
            with memory.open(driver='GTiff',width=10,height=10,count=3,dtype='uint8',crs='EPSG:6428',transform=from_origin(3140000,1700000,.25,.25)) as source:
                source.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue)
                bbox=transform_bounds(source.crs,'EPSG:4326',*source.bounds)
                metadata=inspect_grid(source,bbox)
                self.assertAlmostEqual(metadata['native_gsd_m'],.25*1200/3937,places=12)
                self.assertGreater(metadata['estimated_source_block_bytes'],0)

    def test_explicit_display_cap_does_not_relabel_native_spacing(self):
        size,spacing,capped=output_grid([-105,39,-104.98,39.02],.0762,8192)
        self.assertTrue(capped);self.assertEqual(max(size),8192);self.assertGreater(min(spacing),.0762)
        size,spacing,capped=output_grid([-105,39,-104.9999,39.0001],.0762,8192)
        self.assertFalse(capped);self.assertLess(max(size),150)

    def test_truncated_catalog_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'catalog.json';path.write_text(json.dumps({'features':[],'exceededTransferLimit':True}))
            class Cache:
                def fetch(self,*args,**kwargs):return path,{'sha256':'unused'}
            with self.assertRaisesRegex(ValueError,'truncated'):discover([-105,39,-104.99,39.01],Cache())

    def test_real_warp_preserves_black_and_rejects_nodata_holes(self):
        for nodata in [None,255]:
            with self.subTest(nodata=nodata), MemoryFile() as memory, tempfile.TemporaryDirectory() as folder:
                values=np.zeros((3,16,16),np.uint8)
                if nodata is not None:values[:,6:10,6:10]=nodata
                with memory.open(driver='GTiff',width=16,height=16,count=3,dtype='uint8',crs='EPSG:3857',transform=from_origin(0,1.6,.1,.1),nodata=nodata) as source:
                    source.write(values);source.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue)
                original=rasterio.open
                def open_source(url,*args,**kwargs):return original(memory.name,*args,**kwargs)
                class Cache:
                    def get(self,key):return None
                    def put(self,key,payload,metadata):
                        path=Path(folder)/'crop.png';path.write_bytes(payload)
                        return path,{**metadata,'sha256':hashlib.sha256(payload).hexdigest()}
                catalog={'items':[{'tile':'test','tif_link':'https://drapparchive.s3.amazonaws.com/2022/test.tif'}],
                         'license':'CC BY 3.0','license_url':LICENSE_URL}
                bbox=transform_bounds('EPSG:3857','EPSG:4326',.2,.2,1.4,1.4)
                with patch('regional_imagery.rasterio.open',side_effect=open_source):
                    if nodata is not None:
                        with self.assertRaisesRegex(ValueError,'unsupported pixels'):mosaic(bbox,catalog,Cache())
                    else:
                        path,meta=mosaic(bbox,catalog,Cache());pixels=np.asarray(Image.open(path))
                        self.assertTrue((pixels==0).all())
                        self.assertEqual(sum(s['contributed_pixels'] for s in meta['sources']),pixels.shape[0]*pixels.shape[1])


if __name__=='__main__':unittest.main()
