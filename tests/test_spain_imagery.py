import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from urllib.parse import parse_qs,urlparse
from unittest.mock import patch
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import spain_imagery as pnoa
import context_imagery
import prepare_location
from types import SimpleNamespace


class SourceCache:
    """Offline official-service analogue with an undetected narrow crop gap."""
    def __init__(self,root,gap=False,license='CC BY 4.0 scne.es',limit=128):
        self.root=Path(root);self.gap=gap;self.license=license;self.limit=limit;self.saved={};self.map_requests=0
    def put(self,url,payload,meta=None):
        sha=hashlib.sha256(payload).hexdigest();path=self.root/sha;path.write_bytes(payload)
        info=dict(meta or {},sha256=sha,bytes=len(payload));self.saved[url]=(path,info);return path,info
    def get(self,url):return self.saved.get(url)
    def fetch(self,url,max_bytes):
        if url in self.saved:return self.saved[url]
        args={k:v[0] for k,v in parse_qs(urlparse(url).query).items()}
        if args['REQUEST']=='GetCapabilities':
            layers=['OI.MosaicElement'] if url.startswith(pnoa.CURRENT) else ['PNOA2024']
            payload=('<WMS_Capabilities><Service><AccessConstraints>'+self.license+'</AccessConstraints><MaxWidth>4096</MaxWidth><MaxHeight>4096</MaxHeight></Service><Capability>'+''.join('<Layer><Name>'+x+'</Name></Layer>' for x in layers)+'</Capability></WMS_Capabilities>').encode()
        elif args['REQUEST']=='GetFeatureInfo':
            payload=json.dumps(dict(type='FeatureCollection',features=[dict(properties=dict(Fecha='2024-02',Resolucion='0.2'))])).encode()
        else:
            self.map_requests+=1
            w,h=int(args['WIDTH']),int(args['HEIGHT']);rgba=np.empty((h,w,4),np.uint8);rgba[:,:,:]=[70,90,110,255]
            # Nine metadata samples all report coverage, yet a thin gap crosses
            # the actual image. Publishing must depend on every alpha pixel.
            if self.gap:rgba[:,w//3,3]=0
            buffer=io.BytesIO();Image.fromarray(rgba).save(buffer,format='PNG');payload=buffer.getvalue()
        if len(payload)>max_bytes:raise ValueError('Bounded fixture response exceeded')
        return self.put(url,payload)


class PNOATest(unittest.TestCase):
    def test_full_annual_coverage_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=SourceCache(tmp)
            # Arbitrary mainland crop, not a benchmark alias.
            bbox=[-4.801,37.001,-4.799,37.003]
            path,meta=pnoa.download(bbox,512,cache)
            with Image.open(path) as image:
                self.assertEqual(image.mode,'RGB');self.assertLessEqual(max(image.size),512)
            self.assertTrue(meta['runtime_resolution_capped'])
            self.assertEqual(meta['coverage']['opaque_pixels'],meta['coverage']['required_pixels'])
            self.assertEqual(meta['license'],'CC BY 4.0')
            self.assertTrue(all('LAYERS=PNOA2024' in source['request'] for source in meta['sources']))
            self.assertEqual(meta['sampled_native_gsd_range_m'],[.2,.2])
            count=cache.map_requests
            self.assertEqual(pnoa.download(bbox,512,cache)[1]['sha256'],meta['sha256'])
            self.assertEqual(cache.map_requests,count)

    def test_narrow_alpha_hole_rejects_despite_good_point_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=SourceCache(tmp,gap=True)
            with self.assertRaisesRegex(pnoa.CoverageUnavailable,'unsupported pixels'):
                pnoa.download([-4.801,37.001,-4.799,37.003],256,cache)
            self.assertFalse(any(key.startswith('truthtracks:') for key in cache.saved))

    def test_changed_license_and_unbounded_request_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=SourceCache(tmp,license='Non-commercial only')
            with self.assertRaisesRegex(ValueError,'license declaration changed'):
                pnoa.download([-4.801,37.001,-4.799,37.003],256,cache)
            with self.assertRaisesRegex(ValueError,'dimension cap'):
                pnoa.download([-4.801,37.001,-4.799,37.003],16384,cache)
            self.assertEqual(cache.map_requests,0)

    def test_tiled_requests_have_exact_adjoining_pixel_boundaries(self):
        bbox=[-4.2,37.1,-4.1,37.2];size=[7500,7490]
        rectangles=list(pnoa.tiles(bbox,size,4096))
        self.assertEqual(len(rectangles),4)
        self.assertEqual(sum((r[2]-r[0])*(r[3]-r[1]) for r,b in rectangles),size[0]*size[1])
        self.assertEqual(rectangles[0][1][2],rectangles[1][1][0])
        self.assertEqual(rectangles[0][1][1],rectangles[2][1][3])
        self.assertTrue(all(max(r[2]-r[0],r[3]-r[1])<=4096 for r,b in rectangles))

    def test_context_fallback_keeps_own_source_and_failure_reason(self):
        scene=dict(raster_profile=dict(id='global_baseline',imagery_year=2025,regional_imagery=dict(id='ign_pnoa',preferred_year=2024)))
        with patch.object(context_imagery,'download_pnoa',side_effect=pnoa.CoverageUnavailable('coastal alpha gap')),patch.object(context_imagery,'download_global',return_value=('sentinel.png',dict(provider='Sentinel-2',sha256='unchanged'))):
            path,meta=context_imagery.download(scene,[-4.2,37.1,-4.1,37.2],2048,None)
        self.assertEqual(path,'sentinel.png');self.assertEqual(meta['provider'],'Sentinel-2')
        self.assertEqual(meta['source_selection_warning']['reason'],'coastal alpha gap')

    def test_location_stage_runs_before_ground_and_surrounding_appearance(self):
        args=SimpleNamespace(name='arbitrary',latitude=37.002,longitude=-4.8,radius=200,cache_gib=1,
            context_radius_km=3,feature_radius_km=1,quality='native',utc='2026-07-01T12:00:00Z',tree_spacing=12,
            generated_lakebeds=False,wet_banks=False,horizon_radius_km=0)
        scripts=[command[0] for label,command in prepare_location.preparation_steps(args,Path('staging.json'),Path('catalog.json'))]
        self.assertLess(scripts.index('prepare_global_rasters.py'),scripts.index('prepare_spain_imagery.py'))
        for script in ('prepare_surface_mask.py','prepare_surroundings_v2.py','prepare_context_features_v2.py','location_imagery_v1.py'):
            self.assertLess(scripts.index('prepare_spain_imagery.py'),scripts.index(script))


if __name__=='__main__':unittest.main()
