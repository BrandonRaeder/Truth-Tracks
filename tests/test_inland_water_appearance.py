import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from inland_water_appearance import infer,prepare

EXTENT={'west_m':-100,'east_m':100,'south_m':-100,'north_m':100}
BODY={'id':'lake','regions':[{'exterior':[[-40,20],[40,20],[40,80],[-40,80],[-40,20]],'holes':[]}]}

class InlandAppearanceTests(unittest.TestCase):
    def test_uses_northern_interior_and_linear_rgb(self):
        rgb=np.full((200,200,3),[20,40,160],dtype=np.uint8);rgb[:100]=[155,171,152]
        result=infer(BODY,rgb,EXTENT);self.assertEqual(result['status'],'inferred')
        np.testing.assert_allclose(result['evidence']['median_srgb'],np.array([155,171,152])/255)
        np.testing.assert_allclose(np.array(result['scattering_per_m'])+result['absorption_per_m'],[1,1,1])
        self.assertGreater(result['scattering_per_m'][1],result['scattering_per_m'][2])

    def test_mixed_snow_shadow_is_omitted(self):
        rgb=np.full((200,200,3),[50,70,40],dtype=np.uint8);rgb[:50]=[220,230,215]
        self.assertEqual(infer(BODY,rgb,EXTENT)['status'],'fallback')

    def test_island_pixels_do_not_colour_water(self):
        body=copy.deepcopy(BODY);body['regions'][0]['holes']=[[[-20,40],[20,40],[20,65],[-20,65],[-20,40]]]
        rgb=np.full((200,200,3),[80,110,70],dtype=np.uint8);rgb[35:60,80:120]=[240,20,10]
        result=infer(body,rgb,EXTENT);self.assertEqual(result['status'],'inferred')
        np.testing.assert_allclose(result['evidence']['p90_srgb'],np.array([80,110,70])/255)

    def test_dark_bright_and_transparent_pixels_fall_back(self):
        for colour in ([0,0,0,255],[255,255,255,255],[100,130,100,0]):
            self.assertEqual(infer(BODY,np.full((200,200,4),colour,dtype=np.uint8),EXTENT)['status'],'fallback')

    def test_partial_imagery_coverage_falls_back(self):
        body=copy.deepcopy(BODY);body['regions'][0]['exterior']=[[0,0],[150,0],[150,80],[0,80],[0,0]]
        self.assertEqual(infer(body,np.full((200,200,3),120,dtype=np.uint8),EXTENT)['status'],'fallback')

    def test_small_pond_does_not_claim_subpixel_evidence(self):
        small={'regions':[{'exterior':[[0,0],[4,0],[4,4],[0,4],[0,0]],'holes':[]}]}
        self.assertEqual(infer(small,np.full((200,200,3),120,dtype=np.uint8),EXTENT)['status'],'fallback')

    def test_source_hash_enforced_and_geometry_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'image.png';Image.fromarray(np.full((200,200,3),120,dtype=np.uint8)).save(path)
            scene={'terrain':{'imagery_file':'image.png','imagery_extent_m':EXTENT,'imagery_source':{'sha256':'bad'}},'inland_water':{'bodies':[copy.deepcopy(BODY)]}}
            with self.assertRaisesRegex(ValueError,'hash mismatch'):prepare(scene,Path(temp))
            scene['terrain']['imagery_source']['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            before=copy.deepcopy(scene['inland_water']['bodies'][0]['regions']);prepare(scene,Path(temp))
            self.assertEqual(scene['inland_water']['bodies'][0]['regions'],before)
            self.assertEqual(scene['inland_water']['bodies'][0]['optics']['status'],'inferred')

if __name__=='__main__':unittest.main()
