import copy
from pathlib import Path
import struct
import sys
import unittest
import zlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_lake_wetness import generate,encode,decode,water_digest
from test_rocks import scene,mask

def fixture():
    s=scene();s['ground_materials']={'extent_m':{k:s['terrain'][k] for k in ('west_m','east_m','south_m','north_m')},'mask_sha256':'test'}
    s['inland_water']={'bodies':[{'id':'test_lake','water_level_local_m':7.,'regions':[{'exterior':[[-30,-30],[30,-30],[30,30],[-30,30]],'holes':[]}]}]}
    m=mask();m[:,:,3]=255
    return s,m

def centres(s,field):
    h,w=field.shape[:2];t=s['terrain'];x=t['west_m']+(np.arange(w)+.5)/w*(t['east_m']-t['west_m']);y=t['north_m']-(np.arange(h)+.5)/h*(t['north_m']-t['south_m'])
    return np.meshgrid(x,y)

class LakeWetnessTests(unittest.TestCase):
    def test_bounded_deterministic_and_source_unchanged(self):
        s,m=fixture();before=copy.deepcopy(s);a,meta=generate(s,m);b,again=generate(s,m)
        np.testing.assert_array_equal(a,b);self.assertEqual(meta,again);self.assertEqual(s,before)
        self.assertGreater(meta['supported_texels'],100);np.testing.assert_array_equal(decode(encode(a)),a)
        np.testing.assert_array_equal(a[:,:,0][a[:,:,3]>0],7.)

    def test_no_snow_unknown_or_far_vertical_support(self):
        s,m=fixture()
        field,_=generate(s,np.zeros_like(m));x,y=centres(s,field)
        outside=(abs(x)>=30)|(abs(y)>=30)
        self.assertFalse(np.any(field[:,:,3][outside]));self.assertTrue(np.any(field[:,:,3][~outside]))
        self.assertEqual(generate(s,m,np.full_like(m,255))[1]['supported_texels'],0)
        s['inland_water']['bodies'][0]['water_level_local_m']=4.
        self.assertEqual(generate(s,m)[1]['supported_texels'],0)
        s['inland_water']['bodies'][0]['water_level_local_m']=10.
        field,_=generate(s,m);self.assertFalse(np.any(field[:,:,3][outside]));self.assertTrue(np.all(field[:,:,3][~outside]>0))

    def test_roads_buildings_and_pixel_footprints_excluded(self):
        s,m=fixture();s['roads']=[{'points':[[-100,30,7],[100,30,7]],'width_m':4}]
        s['buildings']=[{'footprint':[[25,-20,7],[40,-20,7],[40,0,7],[25,0,7]]}]
        field,_=generate(s,m);x,y=centres(s,field);valid=field[:,:,3]>0
        self.assertFalse(np.any(valid & (abs(y-30)<4.7)))
        self.assertFalse(np.any(valid & (x>24.5)&(x<40.5)&(y>-20.5)&(y<.5)))

    def test_island_and_independent_lake_levels(self):
        s,m=fixture();s['inland_water']['bodies'][0]['regions'][0]['holes']=[[[-10,-10],[10,-10],[10,10],[-10,10]]]
        second={'id':'upper_lake','water_level_local_m':17.,'regions':[{'exterior':[[50,-30],[80,-30],[80,30],[50,30]],'holes':[]}]}
        s['inland_water']['bodies'].append(second)
        heights=np.full((201,201),7.);heights[:,140:]=17.;s['terrain']['heights_m']=heights.ravel().tolist()
        field,meta=generate(s,m);x,y=centres(s,field)
        self.assertTrue(np.any((field[:,:,3]==1)&(abs(x)<10)&(abs(y)<10)))
        self.assertTrue(all(n>0 for n in meta['body_texels']))
        for owner,level in ((1,7.),(2,17.)):np.testing.assert_array_equal(field[:,:,0][field[:,:,3]==owner],level)

    def test_artificial_clipped_edge_is_not_a_shore(self):
        s,m=fixture();s['inland_water']['bodies'][0]['regions'][0]['exterior']=[[-100,-100],[100,-100],[100,100],[-100,100]]
        field,meta=generate(s,m)
        self.assertTrue(np.all(field[:,:,3]>0));self.assertTrue(np.all(field[:,:,1]==0))
        self.assertNotIn('inspection',meta)

    def test_submerged_support_does_not_end_at_old_one_metre_limit(self):
        s,m=fixture();s['terrain']['heights_m']=[2.]*(201*201)
        field,_=generate(s,np.zeros_like(m));x,y=centres(s,field)
        inside=(abs(x)<30)&(abs(y)<30)
        self.assertTrue(np.all(field[:,:,3][inside]==1));self.assertTrue(np.all(field[:,:,1][inside]==0))
        self.assertFalse(np.any(field[:,:,3][~inside]))

    def test_geometry_and_level_changes_alter_signature(self):
        s,_=fixture();b=s['inland_water']['bodies'];before=water_digest(b)
        b[0]['water_level_local_m']+=.01;self.assertNotEqual(before,water_digest(b))
        before=water_digest(b);b[0]['regions'][0]['exterior'][0][0]+=.01;self.assertNotEqual(before,water_digest(b))

    def test_compressed_payload_rejects_truncation_trailing_and_oversize(self):
        s,m=fixture();a,_=generate(s,m);payload=encode(a)
        for bad in (payload[:-1],payload+b'junk',payload[:8]+struct.pack('<II',1025,1024)+payload[16:],payload[:16]+zlib.compress(b'x'*(a.nbytes+1))):
            with self.assertRaises(ValueError):decode(bad)

if __name__=='__main__':unittest.main()
