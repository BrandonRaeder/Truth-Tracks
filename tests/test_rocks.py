import copy
from pathlib import Path
import sys
import unittest
import tempfile
import hashlib
import numpy as np
from PIL import Image
import shapely
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_rocks import generate,tint_from_imagery

def scene():
    return {'origin':{'latitude':40.,'longitude':-105.},'radius_m':80,'buildings':[],'roads':[],
            'terrain':{'width':201,'height':201,'west_m':-100,'east_m':100,'south_m':-100,'north_m':100,'heights_m':[7.]*(201*201)}}
def mask():
    m=np.zeros((200,200,4),np.uint8);m[:,:,0]=255;return m

class RockTests(unittest.TestCase):
    def test_deterministic_and_source_terrain_preserved(self):
        s=scene();before=copy.deepcopy(s);a=generate(s,mask(),[1.3,1.8,1.]);b=generate(s,mask(),[1.3,1.8,1.])
        self.assertEqual(a,b);self.assertEqual(s,before);self.assertGreater(len(a['instances']),20)
        for item in a['instances']:
            self.assertAlmostEqual(item['position_enu_m'][2],7-.25*item['scale'])
            np.testing.assert_allclose(item['normal_enu'],[0,0,1],atol=1e-12)

    def test_no_rock_on_unsupported_or_snow_mask(self):
        for m in (np.zeros((200,200,4),np.uint8),np.full((200,200,4),255,np.uint8)):
            self.assertEqual(generate(scene(),m,[1.3,1.8,1.])['instances'],[])

    def test_full_footprints_avoid_road_and_lake(self):
        s=scene();s['roads']=[{'points':[[-100,0,7],[100,0,7]],'width_m':10}]
        water={'exterior':[[20,20],[90,20],[90,90],[20,90],[20,20]],'holes':[]}
        s['inland_water']={'bodies':[{'regions':[water]}]}
        r=generate(s,mask(),[1.3,1.8,1.]);self.assertGreater(len(r['instances']),10)
        lake=shapely.Polygon(water['exterior'])
        for item in r['instances']:
            e,n,z=item['position_enu_m'];self.assertGreater(abs(n),5+item['footprint_radius_m'])
            self.assertFalse(lake.intersects(shapely.Point(e,n).buffer(item['footprint_radius_m'])))

    def test_steep_slopes_are_not_decorated(self):
        s=scene();s['terrain']['heights_m']=np.tile(np.linspace(-100,100,201),201).tolist()
        self.assertEqual(generate(s,mask(),[1.3,1.8,1.])['instances'],[])

    def test_inferred_bare_ground_ramp_can_pass_slope_filter(self):
        s=scene();s['terrain']['heights_m']=np.tile(np.linspace(-57.735,57.735,201),201).tolist()
        m=mask();m[:,:,0]=80
        self.assertTrue(generate(s,m,[1.3,1.8,1.])['instances'])
        m[:,:,0]=32;self.assertEqual(generate(s,m,[1.3,1.8,1.])['instances'],[])

    def test_terrain_normal_tracks_slope(self):
        s=scene();s['terrain']['heights_m']=np.tile(np.linspace(-20,20,201),201).tolist()
        r=generate(s,mask(),[1.3,1.8,1.]);self.assertTrue(r['instances'])
        expected=np.array([-.2,0,1]);expected/=np.linalg.norm(expected)
        for item in r['instances']:np.testing.assert_allclose(item['normal_enu'],expected,atol=1e-12)

    def test_local_colour_is_linearized_and_source_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'image.png';Image.fromarray(np.full((200,200,3),[180,190,175],np.uint8)).save(path)
            s=scene();s['terrain'].update(imagery_file='image.png',imagery_source={'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            layer=generate(s,mask(),[1.3,1.8,1.]);tint_from_imagery(s,layer,Path(directory))
            expected=((np.array([180,190,175])/255+.055)/1.055)**2.4
            for item in layer['instances']:np.testing.assert_allclose(item['tint_linear_rgb'],expected)
            s['terrain']['imagery_source']['sha256']='bad'
            with self.assertRaisesRegex(ValueError,'hash mismatch'):tint_from_imagery(s,layer,Path(directory))

if __name__=='__main__':unittest.main()
