import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import unittest
from prepare_traffic import policy,tagged_speed,prepare

class TrafficPolicyTests(unittest.TestCase):
    def test_explicit_direction_and_units(self):
        tags={'highway':'primary','maxspeed':'50 mph','maxspeed:backward':'30'}
        self.assertAlmostEqual(policy(tags,True)['desired_speed_mps'],22.352)
        self.assertAlmostEqual(policy(tags,False,True)['desired_speed_mps'],8.333333)
        self.assertAlmostEqual(tagged_speed('60;40'),40/3.6)
        self.assertIsNone(tagged_speed('signals'))
    def test_inferred_location_and_surface(self):
        self.assertLess(policy({'highway':'primary'},True)['desired_speed_mps'],policy({'highway':'primary'},False)['desired_speed_mps'])
        self.assertEqual(policy({'maxspeed':'80','surface':'gravel'},False)['desired_speed_mps'],8.33)
        self.assertIsNone(policy({'highway':'primary'},True)['mapped_limit_mps'])
    def test_reverse_oneway(self):
        tags={'oneway':'-1','maxspeed:forward':'20','maxspeed:backward':'40'}
        self.assertAlmostEqual(policy(tags,True)['desired_speed_mps'],11.111111)
    def test_roundabout_and_explicit_exception(self):
        scene={'buildings':[],'roads':[{'points':[[0,0,0],[30,0,0]],'tags':{'junction':'roundabout'}},{'points':[[0,0,0],[30,0,0]],'tags':{'highway':'motorway','oneway':'no'}}]}
        prepare(scene)
        self.assertTrue(scene['roads'][0]['oneway']);self.assertFalse(scene['roads'][1]['oneway'])

if __name__=='__main__':unittest.main()
