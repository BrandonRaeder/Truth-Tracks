import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_urban_lighting import supplement

class UrbanLightingTests(unittest.TestCase):
    def scene(self):
        return {'terrain':{'west_m':-120,'east_m':120,'south_m':-120,'north_m':120},'buildings':[],'roads':[{'id':'r1','points':[[-100,0],[100,0]],'width_m':8,'tags':{'highway':'residential','lit':'yes'}}],'street_lighting':{'fixtures':[]}}
    def test_repeatable_and_mapped_exclusion(self):
        s=self.scene();mapped={'id':'mapped','position':[-84,6.2,0]};s['street_lighting']['fixtures']=[mapped]
        a=supplement(copy.deepcopy(s));self.assertEqual(a,supplement(copy.deepcopy(s)))
        self.assertEqual(a['fixtures'][0],mapped);self.assertGreater(a['inferred_fixtures'],0)
        for f in a['fixtures'][1:]:self.assertGreaterEqual((f['position'][0]+84)**2+(f['position'][1]-6.2)**2,24**2)
    def test_unknown_empty_rural_and_explicit_unlit(self):
        for tags in ({'highway':'residential'},{'highway':'residential','lit':'no'},{'highway':'residential','lit':'yes','bridge':'yes'},{'highway':'residential','lit':'yes','tunnel':'yes'}):
            s=self.scene();s['roads'][0]['tags']=tags;self.assertEqual(supplement(s)['inferred_fixtures'],0)
    def test_water_and_building_exclusion(self):
        s=self.scene();ring=[[-110,-15],[110,-15],[110,15],[-110,15]]
        s['coastal_surface']={'water_regions':[{'exterior':ring,'holes':[]}]};self.assertEqual(supplement(s)['inferred_fixtures'],0)
        s.pop('coastal_surface');s['buildings']=[{'footprint':ring}];self.assertEqual(supplement(s)['inferred_fixtures'],0)
