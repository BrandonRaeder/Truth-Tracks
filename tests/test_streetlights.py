import hashlib
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_streetlights import generate

class StreetlightTests(unittest.TestCase):
    def fixture(self,payload):
        return {'source':{'raw_sha256':hashlib.sha256(payload).hexdigest()},'origin':{'latitude':0,'longitude':0},'terrain':{'west_m':-100,'east_m':100,'south_m':-100,'north_m':100},'roads':[{'points':[[-90,0,0],[90,0,0]]}],'buildings':[]}

    def test_mapped_positions_height_units_and_provenance(self):
        payload=b'<osm><node id="7" lat="0.0001" lon="0"><tag k="highway" v="street_lamp"/><tag k="height" v="30 ft"/></node></osm>'
        scene=self.fixture(payload);result=generate(scene,payload);lamp=result['fixtures'][0]
        self.assertEqual(lamp['id'],'osm_node_7');self.assertAlmostEqual(lamp['height_m'],9.144)
        self.assertAlmostEqual(lamp['position'][1],11.0574,places=3);self.assertEqual(lamp['arm_direction_enu'],[0.,-1.])
        self.assertEqual(lamp['height_source'],'osm');self.assertIn('inferred',lamp['photometry_source'])
        self.assertEqual(result,generate(scene,payload))

    def test_do_not_invent_lamps_on_unmapped_roads(self):
        payload=b'<osm/>';scene=self.fixture(payload);scene['roads'][0]['tags']={'lit':'yes'}
        self.assertEqual(generate(scene,payload)['fixtures'],[])

    def test_invalid_height_is_inferred_not_claimed_mapped(self):
        payload=b'<osm><node id="1" lat="0" lon="0"><tag k="highway" v="street_lamp"/><tag k="height" v="unknown"/></node></osm>'
        lamp=generate(self.fixture(payload),payload)['fixtures'][0]
        self.assertEqual(lamp['height_m'],8);self.assertEqual(lamp['height_source'],'inferred_8m')

    def test_bad_source_and_unsupported_placement(self):
        payload=json.dumps({'elements':[{'type':'node','id':1,'lat':.01,'lon':0,'tags':{'highway':'street_lamp'}},{'type':'node','id':2,'lat':0,'lon':0,'tags':{'highway':'street_lamp','lamp_mount':'wall'}}]}).encode()
        scene=self.fixture(payload);result=generate(scene,payload)
        self.assertEqual(result['fixtures'],[]);self.assertEqual(result['skipped']['outside_terrain'],1);self.assertEqual(result['skipped']['unsupported_mount'],1)
        with self.assertRaisesRegex(ValueError,'hash mismatch'):generate(scene,b'<osm/>')

    def test_building_overlap_is_reported(self):
        payload=b'<osm><node id="1" lat="0" lon="0"><tag k="highway" v="street_lamp"/></node></osm>'
        scene=self.fixture(payload);scene['buildings']=[{'footprint':[[-2,-2],[2,-2],[2,2],[-2,2]]}]
        result=generate(scene,payload);self.assertEqual(result['skipped']['inside_building'],1);self.assertEqual(result['fixtures'],[])
