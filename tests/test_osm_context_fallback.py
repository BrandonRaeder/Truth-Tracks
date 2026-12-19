import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from osm_context_fallback import merge_xml

class OSMFallbackTests(unittest.TestCase):
    def test_relations_and_split_response_nodes(self):
        first=b'<osm><node id="1" lat="1" lon="2"/><way id="10" version="1"><nd ref="1"/><nd ref="2"/><tag k="building" v="yes"/></way><relation id="20"><member type="way" ref="10" role="outer"/><tag k="building" v="yes"/><tag k="type" v="multipolygon"/></relation></osm>'
        second=b'<osm><node id="2" lat="3" lon="4"/><way id="10" version="2"><nd ref="2"/><nd ref="1"/><tag k="building" v="yes"/></way></osm>'
        result=merge_xml([first,second]);self.assertEqual(len(result['elements']),2)
        relation,way=result['elements'];self.assertEqual(way['geometry'][0],{'lat':3.,'lon':4.})
        self.assertEqual(relation['members'][0]['geometry'],way['geometry'])
    def test_missing_required_way_nodes_rejected(self):
        with self.assertRaises(ValueError):merge_xml([b'<osm><way id="1"><nd ref="4"/><tag k="highway" v="residential"/></way></osm>'])

if __name__=='__main__':unittest.main()
