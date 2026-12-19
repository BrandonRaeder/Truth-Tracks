import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import unittest
from geometry import clean_ring, triangulate, cross
from prepare_scene import local_point, speed, number, from_xml

class GeometryTests(unittest.TestCase):
    def test_concave_area_preserved(self):
        ring=clean_ring([[0,0],[6,0],[6,2],[2,2],[2,6],[0,6],[0,0]])
        t=triangulate(ring)
        self.assertEqual(len(t),12)
        self.assertAlmostEqual(sum(cross(ring[t[i]],ring[t[i+1]],ring[t[i+2]])/2 for i in range(0,len(t),3)),20)
    def test_clockwise_collinear_duplicates(self):
        r=clean_ring([[0,0],[0,2],[2,2],[2,2],[2,1],[2,0],[0,0]])
        self.assertEqual(len(r),4)
        self.assertEqual(len(triangulate(r)),6)
    def test_wgs84_sign_scale(self):
        self.assertEqual(local_point(40,-105,40,-105),[0,0,0])
        east=local_point(40,-104.999,40,-105)
        north=local_point(40.001,-105,40,-105)
        self.assertAlmostEqual(east[0],85.394,places=2)
        self.assertAlmostEqual(north[1],111.035,places=2)
    def test_units(self):
        self.assertAlmostEqual(speed({'maxspeed':'25 mph'}),11.176)
        self.assertAlmostEqual(speed({'maxspeed':'36'}),10)
        self.assertAlmostEqual(number('10 ft',0),3.048)
        self.assertEqual(speed({'highway':'service','maxspeed':'signals'}),5.36)
    def test_xml_geometry(self):
        raw=from_xml(b'<osm><node id="1" lat="40" lon="-105"/><node id="2" lat="41" lon="-105"/><way id="3"><nd ref="1"/><nd ref="2"/><tag k="highway" v="service"/></way></osm>')
        self.assertEqual(len(raw['elements'][0]['geometry']),2)

if __name__=='__main__':unittest.main()
