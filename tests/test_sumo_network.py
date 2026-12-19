import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
if importlib.util.find_spec('sumolib'):
    from prepare_sumo_network import waiting_position_overrides

@unittest.skipUnless(importlib.util.find_spec('sumolib'),'Optional SUMO tools are not installed')
class JunctionEnvelopeTests(unittest.TestCase):
    def network(self,foe_y):
        return f'''<net>
        <edge id=":j_0" function="internal"><lane id=":j_0_0" shape="0,0 0,5"/></edge>
        <edge id=":j_1" function="internal"><lane id=":j_1_0" shape="-10,{foe_y} 10,{foe_y}"/></edge>
        <junction id="j"><request index="0" response="10" cont="1"/></junction>
        <connection from="a" to="b" fromLane="0" toLane="0" via=":j_0_0"/>
        <connection from="c" to="d" fromLane="0" toLane="0" via=":j_1_0"/>
        </net>'''
    def check(self,y,**kwargs):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'network.xml';p.write_text(self.network(y));return waiting_position_overrides(p,**kwargs)
    def test_waiting_body_blocks_priority_lane(self):
        result=self.check(4)
        self.assertEqual(len(result),1);self.assertEqual(result[0]['conflicting_priority_links'],[1])
        self.assertEqual(result[0]['connection']['from'],'a')
    def test_safe_waiting_position_is_unchanged(self):
        self.assertEqual(self.check(10),[])
    def test_vehicle_envelope_changes_result(self):
        self.assertEqual(self.check(1,car_length=2),[])
        self.assertEqual(len(self.check(1,car_length=4.4)),1)

if __name__=='__main__':unittest.main()
