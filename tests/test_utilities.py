import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_utilities import generate

class UtilityTests(unittest.TestCase):
    def fixture(self,tags=None):
        payload=json.dumps({'elements':[{'type':'node','id':i+1,'lat':.00015,'lon':x,'tags':{'power':'pole','height':'10'}} for i,x in enumerate([-.0004,0,.0004])]+[{'type':'way','id':4,'nodes':[1,2,3],'tags':tags or {'power':'minor_line'}}]}).encode()
        scene={'origin':{'latitude':0,'longitude':0},'source':{'raw_sha256':hashlib.sha256(payload).hexdigest()},'terrain':{'west_m':-150,'east_m':150,'south_m':-150,'north_m':150,'width':3,'height':3,'heights_m':[0]*9},'roads':[{'id':'road','points':[[-140,0],[140,0]],'width_m':8,'tags':{'highway':'residential'}}],'buildings':[]}
        return scene,payload
    def test_topology_and_provenance(self):
        scene,payload=self.fixture();result=generate(scene,payload,False)
        self.assertEqual(len(result['poles']),3);self.assertEqual(len(result['spans']),2)
        self.assertEqual({(s['a'],s['b']) for s in result['spans']},{('osm_node_1','osm_node_2'),('osm_node_2','osm_node_3')})
        self.assertTrue(all(s['minimum_sampled_clearance_m']>6.5 for s in result['spans']))
        self.assertEqual(result,generate(copy.deepcopy(scene),payload,False))
    def test_buried_and_unmapped_neighbours_are_not_connected(self):
        for tags in [{'power':'cable'},{'power':'minor_line','location':'underground'},{'power':'line'}]:
            scene,payload=self.fixture(tags);self.assertEqual(generate(scene,payload,True)['spans'],[])
    def test_building_and_terrain_obstacles_block_wires(self):
        scene,payload=self.fixture();scene['buildings']=[{'footprint':[[-24,10],[-20,10],[-20,23],[-24,23]]}]
        result=generate(scene,payload,False);self.assertEqual(len(result['spans']),1)
        self.assertEqual(result['skipped']['span_building_or_water'],1)
        scene,payload=self.fixture();scene['terrain'].update(width=61,height=61,heights_m=[0]*3721)
        # A narrow hill between supports must not pass merely because endpoint
        # heights are safe. Grid row/column locate ENU(-25,15).
        scene['terrain']['heights_m'][27*61+25]=20
        result=generate(scene,payload,False)
        self.assertEqual(result['skipped']['terrain_clearance'],1)
    def test_inference_requires_evidence_and_preserves_mapped_nodes(self):
        scene,payload=self.fixture({'highway':'path'});result=generate(scene,payload,True)
        mapped=[p for p in result['poles'] if p['id'].startswith('osm_')];self.assertEqual(len(mapped),3)
        self.assertTrue(all('inferred' in s['source'] for s in result['spans']))
        raw=json.dumps({'elements':[]}).encode();scene['source']['raw_sha256']=hashlib.sha256(raw).hexdigest()
        self.assertEqual(generate(scene,raw,True)['poles'],[])
    def test_tampered_source_rejected(self):
        scene,payload=self.fixture()
        with self.assertRaises(ValueError):generate(scene,payload+b' ')
