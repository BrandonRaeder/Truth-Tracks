import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from shapely.geometry import box,mapping,Point,Polygon
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import wetlands as wet

class WetlandTests(unittest.TestCase):
    def test_identity_pages_reject_missing_or_duplicate_features(self):
        metadata=dict(supportsAdvancedQueries=True,fields=[dict(name='OBJECTID',type='esriFieldTypeOID')])
        class Requests:
            def __init__(self,ids):self.ids=ids;self.calls=0
            def json(self,*args,**kwargs):
                self.calls+=1
                if self.calls==1:return metadata
                if self.calls==2:return dict(objectIds=[1,2])
                return dict(type='FeatureCollection',features=[dict(properties=dict(OBJECTID=i)) for i in self.ids])
        for ids in ([1],[1,1]):
            with self.assertRaisesRegex(wet.Unavailable,'missing/duplicating'):wet.features(Requests(ids),'endpoint',[0,0,1,1],['OBJECTID'])
        records,audit=wet.features(Requests([1,2]),'endpoint',[0,0,1,1],['OBJECTID'])
        self.assertEqual(len(records),2);self.assertTrue(audit['all_ids_received'])

    def test_holes_project_date_ambiguity_and_cold_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/'data.json'
            forest=Polygon([[-10,-10],[10,-10],[10,10],[-10,10]],[[[-2,-2],[2,-2],[2,2],[-2,2]]])
            definition=dict(SYSTEM='P',CLASS='FO',SUBCLASS='2',SPLIT_CLASS='')
            content=dict(schema_version=1,latitude=26,longitude=-81,polygons=[dict(code='PFO2C',geometry=mapping(forest))],definitions={'PFO2C':definition},projects=[dict(geometry=mapping(box(-20,-20,20,20)),properties=dict(OBJECTID=year,IMAGE_YR=year)) for year in (1973,2010)])
            payload=json.dumps(content).encode();path.write_bytes(payload)
            spec=dict(file='data.json',sha256=hashlib.sha256(payload).hexdigest())
            with patch.object(wet,'ROOT',root):sampler=wet.Sampler(spec,dict(latitude=26,longitude=-81))
            self.assertIsNone(sampler.at(0,0))
            value=sampler.at(5,5);self.assertEqual(value['project_image_year_candidates'],[1973,2010])
            self.assertEqual(value['current_water_state'],'unknown')
            self.assertTrue(wet.warm_needleleaf_form(value,'humid_tropical'))
            self.assertFalse(wet.warm_needleleaf_form(value,'boreal'))
            value['definition']={**definition,'SPLIT_CLASS':'EM'}
            self.assertFalse(wet.warm_needleleaf_form(value,'humid_tropical'))
            self.assertTrue(wet.warm_needleleaf_form(value,'humid_tropical',tree_cover_supported=True))
            value['definition']={**definition,'SPLIT_CLASS':'FO'}
            self.assertFalse(wet.warm_needleleaf_form(value,'humid_tropical',tree_cover_supported=True))
            with patch.object(wet,'ROOT',root):
                with self.assertRaisesRegex(ValueError,'coordinate'):wet.Sampler(spec,dict(latitude=27,longitude=-81))
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'identity'):wet.Sampler(spec,dict(latitude=26,longitude=-81))

    def test_local_clip_does_not_repair_distant_invalid_ring(self):
        # Invalid spike is outside the used rectangle; the local square remains
        # well defined. Preserve the source error in audit rather than editing it.
        polygon=Polygon([[-2,-2],[2,-2],[2,2],[3,2],[3,3],[3,2],[2,2],[-2,2]])
        self.assertFalse(polygon.is_valid)
        feature=dict(geometry=mapping(polygon))
        clipped,audit=wet.clipped(feature,[-.001,-.001,.001,.001],0,0,100)
        self.assertTrue(clipped.is_valid);self.assertFalse(audit['original_valid']);self.assertFalse(audit['local_repair'])
        self.assertTrue(clipped.covers(Point(0,0)))

    def test_conflicting_overlap_does_not_choose_an_arbitrary_leaf_type(self):
        value=dict(codes=['PFO2C','PEM1C'],definition=None,current_water_state='unknown')
        self.assertFalse(wet.warm_needleleaf_form(value,'humid_tropical'))
        self.assertFalse(wet.plausible(28,-16))

if __name__=='__main__':unittest.main()
