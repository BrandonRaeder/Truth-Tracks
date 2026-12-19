import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from source_collections import validate,require_member,require_runtime_admission
from refresh_aircraft_download_queue import apply_runtime_evidence
from aircraft_dispositions import apply_to_queue


def collection():
    return dict(id='SourcePack',source=dict(sha256='a'*64),source_objects=['A','B','C'],members=[
        dict(key='First',runtime_id='AircraftA',objects=['A'],decision='eligible_for_preparation'),
        dict(key='Second',runtime_id='AircraftB',objects=['B','C'],decision='pending_review')])


class SourceCollectionTests(unittest.TestCase):
    def test_member_inventory_must_be_disjoint_and_complete(self):
        validate(dict(schema_version=1,collections=[collection()]))
        for change in ('overlap','missing','duplicate_id','duplicate_key'):
            c=collection()
            if change=='overlap':c['members'][1]['objects'].append('A')
            if change=='missing':c['members'][1]['objects'].remove('C')
            if change=='duplicate_id':c['members'][1]['runtime_id']='AircraftA'
            if change=='duplicate_key':c['members'][1]['key']='First'
            with self.assertRaises(ValueError,msg=change):validate(dict(schema_version=1,collections=[c]))

    def test_recipe_requires_exact_member_and_reviewed_eligibility(self):
        plans=validate(dict(schema_version=1,collections=[collection()]))
        recipe=dict(id='AircraftA',original_source=dict(sha256='a'*64),source_collection=dict(id='SourcePack',member_key='First'),components=[dict(objects=['A'])])
        self.assertEqual(require_member(recipe,plans)['key'],'First')
        for mutation in ('binding','id','objects','pending'):
            r=copy.deepcopy(recipe)
            if mutation=='binding':r.pop('source_collection')
            if mutation=='id':r['id']='Other'
            if mutation=='objects':r['components'][0]['objects']=['A','B']
            if mutation=='pending':r.update(id='AircraftB',source_collection=dict(id='SourcePack',member_key='Second'),components=[dict(objects=['B','C'])])
            with self.assertRaises(ValueError,msg=mutation):require_member(r,plans)

    def test_partial_pack_never_counts_as_a_completed_source(self):
        c=collection();plans={'a'*64:c};rows=[dict(source=dict(sha256='a'*64),status='pending',runtime_id=None)]
        apply_runtime_evidence(rows,{'a'*64:['AircraftA']},{'AircraftA'},plans)
        self.assertEqual(rows[0]['status'],'partially_runtime_verified')
        self.assertEqual(apply_to_queue(rows,{})['runtime_verified'],0)
        apply_runtime_evidence(rows,{'a'*64:['AircraftA','AircraftB']},{'AircraftA'},plans)
        self.assertEqual(rows[0]['status'],'partially_runtime_verified')
        self.assertEqual(rows[0]['variants'][1]['status'],'registered_pending_runtime_review')
        apply_runtime_evidence(rows,{'a'*64:['AircraftA','AircraftB']},{'AircraftA','AircraftB'},plans)
        self.assertEqual(rows[0]['status'],'runtime_verified')
        self.assertEqual(apply_to_queue(rows,{})['runtime_verified'],1)
        self.assertEqual(len(rows[0]['runtime_ids']),2)

    def test_multi_model_source_without_plan_or_with_unknown_id_is_rejected(self):
        rows=[dict(source=dict(sha256='a'*64),status='pending',runtime_id=None)]
        with self.assertRaises(ValueError):apply_runtime_evidence(rows,{'a'*64:['AircraftA','AircraftB']},{'AircraftA','AircraftB'})
        with self.assertRaises(ValueError):apply_runtime_evidence(rows,{'a'*64:['Other']},{'Other'},{'a'*64:collection()})

    def test_exclusion_cannot_be_bypassed_by_multiple_runtime_ids(self):
        rows=[dict(source=dict(sha256='a'*64),status='pending',runtime_id=None,runtime_ids=['AircraftA','AircraftB'])]
        with self.assertRaisesRegex(ValueError,'runtime registry'):apply_to_queue(rows,{'a'*64:dict(reason='User excluded this original source.')})

    def test_removed_registration_does_not_survive_from_historical_queue(self):
        rows=[dict(source=dict(sha256='a'*64),status='runtime_verified',runtime_id='Old')]
        apply_runtime_evidence(rows,{}, {'Old'})
        self.assertEqual(rows[0]['status'],'pending_review')
        self.assertEqual(apply_to_queue(rows,{})['runtime_verified'],0)

    def test_review_only_metric_stage_cannot_enter_runtime(self):
        require_runtime_admission({})
        require_runtime_admission(dict(runtime_admission_allowed=True))
        for value in (False,0,1,'yes',None):
            with self.assertRaises(ValueError):require_runtime_admission(dict(runtime_admission_allowed=value))


if __name__=='__main__':unittest.main()
