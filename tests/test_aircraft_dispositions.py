import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from aircraft_dispositions import apply_to_queue,load,require_not_excluded


class DispositionTests(unittest.TestCase):
    def setUp(self):
        self.sha='b'*64
        self.row=dict(source_sha256=self.sha,decision='excluded',reason='Fictional aircraft with unresolved specific permission scope.',evidence=['reviewed notice'],reconsideration='Review permission terms.')
        self.dispositions={self.sha:self.row}

    def test_original_identity_survives_derivative_and_rename(self):
        with self.assertRaisesRegex(ValueError,'excluded'):
            require_not_excluded(dict(id='DifferentName',source={'sha256':'c'*64},original_source={'sha256':self.sha}),self.dispositions)
        with self.assertRaisesRegex(ValueError,'excluded'):
            require_not_excluded(dict(source={'sha256':self.sha}),self.dispositions)
        require_not_excluded(dict(source={'sha256':'a'*64}),self.dispositions)

    def test_queue_never_counts_excluded_as_integrated(self):
        rows=[dict(source={'sha256':self.sha},status='held_for_review',runtime_id=None),
              dict(source={'sha256':'a'*64},status='runtime_verified',runtime_id='Aircraft'),
              dict(source={'sha256':'c'*64},status='pending',runtime_id=None)]
        self.assertEqual(apply_to_queue(rows,self.dispositions),dict(runtime_verified=1,excluded=1,unresolved=1,accounted_for=2))
        self.assertEqual(rows[0]['status'],'excluded')
        rows[0]['runtime_id']='RenamedAircraft'
        with self.assertRaisesRegex(ValueError,'runtime registry'):apply_to_queue(rows,self.dispositions)
        with self.assertRaisesRegex(ValueError,'inventory'):apply_to_queue([],self.dispositions)

    def test_malformed_or_duplicate_decision_is_rejected(self):
        cases=[[self.row,self.row],[dict(self.row,source_sha256='short')],
               [dict(self.row,reason='')],[dict(self.row,evidence=[])],[dict(self.row,decision='approved')]]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'dispositions.json'
            for rows in cases:
                path.write_text(json.dumps(dict(schema_version=1,sources=rows)))
                with self.assertRaises(ValueError):load(path)

    def test_historical_batch_can_scope_counts_without_weakening_source_gate(self):
        rows=[dict(source={'sha256':'a'*64},status='pending',runtime_id=None)]
        self.assertEqual(apply_to_queue(rows,self.dispositions,require_all_dispositions=False)['unresolved'],1)
        with self.assertRaisesRegex(ValueError,'inventory'):apply_to_queue(rows,self.dispositions)
        with self.assertRaisesRegex(ValueError,'excluded'):
            require_not_excluded(dict(source={'sha256':self.sha}),self.dispositions)


if __name__=='__main__':unittest.main()
