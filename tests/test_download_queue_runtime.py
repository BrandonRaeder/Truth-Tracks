import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from refresh_aircraft_download_queue import apply_runtime_evidence
from aircraft_dispositions import apply_to_queue


class DownloadQueueRuntimeTests(unittest.TestCase):
    def test_registered_model_stays_unresolved_until_review_is_published(self):
        rows=[dict(source=dict(sha256='a'*64),status='component_review_pending',runtime_id=None)]
        apply_runtime_evidence(rows,{'a'*64:'Aircraft'},set())
        self.assertEqual(apply_to_queue(rows,{})['runtime_verified'],0)
        self.assertEqual(rows[0]['status'],'registered_pending_runtime_review')
        apply_runtime_evidence(rows,{'a'*64:'Aircraft'},{'Aircraft'})
        self.assertEqual(apply_to_queue(rows,{})['runtime_verified'],1)

    def test_excluded_registered_source_remains_an_error(self):
        row=dict(source=dict(sha256='b'*64),status='excluded',runtime_id=None)
        apply_runtime_evidence([row],{'b'*64:'RenamedModel'},{'RenamedModel'})
        decision=dict(reason='User excluded this source from integration.',evidence=['policy'],reconsideration='Explicit user change')
        with self.assertRaisesRegex(ValueError,'runtime registry'):
            apply_to_queue([row],{'b'*64:decision})
