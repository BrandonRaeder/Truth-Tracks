import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from create_propeller_batch_recipes import select_objects


class SourceExclusionTests(unittest.TestCase):
    def setUp(self):
        self.source={'objects':[dict(name='wing',source_layers=[0],geometry_finite=True),
                                dict(name='damaged',source_layers=[0],geometry_finite=False),
                                dict(name='instrument',source_layers=[2],geometry_finite=False)]}

    def test_corrupt_selected_mesh_requires_named_disposition(self):
        with self.assertRaises(AssertionError):select_objects(self.source,dict(layers=[0]))
        objects,omitted=select_objects(self.source,dict(layers=[0],excluded_objects={'damaged':'Replaced by documented derived reconstruction.'}))
        self.assertEqual([o['name'] for o in objects],['wing'])
        self.assertEqual(omitted,[dict(name='damaged',reason='Replaced by documented derived reconstruction.',geometry_finite=False)])

    def test_stale_or_empty_exclusion_is_rejected(self):
        for exclusions in [{'missing':'Explicit but stale source name.'},{'damaged':''},{'damaged':'ok'}]:
            with self.subTest(exclusions=exclusions),self.assertRaises(AssertionError):
                select_objects(self.source,dict(layers=[0],excluded_objects=exclusions))

    def test_unselected_instrument_is_not_silently_claimed_as_repaired(self):
        with self.assertRaises(AssertionError):
            select_objects(self.source,dict(layers=[0],excluded_objects={'damaged':'Documented reconstruction.','instrument':'Not in selected geometry.'}))
