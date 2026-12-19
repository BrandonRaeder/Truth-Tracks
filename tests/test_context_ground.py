import copy
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_context_ground import prepare,mask_spacing,unsupported_pixels
from prepare_location import preparation_steps


class ContextGroundTests(unittest.TestCase):
    def test_mask_budget_noninteger_and_large_extents(self):
        for radius in (1,625.23,976.091844207723,1000,1257.123,1536,2000,5000):
            spacing=mask_spacing(radius)
            self.assertLessEqual(math.ceil(2*radius/spacing),1536)
            self.assertGreater(spacing,1)
        for invalid in (0,-1,math.nan,math.inf,5001):
            with self.assertRaises(ValueError):mask_spacing(invalid)

    def test_missing_land_rejects_gradient_neighbourhood(self):
        missing=np.zeros((11,11),bool);missing[5,5]=True
        result=unsupported_pixels(missing,(20,20))
        self.assertTrue(result[8:12,8:12].all())
        self.assertFalse(result[:2,:2].any())
        self.assertTrue(unsupported_pixels(np.ones((3,3),bool),(8,7)).all())
        self.assertFalse(unsupported_pixels(np.zeros((3,3),bool),(8,7)).any())

    def test_no_features_preserves_scene_and_no_file_access(self):
        scene={'surroundings':{'radius_m':10000},'terrain':{'heights_m':[1,2]}}
        before=copy.deepcopy(scene)
        with patch('prepare_context_ground.verified') as read:
            result=prepare(scene);read.assert_not_called()
        self.assertEqual(result,before);self.assertEqual(scene,before)
        result['terrain']['heights_m'][0]=99
        self.assertEqual(scene,before)

    def test_changed_feature_bytes_fail_before_classification(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'features.json').write_text('{}')
            scene={'surroundings':{'features':{'file':'features.json','sha256':'0'*64}}}
            before=copy.deepcopy(scene)
            with patch('prepare_context_ground.ROOT',root),patch('prepare_context_ground.classify') as classify:
                with self.assertRaisesRegex(ValueError,'hash mismatch'):prepare(scene)
                classify.assert_not_called()
            self.assertEqual(scene,before)

    def test_gps_ground_runs_after_features(self):
        for features in (0,2):
            args=SimpleNamespace(name='test',latitude=39.7,longitude=-105.,radius=300,cache_gib=2,
                context_radius_km=10,feature_radius_km=features,quality='native',tree_spacing=12,
                utc='2026-06-20T18:00:00Z',image_size=1024)
            names=[command[0] for _,command in preparation_steps(args,Path('staging.json'),Path('catalog.json'))]
            if features:self.assertLess(names.index('prepare_context_features_v2.py'),names.index('prepare_context_ground.py'))
            else:self.assertNotIn('prepare_context_ground.py',names)


if __name__=='__main__':unittest.main()
