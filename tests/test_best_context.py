import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from prepare_elevation_collar import choose_spacing, blend_heights, CollarUnsupported
from prepare_best_context import upgrade
from prepare_location import preparation_steps
from prepare_rasters import SERVICES


class BestContextTests(unittest.TestCase):
    def scene(self):
        return {'terrain': {'dem_source': {'provider': SERVICES['dem']}},
                'surroundings': {'core_bounds_m': [-375, -375, 375, 375], 'meshes': {'land': {'file': 'unchanged'}}}}

    def test_budget_selects_finer_mesh_when_it_fits(self):
        self.assertEqual(choose_spacing(1920**2 - 750**2, 115104, 1.01), 2)
        self.assertEqual(choose_spacing(2400**2 - 1250**2, 12320, 1.24), 3)
        self.assertEqual(choose_spacing(100000, 1000, 4.2), 5)
        with self.assertRaises(CollarUnsupported):
            choose_spacing(100000, 949999, 1)

    def test_old_support_required_only_where_it_contributes(self):
        np.testing.assert_allclose(blend_heights(np.array([np.nan, 2., 2.]), np.array([8., 8., 8.]), np.array([1., .5, 0.])), [8, 5, 2])
        with self.assertRaises(ValueError):
            blend_heights(np.array([np.nan]), np.array([8.]), np.array([.99]))

    def test_preview_and_unknown_provider_do_not_download(self):
        for preview in (True, False):
            scene = self.scene()
            if not preview:
                scene['terrain']['dem_source']['provider'] = 'global baseline'
            original = copy.deepcopy(scene)
            with patch('prepare_best_context.acquire') as fetch:
                result = upgrade(scene, quality='preview' if preview else 'native')
                fetch.assert_not_called()
            self.assertEqual(scene, original)
            status = result['surroundings'].pop('fine_elevation_status')
            self.assertEqual(status['status'], 'retained')
            self.assertEqual(result, original)

    def test_unsupported_coast_is_recorded_before_acquisition(self):
        scene = self.scene()
        with patch('prepare_best_context.read_mesh', return_value=(None, None)), \
             patch('prepare_best_context.collar_domain', side_effect=CollarUnsupported('shore')), \
             patch('prepare_best_context.acquire') as fetch:
            result = upgrade(scene)
            fetch.assert_not_called()
        self.assertEqual(result['surroundings']['fine_elevation_status']['code'], 'constrained_boundary_pending')

    def test_invalid_mesh_propagates_and_preserves_input(self):
        scene = self.scene()
        original = copy.deepcopy(scene)
        with patch('prepare_best_context.read_mesh', return_value=(None, None)), \
             patch('prepare_best_context.collar_domain'), \
             patch('prepare_best_context.prepare', side_effect=ValueError('invalid geometry')):
            with self.assertRaisesRegex(ValueError, 'invalid geometry'):
                upgrade(scene, source={'verified': True})
        self.assertEqual(scene, original)

    def test_gps_stage_precedes_feature_anchors_even_when_features_off(self):
        for features in (0, 2):
            args = SimpleNamespace(name='test', latitude=39.7, longitude=-105., radius=300, cache_gib=2,
                context_radius_km=10, feature_radius_km=features, quality='native', tree_spacing=12,
                utc='2026-06-20T18:00:00Z', image_size=1024)
            steps = preparation_steps(args, Path('staging.json'), Path('catalog.json'))
            names = [command[0] for _, command in steps]
            self.assertLess(names.index('prepare_surroundings_v2.py'), names.index('prepare_best_context.py'))
            if features:
                self.assertLess(names.index('prepare_best_context.py'), names.index('prepare_context_features_v2.py'))
            else:
                self.assertNotIn('prepare_context_features.py', names)


if __name__ == '__main__':
    unittest.main()
