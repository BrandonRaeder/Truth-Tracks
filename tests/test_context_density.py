import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from context_vegetation import outside_distance, retention, retain,budgeted_candidates
from generate_vegetation import generate
from PIL import Image


class ContextDensityTests(unittest.TestCase):
    def test_budget_thins_far_stands_without_removing_near_trees(self):
        near=[{'id':f'near_{i}','position':[100,0,0]} for i in range(10)]
        far=[{'id':f'far_{i}','position':[1000,0,0]} for i in range(1000)]
        selected,spacing=budgeted_candidates(near+far,[-100,-100,100,100],8,12,400,120)
        self.assertLessEqual(len(selected),120);self.assertGreater(spacing,12)
        self.assertTrue(all(t in selected for t in near))
        reverse,other=budgeted_candidates(list(reversed(near+far)),[-100,-100,100,100],8,12,400,120)
        self.assertEqual(spacing,other);self.assertEqual(selected,list(reversed(reverse)))
        with self.assertRaises(ValueError):budgeted_candidates(near,[-100,-100,100,100],8,12,400,5)

    def test_shared_grid_survives_extent_changes(self):
        scene = {'origin': {'latitude': 39.66, 'longitude': -105.87}, 'radius_m': 60,
                 'buildings': [], 'roads': [], 'landcover_raster': {
                     'west_m': -1000, 'east_m': 1000, 'south_m': -1000, 'north_m': 1000, 'source': {}}}
        classes = Image.new('L', (200, 200), 10)
        a = generate(scene, classes, seed=17, spacing=8)['instances']
        scene['radius_m'] = 120
        b = {t['id']: t for t in generate(scene, classes, seed=17, spacing=8)['instances']}
        self.assertTrue(a)
        self.assertTrue(all(t == b[t['id']] for t in a))

    def test_rectangular_boundary_and_corner_distance(self):
        bounds = [-100, -50, 100, 50]
        self.assertEqual(outside_distance(0, 0, bounds), 0)
        self.assertEqual(outside_distance(100, 50, bounds), 0)
        self.assertEqual(outside_distance(103, 54, bounds), 5)
        self.assertEqual(outside_distance(-103, -54, bounds), 5)

    def test_density_is_continuous_monotone_and_bounded(self):
        p = [retention(d, 8, 12, 400) for d in range(1001)]
        self.assertEqual(p[0], 1)
        self.assertAlmostEqual(p[400], 4 / 9)
        self.assertEqual(p[400], p[-1])
        self.assertTrue(all(a >= b for a, b in zip(p, p[1:])))
        self.assertLess(abs(p[1] - p[0]), 0.00002)
        self.assertLess(abs(p[400] - p[399]), 0.00002)
        self.assertEqual(retention(1000, 8, 8, 400), 1)

    def test_full_near_density_and_expected_far_budget(self):
        trees = [{'id': f'tree_{i}', 'position': [1000, 0, 0]} for i in range(20000)]
        far = [t['id'] for t in trees if retain(t, [-100, -100, 100, 100], 8, 12, 400)]
        reverse = [t['id'] for t in reversed(trees) if retain(t, [-100, -100, 100, 100], 8, 12, 400)]
        self.assertEqual(far, list(reversed(reverse)))
        self.assertLess(abs(len(far) / len(trees) - 4 / 9), 0.01)
        for t in trees:
            t['position'] = [100, 0, 0]
        self.assertTrue(all(retain(t, [-100, -100, 100, 100], 8, 12, 400) for t in trees))


if __name__ == '__main__':
    unittest.main()
