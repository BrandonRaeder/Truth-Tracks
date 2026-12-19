"""Shape labels v1 (tools/shape_labels_v1.py): RLE, rasteriser, polygons, water clipping and SAR geometry."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import shape_labels_v1 as sl  # noqa: E402


class ShapeLabelsTest(unittest.TestCase):
    def test_rle_round_trip(self):
        rng = np.random.default_rng(3)
        for shape in ((1, 1), (7, 5), (64, 48)):
            m = rng.random(shape) > 0.6
            m[0, 0] = bool(rng.integers(2))
            r = sl.rle_encode(m)
            self.assertEqual(r['size'], list(shape))
            np.testing.assert_array_equal(sl.rle_decode(r), m)

    def test_rle_matches_pycocotools_reference(self):
        # pycocotools.mask.encode: [[0,1],[1,1]] (column-major runs 1,3) -> b'13' (checked against pycocotools 2.0)
        self.assertEqual(sl.rle_encode(np.array([[0, 1], [1, 1]], bool))['counts'], '13')

    def test_raster_square_and_polygon(self):
        xy = np.array([[2.0, 2.0], [10.0, 2.0], [10.0, 8.0], [2.0, 8.0]])
        tris = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
        m = np.zeros((12, 14), np.uint8)
        sl.raster_triangles(xy, tris, 12, 14, m)
        self.assertEqual(int(m.sum()), 8 * 6)   # pixel centres strictly inside / on the edge
        parts = sl.mask_polygons(m)
        self.assertEqual(len(parts), 1)
        ext = np.array(parts[0]['exterior'])
        self.assertEqual((ext.min(0).tolist(), ext.max(0).tolist()), ([2.0, 2.0], [10.0, 8.0]))

    def test_ground_outline_l_shape(self):
        # L-shaped plan (not convex): area 3 m2 survives (a convex hull would give 3.5)
        xy = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], float)
        tris = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]], np.int64)
        parts, area = sl.ground_outline(xy, tris, res=0.05)
        self.assertAlmostEqual(area, 3.0, delta=0.05)
        self.assertEqual(len(parts), 1)

    def test_clip_above_water(self):
        v = np.array([[0, 0, -1.0], [1, 0, 1.0], [0, 1, 1.0]])
        t = np.array([[0, 1, 2]], np.int64)
        cv, ct = sl.clip_above(v, t, 0.0)
        self.assertTrue((cv[np.unique(ct)][:, 2] >= -1e-12).all())
        self.assertEqual(len(ct), 2)   # the quad above the water

    def test_sar_layover_toward_radar_and_shadow_away(self):
        el = np.radians(35)
        S = np.array([-550e3 / np.tan(el), 0, 550e3])   # radar to the west, moving north
        V = np.array([0, 7600.0, 0])
        p = np.array([[0, 0, 0.0], [0, 0, 10.0]])
        g = sl.sar_ground(p, S, V, 0.0)
        self.assertAlmostEqual(g[0, 0], 0.0, places=3)
        self.assertAlmostEqual(g[1, 0], -10 * np.tan(el), delta=0.05)   # layover = h tan(elevation), toward the radar
        self.assertAlmostEqual(g[1, 1], 0.0, places=3)
        los = (S - p[0]) / np.linalg.norm(S - p[0])
        sh = sl.los_project(p, los, 0.0)
        self.assertAlmostEqual(sh[1, 0], 10 / np.tan(el), delta=0.05)   # shadow tip = h / tan(elevation), away


if __name__ == '__main__':
    unittest.main()
