from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from ground_imagery_transients import GLINT, INVALID, SHADOW, VEHICLE, transient_mask


class TransientMaskTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((40, 40, 3), (150, 145, 135), dtype=np.uint8)  # neutral pavement

    def test_clean_pavement_unflagged(self):
        self.assertEqual(int(transient_mask(self.rgb).sum()), 0)

    def test_blue_baked_shadow(self):
        self.rgb[5:15, 5:15] = (40, 60, 80)
        flags = transient_mask(self.rgb)
        self.assertTrue((flags[5:15, 5:15] & SHADOW).all())
        self.assertFalse((flags[20:, 20:] & SHADOW).any())

    def test_small_red_car_flagged_but_large_red_field_not(self):
        self.rgb[20:23, 20:28] = (200, 30, 30)  # 3 x 8 texels ~ 1.8 x 4.8 m
        self.rgb[0:40, 30:40] = (200, 40, 40)  # large saturated area (e.g. running track)
        flags = transient_mask(self.rgb)
        self.assertTrue((flags[20:23, 20:28] & VEHICLE).all())
        self.assertFalse((flags[:, 31:] & VEHICLE).any())

    def test_glint_and_invalid(self):
        self.rgb[0:2, 0:2] = 255
        valid = np.ones(self.rgb.shape[:2], dtype=bool); valid[39, 39] = False
        flags = transient_mask(self.rgb, valid=valid)
        self.assertTrue((flags[0:2, 0:2] & GLINT).all())
        self.assertTrue(flags[39, 39] & INVALID)

    def test_nir_vegetation_not_vehicle(self):
        self.rgb[10:12, 10:14] = (40, 140, 30)
        nir = np.full(self.rgb.shape[:2], 60, dtype=np.uint8); nir[10:12, 10:14] = 200
        self.assertFalse((transient_mask(self.rgb, nir)[10:12, 10:14] & VEHICLE).any())

    def test_rejects_non_rgb(self):
        with self.assertRaises(ValueError):
            transient_mask(np.zeros((4, 4)))


if __name__ == '__main__':
    unittest.main()
