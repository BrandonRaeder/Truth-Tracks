import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from landscape_height_encoding import height_scale, quantize

class LandscapeHeightEncodingTests(unittest.TestCase):
    def test_low_relief_retains_previous_encoding(self):
        values=np.linspace(-254.9,254.9,1001)
        self.assertEqual(height_scale(values),100)
        np.testing.assert_array_equal(quantize(values,100),np.floor(32768+values*128+.5)/128-256)

    def test_mountains_preserve_height_within_half_quantum(self):
        for extent in (255,511,1800,9000):
            values=np.linspace(-extent,extent,10001)
            scale=height_scale(values)
            self.assertLessEqual(float(np.max(abs(quantize(values,scale)-values))),scale/25600+1e-9)
            self.assertEqual(float(quantize([0],scale)[0]),0)

    def test_reject_invalid_input_and_overflow(self):
        for values in ([],[float('nan')],[float('inf')]):
            with self.assertRaises(ValueError):height_scale(values)
        with self.assertRaises(ValueError):quantize([500],100)
