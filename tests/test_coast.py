import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from shapely.geometry import LineString, box, Point
from enrich_geography import classify_coast


class CoastTests(unittest.TestCase):
    def test_directed_coast_and_area_conservation(self):
        land, water, error = classify_coast(box(-10, -10, 10, 10), [LineString([(0, -20), (0, 20)])])
        self.assertIsNone(error)
        self.assertTrue(land[0].covers(Point(-5, 0)))
        self.assertTrue(water[0].covers(Point(5, 0)))
        self.assertAlmostEqual(sum(p.area for p in land + water), 400)

    def test_incomplete_coast_is_not_guessed(self):
        land, water, error = classify_coast(box(-10, -10, 10, 10), [LineString([(0, -5), (0, 5)])])
        self.assertTrue(error)
        self.assertFalse(land or water)
