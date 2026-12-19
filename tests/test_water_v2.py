import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from shapely.geometry import LineString, box, Point
from prepare_water_v2 import classify_marine


def island(cx, cy, r, n=7):
    import math
    # OSM islands are counter-clockwise (land on the left of the directed way).
    pts = [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    return LineString(pts + pts[:1])


class MarineVoteTests(unittest.TestCase):
    def test_archipelago_sea_is_water(self):
        # Many islands without any coastline crossing the domain edge: the nearest-vertex rule can mislabel the sea.
        lines = [island(x, y, 3) for x in (-30, -10, 10, 30) for y in (-25, 0, 25)]
        land, water = classify_marine(box(-50, -50, 50, 50), lines)
        self.assertTrue(water.covers(Point(-45, -45)) and water.covers(Point(0, 12)))
        self.assertTrue(land.covers(Point(10, 0)) and not water.covers(Point(10, 0)))
        self.assertAlmostEqual(land.area + water.area, 10000, places=3)

    def test_mainland_side(self):
        land, water = classify_marine(box(-10, -10, 10, 10), [LineString([(0, -20), (0, 20)])])
        self.assertTrue(land.covers(Point(-5, 0)) and water.covers(Point(5, 0)))


if __name__ == '__main__':
    unittest.main()
