import math
import unittest

import numpy as np

from tools.rotor_geometry import swept_bounds


class RotorGeometryTests(unittest.TestCase):
    def test_phased_two_blade_width_is_not_diameter(self):
        p = [[-5., -.1, 2.], [5., .1, 2.], [0., 0., 2.]]
        result = swept_bounds(p, [0, 0, 1], [0, 0, 0])
        self.assertAlmostEqual(result['static_dimensions'][1], .2)
        self.assertAlmostEqual(result['swept_diameter'], 2*math.hypot(5., .1))
        self.assertAlmostEqual(result['swept_dimensions'][2], 0.)

    def test_tilted_circle_extrema(self):
        axis = np.array([1., 0., 1.])/math.sqrt(2.)
        p = [[0., 3., 0.], [0., -3., 0.], [3/math.sqrt(2), 0., -3/math.sqrt(2)]]
        result = swept_bounds(p, axis, [0, 0, 0])
        np.testing.assert_allclose(result['swept_dimensions'], [3*math.sqrt(2), 6., 3*math.sqrt(2)])

    def test_clocking_and_translation_do_not_change_radius(self):
        p = np.array([[2., .1, .4], [-3., -.2, -.5], [.2, 1., .1]])
        angle = .71
        rotation = np.array([[math.cos(angle), -math.sin(angle), 0.],
                             [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]])
        shift = np.array([13., -5., 9.])
        before = swept_bounds(p, [0, 0, 1], [0, 0, 0])
        after = swept_bounds(p @ rotation.T+shift, [0, 0, 2], shift)
        self.assertAlmostEqual(before['swept_diameter'], after['swept_diameter'])
        np.testing.assert_allclose(np.array(after['swept_bounds'])-shift, before['swept_bounds'])

    def test_envelope_contains_independent_angle_samples(self):
        p = np.array([[1., 2., 3.], [-4., 1., 2.], [2., 3., -1.]])
        axis = np.array([1., 2., 3.]);axis /= np.linalg.norm(axis)
        origin = np.array([.3, .4, .5])
        result = swept_bounds(p, axis, origin)
        low, high = np.array(result['swept_bounds'])
        for angle in np.linspace(0., 2*math.pi, 73):
            relative = p-origin
            rotated = (relative*math.cos(angle) + np.cross(axis, relative)*math.sin(angle)
                       + np.outer(relative @ axis, axis)*(1-math.cos(angle))) + origin
            self.assertTrue(np.all(rotated >= low-1e-12))
            self.assertTrue(np.all(rotated <= high+1e-12))

    def test_invalid_axes_and_points_rejected(self):
        good = [[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.]]
        for points, axis in [(good, [0, 0, 0]), ([[math.nan, 0, 0]]*3, [0, 0, 1]),
                             ([[0, 0, 1], [0, 0, 2], [0, 0, 3]], [0, 0, 1])]:
            with self.assertRaises(ValueError):
                swept_bounds(points, axis, [0, 0, 0])


if __name__ == '__main__':
    unittest.main()
