"""Original MIT target-camera framing tests; no Unreal or asset mutations."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_target_camera import make_camera, select_target
from validate_fleet_aircraft_clearance import SIGNS


class TargetCameraTests(unittest.TestCase):
    def fixture(self):
        times = np.linspace(0., 12., 97)
        states = np.zeros((len(times), 13))
        heading = .61
        forward = np.array([np.cos(heading), np.sin(heading), 0.])
        left = np.array([-forward[1], forward[0], 0.])
        states[:, :3] = [70., -40., 120.]+times[:, None]*forward*62.+np.sin(times)[:, None]*left*.4
        states[:, 3:6] = forward*62.+np.cos(times)[:, None]*left*.4
        states[:, 6:10] = Rotation.from_euler('ZYX', np.column_stack((np.full(len(times), heading), np.full(len(times), .03), .12*np.sin(times)))).as_quat()
        corners = SIGNS*[5.5, 10.05, 1.3]+[.2, -.1, .3]
        return times, states, corners

    def test_native_box_framing_and_world_up_under_aircraft_bank(self):
        times, states, corners = self.fixture()
        path, metrics, eyes, geometry = make_camera(states, corners, times, 12.)
        self.assertLessEqual(metrics['maximum_absolute_ndc'], .7)
        self.assertEqual(metrics['samples'], 97)
        self.assertLessEqual(metrics['maximum_horizon_roll_sine'], 1e-12)
        self.assertGreaterEqual(metrics['actual_horizontal_standoff_range_m'][0], 100.-1e-8)
        self.assertLessEqual(metrics['actual_horizontal_standoff_range_m'][1], 250.+1e-8)
        self.assertLess(np.linalg.norm(np.cross(path['start']['orientation_xyzw_enu'][:3], path['end']['orientation_xyzw_enu'][:3])), 1e-12)
        self.assertEqual(geometry.shape, (97, 8, 3))
        np.testing.assert_allclose(eyes[[0, -1]], [path['start']['position_enu_m'], path['end']['position_enu_m']])

    def test_translated_rotated_replay_and_explicit_class_identity(self):
        times, states, corners = self.fixture()
        path, metrics, eyes, _ = make_camera(states, corners, times, 12.)
        turn = Rotation.from_euler('z', 1.2)
        moved = states.copy()
        translation = np.array([16000., -7000., 450.])
        moved[:, :3] = turn.apply(states[:, :3])+translation
        moved[:, 3:6] = turn.apply(states[:, 3:6])
        moved[:, 6:10] = (turn*Rotation.from_quat(states[:, 6:10])).as_quat()
        _, changed, new_eyes, _ = make_camera(moved, corners, times, 12.)
        np.testing.assert_allclose(new_eyes, turn.apply(eyes)+translation, atol=1e-9)
        self.assertAlmostEqual(changed['maximum_absolute_ndc'], metrics['maximum_absolute_ndc'], places=11)
        actors = [dict(id='first', **{'class': 'ship'}, visual_model='Aircraft'),
                  dict(id='second', **{'class': 'aircraft'}, visual_model='Ship'),
                  dict(id='third', **{'class': 'aircraft'}, visual_model='Other')]
        self.assertEqual(select_target(actors), 1)
        self.assertEqual(select_target(actors, 'third'), 2)
        with self.assertRaises(ValueError):
            select_target(actors, 'first')

    def test_unframeable_target_fails_without_relaxing_limits(self):
        times, states, corners = self.fixture()
        corners = corners*1000.
        with self.assertRaisesRegex(ValueError, 'No two-pose'):
            make_camera(states, corners, times, 12.)
        with self.assertRaisesRegex(ValueError, 'Invalid camera framing limits'):
            make_camera(states, corners, times, 12., min_distance=250., max_distance=100.)


if __name__ == '__main__':
    unittest.main()
