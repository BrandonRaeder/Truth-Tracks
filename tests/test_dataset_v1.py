"""Unit tests: camera path v2 evaluator, rig geometry helpers, lane schedule replay, sensor distortion margin."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import camera_path as CP  # noqa: E402
import dataset_rigs_v1 as R  # noqa: E402
import sensor_effects_v1 as SE  # noqa: E402


def test_quat_matches_lookat():
    yaw, pitch = R.look([0, 0, 10], [10, 10, 0])
    q = np.array(R.quat(yaw, pitch))
    from scipy.spatial.transform import Rotation
    fwd = Rotation.from_quat(q).apply([1, 0, 0])
    assert np.allclose(fwd, np.array([10, 10, -10]) / math.sqrt(300), atol=1e-9)


def test_v2_path_interpolation_and_hold():
    keys = [R.key(0, [0, 0, 0], 0, 0), R.key(1, [10, 0, 0], 0, 0), R.key(2, [10, 10, 0], math.pi / 2, 0)]
    path = CP.validate_path(dict(version=2, keys=R.unwrap_keys(keys)))
    p, _ = CP.pose_at(path, .5); assert np.allclose(p, [5, 0, 0])
    p, r = CP.pose_at(path, 1.5); assert np.allclose(p, [10, 5, 0])
    assert np.allclose(r.apply([1, 0, 0]), [math.cos(math.pi / 4), math.sin(math.pi / 4), 0], atol=1e-9)
    p, _ = CP.pose_at(path, 5.); assert np.allclose(p, [10, 10, 0])
    o, ext = CP.at(path, 0., None); assert np.allclose(ext[:, :3] @ ext[:, :3].T, np.eye(3), atol=1e-9)


def test_v1_path_unchanged():
    path = dict(version=1, start=dict(position_enu_m=[0, 0, 0], orientation_xyzw_enu=[0, 0, 0, 1]),
                end=dict(position_enu_m=[4, 0, 0], orientation_xyzw_enu=[0, 0, 0, 1]))
    o, _ = CP.at(path, 1., 2.); assert np.allclose(o, [2, 0, 0])


def test_exact_path_and_schedule():
    P = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0.]]); e = R.ExactPath(P)
    p, d = e.at(5.); assert np.allclose(p, [5, 0, 0]) and np.allclose(d / np.linalg.norm(d), [1, 0, 0])
    S = np.array([0., 1., 2., -1.]); V = np.array([10., 10., 10., 0.])
    s, v = R.schedule_at(S, V, .1, .05); assert abs(s - .5) < 1e-9 and abs(v - 10) < 1e-9
    s, _ = R.schedule_at(S, V, .1, .26); assert s == -1.


def test_distortion_margin_covers_corner():
    m = R.distortion_margin(dict(k1=-.28, k2=.07), 18., 16 / 9)
    assert m > 1.1
    rd_c = math.hypot(1., 1. / (16 / 9)); lut_d, lut_u = SE.undistort_lut(-.28, .07, rd_c)
    ru = float(np.interp(rd_c, lut_d, lut_u))
    assert ru <= rd_c * m + 1e-6


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
