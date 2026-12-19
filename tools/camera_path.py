"""Independent reader/evaluator for TruthTracks camera paths.

version 1: two poses, linear translation + slerp over the recording duration (normalised time).
version 2: keyframes {t_s, position_enu_m, orientation_xyzw_enu} in absolute dataset time, piecewise-linear translation
           and shortest-arc slerp between neighbouring keys, endpoints held (native TruthCameraPath.cpp DatasetCameraAt).
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _check_pose(pose):
    p = np.asarray(pose['position_enu_m'], dtype=float)
    q = np.asarray(pose['orientation_xyzw_enu'], dtype=float)
    assert p.shape == (3,) and q.shape == (4,)
    assert np.isfinite(p).all() and np.max(abs(p)) <= 100000
    assert np.isfinite(q).all() and abs(q @ q - 1) <= 1e-6


def validate_path(path):
    assert type(path['version']) in (int, float) and path['version'] in (1, 2)
    if path['version'] == 2:
        keys = path['keys']
        assert 2 <= len(keys) <= 200000
        last = -1.
        for k in keys:
            t = float(k['t_s']); assert np.isfinite(t) and 0 <= t <= 86400 and t > last; last = t
            _check_pose(k)
        return path
    for name in ('start', 'end'):
        _check_pose(path[name])
    return path


def _extrinsics(p, rotation):
    # Local quaternion axes: forward, left, up. Optical axes: right, down, forward.
    world_to_camera = np.array([-rotation[:, 1], -rotation[:, 2], rotation[:, 0]])
    return p, np.column_stack([world_to_camera, -world_to_camera @ p])


def pose_at(path, time_s, duration_s=None):
    """(ENU position, scipy Rotation local->world) at dataset time time_s."""
    if path['version'] == 2:
        keys = path['keys']; ts = np.array([k['t_s'] for k in keys], float)
        if time_s <= ts[0]:
            k = keys[0]; return np.array(k['position_enu_m'], float), Rotation.from_quat(k['orientation_xyzw_enu'])
        if time_s >= ts[-1]:
            k = keys[-1]; return np.array(k['position_enu_m'], float), Rotation.from_quat(k['orientation_xyzw_enu'])
        i = int(np.searchsorted(ts, time_s, side='right')) - 1; a, b = keys[i], keys[i + 1]
        u = (time_s - ts[i]) / (ts[i + 1] - ts[i])
        p = (1 - u) * np.array(a['position_enu_m']) + u * np.array(b['position_enu_m'])
        return p, Slerp([0, 1], Rotation.from_quat([a['orientation_xyzw_enu'], b['orientation_xyzw_enu']]))([u])[0]
    t = np.clip(time_s / duration_s, 0, 1) if path.get('enabled', True) else 0.
    a, b = path['start'], path['end']
    p = (1-t)*np.array(a['position_enu_m']) + t*np.array(b['position_enu_m'])
    return p, Slerp([0, 1], Rotation.from_quat([a['orientation_xyzw_enu'], b['orientation_xyzw_enu']]))([t])[0]


def at(path, time_s, duration_s):
    """Return ENU origin and 3x4 optical right/down/forward extrinsics."""
    validate_path(path)
    assert np.isfinite(time_s) and (path['version'] == 2 or (np.isfinite(duration_s) and duration_s > 0))
    p, r = pose_at(path, time_s, duration_s)
    return _extrinsics(p, r.as_matrix())
