"""MIT. Unit checks for tools/prepare_inland_water_v3.py (no scene files)."""
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import prepare_inland_water_v3 as w3  # noqa: E402


def test_pav_non_increasing():
    y = np.array([3.0, 3.5, 2.0, 2.5, 1.0]); fit = w3.pav_decreasing(y, np.ones(5))
    assert np.all(np.diff(fit) <= 1e-12) and abs(fit.mean() - y.mean()) < 1e-9


def test_flow_profile_picks_direction():
    t = np.linspace(0, 1000, 400); z = 10 - 0.004 * t + np.sin(t / 7)  # flows toward +t
    c, fit, d = w3.flow_profile(t, z, 30.0, None, pct=30)
    assert d == 1 and fit[0] > fit[-1] and np.all(np.diff(fit) <= 1e-9)


def test_strahler_two_sources_join():
    lines = [dict(line=LineString([(0, 0), (10, 10)])), dict(line=LineString([(20, 0), (10, 10)])),
             dict(line=LineString([(10, 10), (10, 30)]))]
    order = w3.strahler(lines)
    assert order[0] == 1 and order[1] == 1 and order[2] == 2


def test_bank_profile():
    s = np.array([-20.0, -1.0, 0.0, 2.0, 6.0, 20.0]); L = np.zeros(6); h0 = np.full(6, 5.0)
    z = w3.shaped(h0, s, L)
    assert z[0] < z[1] < 0.0 < z[2] < z[3]                     # bed below the water, shoreline just above it
    assert z[0] >= -w3.DEPTH_MAX - 1e-9 and z[-1] == 5.0           # bounded depth, DSM kept beyond the band
    low = w3.shaped(np.full(3, -2.0), np.array([0.5, 3.0, 20.0]), np.zeros(3))
    assert low[0] > -2.0 and low[0] <= -2.0 + w3.RAISE_MAX + 1e-9 and low[2] == -2.0
    cliff = w3.shaped(np.full(1, 30.0), np.array([1.0]), np.zeros(1))
    assert cliff[0] >= 30.0 - 2 * w3.LOWER_MAX_OUT - 1e-9       # bounded cut into a cliff outside the water
