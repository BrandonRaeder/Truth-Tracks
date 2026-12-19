"""Fine surrounding terrain v2 and ring streets v1: pure geometry checks on synthetic data (no downloads, no scenes)."""
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import terrain_collar_v2 as C  # noqa: E402
import ring_streets_v1 as R  # noqa: E402


def lattice(cells, levels, f):
    n = 2 ** levels; axis = np.arange(cells * n + 1) * (60. / n)
    X, Y = np.meshgrid(axis, axis)
    return f(X, Y)


def test_missing_elevation_is_not_ground():
    v = np.full((40, 40), 120.); v[:, 30:] = 0.; v[5:9, 5:9] = -3.4e38; v[20, 20] = np.nan
    out = C.valid_elevation(v)
    assert np.isnan(out[:, 34:]).all()                  # a wide gap stays missing (never read as 0 m ground)
    assert np.allclose(out[:, :28][np.isfinite(out[:, :28])], 120.) and np.isfinite(out[:, :28]).mean() > .97
    assert np.isnan(out[6:8, 6:8]).all()                # sentinel block: its interior is missing, not a huge negative height
    assert out[10, 31] == 120.                          # thin rim next to data: nearest valid sample


def test_plane_stays_coarse_and_bump_refines_locally():
    plane = lattice(6, 4, lambda x, y: .08 * x - .03 * y)
    active = np.ones((6, 6), bool)
    masks = C.leaves(plane, 4, .2, active)
    assert int(masks[0].sum()) == 36 and all(int(m.sum()) == 0 for m in masks[1:])
    bump = lattice(6, 4, lambda x, y: .08 * x + 6. * np.exp(-((x - 200) ** 2 + (y - 150) ** 2) / (2 * 12. ** 2)))
    masks = C.leaves(bump, 4, .2, active)
    assert masks[4].sum() > 0 and masks[0].sum() >= 20  # fine cells at the bump, overview cells elsewhere
    fine = np.argwhere(masks[4]) * 3.75
    assert np.hypot(fine[:, 1] - 200, fine[:, 0] - 150).max() < 90
    # the leaves tile the square exactly once
    area = sum(int(m.sum()) * (60. / 2 ** k) ** 2 for k, m in enumerate(masks))
    assert abs(area - 360. ** 2) < 1e-6


def test_error_bound_holds_on_the_lattice():
    z = lattice(4, 4, lambda x, y: 3. * np.sin(x / 25.) * np.cos(y / 31.))
    masks = C.leaves(z, 4, .2, np.ones((4, 4), bool))
    for level in range(4):                              # every accepted (non-finest) leaf is within tolerance
        err = C.cell_errors(z, 2 ** (4 - level))
        assert not masks[level].any() or err[masks[level]].max() <= .2 + 1e-9


def test_mixed_leaf_mesh_is_watertight_on_a_cut_domain():
    domain = box(0, 0, 240, 240).difference(box(90, 90, 150, 150)).difference(shapely.Point(240, 0).buffer(70))  # core hole + "coast"
    z = lattice(4, 4, lambda x, y: 4. * np.exp(-((x - 60) ** 2 + (y - 180) ** 2) / 400.))
    masks = C.leaves(z, 4, .2, np.ones((4, 4), bool))
    xs, ys, ss = [], [], []
    for level, m in enumerate(masks):
        size = 60. / 2 ** level; iy, ix = np.nonzero(m)
        xs.append(ix * size); ys.append(iy * size); ss.append(np.full(len(ix), size))
    v, f = C.triangulate(domain, (np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)))
    t = v[f]; a = t[:, 1, :2] - t[:, 0, :2]; b = t[:, 2, :2] - t[:, 0, :2]; cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    assert cross.min() >= 0 and abs(cross.sum() / 2 - domain.area) < 1e-3
    f = f[cross > 1e-9]
    edges = np.sort(np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1)
    codes, counts = np.unique(edges[:, 0].astype(np.int64) * len(v) + edges[:, 1], return_counts=True)
    assert counts.max() == 2
    open_edges = codes[counts == 1]; mid = (v[open_edges // len(v), :2] + v[open_edges % len(v), :2]) / 2
    assert shapely.distance(shapely.points(mid), domain.boundary).max() < 1e-4   # no crack inside the land


def test_ring_street_lattice_covers_the_carriageway_union_once():
    lines = np.array([LineString([(-170, -40), (170, 60)]), LineString([(0, -170), (30, 170)]), LineString([(-170, 100), (-20, 100)])], dtype=object)
    polys = shapely.buffer(lines, np.array([5., 4., 3.]), cap_style='flat')
    region = box(-180, -180, 180, 180).difference(box(-60, -60, 0, 0))
    xy, faces = R.lattice_mesh(polys, region, 180.)
    t = xy[faces]; a = t[:, 1] - t[:, 0]; b = t[:, 2] - t[:, 0]; cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    want = shapely.union_all(polys).intersection(region).area
    assert cross.min() > 0 and abs(cross.sum() / 2 - want) < .05   # single surface at junctions, nothing inside the core hole
