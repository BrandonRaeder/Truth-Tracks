"""MIT. Roof generator v2 (roof7): straight skeleton roofs are watertight, cover the outline and honour the pitch."""
import collections
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import building_roof_forms_v2 as v2  # noqa: E402
import roof_skeleton_v2 as rs  # noqa: E402

SHAPES = {
    'rect': [(0, 0), (10, 0), (10, 6), (0, 6)],
    'L': [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)],
    'U': [(0, 0), (12, 0), (12, 10), (8, 10), (8, 4), (4, 4), (4, 10), (0, 10)],
    'T': [(0, 0), (12, 0), (12, 4), (8, 4), (8, 12), (4, 12), (4, 4), (0, 4)],
    'oct': [(math.cos(a) * 10, math.sin(a) * 7) for a in np.linspace(0, 2 * math.pi, 33)[:-1]],
}


def _closed(V, T, loops):
    return v2.watertight(V, T, loops)


def test_hip_watertight_and_pitch():
    for name, ring in SHAPES.items():
        for form in ('hipped', 'gabled'):
            if form == 'gabled' and name == 'oct':
                continue
            g = v2.build(ring, form, 6.0, 0.7)
            assert _closed(g['vertices'], g['triangles'], g['loops']), (name, form)
            top = max(v[2] for v in g['vertices'])
            assert abs(top - (6.0 + 0.7 * g['t_max'])) < 1e-6, (name, form)   # no height-fraction cap
            # every face is planar with the requested slope (gradient magnitude == slope)
            V = np.asarray(g['vertices']); T = np.asarray(g['triangles']).reshape(-1, 3)
            for a, b, c in V[T]:
                n = np.cross(b - a, c - a)
                if abs(n[2]) < 1e-9:
                    continue
                grad = math.hypot(n[0], n[1]) / abs(n[2])
                assert grad < 1e-6 or abs(grad - 0.7) < 1e-4, (name, form, grad)


def test_courtyard_ring_and_mansard():
    outer = [(0, 0), (30, 0), (30, 24), (0, 24)]; hole = [(8, 8), (22, 8), (22, 16), (8, 16)]
    g = v2.build(outer, 'hipped', 10.0, 0.9, holes=[hole])
    assert _closed(g['vertices'], g['triangles'], g['loops'])
    g = v2.build(SHAPES['rect'], 'hipped', 8.0, 1.6, t_deck=1.5)
    assert _closed(g['vertices'], g['triangles'], g['loops'])
    assert abs(max(v[2] for v in g['vertices']) - (8.0 + 1.6 * 1.5)) < 1e-6


def test_gable_wall_ring_profile():
    g = v2.build(SHAPES['rect'], 'gabled', 5.0, 1.0)
    ring = g['wall_ring']
    assert len(ring) == 6   # two gable apexes inserted
    assert abs(max(p[2] for p in ring) - 8.0) < 1e-6 and abs(min(p[2] for p in ring) - 5.0) < 1e-6


def test_fit_recovers_skeleton_roof():
    ring = SHAPES['L']
    g = v2.build(ring, 'hipped', 6.0, 0.8)
    rng = np.random.default_rng(1)
    xy = rng.uniform([0.5, 0.5], [9.5, 9.5], (600, 2))
    from shapely.geometry import Point, Polygon
    P = Polygon(ring).buffer(-0.5)
    xy = np.array([p for p in xy if P.contains(Point(p))])
    z = rs.surface(g['vertices'], g['triangles'], xy) + rng.normal(0, 0.05, len(xy))
    d = v2.fit(ring, xy, z)
    assert d['status'] == 'ok' and d['model'] == 'hipped' and abs(d['slope'] - 0.8) < 0.08 and abs(d['eaves_m'] - 6.0) < 0.3


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print(k, 'ok')
