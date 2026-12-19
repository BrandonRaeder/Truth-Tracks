"""MIT. Unit checks for tools/street_ground_v1.py + tools/prepare_street_ground_v1.py helpers (no scene files, no Unreal)."""
import sys
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import prepare_street_ground_v1 as P  # noqa: E402
import street_ground_v1 as SG  # noqa: E402


def test_regional_reveals_in_range():
    for style in (dict(country='US', subregion='Northern America', continent='North America'),
                  dict(country='IT', subregion='Southern Europe', continent='Europe'),
                  dict(country='DE', subregion='Western Europe', continent='Europe'),
                  dict(country='GB', subregion='Northern Europe', continent='Europe'),
                  dict(country='JP', subregion='Eastern Asia', continent='Asia'),
                  dict(country='OM', subregion='Western Asia', continent='Asia'),
                  dict(country='KE', subregion='Eastern Africa', continent='Africa'),
                  dict(country='AU', subregion='Australia and New Zealand', continent='Oceania'),
                  dict(country=None, subregion='', continent=None)):
        p = SG.profile(style)
        for k, v in p['reveal'].items():
            assert (.04 if k == 'living' else .10) <= v <= .18, (style, k, v)
        assert p['kerb'] in SG.CLASSES and all(c in SG.CLASSES for c in p['sidewalk'].values())
        if p['gutter']:
            assert p['gutter'] in SG.CLASSES and p['gutter_w'] > 0


def test_osm_tags_override_priors():
    p = SG.profile(dict(country='US', subregion='Northern America', continent='North America'))
    assert SG.reveal_for(p, {'highway': 'residential', 'kerb:height': '0.1'}) == .1
    assert SG.reveal_for(p, {'highway': 'residential', 'sidewalk:both:kerb:height': '12 cm'}) == .12
    assert SG.footway_class('sett', p) == 'sett' and SG.footway_class('asphalt', p) == 'asphalt_walk'
    assert SG.footway_class('concrete', p) == 'concrete_slab' and SG.footway_class(None, p) is None
    assert SG.ROAD_SURFACE['sett'] == 'sett' and SG.ROAD_SURFACE['gravel'] == 'gravel' and SG.ROAD_SURFACE.get('asphalt') is None


def test_layer_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(SG, 'ROOT', tmp_path)
    xyz = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1.]]); uv = xyz[:, :2]; uv1 = np.zeros((3, 2))
    rgba = np.array([[10, 20, 30, 255]] * 3, np.uint8)
    rel, sha = SG.write_layer(tmp_path / 'data/street_ground_v1/x_sidewalk_a.bin', xyz, uv, uv1, rgba, [[0, 1, 2]])
    rec, tris = SG.read_layer(rel, sha)
    assert np.allclose(rec['p'], xyz) and tris.tolist() == [[0, 1, 2]] and rec['c'][0].tolist() == [10, 20, 30, 255]


def test_boundary_loops_interior_left():
    # unit square of two CCW triangles: one loop of 4 edges, outward normals point away from the centre
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.]]); F = np.array([[0, 1, 2], [0, 2, 3]])
    loops = P.boundary_loops(V, F)
    assert len(loops) == 1 and len(loops[0]) == 4
    for a, b, _ in loops[0]:
        d = V[b, :2] - V[a, :2]; n = np.array([d[1], -d[0]]); mid = (V[a, :2] + V[b, :2]) / 2
        assert np.dot(n, mid - [.5, .5]) > 0


def test_drop_kerb_landing_and_ramp():
    core = shapely.box(0, 0, 3, .8)                    # 3 m wide crossing, 0.8 m landing behind the kerb (y = 0)
    low = P.Lowering([dict(core=core, T=1.6, low=.015)])
    R = .15
    y = np.linspace(0, 3, 61); xy = np.column_stack((np.full_like(y, 1.5), y))
    top = R - low(xy, R)
    assert np.allclose(top[y <= .8], .015)             # flat landing (tactile pads lie flat)
    assert abs(top[-1] - R) < 1e-9                      # full reveal beyond the transition
    slope = np.max(np.abs(np.diff(top) / np.diff(y)))
    assert slope < 1.6 * (R - .015) / 1.6               # smoothstep peak slope = 1.5 x mean (1:12 mean)


def test_clamp_albedo_keeps_hue():
    c = SG.clamp_albedo([.9, .6, .3], 'concrete_slab')
    assert SG.lum(c) <= SG.CLASSES['concrete_slab']['lum'][1] + 1e-6 and c[0] > c[1] > c[2]
