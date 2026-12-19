"""MIT. Unit checks for tools/trails_barriers_v1.py (no scene files, no Unreal)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import trails_barriers_v1 as TB  # noqa: E402

RURAL = dict(urban=False, arid=False, alpine=False)


def test_number_parsing():
    assert TB.number('1.5') == 1.5 and TB.number('2 m') == 2.0 and TB.number('150 cm') == 1.5
    assert abs(TB.number('5 ft') - 1.524) < 1e-9 and abs(TB.number("4'6\"") - 1.3716) < 1e-9
    assert TB.number('2;3') == 2.0 and TB.number('wide') is None and TB.number('0') is None


def test_track_grades():
    g5 = TB.trail_spec({'highway': 'track', 'tracktype': 'grade5'}, RURAL)
    g2 = TB.trail_spec({'highway': 'track', 'tracktype': 'grade2'}, RURAL)
    assert g5['surface'] == 'grass' and g5['strip'] > .3 and g5['label'] == 'unpaved_road'
    assert g2['surface'] == 'gravel' and g2['strip'] == 0 and g2['ruts'] < g5['ruts']
    assert g2['speed_mps'] > g5['speed_mps']
    paved = TB.trail_spec({'highway': 'track', 'tracktype': 'grade1', 'surface': 'asphalt'}, RURAL)
    assert paved['paved'] and paved['ruts'] == 0 and paved['label'] == 'road'
    rough = TB.trail_spec({'highway': 'track', 'tracktype': 'grade2', 'smoothness': 'very_bad'}, RURAL)
    assert rough['ruts'] >= .75


def test_paths_and_exclusions():
    hike = TB.trail_spec({'highway': 'path', 'sac_scale': 'demanding_mountain_hiking'}, RURAL)
    easy = TB.trail_spec({'highway': 'path', 'trail_visibility': 'excellent'}, RURAL)
    assert hike['width'] < easy['width'] and hike['rocky'] > easy['rocky'] and hike['label'] == 'path'
    assert TB.trail_spec({'highway': 'footway', 'footway': 'sidewalk'}, RURAL) is None
    assert TB.trail_spec({'highway': 'path', 'tunnel': 'yes'}, RURAL) is None
    assert TB.trail_spec({'highway': 'path', 'bridge': 'yes'}, RURAL) is None                       # INFRASTRUCTURE_V1
    assert TB.trail_spec({'highway': 'footway', 'bridge': 'boardwalk'}, RURAL)['kind'] == 'boardwalk'
    assert TB.trail_spec({'highway': 'path', 'surface': 'wood'}, RURAL)['kind'] == 'boardwalk'
    assert TB.trail_spec({'highway': 'residential'}, RURAL) is None
    assert TB.trail_spec({'highway': 'footway', 'width': '3'}, RURAL)['width'] == 3.0
    urban = TB.trail_spec({'highway': 'footway'}, dict(RURAL, urban=True))
    assert urban['paved'] and urban['label'] == 'sidewalk'
    steps = TB.trail_spec({'highway': 'steps'}, RURAL)
    assert steps['kind'] == 'steps'


def test_ribbon_orientation_and_layer_roundtrip(tmp_path):
    p = np.array([[0., 0.], [10., 0.], [20., 5.]])
    q, s = TB.resample(p, 1.)
    assert np.all(np.diff(s) <= 1.0 + 1e-9) and abs(s[-1] - (10 + np.hypot(10, 5))) < 1e-9
    V, across, along, T = TB.ribbon(q, s, [-.8, -.5, 0., .5, .8])
    assert len(V) == len(q) * 5 and T.max() < len(V)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    assert np.all(cross > 0)                                                                         # CCW in ENU
    assert across[np.argmax(V[:, 1] * (V[:, 0] < 9))] > 0                                            # +across = left of travel
    uv = np.zeros((len(V), 8), np.float32); rgba = np.zeros((len(V), 4), np.uint8)
    TB.OUT_DIR = tmp_path
    rel_root = TB.ROOT
    try:
        TB.ROOT = tmp_path
        rel, sha = TB.write_layer(tmp_path / 'x.bin', V, uv, rgba, T)
        rec, tris = TB.read_layer(rel, sha)
    finally:
        TB.ROOT = rel_root
    assert len(rec) == len(V) and np.array_equal(tris, T.astype(np.uint32))


def test_fence_and_wall_pieces():
    line = np.array([[0., 0.], [30., 0.]])
    wire = TB.fence_pieces(line, 'wire', 1.2, None, 'w1')
    posts = sum(len(v) for k, v in wire.items() if k.startswith('post'))
    assert 8 <= posts <= 10 and len(wire['wire']) >= 3 * (posts - 1)
    chain = TB.fence_pieces(line, 'chain_link', 1.8, None, 'c1')
    assert 'mesh_chainlink' in chain and all(len(x) == 10 for x in chain['mesh_chainlink'])
    walls = TB.wall_pieces(line, 'dry_stone', 1.0, .6, (.2, .2, .2))
    seg = np.asarray(walls['wall_drystone'])
    assert abs(np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]).sum() - 30.) < 1e-6
    assert TB.wall_spec({'barrier': 'retaining_wall', 'height': '3'}, RURAL)[1] == 3.0
    assert TB.wall_spec({'barrier': 'wall', 'wall': 'dry_stone'}, RURAL)[0] == 'dry_stone'
    assert TB.fence_kind({'fence_type': 'split_rail'}, RURAL) == 'rails'
    assert TB.fence_kind({}, dict(urban=True)) == 'chain_link' and TB.fence_kind({}, RURAL) == 'wire'


def test_steps_are_monotonic():
    line = np.array([[0., 0.], [6., 0.]])
    z_of = lambda xy: np.asarray(xy)[:, 0] * .5                                                       # 3 m rise over 6 m
    got = TB.steps_pieces(line, 1.2, z_of, (.3, .3, .3), True)['tread_concrete']
    tops = [p[4] + p[5] + z_of(np.array([[(p[0] + p[2]) / 2, 0.]]))[0] for p in got]
    assert len(got) >= 17 and np.all(np.diff(tops) > 0) and max(np.diff(tops)) <= .18


def test_scan_resolution():
    libs = TB.scan_libraries()
    for g in TB.BARRIER_GROUPS.values():
        if g.get('scan'):
            r = TB.resolve_scan(g['scan'], libs)
            assert r['license'] == 'CC0-1.0' and r['tile_m'] > 0 and len(r['scan_mean']) == 3
    for scan in set(TB.SCANS.values()):
        assert scan in libs['surfaces'], scan


def test_v2_tread_ribbon_meander():
    p = np.array([[0., 0.], [40., 0.]])
    q, s = TB.resample(p, .75)
    off, wf = TB.meander(q, s, 1.0, 'w', True)
    assert abs(off[0]) < 1e-9 and abs(off[-1]) < 1e-9 and np.abs(off).max() <= .3 + 1e-9 and np.abs(off).max() > .05
    assert .8 <= wf.min() and wf.max() <= 1.2
    assert not TB.meander(q, s, 1.0, 'w', False)[0].any()
    V, across, along, T = TB.tread_ribbon(q, s, .5 * wf, .6)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    assert np.all(cross > 0) and len(V) == len(q) * len(TB.COLUMNS)
    assert TB.trail_spec({'highway': 'path'}, RURAL)['feather'] >= .3
    assert TB.BARRIER_GROUPS['wall_drystone'].get('stepped') and not TB.BARRIER_GROUPS['wire'].get('stepped')
