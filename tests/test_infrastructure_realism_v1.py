"""MIT. Offline tests for infrastructure realism v1: highway shoulders (lane_model_v1), median barriers / guard rails
(infra_highways_v1) and roof overhang depths (prepare_roof_overhangs_v1). No Unreal, no network."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import infrastructure_v1 as I  # noqa: E402
import infra_highways_v1 as H  # noqa: E402
import lane_model_v1 as L  # noqa: E402
import prepare_roof_overhangs_v1 as R  # noqa: E402

CONV_R = {'driving_side': 'right', 'centre_colour': 'yellow'}
CONV_L = {'driving_side': 'left', 'centre_colour': 'white'}


def layout(tags, conv=CONV_R, oneway=None):
    return L.lane_layout({'tags': tags, 'oneway': tags.get('oneway') == 'yes' if oneway is None else oneway}, conv)


def test_motorway_shoulders_and_width():
    r = layout({'highway': 'motorway', 'lanes': '2'})
    assert (r['left_strip_m'], r['right_strip_m']) == (1.2, 3.0)          # median shoulder left, hard shoulder right
    assert abs(r['target_width_m'] - (2 * 3.65 + 4.2)) < 1e-6
    r = layout({'highway': 'motorway', 'lanes': '4'})
    assert r['left_strip_m'] == 2.4                                        # >= 3 lanes: wide inside shoulder
    r = layout({'highway': 'motorway', 'lanes': '2'}, CONV_L)
    assert (r['left_strip_m'], r['right_strip_m']) == (3.0, 1.2)          # left-hand traffic mirrors


def test_shoulder_tags_and_switch(monkeypatch):
    assert layout({'highway': 'motorway', 'shoulder': 'no'})['right_strip_m'] == 0
    assert layout({'highway': 'trunk', 'oneway': 'yes', 'shoulder:width': '1.5'})['right_strip_m'] == 1.5
    assert layout({'highway': 'primary'})['right_strip_m'] == 0              # non-highway classes unchanged
    assert layout({'highway': 'primary', 'shoulder': 'both'})['right_strip_m'] == 1.8
    monkeypatch.setenv('TT_LANES_SHOULDERS', '0')
    assert layout({'highway': 'motorway'})['right_strip_m'] == 0


class FakeQA:
    bld_tree = None


class FakeEnv:
    """Flat ground at 0 with a 4 m deep cut 10 m+ east of x = 0 (fill drop beside the road), no water."""
    m = FakeQA()

    def ground(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.where(xy[:, 0] > 10., -4., 0.)

    def road_z(self, xy):
        return np.zeros(len(np.asarray(xy).reshape(-1, 2)))

    def water(self, xy):
        return np.full(len(np.asarray(xy).reshape(-1, 2)), np.nan)


def scene(roads, lon=-122.):
    return {'origin': {'latitude': 47., 'longitude': lon}, 'roads': roads}


def road(i, pts, kind='motorway', width=11.5, **tags):
    return {'id': f'osm_way_{i}', 'points': [[x, y, 0] for x, y in pts], 'width_m': width, 'oneway': True,
            'tags': dict(highway=kind, oneway='yes', **tags)}


def test_median_barrier_on_divided_motorway():
    # two anti-parallel carriageways, centres 15.5 m apart -> 4 m median (edge to edge)
    a = road(1, [(-7.75, -200), (-7.75, 200)]); b = road(2, [(7.75, 200), (7.75, -200)])
    out = I.Out()
    st = H.generate(FakeEnv(), out, scene([a, b]), {}, log=lambda *_: None)
    assert st['median_jersey_m'] > 300 and st['median_wbeam_m'] == 0      # Americas: concrete safety shape
    rows = [r for (part, role, cls, *_), v in out.groups.items() if part == 'barrier_jersey' for r in v]
    xs = np.array([r[0] for r in rows])
    assert np.all(np.abs(xs) < .3)                                         # on the median centre line, drawn once
    out = I.Out()
    st = H.generate(FakeEnv(), out, scene([a, b], lon=8.), {}, log=lambda *_: None)
    assert st['median_wbeam_m'] > 300 and st['median_jersey_m'] == 0      # elsewhere: steel W-beam
    assert all(cls == 'guard_rail' for (_, _, cls, *_) in out.groups)


def test_roadside_guard_rail_only_where_warranted():
    # single carriageway along x = 0: the east side drops 4 m beyond x = 10 (warrant), the west side is flat
    a = road(1, [(0, -150), (0, 150)], kind='trunk', width=11.)
    a['tags']['oneway'] = 'no'; a['oneway'] = False
    out = I.Out()
    st = H.generate(FakeEnv(), out, scene([a]), {}, log=lambda *_: None)
    assert st['roadside_m'] > 250
    posts = [r for (part, role, cls, *_), v in out.groups.items() if part == 'beam' and role == 'galv' for r in v]
    assert posts and all(r[0] > 0 for r in posts)                          # only on the warranted (east) side
    assert H.generate(FakeEnv(), I.Out(), scene([road(3, [(0, 0), (0, 100)], kind='primary')]), {}, log=lambda *_: None)['ways'] == 0


def test_bridges_skipped_and_ends_warrant():
    deck = road(5, [(0, 0), (0, 100)], bridge='yes')
    app = road(6, [(0, -120), (0, 0)])
    st = H.generate(FakeEnv(), I.Out(), scene([deck, app]),
                    {5: (np.array([[0, 0, 5.], [0, 100, 5.]]), None, None, 'road', 1)}, log=lambda *_: None)
    assert st['ways'] == 1 and st['warrant_m']['bridge'] > 0


def test_overhang_priors():
    assert R.region_factor(5., 30., None, 0.)[1] == 'tropical'
    assert R.region_factor(46.5, 8., 'alpine', 1500.)[1] == 'alpine_snow'
    assert R.region_factor(52., 0., None, 10.)[1] == 'europe_masonry'
    assert R.use_depth({'building': 'house'}, 120)[0] == .5
    assert R.use_depth({'building': 'yes'}, 120)[1] == 'yes_small_pitched'
    assert R.use_depth({'building': 'yes'}, 2000)[0] == .3


def test_overhang_party_walls(tmp_path):
    import json

    def bld(i, x0):
        ring = [[x0, 0, 6], [x0 + 6, 0, 6], [x0 + 6, 10, 6], [x0, 10, 6]]
        return {'id': f'b{i}', 'tags': {'building': 'house'}, 'footprint': [q[:2] for q in ring],
                'roof_detail': {'wall_ring': ring, 'pitch_deg': 35, 'vertices': [[0, 0, 0]], 'triangles': [0, 0, 0]}}
    sc = {'origin': {'latitude': 40., 'longitude': -75.}, 'buildings': [bld(0, 0), bld(1, 6)]}   # attached pair, shared wall x = 6
    p = tmp_path / 's.json'; p.write_text(json.dumps(sc))
    R.prepare(p, dry_run=False, report=False)
    got = json.loads(p.read_text())['roof_overhangs_v1']['buildings']
    d0 = got['b0']['depth_m']; d1 = got['b1']['depth_m']
    assert d0[1] == 0 and d1[3] == 0                                       # shared wall edges
    assert d0[0] == .5 * 1. or abs(d0[0] - min(.5, .12 * 6)) < 1e-9       # free edges keep the prior (clamped)


def test_piers_not_forbidden_by_street_running_under_viaduct():
    import infra_bridges_v1 as B

    class F:
        ways = []
    A = np.column_stack([np.linspace(0, 400, 161), np.zeros(161), np.full(161, 12.)])
    fs = np.linspace(0, 400, 161); lo = np.full(161, -6.); hi = np.full(161, 6.)
    along = {'points': [[-50, 1, 0], [450, 1, 0]], 'width_m': 10., 'tags': {'highway': 'primary'}}
    cross = {'points': [[200, -60, 0], [200, 60, 0]], 'width_m': 8., 'tags': {'highway': 'secondary'}}
    got = B.under_corridors({}, A, fs, lo, hi, None, {'roads': [along, cross]}, F)
    assert len(got) == 1 and 190 < got[0][0] < 200 < got[0][1] < 210      # only the crossing street forbids piers
    assert B.place_piers(400., 55., [], got)                                 # the deck keeps its supports
