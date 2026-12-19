"""MIT. Offline tests for infrastructure realism v2 (bridges): measured deck heights (deck_surface_v1), navigation clearance
rules, the vertical-separation pass at stacked crossings, pier spacing and tag sanity. No Unreal, no network."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import infrastructure_v1 as I  # noqa: E402
import infra_bridges_v1 as B  # noqa: E402


class FlatEnv:
    """Flat ground at 0 m; optional river (level 0, bed -8) between x0 and x1."""

    def __init__(self, river=None):
        self.scene = dict(origin=dict(latitude=45., longitude=7., altitude_m=0.))
        self.core = [-2000, -2000, 2000, 2000]; self.river = river; self.sea = 0.

        class M:
            bld_tree = None
        self.m = M()

    def in_core(self, xy):
        return np.ones(len(np.asarray(xy).reshape(-1, 2)), bool)

    def _wet(self, xy):
        x = np.asarray(xy, float).reshape(-1, 2)[:, 0]
        return (x > self.river[0]) & (x < self.river[1]) if self.river else np.zeros(len(x), bool)

    def ground(self, xy):
        return np.where(self._wet(xy), -8., 0.)

    def water(self, xy):
        return np.where(self._wet(xy), 0., np.nan)

    def road_z(self, xy):
        return self.ground(xy)


class FakeSurf:
    """deck_surface_v1 stand-in: a callable height field per layer."""
    ok = True
    reason = None
    rec = dict(source=dict(provider='test'))

    def __init__(self, deck=None, hi=None):
        self.f = dict(deck=deck, hi=hi)

    def sample(self, layer, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        f = self.f.get(layer)
        return np.full(len(xy), np.nan) if f is None else np.asarray(f(xy), float)


def way(wid, pts, tags, nodes, group=0):
    w = B.Way(dict(id=wid, tags=tags, nodes=nodes, pts=np.asarray(pts, float)), B.kind_of(tags))
    w.group = group
    return w


def groups_for(ways):
    gs = {}
    for w in ways:
        gs.setdefault(w.group, dict(ways=[], tags={}, outline=None, type='beam', why={}))['ways'].append(w)
    return [gs[k] for k in sorted(gs)]


def test_navigation_clearance_rules():
    W = 116.
    assert abs(B.nav_clearance(W) - (.045 * W + 2)) < 1e-9                      # small-craft prior unchanged
    assert B.nav_clearance(W, dict(ship=True)) >= 38.                            # ship channel: deep-draft prior
    assert B.nav_clearance(W, dict(ship=True, movable=True)) <= 15.              # movable bridges stay low (they open)
    assert B.nav_clearance(W, dict(tagged_clearance_m=21.3, ship=True)) == 21.3  # a tagged clearance wins
    assert B.nav_clearance(40., dict(ship=True)) == B.nav_clearance(40.)         # narrow water: no ship prior


def test_navigation_context_tags_and_harbour_evidence():
    env = FlatEnv(river=(-60, 60))
    axis = np.array([[-300., 0, 5], [300, 0, 5]])
    w = way(1, axis[:, :2], {'highway': 'primary', 'bridge': 'movable'}, [1, 2])
    g = dict(ways=[w], tags={'seamark:bridge:clearance_height_closed': '12'}, outline=None, type='beam')
    F = type('F', (), dict(ways=[], nodes={}, relations=[]))()
    nav = B.navigation_context(g, F, env, axis)
    assert nav['movable'] and nav['tagged_clearance_m'] == 12.
    # long fixed structure over 120 m sea-level water with quays nearby -> ship channel; short girder over the same water: no
    F.ways = [dict(id=9, tags={'man_made': 'quay'}, pts=np.array([[-70., 50], [-70, 300]]), nodes=[5, 6], closed=False)]
    long_axis = np.array([[-700., 0, 5], [700, 0, 5]])
    g2 = dict(ways=[way(2, long_axis[:, :2], {'highway': 'motorway', 'bridge': 'yes'}, [3, 4])], tags={}, outline=None, type='girder')
    assert B.navigation_context(g2, F, env, long_axis)['ship']
    g3 = dict(ways=[way(3, axis[:, :2], {'highway': 'primary', 'bridge': 'yes'}, [7, 8])], tags={}, outline=None, type='girder')
    assert not B.navigation_context(g3, F, env, axis)['ship']


def test_measured_heights_reject_ground_water_and_spikes():
    env = FlatEnv(river=(-50, 50))
    w = way(1, [[-200, 0], [200, 0]], {'highway': 'primary', 'bridge': 'yes'}, [1, 2])
    B.Stations().add_way(w)

    def deck(xy):
        x = xy[:, 0]; z = 30. - .05 * np.abs(x)                      # crest at 30 m
        z = np.where(np.abs(x - 100) < 3, z + 6., z)                  # truck / sign spike
        return np.where(np.abs(x) > 180, .3, z)                       # ground returns at the ends
    m, layer = B.measured_heights(w, FakeSurf(deck=deck), env)
    assert layer == 'deck'
    x = w.st_pts[:, 0]
    assert np.isnan(m[np.abs(x) > 185]).all()                         # < 1 m above ground: rejected
    assert np.isnan(m[np.abs(x - 100) < 2]).all()                     # spike: rejected by the running median
    ok = np.isfinite(m)
    assert ok.mean() > .8 and np.allclose(m[ok], 30. - .05 * np.abs(x[ok]), atol=.25)   # 15 m moving mean rounds the crest


def test_solver_follows_measured_deck_over_ship_channel():
    """The rule prior would give ~7 m over a 116 m channel; the survey says 45 m: the deck follows the survey and the end
    pins (draped road at 0 m) that contradict it within the grade are released."""
    env = FlatEnv(river=(-58, 58))
    w = way(1, [[-450, 0], [0, 0], [450, 0]], {'highway': 'motorway', 'bridge': 'yes', 'lanes': '3', 'oneway': 'yes'}, [1, 2, 3])
    surf = FakeSurf(deck=lambda xy: np.maximum(45. - .04 * np.abs(xy[:, 0]), 30.))
    S, viol = B.solve_profiles([w], groups_for([w]), env, [], [], {0: 2.}, lambda *a: None, surf=surf)
    mid = w.st_z[np.argmin(np.abs(w.st_pts[:, 0]))]
    assert abs(mid - 45.) < .3
    assert S.measured['measured_stations'] > .9 * len(w.st_s)
    S0, _ = B.solve_profiles([w], groups_for([w]), env, [], [], {0: 2.}, lambda *a: None)
    assert w.st_z[np.argmin(np.abs(w.st_pts[:, 0]))] < 15.                # rule prior without the survey


def test_stacked_crossing_vertical_separation(monkeypatch):
    env = FlatEnv()
    top = way(1, [[-300, 0], [300, 0]], {'highway': 'motorway_link', 'bridge': 'yes', 'layer': '2'}, [1, 2], group=0)
    bot = way(2, [[0, -300], [0, 300]], {'highway': 'motorway_link', 'bridge': 'yes', 'layer': '1'}, [3, 4], group=1)
    depths = {0: 1.8, 1: 1.8}
    monkeypatch.setenv('TT_BRIDGE_CROSSINGS', '0')
    B.solve_profiles([top, bot], groups_for([top, bot]), env, [], [], dict(depths), lambda *a: None)
    gap0 = float(np.interp(300, top.st_s, top.st_z) - np.interp(300, bot.st_s, bot.st_z))
    monkeypatch.setenv('TT_BRIDGE_CROSSINGS', '1')
    S, _ = B.solve_profiles([top, bot], groups_for([top, bot]), env, [], [], dict(depths), lambda *a: None)
    gap = float(np.interp(300, top.st_s, top.st_z) - np.interp(300, bot.st_s, bot.st_z))
    assert gap0 < B.CROSS_CLEAR_M                                         # the unseparated decks nearly touch
    assert gap >= B.CROSS_CLEAR_M + 1.8 - .1 and S.crossings['violations_after'] == 0
    for w in (top, bot):                                                  # grade limits hold
        assert np.max(np.abs(np.diff(w.st_z)) / np.diff(w.st_s)) <= w.grade + 2e-3
    assert abs(top.st_z[0]) < 1e-6 and abs(bot.st_z[-1]) < 1e-6            # ends still meet the ground


def test_crossing_skips_connected_fork():
    env = FlatEnv()
    a = way(1, [[-200, 0], [0, 0], [200, 50]], {'highway': 'motorway', 'bridge': 'yes', 'layer': '1'}, [1, 2, 3])
    b = way(2, [[0, 0], [200, -50]], {'highway': 'motorway_link', 'bridge': 'yes', 'layer': '1'}, [2, 4])
    S, _ = B.solve_profiles([a, b], groups_for([a, b]), env, [], [], {0: 1.5}, lambda *a: None)
    assert S.crossings['crossings'] == 0


def test_place_piers_max_span_and_road_clearance():
    assert B.place_piers(129.3, 90., [], [], min_gap=10.) == []                # one 129 m span by the spacing rule alone
    st = B.place_piers(129.3, 90., [], [], min_gap=10., max_span=1.15 * 90.)
    assert len(st) == 1 and 50 < st[0] < 80
    assert abs(B.road_clearance({'maxheight': '4.2'}) - 4.5) < 1e-9
    assert abs(B.road_clearance({'maxheight': "14'6\""}) - (14 * .3048 + .3)) < 1e-6
    assert B.road_clearance({'maxheight': 'default'}) == 5.1 and B.road_clearance({}) == 5.1


def test_tagged_arch_over_land_gets_girder_spans_and_piers():
    env = FlatEnv()
    F = type('F', (), {})()
    F.ways = [dict(id=100, nodes=[1, 2, 3], pts=np.array([[-150., 0], [0, 0], [150, 0]]), closed=False,
                   tags={'highway': 'secondary', 'bridge': 'yes', 'bridge:structure': 'arch', 'lanes': '4', 'layer': '1'})]
    F.nodes = {}; F.relations = []
    scene = dict(origin=env.scene['origin'], roads=[dict(id='r', points=[[0, -100, 0], [0, 100, 0]], width_m=8., tags={'highway': 'primary'})])
    out = I.Out()
    rec = B.generate(F, env, None, out, scene, lambda *a: None)['structures'][0]
    assert rec['type'] == 'arch' and 'failed' not in rec
    assert len(rec['piers']) >= 3                                              # approach spans are supported
    assert rec['arch'].get('span_m', 0) < 60 or rec['arch'].get('skipped')     # the arch clears the crossing road only


def test_girder_viaduct_keeps_channel_clear_and_columns_under_service_lanes():
    env = FlatEnv(river=(-60, 60))
    F = type('F', (), {})()
    F.ways = [dict(id=200, nodes=[1, 2, 3], pts=np.array([[-500., 0], [0, 0], [500, 0]]), closed=False,
                   tags={'highway': 'motorway', 'bridge': 'yes', 'bridge:structure': 'girder', 'lanes': '3', 'oneway': 'yes', 'layer': '2'})]
    F.nodes = {}; F.relations = []
    # a dense yard of service lanes beneath the east half (a port / terminal): must not strip the viaduct of its piers
    roads = [dict(id=f's{k}', points=[[100 + 12 * k, -40, 0], [118 + 12 * k, 40, 0]], width_m=6., tags={'highway': 'service'}) for k in range(30)]
    scene = dict(origin=env.scene['origin'], roads=roads)
    surf_rec = B.generate(F, env, None, I.Out(), scene, lambda *a: None)['structures'][0]
    st = [p['station'] for p in surf_rec['piers']]
    assert not any(500 - 60 + .15 * 120 < s < 500 + 60 - .15 * 120 for s in st)    # central 70 % of the channel stays clear
    assert max(surf_rec['spans']) <= 2 * 55. + 1 or max(surf_rec['spans']) < 130   # no long unsupported stretch
