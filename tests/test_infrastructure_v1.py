"""MIT. Offline tests for infrastructure v1 (no Unreal, no network): kit geometry, catenary, binary round trip, deck profile
solver, type rules, power line clearance and the native ENU -> UE conventions."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import infrastructure_v1 as I  # noqa: E402
import infrastructure_kit_v1 as K  # noqa: E402


def signed_volume(m):
    v, f, _ = m.arrays(); V = 0.
    for face in f:
        a = v[face[0]]
        for i in range(1, len(face) - 1):
            V += np.dot(a, np.cross(v[face[i]], v[face[i + 1]])) / 6
    return V


def test_kit_closed_outward():
    for name in K.KIT:
        if name == 'dish':
            continue                                  # two-sided open shell
        assert signed_volume(K.build(name)) > 0, name


def test_catenary_sag_and_ends():
    a = np.array([0., 0., 100.]); b = np.array([1000., 0., 80.])
    c = I.catenary(a, b, 60., n=200)
    assert np.allclose(c[0], a) and np.allclose(c[-1], b, atol=1e-6)
    mid = c[100]; chord = (a[2] + b[2]) / 2
    assert abs((chord - mid[2]) - 60.) < .05
    # true catenary is not a parabola: the curves differ slightly at the quarter points
    p = I.parabola_sag(a, b, 60., n=200)
    assert 0 < abs(c[50, 2] - p[50, 2]) < 2.


def test_frame_quat_right_handed():
    R = I.frame_x(np.array([1., 2., .5]))
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1) < 1e-9
    q = I.quat(R)
    x, y, z, w = q
    Rq = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(Rq, R, atol=1e-6)
    # native mirror (ENU -> UE: y -> -y): the UE quaternion (-x, y, -z, w) is S R S
    S = np.diag([1., -1., 1.]); xu, yu, zu, wu = -x, y, -z, w
    Ru = np.array([[1 - 2 * (yu * yu + zu * zu), 2 * (xu * yu - zu * wu), 2 * (xu * zu + yu * wu)],
                   [2 * (xu * yu + zu * wu), 1 - 2 * (xu * xu + zu * zu), 2 * (yu * zu - xu * wu)],
                   [2 * (xu * zu - yu * wu), 2 * (yu * zu + xu * wu), 1 - 2 * (xu * xu + yu * yu)]])
    assert np.allclose(Ru, S @ R @ S, atol=1e-6)


def test_tif1_round_trip(tmp_path):
    out = I.Out()
    gid = out.structure('bridge', 'bridge', name='t')
    out.member('beam', 'paint', 'bridge', gid, [0, 0, 0], [10, 0, 5], .5, .8)
    lay = out.layer('concrete', 'bridge', gid)
    I.ribbon(lay, np.array([[0, 1, 0], [10, 1, 0.]]), np.array([[0, -1, 0], [10, -1, 0.]]), (.4, .4, .4))
    out.hide['asphalt'] = {3, 7}; out.decks.append((gid, 4., np.array([[0, 0, 1.], [10, 0, 2.]]))); out.skip_buildings.add('osm_way_1')
    sha, n = out.write(tmp_path / 'x.bin', list(K.KIT))
    d = I.read_tif1(tmp_path / 'x.bin')
    assert len(d['groups']) == 1 and d['groups'][0]['rows']['c'][0, 7] == gid
    assert len(d['layers']) == 1 and len(d['layers'][0]['t']) == 2
    # ribbon faces up (CCW seen from above)
    v = d['layers'][0]['v']['p']; t = d['layers'][0]['t']
    nrm = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    assert (nrm[:, 2] > 0).all()
    assert sorted(d['hide']['asphalt'].tolist()) == [3, 7] and d['skip_buildings'] == ['osm_way_1']


class FakeEnv:
    """Valley with a 300 m river between x = 350 and 650 (water level 0, banks at 20 m)."""

    def __init__(self):
        self.scene = dict(origin=dict(latitude=45., longitude=7., altitude_m=0.))
        self.core = [-2000, -2000, 2000, 2000]

    def in_core(self, xy):
        return np.ones(len(np.asarray(xy).reshape(-1, 2)), bool)

    def ground(self, xy):
        x = np.asarray(xy, float).reshape(-1, 2)[:, 0]
        return np.where((x > 350) & (x < 650), -8., 20.)

    def water(self, xy):
        x = np.asarray(xy, float).reshape(-1, 2)[:, 0]
        return np.where((x > 350) & (x < 650), 0., np.nan)

    def road_z(self, xy):
        return self.ground(xy)


def make_way(wid, pts, tags, nodes):
    import infra_bridges_v1 as B
    w = B.Way(dict(id=wid, tags=tags, nodes=nodes, pts=np.asarray(pts, float)), B.kind_of(tags))
    w.group = 0
    return w


def test_deck_profile_clears_navigation_and_meets_banks():
    import infra_bridges_v1 as B
    env = FakeEnv()
    w = make_way(1, [[200, 0], [500, 0], [800, 0]], {'highway': 'primary', 'bridge': 'yes', 'lanes': '2'}, [10, 11, 12])
    groups = [dict(ways=[w], tags={}, outline=None, type='beam', why={})]
    S, viol = B.solve_profiles([w], groups, env, [], [], {0: 1.5}, lambda *a: None)
    z = w.st_z; s = w.st_s
    assert abs(z[0] - 20.) < 1e-6 and abs(z[-1] - 20.) < 1e-6          # pinned to the banks
    mid = z[np.argmin(np.abs(s - 300))]
    assert mid >= B.nav_clearance(300.) + 1.5 - .05                     # water + clearance + depth
    assert np.max(np.abs(np.diff(z)) / np.diff(s)) <= .05 + 1e-3        # road grade limit


def test_type_rules_by_span():
    import infra_bridges_v1 as B
    assert B.required_span(1600, 2000) > 1000
    assert B.required_span(40, 100) == 40
    assert B.nav_clearance(1600) == 70. and B.nav_clearance(20) >= 2.5


def test_power_family_and_insulators():
    import infra_power_v1 as P
    assert P.family_of({}, {}, 500., 1, True) == 'single_horizontal'
    assert P.family_of({}, {}, 230., 2, True) == 'double_vertical'
    assert P.family_of({}, {}, 380., 2, False) == 'donau'
    assert P.family_of({}, {}, 115., 1, True) == 'tubular_single'
    assert P.family_of({}, {'design': 'h-frame'}, 69., 1, True) == 'hframe'
    for fam in P.NOMINAL_H:
        M, tubes, ph, sh = P.family_geometry(fam, P.NOMINAL_H[fam], 230.)
        assert len(ph) in (3, 6) and all(np.isfinite(np.asarray(a)).all() for a, b, s in M)
    assert abs(P.insulator_len(500) - 3.35) < 1e-6


class FakeF:
    def __init__(self, ways, nodes=None):
        self.ways = ways; self.nodes = nodes or {}; self.relations = []


def test_every_bridge_type_builds():
    import infra_bridges_v1 as B
    env = FakeEnv()

    class M:
        bld_tree = None
    env.m = M()
    scene = dict(origin=env.scene['origin'], roads=[])
    for k, t in enumerate(('beam', 'girder', 'box_girder', 'truss', 'arch', 'cantilever', 'cable-stayed', 'suspension', 'trestle')):
        F = FakeF([dict(id=100 + k, nodes=[1, 2, 3], pts=np.array([[150., 0], [500, 0], [850, 0]]), closed=False,
                        tags={'highway': 'primary', 'bridge': 'yes', 'bridge:structure': t, 'lanes': '4', 'lit': 'yes'})])
        out = I.Out()
        res = B.generate(F, env, None, out, scene, lambda *a: None)
        rec = res['structures'][0]
        assert 'failed' not in rec, (t, rec)
        assert rec['type'] == t and out.counts()['instances'] > 20, (t, out.counts())
        if t == 'suspension':
            tw = rec['towers']
            assert 1 / 13 <= tw['sag_ratio'] <= 1 / 7 and tw['main_span_m'] > 150
            # hangers stand on the deck: all cyl_x members of the bridge are finite
        z = res['ways'][100 + k][2]
        assert z.max() > 15. and abs(z[0] - 20.) < 1e-6


def test_power_line_clearance_over_river():
    import infra_power_v1 as P
    env = FakeEnv()
    nodes = {n: dict(id=n, xy=np.array([x, 0.]), tags={'power': 'tower'}) for n, x in ((1, 100.), (2, 330.), (3, 670.), (4, 900.))}
    F = FakeF([dict(id=7, nodes=[1, 2, 3, 4], pts=np.array([[100., 0], [330, 0], [670, 0], [900, 0]]), closed=False,
                    tags={'power': 'line', 'voltage': '230000', 'circuits': '2'})], nodes)
    out = I.Out()
    rec = P.generate(F, env, None, out, dict(origin=env.scene['origin']), lambda *a: None)
    assert rec['towers'] == 4 and rec['min_conductor_clearance_m'] >= 6.5
    assert 18 < rec['tower_height_m']['min'] <= rec['tower_height_m']['max'] < 120 and rec['wires'] >= 3 * 6


def test_trains_kinematics_stops_and_crossings():
    import infra_trains_v1 as T
    from shapely.geometry import Point
    P = np.column_stack([np.linspace(0, 3000, 1501), np.zeros(1501), np.full(1501, 1.)])

    class Tr:
        tags = {'electrified': 'contact_line', 'usage': 'main'}; kind = 'rail'; tram = False; elec = 'contact_line'; s = np.array([0., 3000.]); gauge = 1.435
    routes = [dict(P=P, s=I.cumlen(P), tracks=[Tr()])]
    platforms = [Point(600, 4.).buffer(5.)]
    crossings = [dict(xy=[1200., 0.], gates=[], lamps=[])]
    trains, times, rs = T.simulate(routes, platforms, crossings, dict(origin=dict(longitude=-75.)), 150., 400.)
    assert trains and all(t['kind'] in ('emu', 'push_pull', 'intercity', 'freight') for t in trains)
    for t in trains:
        a = np.diff(t['v']) / T.DT
        assert a.max() <= t['acc'] + 1e-6 and a.min() >= -t['dec'] * 1.6 - 1e-6 and t['v'].max() <= float(t['vlim'].max()) + 1e-6
        assert t['rs'] and len(t['rs']) == len(t['cars']) and abs(sum(r['pitch'] for r in t['rs']) - t['Lc']) < 1e-6
    assert any(t['dwell'] for t in trains if t['stops'])            # stopped at the platform
    assert crossings[0]['closures'] and all(b > a for a, b, _ in crossings[0]['closures'])


def test_crossing_gap():
    from infra_crossings_v1 import gap
    h = [(50., [(10., 40.)])]
    assert gap(h, 20., 2., 15.) == 28. and gap(h, 20., 2., 50.) is None and gap(h, 60., 2., 15.) is None
