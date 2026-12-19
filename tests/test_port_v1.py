"""MIT. Offline tests for port v1 (tools/port_v1.py): terminal detection, quay runs, classification, container yard
layout, quay cranes and docked ships on synthetic worlds (no Unreal, no network, no real place data). The same synthetic
port is also rotated, moved to another continent and stripped of its port tags to show nothing is location specific."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import industrial_v1 as ind  # noqa: E402
import port_v1 as P  # noqa: E402


class FakeOsm:
    """Minimal stand-in for industrial_v1.Osm: lists of (key, geometry, tags)."""

    def __init__(self, nodes=(), areas=(), lines=()):
        self.nodes, self.areas, self.lines = list(nodes), list(areas), list(lines)

    def node_features(self, pred):
        return [(k, g, t) for k, g, t in self.nodes if pred(t)]

    def area_features(self, pred):
        return [(k, g, t) for k, g, t in self.areas if pred(t)]

    def line_features(self, pred):
        out = [(k, g, t) for k, g, t in self.lines if pred(t)]
        out += [(k, LineString(list(g.exterior.coords)), t) for k, g, t in self.areas if pred(t)]   # closed ways are ways too
        return out


def world(rot=0., lat=47.5, lon=-122.3, tags=None, cranes=0, tanks=0, bridge=False, water_level=0.):
    """Terminal 800 x 500 m south of a straight quay (y = 0), open water north of it; optionally rotated by rot deg."""
    R = lambda g: affinity.rotate(g, rot, origin=(0, 0))
    term = R(box(-400, -500, 400, 0))
    water = R(box(-790, 0, 790, 790))
    tags = {'landuse': 'industrial', 'industrial': 'port'} if tags is None else tags
    areas = [('way/1', term, tags)]
    nodes = []
    for i in range(cranes):
        nodes.append((f'node/{i}', R(Point(-300 + i * 100, -19)), {'man_made': 'crane', 'crane:type': 'portal_crane', 'height': '110'}))
    for i in range(tanks):
        areas.append((f'way/t{i}', R(Point(-300 + i * 40, -300).buffer(12)), {'man_made': 'storage_tank'}))
    roads = []
    if bridge:
        roads.append({'id': 'b', 'points': [list(R(Point(250, -50)).coords[0]), list(R(Point(250, 790)).coords[0])], 'width_m': 12,
                      'tags': {'highway': 'primary', 'bridge': 'yes'}})
    scene = dict(origin=dict(latitude=lat, longitude=lon), radius_m=795., name='synthetic', buildings=[], roads=roads,
                 coast=dict(water_polygons=[[list(c) for c in water.exterior.coords]], water_surface_local_m=water_level))
    return scene, FakeOsm(nodes, areas)


# commercial fleet hull dimensions (data/assets/vehicles/commercial_fleet_v1/runtime_catalog.json), fixed here so the
# tests do not depend on the asset catalogue being present
FLEET = {k: dict(length_m=L, beam_m=B, draft_m=D, vessel_type=k, parts={'Body': {'path': f'/Game/Vehicles/CommercialFleetV1/Meshes/SM_{k}_Body'}})
         for k, L, B, D in (('CommercialContainerShip', 260., 32.2, 11.5), ('CommercialBulkCarrier', 190., 32.2, 11.),
                            ('CommercialTanker', 228., 32.2, 12.2), ('CommercialCoaster', 90., 14., 5.5), ('CommercialBarge', 76., 16.5, 3.),
                            ('CommercialTug', 30., 11., 4.5), ('CommercialSupplyVessel', 80., 18., 6.))}


def run(scene, osm, seed=0):
    ctx = P.PortCtx(scene, osm, ind.Imagery(scene), seed)
    ctx.fleet = FLEET
    terms, counts = P.build(ctx)
    return ctx, terms, counts


def by(ctx, cls):
    return [o for o in ctx.objects if o['cls'] == cls]


def test_straight_runs_split_at_corners():
    ln = LineString([(0, 0), (300, 0), (300, 250), (304, 400)])     # last vertex within 4 m of the chord: one run
    runs = P.straight_runs(ln)
    assert len(runs) == 2
    assert abs(runs[0].length - 300) < 1e-6 and runs[1].length > 140


def test_quay_run_detected_with_water_side_and_prior_depth():
    scene, osm = world(cranes=3)
    ctx, terms, _ = run(scene, osm)
    t = [t for t in terms if t['kind'] != 'none']
    assert len(t) == 1
    runs = t[0]['runs']
    assert len(runs) == 1 and 760 <= runs[0]['length'] <= 805
    r = runs[0]
    nx, ny = -math.sin(r['ang']) * r['side'], math.cos(r['ang']) * r['side']
    assert ny > .99                                   # water is north of the quay
    assert r['depth'] is None and r['depth_source'] == 'prior'   # no bathymetry in the synthetic scene


@pytest.mark.parametrize('kw,kind', [
    (dict(cranes=3), 'container'),
    (dict(tags={'landuse': 'industrial', 'industrial': 'port', 'name': 'Example Container Terminal'}), 'container'),
    (dict(tags={'landuse': 'industrial', 'industrial': 'port', 'name': 'Bulk Cement Wharf'}), 'dry_bulk'),
    (dict(tags={'landuse': 'industrial', 'industrial': 'oil'}, tanks=6), 'liquid_bulk'),
    (dict(tags={'landuse': 'industrial'}), 'general'),
])
def test_classification(kw, kind):
    scene, osm = world(**kw)
    _, terms, _ = run(scene, osm)
    assert [t['kind'] for t in terms] == [kind]


def test_container_yard_layout():
    scene, osm = world(cranes=0, tags={'landuse': 'industrial', 'industrial': 'port', 'cargo': 'container'})
    ctx, terms, counts = run(scene, osm)
    t = terms[0]
    assert t['kind'] == 'container' and t['yard']['containers'] > 3000
    term = box(-400, -500, 400, 0)
    tiers = []
    for o in by(ctx, 'shipping_container'):
        cx, cy, a = o['xy'][0], o['xy'][1], math.radians(o['yaw'])
        stacks = {}
        for p in o['parts']:
            assert p[0] in ('container_20', 'container_40')
            x, y = P.from_local(p[1], p[2], cx, cy, a)
            L = P.L20 if p[0] == 'container_20' else P.L40
            assert term.buffer(-7.5).contains(P.rect(x, y, a, L, P.W_ISO)), 'container outside the yard'
            assert y < -55, 'container on the quay apron'
            stacks.setdefault((round(x, 1), round(y, 1)), []).append(p)
        for st in stacks.values():
            zs = sorted(p[3] for p in st)
            assert zs[0] == 0.0
            tiers.append(len(st))
            h = P.H_STD if st[0][0] == 'container_20' else P.H_HC * st[0][9]
            assert all(abs(b - a - h) < 1e-3 for a, b in zip(zs, zs[1:])), 'stack tiers not stacked flush'
    assert 1 <= min(tiers) and max(tiers) <= 6
    assert 2.0 <= np.mean(tiers) <= 5.0
    # blocks are parallel to the quay (yaw 0 or 180 for an east-west quay)
    assert all(abs(math.sin(math.radians(o['yaw']))) < 1e-3 for o in by(ctx, 'shipping_container'))
    # 40 ft: high cube and standard heights both present; 20 ft boxes present
    hs = {round(p[9], 3) for o in by(ctx, 'shipping_container') for p in o['parts'] if p[0] == 'container_40'}
    assert {1.0, round(P.H_STD / P.H_HC, 3)} <= hs
    assert any(p[0] == 'container_20' for o in by(ctx, 'shipping_container') for p in o['parts'])


def test_sts_spacing_and_pose():
    scene, osm = world(tags={'landuse': 'industrial', 'industrial': 'port', 'cargo': 'container'})
    ctx, terms, _ = run(scene, osm)
    sts = sorted(by(ctx, 'gantry_crane'), key=lambda o: o['xy'][0])
    assert 5 <= len(sts) <= 10                          # ~ one per 80-120 m of 800 m quay
    gaps = np.diff([o['xy'][0] for o in sts])
    assert gaps.min() > 60
    for o in sts:
        assert abs(o['xy'][1] + (P.G_STS + 3)) < 1e-3   # waterside rail 3 m behind the quay edge
        assert abs(o['yaw'] % 360 - 180) < 1e-3          # mesh local -Y (boom side) points north, over the water
        assert o['pose'] in ('working', 'raised')
        assert o['parts'][0][0] == ('sts_working' if o['pose'] == 'working' else 'sts_raised')
    # cranes over a docked container ship are mostly working
    ships = [o for o in by(ctx, 'ship') if o['kind'] == 'container_ship']
    over = [o for o in sts if any(abs(o['xy'][0] - s['xy'][0]) < s['length_m'] / 2 for s in ships)]
    if over:
        assert sum(o['pose'] == 'working' for o in over) >= .5 * len(over)


def test_mapped_cranes_are_used():
    scene, osm = world(cranes=4)
    ctx, terms, _ = run(scene, osm)
    sts = by(ctx, 'gantry_crane')
    assert len(sts) == 4 and all(o['mapped'] for o in sts)
    assert all(abs(o['height_m'] - P.STS_RAISED_H * min(1.15, 110 / P.STS_RAISED_H)) < .01 for o in sts)


def test_ships_float_alongside_and_seed_changes_occupancy():
    occ = set()
    for seed in range(12):
        scene, osm = world(cranes=3)
        ctx, terms, _ = run(scene, osm, seed)
        water = box(-790, 0, 790, 790)
        for o in by(ctx, 'ship'):
            fp = P.rect(o['xy'][0], o['xy'][1], math.radians(o['yaw']), o['length_m'], o['beam_m'])
            assert fp.within(water.buffer(.5)), 'hull on land'
            assert o['sup'] == 'abs' and o['z'] == 0.0     # at the water level
            assert abs(math.sin(math.radians(o['yaw']))) < 1e-6   # parallel to the east-west quay
            if o['kind'] != 'tug':
                assert abs(fp.bounds[1] - P.FENDER_GAP) < .05      # fender gap off the quay face
            assert o['parts'][0][0].startswith('ship:')
        occ.add(tuple(sorted((round(o['xy'][0]), o['kind']) for o in by(ctx, 'ship'))))
    assert len(occ) >= 4, 'seed does not change occupancy'


def test_tide_follow_only_with_tides():
    scene, osm = world(cranes=3)
    scene['coastal_tides'] = {'status': 'ready'}
    ctx, _, _ = run(scene, osm, seed=3)
    assert all(o.get('tide_follow') for o in by(ctx, 'ship'))
    scene, osm = world(cranes=3)
    ctx, _, _ = run(scene, osm, seed=3)
    assert not any(o.get('tide_follow') for o in by(ctx, 'ship'))


def test_no_ship_under_a_bridge():
    for seed in range(8):
        scene, osm = world(cranes=3, bridge=True)
        ctx, _, _ = run(scene, osm, seed)
        deck = LineString([(250, -50), (250, 790)]).buffer(9)
        for o in by(ctx, 'ship'):
            assert not P.rect(o['xy'][0], o['xy'][1], math.radians(o['yaw']), o['length_m'], o['beam_m']).intersects(deck)


def test_no_false_positive_on_residential_coast():
    scene, osm = world(tags={'landuse': 'residential'})
    ctx, terms, _ = run(scene, osm)
    assert terms == [] and ctx.objects == []


def test_no_port_without_water():
    scene, osm = world(cranes=3)
    scene['coast'] = {}
    ctx = P.PortCtx(scene, osm, ind.Imagery(scene))
    assert ctx.water is None


def test_location_and_rotation_independent():
    base = None
    for rot, lat, lon in ((0, 47.5, -122.3), (33, 47.5, -122.3), (-71, 53.5, 9.9), (120, -33.9, 151.2)):
        scene, osm = world(rot=rot, lat=lat, lon=lon, cranes=3)
        ctx, terms, _ = run(scene, osm)
        k = (terms[0]['kind'], len(by(ctx, 'gantry_crane')), len(terms[0]['runs']))
        base = base or k
        assert k == base
        # cranes stay on the quay line in the rotated frame
        for o in by(ctx, 'gantry_crane'):
            u, v = ind.to_local(o['xy'][0], o['xy'][1], 0, 0, math.radians(rot))
            assert abs(v + (P.G_STS + 3)) < .2 or abs(v + 19) < 1.5
    # regional yard-equipment priors differ (Europe / Oceania vs North America) but every system is valid
    assert set(P.YARD_PRIOR) >= {'europe', 'north_america', 'asia', 'oceania', 'other'}


def test_region():
    assert P.region(47.6, -122.3) == 'north_america' and P.region(53.5, 9.9) == 'europe'
    assert P.region(1.3, 103.8) == 'asia' and P.region(-33.9, 151.2) == 'oceania'
