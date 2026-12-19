"""Synthetic checks for tools/osm_align_v1.py and tools/building_structures_v1.py."""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import osm_align_v1 as A  # noqa: E402
import building_structures_v1 as BS  # noqa: E402


def box(cx, cy, w, h):
    return [[cx - w / 2, cy - h / 2, 0], [cx + w / 2, cy - h / 2, 0], [cx + w / 2, cy + h / 2, 0], [cx - w / 2, cy + h / 2, 0]]


def scene():
    t = dict(width=11, height=11, west_m=-200.0, east_m=200.0, south_m=-200.0, north_m=200.0, heights_m=[0.0] * 121)
    roads = [dict(id='r_main', points=[[-150, 0, 0], [0, 0, 0], [150, 0, 0]], width_m=7.4, tags=dict(highway='residential'), oneway=False),
             dict(id='r_side', points=[[0, 0, 0], [0, 150, 0]], width_m=7.4, tags=dict(highway='residential'), oneway=False)]
    blds = []
    # a row of houses on both sides of the main road, the north row mapped 2.5 m too far south (onto the carriageway)
    for i, x in enumerate(range(-120, 121, 20)):
        if abs(x) < 15:
            continue
        blds.append(dict(id=f'n{i}', footprint=box(x, 6.5, 10, 8), height_m=6, tags=dict(building='yes')))
        blds.append(dict(id=f's{i}', footprint=box(x, -11.0, 10, 8), height_m=6, tags=dict(building='yes')))
    return dict(name='synthetic', terrain=t, roads=roads, buildings=blds, radius_m=200)


def test_plan_resolves_conflicts_and_keeps_junctions():
    s = scene()
    p = A.plan(s)
    before, after = p['diagnosis']['before'], p['diagnosis']['after']
    assert before['pairs'] > 0
    assert after['overlap_m2'] < 0.2 * before['overlap_m2']
    s2 = copy.deepcopy(s)
    A.apply(s2, p)
    # the junction node shared by both ways is still shared
    ends = {tuple(q[:2]) for q in s2['roads'][1]['points']}
    assert any(tuple(q[:2]) in ends for q in s2['roads'][0]['points'])
    for b in s2['buildings']:
        if b.get('align_v1'):
            assert max(abs(v) for v in b['align_v1']['offset_m']) <= A.BUILDING_MAX_SHIFT_M + 1e-6


def test_open_structures_and_passable():
    b = dict(id='c', footprint=box(0, 0, 6, 5), height_m=6.2, height_source='inferred', tags=dict(building='carport'),
             roof_detail=dict(wall_ring=[q[:2] + [6.2] for q in box(0, 0, 6, 5)], vertices=[q[:2] + [6.2] for q in box(0, 0, 6, 5)]))
    spec = BS.open_spec(b, [], [])
    b['open_structure_v1'] = spec
    assert spec['clearance_m'] == 2.4 and abs(b['height_m'] - 2.55) < 1e-6
    assert len(spec['posts']) >= 4
    assert BS.passable(b, 'vehicle') and BS.passable(b, 'pedestrian')
    shelter = dict(id='s', footprint=box(0, 0, 3, 2), height_m=3, tags=dict(building='yes', amenity='shelter', shelter_type='public_transport'))
    assert BS.is_open(shelter) and not BS.passable(shelter, 'vehicle')
    hut = dict(id='h', footprint=box(0, 0, 3, 2), height_m=3, tags=dict(building='hut', amenity='shelter', shelter_type='basic_hut'))
    assert not BS.is_open(hut)
