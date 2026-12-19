"""MIT. Unit checks for tools/scene_qa_v1.py on a tiny synthetic scene (no scene files, no Unreal)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import scene_qa_v1 as qa  # noqa: E402


def square(cx, cy, h):
    return [[cx - h, cy - h, 0], [cx + h, cy - h, 0], [cx + h, cy + h, 0], [cx - h, cy + h, 0]]


def scene():
    n = 11  # 10 m cells over +-50 m, flat ground at 0 m except a 1 m bump in one cell (triangle != bilinear there)
    z = np.zeros((n, n)); z[5, 5] = 1.0
    lake_v, lake_f = [], []
    for k, (x, y) in enumerate([(10, -40), (45, -40), (45, -5), (10, -5)]):
        lake_v.append([x, y, 0.5])
    lake_f = [0, 1, 2, 0, 2, 3]
    road = dict(vertices=[[-50, 18, .02], [50, 18, .02], [50, 22, .02], [-50, 22, .02]], triangles=[0, 1, 2, 0, 2, 3],
                baked_terrain_height=True)
    return dict(name='qa_synthetic', terrain=dict(width=n, height=n, west_m=-50, east_m=50, south_m=-50, north_m=50,
                                                  heights_m=z.ravel().tolist()),
                inland_water=dict(bodies=[dict(id='lake', water_type='lake', water_kind='standing', vertices=lake_v,
                                               triangles=lake_f)]),
                road_surfaces=dict(asphalt=road),
                roads=[dict(id='r', points=[[-50, 20, 0], [50, 20, 0]], width_m=4, tags={'highway': 'residential'})],
                buildings=[dict(id='house_in_lake', footprint=square(30, -25, 3), height_m=6, tags={'building': 'yes'}),
                           dict(id='houseboat', footprint=square(20, -30, 2), height_m=4, tags={'building': 'houseboat'}),
                           dict(id='dry', footprint=square(-30, -30, 5), height_m=6, tags={'building': 'yes'}),
                           dict(id='overlap', footprint=square(-27, -30, 4), height_m=6, tags={'building': 'yes'})],
                vegetation=dict(instances=[dict(id='tree_road', position=[0, 20, 0], height_m=10),
                                           dict(id='tree_ok', position=[-10, 0, 0], height_m=10),
                                           dict(id='tree_house', position=[-30, -30, 0], height_m=10)]),
                street_lighting=dict(fixtures=[dict(id='lamp_lake', position=[35, -10, 0], height_m=8)]),
                utilities=dict(poles=[dict(id='pole_lake', position=[38, -12, 0], height_m=9)], spans=[]))


def run():
    m = qa.SceneModel(scene())
    m.asphalt_near = qa._dilate(m.asphalt, 2)
    rep = qa.Report(20)
    qa.check_buildings(m, rep); qa.check_points(m, rep)
    return m, rep.json()


def test_rendered_terrain_is_the_triangle_split():
    m, _ = run()
    # bump node at (0, 0): bilinear and the runtime triangles agree on the node, differ inside the cells around it
    assert abs(m.rendered([[0, 0]])[0] - 1.0) < 1e-9 and abs(m.bilinear([[0, 0]])[0] - 1.0) < 1e-9
    assert abs(m.rendered([[5, 5]])[0] - m.bilinear([[5, 5]])[0]) > 0.1


def test_buildings_in_water_overlap_and_trees():
    _, cats = run()
    water = {it['id']: it for it in cats['building_in_water']['items']}
    assert water['house_in_lake']['severity'] == 'high' and water['houseboat']['severity'] == 'info'
    assert 'dry' not in water
    assert cats['building_overlap']['counts']['high'] == 1
    assert [it['id'] for it in cats['tree_on_road']['items']] == ['tree_road']
    assert [it['id'] for it in cats['tree_in_building']['items']] == ['tree_house']
    # street lights on ground under water are culled natively (TruthStreetLights.cpp); utility poles are not
    assert [it['id'] for it in cats['object_in_water']['items']] == ['pole_lake']


def test_travel_blockers():
    blocked = qa.travel_blockers(scene())
    bld, water = blocked([[-30, -30], [30, -25], [0, 20], [30, -10]])
    assert bld.tolist() == [True, True, False, False]
    assert water.tolist() == [False, True, False, True]
