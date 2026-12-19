"""MIT. Lane model / conventions unit checks (no scene data needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from lane_model_v1 import conventions, lane_layout, lane_offsets, default_turns, movement_kind, turn_angle  # noqa: E402


def test_driving_side_and_colours():
    assert conventions(39.75, -104.99)['driving_side'] == 'right'           # Denver
    assert conventions(39.75, -104.99)['centre_colour'] == 'yellow'
    nairobi = conventions(-1.29, 36.82)
    assert nairobi['driving_side'] == 'left' and nairobi['edge_colour'] == 'yellow'
    assert conventions(51.5, -0.12)['driving_side'] == 'left'               # London
    assert conventions(48.85, 2.35)['driving_side'] == 'right'              # Paris
    assert conventions(48.85, 2.35)['centre_colour'] == 'white'
    assert conventions(35.68, 139.69)['driving_side'] == 'left'             # Tokyo
    assert conventions(14.6, 121.0)['driving_side'] == 'right'              # Manila (exception inside the Indonesia box)


def test_lane_counts_and_turns():
    conv = conventions(39.75, -104.99)
    oneway = lane_layout({'tags': {'highway': 'primary', 'lanes': '3', 'oneway': 'yes', 'turn:lanes': 'left|through|through;right'}, 'oneway': True}, conv)
    assert oneway['forward'] == 3 and oneway['backward'] == 0 and oneway['turn_forward'][0] == ['left']
    five = lane_layout({'tags': {'highway': 'secondary', 'lanes': '5'}, 'oneway': False}, conv)
    assert five['centre'] == 1 and five['forward'] == 2 and five['backward'] == 2     # US two-way left-turn lane
    split = lane_layout({'tags': {'highway': 'tertiary', 'lanes': '3', 'lanes:forward': '2', 'lanes:backward': '1'}, 'oneway': False}, conv)
    assert (split['forward'], split['backward']) == (2, 1)
    rev = lane_layout({'tags': {'highway': 'primary', 'oneway': '-1', 'lanes': '2'}, 'oneway': True}, conv)
    assert rev['forward'] == 2


def test_offsets_respect_driving_side():
    right = conventions(39.75, -104.99); left = conventions(-1.29, 36.82)
    road = {'tags': {'highway': 'secondary', 'lanes': '4'}, 'oneway': False}
    o_r = lane_offsets(lane_layout(road, right), 14., right)
    o_l = lane_offsets(lane_layout(road, left), 14., left)
    assert all(o > 0 for o, _ in o_r['forward']) and all(o < 0 for o, _ in o_r['backward'])
    assert all(o < 0 for o, _ in o_l['forward']) and all(o > 0 for o, _ in o_l['backward'])
    assert 3.0 <= o_r['lane_width_m'] <= 3.7


def test_turn_classification():
    assert movement_kind(turn_angle((1, 0), (0, 1))) == 'left'
    assert movement_kind(turn_angle((1, 0), (0, -1))) == 'right'
    assert movement_kind(turn_angle((1, 0), (1, .1))) == 'through'
    assert movement_kind(turn_angle((1, 0), (-1, 0.01))) == 'uturn'
    lanes = default_turns(3, ['left', 'through', 'right'], 'right')
    assert 'left' in lanes[0] and 'right' in lanes[2] and lanes[1] == {'through'}
    lanes = default_turns(2, ['left', 'through', 'right'], 'left')
    assert 'left' in lanes[0] and 'right' in lanes[1]
