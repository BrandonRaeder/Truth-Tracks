"""Original MIT. Hash-bound vehicle contact metadata and explicit-distance rider IK.

This does not animate a vehicle's joined static FBX wheels, pedals or steering.
It supplies reproducible landmark/contact targets to the existing CPU rig.
"""
import copy
import math
from human_motion import Body, finite_point, rider_pose


def validate_profile(profile):
    if profile.get('schema') != 'truthtracks_rider_asset_contacts_v1' or profile.get('kind') not in {'bicycle', 'motorcycle'}:
        raise ValueError('Explicit supported rider asset profile required')
    anchors = profile['anchors']
    for name in ('seat', 'left_grip', 'right_grip', 'left_foot', 'right_foot'):
        finite_point(anchors[name])
    if not anchors['left_grip'][1] > anchors['right_grip'][1] or not anchors['left_foot'][1] > anchors['right_foot'][1]:
        raise ValueError('Contact side identities must use canonical +Y left')
    if profile['kind'] == 'bicycle':
        finite_point(anchors['crank_center'])
        for name, lo, hi in (('crank_radius_m', .08, .25), ('wheel_radius_m', .15, .55),
                             ('wheel_turns_per_crank_turn', .5, 6.), ('pedal_half_spacing_m', .04, .25),
                             ('initial_crank_phase_rad', -math.pi, math.pi)):
            value = anchors[name]
            if type(value) not in (float, int) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError('Invalid bicycle contact metadata: ' + name)
    return profile


def profile_rider_pose(position_enu_m, quaternion_xyzw, profile, distance_m, body=Body(), torso_lean_deg=30.):
    """Fit the unchanged exact two-bone CPU solver to explicit measured contacts.

    FLU forward travel rotates a rolling wheel about +Y. With x=R*cos(phi),
    z=R*sin(phi), phi therefore DECREASES with positive travel. Initial source
    crank phase and actual pedal spacing are preserved rather than reset.
    """
    validate_profile(profile)
    if not math.isfinite(distance_m):
        raise ValueError('Finite signed vehicle travel required')
    anchors = copy.deepcopy(profile['anchors'])
    phase = None
    if profile['kind'] == 'bicycle':
        phase = math.remainder(anchors['initial_crank_phase_rad'] - distance_m /
                               (anchors['wheel_radius_m'] * anchors['wheel_turns_per_crank_turn']), math.tau)
        center = anchors['crank_center']
        for name, side, offset in (('left_foot', 1, 0.), ('right_foot', -1, math.pi)):
            anchors[name] = [center[0] + anchors['crank_radius_m'] * math.cos(phase + offset),
                             center[1] + side * anchors['pedal_half_spacing_m'],
                             center[2] + anchors['crank_radius_m'] * math.sin(phase + offset)]
    # Motorbike mode accepts explicit instantaneous foot contacts; reuse its IK
    # without changing the legacy prototype bicycle phase/spacing behavior.
    result = rider_pose(position_enu_m, quaternion_xyzw, anchors, distance_m, kind='motorcycle',
                        body=body, torso_lean_deg=torso_lean_deg)
    result.update(state='cycle' if profile['kind'] == 'bicycle' else 'motorcycle_seated',
                  crank_phase_rad=phase, rider_profile_id=profile['id'],
                  scope='CPU landmark/contact fit only. Static joined vehicle FBX, wheel/pedal/steering animation and native rider rig acceptance remain separate.')
    return result
