"""MIT. Wildlife v2 bodies: birds in flight + regional gap fillers, original procedural (CC0) models on the wildlife v1 body kit.

Importing this module registers the models in wildlife_bodies_v1.MODELS (tools/bake_wildlife_v1_blender.py imports it), so the
v1 bake / import pipeline handles them unchanged:
  birds    goose (greylag / Canada / domestic white), swallow (barn swallow / house martin / tree swallow), swift (common / pallid /
           chimney swift), stork (white stork / common crane / sandhill crane: flies with the neck stretched out), chicken (village hens,
           rooster)
  mammals  donkey, pig (village / farm pigs), squirrel (tree squirrels)
Flap clips are baked at the species' cruise wingbeat frequency (rate_hz); the runtime scales the clip rate with the flight state
(take-off / climb / slow flight beat faster, Source/TruthTracks/TruthWildlifeFlight.cpp WingbeatHz).
Same conventions as wildlife_bodies_v1 (metres, +x forward, +y left, +z up; origin on the ground under the body).
"""
from __future__ import annotations

import math

import numpy as np

from wildlife_bodies_v1 import (CAT, DUCK, HERON, HORSE, SHEEP, Clip, Part, _blade, bird_clips, bird_paint, build_bird, build_quadruped, deg, eye_colour, fbm,
                                finish_fur, gait, hoof_colour, horse_like_clips, kmask, lc, mammal_base, mane_extra, mix, plumage_detail, put, quad_gait_clip,
                                quad_pose, register, scale_spec, smooth, streak, ungulate_clips, worley)

_BIRD_LEN_KEYS = ('body_len', 'body_w', 'body_d', 'tail_t', 'feather_t', 'head_r', 'head_len', 'bill_len', 'bill_w', 'bill_d', 'bill_hook', 'eye_r',
                  'tail_len', 'tail_w0', 'tail_w1', 'tail_blade_w', 'hum', 'fore', 'hand', 'semispan', 'wing_t', 'sec_len', 'sec_w', 'prim_w', 'tip_back',
                  'tip_bulge', 'tip_inset', 'le_fwd', 'le_hand_back', 'foot_y', 'foot_x', 'femur', 'tibia', 'tarsus', 'toe', 'toe_r', 'leg_r', 'thigh_r',
                  'walk_stride', 'walk_lift', 'waterline', 'swim_bob', 'swim_stride', 'paddle', 'swim_foot_back', 'peck_x', 'peck_z', 'hop_stride', 'hop_h',
                  'walk_head_amp', 'walk_bob', 'flap_bob', 'strike_x')
_BIRD_VEC_KEYS = ('body_c', 'head_c', 'shoulder', 'hip', 'covert_chord', 'neck_r', 'neck_bend')


def scale_bird(S, k, **over):
    """Uniformly scale a bird spec by k (lengths; speeds by sqrt(k); angles / fractions / rates unchanged) -> new spec."""
    q = dict(S)
    for key in _BIRD_LEN_KEYS:
        if key in q and isinstance(q[key], (int, float)) and not isinstance(q[key], bool): q[key] = q[key] * k
    for key in _BIRD_VEC_KEYS:
        if key in q: q[key] = tuple(v * k for v in q[key])
    if q.get('neck_s'): q['neck_s'] = tuple(tuple(v * k for v in p) for p in q['neck_s'])
    for key in ('walk_speed', 'swim_speed', 'hop_speed'):
        if key in q: q[key] = q[key] * math.sqrt(k)
    q.update(over)
    return q


def _flight_head(S, reach=1.0, dz=0.):
    """Bill-tip target (x, z) for a bird flying with its neck stretched forward (storks, cranes, geese): body levelled by the flight
    pitch, bill tip ahead of the body at about the standing neck + head + bill length (reach scales it)."""
    bx, bz = S['body_c']; L = S['body_len']
    hx, hz = S['head_c']; nb = (bx + S['neck_base'][0] * L * .9, bz)
    neck = math.hypot(hx - nb[0], hz - nb[1])
    return (bx + L * .5 + (neck + S['head_len'] * .5 + S['bill_len']) * reach * .92, bz + S['body_d'] * .1 + dz)


# ------------------------------------------------------------------------------------------------ goose (greylag 80 cm / 1.6 m span; Canada; domestic white)
GOOSE = scale_bird(DUCK, 1.6,
    tilt=8, body_c=(.0, .3), body_len=.5, body_w=.25, body_d=.21, belly_sag=-.04,
    neck_base=(.34, .4), neck_r=(.055, .033), neck_bend=(-.012, 0, .01), neck_rings=12,
    head_c=(.27, .66), head_r=.036, head_len=.085, head_pitch=4, head_prof=((.5, .5, .45), (.92, 1., .85), (.85, .9, .78), (.42, .38, .36)),
    bill_len=.06, bill_w=.024, bill_d=.022, bill_droop=6, bill_z=-.2, bill_root=.36,
    bill_prof=((.9, .95, .8), (.8, .7, .55), (.65, .5, .4), (.35, .3, .25)),
    eye_r=.0055, eye_fwd=.14, eye_out=.8, eye_up=.25,
    tail_base=(.44, .25), tail_droop=4, tail_len=.15, tail_w0=.09, tail_w1=.12, tail_n=7, tail_round=.25,
    shoulder=(.1, .07, .38), hum=.13, fore=.17, hand=.15, semispan=.8, covert_chord=(.17, .15, .12, .08), wing_t=.03,
    sec_n=6, sec_len=.17, sec_w=.06, prim_n=7, prim_w=.06, tip_back=.13, p10_short=.04, tip_round=.15,
    hip=(-.06, .07, .27), foot_y=.075, foot_x=.0, femur=.09, tibia=.12, tarsus=.085, tarsus_angle=8, toe=.08, toe_r=.0065, leg_r=.009, thigh_r=.035,
    walk_stride=.3, walk_speed=.55, walk_lift=.035, walk_roll=8., walk_yaw=5., walk_duty=.62,
    peck_x=.42, peck_z=.006, peck_rate=1.1, peck_body=22., peck_head=55.,
    flap_hz=3.3, flap_up=50., flap_down=-40., up_elbow=28., up_wrist=38., glide_elev=4., glide_spread=1.15, flight_pitch=0.,
    waterline=.31, swim_bob=.006, swim_kind='distance', swim_stride=.4, swim_speed=.6, swim_foot_up=.1, paddle=.07, dabble_rate=.4,
)
GOOSE['flight_head'] = _flight_head(GOOSE, .7)


@register('goose')
def make_goose():
    S = GOOSE; m = build_bird('goose', S)
    m.variants = ['greylag', 'canada', 'domestic_white']
    m.clips = bird_clips(m, S, dict(stand=1, walk=12, peck=8, swim=8, flap=16, glide=2))
    for c in m.clips:
        if c.name == 'peck': c.note = 'grazing (bill to the grass)'
        if c.name in ('flap', 'glide'): c.note = (c.note or '') + ' neck stretched forward'
    m.locomotion = ['walk', 'swim', 'flap', 'glide']
    m.colour = goose_colour
    return m


def goose_colour(ctx, variant):
    if variant == 'greylag':
        c = dict(belly='#9c958b', back='#6f6a63', head='#8a847a', foreneck='#8e887e', nape='#7c766d', breast='#a29b90', vent='#e6e3dc', rump='#cfccc5',
                 cov='#a9a59e', sec='#6a6660', prim='#7a7671', prim_tip='#3c3a38', under='#c9c6bf', under_prim='#8a8782', tail='#6a6660', tail_tip='#e8e6e0',
                 bill='#d98a3a', bill_tip='#e8dccb', legs='#d79a8c')
    elif variant == 'canada':
        c = dict(belly='#bcb3a5', back='#5e5144', head='#141414', foreneck='#151515', nape='#151515', breast='#c4baa9', vent='#ebe8e1', rump='#e9e6df',
                 cov='#6a5c4d', sec='#4e4338', prim='#2e2a27', under='#7b7065', tail='#161616', bill='#1a1a1a', legs='#232323')
    else:
        c = dict(belly='#e4e2dc', back='#dfddd6', head='#e6e4de', cov='#dddbd4', sec='#d8d6cf', prim='#d4d2cb', tail='#dedcd5', under='#e6e4de',
                 bill='#e0882c', bill_tip='#efd9b8', legs='#e08a3a')
    col, r = bird_paint(ctx, c)
    P = ctx.P
    if variant != 'domestic_white':
        F1, F2, ID = worley(P, 45., 61)   # pale-fringed mantle / covert feathers (barred look), dark flank bars
        put(col, r['back'] | r['wing'] | r['sec'], '#d6d0c4' if variant == 'greylag' else '#b8ac9a', smooth(1 - (F2 - F1) / .12) * .45)
        put(col, r['belly'] & ~r['breast'] & (np.abs(r['nb']) < .3), '#5a5248' if variant == 'greylag' else '#6a5c4d', (np.sin(P[:, 0] * 160) > .4) * .4)
    if variant == 'canada':
        hc = ctx.model.markers['head_c'][1]
        put(col, r['head'] & (P[:, 0] < hc[0] + .01) & (P[:, 2] < hc[2] + .006) & (np.abs(P[:, 1]) > .012), '#efede8', .95)  # white chinstrap
        put(col, r['neck'], '#c4baa9', smooth((.12 - ctx.s) / .05))  # black neck ends at the pale breast
    col = plumage_detail(ctx, col, r, .02, .07)
    col = eye_colour(ctx, col, iris='#2a1a10', pupil_frac=.6)
    return col


# ------------------------------------------------------------------------------------------------ swallow / martin (barn swallow 18 cm incl. streamers, 33 cm span)
SWALLOW = dict(
    tile=512, tilt=22, body_c=(.0, .036), body_len=.072, body_w=.034, body_d=.034, tail_t=.002, feather_t=.001,
    prof_w=(.3, .62, .92, 1., .92, .7, .28), prof_top=(.28, .55, .8, .9, .88, .72, .3), prof_bot=(.3, .6, .9, 1., 1., .82, .3),
    neck_base=(.32, .4), neck_r=(.012, .0095), neck_bend=(-.001, 0, .001),
    head_c=(.042, .069), head_r=.0115, head_len=.024, head_pitch=0,
    bill_len=.006, bill_w=.006, bill_d=.0035, bill_droop=4, bill_z=-.1, bill_prof=((1., .5, .5), (.8, .42, .4), (.5, .3, .28), (.12, .1, .1)),
    eye_r=.0026, eye_fwd=.15, eye_out=.76, eye_up=.2,
    tail_base=(.42, .15), tail_droop=10, tail_len=.095, tail_w0=.014, tail_w1=.05, tail_n=6, tail_fork=.6, tail_blade_w=.009,
    shoulder=(.012, .013, .052), hum=.014, fore=.022, hand=.035, semispan=.165, covert_chord=(.026, .023, .018, .012), wing_t=.005,
    sec_n=5, sec_len=.03, sec_w=.011, prim_n=7, prim_w=.012, tip_back=.045, p10_short=0., tip_round=.08, tip_bulge=.004, tip_inset=.004, outer_narrow=1.4,
    fold=dict(hum=(-.55, .1, -.8), fore=(.97, -.05, .2), fore_n=(0, 1, -.05), hand=(-1, -.04, .08), hand_n=(0, 1, .35), sec=(-1, 0, -.04), sec_n=(0, 1, .45),
              prim=(-1, -.03, .1), prim_n=(0, 1, .4)),
    hip=(-.004, .007, .025), foot_y=.007, foot_x=.0, femur=.012, tibia=.016, tarsus=.011, tarsus_angle=20, toe=.011, toe_r=.0012, leg_r=.0012, thigh_r=.004,
    flap_hz=7.5, flap_up=62., flap_down=-48., up_elbow=40., up_wrist=55., up_spread=.45, flap_sweep=14., glide_elev=3., glide_sweep=-14., glide_wrist=12., glide_tail=6.,
)


@register('swallow')
def make_swallow():
    S = SWALLOW; m = build_bird('swallow', S)
    m.variants = ['barn_swallow', 'house_martin', 'tree_swallow']
    m.clips = bird_clips(m, S, dict(stand=1, flap=12, glide=2))
    for c in m.clips:
        if c.name == 'stand': c.note = 'perched (wires, roofs)'
        if c.name == 'glide': c.note = 'frame 0 swept glide between wingbeat bursts, frame 1 landing flare'
    m.locomotion = ['flap', 'glide']
    m.colour = swallow_colour
    return m


def swallow_colour(ctx, variant):
    if variant == 'barn_swallow':
        c = dict(belly='#e6d6c0', back='#14203a', head='#16223c', throat='#8a3a22', foreneck='#152038', breast='#1a2338', cov='#18233a', sec='#16191f', prim='#141619',
                 under='#d8cdbb', tail='#16191f', bill='#121212', legs='#2a2220')
    elif variant == 'house_martin':
        c = dict(belly='#ecebe6', back='#162238', head='#172339', throat='#eeede8', breast='#eceae4', rump='#f0efea', cov='#192438', sec='#1a1c22', prim='#161719',
                 under='#bdbab4', tail='#16181c', bill='#121212', legs='#efeeea')
    else:
        c = dict(belly='#ecebe6', back='#1d4a5c', head='#1e4c60', throat='#eeede8', breast='#eceae4', cov='#21495a', sec='#22282c', prim='#1c2024',
                 under='#c9c6c0', tail='#20262a', bill='#121212', legs='#3a3230')
    col, r = bird_paint(ctx, c)
    sheen = .5 + .5 * np.sin(ctx.th * 2 + 20 * fbm(ctx.P, 120., 2, 9))
    put(col, r['back'] | r['head'] | r['nape'] | (r['wing'] & r['up']), mix(lc(c['back']), lc('#24385a' if variant != 'tree_swallow' else '#246a72'), sheen), .5)
    if variant == 'barn_swallow':
        put(col, r['tail'] & ~r['up'], '#ece6dc', smooth(1 - np.abs(ctx.s - .55) / .08) * .7)  # white tail spots
    col = plumage_detail(ctx, col, r, .004, .06)
    col = eye_colour(ctx, col, iris='#120c0a', pupil_frac=.8)
    return col


# ------------------------------------------------------------------------------------------------ swift (common swift 17 cm, 42 cm span; sickle wings)
SWIFT = dict(SWALLOW,
    tilt=10, body_c=(.0, .03), body_len=.08, body_w=.036, body_d=.034,
    head_c=(.046, .048), head_r=.0125, head_len=.026, bill_len=.005, bill_w=.006, bill_d=.003,
    neck_base=(.36, .2), neck_r=(.013, .011),
    tail_base=(.42, .12), tail_droop=4, tail_len=.06, tail_w0=.014, tail_w1=.035, tail_n=6, tail_fork=.35, tail_blade_w=.008,
    shoulder=(.016, .014, .04), hum=.01, fore=.016, hand=.055, semispan=.21, covert_chord=(.024, .02, .014, .009), wing_t=.005,
    sec_n=5, sec_len=.022, sec_w=.009, prim_n=8, prim_w=.012, tip_back=.075, p10_short=0., tip_round=.05, tip_bulge=.002, tip_inset=.003, outer_narrow=1.6, le_hand_back=.03,
    hip=(-.006, .006, .018), foot_y=.006, femur=.008, tibia=.01, tarsus=.007, tarsus_angle=30, toe=.007, toe_r=.001, leg_r=.0011, thigh_r=.0035,
    flap_hz=8.5, flap_up=55., flap_down=-42., up_elbow=20., up_wrist=30., up_spread=.25, flap_sweep=18., glide_elev=2., glide_sweep=-26., glide_wrist=22., glide_tail=0.,
)


@register('swift')
def make_swift():
    S = SWIFT; m = build_bird('swift', S)
    m.variants = ['common_swift', 'pallid_swift', 'chimney_swift']
    m.clips = bird_clips(m, S, dict(stand=1, flap=12, glide=2))
    for c in m.clips:
        if c.name == 'stand': c.note = 'reference pose only (swifts do not perch in the simulation)'
        if c.name == 'glide': c.note = 'frame 0 sickle-winged glide, frame 1 flare'
    m.locomotion = ['flap', 'glide']
    m.colour = swift_colour
    return m


def swift_colour(ctx, variant):
    base = {'common_swift': '#24211f', 'pallid_swift': '#4e463e', 'chimney_swift': '#38342f'}[variant]
    c = dict(belly=base, back=base, head=base, cov=base, sec='#2c2926', prim='#1e1c1b', under=base, tail=base, bill='#111111', legs='#222222',
             throat='#bdb6aa' if variant != 'chimney_swift' else '#7a7268')
    col, r = bird_paint(ctx, c)
    F1, F2, ID = worley(ctx.P, 160., 77)
    put(col, r['belly'] | r['back'], '#5a524a' if variant != 'common_swift' else '#3a3632', smooth(1 - (F2 - F1) / .2) * .35)  # scaly pale fringes
    col = plumage_detail(ctx, col, r, .004, .05)
    col = eye_colour(ctx, col, iris='#0f0b09', pupil_frac=.8)
    return col


# ------------------------------------------------------------------------------------------------ stork / crane (white stork 1.0 m tall, 2.0 m span; flies neck out)
STORK = scale_bird(HERON, 1.08,
    tilt=12, neck_s=None, neck_base=(.34, .45), neck_r=(.045, .026), neck_bend=(.0, 0, .01), neck_rings=12,
    head_c=(.2, .98), head_r=.026, head_len=.07, head_pitch=6,
    bill_len=.18, bill_w=.013, bill_d=.03, bill_droop=2, bill_z=-.1, bill_prof=((1., .6, .55), (.75, .5, .45), (.45, .32, .3), (.1, .08, .08)),
    shoulder=(.08, .055, .76), hum=.18, fore=.24, hand=.17, semispan=1.0, covert_chord=(.24, .21, .17, .11), wing_t=.026,
    sec_n=7, sec_len=.26, sec_w=.08, prim_n=7, prim_w=.085, tip_back=.04, p10_short=.25, tip_round=.5, tip_bulge=.04, emarg=.55, emarg_n=6,
    tail_len=.2, tail_w0=.07, tail_w1=.14,
    flap_hz=2.0, flap_up=42., flap_down=-36., up_elbow=26., up_wrist=34., glide_elev=6., glide_spread=1.6, glide_tail=18., flight_pitch=0.,
    peck_x=.18, peck_z=.06, peck_rate=.7, peck_body=60., peck_head=70.,
)
STORK.pop('neck_s')
STORK['flight_head'] = _flight_head(STORK, .8)


@register('stork')
def make_stork():
    S = STORK; m = build_bird('stork', S)
    m.variants = ['white_stork', 'common_crane', 'sandhill_crane']
    m.clips = bird_clips(m, S, dict(stand=1, walk=16, peck=8, flap=16, glide=2))
    for c in m.clips:
        if c.name == 'peck': c.note = 'foraging on the ground'
        if c.name in ('flap', 'glide'): c.note = (c.note or '') + ' neck stretched forward, legs trailing'
    m.locomotion = ['walk', 'flap', 'glide']
    m.colour = stork_colour
    return m


def stork_colour(ctx, variant):
    if variant == 'white_stork':
        c = dict(belly='#e8e7e2', back='#e6e5e0', head='#ebeae5', cov='#e4e3de', sec='#18181a', prim='#141416', under='#e8e7e2', under_sec='#202022',
                 under_prim='#1a1a1c', tail='#e6e5e0', bill='#c8321e', legs='#d0462a', thigh='#e6e5e0', thigh_bare=.55)
    elif variant == 'common_crane':
        c = dict(belly='#8f9298', back='#888b91', head='#1c1c1e', crown='#b02a22', foreneck='#202022', nape='#e2e1dc', cov='#8c8f95', sec='#2a2b2e', prim='#18191b',
                 under='#8e9197', under_sec='#3a3b3e', under_prim='#222326', tail='#3a3b3e', bill='#7a7a62', legs='#2a2a2a', thigh='#8f9298', thigh_bare=.55)
    else:
        c = dict(belly='#9c9a96', back='#8f8a84', head='#a3a09b', crown='#b8352a', foreneck='#a6a39e', nape='#a6a39e', cov='#8d8780', sec='#6a6763', prim='#3a3836',
                 under='#a19e99', tail='#77736e', bill='#3a3a3a', legs='#2a2a2a', thigh='#9c9a96', thigh_bare=.55)
    col, r = bird_paint(ctx, c)
    hc = ctx.model.markers['head_c'][1]
    if variant == 'common_crane':
        put(col, r['head'] & (ctx.P[:, 0] < hc[0] - .005), '#e2e1dc', .9)  # white stripe behind the eye
    if variant == 'sandhill_crane':
        put(col, r['back'] | r['wing'], '#8a6a4e', .25)  # rusty staining
        put(col, r['head'] & (ctx.P[:, 0] > hc[0]) & (ctx.P[:, 2] > hc[2] - .004), '#b8352a', .9)  # red forecrown
        put(col, r['head'] & (ctx.P[:, 2] < hc[2] - .006), '#e4e2dc', .7)  # pale cheek
    col = plumage_detail(ctx, col, r, .018, .06)
    col = eye_colour(ctx, col, iris='#3a2a1a' if variant == 'white_stork' else '#b8352a', pupil_frac=.55)
    return col


# ------------------------------------------------------------------------------------------------ chicken (village / farm hen 40 cm, rooster)
CHICKEN = dict(
    tile=512, tilt=14, body_c=(.0, .25), body_len=.25, body_w=.15, body_d=.17, tail_t=.006, feather_t=.003, belly_sag=.05,
    prof_w=(.35, .7, .95, 1., .95, .75, .3), prof_top=(.4, .65, .85, .92, .9, .72, .3), prof_bot=(.35, .7, .95, 1.05, 1.08, .88, .32),
    neck_base=(.32, .5), neck_r=(.045, .027), neck_bend=(-.008, 0, .004),
    head_c=(.135, .39), head_r=.026, head_len=.06, head_pitch=2,
    bill_len=.022, bill_w=.009, bill_d=.012, bill_droop=14, bill_z=-.1, bill_hook=.003,
    eye_r=.0048, eye_fwd=.15, eye_out=.76, eye_up=.2,
    tail_base=(.42, .45), tail_droop=-45, tail_len=.14, tail_w0=.04, tail_w1=.08, tail_n=6, tail_round=.1,
    shoulder=(.04, .05, .3), hum=.06, fore=.075, hand=.06, semispan=.32, covert_chord=(.09, .08, .065, .045), wing_t=.016,
    sec_n=6, sec_len=.1, sec_w=.04, prim_n=7, prim_w=.04, tip_back=.04, p10_short=.2, tip_round=.5, tip_bulge=.02, tip_inset=.03,
    fold=dict(hum=(-.55, .2, -.8), fore=(.95, -.02, .3), fore_n=(0, 1, -.05), hand=(-1, -.04, .1), hand_n=(0, 1, .3), sec=(-1, 0, -.1), sec_n=(0, 1, .35),
              prim=(-1, -.04, .05), prim_n=(0, 1, .35)),
    hip=(-.02, .045, .2), foot_y=.045, foot_x=.0, femur=.07, tibia=.1, tarsus=.075, tarsus_angle=10, toe=.055, toe_r=.0055, leg_r=.0065, thigh_r=.035,
    walk_stride=.22, walk_speed=.45, walk_lift=.04, hold_frac=.55,
    peck_x=.12, peck_z=.04, peck_rate=1.6, peck_body=45., peck_head=70.,
    flap_hz=9., flap_up=70., flap_down=-55., up_elbow=40., up_wrist=50., glide_elev=10.,
)


@register('chicken')
def make_chicken():
    S = CHICKEN; m = build_bird('chicken', S)
    hc = np.array([S['head_c'][0], 0, S['head_c'][1]]); hr = S['head_r']
    # comb (thin vertical blade along the crown) + wattles
    m.add(_blade('comb', 'comb', hc + np.array([hr * .9, 0, hr * .75]), hc + np.array([-hr * .9, 0, hr * .95]), hr * 1.1, .004, (.5, 1., 1., .9, .6), 'head',
                 ref=np.array([0, 0, 1.]), rings=7, around=6))
    m.add(Part('wattle', 'comb', [hc + np.array([hr * 1.05, 0, -hr * .6]), hc + np.array([hr * 1.0, 0, -hr * 1.35])],
               [(hr * .45, hr * .25, hr * .25), (hr * .35, hr * .3, hr * .3)], rings=5, around=8, skin='head', ref=(0, 1, 0), tex=1.))
    m.variants = ['brown_hen', 'white_leghorn', 'black', 'red_rooster', 'speckled']
    m.clips = bird_clips(m, S, dict(stand=1, walk=12, peck=8, flap=12, glide=2))
    for c in m.clips:
        if c.name == 'flap': c.note = 'short flutter (escape)'
    m.locomotion = ['walk', 'flap']
    m.colour = chicken_colour
    return m


def chicken_colour(ctx, variant):
    if variant == 'brown_hen':
        c = dict(belly='#8a5a32', back='#7a4a26', head='#9a6a3a', nape='#b07a3e', cov='#7a4a28', sec='#5a3a22', prim='#3a2a1c', under='#a57a50', tail='#2a2018',
                 bill='#d8b88a', legs='#d8b84a')
    elif variant == 'white_leghorn':
        c = dict(belly='#ecebe6', back='#e9e8e2', head='#ecebe6', cov='#e6e5e0', sec='#e2e1dc', prim='#dddcd6', under='#ebeae5', tail='#e8e7e2', bill='#e8cf7a',
                 legs='#e0c45a')
    elif variant == 'black':
        c = dict(belly='#161616', back='#141414', head='#181818', cov='#151515', sec='#131313', prim='#121212', under='#1c1c1c', tail='#101010', bill='#3a3530',
                 legs='#3a3530')
    elif variant == 'red_rooster':
        c = dict(belly='#2a1a12', back='#a8401c', head='#c06a24', nape='#d88a2c', cov='#8a2a14', sec='#1e2a2a', prim='#3a2a1c', under='#2a1a12', tail='#10201c',
                 bill='#d8b88a', legs='#d8b84a', rump='#c8642a')
    else:
        c = dict(belly='#3a3836', back='#3a3836', head='#4a4846', cov='#3a3836', sec='#3a3836', prim='#2a2826', under='#4a4846', tail='#2a2826', bill='#d8c88a',
                 legs='#d8c86a')
    col, r = bird_paint(ctx, c)
    if variant == 'speckled':
        F1, F2, ID = worley(ctx.P, 90., 41)
        put(col, kmask(ctx, 'body', 'neck', 'head', 'wing', 'sec', 'tailf'), '#e6e3dc', smooth((.35 - F1) / .1) * .9)
    if variant == 'red_rooster':
        put(col, r['tail'], '#0c2a24', .6)
    col = plumage_detail(ctx, col, r, .014, .1)
    put(col, kmask(ctx, 'comb'), '#c0221c' if variant != 'black' else '#a01a18')
    col = eye_colour(ctx, col, iris='#c8822a', pupil_frac=.5)
    return col


# ------------------------------------------------------------------------------------------------ donkey (1.1 m withers)
DONKEY = scale_spec(HORSE, .7, .7, .76)
_e0 = DONKEY['ears']['pts'][0]
DONKEY['ears'] = dict(DONKEY['ears'], sec=[(.05, .016, .016), (.06, .014, .014), (.045, .01, .01), (.012, .005, .005)],
                      pts=[(_e0[0], _e0[1], _e0[2]), (_e0[0] - .02, _e0[1] + .02, _e0[2] + .1), (_e0[0] - .04, _e0[1] + .035, _e0[2] + .2),
                           (_e0[0] - .05, _e0[1] + .04, _e0[2] + .25)])
DONKEY['head_sec'] = [(s_[0] * 1.08, s_[1] * 1.1, s_[2] * 1.12) for s_ in DONKEY['head_sec']]
DONKEY['tail_pts'] = [(-.6, 1.05), (-.64, .98), (-.66, .85), (-.665, .7), (-.66, .6)]
DONKEY['tail_sec'] = [(.03, .03, .03), (.02, .02, .02), (.016, .016, .016), (.03, .03, .03), (.012, .012, .012)]
DONKEY['extras'] = [mane_extra(.06, .014, upright=True)]


@register('donkey')
def make_donkey():
    Q = DONKEY; m = build_quadruped('donkey', Q)
    m.variants = ['grey_dun', 'brown', 'dark', 'pale']
    m.colour = donkey_colour
    m.clips = horse_like_clips(m, Q, (1.0, 1.15), (1.7, 2.6), (2.7, 6.5), dict(x=.7, z=.035, head=22., pitch=5.))
    m.locomotion = ['walk', 'trot', 'run']
    return m


def donkey_colour(ctx, variant):
    P = ctx.P; N = ctx.N; s = ctx.s
    coat = {'grey_dun': '#857c72', 'brown': '#5e4636', 'dark': '#2c2622', 'pale': '#b5aa9a'}[variant]
    col = mammal_base(ctx, coat, belly='#d8d2c6' if variant != 'dark' else '#8a8278', belly_amt=.7)
    if variant in ('grey_dun', 'pale', 'brown'):  # dorsal stripe + shoulder cross
        put(col, kmask(ctx, 'trunk') & (np.abs(P[:, 1]) < .025) & (N[:, 2] > .75), '#2e2620', .8)
        put(col, kmask(ctx, 'trunk') & (np.abs(P[:, 0] - .38) < .03) & (N[:, 2] > .2), '#2e2620', .6)
    put(col, kmask(ctx, 'mane', 'tail'), '#2a2420')
    put(col, kmask(ctx, 'tail') & (s < .7), coat)
    head = kmask(ctx, 'head')
    put(col, head, '#d9d3c8', smooth((s - .72) / .1) * .9)   # pale muzzle
    put(col, head & (np.abs(P[:, 2] - ctx.model.spec['eye'][2]) < .02), '#d9d3c8', .5)  # pale eye ring
    put(col, kmask(ctx, 'ear'), '#1e1a18', smooth((s - .8) / .08) * .9)
    put(col, kmask(ctx, 'leg') & (P[:, 2] < .35), '#d0c9bc' if variant != 'dark' else '#4a443e', .5)
    col = finish_fur(ctx, col, 2., .09)
    col = hoof_colour(ctx, col, '#2b2622')
    col = eye_colour(ctx, col, iris='#1a1210', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ pig (village / farm pig 0.65 m)
PIG = scale_spec(SHEEP, 1.12, .8, 1.25)
# low-slung head on a short thick neck (sheep chain flattened towards the withers), deeper barrel
_flat = lambda p: (p[0] + max(0., p[1] - .5) * .25, p[1] - max(0., p[1] - .5) * .75) + tuple(p[2:])
for _k in ('neck_joints', 'neck_pts', 'head_pts'):
    PIG[_k] = [_flat(p) for p in PIG[_k]]
PIG['neck_sec'] = [(s_[0] * 1.3, s_[1] * 1.3, s_[2] * 1.3) for s_ in PIG['neck_sec']]
PIG['eye'] = (PIG['eye'][0] + .03, PIG['eye'][1], PIG['eye'][2] - (PIG['eye'][2] - .5) * .75, PIG['eye'][3])
PIG['trunk'] = [(r[0], r[1], r[2] - .06 * math.sin(math.pi * i / (len(PIG['trunk']) - 1)), r[3], r[4], r[5]) for i, r in enumerate(PIG['trunk'])]
_h0 = PIG['head_pts'][0]
PIG['head_pts'] = [(p[0] + (p[0] - _h0[0]) * .35, p[1] - (p[0] - _h0[0]) * .25) for p in PIG['head_pts']]
PIG['head_sec'] = [(.08, .07, .08), (.1, .088, .1), (.094, .08, .094), (.078, .068, .08), (.062, .055, .062), (.054, .05, .054), (.05, .047, .05)]
PIG['ears'] = dict(pts=[(PIG['head_pts'][1][0], .045, PIG['head_pts'][1][1] + .06), (PIG['head_pts'][2][0] + .02, .07, PIG['head_pts'][1][1] + .08),
                        (PIG['head_pts'][3][0] + .03, .085, PIG['head_pts'][1][1] + .05)], sec=[(.04, .006, .006), (.045, .005, .005), (.02, .004, .004)], ref=(0, 0, 1))
PIG['tail_pts'] = [(-.58, .58), (-.62, .55), (-.64, .5), (-.63, .46)]
PIG['tail_sec'] = [(.012, .012, .012), (.01, .01, .01), (.008, .008, .008), (.004, .004, .004)]


@register('pig')
def make_pig():
    Q = PIG; m = build_quadruped('pig', Q)
    m.variants = ['pink', 'black', 'belted', 'spotted', 'brown']
    m.colour = pig_colour
    hooves = dict(alpha_sw=dict(F=75., H=55.), alpha_off=dict(F=28., H=25.))
    G = dict(walk=(16, gait('walk', .7, .9, **hooves, lift=dict(F=.05, H=.045), neck=[2, 0, 0, 0], nod=(2., .15, 2))),
             trot=(12, gait('trot', 1.0, 2.2, **hooves, lift=dict(F=.07, H=.06), neck=[-2, 2, 0, 0], dz=-.01)),
             run=(12, gait('tgallop', 1.4, 3.8, lift=dict(F=.09, H=.08), neck=[-5, 5, 0, 0], dz=-.02)))
    m.clips = ungulate_clips(m, Q, G, idle=dict(swish=30., turn=12., ear=15.), graze=dict(x=.62, z=.03, head=25., pitch=8., dz=-.03, rate=.9))
    for c in m.clips:
        if c.name == 'graze': c.note = 'rooting (snout at the ground)'
    m.locomotion = ['walk', 'trot', 'run']
    return m


def pig_colour(ctx, variant):
    P = ctx.P; s = ctx.s
    skin = {'pink': '#d8a99a', 'black': '#211d1c', 'belted': '#1f1b1a', 'spotted': '#d6a898', 'brown': '#7a4a30'}[variant]
    col = mammal_base(ctx, skin, belly=skin, belly_amt=.3)
    if variant == 'belted':
        put(col, kmask(ctx, 'trunk', 'leg') & (np.abs(P[:, 0] - .22) < .12) & (P[:, 2] > .25), '#e6ddd6', .95)
    if variant == 'spotted':
        F1, F2, ID = worley(P, 5., 191)
        put(col, kmask(ctx, 'trunk', 'neck', 'head') & (ID > .55), '#231f1e', smooth((.5 - F1) / .08))
    put(col, kmask(ctx, 'trunk', 'leg', 'head'), '#5a4634', smooth((.3 - P[:, 2]) / .2) * .5)   # mud
    col = finish_fur(ctx, col, .8, .05)
    put(col, kmask(ctx, 'head'), '#c88a80' if variant in ('pink', 'spotted') else '#3a2a28', smooth((s - .9) / .05))   # snout disc
    col = hoof_colour(ctx, col, '#3a302a')
    col = eye_colour(ctx, col, iris='#2a1a10', pupil_frac=.7)
    return col


# ------------------------------------------------------------------------------------------------ squirrel (tree squirrel 24 cm + bushy tail)
SQUIRREL = scale_spec(CAT, .5, .47, .48)
SQUIRREL['head_sec'] = [(s_[0] * 1.15, s_[1] * 1.15, s_[2] * 1.15) for s_ in SQUIRREL['head_sec']]
SQUIRREL['ears'] = dict(SQUIRREL['ears'], sec=[(.007, .002, .002), (.005, .0018, .0018), (.0012, .001, .001)])
_tb = SQUIRREL['tail_pts'][0]
SQUIRREL['tail_pts'] = [(_tb[0], _tb[1]), (_tb[0] - .05, _tb[1] + .02), (_tb[0] - .075, _tb[1] + .07), (_tb[0] - .07, _tb[1] + .13), (_tb[0] - .045, _tb[1] + .18),
                        (_tb[0] - .02, _tb[1] + .2)]
SQUIRREL['tail_sec'] = [(.012, .012, .012), (.028, .03, .03), (.038, .04, .04), (.04, .042, .042), (.034, .035, .035), (.012, .012, .012)]


@register('squirrel')
def make_squirrel():
    Q = SQUIRREL; m = build_quadruped('squirrel', Q)
    m.size_class = 'small'
    m.variants = ['grey', 'red', 'fox', 'black']
    m.colour = squirrel_colour
    paws = dict(alpha_sw=dict(F=55., H=45.), alpha_off=dict(F=30., H=28.))
    walk = gait('walk', .1, .25, **paws, lift=dict(F=.012, H=.012), neck=[-2, 2, 4], tail_pitch=0.)
    bound = gait('bound', .35, 2.5, alpha_sw=dict(F=70., H=60.), lift=dict(F=.03, H=.03), neck=[6, 2, 0], tail_pitch=10., dz=-.004, bob=(.012, .55, 1), pitch=(6., .25, 1),
                 flex=(8., .05, 1))

    def stand(p):
        s = math.sin(2 * math.pi * p)
        tail = [(0., 8. * s * (.3 + .7 * i / 4)) for i in range(len(m.tail_bones))]
        return quad_pose(m, neck=[0, 0, 4 * s], neck_yaw=18 * math.sin(4 * math.pi * p), tail=tail)

    def sit(kk):   # upright on the haunches, fore paws to the mouth (eating)
        legs = {}
        for key, lg in m.legs.items():
            if key[1] == 'H': legs[key] = dict(toe=lg.T + np.array([.047, 0, 0]), alpha=0., delta=deg(-82))
            else: legs[key] = dict(toe=lg.T + np.array([-.02, 0, .06]), alpha=deg(40.))
        return quad_pose(m, pitch=-55., dz=-.03, legs=legs, neck=[-20, -10, 30], tail=[(70., 0.), (10, 0), (0, 0), (-10, 0), (-10, 0)],
                         snap=dict(kinds=('trunk', 'tail', 'leg', 'paw'), z=.0))
    m.clips = [Clip('stand', 'time', 8, stand, rate=.8, note='alert: head turns, tail flicks'), quad_gait_clip(m, 'walk', 12, walk),
               quad_gait_clip(m, 'run', 12, bound), Clip('sit', 'pose', 1, sit, legs_check=False)]
    m.clips[2].note = 'bounding run'
    m.locomotion = ['walk', 'run']
    return m


def squirrel_colour(ctx, variant):
    P = ctx.P
    coat = {'grey': '#7c7670', 'red': '#a2522a', 'fox': '#8a6a4a', 'black': '#1e1b1a'}[variant]
    col = mammal_base(ctx, coat, belly={'grey': '#e3ddd2', 'red': '#e6dccb', 'fox': '#c99a5e', 'black': '#2a2624'}[variant], belly_amt=.8)
    if variant == 'grey':
        put(col, kmask(ctx, 'trunk', 'leg') & (P[:, 2] < .12), '#8a6a4e', .35)
        put(col, kmask(ctx, 'tail'), '#d8d2c8', .25)
    tail = kmask(ctx, 'tail')
    col[tail] *= (1 + .35 * streak(P[tail], ctx.T[tail], 500., .05, 13))[:, None]
    col = finish_fur(ctx, col, .5, .12)
    col = eye_colour(ctx, col, iris='#0f0b09', pupil_frac=.8)
    return col


V2_MODELS = ('goose', 'swallow', 'swift', 'stork', 'chicken', 'donkey', 'pig', 'squirrel')
