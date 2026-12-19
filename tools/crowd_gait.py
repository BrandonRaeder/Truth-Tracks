"""MIT. Original cyclic walking / standing landmark poses for baked crowd pose meshes.

Pure Python (no bpy). Local pelvis frame: +x forward, +y left, +z up, metres, stature 1.75 m,
landmark names match the 15-joint TruthTracks human rig (tools/prepare_normal_human_blender.py).

A walk cycle is parameterised by phase p in [0,1) and full stride L (left heel strike to left heel
strike). The pelvis is fixed at x=0 in the baked frame; every stance contact point (heel, sole, ball)
moves backward at exactly L per cycle, so a runtime that advances phase by travelled_distance/L
(scaled by stature) keeps planted feet stationary on the ground (no foot sliding).

v2: every pose function takes an optional `rest` dict (segment dimensions of a specific body, e.g. a MakeHuman child or
elderly body from tools/makehuman_macro.landmarks); size-dependent offsets scale with leg length. `rest=None` reproduces v1
exactly. `hold='right'` keeps the right forearm raised in front of the chest (umbrella / carried item) instead of swinging.
"""
from __future__ import annotations

import math

REST = dict(hip_y=.087, hip_z=.905, thigh=.42, shin=.41, ankle_h=.075, heel_back=.05, ball_fwd=.13,
            shoulder_y=.172, shoulder_z=1.425, upper_arm=.296, forearm=.266, neck_z=1.475, head_z=1.615, pelvis_z=.925)


def _add(a, b): return tuple(x + y for x, y in zip(a, b))
def _sub(a, b): return tuple(x - y for x, y in zip(a, b))
def _mul(a, s): return tuple(x * s for x in a)
def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def _len(a): return math.sqrt(_dot(a, a))
def _unit(a): n = _len(a); return _mul(a, 1 / n)
def _cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def _smooth(t): t = min(1., max(0., t)); return t * t * (3 - 2 * t)
def _minjerk(t): t = min(1., max(0., t)); return t ** 3 * (10 - 15 * t + 6 * t * t)
def _hermite(x0, x1, m0, m1, u):
    """Cubic Hermite x(u), u in [0, 1], end slopes m0 / m1 (dx/du)."""
    u = min(1., max(0., u)); u2 = u * u; u3 = u2 * u
    return (2 * u3 - 3 * u2 + 1) * x0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * x1 + (u3 - u2) * m1


def _rot_z(v, a):
    c, s = math.cos(a), math.sin(a)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2])


def two_bone(root, target, a, b, pole):
    d = _sub(target, root); span = _len(d)
    span = min(span, (a + b) * .9995); span = max(span, abs(a - b) + 1e-4)
    along = _unit(d)
    bend = _sub(pole, _mul(along, _dot(pole, along)))
    bend = _unit(bend)
    x = (a * a - b * b + span * span) / (2 * span)
    h = math.sqrt(max(0., a * a - x * x))
    return _add(_add(root, _mul(along, x)), _mul(bend, h))


def _k(R):
    return 1. if R is REST else (R['thigh'] + R['shin']) / (REST['thigh'] + REST['shin'])


def _foot(q, L, duty, side_y, toe_out, R=REST, strike_deg=16., toeoff_deg=-38., lift_m=.055, shift=0.):
    """Ankle position and foot pitch (rad, + = toe up) for foot phase q (0 = heel strike). v5: strike / toe-off pitch, swing lift
    and a backward shift of the contact positions (fraction of the stride) are parameters (defaults = v1)."""
    hb, bf, ah = R['heel_back'], R['ball_fwd'], R['ankle_h']; k = _k(R)
    strike_pitch, toeoff_pitch = math.radians(strike_deg), math.radians(toeoff_deg)
    # World heel contact position at strike, relative to pelvis at strike time. Pelvis moves +L/cycle.
    heel_x0 = duty * L * .5 - .012 * k - hb - shift * L
    def pelvis_dx(t): return t * L  # pelvis displacement since heel strike
    t1, t2 = .10, duty - .24
    if q < duty:
        if q < t1:  # heel pivot
            pitch = strike_pitch * (1 - _smooth(q / t1))
            heel = heel_x0 - pelvis_dx(q)
            ankle_x = heel + hb * math.cos(pitch) - ah * math.sin(pitch)
            ankle_z = hb * math.sin(pitch) + ah * math.cos(pitch)
        elif q < t2:  # flat
            pitch = 0.
            ankle_x = heel_x0 + hb - pelvis_dx(q); ankle_z = ah
        else:  # ball pivot (heel rise)
            pitch = toeoff_pitch * _smooth((q - t2) / (duty - t2))
            ball = heel_x0 + hb + bf - pelvis_dx(q)
            ankle_x = ball - bf * math.cos(pitch) - ah * math.sin(pitch)
            ankle_z = -bf * math.sin(pitch) + ah * math.cos(pitch)
    else:
        u = (q - duty) / (1 - duty)
        # Toe-off ankle (end of stance) and next heel-strike ankle, both relative to the pelvis.
        ball = heel_x0 + hb + bf - pelvis_dx(duty)
        a0 = (ball - bf * math.cos(toeoff_pitch) - ah * math.sin(toeoff_pitch), -bf * math.sin(toeoff_pitch) + ah * math.cos(toeoff_pitch))
        a1 = (heel_x0 + hb * math.cos(strike_pitch) - ah * math.sin(strike_pitch), hb * math.sin(strike_pitch) + ah * math.cos(strike_pitch))
        # v5: the swing foot leaves and lands at ground speed (pelvis-frame velocity -L per cycle at toe-off and heel strike), so it
        # never skids along the ground just before contact (v4 min-jerk ended at rest relative to the pelvis = moving over the ground).
        ankle_x = _hermite(a0[0], a1[0], -L * (1 - duty), -L * (1 - duty), u)
        lift = lift_m * k * math.sin(math.pi * u) ** .8  # v5: clears the ground until touchdown (no low skim at the end of swing)
        ankle_z = a0[1] + (a1[1] - a0[1]) * _smooth(u) + lift
        pitch = toeoff_pitch + (strike_pitch - toeoff_pitch) * _smooth(min(1., u * 1.6))
    # Toe clearance: toe tip is ~0.20 m ahead of the ankle along the foot.
    toe_z = ankle_z - ah * math.cos(pitch) + (bf + .05) * math.sin(pitch)
    if q >= duty and toe_z < .012 * k: ankle_z += .012 * k - toe_z
    yaw = toe_out if side_y > 0 else -toe_out
    forward = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    return (ankle_x, side_y, ankle_z), forward, q < duty


def _arm(shoulder, flex, abduct, elbow_flex, side, yaw, R=REST):
    """Upper arm hanging down, flexed forward by `flex` rad, abducted outward; forearm flexed at the elbow."""
    up = (math.sin(flex) * math.cos(abduct), side * math.sin(abduct), -math.cos(flex) * math.cos(abduct))
    up = _rot_z(_unit(up), yaw)
    elbow = _add(shoulder, _mul(up, R['upper_arm']))
    total = flex + elbow_flex
    fore = (math.sin(total) * math.cos(abduct * .6), side * math.sin(abduct * .6) - side * .06 * math.sin(elbow_flex), -math.cos(total) * math.cos(abduct * .6))
    fore = _rot_z(_unit(fore), yaw)
    hand = _add(elbow, _mul(fore, R['forearm']))
    return elbow, hand


def _held(shoulder, side, yaw, R):
    """Forearm raised in front of the chest, hand at ~lower-chest height (umbrella shaft / carried item)."""
    return _arm(shoulder, math.radians(14), math.radians(10), math.radians(92), side, yaw, R)


# v5 walking family: walk (fixed), crouched sneak, antalgic limp. Values are fractions of the 1.75 m reference body unless noted.
# Targets (healthy adults, 1.0-1.5 m/s; Perry & Burnfield 2010, Winter 2009, Murray 1964/1967, Collins 2009, Meyns 2013):
#   step width (heel centres) 0.08-0.15 m; pelvis rotation +-3-5 deg, lateral pelvis excursion +-2-2.5 cm, vertical COM 4-5 cm p-p;
#   knee ~5 deg at heel strike, ~15-20 deg loading peak, ~60-65 deg in swing; hip +30..+35 deg flexion to -10..-15 deg extension;
#   shoulder ~ +10 deg flexion to ~ -20 deg extension (sagittal), elbow ~15-20 deg to ~40-45 deg; arms swing in the sagittal plane.
WALK_CFG = dict(duty=.61, fy=.72, drop=0., bob=1., sway=.022, lean=4., pyaw=1., arm_c=-5., arm_scale=1., elbow0=16., elbow_sw=24.,
                abduct=9., strike=16., toeoff=-38., lift=.055, shift=.025, reach=.997, head=0., arm_flex0=0., arm_fixed=False)
SNEAK_CFG = dict(WALK_CFG, duty=.70, drop=.17, bob=.35, sway=.016, lean=27., pyaw=.6, arm_c=-12., arm_scale=.45, elbow0=62., elbow_sw=10.,
                 abduct=14., strike=8., toeoff=-25., lift=.045, shift=.0, reach=.99, head=-22.)


def walk_pose(p, L, duty=None, arm_swing_deg=None, rest=None, hold=None, shape=0., cfg=None, limp=0.):
    """Landmark pose for walk phase p (left heel strike at p=0) with full stride L at stature 1.75 m (or `rest` body).
    v5: realistic step width (feet at 0.72 x hip half-spacing: ~13-15 cm heel-centre step width, never crossing), knees near
    straight at heel strike / mid-stance (the v4 reach margin forced >= 20 deg), contacts shifted 2.5 % of the stride back (hip
    extension), arm swing centred in slight extension with elbow flexion growing in the forward swing, pelvis sway +-2.2 cm.
    `shape` (0..1): the pose of the heavy body (MakeHuman maxweight target) - wider stance and arms abducted further, so the
    body-shape VAT delta (extrapolated up to 3x at runtime) widens the base with BMI instead of pushing the legs through each other.
    `cfg` selects the style (WALK_CFG, SNEAK_CFG); `limp` (0..1) = antalgic gait on the right leg (shorter, stiffer stance and
    swing on the painful side, trunk shift over it)."""
    R = REST if rest is None else rest; k = _k(R); Ln = L / k  # stride normalised to the v1 body for style terms
    c = WALK_CFG if cfg is None else cfg
    p %= 1.
    arm = math.radians(arm_swing_deg if arm_swing_deg is not None else (13 + 8 * (Ln - 1.0)) * c['arm_scale'])
    feet = {}; contacts = {}
    fy = (.080 * c['fy'] / .72 if R is REST else R['hip_y'] * c['fy']) + .016 * k * shape
    d0 = c['duty'] if duty is None else duty
    for side, sy, off in (('left', fy, 0.), ('right', -fy, .5)):
        dd = d0 + (.06 * limp if side == 'left' else -.07 * limp)  # painful (right) side: short stance
        lift = c['lift'] * (1 - .45 * limp if side == 'right' else 1.)
        ankle, fwd, stance = _foot((p + off) % 1., L, dd, sy, math.radians(6), R, c['strike'], c['toeoff'] * (1 - .4 * limp if side == 'right' else 1.), lift, c['shift'])
        if side == 'right' and limp and not stance:  # stiff knee: circumduction (swing foot arcs outward)
            u = ((p + off) % 1. - dd) / (1 - dd); ankle = (ankle[0], ankle[1] - .035 * k * limp * math.sin(math.pi * u), ankle[2])
        feet[side] = ankle; contacts[side] = (fwd, stance)
    # Pelvis: lowest at heel strikes, highest at mid-stance; lateral shift over the stance leg; yaw toward leading leg.
    bob = (.016 + .01 * (Ln - 1.2)) * k * c['bob']
    pz = R['pelvis_z'] - c['drop'] * k - bob * math.cos(4 * math.pi * p)
    py = c['sway'] * k * math.sin(2 * math.pi * p)
    pyaw = -math.radians(4 + 3 * (Ln - 1.2)) * c['pyaw'] * math.cos(2 * math.pi * p)
    side_lean = 0.
    if limp:  # antalgic: trunk and pelvis over the painful leg while it bears weight (right stance ~ p in [0.5, 0.5 + duty])
        q = (p - .5) % 1.; w = math.sin(math.pi * min(1., q / max(.05, d0 - .07 * limp))) if q < d0 - .07 * limp else 0.
        side_lean = -math.radians(7) * limp * w; py -= .012 * k * limp * w; pz -= .012 * k * limp * w
    # Keep both legs reachable (thigh+shin with a small knee bend margin).
    reach = (R['thigh'] + R['shin']) * c['reach']
    for side, sign in (('left', 1), ('right', -1)):
        hip_off = _rot_z((0, sign * R['hip_y'], R['hip_z'] - R['pelvis_z']), pyaw)
        hx, hy = hip_off[0], py + hip_off[1]
        a = feet[side]; dxy = math.hypot(a[0] - hx, a[1] - hy)
        if dxy < reach:
            pz = min(pz, a[2] + math.sqrt(reach * reach - dxy * dxy) - hip_off[2])
    pelvis = (0., py, pz)
    lean = math.radians(c['lean'] + 2 * (Ln - 1.2) * (c is WALK_CFG))
    syaw = -pyaw * 1.4  # shoulder counter-rotation
    trunk = _unit((math.sin(lean), math.sin(side_lean), math.cos(lean)))
    neck = _add(pelvis, _mul(trunk, R['neck_z'] - R['pelvis_z']))
    hl = .14 if R is REST else R['head_z'] - R['neck_z']
    hlean = lean * .3 + math.radians(c['head'])
    head = _add(neck, (math.sin(hlean) * hl, 0., hl * math.cos(hlean)))
    joints = dict(pelvis=pelvis, neck=neck, head=head)
    for side, sign in (('left', 1), ('right', -1)):
        hip = _add(pelvis, _rot_z((0, sign * R['hip_y'], R['hip_z'] - R['pelvis_z']), pyaw))
        ankle = feet[side]
        knee = two_bone(hip, ankle, R['thigh'], R['shin'], (1, sign * .04, 0))
        sh_base = _add(pelvis, _mul(trunk, R['shoulder_z'] - R['pelvis_z']))
        shoulder = _add(sh_base, _rot_z((0, sign * R['shoulder_y'], 0), syaw))
        # Arm swings opposite to the same-side leg: left arm back at left heel strike (p=0).
        phase = math.cos(2 * math.pi * (p + (0 if sign > 0 else .5)))
        sw = arm * (1 - .4 * limp if sign < 0 else 1 + .2 * limp)
        flex = -sw * phase + math.radians(c['arm_c']) + lean * (c is SNEAK_CFG)
        elbow_flex = math.radians(c['elbow0']) + math.radians(c['elbow_sw']) * max(0., -phase)
        if hold == 'right' and sign < 0: elbow, hand = _held(shoulder, sign, syaw * .3, R)
        else: elbow, hand = _arm(shoulder, flex, math.radians(c['abduct'] + 5 * shape), elbow_flex, sign, syaw * .5, R)
        joints.update({'hip_' + side: hip, 'knee_' + side: knee, 'ankle_' + side: ankle,
                       'shoulder_' + side: shoulder, 'elbow_' + side: elbow, 'hand_' + side: hand})
    return dict(state='walk', phase=p, stride_m=L, joints_enu_m=joints,
                feet={s: dict(forward=contacts[s][0], stance=contacts[s][1]) for s in ('left', 'right')})


# Running family (Novacheck 1998 'The biomechanics of running'; Cavanagh & Kram 1989; Mann & Hagy 1980): duty factor (stance /
# stride time) ~0.38 jogging, ~0.32 running, ~0.22-0.26 sprinting; knee ~40-45 deg at mid-stance, swing peak ~90 deg jogging to
# ~120-130 deg sprinting; vertical oscillation ~6-10 cm; trunk lean ~5-15 deg; elbows flexed ~80-95 deg, shoulder swing +-25-50 deg in
# the sagittal plane (hands toward but not across the midline); narrow base (feet close to the line of progression).
RUN_CFG = {
    'jog': dict(duty=.40, lean=6., land=.40, rec=.22, vert=.07, pyaw=7., arm=24., arm_c=-8., elbow=85., sway=.012, fy=.64, strike=6., toeoff=-32., reach=.94),
    'run': dict(duty=.33, lean=9., land=.38, rec=.36, vert=.08, pyaw=9., arm=32., arm_c=-8., elbow=88., sway=.010, fy=.62, strike=0., toeoff=-38., reach=.935),
    'sprint': dict(duty=.25, lean=14., land=.33, rec=.50, vert=.06, pyaw=11., arm=48., arm_c=-4., elbow=92., sway=.008, fy=.60, strike=-12., toeoff=-45., reach=.93),
}


def run_pose(p, L, mode='run', rest=None, shape=0.):
    """Jog / run / sprint landmark pose at cycle phase p (left foot strike at p=0), full stride L. Stance contacts move back at
    exactly L per cycle (midfoot flat, then a ball pivot), so the runtime phase = distance / L keeps planted feet still."""
    R = REST if rest is None else rest; k = _k(R); c = RUN_CFG[mode]; duty = c['duty']
    hb, bf, ah = R['heel_back'], R['ball_fwd'], R['ankle_h']
    leg = R['thigh'] + R['shin']
    fy = (.08 * c['fy'] / .72 if R is REST else R['hip_y'] * c['fy']) + .016 * k * shape
    strike, toeoff = math.radians(c['strike']), math.radians(c['toeoff'])
    c0 = c['land'] * duty * L  # contact point ahead of the pelvis at foot strike
    piv = .55
    def stance(q):
        cx = c0 - q * L; u = q / duty
        if u < piv:
            pitch = strike * (1 - _smooth(u / piv))
            return (cx, ah + max(0., -math.sin(pitch)) * bf), pitch
        pitch = toeoff * _smooth((u - piv) / (1 - piv))
        ball = c0 + bf - q * L
        return (ball - bf * math.cos(pitch) - ah * math.sin(pitch), -bf * math.sin(pitch) + ah * math.cos(pitch)), pitch
    feet = {}; contacts = {}
    for side, sy, off in (('left', fy, 0.), ('right', -fy, .5)):
        q = (p + off) % 1.
        if q < duty:
            (ax, az), pitch = stance(q); st = True
        else:
            u = (q - duty) / (1 - duty); (x0, z0), p0 = stance(duty - 1e-9); (x1, z1), p1 = stance(0.)
            ax = _hermite(x0, x1, -L * (1 - duty), -L * (1 - duty), u)  # leaves / lands at ground speed (no skid at contact)
            az = z0 + (z1 - z0) * _smooth(u) + c['rec'] * k * math.sin(math.pi * u) ** 1.1
            pitch = p0 + (p1 - p0) * _smooth(min(1., u * 1.4)); st = False
        yaw = math.radians(5) * (1 if sy > 0 else -1)
        feet[side] = (ax, sy, az); contacts[side] = ((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)), st)
    # Pelvis: lowest at mid-stance (leg compression), highest in flight; stance legs always reachable.
    pyaw = -math.radians(c['pyaw']) * math.cos(2 * math.pi * p)
    py = c['sway'] * k * math.sin(2 * math.pi * (p - duty / 2) + math.pi / 2)
    dyh = abs(R['hip_y'] - fy)
    pms = ah + math.sqrt(max(.01, (leg * c['reach']) ** 2 - dyh ** 2)) - (R['hip_z'] - R['pelvis_z'])
    pz = pms + c['vert'] * k * (1 - math.cos(4 * math.pi * (p - duty / 2))) / 2
    reach = leg * .997
    for side, sign in (('left', 1), ('right', -1)):
        hip_off = _rot_z((0, sign * R['hip_y'], R['hip_z'] - R['pelvis_z']), pyaw)
        a = feet[side]; dxy = math.hypot(a[0] - hip_off[0], a[1] - (py + hip_off[1]))
        if dxy < reach: pz = min(pz, a[2] + math.sqrt(reach * reach - dxy * dxy) - hip_off[2])
    pelvis = (0., py, pz)
    lean = math.radians(c['lean']); trunk = (math.sin(lean), 0., math.cos(lean)); syaw = -pyaw * 1.2
    neck = _add(pelvis, _mul(trunk, R['neck_z'] - R['pelvis_z']))
    hl = .14 if R is REST else R['head_z'] - R['neck_z']
    head = _add(neck, (math.sin(lean * .2) * hl, 0., hl * math.cos(lean * .2)))
    joints = dict(pelvis=pelvis, neck=neck, head=head)
    for side, sign in (('left', 1), ('right', -1)):
        hip = _add(pelvis, _rot_z((0, sign * R['hip_y'], R['hip_z'] - R['pelvis_z']), pyaw))
        knee = two_bone(hip, feet[side], R['thigh'], R['shin'], (1, sign * .04, 0))
        shoulder = _add(_add(pelvis, _mul(trunk, R['shoulder_z'] - R['pelvis_z'])), _rot_z((0, sign * R['shoulder_y'], 0), syaw))
        phase = math.cos(2 * math.pi * (p + (0 if sign > 0 else .5)))
        flex = -math.radians(c['arm']) * phase + math.radians(c['arm_c'])
        elbow_flex = math.radians(c['elbow'] + 8 * max(0., -phase))
        elbow, hand = _arm(shoulder, flex, math.radians(12 + 5 * shape), elbow_flex, sign, syaw * .5 - sign * math.radians(6), R)
        joints.update({'hip_' + side: hip, 'knee_' + side: knee, 'ankle_' + side: feet[side],
                       'shoulder_' + side: shoulder, 'elbow_' + side: elbow, 'hand_' + side: hand})
    return dict(state=mode, phase=p, stride_m=L, joints_enu_m=joints,
                feet={s: dict(forward=contacts[s][0], stance=contacts[s][1]) for s in ('left', 'right')})


def crawl_pose(p, L, rest=None, shape=0.):
    """Hands-and-knees crawl (Patrick, Noah & Yang 2009: adults crawl at ~0.3-0.5 m/s with a diagonal / lateral-sequence pattern,
    each limb on the ground ~70 % of the cycle). Knees and hands are the contacts (moving back at exactly L per cycle); shins and
    insteps lie on the ground behind the knees, arms nearly straight, trunk ~horizontal, head up."""
    R = REST if rest is None else rest; k = _k(R); duty = .72
    arm = R['upper_arm'] + R['forearm']; T = R['shoulder_z'] - R['pelvis_z']; kz = .065 * k; hz_hand = .075 * k
    def limb(q, x0, lift):
        if q < duty: return x0 - q * L, 0., True
        u = (q - duty) / (1 - duty); xa = x0 - duty * L; xb = x0
        return xa + (xb - xa) * _minjerk(u), lift * math.sin(math.pi * u), False
    kx0 = .5 * duty * L - .02 * k
    hx0 = T + .5 * duty * L + .03 * k
    knees = {}; hands = {}; st = {}
    for side, sign, ko, ho in (('left', 1, 0., .55), ('right', -1, .5, .05)):
        x, z, s_ = limb((p + ko) % 1., kx0, .06 * k); knees[side] = (x, sign * R['hip_y'] * 1.1, kz + z); st[side] = s_
        hx, hz, _ = limb((p + ho) % 1., hx0, .07 * k); hands[side] = (hx, sign * R['shoulder_y'] * .95, hz_hand + hz)
    # Hip heights from the knees (thigh ~ vertical over a kneeling knee), shoulder heights from the hands (arms ~ straight).
    hip_z = {s: knees[s][2] + math.sqrt(max(.01, (R['thigh'] * .995) ** 2 - (0 - knees[s][0]) ** 2)) for s in knees}
    hzm = sum(hip_z.values()) / 2
    pitch = 0.
    for _ in range(3):
        sx = T * math.cos(pitch)
        sz = {s: hands[s][2] + math.sqrt(max(.01, (arm * .985) ** 2 - (hands[s][0] - sx) ** 2 - (hands[s][1] - math.copysign(R['shoulder_y'], hands[s][1])) ** 2)) for s in hands}
        szm = sum(sz.values()) / 2; pitch = math.asin(max(-.5, min(.5, (szm - hzm) / T)))
    trunk = (math.cos(pitch), 0., math.sin(pitch))
    pelvis = (0., 0., hzm)
    neck = _add(pelvis, _mul(trunk, R['neck_z'] - R['pelvis_z']))
    hl = .14 if R is REST else R['head_z'] - R['neck_z']
    hd = _unit((math.cos(pitch) + .15, 0., .9)); head = _add(neck, _mul(hd, hl))
    joints = dict(pelvis=pelvis, neck=neck, head=head); feet = {}
    for side, sign in (('left', 1), ('right', -1)):
        hip = (0., sign * R['hip_y'], hip_z[side])
        kn = knees[side]; v = _sub(kn, hip); kn = _add(hip, _mul(_unit(v), R['thigh']))  # exact thigh length
        ank = _add(kn, (-R['shin'] * math.cos(math.radians(8)), 0., -min(kn[2] - R['ankle_h'] * .7, R['shin'] * math.sin(math.radians(8)))))
        ank = _add(kn, _mul(_unit(_sub(ank, kn)), R['shin']))
        shoulder = _add(_add(pelvis, _mul(trunk, T)), (0., sign * R['shoulder_y'], 0.))
        hand = hands[side]; d = _sub(hand, shoulder)
        if _len(d) > arm * .985: hand = _add(shoulder, _mul(_unit(d), arm * .985))
        elbow = two_bone(shoulder, hand, R['upper_arm'], R['forearm'], (-1., sign * .6, 0.))
        joints.update({'hip_' + side: hip, 'knee_' + side: kn, 'ankle_' + side: ank, 'shoulder_' + side: shoulder, 'elbow_' + side: elbow, 'hand_' + side: hand})
        feet[side] = dict(forward=_unit((-1., 0., -.35)), stance=st[side])
    return dict(state='crawl', phase=p, stride_m=L, joints_enu_m=joints, feet=feet)


IDLE_NAMES = ('stand', 'weight_shift', 'phone', 'arms_crossed', 'talk')


def idle_pose(kind, rest=None, hold=None):
    """Static standing poses (both feet planted)."""
    R = REST if rest is None else rest; k = _k(R)
    shift = .035 * k if kind == 'weight_shift' else .0
    pelvis = (0., shift, R['pelvis_z'] - .01 * k - (.015 * k if kind == 'weight_shift' else 0))
    trunk = (math.sin(math.radians(1.5)), -shift * .4, 1.); trunk = _unit(trunk)
    neck = _add(pelvis, _mul(trunk, R['neck_z'] - R['pelvis_z']))
    hk = 1. if R is REST else (R['head_z'] - R['neck_z']) / .14
    head_dir = (.06 * hk, 0., .14 * hk) if kind != 'phone' else (.09 * hk, 0., .11 * hk)
    head = _add(neck, head_dir)
    joints = dict(pelvis=pelvis, neck=neck, head=head); feet = {}
    for side, sign in (('left', 1), ('right', -1)):
        hip = _add(pelvis, (0, sign * R['hip_y'], R['hip_z'] - R['pelvis_z']))
        stance_y = sign * k * (.11 if kind != 'weight_shift' else (.07 if sign > 0 else .15))
        fwd_x = .0 if kind != 'weight_shift' else (.0 if sign > 0 else .08 * k)
        ankle = (fwd_x, stance_y, R['ankle_h'])
        knee = two_bone(hip, ankle, R['thigh'], R['shin'], (1, 0, 0))
        shoulder = _add(_add(pelvis, _mul(trunk, R['shoulder_z'] - R['pelvis_z'])), (0, sign * R['shoulder_y'], 0))
        if hold == 'right' and sign < 0:
            elbow, hand = _held(shoulder, sign, 0., R)
        elif kind == 'phone' and sign < 0 or kind == 'phone' and sign > 0:
            elbow, hand = _arm(shoulder, math.radians(8), math.radians(6), math.radians(100 if sign < 0 else 85), sign, 0., R)
            hand = (hand[0], hand[1] * .5, hand[2])
        elif kind == 'arms_crossed':
            elbow, _ = _arm(shoulder, math.radians(10), math.radians(10), 0., sign, 0., R)
            hand = (elbow[0] + .17 * k, -sign * .07 * k, elbow[2] + .1 * k)
        elif kind == 'talk' and sign > 0:
            elbow, hand = _arm(shoulder, math.radians(18), math.radians(12), math.radians(70), sign, math.radians(10), R)
        else:
            elbow, hand = _arm(shoulder, math.radians(3), math.radians(8 if kind != 'weight_shift' else 10), math.radians(12), sign, 0., R)
        yaw = math.radians(8) * sign
        joints.update({'hip_' + side: hip, 'knee_' + side: knee, 'ankle_' + side: ankle,
                       'shoulder_' + side: shoulder, 'elbow_' + side: elbow, 'hand_' + side: hand})
        feet[side] = dict(forward=(math.cos(yaw), math.sin(yaw), 0.), stance=True)
    return dict(state='idle', kind=kind, joints_enu_m=joints, feet=feet)


SEAT_HEIGHT_M = .45  # bench / chair seat top at the 1.75 m reference body (scaled by leg length for other bodies)


def sit_pose(rest=None, hold=None, seat_h=None):
    """v3: seated on a bench/chair edge (thighs ~horizontal, shins near vertical, feet flat, hands resting on the thighs).
    The buttock contact sits at x = 0 (local), height seat_h (default SEAT_HEIGHT_M x leg scale); the runtime places the
    agent so that this contact lands on the rendered seat."""
    R = REST if rest is None else rest; k = _k(R)
    sh = SEAT_HEIGHT_M * k if seat_h is None else seat_h
    hip_z = sh + .085 * k  # hip joint above the seat contact
    pelvis = (-.03 * k, 0., hip_z + (R['pelvis_z'] - R['hip_z']))
    lean = math.radians(-4.)  # slight recline against the backrest
    trunk = (math.sin(lean), 0., math.cos(lean))
    neck = _add(pelvis, _mul(trunk, R['neck_z'] - R['pelvis_z']))
    hl = .14 if R is REST else R['head_z'] - R['neck_z']
    head = _add(neck, (math.sin(math.radians(6)) * hl, 0., hl * math.cos(math.radians(6))))
    joints = dict(pelvis=pelvis, neck=neck, head=head); feet = {}
    for side, sign in (('left', 1), ('right', -1)):
        hip = _add(pelvis, (0, sign * R['hip_y'], R['hip_z'] - R['pelvis_z']))
        # Knee in front of the hip at about seat height; ankle below/slightly ahead of the knee, sole on the floor.
        ankle_y = sign * (R['hip_y'] + .03 * k)
        ankle_x = hip[0] + R['thigh'] * .93 + .05 * k
        ankle = (ankle_x, ankle_y, R['ankle_h'])
        knee = two_bone(hip, ankle, R['thigh'], R['shin'], (1, 0, .35))
        shoulder = _add(_add(pelvis, _mul(trunk, R['shoulder_z'] - R['pelvis_z'])), (0, sign * R['shoulder_y'], 0))
        if hold == 'right' and sign < 0:
            elbow, hand = _held(shoulder, sign, 0., R)
        else:
            # Hand resting on the front of the thigh.
            target = _add(_add(hip, _mul(_sub(knee, hip), .62)), (0, -sign * .015 * k, .07 * k))
            elbow = two_bone(shoulder, target, R['upper_arm'], R['forearm'], (-.35, sign * .5, -.2))
            hand = _add(elbow, _mul(_unit(_sub(target, elbow)), R['forearm']))
        joints.update({'hip_' + side: hip, 'knee_' + side: knee, 'ankle_' + side: ankle,
                       'shoulder_' + side: shoulder, 'elbow_' + side: elbow, 'hand_' + side: hand})
        yaw = math.radians(6) * sign
        feet[side] = dict(forward=(math.cos(yaw), math.sin(yaw), 0.), stance=True)
    return dict(state='idle', kind='sit', seat_height_m=sh, joints_enu_m=joints, feet=feet)


# ------------------------------------------------------------------------------------------------ v4: cycling
# Reference city bike for the 1.75 m REST body (metres, bike frame: origin on the ground midway between the wheel contacts,
# +x forward, +y left, +z up). Every value scales with the body's leg length (_k). Upright "city/trekking" geometry:
# 28-inch wheels (0.35 m tyre radius), 1.10 m wheelbase, 7 cm bottom-bracket drop, 170 mm cranks, 70 deg seat tube; the saddle
# height is solved for the REST leg (hip-ankle distance at bottom dead centre = 0.95 x thigh+shin, ~30 deg knee bend), the
# swept-back bar grips sit slightly above the saddle (torso lean ~20 deg).
BIKE = dict(wheel_r=.35, wheelbase=1.10, bb_drop=.07, chainstay=.45, crank=.17, pedal_y=.125, seat_angle_deg=70., grip=(.24, .28, 1.06),
            head_angle_deg=70., gear=2.4)


def _ankle_on_pedal(ball, pitch, R, k):
    """Ankle joint for a forefoot (ball) on a pedal surface point, foot pitch in rad (+ = toe up)."""
    f = (math.cos(pitch), 0., math.sin(pitch)); n = (-math.sin(pitch), 0., math.cos(pitch))
    return _add(_add(ball, _mul(f, -R['ball_fwd'])), _mul(n, R['ankle_h'])), f


def _pedal_pitch(theta):
    """Foot pitch over the crank revolution (theta 0 = crank up, increasing forward): heel drops through the power phase,
    toes point down near bottom dead centre (ankling)."""
    return math.radians(-8. + 12. * math.cos(theta) - 4. * math.sin(theta))


def bike_geometry(rest=None):
    """Bike landmarks for a body (scaled by leg length). Returns metres in the bike frame."""
    R = REST if rest is None else rest; k = _k(R); B = BIKE
    r = B['wheel_r'] * k; rear = (-B['wheelbase'] / 2 * k, 0., r); front = (B['wheelbase'] / 2 * k, 0., r)
    bb = (rear[0] + B['chainstay'] * k, 0., r - B['bb_drop'] * k)
    a = math.radians(B['seat_angle_deg']); u = (-math.cos(a), 0., math.sin(a))
    # Saddle height for the REST leg (proportions scale with k): bisection on the seat-tube length.
    Rk = {q: v * k for q, v in REST.items()}  # the REST body scaled to this leg length
    leg = Rk['thigh'] + Rk['shin']
    ball = (bb[0], Rk['hip_y'], bb[2] - B['crank'] * k); ank, _ = _ankle_on_pedal(ball, _pedal_pitch(math.pi), Rk, k)
    lo, hi = .3 * k, 1.2 * k
    for _ in range(60):
        h = (lo + hi) / 2; s = _add(bb, _mul(u, h)); hip = _add(s, (.03 * k, Rk['hip_y'], .085 * k))
        if _len(_sub(hip, ank)) < .95 * leg: lo = h
        else: hi = h
    saddle = _add(bb, _mul(u, (lo + hi) / 2))
    g = B['grip']
    return dict(k=k, wheel_r=r, rear_axle=rear, front_axle=front, bb=bb, crank=B['crank'] * k, pedal_y=B['pedal_y'] * k, saddle=saddle,
                seat_dir=u, grip_left=(g[0] * k, g[1] * k, g[2] * k), grip_right=(g[0] * k, -g[1] * k, g[2] * k), head_angle_deg=B['head_angle_deg'],
                gear=B['gear'])


def _rider_upper(R, k, pelvis, grips, look_up=0.):
    """Trunk lean that lets the hands reach the grips (elbows ~20 deg bent); returns joints for the upper body."""
    best = None
    for i in range(61):
        lean = math.radians(i)
        trunk = (math.sin(lean), 0., math.cos(lean))
        sh = _add(pelvis, _mul(trunk, R['shoulder_z'] - R['pelvis_z']))
        err = 0.
        for sign, grip in ((1, grips[0]), (-1, grips[1])):
            s = _add(sh, (0., sign * R['shoulder_y'], 0.)); err += abs(_len(_sub(grip, s)) - .93 * (R['upper_arm'] + R['forearm'] + .07 * k))
        if best is None or err < best[0]: best = (err, lean)
    lean = best[1]; trunk = (math.sin(lean), 0., math.cos(lean))
    neck = _add(pelvis, _mul(trunk, R['neck_z'] - R['pelvis_z']))
    hl = .14 if R is REST else R['head_z'] - R['neck_z']
    hlean = lean * .35 - look_up
    head = _add(neck, (math.sin(hlean) * hl, 0., hl * math.cos(hlean)))
    joints = dict(neck=neck, head=head)
    for side, sign, grip in (('left', 1, grips[0]), ('right', -1, grips[1])):
        shoulder = _add(_add(pelvis, _mul(trunk, R['shoulder_z'] - R['pelvis_z'])), (0., sign * R['shoulder_y'], 0.))
        d = _unit(_sub(grip, shoulder)); wrist = _sub(grip, _mul(d, .07 * k))  # palm centre ~7 cm beyond the wrist joint
        elbow = two_bone(shoulder, wrist, R['upper_arm'], R['forearm'], (-.25, sign * .7, -.6))
        hand = _add(elbow, _mul(_unit(_sub(wrist, elbow)), R['forearm']))
        joints.update({'shoulder_' + side: shoulder, 'elbow_' + side: elbow, 'hand_' + side: hand})
    return joints, lean


def ride_pose(p, rest=None, bike=None):
    """Pedalling on the reference city bike: crank phase p in [0,1) (left crank up at p=0, turning forward). Joints in the
    bike frame (the agent origin is the bike origin). Feet stay on the pedals (ball of the foot on the pedal axle point)."""
    R = REST if rest is None else rest; k = _k(R); B = bike or bike_geometry(rest)
    s = B['saddle']; pelvis = _add(s, (.03 * k, 0., .085 * k + (R['pelvis_z'] - R['hip_z'])))
    joints, lean = _rider_upper(R, k, pelvis, (B['grip_left'], B['grip_right']))
    joints['pelvis'] = pelvis; feet = {}
    for side, sign, off in (('left', 1, 0.), ('right', -1, math.pi)):
        th = 2 * math.pi * p + off
        ball = (B['bb'][0] + B['crank'] * math.sin(th), sign * B['pedal_y'], B['bb'][2] + B['crank'] * math.cos(th))
        ankle, f = _ankle_on_pedal(ball, _pedal_pitch(th), R, k)
        hip = _add(pelvis, (0., sign * R['hip_y'], R['hip_z'] - R['pelvis_z']))
        knee = two_bone(hip, ankle, R['thigh'], R['shin'], (1., sign * .08, .2))
        joints.update({'hip_' + side: hip, 'knee_' + side: knee, 'ankle_' + side: ankle})
        feet[side] = dict(forward=f, stance=False, pedal=ball)
    return dict(state='ride', phase=p, lean_rad=lean, joints_enu_m=joints, feet=feet)


def ride_stop_pose(rest=None, bike=None):
    """Stopped astride the bike (step-through frame): slid forward off the saddle, left foot on the ground beside the bottom
    bracket, right foot on the right pedal raised forward (ready to push off), hands on the grips."""
    R = REST if rest is None else rest; k = _k(R); B = bike or bike_geometry(rest)
    left_ground = (B['bb'][0] + .06 * k, .24 * k, R['ankle_h'])
    th_r = math.radians(60.)  # right crank forward-up
    ball_r = (B['bb'][0] + B['crank'] * math.sin(th_r), -B['pedal_y'], B['bb'][2] + B['crank'] * math.cos(th_r))
    ankle_r, f_r = _ankle_on_pedal(ball_r, math.radians(-4.), R, k)
    # Pelvis height: the grounded left leg nearly straight.
    leg = R['thigh'] + R['shin']
    px = B['saddle'][0] + .2 * k
    hipl_xy = (px, R['hip_y'])
    dz = math.sqrt(max(.01, (.97 * leg) ** 2 - (hipl_xy[0] - left_ground[0]) ** 2 - (hipl_xy[1] - left_ground[1]) ** 2))
    pelvis = (px, 0., left_ground[2] + dz - (R['hip_z'] - R['pelvis_z']))
    joints, lean = _rider_upper(R, k, pelvis, (B['grip_left'], B['grip_right']))
    joints['pelvis'] = pelvis; feet = {}
    for side, sign, ankle, f in (('left', 1, left_ground, (1., .08, 0.)), ('right', -1, ankle_r, f_r)):
        hip = _add(pelvis, (0., sign * R['hip_y'], R['hip_z'] - R['pelvis_z']))
        knee = two_bone(hip, ankle, R['thigh'], R['shin'], (1., sign * .1, .1))
        joints.update({'hip_' + side: hip, 'knee_' + side: knee, 'ankle_' + side: ankle})
        feet[side] = dict(forward=_unit(f), stance=side == 'left')
    return dict(state='ride_stop', lean_rad=lean, joints_enu_m=joints, feet=feet)


WALK_STRIDES = {'slow': 1.15, 'brisk': 1.38, 'stroll': .90, 'fast': 1.62}  # full stride (m) at the 1.75 m reference body; scaled by leg length
# v5: four walking stride sets; the runtime picks the set whose stride is closest to the speed-dependent stride of the agent
# (constant walk ratio, Sekiya & Nagasaki 1998: step length / cadence ~0.0064 m/(steps/min) x stature/1.70 m, so stride =
# 2 sqrt(0.0064 x 60 x v x H/1.70)): stroll ~0.5 m/s, slow ~0.85, brisk ~1.2, fast ~1.65 m/s (cadence 1.6-2.0 Hz around 1-1.6 m/s).
WALK_ORDER = ('slow', 'brisk', 'stroll', 'fast')  # frame-block order in the VAT (v4 blocks first)


def contacts(pose, rest=None):
    """v5: ground contact points per foot in the bake frame: [heel xyz, ball xyz] (crawl: the ground point under each knee, twice).
    Used by the foot-slide audit (contact points blended exactly like the VAT poses)."""
    R = REST if rest is None else rest; j = pose['joints_enu_m']; out = {}
    for side in ('left', 'right'):
        if pose.get('state') == 'crawl':
            kn = j['knee_' + side]; g = (kn[0], kn[1], max(0., kn[2] - .065 * _k(R))); out[side] = [*g, *g]; continue
        a = j['ankle_' + side]; f = _unit(pose['feet'][side]['forward']); ff = _unit((f[0], f[1], 0.)); l = (-ff[1], ff[0], 0.); n = _unit(_cross(f, l))
        heel = _sub(_sub(a, _mul(f, R['heel_back'])), _mul(n, R['ankle_h'])); ball = _sub(_add(a, _mul(f, R['ball_fwd'])), _mul(n, R['ankle_h']))
        out[side] = [round(x, 5) for x in (*heel, *ball)]
    return out
# v5 locomotion modes: full stride (m) at the 1.75 m reference body (scaled by leg length) and baked phases per cycle. Strides from
# speed / cadence: jog 2.5 m/s at ~162 steps/min -> 1.85 m; run 4.0 m/s at ~176 -> 2.7 m; sprint 7 m/s at ~4.2 steps/s -> 3.35 m;
# crouched sneak 0.6 m/s at ~90 steps/min -> 0.8 m; crawl 0.4 m/s at ~0.75 cycles/s -> 0.55 m; antalgic limp 0.8 m/s -> 0.95 m.
LOCO = {'jog': (1.85, 16), 'run': (2.7, 16), 'sprint': (3.35, 16), 'sneak': (.8, 24), 'crawl': (.55, 20), 'limp': (.95, 24)}


def loco_pose(mode, p, L, rest=None, shape=0.):
    if mode in RUN_CFG: return run_pose(p, L, mode, rest=rest, shape=shape)
    if mode == 'sneak': return dict(walk_pose(p, L, rest=rest, shape=shape, cfg=SNEAK_CFG), state='sneak')
    if mode == 'limp': return dict(walk_pose(p, L, rest=rest, shape=shape, limp=1.), state='limp')
    if mode == 'crawl': return crawl_pose(p, L, rest=rest, shape=shape)
    raise KeyError(mode)


def locomotion_cycles(rest, k):
    """(mode, stride_m, phases, pose(p, shape=0)) for every baked locomotion cycle of a body (gait check / bake)."""
    out = []
    for name, L in WALK_STRIDES.items():
        out.append(('walk_' + name, L * k, 32, lambda p, shape=0., L=L * k: walk_pose(p, L, rest=rest, shape=shape)))
    for mode, (L, n) in LOCO.items():
        out.append((mode, L * k, n, lambda p, shape=0., L=L * k, m=mode: loco_pose(m, p, L, rest=rest, shape=shape)))
    return out


def _ang(a, b, c):
    """Angle at b (degrees) between b->a and b->c."""
    u, v = _sub(a, b), _sub(c, b); return math.degrees(math.acos(max(-1., min(1., _dot(u, v) / max(1e-12, _len(u) * _len(v))))))


def pose_kinematics(pose):
    """v5: joint angles of a landmark pose (degrees / cm) for comparison with published gait kinematics. Sagittal angles are
    measured in the x-z plane (+ = flexion / forward); left side; pelvis yaw from the hip line."""
    j = pose['joints_enu_m']; hl, hr = j['hip_left'], j['hip_right']
    d = _sub(hl, hr); sh, el, ha = j['shoulder_left'], j['elbow_left'], j['hand_left']
    return dict(pelvis_yaw_deg=math.degrees(math.atan2(-d[0], d[1])), pelvis_sway_cm=j['pelvis'][1] * 100., pelvis_z_cm=j['pelvis'][2] * 100.,
                trunk_lean_deg=math.degrees(math.atan2(j['neck'][0] - j['pelvis'][0], j['neck'][2] - j['pelvis'][2])),
                hip_flex_deg=math.degrees(math.atan2(j['knee_left'][0] - hl[0], hl[2] - j['knee_left'][2])),
                knee_flex_deg=180. - _ang(hl, j['knee_left'], j['ankle_left']),
                shoulder_flex_deg=math.degrees(math.atan2(el[0] - sh[0], sh[2] - el[2])),
                shoulder_abd_deg=math.degrees(math.atan2(el[1] - sh[1], sh[2] - el[2])),
                elbow_flex_deg=180. - _ang(sh, el, ha))


def cycle_contact_slide(pose_fn, L, rest=None, n=600, ground=.01):
    """v5: largest ground-frame slide (m) of any contact point (heel / ball / kneeling knee) while it is within `ground` of the floor,
    over one cycle of pose_fn(p) with stride L (the pelvis advances L per cycle). The baked cycle itself must not slide."""
    anchor = {}; worst = 0.
    for i in range(n + 1):
        p = i / n; c = contacts(pose_fn(p), rest)
        for k, (x, z) in enumerate([(c[s][o] + p * L, c[s][o + 2]) for s in ('left', 'right') for o in (0, 3)]):
            if z < ground:
                anchor.setdefault(k, x); worst = max(worst, abs(x - anchor[k]))
            else: anchor.pop(k, None)
    return worst


def foot_slide_audit(L, phases=240, duty=.61):
    """Max world-space displacement of each stance contact over the cycle (should be ~0)."""
    worst = 0.
    for side_off in (0., .5):
        anchor = None
        for i in range(phases):
            p = i / phases; q = (p + side_off) % 1.
            if q >= duty - 1e-9: anchor = None; continue
            ankle, fwd, _ = _foot(q, L, duty, .08, 0.)
            pitch = math.asin(max(-1., min(1., fwd[2])))
            hb, bf, ah = REST['heel_back'], REST['ball_fwd'], REST['ankle_h']
            if q < .10: contact = ankle[0] - hb * math.cos(pitch) + ah * math.sin(pitch)  # heel
            elif q < duty - .24: contact = ankle[0]
            else: contact = ankle[0] + bf * math.cos(pitch) + ah * math.sin(pitch)  # ball
            world = contact + p * L if side_off == 0. else contact + p * L
            if q < .10: world += 0.
            elif q < duty - .24: world += 0.  # sole under ankle: offset constant within segment
            key = 'heel' if q < .1 else 'flat' if q < duty - .24 else 'ball'
            if anchor is None or anchor[0] != key: anchor = (key, world)
            worst = max(worst, abs(world - anchor[1]))
    return worst


if __name__ == '__main__':
    for L in (1.2, 1.45):
        print('stride', L, 'max stance slide m', round(foot_slide_audit(L), 6))
        for p in (0, .25, .5, .75):
            j = walk_pose(p, L)['joints_enu_m']
            print(' p', p, 'pelvis', [round(x, 3) for x in j['pelvis']], 'ankL', [round(x, 3) for x in j['ankle_left']], 'handL', [round(x, 3) for x in j['hand_left']])
