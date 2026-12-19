"""Original explicit-distance human pose prototype; no engine or asset code.

ENU/world and vehicle-local coordinates are x forward/east, y left/north, z up.
Foot targets use immutable distance-indexed contact anchors, not frame updates.
These CPU landmarks are a prototype, not validated natural crowd locomotion.
See tools/HUMAN_MOTION_LICENSE. No existing scene/native integration is active.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
import hashlib
import math


def add(a, b): return tuple(x + y for x, y in zip(a, b))
def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def mul(a, s): return tuple(x * s for x in a)
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def length(a): return math.sqrt(dot(a, a))
def unit(a):
    size = length(a)
    if size < 1e-10: raise ValueError("Degenerate direction")
    return mul(a, 1 / size)
def lerp(a, b, t): return add(mul(a, 1 - t), mul(b, t))
def smooth(t): return t * t * (3 - 2 * t)


def finite_point(value, dimensions=3):
    if not isinstance(value, (tuple, list)) or len(value) != dimensions or any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in value):
        raise ValueError("Expected finite coordinate")
    return tuple(float(x) for x in value)


class WalkPath:
    """Rounded, distance-indexed XY route inside caller-validated walkable space.

    Quadratic corner cuts are bounded by neighbouring segment lengths. Every
    <=10cm chord sample is checked when walkable is supplied; this is a sampled
    clearance check, not a full swept-capsule or navigation/pathfinding proof.
    Terrain height/contact is sampled separately from the actual ground model.
    """
    def __init__(self, points, corner_radius_m=.6, walkable=None):
        if not 0 <= corner_radius_m <= 3 or not 2 <= len(points) <= 4096:
            raise ValueError("Invalid bounded walking route")
        p = [finite_point(x, 2) for x in points]
        if any(length(sub(a, b)) < .1 for a, b in zip(p, p[1:])):
            raise ValueError("Repeated/short route segment")
        rounded = [p[0]]
        for i in range(1, len(p) - 1):
            before, after = unit(sub(p[i], p[i - 1])), unit(sub(p[i + 1], p[i]))
            if dot(before, after) < -.95:
                raise ValueError("Route reversal needs an explicit stop/turn state")
            cut = min(corner_radius_m, length(sub(p[i], p[i - 1])) * .25, length(sub(p[i + 1], p[i])) * .25)
            a, b = sub(p[i], mul(before, cut)), add(p[i], mul(after, cut))
            rounded.append(a)
            if cut:
                for j in range(1, 17):
                    t = j / 16
                    rounded.append(add(add(mul(a, (1 - t) ** 2), mul(p[i], 2 * t * (1 - t))), mul(b, t * t)))
        rounded.append(p[-1])
        self.points = [rounded[0]]
        for point in rounded[1:]:
            if length(sub(point, self.points[-1])) > 1e-9:
                self.points.append(point)
        self.distances = [0.]
        for a, b in zip(self.points, self.points[1:]):
            span = length(sub(b, a))
            if walkable:
                count = max(1, math.ceil(span / .1))
                for j in range(count + 1):
                    if not walkable(*lerp(a, b, j / count)):
                        raise ValueError("Rounded route leaves supplied walkable corridor")
            self.distances.append(self.distances[-1] + span)
        self.length_m = self.distances[-1]

    def at(self, distance_m):
        if not math.isfinite(distance_m): raise ValueError("Invalid route distance")
        s = max(0., min(self.length_m, distance_m))
        i = min(len(self.points) - 2, max(0, bisect.bisect_right(self.distances, s) - 1))
        t = (s - self.distances[i]) / (self.distances[i + 1] - self.distances[i])
        return lerp(self.points[i], self.points[i + 1], t)

    def forward(self, distance_m):
        s = max(0., min(self.length_m, distance_m))
        return (*unit(sub(self.at(min(self.length_m, s + .15)), self.at(max(0., s - .15)))), 0.)


@dataclass(frozen=True)
class Body:
    stature_m: float = 1.75
    stride_m: float = 1.2  # full left-to-left cycle, not single step length
    duty: float = .60
    swing_clearance_m: float = .075

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.stature_m, self.stride_m, self.duty, self.swing_clearance_m)) or not 1.4 <= self.stature_m <= 2.05 or not .7 <= self.stride_m <= 1.4 or not .5 <= self.duty <= .7 or not .03 <= self.swing_clearance_m <= .15:
            raise ValueError("Invalid prototype gait/body bounds")

    @property
    def scale(self): return self.stature_m / 1.75


def actor_variation(identity, seed=42):
    """Bounded appearance-independent motion priors, not population statistics."""
    def value(channel):
        return int.from_bytes(hashlib.sha256(f"human_v1/{seed}/{identity}/{channel}".encode()).digest()[:8], "big") / 2**64
    return {"walk_speed_mps": 1.05 + .55 * value("speed"), "stride_m": 1.02 + .22 * value("stride"),
            "stature_m": 1.55 + .35 * value("stature"), "idle_phase": value("idle")}


def two_bone(root, target, first_m, second_m, pole):
    """Exact two-segment IK; rejects unreachable targets rather than stretching."""
    root, target, pole = finite_point(root), finite_point(target), finite_point(pole)
    if not all(math.isfinite(x) and x > 0 for x in (first_m, second_m)):
        raise ValueError("Invalid limb lengths")
    delta = sub(target, root); span = length(delta)
    if span > first_m + second_m + 1e-8 or span < abs(first_m - second_m) + 1e-8:
        raise ValueError("Unreachable human contact target")
    along = mul(delta, 1 / span)
    bend = sub(pole, mul(along, dot(pole, along)))
    if length(bend) < 1e-8:
        axis = min(((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), key=lambda v: abs(dot(v, along)))
        bend = sub(axis, mul(along, dot(axis, along)))
    bend = unit(bend)
    a = (first_m**2 - second_m**2 + span**2) / (2 * span)
    h = math.sqrt(max(0., first_m**2 - a**2))
    return add(add(root, mul(along, a)), mul(bend, h))


def foot_target(path, distance_m, side, ground, body=Body()):
    """World-space foot sole contact: fixed in stance, eased during swing."""
    if side not in {"left", "right"}: raise ValueError("Unknown foot")
    offset = 0. if side == "left" else .5
    cycles = distance_m / body.stride_m + offset
    cycle = math.floor(cycles); phase = cycles - cycle
    heel_distance = (cycle - offset + .30) * body.stride_m
    def contact(s):
        xy = path.at(s); forward = path.forward(s); across = (-forward[1], forward[0])
        xy = add(xy, mul(across, (.1 if side == "left" else -.1) * body.scale))
        z = ground(*xy)
        if not isinstance(z, (float, int)) or not math.isfinite(z): raise ValueError("Missing ground support")
        return (*xy, z)
    start = contact(heel_distance)
    facing = path.forward(heel_distance)
    stance = phase < body.duty
    if stance:
        target = start
    else:
        u = (phase - body.duty) / (1 - body.duty)
        target = lerp(start, contact(heel_distance + body.stride_m), smooth(u))
        facing = unit(lerp(facing, path.forward(heel_distance + body.stride_m), smooth(u)))
        # Nonlinear terrain can protrude between endpoint heights; keep the
        # swing sole above its actual queried support as well as the eased arc.
        support = ground(*target[:2])
        if not isinstance(support, (int, float)) or not math.isfinite(support): raise ValueError("Missing swing ground support")
        target = (*target[:2], max(target[2], support) + body.swing_clearance_m * math.sin(math.pi * u)**2)
    return {"sole_enu_m": target, "yaw_rad": math.atan2(facing[1], facing[0]), "stance": stance, "phase": phase}


def _landmarks(xy, forward, ground, feet, body, phase):
    side = (-forward[1], forward[0], 0.)
    ground_z = ground(*xy)
    if not isinstance(ground_z, (float, int)) or not math.isfinite(ground_z): raise ValueError("Missing body ground support")
    leg = .46 * body.scale; ankle_height = .08 * body.scale
    # Allow small pelvis lowering to meet both real feet without stretching.
    pelvis_z = ground_z + .995 * body.scale
    for name, sign in (("left", 1), ("right", -1)):
        hip_xy = add(xy, mul(side[:2], sign * .09 * body.scale))
        foot = feet[name]["sole_enu_m"]
        h2 = (2 * leg - .003)**2 - length(sub(hip_xy, foot[:2]))**2
        if h2 <= 0: raise ValueError("Stride/terrain exceeds prototype limb reach")
        pelvis_z = min(pelvis_z, foot[2] + ankle_height + math.sqrt(h2))
    if pelvis_z < ground_z + .70 * body.scale:
        raise ValueError("Terrain step requires a different locomotion state")
    pelvis = (*xy, pelvis_z)
    joints = {"pelvis": pelvis, "neck": add(pelvis, (0, 0, .49 * body.scale)),
              "head": add(pelvis, (0, 0, .625 * body.scale))}
    for name, sign in (("left", 1), ("right", -1)):
        hip = add(pelvis, mul(side, sign * .09 * body.scale))
        ankle = add(feet[name]["sole_enu_m"], (0., 0., ankle_height))
        knee = two_bone(hip, ankle, leg, leg, forward)
        shoulder = add(add(pelvis, (0, 0, .435 * body.scale)), mul(side, sign * .19 * body.scale))
        angle = 0. if phase is None else -sign * .20 * math.cos(phase)
        hand = add(shoulder, add(add(mul(side, sign * .025 * body.scale), mul(forward, .574 * math.sin(angle) * body.scale)), (0, 0, -.574 * math.cos(angle) * body.scale)))
        elbow = two_bone(shoulder, hand, .30 * body.scale, .28 * body.scale, forward)
        for joint, value in (("hip", hip), ("knee", knee), ("ankle", ankle), ("shoulder", shoulder), ("elbow", elbow), ("hand", hand)):
            joints[joint + "_" + name] = value
    return joints


def walking_pose(path, distance_m, ground, body=Body()):
    """Shared landmark rig with planted terrain-following feet and leg IK.

    Caller supplies distance from a continuous acceleration-aware trajectory.
    Current scope excludes terrain-normal shoe tilt, stairs, running, fallbacks
    for unreachable steps, obstacle avoidance, group behavior and native skinning.
    """
    if not math.isfinite(distance_m) or not .7 <= body.stride_m / body.scale <= 1.45:
        raise ValueError("Unsupported gait distance/stride")
    xy = path.at(distance_m); forward = path.forward(distance_m)
    feet = {s: foot_target(path, distance_m, s, ground, body) for s in ("left", "right")}
    joints = _landmarks(xy, forward, ground, feet, body, distance_m / body.stride_m * math.tau)
    return {"state": "walk", "distance_m": distance_m, "yaw_rad": math.atan2(forward[1], forward[0]), "feet": feet, "joints_enu_m": joints}


def standing_pose(position_xy_m, yaw_rad, ground, time_s, idle_phase=0., body=Body()):
    """Planted standing pose with small explicit-clock head/neck idle motion."""
    xy = finite_point(position_xy_m, 2)
    if not all(math.isfinite(x) for x in (yaw_rad, time_s, idle_phase)): raise ValueError("Invalid idle clock/orientation")
    forward = (math.cos(yaw_rad), math.sin(yaw_rad), 0.); side = (-forward[1], forward[0])
    feet = {}
    for name, sign in (("left", 1), ("right", -1)):
        point = add(xy, mul(side, sign * .1 * body.scale)); z = ground(*point)
        if not isinstance(z, (int, float)) or not math.isfinite(z): raise ValueError("Missing standing ground support")
        feet[name] = {"sole_enu_m": (*point, z), "yaw_rad": yaw_rad, "stance": True, "phase": None}
    joints = _landmarks(xy, forward, ground, feet, body, None)
    sway = .006 * body.scale * math.sin(math.remainder(time_s, 8.) * math.tau / 8 + idle_phase * math.tau)
    for name in ("neck", "head"): joints[name] = add(joints[name], mul(forward, sway))
    return {"state": "idle", "yaw_rad": yaw_rad, "feet": feet, "joints_enu_m": joints}


def rigid_point(position_enu_m, quaternion_xyzw, local_point_m):
    """Vehicle pose includes lean/pitch; never discard it or scale seat offsets."""
    position, p = finite_point(position_enu_m), finite_point(local_point_m)
    q = finite_point(quaternion_xyzw, 4)
    if abs(dot(q, q) - 1) > 1e-7: raise ValueError("Vehicle orientation must be a unit quaternion")
    x, y, z, w = q; vx, vy, vz = p
    t = (2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx))
    cross = (y * t[2] - z * t[1], z * t[0] - x * t[2], x * t[1] - y * t[0])
    return add(position, add(p, add(mul(t, w), cross)))


def rider_targets(position_enu_m, quaternion_xyzw, anchors, distance_m, kind="bicycle"):
    """Actual vehicle-local seat/grips/pegs or crank contact targets.

    Anchors are per-asset SI metadata, not guessed from a model name/bounds.
    Cycling phase derives from signed wheel distance/gearing and stops at rest.
    This outputs contacts for a shared rig; it is not bike dynamics or an
    anatomical seated-pose solver. Motorbike roll/lean comes from its vehicle.
    """
    if kind not in {"bicycle", "motorcycle"} or not math.isfinite(distance_m): raise ValueError("Invalid rider mode/distance")
    local = {key: finite_point(anchors[key]) for key in ("seat", "left_grip", "right_grip")}
    phase = None
    if kind == "bicycle":
        radius = anchors["crank_radius_m"]; wheel = anchors["wheel_radius_m"]; ratio = anchors["wheel_turns_per_crank_turn"]
        if not all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in (radius, wheel, ratio)) or not .08 <= radius <= .25 or not .15 <= wheel <= .55 or not .5 <= ratio <= 6:
            raise ValueError("Invalid measured bicycle crank/gear metadata")
        center = finite_point(anchors["crank_center"])
        phase = math.remainder(distance_m / (wheel * ratio), math.tau)
        for side, sign, offset in (("left", 1, 0), ("right", -1, math.pi)):
            local[side + "_foot"] = add(center, (radius * math.cos(phase + offset), .09 * sign, radius * math.sin(phase + offset)))
    else:
        local.update({key: finite_point(anchors[key]) for key in ("left_foot", "right_foot")})
    world = {key: rigid_point(position_enu_m, quaternion_xyzw, value) for key, value in local.items()}
    return {"state": "cycle" if kind == "bicycle" else "motorcycle_seated", "contacts_enu_m": world,
            "crank_phase_rad": phase, "vehicle_quaternion_xyzw": tuple(quaternion_xyzw),
            "scope": "Rigid contact attachment and analytic pedal phase; rig/mesh fit and native pose acceptance pending."}


def rider_pose(position_enu_m, quaternion_xyzw, anchors, distance_m, kind="bicycle", body=Body(), torso_lean_deg=30.):
    """Seated landmark rig fitting explicit seat/grips/pegs/pedals with IK.

    A vehicle's real seat geometry and the selected body must fit; invalid
    reaches reject. Torso lean is an appearance prior, not balancing dynamics.
    """
    if not math.isfinite(torso_lean_deg) or not 0 <= torso_lean_deg <= 55: raise ValueError("Invalid seated torso lean")
    local = rider_targets((0., 0., 0.), (0., 0., 0., 1.), anchors, distance_m, kind)
    contacts = local["contacts_enu_m"]; scale = body.scale; torso = (math.sin(math.radians(torso_lean_deg)), 0., math.cos(math.radians(torso_lean_deg)))
    pelvis = add(contacts["seat"], (0., 0., .10 * scale))
    joints = {"pelvis": pelvis, "neck": add(pelvis, mul(torso, .49 * scale)), "head": add(pelvis, mul(torso, .625 * scale))}
    for name, sign in (("left", 1), ("right", -1)):
        hip = add(pelvis, (0, sign * .09 * scale, 0))
        ankle = add(contacts[name + "_foot"], (0, 0, .08 * scale))
        knee = two_bone(hip, ankle, .46 * scale, .46 * scale, (1, 0, 0))
        shoulder = add(add(pelvis, mul(torso, .435 * scale)), (0, sign * .19 * scale, 0))
        hand = contacts[name + "_grip"]
        elbow = two_bone(shoulder, hand, .30 * scale, .28 * scale, (0, sign, -.2))
        for key, value in (("hip", hip), ("knee", knee), ("ankle", ankle), ("shoulder", shoulder), ("elbow", elbow), ("hand", hand)):
            joints[key + "_" + name] = value
    world = {key: rigid_point(position_enu_m, quaternion_xyzw, value) for key, value in joints.items()}
    result = rider_targets(position_enu_m, quaternion_xyzw, anchors, distance_m, kind)
    # Native mesh adapter uses ankle-minus-height for a simple sole; a future
    # shoe rig can use the preserved pedal/peg contact orientation explicitly.
    result.update({"joints_enu_m": world, "torso_lean_deg": torso_lean_deg})
    return result
