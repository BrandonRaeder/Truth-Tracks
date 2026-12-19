"""Create original low-cost human primitives and an explicit-clock pose fixture.

No Unreal, Blender or external process is launched. Original geometry is CC0;
this generator and motion code are MIT. Outputs are isolated new files.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from human_motion import (Body, WalkPath, add, dot, length, mul, rider_pose, standing_pose,
                          sub, unit, walking_pose)

ROOT = Path(__file__).resolve().parents[1]
ASSET_PATH = ROOT / "data/assets/humans/original_distance_humanoid_v1.json"


def lathe(rings, sides):
    vertices, rows, triangles = [], [], []
    for z, radius in rings:
        if radius == 0:
            rows.append([len(vertices)]); vertices.append([0., 0., z])
        else:
            rows.append(list(range(len(vertices), len(vertices) + sides)))
            vertices.extend([[radius * math.cos(i * math.tau / sides), radius * math.sin(i * math.tau / sides), z] for i in range(sides)])
    for a, b in zip(rows, rows[1:]):
        for i in range(sides):
            j = (i + 1) % sides
            if len(a) == 1: triangles.append([a[0], b[j], b[i]])
            elif len(b) == 1: triangles.append([a[i], a[j], b[0]])
            else: triangles.extend([[a[i], a[j], b[j]], [a[i], b[j], b[i]]])
    return {"vertices": vertices, "triangles": triangles}


def template():
    lods = {}
    for name, sides in (("near", 10), ("middle", 6), ("far", 4)):
        capsule = lathe([(0, 0), (.08, .72), (.20, 1), (.80, 1), (.92, .72), (1, 0)], sides)
        ellipsoid = lathe([(-1, 0), (-.7, .71414284), (0, 1), (.7, .71414284), (1, 0)], sides)
        foot = {"vertices": [[x, y, z] for z in (0., .075) for y in (-.045, .045) for x in (-.075, .18)],
                "triangles": [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                              [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]}
        lods[name] = {"capsule": capsule, "ellipsoid": ellipsoid, "foot": foot}
    parts = [{"name": "shirt", "kind": "segment", "from": "pelvis", "to": "neck", "radius_xy_m": [.13, .225], "role": "shirt", "extension_m": .025},
             {"name": "waist", "kind": "segment", "from": "hip_left", "to": "hip_right", "radius_xy_m": [.13, .11], "role": "trousers", "extension_m": .04},
             {"name": "head", "kind": "ellipsoid", "joint": "head", "radius_xyz_m": [.10, .095, .13], "role": "skin", "offset_m": [0, 0, 0]},
             {"name": "hair", "kind": "ellipsoid", "joint": "head", "radius_xyz_m": [.103, .098, .075], "role": "hair", "offset_m": [0, 0, .07]}]
    for side in ("left", "right"):
        parts.extend([
            {"name": "upper_leg_" + side, "kind": "segment", "from": "hip_" + side, "to": "knee_" + side, "radius_xy_m": [.085, .075], "role": "trousers", "extension_m": .04},
            {"name": "lower_leg_" + side, "kind": "segment", "from": "knee_" + side, "to": "ankle_" + side, "radius_xy_m": [.065, .055], "role": "trousers", "extension_m": .04},
            {"name": "upper_arm_" + side, "kind": "segment", "from": "shoulder_" + side, "to": "elbow_" + side, "radius_xy_m": [.06, .055], "role": "shirt", "extension_m": .025},
            {"name": "lower_arm_" + side, "kind": "segment", "from": "elbow_" + side, "to": "hand_" + side, "radius_xy_m": [.045, .037], "role": "skin", "extension_m": .025},
            {"name": "hand_" + side, "kind": "ellipsoid", "joint": "hand_" + side, "radius_xyz_m": [.045, .032, .075], "role": "skin", "offset_m": [0, 0, -.02]},
            {"name": "shoe_" + side, "kind": "foot", "side": side, "role": "shoe"}
        ])
    result = {"schema_version": 1, "id": "truthtracks_original_distance_humanoid_v1", "creator": "TruthTracks contributors",
              "license": "CC0-1.0", "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
              "license_file": "data/assets/humans/ORIGINAL_HUMAN_GEOMETRY_LICENSE",
              "originality": "Original geometric primitives and part assembly. No external human mesh, rig, animation, photo, scan or engine content.",
              "coordinates": "Right-handed ENU metres; local +X forward, +Y left, +Z up. Triangles CCW outward. Native +Y reflection requires winding reversal.",
              "baseline_stature_m": 1.75, "lods": lods, "parts": parts,
              "materials_linear_rgb": {"shirt": [.075, .21, .30], "trousers": [.055, .065, .075], "skin": [.46, .275, .16], "hair": [.045, .03, .02], "shoe": [.025, .025, .025]},
              "rendering": {"shading": "opaque default-lit; roughness 0.8; no emission, texture, engine material time, cloth or facial morphs",
                            "lod_policy": "Prototype budgets only; select at shot planning and freeze within shutter. No calibrated screen-size thresholds."},
              "limits": ["Segmented rigid parts, not continuous skinned clothing. Joint pinching, simple hands/head and uncalibrated proportions remain.",
                         "Intended for distant silhouette and movement tests; not accepted native visual quality or a human biomechanics model."]}
    result["triangle_budget_per_actor"] = {lod: sum(len(meshes["capsule" if p["kind"] == "segment" else p["kind"]]["triangles"]) for p in parts) for lod, meshes in lods.items()}
    return result


def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def baked_parts(asset, pose, scale=1., lod="near"):
    joints = pose["joints_enu_m"]; yaw = pose.get("yaw_rad", 0.)
    if "vehicle_quaternion_xyzw" in pose:
        from human_motion import rigid_point
        q = pose["vehicle_quaternion_xyzw"]
        forward = rigid_point((0., 0., 0.), q, (1., 0., 0.))
    else: forward = (math.cos(yaw), math.sin(yaw), 0.)
    for part in asset["parts"]:
        if part["kind"] == "segment":
            a, b = joints[part["from"]], joints[part["to"]]; z = unit(sub(b, a))
            x = sub(forward, mul(z, dot(forward, z)))
            if length(x) < 1e-7: x = sub((0., 0., 1.), mul(z, z[2]))
            x = unit(x); y = cross(z, x)
            extent = part["extension_m"] * scale
            origin = sub(a, mul(z, extent)); size = length(sub(b, a)) + 2 * extent
            rx, ry = [v * scale for v in part["radius_xy_m"]]
            def transform(v): return add(origin, add(add(mul(x, v[0] * rx), mul(y, v[1] * ry)), mul(z, v[2] * size)))
            mesh = asset["lods"][lod]["capsule"]
        elif part["kind"] == "ellipsoid":
            center = add(joints[part["joint"]], mul(part["offset_m"], scale)); radii = mul(part["radius_xyz_m"], scale)
            def transform(v): return add(center, tuple(a * b for a, b in zip(v, radii)))
            mesh = asset["lods"][lod]["ellipsoid"]
        else:
            side = part["side"]
            if "feet" in pose:
                center = pose["feet"][side]["sole_enu_m"]; angle = pose["feet"][side]["yaw_rad"]
            else:
                center = pose["contacts_enu_m"][side + "_foot"]; angle = math.atan2(forward[1], forward[0])
            fx = (math.cos(angle), math.sin(angle), 0.); fy = (-fx[1], fx[0], 0.)
            def transform(v): return add(center, add(add(mul(fx, v[0] * scale), mul(fy, v[1] * scale)), (0, 0, v[2] * scale)))
            mesh = asset["lods"][lod]["foot"]
        yield {"name": part["name"], "role": part["role"], "vertices": [transform(v) for v in mesh["vertices"]], "triangles": mesh["triangles"]}


def write_obj(path, asset, poses):
    mtl = path.with_suffix(".mtl")
    with mtl.open("x", encoding="utf-8") as f:
        for name, color in asset["materials_linear_rgb"].items():
            f.write(f"newmtl {name}\nKd {' '.join(map(str, color))}\nNs 8\nd 1\n\n")
    with path.open("x", encoding="utf-8") as f:
        f.write("# Original CC0 segmented humanoid geometry; diagnostic tableau, no native render claim.\nmtllib " + mtl.name + "\n")
        offset = 1
        for index, pose in enumerate(poses):
            # Presentation layout only, never used as recorded motion history.
            origin = pose["joints_enu_m"]["pelvis"]
            for part in baked_parts(asset, pose):
                f.write(f"o human_{index}_{part['name']}\nusemtl {part['role']}\n")
                for point in part["vertices"]:
                    v = add(sub(point, (origin[0], origin[1], 0.)), (index * 2.4, 0., 0.))
                    f.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
                for triangle in part["triangles"]: f.write("f " + " ".join(str(i + offset) for i in triangle) + "\n")
                offset += len(part["vertices"])


def prepare(output):
    output = Path(output).resolve()
    if output.exists(): raise ValueError("Fixture output must be new; preserve previous evidence")
    asset = template(); asset_bytes = json.dumps(asset, indent=2, allow_nan=False).encode()
    ASSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ASSET_PATH.exists():
        if ASSET_PATH.read_bytes() != asset_bytes: raise ValueError("Original mesh asset differs; publish a new version")
    else: ASSET_PATH.write_bytes(asset_bytes)
    output.mkdir(parents=True)
    path = WalkPath([[-3, 0], [3, 0], [5, 2], [9, 2]])
    ground = lambda x, y: .03 * x + .025 * math.sin(2 * x)
    anchors = {"seat": [0, 0, .85], "left_grip": [.6, .25, 1.05], "right_grip": [.6, -.25, 1.05],
               "crank_center": [.2, 0, .3], "crank_radius_m": .17, "wheel_radius_m": .34, "wheel_turns_per_crank_turn": 2.5,
               "left_foot": [.05, .16, .3], "right_foot": [.05, -.16, .3]}
    def yaw_roll(yaw, roll):
        return (math.sin(roll / 2) * math.cos(yaw / 2), math.sin(roll / 2) * math.sin(yaw / 2), math.cos(roll / 2) * math.sin(yaw / 2), math.cos(roll / 2) * math.cos(yaw / 2))
    frames = []
    for frame in range(121):
        t = frame / 30
        actors = [walking_pose(path, 1.4 + 1.3 * t, ground), standing_pose((0., 2.), -.4, ground, t, .15),
                  rider_pose((4 * t, 4., 0.), yaw_roll(.2, .12), anchors, 4 * t, "bicycle"),
                  rider_pose((5 * t, 7., 0.), yaw_roll(-.4, -.17), anchors, 5 * t, "motorcycle")]
        frames.append({"frame": frame, "time_s": t, "actors": [{"id": f"human_{i}", **pose} for i, pose in enumerate(actors)]})
    proof = {"schema_version": 1, "format": "truthtracks_human_pose_preview_v1", "mode": "isolated_original_fixture_not_active",
             "asset_file": ASSET_PATH.relative_to(ROOT).as_posix(), "asset_sha256": hashlib.sha256(asset_bytes).hexdigest(),
             "coordinates": asset["coordinates"], "body": asdict(Body()), "joints": sorted(frames[0]["actors"][0]["joints_enu_m"]),
             "duration_s": 4., "sample_hz": 30, "frames": frames,
             "terrain": "Explicit synthetic analytic slope/roughness for walking and standing only; not actual scene elevation",
             "rider_anchors": anchors, "rider_anchor_scope": "Original demonstration dimensions; real bike/motorcycle assets require separately measured anchors and fit checks.",
             "source_sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("tools/human_motion.py", "tools/prepare_human_fixture.py")},
             "limitations": ["No collision avoidance, crowd simulation, group formation, NavMesh/ZoneGraph adapter, native material/geometry or shutter submission proof yet.",
                            "Continuous poses must be evaluated at actual shutter times from continuous path distance; these 30Hz examples must not be relabelled exact subframe native proof.",
                            "No integrated walking acceleration/stop scheduler yet; distance from the eventual fixed-step route planner is an explicit input."]}
    fixture = output / "fixture.json"; fixture.write_text(json.dumps(proof, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    write_obj(output / "original_humans_preview.obj", asset, [frames[30]["actors"][i] for i in range(4)])
    return {"passed": True, "asset": str(ASSET_PATH), "asset_sha256": proof["asset_sha256"], "fixture": str(fixture),
            "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(), "frames": len(frames), "actors": 4,
            "triangles_per_actor": asset["triangle_budget_per_actor"], "native_rendered": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--output", type=Path, required=True); args = p.parse_args()
    print(json.dumps(prepare(args.output), indent=2))
