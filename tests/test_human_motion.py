import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from human_motion import Body, WalkPath, actor_variation, foot_target, length, rigid_point, rider_pose, rider_targets, standing_pose, sub, walking_pose


class HumanMotionTests(unittest.TestCase):
    def test_replay_reset_and_shared_shutter_samples_do_not_depend_on_frame_order(self):
        path = WalkPath([[-10, 0], [0, 0], [8, 4], [20, 4]])
        ground = lambda x, y: .025 * x + .01 * math.sin(x)
        distances = [2 + i / 120 for i in range(120)]
        reference = [walking_pose(path, d, ground) for d in distances]
        self.assertEqual(reference, list(reversed([walking_pose(path, d, ground) for d in reversed(distances)])))
        self.assertEqual(reference[::4], [walking_pose(path, d, ground) for d in distances[::4]])
        self.assertEqual(actor_variation("p3"), actor_variation("p3"))
        self.assertNotEqual(actor_variation("p3"), actor_variation("p4"))
        for distance in (0., path.length_m): self.assertTrue(walking_pose(path, distance, ground)["joints_enu_m"])
        idle = [standing_pose((0, 0), .7, ground, t, .25) for t in (0, 1, 4)]
        self.assertEqual(idle[0]["feet"], idle[1]["feet"])
        self.assertNotEqual(idle[0]["joints_enu_m"]["head"], idle[1]["joints_enu_m"]["head"])
        flat = standing_pose((0, 0), 0., lambda x, y: 0., 0.)['joints_enu_m']
        def flexion(a, b, c):
            u, v = sub(b, a), sub(c, b)
            return math.degrees(math.acos(sum(x*y for x,y in zip(u,v)) / (length(u)*length(v))))
        self.assertLess(flexion(flat['hip_left'], flat['knee_left'], flat['ankle_left']), 15.)
        self.assertTrue(10 < flexion(flat['shoulder_left'], flat['elbow_left'], flat['hand_left']) < 20)
        self.assertAlmostEqual(flat['hand_left'][0], flat['shoulder_left'][0])
        stride = walking_pose(WalkPath([[0,0],[30,0]]), 4.8, lambda x,y:0.)['joints_enu_m']
        self.assertLess(stride['hand_left'][0], stride['shoulder_left'][0])

    def test_stance_foot_is_planted_on_uneven_ground_and_ik_never_stretches(self):
        path = WalkPath([[0, 0], [30, 0]])
        ground = lambda x, y: .04 * x + .02 * math.sin(x * 2)
        targets = [foot_target(path, 4.8 + p * 1.2, "left", ground) for p in (.05, .15, .25, .45)]
        self.assertTrue(all(t["stance"] for t in targets))
        self.assertEqual(len({t["sole_enu_m"] for t in targets}), 1)
        foot = targets[0]["sole_enu_m"]; self.assertAlmostEqual(foot[2], ground(*foot[:2]))
        body = Body()
        for i in range(121):
            pose = walking_pose(path, 4.8 + i * 1.2 / 120, ground, body); joints = pose["joints_enu_m"]
            for side in ("left", "right"):
                self.assertAlmostEqual(length(sub(joints["hip_" + side], joints["knee_" + side])), .46, places=10)
                self.assertAlmostEqual(length(sub(joints["knee_" + side], joints["ankle_" + side])), .46, places=10)
                sole = pose["feet"][side]["sole_enu_m"]
                self.assertGreaterEqual(sole[2] + 1e-10, ground(*sole[:2]))

    def test_smoothed_turns_respect_supplied_walkable_corridor_or_refuse(self):
        path = WalkPath([[0, 0], [5, 0], [5, 5]], walkable=lambda x, y: -.5 <= x <= 5.5 and -.5 <= y <= 5.5)
        headings = [math.atan2(path.forward(s)[1], path.forward(s)[0]) for s in [4.3 + .025 * i for i in range(45)]]
        self.assertLess(max(abs(b - a) for a, b in zip(headings, headings[1:])), .16)
        with self.assertRaises(ValueError): WalkPath([[0, 0], [5, 0], [5, 5]], walkable=lambda x, y: not (x > 4.4 and .1 < y < .6))
        with self.assertRaises(ValueError): WalkPath([[0, 0], [5, 0], [0, 0]])

    def test_rider_contacts_rotate_with_vehicle_and_pedals_follow_distance(self):
        anchors = {"seat": [0, 0, .85], "left_grip": [.6, .25, 1.05], "right_grip": [.6, -.25, 1.05],
                   "crank_center": [.2, 0, .3], "crank_radius_m": .17, "wheel_radius_m": .34, "wheel_turns_per_crank_turn": 2.5,
                   "left_foot": [.05, .16, .3], "right_foot": [.05, -.16, .3]}
        q = (0., 0., math.sin(math.pi / 4), math.cos(math.pi / 4)); position = (10., 20., 3.)
        first = rider_targets(position, q, anchors, 1.)
        self.assertEqual(first, rider_targets(position, q, anchors, 1.))
        self.assertEqual(first["contacts_enu_m"]["seat"], rigid_point(position, q, anchors["seat"]))
        full = 2 * math.pi * .34 * 2.5
        final = rider_targets(position, q, anchors, 1. + full)
        for key in first["contacts_enu_m"]:
            self.assertLess(length(sub(first["contacts_enu_m"][key], final["contacts_enu_m"][key])), 1e-12)
        motor = rider_targets(position, q, anchors, 100, "motorcycle")
        self.assertIsNone(motor["crank_phase_rad"])
        for kind in ("bicycle", "motorcycle"):
            for i in range(65):
                pose = rider_pose(position, q, anchors, i * full / 64, kind)
                j = pose["joints_enu_m"]
                for side in ("left", "right"):
                    self.assertAlmostEqual(length(sub(j["hip_" + side], j["knee_" + side])), .46, places=10)
                    self.assertAlmostEqual(length(sub(j["elbow_" + side], j["hand_" + side])), .28, places=10)
        with self.assertRaises(ValueError): rider_targets(position, (0, 0, 0, 2), anchors, 1.)

    def test_original_shared_mesh_has_outward_finite_nonzero_triangles_and_small_lods(self):
        from prepare_human_fixture import cross, template
        from human_motion import dot
        asset = template()
        self.assertLess(asset["triangle_budget_per_actor"]["near"], 1500)
        self.assertLess(asset["triangle_budget_per_actor"]["far"], 500)
        for lod in asset["lods"].values():
            for name, mesh in lod.items():
                vertices = mesh["vertices"]
                for face in mesh["triangles"]:
                    a, b, c = [vertices[i] for i in face]
                    n = cross(sub(b, a), sub(c, a)); self.assertGreater(length(n), 1e-10)
                    center = tuple((a[i] + b[i] + c[i]) / 3 for i in range(3))
                    origin = (0., 0., .5) if name == "capsule" else (.0525, 0., .0375) if name == "foot" else (0., 0., 0.)
                    self.assertGreater(dot(n, sub(center, origin)), 0)


if __name__ == "__main__": unittest.main()
