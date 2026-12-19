"""Original focused explicit-support and target-selection camera checks."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_people_camera import prepare
from check_human_clip import JOINTS


class PeopleCameraTests(unittest.TestCase):
    def fixture(self):
        scene=dict(terrain=dict(width=2,height=2,west_m=-150.,east_m=150.,south_m=-150.,north_m=150.,heights_m=[0.]*4))
        points=[[0.,0.,1.0] for _ in JOINTS]
        for name,z in [('head',1.75),('ankle_left',.08),('ankle_right',.08)]:points[JOINTS.index(name)][2]=z
        # The second active person is deliberately too far away for the close camera.
        clip=dict(actors=[dict(id='near'),dict(id='far')],duration_s=12.,joint_names=JOINTS,support=dict(terrain_mode='runtime'),
            frames=[dict(actors=[dict(joints=points),dict(joints=[[p[0]+100.,*p[1:]] for p in points])]) for _ in range(2)])
        return scene,clip

    def test_explicit_runtime_and_subset_do_not_claim_whole_population(self):
        scene,clip=self.fixture();camera,proof=prepare(scene,clip,['near'],'runtime')
        self.assertEqual(proof['terrain_mode'],'runtime')
        self.assertEqual(proof['target_actor_ids'],['near'])
        self.assertEqual(proof['active_actor_ids'],['near','far'])
        self.assertFalse(proof['other_actor_visibility_guaranteed'])
        self.assertGreaterEqual(proof['selected']['minimum_rendered_terrain_los_clearance_m'],.025)
        self.assertAlmostEqual(camera['start']['position_enu_m'][2],2.3)

    def test_mismatched_support_and_unknown_actor_fail_closed(self):
        scene,clip=self.fixture()
        with self.assertRaisesRegex(ValueError,'terrain mode mismatch'):prepare(scene,clip,['near'],'native')
        with self.assertRaisesRegex(ValueError,'actual clip actors'):prepare(scene,clip,['absent'],'runtime')


if __name__=='__main__':unittest.main()
