"""Original focused seeded-size and variable-footprint camera regressions."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_human_population_clip import appearance,camera_suggestion


class HumanPopulationTests(unittest.TestCase):
    def test_adult_size_stride_and_palette_repeat_by_identity(self):
        a={str(i):appearance(str(i),42+i) for i in range(8)}
        b={str(i):appearance(str(i),42+i) for i in reversed(range(8))}
        self.assertEqual(a,b)
        self.assertGreater(len({x['stature_m'] for x in a.values()}),1)
        for x in a.values():
            self.assertTrue(1.55<=x['stature_m']<=1.9)
            self.assertAlmostEqual(x['uniform_mesh_scale'],x['stature_m']/1.75)
            self.assertTrue(.7<=x['stride_m']/x['uniform_mesh_scale']<=1.45)
            for color in x['palette'].values():self.assertTrue(all(0<=c<=1 for c in color))

    def test_camera_accepts_mapped_building_footprints_of_different_sizes(self):
        clip=dict(joint_names=['pelvis','head'],frames=[dict(actors=[dict(joints=[[x,y,1.],[x,y,1.7]]) for y in (0.,4.)]) for x in (0.,8.)])
        scene=dict(buildings=[dict(footprint=[[60,60],[61,60],[61,61],[60,61]]),
            dict(footprint=[[70,70],[72,70],[73,71],[71,72],[70,71]])])
        selected=camera_suggestion(scene,clip)['selected']
        self.assertTrue(selected['all_sampled_landmarks_in_front'])
        self.assertLess(selected['landmark_max_abs_ndc'],1.)
        self.assertEqual(selected['building_footprint_ray_hits'],0)


if __name__=='__main__':unittest.main()
