import math,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from render_biome_stills import overview_camera

class OverviewCameraTests(unittest.TestCase):
    def test_flat_scene_retains_existing_view(self):
        self.assertEqual(overview_camera(lambda x,y:17.,600),([-480.,-480.,377.],[0,0,17.]))

    def test_intervening_ridge_is_avoided_without_changing_the_scene(self):
        def terrain(x,y):return 500. if math.hypot(x+240,y+240)<70 else 0.
        eye,aim=overview_camera(terrain,600)
        self.assertNotEqual(eye[:2],[-480.,-480.])
        for i in range(1,200):
            t=i/200
            self.assertGreater(eye[2]*(1-t)+aim[2]*t,terrain(eye[0]*(1-t),eye[1]*(1-t)))
        self.assertEqual(aim[:2],[0,0]);self.assertLess(eye[2],400)

if __name__=='__main__':unittest.main()
