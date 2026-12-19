import copy
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_understory import sample,profile,candidate,prepare,root_footprints,form_weights,choose_form,stem_embed
from prepare_location import preparation_steps


class UnderstoryTests(unittest.TestCase):
    def test_compiled_stems_fit_slopes_with_bounded_burial(self):
        roots=np.array([0.,.01,.02]);ground=np.array([-.04,0.,.04])
        embed=stem_embed(roots,ground,1.)
        self.assertAlmostEqual(embed,.043)
        self.assertLessEqual((roots-ground-embed).max(),-.0029)
        self.assertIsNone(stem_embed(roots,[-.3,0,.3],1.))
        self.assertIsNone(stem_embed(roots,[math.nan,0,0],1.))
        self.assertIsNone(stem_embed(roots,[-.04,0,.04],.1))

    def test_structural_mix_excludes_ferns_in_arid_polar_and_scrub(self):
        for code in range(31):
            for woodland in (True,False):
                weights=form_weights(code,woodland)
                self.assertAlmostEqual(sum(weights),1.)
                self.assertTrue(all(0<=x<=1 for x in weights))
                if not woodland or code in (4,5,6,7,29,30):self.assertEqual(weights[2],0)
        self.assertGreater(form_weights(1,True)[2],form_weights(27,True)[2])
        self.assertEqual(choose_form(15,True,0),'small_woody')
        self.assertEqual(choose_form(15,True,.3),'woody')
        self.assertEqual(choose_form(15,True,.9),'fern')

    def test_classifier_never_clamps_unknown_surroundings_to_land(self):
        extent=dict(west_m=0,east_m=2,south_m=0,north_m=2)
        raster=np.array([[10,20],[70,80]],dtype=np.uint8)
        xy=np.array([[.5,1.5],[1.5,1.5],[.5,.5],[1.5,.5],[-.1,1],[2.1,1],[1,2.1],[1,-.1]])
        np.testing.assert_array_equal(sample(raster,extent,xy),[10,20,70,80,0,0,0,0])
        rgba=np.repeat(raster[:,:,None],4,axis=2)
        self.assertTrue((sample(rgba,extent,xy)[4:]==0).all())

    def test_geographic_candidates_independent_of_traversal(self):
        cells=[(9,12),(-20,4),(8,-30)]
        def collect(order):
            return {point:(lambda c:(c[0],[c[1].random() for _ in range(5)]))(candidate(*point,32613)) for point in order}
        self.assertEqual(collect(cells),collect(reversed(cells)))
        self.assertNotEqual(candidate(9,12,32613)[0],candidate(9,12,32614)[0])
        self.assertNotEqual(candidate(9,12,32613)[0],candidate(9,12,32613,720)[0])

    def test_visual_density_prior_records_climate_distinctions(self):
        self.assertLess(profile(4,True)[0],profile(14,True)[0])
        self.assertLess(profile(27,True)[0],profile(1,True)[0])
        for code in range(31):
            for woodland in (True,False):
                p,label=profile(code,woodland);self.assertGreater(p,0);self.assertLessEqual(p,1);self.assertIn('proxy',label)

    def test_absent_evidence_retains_scene_without_sampling(self):
        scene={'surroundings':{'features':{}},'vegetation':{'instances':[{'id':'tree'}]}}
        before=copy.deepcopy(scene)
        with patch('prepare_understory.SurfaceSampler') as sampler:
            result=prepare(scene);sampler.assert_not_called()
        self.assertEqual(result,before);self.assertEqual(scene,before)

    def test_invalid_candidate_spacing_fails_before_io(self):
        for spacing in (0,1,9,math.nan,math.inf):
            with self.assertRaises(ValueError):prepare({},spacing)

    def test_base_footprint_excludes_wide_leaves(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'mesh.uv'
            points=np.array([[.1,.2,0],[.2,.1,.1],[10,0,20],[-10,0,10]],dtype='<f4')
            points.tofile(str(path)+'.positions.f32')
            result=root_footprints([{'uv_audit':str(path),'height_m':.2}])[0]
            self.assertLess(result['radius_m'],.005)
            self.assertEqual(result['root_vertices'],2)
            with self.assertRaisesRegex(ValueError,'bounds mismatch'):
                root_footprints([{'uv_audit':str(path),'height_m':1}])

    def test_instance_limit_cannot_exceed_runtime_budget(self):
        for limit in (0,-1,50001,1.5):
            with self.assertRaises(ValueError):prepare({},limit=limit)

    def test_gps_understory_follows_ground_evidence(self):
        args=SimpleNamespace(name='test',latitude=39.7,longitude=-105.,radius=300,cache_gib=2,
            context_radius_km=10,feature_radius_km=2,quality='native',tree_spacing=12,
            utc='2026-06-20T18:00:00Z',image_size=1024)
        names=[command[0] for _,command in preparation_steps(args,Path('staging.json'),Path('catalog.json'))]
        self.assertLess(names.index('prepare_context_ground.py'),names.index('prepare_understory.py'))
        self.assertLess(names.index('generate_shore_outcrops.py'),names.index('prepare_deadwood.py'))
        self.assertLess(names.index('prepare_deadwood.py'),names.index('prepare_understory.py'))
        self.assertLess(names.index('prepare_understory.py'),names.index('prepare_forest_grass.py'))
        command=next(command for _,command in preparation_steps(args,Path('staging.json'),Path('catalog.json')) if command[0]=='prepare_understory.py')
        self.assertIn('--dense',command)


if __name__=='__main__':unittest.main()
