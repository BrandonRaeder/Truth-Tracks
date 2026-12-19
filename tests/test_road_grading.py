import copy
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from grade_roads import prepare,render_terrain,road_field,GradedRoadHeight
from road_elevation import RoadElevation
from audit_graded_clearance import audit as clearance

def fixture():
    x,y=np.meshgrid(np.arange(-30,31),np.arange(30,-31,-1))
    z=.04*x+.12*y+.25*np.sin(x*1.2)*np.sin(y*.5)
    return {'name':'synthetic_grade','terrain':{'width':61,'height':61,'west_m':-30,'east_m':30,'north_m':30,'south_m':-30,'heights_m':z.ravel().tolist()},
            'roads':[{'id':'test','points':[[-25,0,0],[25,0,0]],'width_m':8,'tags':{'highway':'residential'}}]}

class RoadGradingTests(unittest.TestCase):
    def test_fine_dem_bank_is_preserved_outside_road_support(self):
        # A surveyed abrupt bank begins just beyond an otherwise flat road.
        # The old fixed 3m feather displaced it well beyond numerical support.
        x,y=np.meshgrid(np.arange(-10,10.25,.25),np.arange(10,-10.25,-.25))
        z=12*np.clip((y-4.3)/.5,0,1)
        scene={'name':'bank','terrain':{'width':81,'height':81,'west_m':-10,'east_m':10,'north_m':10,'south_m':-10,'heights_m':z.ravel().tolist()},
               'roads':[{'id':'bank_road','points':[[-9,0,0],[9,0,0]],'width_m':8,'tags':{'highway':'primary','sidewalk':'no'}}]}
        source=copy.deepcopy(scene['terrain']);prepare(scene)
        rendered=np.asarray(render_terrain(scene)['heights_m']).reshape(z.shape)
        self.assertEqual(scene['terrain'],source)
        # Beyond two diagonals (0.707m) from the road, restore the exact source.
        np.testing.assert_array_equal(rendered[y>=5],z[y>=5])
        self.assertAlmostEqual(scene['terrain_grading']['feather_m'],np.hypot(.25,.25))
        self.assertTrue(all(a['passed'] for a in scene['terrain_grading']['clearance_audits']))

    def test_spatial_pruning_preserves_full_grid_clearance_and_cuts(self):
        scene=fixture();prepare(scene)
        for native in (False,True):
            optimized=clearance(scene,native=native,compute_cuts=True)
            with patch('audit_graded_clearance.candidate_cells',side_effect=lambda tri,t,w,h:np.arange((w-1)*(h-1))):
                reference=clearance(scene,native=native,compute_cuts=True)
            self.assertEqual(optimized,reference)

    def test_candidate_bins_include_exact_grid_edge_contacts(self):
        from audit_graded_clearance import candidate_cells
        terrain={'west_m':0,'east_m':10,'north_m':10,'south_m':0}
        # A triangle exactly on the middle cell boundaries must retain both
        # touching rows/columns, even when the overlap degenerates to a line.
        triangle=np.array([[[5,5,0],[6,5,0],[5,6,0]]],float)
        candidates=set(candidate_cells(triangle,terrain,11,11).tolist())
        self.assertTrue({34,35,44,45,54,55}.issubset(candidates))

    def test_crown_replaces_dem_crossfall_without_losing_grade(self):
        scene=fixture();height=RoadElevation(road_field(scene)).height
        p=np.array([[0,0],[0,3],[0,-3],[-10,0],[10,0]])
        z=height(p)
        self.assertLess(abs(z[1]-z[2]),.001)
        self.assertTrue(.015<(z[0]-z[1])/3<.025)
        self.assertAlmostEqual((z[4]-z[3])/20,.04,delta=.001)

    def test_source_preserved_and_cut_fill_is_local_and_repeatable(self):
        scene=fixture();source=copy.deepcopy(scene['terrain']);audit=prepare(scene)
        self.assertEqual(scene['terrain'],source)
        render=render_terrain(scene);self.assertNotEqual(render['heights_m'],source['heights_m'])
        self.assertEqual(render['heights_m'][0],source['heights_m'][0])
        self.assertEqual(render['heights_m'][-1],source['heights_m'][-1])
        self.assertTrue(scene['road_surfaces']['asphalt']['baked_terrain_height'])
        self.assertLess(scene['road_surfaces']['curbs']['audit']['max_face_height_m'],.3)
        self.assertEqual(prepare(scene)['sha256'],audit['sha256'])

    def test_layered_roads_are_not_used_as_ground_grade_constraints(self):
        scene=fixture();bridge=copy.deepcopy(scene['roads'][0]);bridge['id']='bridge';bridge['points']=[[0,-25,5],[0,25,5]];bridge['tags']['bridge']='yes';scene['roads'].append(bridge)
        self.assertEqual(road_field(scene)['unsupported_layered_roads'],['bridge'])
        original=copy.deepcopy(scene['terrain']);prepare(scene)
        sample=np.array([[0,2],[0,-2]])
        from refine_terrain_surface import terrain_heights
        np.testing.assert_allclose(GradedRoadHeight(scene).height(sample),terrain_heights(original,sample),atol=1e-12)
        self.assertEqual(scene['terrain'],original)
        self.assertLess(abs(render_terrain(scene)['heights_m'][30*61+30]-original['heights_m'][30*61+30]),.1)

    def test_invalid_sparse_edits_fail(self):
        for overrides in ([[-1,0]],[[0,1],[0,2]],[[.5,0]],[[0,float('nan')]]):
            scene=fixture();scene['terrain_grading']={'vertex_overrides':overrides}
            with self.assertRaises(ValueError):render_terrain(scene)

    def test_no_roads_does_not_block_location_preparation(self):
        scene=fixture();scene['roads']=[];source=copy.deepcopy(scene['terrain'])
        self.assertEqual(prepare(scene)['status'],'no_at_grade_roads')
        self.assertEqual(scene['terrain'],source)
        self.assertNotIn('terrain_grading',scene)

    def test_triangle_clearance_detects_an_interior_terrain_peak(self):
        scene={'name':'peak','terrain':{'width':3,'height':3,'west_m':-1,'east_m':1,'south_m':-1,'north_m':1,'heights_m':[0,0,0,0,.08,0,0,0,0]},
               'road_surfaces':{'asphalt':{'vertices':[[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],'triangles':[0,1,2,0,2,3],'baked_terrain_height':True}}}
        self.assertFalse(clearance(scene)['passed'])
        self.assertAlmostEqual(clearance(scene)['minimum_asphalt_clearance_m'],-.04)
        scene['terrain_grading']={'vertex_overrides':[[4,0]]}
        self.assertTrue(clearance(scene)['passed'])
        self.assertTrue(clearance(scene,native=True)['passed'])
        self.assertEqual(scene['terrain']['heights_m'][4],.08)

    def test_local_clearance_cuts_satisfy_both_render_meshes(self):
        scene=fixture();prepare(scene)
        self.assertGreaterEqual(clearance(scene)['minimum_asphalt_clearance_m'],.014)
        self.assertGreaterEqual(clearance(scene,native=True)['minimum_asphalt_clearance_m'],.014)

    def test_native_landscape_uses_its_own_triangle_diagonal(self):
        heights=[0.]*(64*64)
        heights[31*64+31]=heights[32*64+32]=.08
        scene={'name':'native_diagonal','terrain':{'width':64,'height':64,'west_m':0,'east_m':63,'north_m':63,'south_m':0,'heights_m':heights},
               'road_surfaces':{'asphalt':{'vertices':[[31.25,31.25,0],[31.75,31.25,0],[31.75,31.75,0],[31.25,31.75,0]],'triangles':[0,1,2,0,2,3],'baked_terrain_height':True}}}
        self.assertTrue(clearance(scene)['passed'])
        self.assertFalse(clearance(scene,native=True)['passed'])
        self.assertLess(clearance(scene,native=True)['minimum_asphalt_clearance_m'],-.03)
