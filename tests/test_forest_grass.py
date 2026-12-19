import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_forest_grass import contained_triangles,coverage,patch_field,prepare,support_grid


class ForestGrassTests(unittest.TestCase):
    def test_whole_triangle_containment_and_plane_error(self):
        source=np.array([[[0,0,0],[4,0,2],[0,4,4]]],dtype=float)
        query=np.array([[[.5,.5,.75],[1,.5,1.],[.5,1,1.25]]])
        valid,error=contained_triangles(source,query);self.assertTrue(valid[0]);self.assertLess(error[0],1e-12)
        changed=query.copy();changed[0,1,2]+=.003
        self.assertFalse(contained_triangles(source,changed)[0][0])
        outside=query.copy();outside[0,0]=[3,3,4.5]
        self.assertFalse(contained_triangles(source,outside)[0][0])

    def test_core_only_adds_to_woodland_soil_without_existing_grass(self):
        base=np.array([[[0,255,0,0],[255,0,0,0],[0,0,255,0],[0,255,0,0]]],dtype='uint8')
        natural=np.zeros_like(base);forest=np.zeros_like(base);forest[0,:,0]=255;forest[0,3,0]=0
        xy=np.array([[[0,0],[1,0],[2,0],[3,0]]])
        result=coverage(base,natural,forest,xy,True)
        self.assertGreater(result[0,0],0);np.testing.assert_array_equal(result[0,1:],0)
        self.assertEqual(coverage(base,natural,forest,xy,False)[0,1],255)

    def test_rock_and_snow_take_priority_over_forest_inference(self):
        base=np.zeros((1,2,4),dtype='uint8');base[:,:,1]=255;forest=base.copy();forest[:,:,0]=255
        natural=np.zeros_like(base);natural[0,0,0]=255;natural[0,1,1]=255
        xy=np.zeros((1,2,2));self.assertFalse(coverage(base,natural,forest,xy,False).any())

    def test_patch_field_is_bounded_and_independent_of_array_order(self):
        xy=np.array([[0,0],[100,-400],[-300,20]],dtype=float);v=patch_field(xy)
        self.assertTrue(((v>=0)&(v<=1)).all());np.testing.assert_array_equal(v,patch_field(xy[::-1])[::-1])

    def test_missing_context_evidence_preserves_scene(self):
        scene={'name':'no-context','terrain':{'heights_m':[1,2]}};before=copy.deepcopy(scene)
        with patch('prepare_forest_grass.SurfaceSampler') as sampler:
            self.assertEqual(prepare(scene),before);sampler.assert_not_called()
        self.assertEqual(scene,before)

    def test_support_grid_rejects_unbounded_allocations(self):
        for radius in (0,-1,1025,2.5,float('nan')):
            with self.assertRaises(ValueError):support_grid(None,radius)


if __name__=='__main__':unittest.main()
