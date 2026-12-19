import copy
import sys
from pathlib import Path
import unittest
from shapely.geometry import box
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_building_details import detail as roof_detail
from generate_facades import detail,colour,enrich

class FacadeTests(unittest.TestCase):
    def building(self,tags=None):
        return roof_detail({'id':'house_test','footprint':[[0,0,0],[12,0,0],[12,9,0],[0,9,0]],'roof_triangles':[0,1,2,0,2,3],'height_m':6.2,'height_source':'inferred','tags':tags or {'building':'house'}})
    def test_openings_fit_and_do_not_overlap(self):
        for kind in ('house','commercial','garage','industrial','parking','roof'):
            b=self.building({'building':kind});f=detail(b,None)
            for edge in f['edges']:
                shapes=[]
                for o in edge['openings']:
                    shape=box(o['x0'],o['z0'],o['x1'],o['z1']);self.assertGreater(shape.area,0)
                    self.assertTrue(box(0,0,edge['length_m'],min(edge['top_a_m'],edge['top_b_m'])).covers(shape))
                    self.assertTrue(all(shape.intersection(other).area<1e-10 for other in shapes));shapes.append(shape)
            if kind=='roof':self.assertEqual(sum(len(e['openings']) for e in f['edges']),0)
    def test_mapped_materials_are_not_randomized(self):
        for raw,expected in [('glass','glass'),('brick','brick'),('wood','timber'),('steel','metal')]:
            b=self.building({'building':'roof','building:material':raw,'building:colour':'#808080'});f=detail(b,None)
            self.assertEqual(f['material'],expected);self.assertEqual(f['material_source'],'osm_building_material');self.assertEqual(f['tint'],colour('#808080'))
    def test_deterministic_and_preserves_geometry(self):
        b=self.building();before=copy.deepcopy(b);f=detail(b,None)
        self.assertEqual(f,detail(b,None));self.assertEqual(b,before)
        scene={'buildings':[b],'roads':[]};enrich(scene)
        for key in before:self.assertEqual(before[key],b[key])
    def test_inconsistent_levels_do_not_change_total_height(self):
        b=self.building({'building':'house','height':'6.2','building:levels':'100'});before=b['height_m'];f=detail(b,None)
        self.assertEqual(b['height_m'],before);self.assertLess(f['floors'],100);self.assertGreater(f['floor_height_m'],2.2)
    def test_unsupported_material_is_explicit(self):
        f=detail(self.building({'building':'house','building:material':'unobtanium'}),None)
        self.assertEqual(f['requested_material'],'unobtanium');self.assertEqual(f['material_source'],'unsupported_tag_fallback')

if __name__=='__main__':unittest.main()
