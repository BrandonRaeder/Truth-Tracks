import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from aircraft_paint import eligible_materials

class AircraftPaintEligibility(unittest.TestCase):
    def setUp(self):
        self.spec = dict(base_color=[.7,.73,.75], metallic=.08, roughness=.4, opacity=1., alpha_mode='opaque',two_sided=True)
        self.name = 'TT_Review_be5859a59efc'

    def test_protect_glass_images_and_emission(self):
        texture = dict(file='texture.png',sha256='a'*64)
        for changed in (dict(alpha_mode='blend',opacity=.3),dict(base_color_texture=texture),dict(normal_texture=texture,normal_convention='opengl'),dict(roughness_texture=texture),dict(metallic_texture=texture),dict(emissive_color=[.1,0,0])):
            spec = dict(self.spec,**changed)
            self.assertFalse(eligible_materials(dict(materials={self.name:spec})), changed)

    def test_do_not_infer_paint_from_white_or_a_material_name(self):
        self.assertFalse(eligible_materials(dict(materials={'White':self.spec})))
        for color in ([1.,1.,1.],[.8,.8,.8],[.065,.105,.13],[.045,.045,.045]):
            self.assertFalse(eligible_materials(dict(materials={self.name:dict(self.spec,base_color=color)})))

    def test_reviewed_original_paint_and_neutral_are_both_eligible(self):
        recipe = dict(materials={self.name:self.spec})
        self.assertEqual(eligible_materials(recipe),recipe['materials'])
        painted = dict(self.spec,base_color=[.5,.035,.025])
        recipe = dict(materials={self.name:painted},appearance_variants=dict(source_neutral=dict(materials={self.name:self.spec})))
        snapshot = copy.deepcopy(recipe)
        result = eligible_materials(recipe)
        self.assertEqual(result,{self.name:painted})
        result[self.name]['base_color'][0]=0
        self.assertEqual(recipe,snapshot)
