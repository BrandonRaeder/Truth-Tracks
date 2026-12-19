from pathlib import Path
from types import SimpleNamespace
import copy
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_location import preparation_steps
from lake_bed_signature import geometry_digest,override_digest
from prepare_lake_bed import prepare


class LakePipelineTests(unittest.TestCase):
    def steps(self,**kwargs):
        args=SimpleNamespace(name='test',latitude=46.5,longitude=8.3,radius=150,cache_gib=2,
            context_radius_km=0,feature_radius_km=0,quality='native',tree_spacing=12,utc='2026-06-20T12:00:00Z',image_size=1024,
            generated_lakebeds=False,wet_banks=False)
        for k,v in kwargs.items():setattr(args,k,v)
        return [command for _,command in preparation_steps(args,Path('staging.json'),Path('catalog.json'))]

    def test_generated_bed_precedes_anchors_wetness_follows_ground(self):
        steps=self.steps(generated_lakebeds=True,wet_banks=True);names=[s[0] for s in steps]
        for dependent in ('generate_vegetation.py','prepare_surface_mask.py','generate_rocks.py','generate_outcrops.py','generate_shore_outcrops.py'):
            self.assertLess(names.index('prepare_lake_bed.py'),names.index(dependent))
        self.assertGreater(names.index('prepare_lake_bed.py'),names.index('prepare_coastal_surface.py'))
        self.assertIn('--diverse',steps[names.index('generate_outcrops.py')])
        self.assertGreater(names.index('prepare_lake_wetness.py'),names.index('prepare_surface_mask.py'))
        self.assertIn('--enable-material',steps[names.index('prepare_lake_wetness.py')])
        self.assertLess(names.index('prepare_eden_stage.py'),names.index('prepare_wetland_water.py'))
        self.assertLess(names.index('prepare_wetland_water.py'),names.index('prepare_stage_wetness.py'))
        self.assertNotIn('prepare_lake_visibility.py',names)

    def test_source_mode_uses_contained_cutouts_without_basin(self):
        names=[s[0] for s in self.steps()]
        self.assertIn('prepare_lake_visibility.py',names);self.assertNotIn('prepare_lake_bed.py',names);self.assertNotIn('prepare_lake_wetness.py',names)
        self.assertNotIn('prepare_stage_wetness.py',names)

    def test_no_water_does_not_create_an_empty_basin(self):
        s={'inland_water':{'bodies':[]},'inland_bathymetry':{'stale':True}}
        prepare(s);self.assertNotIn('inland_bathymetry',s)

    def test_protected_geometry_signature_ignores_unrelated_appearance(self):
        s={'buildings':[{'footprint':[[0,0,0],[1,0,0],[1,1,0]],'roof_colour':'red'}],
           'roads':[{'points':[[0,0,0],[1,0,0]],'width_m':4,'maxspeed':30}]}
        before=geometry_digest(s);s['buildings'][0]['roof_colour']='blue';s['roads'][0]['maxspeed']=50
        self.assertEqual(before,geometry_digest(s))
        s['roads'][0]['width_m']+=.01;self.assertNotEqual(before,geometry_digest(s))
        a=[[0,1.0],[3,2.0]];b=copy.deepcopy(a);b[1][1]+=.001;self.assertNotEqual(override_digest(a),override_digest(b))


if __name__=='__main__':unittest.main()
