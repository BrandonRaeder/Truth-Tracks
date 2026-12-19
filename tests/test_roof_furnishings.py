import copy
import sys
import unittest
from pathlib import Path
from shapely.geometry import Polygon
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_roof_furnishings import detail,footprint,enrich
from generate_facades import colour


class RoofFurnishingsTests(unittest.TestCase):
    def building(self,ring=None):
        ring=ring or [[0,0],[50,0],[50,40],[0,40]]
        return {'id':'roof-test','height_m':12,'footprint':[[*p,0] for p in ring],'tags':{},
                'roof_detail':{'shape':'flat','vertices':[[*p,12] for p in ring]},'facade_detail':{'roof_material':'membrane','use':'commercial'}}

    def test_concave_and_narrow_containment_and_equipment_clearance(self):
        for ring in [None,[[0,0],[20,0],[20,4],[4,4],[4,30],[0,30]],[[0,0],[20,0],[20,.25],[0,.25]],[[0,0],[70,0],[1,10]]]:
            b=self.building(ring);p=Polygon([v[:2] for v in b['footprint']]);r=detail(b)
            equipment=[]
            for m in r['modules']:
                shape=footprint(m);self.assertTrue(p.buffer(1e-7).covers(shape))
                self.assertGreaterEqual(m['position_m'][2],12)
                if m['kind']=='RoofHVAC':
                    self.assertAlmostEqual(m['scale'][0]/m['scale'][1],.6)
                    self.assertTrue(p.buffer(-1.5).covers(shape))
                    for other in equipment:self.assertGreaterEqual(shape.distance(other),1)
                    equipment.append(shape)
            self.assertLessEqual(len(equipment),18)
        self.assertTrue(any(m['kind']=='RoofHVAC' for m in detail(self.building())['modules']))

    def test_mapped_colours_override_seeded_inference(self):
        b=self.building();b['tags']['roof:colour']='#b8af98';r=detail(b)
        self.assertEqual(r['albedo_linear'],colour('#b8af98'));self.assertEqual(r['color_source'],'osm_roof_colour')
        b['tags']['roof:colour']='unrecognized';self.assertEqual(detail(b)['color_source'],'inferred_generic_material_palette')

    def test_exclusions_do_not_invent_flat_roof_equipment(self):
        for key,value in [('shape','gabled'),('tag','pyramidal'),('use','canopy'),('use','parking'),('use','garage'),('material','grass'),('material','glass')]:
            b=self.building()
            if key=='shape':b['roof_detail']['shape']=value
            elif key=='tag':b['tags']['roof:shape']=value
            elif key=='use':b['facade_detail']['use']=value
            else:b['facade_detail']['roof_material']=value
            self.assertEqual(detail(b)['modules'],[])

    def test_deterministic_idempotent_and_existing_data_unchanged(self):
        scene={'buildings':[self.building()],'roads':[{'sentinel':123}]};before=copy.deepcopy(scene)
        enrich(scene);first=copy.deepcopy(scene);enrich(scene);self.assertEqual(scene,first)
        self.assertEqual(scene['roads'],before['roads']);scene['buildings'][0].pop('roof_furnishings');self.assertEqual(scene,before)


if __name__=='__main__':unittest.main()
