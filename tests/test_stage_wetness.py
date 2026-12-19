import copy,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_stage_wetness import generate
from prepare_lake_wetness import encode,decode
from eden_stage import DATUM
from test_lake_wetness import fixture,centres

class StageWetnessTests(unittest.TestCase):
    def fixture(self):
        s,m=fixture();s['origin']={'latitude':26.,'longitude':-81.,'altitude_m':0.,'vertical_datum':DATUM}
        s['terrain']['vertical_datum']=DATUM;s['wetland_hydrology']={'sha256':'stage','surface_day':'2026-07-20','vertical_datum':DATUM}
        return s,m

    def test_variable_head_and_mapped_lake_ownership_remain_distinct(self):
        s,m=self.fixture();before=copy.deepcopy(s)
        class Stage:
            def sample(self,p):return 7.2+.001*p[:,0]
        field,meta=generate(s,m,sampler=Stage());x,y=centres(s,field)
        stage=field[:,:,3]==2;lake=field[:,:,3]==1
        self.assertTrue(stage.any());self.assertTrue(lake.any())
        np.testing.assert_allclose(field[:,:,0][stage],(7.2+.001*x)[stage],atol=1e-6)
        np.testing.assert_array_equal(field[:,:,0][lake],7.)
        self.assertEqual(meta['stage_body_index_plus_one'],2);self.assertEqual(s,before)
        self.assertTrue(encode(field,2).startswith(b'TTWET002'));np.testing.assert_array_equal(decode(encode(field,2)),field)

    def test_source_gaps_snow_roads_and_unknown_natural_ground_excluded(self):
        s,m=self.fixture();s['inland_water']['bodies']=[]
        s['roads']=[{'points':[[-100,30,7],[100,30,7]],'width_m':4}]
        class Stage:
            def sample(self,p):return np.where(p[:,0]<0,np.nan,7.1)
        field,_=generate(s,m,sampler=Stage());x,y=centres(s,field);valid=field[:,:,3]>0
        self.assertTrue(valid.any());self.assertFalse(np.any(valid & (x<0)));self.assertFalse(np.any(valid & (abs(y-30)<4.7)))
        self.assertEqual(generate(s,np.zeros_like(m),sampler=Stage())[1]['supported_texels'],0)
        self.assertEqual(generate(s,m,np.full_like(m,255),sampler=Stage())[1]['supported_texels'],0)

    def test_absent_inundation_does_not_create_a_wet_bank_at_field_edge(self):
        s,m=self.fixture();s['inland_water']['bodies']=[]
        class Stage:
            def sample(self,p):return np.full(len(p),6.9)
        self.assertEqual(generate(s,m,sampler=Stage())[1]['supported_texels'],0)
        s['terrain']['vertical_datum']='EGM2008'
        with self.assertRaisesRegex(ValueError,'Compatible'):generate(s,m,sampler=Stage())

if __name__=='__main__':unittest.main()
