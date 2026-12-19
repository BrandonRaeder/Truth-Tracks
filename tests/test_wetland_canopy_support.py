import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from generate_vegetation import wetland_canopy_support

class WetlandCanopySupportTests(unittest.TestCase):
    def fixture(self,split=''):
        return {'definition':{'SYSTEM':'P','CLASS':'FO','SUBCLASS':'2','SPLIT_CLASS':split}}
    def test_agreeing_forested_wetland_and_tall_canopy_allow_wooded_stratum(self):
        for split in ('','EM'):
            self.assertTrue(wetland_canopy_support(90,5,self.fixture(split),'humid_tropical'))
    def test_height_alone_cannot_override_water_crops_grass_shrubs_or_cold_climate(self):
        for code in (10,20,30,40,80,95):self.assertFalse(wetland_canopy_support(code,12,self.fixture(),'humid_tropical'))
        self.assertFalse(wetland_canopy_support(90,12,self.fixture(),'boreal'))
    def test_missing_short_conflicting_or_ambiguous_evidence_is_rejected(self):
        for height in (None,float('nan'),4.999,0):self.assertFalse(wetland_canopy_support(90,height,self.fixture(),'humid_tropical'))
        for wet in (None,{'definition':None},self.fixture('FO')):self.assertFalse(wetland_canopy_support(90,12,wet,'humid_tropical'))

if __name__=='__main__':unittest.main()
