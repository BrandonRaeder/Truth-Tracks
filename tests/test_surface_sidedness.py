import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from asset_materials import validate

class SurfaceSidednessTests(unittest.TestCase):
    def spec(self):return dict(base_color=[.3,.4,.5],metallic=0.,roughness=.4,opacity=1.,alpha_mode='opaque')
    def test_explicit_boolean_sidedness(self):
        for value in [True,False]:
            spec=self.spec();spec['two_sided']=value;self.assertIs(validate(spec)['two_sided'],value)
    def test_invalid_sidedness_rejected(self):
        for value in [1,0,'true',None]:
            spec=self.spec();spec['two_sided']=value
            with self.assertRaises(ValueError):validate(spec)
    def test_sidedness_does_not_change_opacity_contract(self):
        spec=self.spec();spec.update(two_sided=True,opacity=.5)
        with self.assertRaises(ValueError):validate(spec)

if __name__=='__main__':unittest.main()
