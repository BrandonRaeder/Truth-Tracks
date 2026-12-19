import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from asset_materials import validate,texture_fields

class ScalarTextureContractTests(unittest.TestCase):
    def spec(self):return dict(base_color=[.3,.4,.5],metallic=0.,roughness=.4,opacity=1.,alpha_mode='opaque')
    def test_packed_scalar_maps_keep_explicit_distinct_channels(self):
        spec=self.spec();record=dict(file='packed.png',sha256='a'*64)
        spec.update(roughness_texture=record,roughness_channel='g',metallic_texture=record,metallic_channel='b')
        self.assertEqual(validate(spec)['roughness_channel'],'g');self.assertEqual(texture_fields(spec),['roughness_texture','metallic_texture'])
    def test_scalar_data_rejects_gamma_and_invalid_channels(self):
        for key,value in [('roughness_encoding','srgb'),('roughness_channel','RGB'),('roughness_channel',1)]:
            spec=self.spec();spec['roughness_texture']=dict(file='rough.png',sha256='b'*64);spec[key]=value
            with self.assertRaises(ValueError):validate(spec)
    def test_scalar_parameters_cannot_silently_fall_back_without_maps(self):
        for key in ['roughness_encoding','metallic_channel']:
            spec=self.spec();spec[key]='linear' if key.endswith('encoding') else 'r'
            with self.assertRaises(ValueError):validate(spec)

if __name__=='__main__':unittest.main()
