import ast,copy,sys,unittest,tempfile,zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from asset_geometry import normalization
from asset_packs import evaluate,classify,credits
from ingest_blendswap_downloads import stage,notices,decode_notice
from asset_materials import validate as validate_material

class AssetPipelineTests(unittest.TestCase):
    def record(self,license_id):
        return dict(id='Example',title='Example',rights=dict(license_id=license_id,source_url='https://example.com/model',license_url='https://creativecommons.org',author='Creator',evidence=[{'file':'receipt'}],third_party_rights_pending=False))
    def test_personal_nc_default_does_not_change_commercial_or_cc0_profiles(self):
        self.assertTrue(evaluate(self.record('CC-BY-NC-3.0'),'personal_noncommercial')['allowed'])
        self.assertFalse(evaluate(self.record('CC-BY-NC-3.0'),'commercial_ccby')['allowed'])
        self.assertTrue(evaluate(self.record('CC-BY-4.0'),'commercial_ccby')['allowed'])
        self.assertFalse(evaluate(self.record('CC-BY-4.0'),'cc0_core')['allowed'])
        self.assertTrue(evaluate(self.record('CC0-1.0'),'cc0_core')['allowed'])
    def test_sharealike_nd_gpl_and_unversioned_labels_never_become_nc_expansions(self):
        for license_id in ['CC-BY-SA-4.0','CC-BY-NC-SA-3.0','CC-BY-ND-4.0','GPL-2.0','CC-BY','CC-BY-NC',None]:
            with self.subTest(license_id=license_id):self.assertFalse(evaluate(self.record(license_id),'personal_noncommercial')['allowed'])
    def test_missing_author_component_evidence_and_conflicts_are_held(self):
        for key,value in [('author',None),('evidence',[]),('third_party_rights_pending',True),('conflicting_terms',True)]:
            r=self.record('CC-BY-3.0');r['rights'][key]=value;self.assertFalse(evaluate(r,'commercial_ccby')['allowed'])
        r=self.record('CC-BY-3.0');self.assertEqual(credits(r,['scaled'])['changes'],['scaled'])
    def test_axis_normalization_preserves_handedness_uniform_scale_and_ground_origin(self):
        p=np.array([[x,y,z] for x in (-1,1) for y in (-4,4) for z in (-2,2)],float)
        m,r=normalization(p,dict(forward_axis='-Y',up_axis='+Z',target_dimensions_m={'length':16,'width':4,'height':8},origin='ground_center'))
        self.assertAlmostEqual(np.linalg.det(m[:3,:3]),8);self.assertEqual(r['dimensions_flu_m'],[16,4,8]);self.assertEqual(r['bounds_flu_m'][0],[-8,-2,0])
        np.testing.assert_allclose(np.linalg.svd(m[:3,:3],compute_uv=False),[2,2,2])
    def test_reference_proportion_conflict_and_bad_axes_hold_instead_of_stretch(self):
        p=np.array([[0,0,0],[2,0,0],[0,1,1]],float)
        spec=dict(forward_axis='+X',up_axis='+Z',target_dimensions_m={'length':10,'width':8})
        with self.assertRaises(ValueError):normalization(p,spec)
        spec['up_axis']='-X'
        with self.assertRaises(ValueError):normalization(p,spec)
        p[0,0]=np.nan
        with self.assertRaises(ValueError):normalization(p,dict(forward_axis='+X',up_axis='+Z'))
    def test_float_overhang_keeps_full_runtime_envelope_and_body_reference_gate(self):
        body=np.array([[x,y,z] for x in (-5,5) for y in (-9,9) for z in (0,3)],float)
        floats=np.array([[-6,-2,-2],[-6,2,-2],[3,2,-1]],float);complete=np.vstack([body,floats])
        spec=dict(forward_axis='-X',up_axis='+Z',scale_anchor='width',target_dimensions_m={'width':18,'length':10},origin='bounds_center')
        with self.assertRaises(ValueError):normalization(complete,spec)
        matrix,proof=normalization(complete,spec,body)
        self.assertEqual(proof['dimensions_flu_m'],[11,18,5]);self.assertEqual(proof['reference_dimensions_flu_m'],[10,18,3])
        np.testing.assert_allclose(np.linalg.svd(matrix[:3,:3],compute_uv=False),[1,1,1])
        bad=dict(spec,target_dimensions_m={'width':18,'length':8})
        with self.assertRaises(ValueError):normalization(complete,bad,body)
    def test_ship_waterline_reference_retains_hull_scale_despite_taller_mast(self):
        hull=np.array([[x,y,z] for x in (-5,5) for y in (-1,1) for z in (-.5,.5)],float)
        ship=np.vstack([hull,[[0,0,20]]])
        spec=dict(forward_axis='-X',up_axis='+Z',target_dimensions_m={'length':100},
                  origin='explicit_source',origin_source=[0,0,-.3])
        matrix,proof=normalization(ship,spec,hull)
        np.testing.assert_allclose((matrix@np.array([0,0,-.3,1]))[:3],[0,0,0])
        self.assertEqual(proof['reference_dimensions_flu_m'],[100,20,10])
        self.assertAlmostEqual(proof['bounds_flu_m'][0][2],-2)
        self.assertAlmostEqual(proof['bounds_flu_m'][1][2],203)
        self.assertEqual(proof['origin'],'explicit_source')
        for origin in (None,[0,0],[0,float('nan'),0]):
            with self.subTest(origin=origin),self.assertRaises(ValueError):
                normalization(ship,dict(spec,origin_source=origin),hull)
    def test_source_intake_preserves_ambiguity_original_bytes_and_file_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'download.zip'
            with zipfile.ZipFile(source,'w') as z:
                z.writestr('BLENDSWAP_LICENSE.txt','Thank you for downloading "Aircraft" by Creator\nCreative Commons Zero\nhttps://blendswap.com/blend/1')
                z.writestr('Read-Me.txt','These files are GPL.');z.writestr('model.blend',b'not executed')
            original=source.read_bytes();first=stage(source,root);second=stage(source,root)
            self.assertEqual(first,second);self.assertEqual(source.read_bytes(),original)
            self.assertEqual(first['rights']['status'],'independent_grant_review_needed');self.assertFalse(first['runtime_admitted'])
    def test_asset_archive_path_escape_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'download.zip'
            with zipfile.ZipFile(source,'w') as z:
                z.writestr('BLENDSWAP_LICENSE.txt','Creative Commons Zero');z.writestr('../escape.txt','bad')
            with self.assertRaises(AssertionError):stage(source,root)
            self.assertFalse((root.parent/'escape.txt').exists())
    def test_explicit_versioned_attribution_notice_is_not_guessed_from_a_label(self):
        self.assertEqual(notices({'BLENDSWAP_LICENSE.txt':'Creative Commons Attribution 3.0'})['license_id'],'CC-BY-3.0')
        self.assertIsNone(notices({'BLENDSWAP_LICENSE.txt':'Creative Commons Attribution'})['license_id'])
    def test_legacy_notice_encoding_preserves_accented_credits_and_source_bytes(self):
        original='Blériot by Créateur'.encode('cp1252')
        text,encoding=decode_notice(original)
        self.assertEqual(text,'Blériot by Créateur');self.assertEqual(encoding,'cp1252')
        self.assertEqual(original,text.encode(encoding))
    def test_legacy_bridge_is_parseable_by_its_python_35_runtime(self):
        for name in ['inspect_legacy_asset_blender.py','migrate_legacy_asset_blender.py']:
            with self.subTest(file=name):ast.parse((Path(__file__).resolve().parents[1]/'tools'/name).read_text(),feature_version=(3,5))
    def test_material_contract_rejects_lost_opacity_and_ambiguous_encoding(self):
        base=dict(base_color=[1,1,1],metallic=0,roughness=.3,opacity=.3,alpha_mode='blend',base_color_encoding='linear')
        self.assertEqual(validate_material(base)['opacity'],.3)
        for key,value in [('alpha_mode','opaque'),('base_color_encoding','Raw'),('opacity',float('nan')),('roughness',-1)]:
            with self.subTest(field=key):
                bad=copy.deepcopy(base);bad[key]=value
                with self.assertRaises(ValueError):validate_material(bad)
    def test_normal_maps_require_a_receipt_convention_and_bounded_strength(self):
        base=dict(base_color=[.4,.5,.6],metallic=0,roughness=.3,
                  normal_texture=dict(file='normal.png',sha256='a'*64),normal_convention='opengl',normal_strength=1.3)
        self.assertEqual(validate_material(base)['normal_convention'],'opengl')
        for key,value in [('normal_convention',None),('normal_convention','unknown'),('normal_strength',float('inf')),('normal_strength',-1),('normal_texture',{'file':'map.png','sha256':'not a digest'})]:
            with self.subTest(field=key,value=value):
                bad=copy.deepcopy(base);bad[key]=value
                with self.assertRaises(ValueError):validate_material(bad)
        base['normal_convention']='directx';self.assertEqual(validate_material(base)['normal_convention'],'directx')
        del base['normal_texture']
        with self.assertRaises(ValueError):validate_material(base)
    def test_emission_preserves_hdr_strength_without_accepting_nonfinite_values(self):
        base=dict(base_color=[.1,.1,.1],metallic=0,roughness=.4,emissive_color=[.2,.4,.8],emissive_strength=100.)
        self.assertEqual(validate_material(base)['emissive_strength'],100.)
        for key,value in [('emissive_color',[float('nan'),0,0]),('emissive_strength',float('nan')),('emissive_strength',-1),('emissive_strength',10001),('specular',True)]:
            with self.subTest(field=key,value=value):
                bad=copy.deepcopy(base);bad[key]=value
                with self.assertRaises(ValueError):validate_material(bad)
        del base['emissive_color']
        with self.assertRaises(ValueError):validate_material(base)

if __name__=='__main__':unittest.main()
