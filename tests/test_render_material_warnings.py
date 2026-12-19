import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from render_diagnostics import material_warnings,stable_sampling_audit

class MaterialWarningRegression(unittest.TestCase):
    def test_real_voxel_substitution_is_rejected(self):
        recorded='LogMaterial: Warning: Material /Game/Vegetation/Materials/M_WetlandFoliage.M_WetlandFoliage missing usage flag Voxels! Default Material will be used in game.'
        self.assertEqual(material_warnings('LogInit: Starting\n'+recorded+'\nLogExit: Exiting.'),[recorded])

    def test_unrelated_optional_capture_warning_does_not_fail_render(self):
        self.assertEqual(material_warnings('PixWinPlugin: PIX capture plugin failed to initialize! Check that the process is launched from PIX.'),[])

    def test_mrq_final_non_output_view_does_not_count_as_an_image_sample(self):
        log='\n'.join(f'TRUTHTRACKS_RENDER_SAMPLING frame={f} sample={s} shading_index={s} output_index={f}' for f,s in [(0,0),(0,1),(1,0),(1,1),(2,0)])
        result=stable_sampling_audit(log,2,2)
        self.assertTrue(result['passed']);self.assertEqual(result['output_samples'],4);self.assertEqual(result['non_output_view_calls'],1)

    def test_repeated_missing_or_wrong_shader_sample_is_rejected(self):
        prefix='TRUTHTRACKS_RENDER_SAMPLING frame=0 sample='
        for log in [prefix+'0 shading_index=0 output_index=0',
            prefix+'0 shading_index=0 output_index=0\n'+prefix+'0 shading_index=0 output_index=0',
            prefix+'0 shading_index=0 output_index=0\n'+prefix+'1 shading_index=9 output_index=0']:
            self.assertFalse(stable_sampling_audit(log,1,2)['passed'])

if __name__=='__main__':unittest.main()
