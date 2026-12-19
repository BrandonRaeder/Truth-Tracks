"""MIT: bounded spray alpha, resolution filtering and actual pixel-HLSL syntax."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from sea_spray_material import PATH,MASK_CODE,MASK_MODEL,INPUT_NAMES,mask_reference,DEPTH_FADE_CM,ROUGHNESS,SPECULAR


class SeaSprayMaterialTests(unittest.TestCase):
    def test_sheet_edges_and_empty_coverage_never_form_rectangle(self):
        for i in range(21):
            x=i/20
            for uv in [(0,x),(1,x),(x,0),(x,1),(-.2,x),(1.2,x)]:
                self.assertEqual(mask_reference(uv),0.)
            self.assertEqual(mask_reference((x,.5),alpha=0.),0.)
        values=[mask_reference((x/100,y/100)) for y in range(101) for x in range(101)]
        self.assertTrue(all(0<=value<=.24 for value in values))
        self.assertGreater(max(values),.15)
        # A sparse optical spray stencil must not retain the old solid centre.
        self.assertLess(sum(values)/len(values),.015)
        self.assertLess(sum(value>.001 for value in values)/len(values),.15)

    def test_alpha_is_linear_and_unresolved_fraying_converges_to_mean(self):
        for uv in [(.5,.46),(.12,.55),(.8,.6)]:
            full=mask_reference(uv)
            self.assertAlmostEqual(mask_reference(uv,alpha=.3),full*.3,places=14)
        unresolved=[mask_reference((x/20,y/20),pixel_uv=1.) for y in range(21) for x in range(21)]
        self.assertTrue(all(0<=value<.01 for value in unresolved))
        self.assertGreater(max(unresolved),0.)
        self.assertEqual(mask_reference((.5,.46),alpha=-1.),0.)
        self.assertEqual(mask_reference((.5,.46),alpha=2.),mask_reference((.5,.46)))

    def test_neighbouring_sheets_have_world_anchored_nonidentical_fraying(self):
        uv=[(x/40,y/40) for y in range(41) for x in range(41)]
        first=[mask_reference(point) for point in uv]
        shifted=[mask_reference(point,world_cm=(123400.,-45700.,900.)) for point in uv]
        self.assertGreater(sum(abs(a-b) for a,b in zip(first,shifted))/len(uv),.004)
        self.assertEqual(shifted,[mask_reference(point,world_cm=(123400.,-45700.,900.)) for point in uv])

    def test_material_contract_is_lit_and_clockless(self):
        self.assertEqual(PATH,'/Game/Materials/M_TruthSeaSpray.M_TruthSeaSpray')
        self.assertEqual((DEPTH_FADE_CM,ROUGHNESS,SPECULAR),(35.,.7,.2))
        self.assertEqual((MASK_MODEL,INPUT_NAMES),('sparse_world_plumes_v2',['UV','Alpha','World']))
        self.assertNotIn('Time',MASK_CODE)
        self.assertNotIn('Texture',MASK_CODE)
        self.assertNotIn('sin(',MASK_CODE)

    def test_actual_mask_compiles_as_pixel_shader(self):
        candidates=list(Path('C:/Program Files (x86)/Windows Kits/10/bin').glob('*/x64/dxc.exe'))
        compiler=max(candidates,key=lambda p:tuple(int(v) for v in p.parent.parent.name.split('.'))) if candidates else None
        if compiler is None:
            found=shutil.which('dxc')
            if not found:self.skipTest('No installed DXC; actual UE material compilation remains required')
            compiler=Path(found)
        folder=ROOT/'Saved/Diagnostics/sea_spray/shader_compile';folder.mkdir(parents=True,exist_ok=True)
        source='float mask(float2 UV,float Alpha,float3 World){\n'+MASK_CODE+'\n}\nfloat4 main(float4 P:SV_Position,float2 UV:TEXCOORD0,float3 World:TEXCOORD1):SV_Target {float a=mask(UV,.5,World);return float4(a,a,a,1);}\n'
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            hlsl=Path(temporary)/'spray.hlsl';binary=Path(temporary)/'spray.dxil';hlsl.write_text(source)
            process=subprocess.run([str(compiler),'-T','ps_6_0','-E','main','-HV','2021','-Ges','-WX','-Fo',str(binary),str(hlsl)],
                                   cwd=ROOT,capture_output=True,text=True,timeout=60)
            proof=dict(passed=process.returncode==0,compiler=str(compiler),target='ps_6_0',
                actual_mask_sha256=hashlib.sha256(MASK_CODE.encode()).hexdigest(),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                binary_bytes=binary.stat().st_size if binary.exists() else 0,diagnostics=process.stdout+process.stderr,
                scope='Actual mask HLSL DXC pixel-stage syntax check only. UE saved graph, native shading/occlusion and visual acceptance remain required.')
            (ROOT/'reports/sea_spray_shader_compile.json').write_text(json.dumps(proof,indent=2)+'\n')
        self.assertEqual(process.returncode,0,proof['diagnostics'])


if __name__=='__main__':unittest.main()
