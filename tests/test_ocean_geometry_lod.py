import hashlib,json,shutil,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from ocean_geometry_lod import geometry_mip,height_mips,sample_height
from ocean_material import expressions
ROOT=Path(__file__).resolve().parents[1]


class GeometryLodTests(unittest.TestCase):
    def test_coarse_mesh_does_not_turn_unresolved_short_waves_into_large_false_waves(self):
        #4m waves sampled on8m geometry produce a false constant height1m.
        n=128;x=np.arange(n);field=np.tile(np.cos(2*np.pi*x/4),(n,1));before=field.copy()
        points=np.column_stack((np.arange(0,n,8),np.zeros(16)));edges=np.full(16,8.)
        mips=height_mips(field)
        np.testing.assert_allclose(sample_height(mips,n,points,edges,enabled=False),1,atol=1e-13)
        np.testing.assert_allclose(sample_height(mips,n,points,edges),0,atol=1e-13)
        np.testing.assert_array_equal(field,before)

    def test_every_level_preserves_mean_node_position_without_phase_shift(self):
        #A linear height ramp is reproduced exactly away from its periodic seam.
        n=128;field=np.tile(np.arange(n),(n,1));mips=height_mips(field)
        points=np.array([[40.,43.],[42.75,17.],[64.,80.]])
        for edge in (.05,.5,1,2,4,8):
            np.testing.assert_allclose(sample_height(mips,n,points,np.full(3,edge)),points[:,0],atol=1e-13)

    def test_subgrid_geometry_keeps_exact_field_and_periodic_wrap(self):
        n=64;rng=np.random.default_rng(5);field=rng.normal(size=(n,n));mips=height_mips(field)
        p=rng.uniform(-200,200,(100,2));edge=np.full(100,.2)
        np.testing.assert_array_equal(sample_height(mips,n,p,edge),sample_height(mips,n,p,edge,False))
        np.testing.assert_allclose(sample_height(mips,n,p,edge),sample_height(mips,n,p+n,edge),atol=2e-13)

    def test_coarsening_is_continuous_and_bounded_by_existing_height_samples(self):
        n=64;rng=np.random.default_rng(7);field=rng.normal(size=(n,n));mips=height_mips(field)
        edge=np.linspace(.5,64,1000);p=np.tile([11.3,23.1],(1000,1));value=sample_height(mips,n,p,edge)
        self.assertTrue(np.all(np.diff(geometry_mip(edge,n,n))>=0))
        self.assertGreaterEqual(value.min(),field.min());self.assertLessEqual(value.max(),field.max())
        for boundary in (1.,2.,4.,8.,16.):
            v=sample_height(mips,n,p[:2],np.array([boundary*(1-1e-8),boundary*(1+1e-8)]))
            self.assertLess(abs(v[0]-v[1]),1e-7)

    def test_actual_displacement_code_compiles_in_vertex_stage(self):
        candidates=list(Path('C:/Program Files (x86)/Windows Kits/10/bin').glob('*/x64/dxc.exe'))
        compiler=max(candidates,key=lambda p:tuple(map(int,p.parent.parent.name.split('.')))) if candidates else shutil.which('dxc')
        if not compiler:self.skipTest('DXC unavailable; real UE material compilation still required')
        code=next(code for code,prop in expressions()[1] if prop=='MP_WORLD_POSITION_OFFSET')
        include=(ROOT/'Plugins/TruthOcean/Shaders/TruthOceanSampling.ush').read_text()
        bindings='\n'.join(f'Texture2D<float4> OceanField{i}:register(t{i}); SamplerState OceanField{i}Sampler:register(s{i});' for i in range(4))+'\n'+'\n'.join(f'Texture2D<float4> KelvinField{i}:register(t{4+i}); SamplerState KelvinField{i}Sampler:register(s{4+i}); static const float4 KelvinFrame{i}=0,KelvinPort{i}=0,KelvinGrid{i}=0;' for i in range(4))+'\nstatic const float KelvinCount=0;'
        source=bindings+'\n#define Texture2DSampleLevel(T,S,UV,LOD) T.SampleLevel(S,UV,LOD)\n'+include+'\n'
        source+='float3 displacement(float2 UV,float Fade,float Clock,float4 OceanLengths,float2 MeshSpacing,float OceanGeometryLod){\n'+code+'\n}\n'
        source+='float4 main(float3 P:POSITION,float2 S:TEXCOORD1):SV_Position{return float4(P+displacement(P.xy,1,0,float4(47.3,211.7,947.9,4273.1),S,1),1);}\n'
        folder=ROOT/'Saved/Diagnostics/ocean_geometry_lod';folder.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            hlsl=Path(temporary)/'geometry.hlsl';binary=Path(temporary)/'geometry.dxil';hlsl.write_text(source)
            process=subprocess.run([str(compiler),'-T','vs_6_0','-E','main','-HV','2021','-Ges','-WX','-Fo',str(binary),str(hlsl)],cwd=ROOT,capture_output=True,text=True,timeout=60)
            proof=dict(passed=process.returncode==0,compiler=str(compiler),target='vs_6_0',
                actual_displacement_sha256=hashlib.sha256(code.encode()).hexdigest(),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                binary_bytes=binary.stat().st_size if binary.exists() else 0,diagnostics=process.stdout+process.stderr,
                scope='Actual generated geometry displacement HLSL DXC vertex-stage compilation. Saved UE graph, mesh UV1 buffers, GPU heights and visual improvement need separate native verification.')
            (ROOT/'reports/ocean_geometry_lod_shader_compile.json').write_text(json.dumps(proof,indent=2)+'\n')
        self.assertEqual(process.returncode,0,proof['diagnostics'])

if __name__=='__main__':unittest.main()
