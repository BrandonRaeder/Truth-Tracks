import copy,math,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from vessel_wake_material import branch_geometry,field,expression,MAX_SOURCES
from vessel_wake_replay import validate_material_binding

class VesselWakeTests(unittest.TestCase):
    def test_stationary_rays_and_gravity_dispersion(self):
        for ray in np.linspace(0,1/math.sqrt(8),100):
            for theta in branch_geometry(float(ray)):
                c,s=math.cos(theta),math.sin(theta)
                self.assertAlmostEqual(c*s/(2-c*c),ray,places=12)
                if abs(c)>1e-9:
                    for speed in [1,3,12]:
                        k=9.80665/(speed*speed*c*c)
                        self.assertAlmostEqual(math.sqrt(9.80665*k),speed*k*c,places=9)
        self.assertAlmostEqual(math.degrees(math.atan(1/math.sqrt(8))),19.47122063449069)
        self.assertAlmostEqual(branch_geometry(1/math.sqrt(8))[0],branch_geometry(1/math.sqrt(8))[1],places=7)

    def test_finite_bounded_symmetric_and_upstream_free(self):
        x,y=np.meshgrid(np.linspace(-650,200,251),np.linspace(-200,200,121));points=np.stack([x,y],axis=-1)
        for shape in [[18,5,3,1.5],[150,24,3,7],[18,5,12,1.5]]:
            result=field(points,[0,0,1,0],shape,5)
            self.assertTrue(np.isfinite(result).all());self.assertLessEqual(np.linalg.norm(result[...,:2],axis=-1).max(),.200000001)
            self.assertGreaterEqual(result[...,2].min(),0);self.assertLessEqual(result[...,2].max(),.65)
            np.testing.assert_allclose(result[...,0],result[::-1,:,0],atol=1e-12)
            np.testing.assert_allclose(result[...,1],-result[::-1,:,1],atol=1e-12)
            self.assertEqual(np.count_nonzero(result[x>shape[0]*.45]),0)
        self.assertEqual(np.count_nonzero(field(points,[0,0,1,0],[18,5,0,1.5])),0)

    def test_rotational_translation_equivariance_and_wash_clock(self):
        points=np.array([[-20,0],[-40,2],[-60,-10],[-100,25]],float);shape=[18,5,3,1.5]
        base=field(points,[0,0,1,0],shape,2);theta=.73;c,s=math.cos(theta),math.sin(theta);r=np.array([[c,-s],[s,c]]);offset=np.array([149,-52])
        rotated=field(points@r.T+offset,[*offset,c,s],shape,2)
        np.testing.assert_allclose(rotated[:,:2],base[:,:2]@r.T,atol=1e-12)
        np.testing.assert_allclose(rotated[:,2:],base[:,2:],atol=1e-12)
        later=field(points,[0,0,1,0],shape,3)
        np.testing.assert_array_equal(later[:,:2],base[:,:2]);self.assertGreater(abs(later[:,2]-base[:,2]).max(),1e-4)

    def test_invalid_sources_and_bounded_shader_layout(self):
        for pose,shape,time in [([0,0,0,0],[18,5,3,1.5],0),([0,0,1,0],[18,5,float('nan'),1.5],0),([0,0,1,0],[18,5,31,1.5],0),([0,0,1,0],[18,5,3,1.5],-1)]:
            with self.assertRaises(ValueError):field([[0,0]],pose,shape,time)
        inputs,code=expression();self.assertEqual(MAX_SOURCES,32);self.assertEqual(len(inputs),66)   # + WakeKelvinOptical (0 when ship-wave fields are bound)
        self.assertEqual(len(set(inputs)),len(inputs));self.assertIn('int count=clamp((int)WakeCount,0,32)',code)

    def material_fixture(self,base,spectral):
        kind=base+('_spectral' if spectral else '');name=('M_NativeWater' if base=='native' else 'M_RuntimeWater')+('_Spectral' if spectral else '_VesselWakes')
        path=f'/Game/Materials/{name}.{name}'
        declared=dict(path=path,file=f'Content/Materials/{name}.uasset',sha256='a'*64,kernel_code_sha256='b'*64,native_water_usage=base=='native',
            input_names=['UV','Clock','WakeCount']+[field+str(index) for index in range(32) for field in ['WakePose','WakeShape']])
        return dict(kernel_code_sha256='b'*64,materials={kind:declared}),dict(id='core_native' if base=='native' else 'core_runtime',kind=kind,path=path)

    def test_spectral_wakes_bind_exact_native_runtime_material_family(self):
        for base in ['runtime','native']:
            for spectral in [False,True]:
                kernel,material=self.material_fixture(base,spectral)
                self.assertEqual(validate_material_binding(kernel,material,spectral),material['kind'])
                with self.assertRaises(AssertionError):validate_material_binding(kernel,material,not spectral)
                stale=copy.deepcopy(material);stale['path']=stale['path'].replace('M_RuntimeWater','M_NativeWater') if base=='runtime' else stale['path'].replace('M_NativeWater','M_RuntimeWater')
                with self.assertRaises(AssertionError):validate_material_binding(kernel,stale,spectral)

    def test_missing_wakecount_or_pose_slot_cannot_pass_material_contract(self):
        for missing in ['WakeCount','WakePose0','WakeShape31']:
            kernel,material=self.material_fixture('runtime',True);kernel['materials']['runtime_spectral']['input_names'].remove(missing)
            with self.subTest(missing=missing),self.assertRaises(AssertionError):validate_material_binding(kernel,material,True)

if __name__=='__main__':unittest.main()
