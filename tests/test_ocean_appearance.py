from pathlib import Path
import sys
import unittest
import hashlib,json,shutil,subprocess,tempfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from ocean_appearance_reference import (foam_birth,foam_coverage,bubble_film,noise,micro_phase,combine_wake_optics,
                                        intrinsic_variance,micro_filter,sample_grid)
from ocean_appearance_reference import micro_direction_bank,micro_wavelengths


class OceanAppearanceTests(unittest.TestCase):
    def test_calm_water_and_troughs_do_not_make_whitecaps(self):
        fields=np.array([[1.,.4,.1,.17],[-1.,.4,.1,.17],[0.,0.,0.,0.]])
        self.assertTrue(np.array_equal(foam_birth(fields,.5,.22,0),np.zeros(3)))
        self.assertEqual(foam_birth(fields,.5,.22,15)[1],0)
        self.assertGreater(foam_birth(fields,.5,.22,15)[0],0)

    def test_whitecap_threshold_orders_coverage_and_never_changes_height(self):
        rng=np.random.default_rng(9);field=rng.normal(size=(500,4));field[:,0]=np.abs(field[:,0]);field[:,3]=np.abs(field[:,3]);before=field.copy()
        lo=foam_birth(field,1.,.1,15.);hi=foam_birth(field,1.,.4,15.)
        self.assertTrue(np.all(lo>=hi));self.assertTrue(np.array_equal(before,field))

    def test_whitecap_birth_does_not_start_below_selected_steepness(self):
        threshold=.22
        # Include the independent slope moment term used by the shader.
        # Choose moments zero here so effective steepness equals the input.
        field=np.array([[1.,threshold*.99,0.,0.],[1.,threshold,0.,0.],
                        [1.,threshold*1.3,0.,0.],[1.,threshold*1.6,0.,0.]])
        result=foam_birth(field,.5,threshold,15.)
        self.assertEqual(result[0],0.);self.assertEqual(result[1],0.)
        self.assertGreater(result[2],0.);self.assertEqual(result[3],1.)

    def test_bubble_film_is_bounded_and_converges_to_pixel_mean(self):
        points=np.random.default_rng(1).uniform(-50000,50000,(1000,2))
        close=bubble_film(points,.001);far=bubble_film(points,100.)
        self.assertTrue(np.all((close>=.43)&(close<=1.)))
        np.testing.assert_array_equal(far,np.full(1000,.67))

    def test_millimetre_bubble_detail_is_unresolved_at_centimetre_pixels(self):
        points=np.random.default_rng(22).uniform(-100,100,(1000,2))
        film=bubble_film(points,.04)
        self.assertLess(np.max(np.abs(film-.67)),.0001)

    def test_replay_order_strength_and_shore_fade(self):
        n=32;x,y=np.meshgrid(np.arange(n),np.arange(n));phase=2*np.pi*x/n
        field=np.stack((np.sin(phase),.3*np.cos(phase),np.zeros_like(phase),.09*np.cos(phase)**2),axis=-1)
        fields=[field,np.zeros_like(field),np.zeros_like(field),np.zeros_like(field)]
        points=np.random.default_rng(4).uniform(-100,100,(100,2));lengths=[47.3,211.7,947.9,4273.1]
        kwargs=dict(wind=15.,hs=2.,footprint=.1)
        expected=foam_coverage(fields,lengths,points,31.99,**kwargs)
        foam_coverage(fields,lengths,points,100.,**kwargs)
        actual=foam_coverage(fields,lengths,points,31.99,**kwargs)
        np.testing.assert_array_equal(expected,actual)
        self.assertTrue(np.all((actual>=0)&(actual<=1)))
        self.assertGreater(actual.max(),0)
        np.testing.assert_array_equal(foam_coverage(fields,lengths,points,31.99,fade=0,**kwargs),np.zeros(100))
        np.testing.assert_array_equal(foam_coverage(fields,lengths,points,31.99,strength=0,**kwargs),np.zeros(100))

    def test_frozen_phase_history_is_exact_for_single_travelling_mode(self):
        g=9.80665;k=2*np.pi/24.;omega=np.sqrt(g*k);speed=omega/k;drift=.3
        x=np.linspace(-200,200,700);time=31.9
        for age in (.65,1.8,4.):
            old=np.sin(k*(x-drift*age)-omega*(time-age))
            translated=np.sin(k*(x+(speed-drift)*age)-omega*time)
            np.testing.assert_allclose(old,translated,atol=3e-14,rtol=0)

    def test_world_noise_does_not_repeat_with_smallest_fft_tile(self):
        points=np.random.default_rng(7).uniform(-5000,5000,(300,2))
        a=noise(points*.193);b=noise((points+(47.3,0))*.193)
        self.assertGreater(np.mean(np.abs(a-b)),.1)

    def test_double_reduced_phases_preserve_subframe_motion_after_hours(self):
        time=86399.8;dt=.0005
        a=micro_phase(time);b=micro_phase(time+dt)
        delta=(b.astype('float64')-a.astype('float64')+np.pi)%(2*np.pi)-np.pi
        k=2*np.pi/micro_wavelengths();frequency=np.sqrt(9.80665*k+.000074*k**3);expected=frequency*((time+dt)-time)
        # Each recorded phase rounds independently toF32; subtraction can
        # accumulate two half-ULPs. Include the bounded double multiplication
        # errors before modulo reduction, rather than an arbitrary tolerance.
        bound=(np.spacing(a).astype('float64')+np.spacing(b).astype('float64'))*.5
        bound+=(np.spacing(frequency*time)+np.spacing(frequency*(time+dt)))*.5
        bound+=4*np.spacing(2*np.pi)
        self.assertTrue(np.all(np.abs(delta-expected)<=bound))
        self.assertTrue(np.all(delta>0.))

    def test_wake_east_south_slopes_produce_same_native_normal_after_enu_conversion(self):
        wake=np.array([[.12,.08,0.,.01],[-.04,.06,0.,.02]])
        result=combine_wake_optics(np.zeros((2,4)),wake)
        spectral_native_normal_xy=result[:,:2]*(-1.,1.)
        original_wake_native_normal_xy=-wake[:,:2]
        np.testing.assert_array_equal(spectral_native_normal_xy,original_wake_native_normal_xy)
        np.testing.assert_array_equal(result[:,2],wake[:,3])

    def test_wake_union_coverage_preserves_zero_wake_and_shore_exclusion(self):
        ocean=np.array([[.1,.2,.01,.4],[.2,.3,.02,.6]])
        np.testing.assert_array_equal(combine_wake_optics(ocean,np.zeros_like(ocean)),ocean)
        wake=np.array([[.1,.2,.3,.01],[.3,.4,.4,.02]])
        result=combine_wake_optics(ocean,wake)
        np.testing.assert_allclose(result[:,3],[.58,.76],atol=1e-15)
        self.assertTrue(np.all((result[:,3]>=ocean[:,3])&(result[:,3]<=1)))
        np.testing.assert_array_equal(combine_wake_optics(ocean,wake,fade=0.),ocean)

    def test_resolved_intrinsic_variance_has_no_node_centre_checkerboard(self):
        x,y=np.meshgrid(np.arange(8),np.arange(8));base=np.zeros((8,8,4))
        base[...,1]=.2*np.sin(x*np.pi/2);base[...,2]=.1*np.cos(y*np.pi/2)
        base[...,3]=np.sum(base[...,1:3]**2,axis=-1)
        uv=np.random.default_rng(17).uniform(-2,2,(2000,2));sample=sample_grid(base,1.,uv-.5/8)
        old=sample[:,3]-np.sum(sample[:,1:3]**2,axis=-1)
        self.assertGreater(old.max(),.01)
        np.testing.assert_array_equal(intrinsic_variance([base],uv,0.),np.zeros(2000))
        constant=base.copy();constant[...,1:3]=(.2,-.1);constant[...,3]=np.sum(constant[...,1:3]**2,axis=-1)
        mip=constant.reshape(4,2,4,2,4).mean(axis=(1,3))
        np.testing.assert_allclose(intrinsic_variance([constant,mip],uv,1.),0.,atol=1e-16)

    def test_true_mip_variance_stays_nonnegative_wrapped_and_trilinear(self):
        x,y=np.meshgrid(np.arange(8),np.arange(8));base=np.zeros((8,8,4))
        base[...,1]=.2*(-1.)**(x//2)+.1*(-1.)**x;base[...,3]=base[...,1]**2
        first=base.reshape(4,2,4,2,4).mean(axis=(1,3));second=first.reshape(2,2,2,2,4).mean(axis=(1,3))
        uv=np.random.default_rng(3).uniform(-4,4,(500,2));mips=[base,first,second]
        for level,expected in [(0.,0.),(.5,.005),(1.,.01),(1.25,.02),(2.,.05),(99.,.05)]:
            actual=intrinsic_variance(mips,uv,level)
            self.assertTrue(np.all(actual>=0.));np.testing.assert_allclose(actual,expected,atol=1e-16)
            np.testing.assert_allclose(actual,intrinsic_variance(mips,uv+(3.,-2.),level),atol=1e-16)

    def test_micro_nyquist_cutoff_transfers_removed_energy_to_variance(self):
        footprints=np.array([[0.,0.],[np.pi/4,0.],[np.pi/2,0.],[.75*np.pi,0.],
                             [np.pi,0.],[0.,-np.pi],[2*np.pi,np.pi/2]])
        filtered=micro_filter(footprints)
        self.assertEqual(filtered[0],1.)
        self.assertTrue(np.all((filtered>=0.)&(filtered<=1.)))
        np.testing.assert_array_equal(filtered[-3:],np.zeros(3))
        self.assertAlmostEqual(filtered[1],np.exp(-(np.pi/4)**2/24.))
        self.assertLess(filtered[3],filtered[2])
        phases=np.arange(128)*2*np.pi/128;amplitude=.034
        resolved=amplitude*np.cos(phases[:,None])*filtered
        total=np.mean(resolved**2,axis=0)+.5*amplitude**2*(1-filtered**2)
        np.testing.assert_allclose(total,.5*amplitude**2,atol=1e-18)

    def test_wind_spread_bank_preserves_band_energy_and_true_frequency_phase(self):
        directions,phases=micro_direction_bank();self.assertEqual(directions.shape,(8,4,2))
        np.testing.assert_allclose(np.linalg.norm(directions,axis=-1),1.,atol=1e-15)
        self.assertTrue(np.all(directions[...,0]>0.))
        self.assertEqual(len(np.unique(np.round(np.arctan2(directions[...,1],directions[...,0]),10))),32)
        amplitudes=.012+.003*np.arange(8);mode_amplitudes=np.repeat((amplitudes/2)[:,None],4,axis=1)
        power=np.sum(mode_amplitudes**2*np.sum(directions**2,axis=-1),axis=1)/2
        np.testing.assert_allclose(power,amplitudes**2/2,atol=2e-19)
        # A rotated wind rotates the direction bank, while frequency and native
        # elapsed phases remain independent of wave propagation direction.
        north,north_phases=micro_direction_bank(180.)
        np.testing.assert_allclose(north,directions[...,[1,0]]*(-1.,1.),atol=1e-15)
        np.testing.assert_array_equal(phases,north_phases)

    def test_distinct_radial_strata_remove_zero_frequency_quadratic_beats(self):
        # Old four directions in every band have six stationary pair terms.
        old=np.repeat(micro_wavelengths(1)[:,None],4,axis=1)
        def omega(wavelength):
            k=2*np.pi/wavelength
            return np.sqrt(9.80665*k+.000074*k**3)
        pairs=np.triu_indices(4,1)
        self.assertEqual(np.count_nonzero(np.diff(omega(old),axis=1)),0)
        wavelengths=micro_wavelengths().reshape(8,4)
        frequencies=omega(wavelengths)
        self.assertEqual(len(np.unique(frequencies.astype('float32'))),32)
        self.assertTrue(np.all(np.diff(wavelengths.ravel())>0))
        log_step=np.diff(np.log(wavelengths.ravel())/np.log(1.52))
        self.assertGreater(log_step.min(),.13)
        pair_beats=abs(frequencies[:,pairs[0]]-frequencies[:,pairs[1]])
        self.assertGreater(pair_beats.min(),.3)
        # All pair terms now travel in time; no claim of a measured BRDF or
        # a guarantee that no other material/renderer artifact is visible.
        from ocean_material import micro_wavelengths as authored_wavelengths,micro_spec,VECTOR_DEFAULTS
        np.testing.assert_allclose(wavelengths.ravel(),authored_wavelengths(),rtol=2e-16)
        self.assertEqual(micro_spec()['micro_mode_count'],32)
        self.assertEqual(list(VECTOR_DEFAULTS),[f'OceanMicroPhase{i}' for i in range(8)])

    def test_all_radial_phase_wraps_are_continuous_and_legacy_is_explicit(self):
        wavelengths=micro_wavelengths();k=2*np.pi/wavelengths
        frequencies=np.sqrt(9.80665*k+.000074*k**3)
        self.assertEqual(micro_phase(0).shape,(32,))
        self.assertEqual(micro_phase(0,version=1).shape,(8,))
        old_k=2*np.pi/micro_wavelengths(1)
        old=np.fmod(np.sqrt(9.80665*old_k+.000074*old_k**3)*123.4,2*np.pi).astype('float32')
        np.testing.assert_array_equal(micro_phase(123.4,version=1),old)
        for mode,frequency in enumerate(frequencies):
            time=2*np.pi*9000/frequency;dt=1e-5
            a=float(micro_phase(time-dt)[mode]);b=float(micro_phase(time+dt)[mode])
            delta=(b-a+np.pi)%(2*np.pi)-np.pi
            self.assertAlmostEqual(delta,2*frequency*dt,delta=5e-7)
        with self.assertRaises(ValueError):micro_phase(float('nan'))
        with self.assertRaises(ValueError):micro_phase(1.,version=3)

    def test_actual_32_phase_optical_expression_compiles_as_pixel_shader(self):
        from ocean_material import optical_expression,DEFAULTS,VECTOR_DEFAULTS
        root=Path(__file__).resolve().parents[1]
        candidates=list(Path('C:/Program Files (x86)/Windows Kits/10/bin').glob('*/x64/dxc.exe'))
        compiler=max(candidates,key=lambda p:tuple(map(int,p.parent.parent.name.split('.')))) if candidates else shutil.which('dxc')
        if not compiler:self.skipTest('NoDXC; actual savedUE graph/renderer still required')
        include='\n'.join((root/'Plugins/TruthOcean/Shaders'/name).read_text() for name in ('TruthOceanSampling.ush','TruthOceanAppearance.ush'))
        code=optical_expression()[1]
        textures='\n'.join(f'Texture2D<float4> OceanField{i}:register(t{i}); SamplerState OceanField{i}Sampler:register(s{i});' for i in range(4))+'\n'+'\n'.join(f'Texture2D<float4> KelvinField{i}:register(t{4+i}); SamplerState KelvinField{i}Sampler:register(s{4+i}); static const float4 KelvinFrame{i}=0,KelvinPort{i}=0,KelvinGrid{i}=0;' for i in range(4))+'\nstatic const float KelvinCount=0;'
        constants='\n'.join(f'float {name}={value};' for name,value in DEFAULTS.items())
        phases='\n'.join(f'float4 {name}=float4(.13,.27,.39,.51);' for name in VECTOR_DEFAULTS)
        source=textures+'\n#define Texture2DSample(T,S,UV) T.Sample(S,UV)\n#define Texture2DSampleLevel(T,S,UV,L) T.SampleLevel(S,UV,L)\n'+include+'\n'
        source+='float4 optical(float2 UV){float Fade=1,Clock=317.125;float4 OceanLengths=float4(47.3,211.7,947.9,4273.1);float4 Wake=0;\n'+constants+'\n'+phases+'\n'+code+'\n}\n'
        source+='float4 main(float4 P:SV_Position,float2 UV:TEXCOORD0):SV_Target{return optical(UV);}\n'
        folder=root/'Saved/Diagnostics/ocean_micro_radial';folder.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            hlsl=Path(temporary)/'optical.hlsl';binary=Path(temporary)/'optical.dxil';hlsl.write_text(source)
            process=subprocess.run([str(compiler),'-T','ps_6_0','-E','main','-HV','2021','-Ges','-WX','-Fo',str(binary),str(hlsl)],capture_output=True,text=True,timeout=60)
            proof=dict(passed=process.returncode==0,compiler=str(compiler),target='ps_6_0',source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                       optical_code_sha256=hashlib.sha256(code.encode()).hexdigest(),phase_vectors=len(VECTOR_DEFAULTS),
                       diagnostics=process.stdout+process.stderr,binary_bytes=binary.stat().st_size if binary.exists() else 0,
                       scope='Actual generated opticalHLSL standaloneDXC syntax/stage check. SavedUE graph, native phases, renderer and visual acceptance remain separate.')
            (folder/'shader_compile.json').write_text(json.dumps(proof,indent=2)+'\n')
        self.assertEqual(process.returncode,0,proof['diagnostics'])


if __name__=='__main__':unittest.main()
