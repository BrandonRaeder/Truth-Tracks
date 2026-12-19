"""Meaningful cloud density bounds, wrap continuity and compact cache checks."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from cloud_material import ROOT,TEXTURES,PERIODS
from cloud_noise import generate,mip_bytes
from cloud_reference import (phases,conservative,extinction,sample_volume,load_noise,height_envelope,
                             pixel_footprint_m,nominal_ray_step_m,noise_mip,sample_volume_lod,noise_mips)
from cloud_reference import lightning_emission


def positions():
    rng=np.random.default_rng(72)
    p=rng.uniform(-20000,20000,(500,3));p[:,2]=rng.uniform(0,11000,500)
    return p


class CloudDensityTests(unittest.TestCase):
    def test_original_cache_determinism_and_seed_variation(self):
        a=generate(12,'erosion',13);b=generate(12,'erosion',13);c=generate(12,'erosion',14)
        assert np.array_equal(a,b) and not np.array_equal(a,c)
        assert np.all((a>=0)&(a<=1))


    def test_cache_budget_and_real_generated_file_sizes(self):
        assert sum(mip_bytes(v['dimensions'][0]) for v in TEXTURES.values())==9736776
        assert sum(mip_bytes(v['dimensions'][0]) for v in TEXTURES.values())<10*1024**2
        for row in TEXTURES.values():assert (ROOT/row['raw_file']).stat().st_size==row['dimensions'][0]**3*4


    def test_volume_trilinear_wrap_matches_negative_and_integer_shifts(self):
        uv=np.array([[0,0,0],[-.001,.999,1.001],[.35,.13,.28]])
        data=load_noise('CloudShapeNoise128')
        assert np.allclose(sample_volume(data,uv),sample_volume(data,uv+np.array([3,-4,2])),atol=1e-12)
        epsilon=1e-7
        assert np.max(np.abs(sample_volume(data,uv+epsilon)-sample_volume(data,uv-epsilon)))<1e-4


    def test_profiles_zero_outside_real_asl_shell(self):
        h=np.array([-10,-.001,0,1,1.001,10])
        for kind in range(1,5):assert np.array_equal(height_envelope(h,kind,.5),np.zeros_like(h))
        p=positions();p[:,2]=-10
        assert np.count_nonzero(extinction(p,p[:,2],dict(CloudCoverage=1,CloudCirrusCoverage=1)))==0


    def test_clear_and_zero_coverage_have_no_clouds_in_either_deck(self):
        p=positions()
        for settings in [dict(CloudType=0),dict(CloudCoverage=0,CloudCirrusCoverage=0),dict(CloudExtinctionPerM=0)]:
            assert np.count_nonzero(extinction(p,p[:,2],settings))==0


    def test_extinction_bounded_and_conservative_cull_never_loses_density(self):
        p=positions()
        for kind in range(1,5):
            d,c=extinction(p,p[:,2],dict(CloudType=kind,CloudCoverage=.85,CloudCirrusCoverage=.8),return_conservative=True)
            assert np.all(np.isfinite(d)) and np.all((d>=0)&(d<=.02))
            assert np.all(c[d>0,0]>0) and np.count_nonzero(d)>0


    def test_coverage_increases_density_without_changing_noise_or_profile(self):
        p=positions();a=extinction(p,p[:,2],dict(CloudCoverage=.3,CloudCirrusCoverage=0))
        b=extinction(p,p[:,2],dict(CloudCoverage=.9,CloudCirrusCoverage=0))
        assert np.all(b>=a-1e-14) and np.count_nonzero(b)>np.count_nonzero(a)


    def test_geographic_origin_rebase_and_advection_are_same_field(self):
        p=positions();origin=np.array([823.5,-1417.1,900.])
        one=extinction(p,p[:,2],dict(CloudCoverage=.8),phases())
        # Subtract a local origin from both geometry/noise coordinates, leave ASL
        # altitude unchanged, and include that origin only in the phase vectors.
        two=extinction(p-origin,p[:,2],dict(CloudCoverage=.8),phases(origin_enu=origin))
        assert np.allclose(one,two,atol=1e-14)
        wind=np.array([7.2,-3.1,0]);t=12345.75
        moving=extinction(p,p[:,2],dict(CloudCoverage=.8),phases(wind_enu=wind,time_s=t))
        translated=extinction(p-wind*t,p[:,2],dict(CloudCoverage=.8),phases())
        assert np.allclose(moving,translated,atol=1e-14)


    def test_distinct_presets_and_type4_suppresses_duplicate_upper_layer(self):
        p=positions();p[:,2]=np.linspace(1600,3299,len(p))
        rows=[extinction(p,p[:,2],dict(CloudType=kind,CloudCoverage=.85,CloudCirrusCoverage=0)) for kind in range(1,5)]
        assert not np.allclose(rows[0],rows[1]) and not np.allclose(rows[0],rows[2]) and not np.allclose(rows[0],rows[3])
        a=extinction(p,p[:,2],dict(CloudType=4,CloudCoverage=.85,CloudCirrusCoverage=0,CloudCirrusBaseM=1500))
        b=extinction(p,p[:,2],dict(CloudType=4,CloudCoverage=.85,CloudCirrusCoverage=1,CloudCirrusBaseM=1500))
        assert np.array_equal(a,b)

    def test_camera_pixel_and_configured_ray_footprints_have_explicit_units(self):
        p=np.array([[0,0,8000.],[0,0,4000.]])
        footprint=pixel_footprint_m(p,[0,0,0],[640,400],[320/417,200/417])
        np.testing.assert_allclose(footprint,[8000/417,4000/417],rtol=1e-12)
        self.assertAlmostEqual(float(nominal_ray_step_m()),78.125)
        self.assertAlmostEqual(float(nominal_ray_step_m(shadow_distance_cm=1)),400.)
        self.assertLess(float(nominal_ray_step_m(sample_count_max=384)),float(nominal_ray_step_m()))

    def test_volume_mip_is_bounded_and_accounts_for_cirrus_anisotropy(self):
        direction=np.array([.45,.74,.49]);direction/=np.linalg.norm(direction)
        base=noise_mip(20,78,direction,[1,1,1],128,4096,7)
        cirrus=noise_mip(20,78,direction,[1,8,2],128,4096,7)
        self.assertGreater(cirrus,base)
        self.assertEqual(noise_mip(0,0,direction,[1,8,2],128,4096,7),0)
        self.assertEqual(noise_mip(1e9,1e9,direction,[1,8,2],128,4096,7),7)

    def test_trilinear_mip_zero_preserves_original_and_far_mip_has_no_fine_grid(self):
        uv=np.random.default_rng(41).uniform(-3,3,(100,3))
        np.testing.assert_allclose(sample_volume_lod('CloudShapeNoise128',uv,0),sample_volume(load_noise('CloudShapeNoise128'),uv),atol=1e-14)
        a=sample_volume_lod('CloudShapeNoise128',uv,.999999)
        b=sample_volume_lod('CloudShapeNoise128',uv,1.000001)
        self.assertLess(float(np.max(np.abs(a-b))),1e-6)
        far=sample_volume_lod('CloudShapeNoise128',uv,7)
        np.testing.assert_allclose(far,np.broadcast_to(noise_mips('CloudShapeNoise128')[-1][0,0,0],far.shape),atol=1e-14)

    def test_filtered_density_preserves_shell_bounds_and_conservative_occupancy(self):
        p=positions();s=dict(CloudType=1,CloudCoverage=.75,CloudCirrusCoverage=.3)
        before=conservative(p,p[:,2],s)
        for footprint in [0,20,2000]:
            d,c=extinction(p,p[:,2],s,return_conservative=True,pixel_footprint_m=footprint,ray_step_m=78)
            assert np.array_equal(c,before)
            assert np.all((d>=0)&(d<=.02)) and np.all(c[d>0,0]>0)
            p_low=p.copy();p_low[:,2]=-100
            assert not extinction(p_low,p_low[:,2],s,pixel_footprint_m=footprint,ray_step_m=78).any()

    def test_optional_lightning_emission_defaults_off_and_is_density_localized(self):
        p=np.array([[0,0,0],[50,0,0],[100,0,0],[200,0,0]],float);ext=np.full((4,3),.02)
        assert not lightning_emission(p,ext,.02).any()
        a=lightning_emission(p,ext,.02,(0,0,0,100),(3000,1000,500,0))
        np.testing.assert_array_equal(a[0],[2000,1000,500])
        assert np.all(a[1]<a[0]) and not a[2:].any()
        assert not lightning_emission(p,np.zeros_like(ext),.02,(0,0,0,100),(2000,1000,500,0)).any()
        assert not lightning_emission(p,ext,0,(0,0,0,100),(2000,1000,500,0)).any()


if __name__=='__main__':unittest.main()
