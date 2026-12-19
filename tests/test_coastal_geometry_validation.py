"""MIT. Focused actual-geometry parser, sampling and corruption fixtures."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from validate_coastal_geometry import ROOT,parse_geometry,locate,evolve,texture_mips,vertex_displacement,validate


def fixture():
    xyz=np.array([[0,0,0],[800,0,0],[0,-800,0]],np.float32);spacing=np.array([8,np.sqrt(128),np.sqrt(128)])
    half=spacing.astype(np.float16);under=half.astype(float)<spacing;half[under]=np.nextafter(half[under],np.float16(np.inf),dtype=np.float16)
    matrix=np.eye(4);matrix[3,2]=125
    header=struct.pack('<8sII',b'TTCGEO1\0',1,1)+struct.pack('<5I',0,0,0,3,3)+matrix.astype('<f8').tobytes()
    vertex=b''.join(struct.pack('<5f4B',*p,float(edge),1,255,0,0,255)for p,edge in zip(xyz,half));payload=header+vertex+struct.pack('<3I',0,1,2)
    proof=dict(bytes=len(payload),vertex_stride_bytes=24,sections=[dict(kind='core_runtime',component_index=0,section_index=0,vertices=3,indices=3,
        header_offset=16,vertex_offset=164,index_offset=236,component_to_world_cm_row_major=matrix.ravel().tolist(),spacing_readback_valid=True,
        primitive_max_wpo_extent_cm=0,material_max_wpo_displacement_cm=2000,bounds_extent_cm=[400,400,0])])
    return payload,proof


class CoastalGeometryValidationTests(unittest.TestCase):
    def test_more_than4096_small_partitioned_sections_remain_valid(self):
        one,source_proof=fixture();count=4097;payload=bytearray(struct.pack('<8sII',b'TTCGEO1\0',1,count));items=[]
        stride=len(one)-16
        for component in range(count):
            section=bytearray(one[16:]);struct.pack_into('<II',section,0,1,component);payload.extend(section)
            item=copy.deepcopy(source_proof['sections'][0]);item.update(kind='context_runtime',component_index=component,
                header_offset=16+component*stride,vertex_offset=164+component*stride,index_offset=236+component*stride);items.append(item)
        proof=dict(source_proof,bytes=len(payload),sections=items)
        result=parse_geometry(bytes(payload),proof)
        self.assertEqual(len(result),count);self.assertEqual(result[-1]['component'],count-1)
        bad=bytearray(payload);struct.pack_into('<I',bad,12,65537)
        with self.assertRaisesRegex(ValueError,'header'):parse_geometry(bytes(bad),proof)

    def test_actual_position_matrix_half_spacing_and_exact_barycentric_plane(self):
        payload,proof=fixture();sections=parse_geometry(payload,proof)
        np.testing.assert_array_equal(sections[0]['vertices'],[[0,0,1.25],[8,0,1.25],[0,8,1.25]])
        selected=locate(np.array([[2,3],[0,0],[4,4]]),sections)
        self.assertEqual(selected['covered_points'],3)
        np.testing.assert_allclose(np.sum(selected['vertices'][selected['triangles']]*selected['weights'][:,:,None],axis=1),[[2,3,1.25],[0,0,1.25],[4,4,1.25]],atol=1e-14)
        with self.assertRaisesRegex(ValueError,'uncovered'):locate(np.array([[8,8]]),sections)

    def test_reject_truncation_index_nonconservative_or_nonexact_half_and_json_lie(self):
        payload,proof=fixture()
        with self.assertRaises(ValueError):parse_geometry(payload[:-1],proof)
        bad=bytearray(payload);struct.pack_into('<I',bad,236,3)
        with self.assertRaisesRegex(ValueError,'index'):parse_geometry(bytes(bad),proof)
        for edge in (1.,8.01,9.):
            bad=bytearray(payload);struct.pack_into('<f',bad,164+12,edge)
            with self.assertRaisesRegex(ValueError,'UV1'):parse_geometry(bytes(bad),proof)
        wrong=copy.deepcopy(proof);wrong['sections'][0]['index_offset']=235
        with self.assertRaisesRegex(ValueError,'JSON'):parse_geometry(payload,wrong)
        wrong=copy.deepcopy(proof);wrong['sections'][0]['component_to_world_cm_row_major'][15]=2
        with self.assertRaisesRegex(ValueError,'JSON'):parse_geometry(payload,wrong)

    def test_float32_box_storage_and_independent_nonzero_time_fft_evolution(self):
        rng=np.random.default_rng(42);field=rng.normal(size=(8,8))*10;mips=texture_mips(field)
        p=field.astype(np.float32).astype(float)
        expected=((p[::2,::2]+p[1::2,::2]+p[::2,1::2]+p[1::2,1::2])*.25).astype(np.float32).astype(float)
        np.testing.assert_array_equal(mips[1],expected)
        n=8;modes=np.zeros((n,n,6));modes[0,1,:]=[.5,0,1,0,2,1];modes[0,-1,4]=2
        reference=dict(grid=n,rows=[dict(modes=modes)])
        for time in (0,.125,1.7):
            actual=evolve(reference,time)[0]
            expected=np.tile(np.cos(2*np.pi*np.arange(n)/n-2*time),(n,1))
            np.testing.assert_allclose(actual,expected,atol=1e-14)

    def test_actual_primitive_limit_clamps_vertices_before_interpolation_and_zero_is_off(self):
        value=np.array([3.,-3.,1.]);tri=np.array([[0,1,2]]);weight=np.array([[.5,.25,.25]])
        enabled,change,peak=vertex_displacement(value,tri,weight,np.ones(3),np.array([2.]))
        self.assertAlmostEqual(enabled[0],.75);self.assertAlmostEqual(change[0],-.25);self.assertEqual(peak,3)
        disabled,change,_=vertex_displacement(value,tri,weight,np.ones(3),np.array([0.]))
        self.assertAlmostEqual(disabled[0],1);self.assertEqual(change[0],0)

    def test_end_to_end_calm_field_catches_absolute_base_plane_offset_and_bad_clock(self):
        payload,proof=fixture();proof.update(version=1,file='coastal_geometry.bin',sha256=hashlib.sha256(payload).hexdigest(),water_time_s=0,mean_water_level_asl_m=0,water_origin_asl_m=0)
        forcing=dict(grid=64,wind_u10_mps=0.,fetch_m=20000.,wind_from_deg=270.,seed=42)
        environment=dict(origin=dict(altitude_m=0),coast=dict(water_surface_local_m=0),ocean_forcing=forcing)
        env_bytes=json.dumps(environment).encode();states=np.zeros((7,1,13));states[:,:,0:2]=1;states[:,:,9]=1
        fleet_bytes=struct.pack('<4sIIId',b'TTF1',1,1,7,1/120)+states.astype('<f8').tobytes()
        fleet=dict(binary_sha256=hashlib.sha256(fleet_bytes).hexdigest(),actors=[dict(id='ship_0000',**{'class':'ship'},length_m=2,beam_m=1,draft_m=.4)],
            seakeeping_environment_file='seakeeping_environment.json',seakeeping_environment_sha256=hashlib.sha256(env_bytes).hexdigest(),static_water=True)
        build=json.loads((ROOT/'artifacts/tests/ocean_reference_build.json').read_bytes())
        spectrum_source='Plugins/TruthOcean/Source/TruthOcean/Public/TruthOceanSpectrum.h'
        lengths=[47.3,211.7,947.9,4273.1]
        ocean=dict(forcing,model='truthtracks_deep_water_jonswap_fft_v2',applied=True,lengths_m=lengths,
            source_sha256={spectrum_source:build['sha256'][spectrum_source]},
            materials=[dict(id='core_runtime',shader_lengths_m=np.asarray(lengths,np.float32).astype(float).tolist(),geometry_lod_enabled=1)])
        manifest=dict(coastal_geometry=proof,spectral_ocean=ocean,fleet_provenance=fleet,duration_s=.04)
        with tempfile.TemporaryDirectory(prefix='coastal_validation_',dir=ROOT/'Saved/Diagnostics') as temporary:
            folder=Path(temporary)
            (folder/'manifest.json').write_text(json.dumps(manifest));(folder/'coastal_geometry.bin').write_bytes(payload);(folder/'fleet.bin').write_bytes(fleet_bytes)
            (folder/'seakeeping_environment.json').write_bytes(env_bytes);(folder/'image_samples.csv').write_text('time_s\n0.01\n')
            (folder/'water_levels.csv').write_text('readback_navd88_m,applied_navd88_m\n0,0\n')
            result=validate(folder,3)
            self.assertTrue(result['passed']);self.assertFalse(result['actual_GPU_vertex_readback'])
            self.assertLess(result['filtered_surface_vs_full_field']['maximum_absolute_m'],1e-12)
            self.assertAlmostEqual(result['absolute_surface_vs_physical_water']['maximum_absolute_m'],1.25)
            self.assertFalse(validate(folder,3,.1)['passed'])
            (folder/'image_samples.csv').write_text('time_s\n0.1\n')
            with self.assertRaisesRegex(ValueError,'shutter time'):validate(folder,3)


if __name__=='__main__':unittest.main()
