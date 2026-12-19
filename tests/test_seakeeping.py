import copy
import math
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from hydrodynamic_hull import load_hull,refined_surface,quad_panels
from bem_seakeeping import root_pose
from validate_seakeeping_clip import response

class SeakeepingTests(unittest.TestCase):
    def test_refinement_preserves_authored_closed_hull(self):
        # Cargo spacing 3.24 exposed inconsistent per-face floating edge
        # subdivision. Shared edges must remain manifold at arbitrary spacing.
        for name,spacing in [('Workboat',1.62),('CargoShip',3.24)]:
            hull=load_hull(name);v,f=refined_surface(hull,spacing)
            src=np.asarray(hull['vertices_m']);tri=np.asarray(hull['triangles'])
            def volume(vertices,faces):
                return np.einsum('ij,ij->i',vertices[faces[:,0]],np.cross(vertices[faces[:,1]],vertices[faces[:,2]])).sum()/6
            self.assertAlmostEqual(volume(v,f),volume(src,tri),places=7)
            panels=quad_panels(v,f)
            triangles=np.concatenate((panels[:,[0,1,2]],panels[:,[0,2,3]]))
            self.assertAlmostEqual(volume(v,triangles),volume(src,tri),places=7)
            self.assertLess(len(panels),len(f))

    def test_body_rotation_preserves_CG(self):
        cg=np.array([-7.1,.01,.7]);response_values=np.array([.12,.04,-.03])
        for heading in (0.,1.2,-2.):
            position,q=root_pose(54.,-18.,heading,2.,response_values,cg)
            actual=position+Rotation.from_quat(q).apply(cg)
            expected=np.array([54.,-18.,2.12])+Rotation.from_euler('Z',heading).apply(cg)
            np.testing.assert_allclose(actual,expected,atol=1e-13)
            np.testing.assert_allclose(Rotation.from_quat(q).as_euler('ZYX'),[heading,-.03,.04],atol=1e-13)

    def test_independent_force_balance_rejects_phase_and_matrix_changes(self):
        M=np.diag([10.,20.,30.]);A=M*.2;C=M*8;B=M*.1;D=M*.05;w=1.4
        expected=np.array([.2+.1j,-.03+.02j,.01-.005j])
        force=(C-w*w*(M+A)-1j*w*(B+D))@expected
        pair=lambda x:np.stack((x.real,x.imag),axis=-1).tolist()
        item=dict(rigid_inertia=M.tolist(),added_mass=A.tolist(),hydrostatic_stiffness=C.tolist(),
                  radiation_damping=B.tolist(),viscous_damping_prior=D.tolist(),encounter_omega_rad_s=w,
                  excitation_force_complex=pair(force),response_per_unit_wave_amplitude=pair(expected))
        checked,error=response(item);np.testing.assert_allclose(checked,expected,atol=1e-15);self.assertLess(error,1e-14)
        for field in ['response_per_unit_wave_amplitude','added_mass']:
            bad=copy.deepcopy(item);bad[field][0][0]*=-1
            with self.assertRaisesRegex(ValueError,'force balance'):response(bad)

    def test_unsupported_hull_and_spacing_fail_closed(self):
        with self.assertRaises(ValueError):load_hull('../CargoShip')
        for spacing in (0.,float('nan'),100.):
            with self.assertRaises(ValueError):refined_surface(load_hull('Workboat'),spacing)

if __name__=='__main__':unittest.main()
