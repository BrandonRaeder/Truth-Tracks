import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from validate_spectral_pressure import G,RHO,independent_pressure,subdivide_hull,temporal_consistency


def box():
    vertices=[[-2,-1,-1],[2,-1,-1],[2,1,-1],[-2,1,-1],[-2,-1,1],[2,-1,1],[2,1,1],[-2,1,1]]
    triangles=[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
    return dict(vertices_m=vertices,triangles=triangles)


class IndependentPressureValidationTests(unittest.TestCase):
    def test_archimedes_force_and_offset_pivot_moment(self):
        hull=box();triangles=np.asarray(hull['vertices_m'])[hull['triangles']]
        force,moment=independent_pressure(triangles,np.array([.3,0,.1]))
        weight=RHO*G*8
        np.testing.assert_allclose(force,[0,0,weight],atol=1e-8)
        np.testing.assert_allclose(moment,[0,.3*weight,0],atol=1e-8)

    def test_refinement_preserves_surface_and_half_submerged_volume(self):
        hull=box();coarse=subdivide_hull(hull,1.1);fine=subdivide_hull(hull,.55)
        self.assertGreater(len(fine),len(coarse))
        for triangles in [coarse,fine]:
            area=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1).sum()*.5
            self.assertAlmostEqual(area,40.)
            force,moment=independent_pressure(triangles,np.zeros(3))
            np.testing.assert_allclose(force,[0,0,RHO*G*8],atol=1e-7)
            np.testing.assert_allclose(moment,[0,0,0],atol=1e-7)

    def test_actual_step_derivative_consistency_rejects_shifted_telemetry(self):
        step=1/120;times=np.arange(601)*step;omega=np.array([1.,.8,.6]);amplitude=np.array([.3,.1,.05])
        phase=times[:,None]*omega
        history=np.column_stack([times,amplitude*np.sin(phase),amplitude*omega*np.cos(phase),-amplitude*omega**2*np.sin(phase),np.zeros((len(times),3))])
        result=temporal_consistency(history,step)
        self.assertEqual(result['interior_samples'],599)
        for column in [1,4,7]:
            changed=history.copy();changed[:,column]+=.05*times if column==1 else .05
            with self.subTest(column=column),self.assertRaises(ValueError):temporal_consistency(changed,step)


if __name__=='__main__':unittest.main()
