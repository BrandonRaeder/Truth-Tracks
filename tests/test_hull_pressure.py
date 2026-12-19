from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from hull_pressure import G,RHO,HullPressure,validate_mesh


def box():
    vertices=np.array([[x,y,z] for x in [-2.,2.] for y in [-1.,1.] for z in [-1.,1.]])
    hull=ConvexHull(vertices);faces=hull.simplices.copy()
    for i,tri in enumerate(faces):
        p=vertices[tri]
        if np.cross(p[1]-p[0],p[2]-p[0])@hull.equations[i,:3]<0:faces[i]=tri[::-1]
    return vertices,faces


class HullPressureTests(unittest.TestCase):
    def setUp(self):
        self.v,self.f=box();self.cg=np.array([0.,0.,-.4]);self.hull=HullPressure(self.v,self.f,self.cg,RHO*8)

    def test_analytic_displacement_at_multiple_drafts(self):
        for up in [-.9,-.25,0,.3,.95,1.1]:
            p=self.cg+[0,0,up];volume=8*np.clip(1-up,0,2)
            load=self.hull.hydrostatic(p,np.eye(3),include_weight=False)
            np.testing.assert_allclose(load,[0,0,RHO*G*volume,0,0,0],atol=1e-8)

    def test_equilibrium_and_analytic_waterplane_stiffness(self):
        np.testing.assert_allclose(self.hull.hydrostatic(self.cg,np.eye(3)),0,atol=1e-8)
        expected=np.diag(RHO*G*np.array([8,4*2**3/12+8*(-.5+.4),2*4**3/12+8*(-.5+.4)]))
        np.testing.assert_allclose(self.hull.stiffness(),expected,rtol=2e-8,atol=1e-4)

    def test_fully_submerged_neutral_box_at_large_rotations(self):
        hull=HullPressure(self.v,self.f,[0,0,0],RHO*16)
        for angles in [[.7,-.5,1.3],[1.2,.8,-2.1]]:
            np.testing.assert_allclose(hull.hydrostatic([100,-200,-5],Rotation.from_rotvec(angles).as_matrix()),0,atol=1e-7)

    def test_world_translation_and_yaw_covariance(self):
        rotation=Rotation.from_rotvec([.2,-.1,0]).as_matrix();yaw=Rotation.from_euler('Z',2.3).as_matrix()
        load=self.hull.hydrostatic(self.cg,rotation)
        changed=self.hull.hydrostatic(self.cg+[1000,-2000,1.8],yaw@rotation,water_level=1.8)
        np.testing.assert_allclose(changed,np.r_[yaw@load[:3],yaw@load[3:]],rtol=1e-9,atol=1e-5)

    def test_dry_hull_retains_weight_and_no_buoyancy(self):
        np.testing.assert_allclose(self.hull.hydrostatic(self.cg+[0,0,3],np.eye(3)),[0,0,-8*RHO*G,0,0,0],atol=1e-8)

    def test_closed_outward_mesh_and_rigid_pose_required(self):
        flipped=self.f.copy();flipped[0]=flipped[0,::-1]
        for faces in [self.f[:-1],self.f[:,::-1],flipped]:
            with self.assertRaises(ValueError):validate_mesh(self.v,faces)
        with self.assertRaises(ValueError):self.hull.hydrostatic(self.cg,np.eye(3)*2)


if __name__=='__main__':unittest.main()
