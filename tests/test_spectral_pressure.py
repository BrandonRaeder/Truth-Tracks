import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from spectral_seakeeping import PressureHull, RHO, G, clip_surface, pressure_load, forcing_parameters
from ocean_fluid import OceanFluid


def box():
    vertices=np.array([[x,y,z] for x in (-6.,6.) for y in (-3.,3.) for z in (-2.,2.)])
    hull=ConvexHull(vertices);faces=hull.simplices.copy()
    for i,t in enumerate(faces):
        p=vertices[t]
        if np.cross(p[1]-p[0],p[2]-p[0])@p.mean(axis=0)<0:faces[i]=t[::-1]
    return dict(length_m=12.,beam_m=6.,draft_m=2.,vertices_m=vertices.tolist(),triangles=faces.tolist())


class SpectralPressureTests(unittest.TestCase):
    def test_box_archimedes_and_metacentric_restoring(self):
        h=PressureHull(box(),spacing=2.)
        volume=12*6*2;mass=RHO*volume
        np.testing.assert_allclose(h.mass,mass,rtol=1e-12)
        np.testing.assert_allclose(h.cg,[0,0,.2],atol=1e-12)
        np.testing.assert_allclose(h.force(np.zeros(3),0,0,0,None),[0,0,0],atol=1e-7)
        expected=[RHO*G*12*6,mass*G*(6**2/(12*2)-1-.2),mass*G*(12**2/(12*2)-1-.2)]
        np.testing.assert_allclose(h.stiffness,np.diag(expected),rtol=2e-7,atol=.01)
        self.assertGreater(np.linalg.eigvalsh(h.damping).min(),0)

    def test_uniform_raised_water_increases_displacement_exactly(self):
        data=box();tri=np.array(data['vertices_m'])[data['triangles']]
        class RaisedWater:
            depths=np.array([0.,-10.])
            def sample(self,points):
                values=np.zeros((len(points),5));values[:,:2]=.3;return values
        force,moment=pressure_load(tri,[0,0,0],RaisedWater())
        np.testing.assert_allclose(force,[0,0,RHO*G*12*6*2.3],rtol=1e-12,atol=1e-7)
        np.testing.assert_allclose(moment,0,atol=1e-6)

    def test_clipping_preserves_winding_and_wet_area(self):
        triangles=np.array([[[0,0,-1],[2,0,1],[0,2,1]]],float)
        clipped=clip_surface(triangles,np.zeros((1,3)))
        vector=np.cross(clipped[:,1]-clipped[:,0],clipped[:,2]-clipped[:,0])*.5
        parent=np.cross(triangles[0,1]-triangles[0,0],triangles[0,2]-triangles[0,0])*.5
        np.testing.assert_allclose(vector.sum(axis=0),parent/4,atol=1e-14)
        self.assertLessEqual(clipped[:,:,2].max(),0)

    def test_force_rotation_and_translation_covariance(self):
        h=PressureHull(box(),spacing=3.);q=np.array([.1,.03,-.02])
        a=h.force(q,0,0,0,None);b=h.force(q,120,-81,1.37,None)
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-5)

    def test_pressure_only_matches_full_field(self):
        points=np.array([[0,0,0],[37.2,-53.8,-.7],[-10,40,-4.]])
        params=dict(grid=64,wind_u10_mps=12.,fetch_m=100000.,wind_from_deg=35.,seed=-12,depths=np.array([0.,-1.,-5.]))
        with OceanFluid(**params) as full, OceanFluid(**params,pressure_only=True) as pressure:
            full.advance(.123);pressure.advance(.123)
            a=full.sample(points);b=pressure.sample(points)
        np.testing.assert_allclose(a[:,:2],b[:,:2],rtol=1e-14,atol=1e-14)
        np.testing.assert_array_equal(b[:,2:],0)

    def test_invalid_spectral_scenarios_refused(self):
        for values in ({'grid':512},{'wind_u10_mps':float('nan')},{'fetch_m':0},{'seed':2**31},{'wind_from_deg':360}):
            with self.subTest(values=values),self.assertRaises(ValueError):forcing_parameters(**values)


if __name__=='__main__':unittest.main()
