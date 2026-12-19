from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from moving_airy import fields,physical_response


class MovingAiryTests(unittest.TestCase):
    def test_world_travelling_wave_matches_body_representation(self):
        points=np.array([[.3,-.7,-.2],[1.2,.5,-1.]]);time=.37;amplitude=.2-.15j
        for omega,direction,speed in [(1.6,.4,3.),(4.5,0.,3.),(4.5,.2,3.),(2.,1.5,0.)]:
            body=fields(points,omega,direction,speed);world=points.copy();world[:,0]+=speed*time
            absolute=fields(world,omega,direction,0.)
            coefficient=amplitude if body['phase_sign']>0 else amplitude.conjugate()
            for name in ['surface_elevation','potential','pressure','velocity']:
                a=np.real(absolute[name]*amplitude*np.exp(-1j*omega*time))
                b=np.real(body[name]*coefficient*np.exp(-1j*body['solver_encounter_omega']*time))
                np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-11)

    def test_surface_material_derivative_including_near_zero(self):
        g=9.80665;speed=3.;critical=g/speed;p=np.array([[0.,0.,0.],[.4,-.6,0.]])
        for omega in [1.6,4.5,critical*(1-1e-7),critical,critical*(1+1e-7)]:
            wave=fields(p,omega,0.,speed);material=-1j*(wave['solver_encounter_omega']+speed*wave['wavevector_solver'][0])*wave['surface_elevation']
            np.testing.assert_allclose(material,wave['velocity'][:,2],atol=1e-12)

    def test_pressure_and_velocity_follow_potential(self):
        p=np.array([[.4,-.3,-.5]]);step=1e-5
        for omega in [1.6,4.5]:
            wave=fields(p,omega,.2,3.)
            for axis in range(3):
                a=p.copy();b=p.copy();a[:,axis]-=step;b[:,axis]+=step
                gradient=(fields(b,omega,.2,3.)['potential']-fields(a,omega,.2,3.)['potential'])/(2*step)
                np.testing.assert_allclose(gradient,wave['velocity'][:,axis],atol=1e-9)
            pressure=1025*1j*(wave['solver_encounter_omega']+3*wave['wavevector_solver'][0])*wave['potential']
            np.testing.assert_allclose(pressure,wave['pressure'],atol=1e-10)

    def test_response_conjugation_preserves_world_phase(self):
        response=np.array([.2+.3j,-.1+.7j]);amplitude=.4-.2j
        for sigma in [-1.7,1.7]:
            world=np.real(physical_response(response,sigma)*amplitude*np.exp(-1j*sigma*.3))
            solver=np.real(response*(amplitude.conjugate() if sigma<0 else amplitude)*np.exp(-1j*abs(sigma)*.3))
            np.testing.assert_allclose(world,solver,atol=1e-15)

    def test_invalid_fluid_domain_rejected(self):
        for point,omega,speed in [([0,0,.1],1,0),([float('nan'),0,0],1,0),([0,0,0],0,0),([0,0,0],1,4)]:
            with self.assertRaises(ValueError):fields([point],omega,0,speed)


if __name__=='__main__':unittest.main()
