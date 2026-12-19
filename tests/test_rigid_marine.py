from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rigid_marine import RigidMarine


class RigidMarineTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(43);a=rng.normal(size=(6,6));self.mass=a.T@a+np.diag([3,4,5,7,11,13])
        self.s=np.r_[[1,2,3],Rotation.from_euler('XYZ',[.3,-.2,.7]).as_quat(),[.7,-.2,.3,.1,.2,-.1]]

    def test_instantaneous_energy_balance_with_coupled_inertia(self):
        model=RigidMarine(self.mass);force=np.array([1,-2,3,.5,.2,-.1]);d=model.derivative(self.s,force)
        self.assertAlmostEqual(self.s[7:]@self.mass@d[7:],self.s[7:]@force,places=12)

    def test_free_motion_energy_and_world_momentum(self):
        model=RigidMarine(self.mass);state=self.s.copy();initial=model.energy(state)
        def momentum(s):
            r=Rotation.from_quat(s[3:7]).as_matrix();p=model.mass@s[7:];linear=r@p[:3]
            return np.r_[linear,r@p[3:]+np.cross(s[:3],linear)]
        prior=momentum(state)
        for i in range(1000):state=model.step(state,i*.01,.01,lambda s,t:np.zeros(6))
        self.assertLess(abs(model.energy(state)-initial)/initial,1e-10)
        np.testing.assert_allclose(momentum(state),prior,rtol=1e-9,atol=1e-9)

    def test_passive_damping_removes_energy(self):
        model=RigidMarine(self.mass,np.diag([1,2,3,4,5,6]));state=self.s.copy();prior=model.energy(state)
        for i in range(100):
            state=model.step(state,i*.02,.02,lambda s,t:np.zeros(6));energy=model.energy(state)
            self.assertLess(energy,prior);prior=energy

    def test_nonpassive_or_nonsymmetric_models_rejected(self):
        with self.assertRaises(ValueError):RigidMarine(self.mass,np.diag([-1,0,0,0,0,0]))
        altered=self.mass.copy();altered[0,1]+=1
        with self.assertRaises(ValueError):RigidMarine(altered)


if __name__=='__main__':unittest.main()
