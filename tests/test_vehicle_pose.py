from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from vehicle_pose import reconstruct


class VehiclePoseTests(unittest.TestCase):
    def test_straight_accelerating_motion_preserves_rigid_offset(self):
        t=np.arange(1000)*.01;front=np.column_stack((.8*t*t,np.zeros(len(t))))
        centre,yaw=reconstruct(front,0,.01)
        np.testing.assert_allclose(centre,front-[2.2,0],atol=1e-12)
        np.testing.assert_allclose(yaw,0,atol=1e-12)

    def test_rear_axle_has_no_lateral_slip_on_circle(self):
        step=.001;t=np.arange(20000)*step;angle=.25*t
        front=np.column_stack((20*np.cos(angle),20*np.sin(angle)))
        centre,yaw=reconstruct(front,np.pi/2,step)
        direction=np.column_stack((np.cos(yaw),np.sin(yaw)))
        rear=centre-1.2*direction;velocity=np.gradient(rear,step,axis=0)
        slip=-velocity[:,0]*direction[:,1]+velocity[:,1]*direction[:,0]
        self.assertLess(np.max(np.abs(slip[2:-2])),1e-5)
        np.testing.assert_allclose(np.linalg.norm(front-centre,axis=1),2.2,atol=1e-10)

    def test_bounded_lateral_acceleration_does_not_teleport_body(self):
        t=np.arange(1000)*.01;lateral=.5*(1-np.cos(np.pi*np.clip((t-2)/4,0,1)))*3.2
        front=np.column_stack((5*t,lateral));centre,yaw=reconstruct(front,0,.01)
        acceleration=np.gradient(np.gradient(centre,.01,axis=0),.01,axis=0)
        self.assertLess(np.max(np.linalg.norm(acceleration[2:-2],axis=1)),2.)
        self.assertGreater(np.max(yaw),.05)


if __name__=='__main__':unittest.main()
