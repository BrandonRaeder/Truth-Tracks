import sys
from pathlib import Path
import unittest
import copy
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from camera_path import at,validate_path


class CameraPathTest(unittest.TestCase):
    def fixture(self):
        return dict(version=1,start=dict(position_enu_m=[1,2,3],orientation_xyzw_enu=[0,0,0,1]),end=dict(position_enu_m=[5,8,11],orientation_xyzw_enu=[0,0,0,1]))

    def test_midpoint_and_projection(self):
        p,e=at(self.fixture(),1,2)
        np.testing.assert_allclose(p,[3,5,7])
        # A world point two metres forward, one metre right and one down.
        np.testing.assert_allclose(e@np.array([5,4,6,1]),[1,1,2])

    def test_hold_and_disabled(self):
        path=self.fixture()
        np.testing.assert_equal(at(path,-1,2)[0],[1,2,3])
        np.testing.assert_equal(at(path,2.01,2)[0],[5,8,11])
        path['enabled']=False
        np.testing.assert_equal(at(path,1,2)[0],[1,2,3])

    def test_shortest_arc_and_antipodal(self):
        path=self.fixture()
        path['start']['orientation_xyzw_enu']=Rotation.from_euler('z',170,degrees=True).as_quat().tolist()
        path['end']['orientation_xyzw_enu']=Rotation.from_euler('z',-170,degrees=True).as_quat().tolist()
        _,e=at(path,1,2)
        np.testing.assert_allclose(e[2,:3],[-1,0,0],atol=1e-12)
        path['end']['orientation_xyzw_enu']=(-np.array(path['start']['orientation_xyzw_enu'])).tolist()
        np.testing.assert_allclose(at(path,1,2)[1][:,:3],at(path,0,2)[1][:,:3],atol=1e-12)

    def test_invalid_poses(self):
        for value in ([0,0,0,0],[0,0,0,2],[0,float('nan'),0,1],[0,0,1]):
            path=self.fixture();path['end']['orientation_xyzw_enu']=value
            with self.assertRaises(AssertionError):validate_path(path)
        path=self.fixture();path['start']['position_enu_m'][0]=100001
        with self.assertRaises(AssertionError):validate_path(path)


if __name__=='__main__':unittest.main()
