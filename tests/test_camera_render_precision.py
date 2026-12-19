from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from camera_render_precision import renderer_rotation_reference,validate_transform,native_path_rotation_reference
from camera_path import at


class CameraRenderPrecisionTests(unittest.TestCase):
    def fixture(self,height):
        body=Rotation.from_euler('ZYX',[1.,.5,-.2]).as_matrix()
        rotation=np.array([-body[:,1],-body[:,2],body[:,0]])
        origin=np.array([-150.123456789123,-300.246812345123,height])
        expected=np.column_stack((rotation,-rotation@origin))
        native,_=renderer_rotation_reference(rotation)
        actual=np.round(np.column_stack((native,-native@origin)),12)
        return origin,expected,np.round(origin,9),actual

    def test_actual_float_pi_representation_is_accepted_at_ground_flight_and_high_altitude(self):
        for height in (1.2,10295.017009735107,100000.):
            values=self.fixture(height)
            result=validate_transform(*values)
            self.assertLess(result['float_pi_model_max_abs_error'],1.e-12)
            self.assertLessEqual(result['view_translation_consistency_error_m'],result['view_translation_consistency_limit_m'])
        self.assertGreater(np.max(abs(values[3][:,3]-values[1][:,3])),.0001)

    def test_translation_corruption_is_not_excused_by_large_camera_coordinates(self):
        values=list(self.fixture(100000.));values[3]=values[3].copy();values[3][1,3]+=1.e-6
        with self.assertRaisesRegex(AssertionError,'translation_inconsistent'):
            validate_transform(*values)

    def test_rotation_and_translation_changed_together_still_reject_wrong_view(self):
        values=list(self.fixture(10295.));r=Rotation.from_rotvec([0,0,1.e-5]).as_matrix()@values[3][:,:3]
        values[3]=np.column_stack((r,-r@values[2]))
        with self.assertRaisesRegex(AssertionError,'rotation_error'):
            validate_transform(*values)

    def test_matching_wrong_camera_origin_is_rejected_independently(self):
        values=list(self.fixture(10295.));values[2]=values[2]+[0,0,.001]
        values[3]=np.column_stack((values[3][:,:3],-values[3][:,:3]@values[2]))
        with self.assertRaisesRegex(AssertionError,'origin_error'):
            validate_transform(*values)

    def test_zero_rotation_has_no_blanket_float_angular_allowance(self):
        origin=np.zeros(3);r=np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
        expected=np.column_stack((r,origin))
        actual=expected.copy();actual[:,:3]=Rotation.from_rotvec([0,0,1.e-8]).as_matrix()@r
        with self.assertRaisesRegex(AssertionError,'rotation_error'):
            validate_transform(origin,expected,origin,actual)

    def test_native_small_angle_fallback_is_modeled_and_ideal_delta_reported(self):
        for angle,nlerp in ((.01,True),(.04,False)):
            path=dict(version=1,duration_s=12.,enabled=True,
                start=dict(position_enu_m=[0,0,450],orientation_xyzw_enu=Rotation.from_euler('ZYX',[1.,.2,0.]).as_quat().tolist()),
                end=dict(position_enu_m=[30,0,450],orientation_xyzw_enu=Rotation.from_euler('ZYX',[1.+angle,.2,0.]).as_quat().tolist()))
            time=2.5;position,expected=at(path,time,12.)
            native,branch,_=native_path_rotation_reference(path,time);self.assertEqual(branch,nlerp)
            predicted,_=renderer_rotation_reference(native);actual=np.round(np.column_stack([predicted,-predicted@position]),12)
            result=validate_transform(position,expected,np.round(position,9),actual,camera_path=path,time_s=time)
            if nlerp:self.assertGreater(result['native_path_interpolation_max_abs_delta'],1e-10)
            else:self.assertLess(result['native_path_interpolation_max_abs_delta'],1e-14)
            self.assertLessEqual(result['float_pi_model_max_abs_error'],result['renderer_model_rounding_max_abs_limit'])
            wrong=actual.copy();r=Rotation.from_rotvec([0,0,1e-9]).as_matrix()@wrong[:,:3];wrong=np.column_stack([r,-r@position])
            with self.assertRaisesRegex(AssertionError,'rotation_model_error'):
                validate_transform(position,expected,np.round(position,9),wrong,camera_path=path,time_s=time)

    def test_native_slerp_branch_threshold_is_exact_and_quaternion_sign_invariant(self):
        for cosine,nlerp in ((.9998999,False),(.9999001,True)):
            q=Rotation.from_rotvec([0,0,2*np.arccos(cosine)]).as_quat().tolist()
            p=dict(duration_s=1,start=dict(orientation_xyzw_enu=[0,0,0,1]),end=dict(orientation_xyzw_enu=q))
            a,branch,_=native_path_rotation_reference(p,.3);self.assertEqual(branch,nlerp)
            p['end']['orientation_xyzw_enu']=(-np.array(q)).tolist();b,branch2,_=native_path_rotation_reference(p,.3)
            self.assertEqual(branch2,branch);np.testing.assert_array_equal(a,b)


if __name__=='__main__':unittest.main()
