"""Original MIT actual-readback corruption and ordered-coverage contracts."""
import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import check_rider_native_run as checker


class FlatRoad:
    def support(self,p,q,dimensions,wheelbase):return p,q


def fixture():
    names=['ankle_left','ankle_right','elbow_left','elbow_right','hand_left','hand_right','head','hip_left','hip_right','knee_left','knee_right','neck','pelvis','shoulder_left','shoulder_right']
    joints=np.array([[.1*i,.01*i,1.] for i in range(15)]);feet=np.array([[0,.1,.3],[0,-.1,.3]])
    pose=dict(joints=joints.tolist(),feet=[dict(sole_enu_m=p.tolist()) for p in feet],vehicle_root=dict(position_enu_m=[2,3,.1],quaternion_xyzw=[0,0,0,1]))
    clip=dict(duration_s=.1,sample_hz=30,joint_names=names,actors=[dict(id='human')],frames=[dict(actors=[copy.deepcopy(pose)]) for _ in range(4)])
    models=[(0,dict(target_id='rider_vehicle_0'),dict(dimensions_m=[2,.8,1.2]),{})]
    export=dict(actual_frames=1,temporal_samples=2,frame_rate_hz=10,exposure_s=.02)
    samples=[dict(frame=0,temporal_sample=i,time_s=(i+.5)*.01) for i in range(2)]
    actual=[]
    for sample in samples:
        world=joints+[2,3,.1];world_feet=feet+[2,3,.1]
        actual.append(dict(frame=0,sample=sample['temporal_sample'],target_id='rider_vehicle_0',human_id='human',time_s=sample['time_s'],actual_time_s=sample['time_s'],passed=True,
            actual_position_enu_m=[2,3,.1],actual_quaternion_xyzw=[0,0,0,1],component_position_error_m=0.,component_angle_error_rad=0.,requested_support_position_error_m=0.,requested_support_angle_error_rad=0.,
            joints_enu_m=world.tolist(),peg_contact_targets_enu_m=world_feet.tolist(),actual_bone_heads_enu_m={n:world[names.index(n)].tolist() for n in ('pelvis','hand_left','hand_right')},maximum_checked_bone_head_error_m=0.))
    return clip,models,samples,actual,export


class RiderRunReadbacks(unittest.TestCase):
    def test_exact_absolute_component_and_bone_submission(self):
        clip,models,samples,actual,export=fixture()
        result=checker.check_shutters(clip,models,samples,actual,export,FlatRoad())
        self.assertEqual(result['max_absolute_joint_error_m'],0)
        self.assertEqual(result['max_actual_bone_head_error_m'],0)

    def test_missing_duplicate_reordered_and_clocked_rows_refuse(self):
        for kind in ('missing','duplicate','order','clock'):
            clip,models,samples,actual,export=fixture()
            if kind=='missing':actual.pop()
            elif kind=='duplicate':actual[1]=copy.deepcopy(actual[0])
            elif kind=='order':actual.reverse()
            else:actual[0]['actual_time_s']+=.001
            with self.assertRaises(ValueError):checker.check_shutters(clip,models,samples,actual,export,FlatRoad())

    def test_forged_actual_bone_or_absolute_joint_refuses(self):
        for kind in ('bone','joint','root'):
            clip,models,samples,actual,export=fixture()
            if kind=='bone':actual[0]['actual_bone_heads_enu_m']['hand_left'][0]+=.01
            elif kind=='joint':actual[0]['joints_enu_m'][0][0]+=.01
            else:actual[0]['actual_position_enu_m'][2]+=.01
            with self.assertRaises(ValueError):checker.check_shutters(clip,models,samples,actual,export,FlatRoad())

    def test_nonfinite_actual_readback_refuses(self):
        clip,models,samples,actual,export=fixture();actual[0]['actual_position_enu_m'][0]=math.nan
        with self.assertRaises(ValueError):checker.check_shutters(clip,models,samples,actual,export,FlatRoad())


if __name__=='__main__':unittest.main()
