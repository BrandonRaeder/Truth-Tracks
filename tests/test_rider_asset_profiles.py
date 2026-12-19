"""Original MIT. Explicit-distance/side/rolling-direction contact contracts."""
import copy
import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from human_motion import Body
from rider_asset_profiles import profile_rider_pose, validate_profile


def profile():
    return dict(schema='truthtracks_rider_asset_contacts_v1',id='OriginalFixture',kind='bicycle',anchors=dict(
        seat=[-.2,0,.78],left_grip=[.3,.2,.9],right_grip=[.3,-.2,.9],
        left_foot=[.1,.145,.3],right_foot=[-.24,-.145,.3],
        crank_center=[-.07,0,.3],crank_radius_m=.17,wheel_radius_m=.34,
        wheel_turns_per_crank_turn=2.75,pedal_half_spacing_m=.145,initial_crank_phase_rad=0.))


class RiderAssetContacts(unittest.TestCase):
    def test_forward_roll_moves_front_pedal_down(self):
        p=profile();a=profile_rider_pose((0,0,0),(0,0,0,1),p,0.,torso_lean_deg=30)
        b=profile_rider_pose((0,0,0),(0,0,0,1),p,.001,torso_lean_deg=30)
        self.assertLess(b['contacts_enu_m']['left_foot'][2],a['contacts_enu_m']['left_foot'][2])
        self.assertLess(b['crank_phase_rad'],0)

    def test_actual_spacing_initial_phase_and_closed_cycle(self):
        p=profile();p['anchors']['initial_crank_phase_rad']=.413
        a=profile_rider_pose((0,0,0),(0,0,0,1),p,0.)
        b=profile_rider_pose((0,0,0),(0,0,0,1),p,math.tau*.34*2.75)
        for key in ('left_foot','right_foot'):
            for x,y in zip(a['contacts_enu_m'][key],b['contacts_enu_m'][key]):self.assertAlmostEqual(x,y,places=12)
        self.assertAlmostEqual(a['contacts_enu_m']['left_foot'][1],.145)
        self.assertAlmostEqual(a['contacts_enu_m']['right_foot'][1],-.145)
        self.assertAlmostEqual(a['crank_phase_rad'],.413)

    def test_rigid_world_attachment_and_determinism(self):
        p=profile();q=(0.,0.,math.sin(math.pi/4),math.cos(math.pi/4))
        local=profile_rider_pose((0,0,0),(0,0,0,1),p,.2)
        world=profile_rider_pose((10,20,2),q,p,.2)
        self.assertEqual(world,profile_rider_pose((10,20,2),q,p,.2))
        for name,(x,y,z)in local['contacts_enu_m'].items():
            actual=world['contacts_enu_m'][name]
            for a,b in zip(actual,(10-y,20+x,2+z)):self.assertAlmostEqual(a,b,places=12)

    def test_invalid_contacts_and_unreachable_body_reject(self):
        for key,value in [('pedal_half_spacing_m',float('nan')),('initial_crank_phase_rad',10.),('wheel_turns_per_crank_turn',0.)]:
            p=profile();p['anchors'][key]=value
            with self.assertRaises(ValueError):validate_profile(p)
        p=profile();p['anchors']['left_grip'][1]=-.2
        with self.assertRaises(ValueError):validate_profile(p)
        p=profile();p['anchors']['seat'][2]=1.5
        with self.assertRaises(ValueError):profile_rider_pose((0,0,0),(0,0,0,1),p,0.,body=Body(stature_m=1.4))


if __name__=='__main__':unittest.main()
