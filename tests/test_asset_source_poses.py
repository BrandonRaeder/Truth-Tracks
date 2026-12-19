import copy
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from asset_source_poses import source_poses, component_frame


class SourcePoseTests(unittest.TestCase):
    def operation(self):
        return dict(objects=['Blade','Hub'],pivot_source=[2,3,1],axis_source=[0,0,1],
                    angle_deg=-90,translation_source=[-.5,.75,0],basis='Reviewed synthetic shaft placement')

    def test_rotation_moves_the_whole_rotor_and_shaft_without_changing_length(self):
        poses,_=source_poses(dict(source_poses=[self.operation()]),['Blade','Hub','Body'])
        p=np.array([2,4,1,1]);q=poses['Blade']@p
        np.testing.assert_allclose(q,[2.5,3.75,1,1],atol=1e-12)
        pivot,axis=component_frame(dict(objects=['Blade','Hub'],motion='rotor',pivot_source=[2,3,1],axis_source=[0,1,0]),poses)
        np.testing.assert_allclose(pivot,[1.5,3.75,1],atol=1e-12)
        np.testing.assert_allclose(axis,[1,0,0],atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(q[:3]-pivot),1)

    def test_oblique_rotation_preserves_distances_volume_and_orientation(self):
        op=self.operation();op.update(axis_source=[1,2,3],angle_deg=73)
        poses,_=source_poses(dict(source_poses=[op]),['Blade','Hub'])
        matrix=poses['Blade'];rng=np.random.default_rng(240);p=rng.normal(size=(50,3))
        q=p@matrix[:3,:3].T+matrix[:3,3]
        np.testing.assert_allclose(np.linalg.norm(p[1:]-p[0],axis=1),np.linalg.norm(q[1:]-q[0],axis=1),atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(matrix[:3,:3]),1)

    def test_partial_or_differently_posed_rotors_are_rejected(self):
        rotor=dict(objects=['Blade','Hub'],motion='rotor',pivot_source=[2,3,1],axis_source=[0,1,0])
        op=self.operation();op['objects']=['Blade']
        poses,_=source_poses(dict(source_poses=[op]),rotor['objects'])
        with self.assertRaises(ValueError):component_frame(rotor,poses)
        other=self.operation();other.update(objects=['Hub'],angle_deg=30)
        poses,_=source_poses(dict(source_poses=[op,other]),rotor['objects'])
        with self.assertRaises(ValueError):component_frame(rotor,poses)

    def test_pose_requires_a_reviewed_source_axis_for_rotors(self):
        poses,_=source_poses(dict(source_poses=[self.operation()]),['Blade','Hub'])
        rotor=dict(objects=['Blade','Hub'],motion='rotor',pivot_source=[2,3,1])
        with self.assertRaises(ValueError):component_frame(rotor,poses)
        rotor['axis_source']=[True,0,0]
        with self.assertRaises(ValueError):component_frame(rotor,poses)

    def test_invalid_or_ambiguous_operations_stop_before_geometry_is_modified(self):
        for changes in [dict(objects=['Missing']),dict(objects=['Blade','Blade']),dict(axis_source=[0,0,0]),dict(angle_deg=float('nan')),dict(angle_deg=True),dict(scale=[1,1,-1]),dict(basis=''),dict(pivot_source=[1,2])]:
            op=self.operation();op.update(changes)
            with self.subTest(changes=changes),self.assertRaises(ValueError):source_poses(dict(source_poses=[op]),['Blade','Hub'])
        with self.assertRaises(ValueError):source_poses(dict(source_poses=[self.operation(),self.operation()]),['Blade','Hub'])

    def test_static_parts_can_pose_independently_but_an_explicit_pivot_cannot_be_ambiguous(self):
        op=self.operation();op['objects']=['Cover'];poses,_=source_poses(dict(source_poses=[op]),['Cover','Body'])
        self.assertEqual(component_frame(dict(objects=['Cover','Body']),poses),(None,None))
        with self.assertRaises(ValueError):component_frame(dict(objects=['Cover','Body'],pivot_source=[0,0,0]),poses)
        self.assertEqual(source_poses({},['Body']),({},[]))


if __name__=='__main__':unittest.main()
