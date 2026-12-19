import csv
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from validate_tracks import validate_poses

class PoseExportTests(unittest.TestCase):
    def fixture(self,folder,**changes):
        row={'frame':'0','time_s':'0.000000000','target_id':'vehicle_0000','east_m':'1','north_m':'2','up_m':'3','qx':'0','qy':'0','qz':'0','qw':'1','contact_valid':'1'}
        row.update({f'{kind}_{wheel}_{unit}':'0' for kind,unit in (('travel','m'),('gap','m'),('spin','rad')) for wheel in ('fl','fr','rr','rl')})
        row.update(steer_fl_rad='0',steer_fr_rad='0')
        track=row.copy();row.update(changes)
        with (folder/'vehicle_poses.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=row);writer.writeheader();writer.writerow(row)
        return {'vehicle_pose_file':'vehicle_poses.csv','wheel_support_audit':{'samples':1,'invalid_samples':0}},[track]

    def test_missing_articulated_output_is_not_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);manifest,tracks=self.fixture(folder);(folder/'vehicle_poses.csv').unlink()
            self.assertIn('Missing vehicle pose output',validate_poses(folder,manifest,tracks))

    def test_origin_and_orientation_must_agree_with_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            manifest,tracks=self.fixture(folder);self.assertEqual(validate_poses(folder,manifest,tracks),[])
            manifest,tracks=self.fixture(folder,up_m='3.01');self.assertTrue(validate_poses(folder,manifest,tracks))
            manifest,tracks=self.fixture(folder,qw='2');self.assertTrue(validate_poses(folder,manifest,tracks))

    def test_contact_failure_cannot_disappear_from_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);manifest,tracks=self.fixture(folder,contact_valid='0')
            self.assertTrue(validate_poses(folder,manifest,tracks))
            manifest['wheel_support_audit']['invalid_samples']=1
            # A diagnostic run can be a complete artifact while failing physics.
            self.assertEqual(validate_poses(folder,manifest,tracks),[])
