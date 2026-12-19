"""Original MIT: reject corrupt road pose/track bindings across vehicle classes."""
import csv,hashlib,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tools'))
import validate_image_dataset as checker
FIELDS='frame time_s target_id model_id east_m north_m up_m qx qy qz qw road_support_valid sampled_plane_residual_m'.split()

class RoadReference(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=HERE);self.folder=Path(self.tmp.name);self.truth=[];self.pose=[]
  for frame in range(2):
   for index,kind in enumerate(('car','bus','truck','van','ground_vehicle')):
    identity='v'+str(index)
    row=dict(frame=str(frame),time_s=str(frame/30),target_id=identity,model_id='m'+str(index),east_m=str(index),north_m='0',up_m='0',qx='0',qy='0',qz='0',qw='1',road_support_valid='1',sampled_plane_residual_m='.001')
    self.pose.append(row);self.truth.append({**row,'class':kind,'velocity_east_mps':'0','velocity_north_mps':'0','velocity_up_mps':'0'})
  catalog={'models':{'m'+str(index):{'vehicle_class':kind} for index,kind in enumerate(('car','bus','truck','van','ground_vehicle'))}}
  path=self.folder/'catalog.json';path.write_text(json.dumps(catalog))
  self.manifest={'duration_s':2/30,'sample_hz':30,'ground_vehicle_assets':{'catalog_file':'catalog.json','catalog_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}}
 def tearDown(self):
  assert self.folder.resolve().is_relative_to(HERE.resolve());self.tmp.cleanup()
 def write(self,name,data):
  with (self.folder/name).open('w',newline='') as stream:
   writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(data)
 def check(self):return checker.road_reference(self.folder,self.manifest,self.truth,5)
 def test_mixed_writers_cover_all_classes(self):
  self.write('vehicle_poses.csv',[r for r in self.pose if r['target_id']=='v0'])
  self.write('ground_vehicle_poses.csv',[r for r in reversed(self.pose) if r['target_id']!='v0'])
  self.assertEqual(set(self.check()),{'v0','v1','v2','v3','v4'})
 def test_missing_pose_frame_rejected(self):
  self.write('ground_vehicle_poses.csv',self.pose[:-1])
  with self.assertRaisesRegex(AssertionError,'Every road'):self.check()
 def test_duplicate_cross_file_binding_rejected(self):
  self.write('ground_vehicle_poses.csv',self.pose);self.write('vehicle_poses.csv',self.pose[:1])
  with self.assertRaisesRegex(AssertionError,'Duplicate road pose'):self.check()
 def test_catalog_class_mismatch_rejected(self):
  self.write('ground_vehicle_poses.csv',self.pose);self.truth[1]['class']='car'
  with self.assertRaisesRegex(AssertionError,'Ground class differs'):self.check()
 def test_missing_truth_frame_rejected(self):
  self.write('ground_vehicle_poses.csv',self.pose);self.truth.pop()
  with self.assertRaisesRegex(AssertionError,'Incomplete road truth'):self.check()
 def test_unsupported_body_rejected(self):
  self.pose[1]['road_support_valid']='0';self.write('ground_vehicle_poses.csv',self.pose)
  with self.assertRaisesRegex(AssertionError,'valid sampled support'):self.check()

if __name__=='__main__':unittest.main()
