import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from validate_tracks import validate

COLUMNS=['frame','time_s','target_id','class','east_m','north_m','up_m','velocity_east_mps','velocity_north_mps','velocity_up_mps','observed_east_m','observed_north_m','observed_up_m']

class EnvironmentOnlyTests(unittest.TestCase):
    def fixture(self,root):
        m={'status':'complete','duration_s':.2,'sample_hz':30,'target_count':0,'road_target_count':0,
           'position_noise_sigma_m':1,'actual_frames':6,'recording_content':'environment_only'}
        (root/'manifest.json').write_text(json.dumps(m));(root/'tracks.csv').write_text(','.join(COLUMNS)+'\n');return m

    def test_zero_targets_requires_explicit_valid_schema_and_timeline(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.fixture(p);r=validate(p)
            self.assertTrue(r['passed']);self.assertEqual(r['frames'],6);self.assertEqual(r['rows'],0);self.assertIsNone(r['samples_per_target'])
            self.assertIsNone(r['noise_sigma_measured_m']);self.assertIsNone(r['max_displacement_per_frame_m'])

    def test_missing_or_corrupt_empty_schema_is_not_a_valid_run(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.fixture(p)
            for text in ('','wrong,header\n',','.join(COLUMNS[:-1])+'\n'):
                (p/'tracks.csv').write_text(text);self.assertFalse(validate(p)['passed'])

    def test_missing_provenance_or_incomplete_timeline_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for key,value in [('recording_content',None),('actual_frames',None),('actual_frames',5),('status','partial')]:
                m=self.fixture(p)
                if value is None:m.pop(key)
                else:m[key]=value
                (p/'manifest.json').write_text(json.dumps(m));self.assertFalse(validate(p)['passed'])

    def test_empty_output_cannot_hide_requested_vehicles(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m=self.fixture(p);m['target_count']=1;m['recording_content']='actors_and_environment'
            (p/'manifest.json').write_text(json.dumps(m));self.assertFalse(validate(p)['passed'])

if __name__=='__main__':unittest.main()
