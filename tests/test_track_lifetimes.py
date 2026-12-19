import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from validate_tracks import validate


class LifetimeTests(unittest.TestCase):
    def fixture(self,root,frames):
        manifest={'status':'complete','duration_s':.2,'sample_hz':30,'target_count':2,'position_noise_sigma_m':0,'actual_frames':6,'target_lifetime_model':'source_intervals','target_intervals':{'vehicle_0000':[[1/30,2/30],[4/30,5/30]],'vehicle_0001':[[.21,.3]]}}
        (root/'manifest.json').write_text(json.dumps(manifest))
        columns=['frame','time_s','target_id','class','east_m','north_m','up_m','velocity_east_mps','velocity_north_mps','velocity_up_mps','observed_east_m','observed_north_m','observed_up_m']
        with (root/'tracks.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(columns)
            for i in frames:writer.writerow([i,i/30,'vehicle_0000','car',i,0,0,30,0,0,i,0,0])

    def test_birth_gap_and_unused_requested_vehicle(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,[1,2,4,5]);self.assertTrue(validate(root)['passed'])

    def test_missing_visible_frame_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,[1,4,5]);self.assertFalse(validate(root)['passed'])

    def test_row_in_absent_interval_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,[1,2,3,4,5]);self.assertFalse(validate(root)['passed'])
