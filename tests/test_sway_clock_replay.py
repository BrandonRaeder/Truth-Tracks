import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from sway_clock_replay import validate

def fixture(fixed=None):
    samples=[dict(frame=0,temporal_sample=i,time_s=.001+i*.002) for i in range(2)]
    rows=[];previous=0.
    for sample in samples:
        current=sample['time_s'] if fixed is None else fixed
        if fixed is not None:previous=fixed
        rows += [f"TRUTHTRACKS_SHRUB_SAMPLE frame=0 sample={sample['temporal_sample']} current={current:.9f} previous={previous:.9f}",
                 f"TRUTHTRACKS_SWAY_MATERIAL_SAMPLE frame=0 sample={sample['temporal_sample']} materials=4 pine=4 current_error=0.000000000 previous_error=0.000000000 strength_error=0.000000000 missing=0"]
        previous=current
    return '\n'.join(rows),samples

class SwayClockTests(unittest.TestCase):
    def test_continuous_previous_sample_and_repeated_run_history(self):
        text,samples=fixture();self.assertTrue(validate(text+'\n'+text,[samples,samples],None,4)['passed'])
    def test_fixed_clock_and_missing_pine_or_parameter_are_distinguished(self):
        text,samples=fixture(1.25);self.assertTrue(validate(text,[samples],1.25,4)['passed'])
        for broken in [text.replace('pine=4','pine=0'),text.replace('missing=0','missing=1'),text.replace('strength_error=0.000000000','strength_error=1.000000000')]:
            with self.subTest(broken=broken),self.assertRaises(AssertionError):validate(broken,[samples],1.25,4)
    def test_missing_duplicate_wrong_time_and_history_fail(self):
        text,samples=fixture()
        for broken in ['\n'.join(text.splitlines()[:-1]),text+'\n'+text,text.replace('previous=0.001000000','previous=0.000000000'),text.replace('current=0.003000000','current=0.004000000')]:
            with self.subTest(broken=broken),self.assertRaises(AssertionError):validate(broken,[samples],None,4)

if __name__=='__main__':unittest.main()
