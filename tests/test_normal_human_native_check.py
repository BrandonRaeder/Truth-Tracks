"""Original focused corruption cases for ordered native skeletal audit logs."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_normal_human_native_run import check_samples


class NormalHumanNativeChecks(unittest.TestCase):
    def setUp(self):
        self.clip=dict(duration_s=.1,actors=[dict(id='a'),dict(id='b')])
        self.export=dict(actual_frames=2,temporal_samples=2,frame_rate_hz=24,exposure_s=1/48)
        self.ready='\n'.join('TRUTHTRACKS_HUMAN_SKELETAL_READY id='+a+' bones=19 reference_error_m=0.000001' for a in ('a','b'))
        self.lines=[]
        for frame in range(2):
            for sample in range(2):
                t=frame/24+(sample+.5)*(1/48)/2
                for actor in ('a','b'):
                    self.lines.append(f'TRUTHTRACKS_HUMAN_SKIN_SAMPLE frame={frame} sample={sample} time={t:.9f} actual={t:.9f} id={actor} max_bone_head_error_m=1e-7 passed=1')

    def text(self,lines):return self.ready+'\n'+'\n'.join(lines)

    def test_exact_sample_coverage_and_decimal_clock(self):
        result=check_samples(self.text(self.lines),self.clip,self.export)
        self.assertEqual(result['native_skin_samples'],8)
        self.assertLess(result['maximum_shutter_clock_rounding_error_s'],5.1e-10)

    def test_corrupted_coverage_order_clock_and_error_refuse(self):
        mutations=[self.lines[:-1],
            [self.lines[0].replace('id=a','id=b'),*self.lines[1:]],
            [self.lines[0].replace('actual=0.005208333','actual=0.015208333'),*self.lines[1:]],
            [self.lines[0].replace('error_m=1e-7','error_m=0.001'),*self.lines[1:]]]
        for lines in mutations:
            with self.subTest(lines=lines[:1]):
                with self.assertRaises(ValueError):check_samples(self.text(lines),self.clip,self.export)

    def test_wrong_reference_skeleton_refuses(self):
        with self.assertRaises(ValueError):check_samples(self.text(self.lines).replace('bones=19','bones=20'),self.clip,self.export)


if __name__=='__main__':unittest.main()
