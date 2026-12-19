import copy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from coastal_optical_replay import validate_samples


class CoastalOpticalReadbackTests(unittest.TestCase):
    def setUp(self):
        self.samples = [dict(frame="0", temporal_sample="0", time_s="0.00390625")]
        self.proof = dict(version=1, sample_readback_audit=True, macro_slope_scale=0, diagnostic_normal_control=True,
                          materials=[dict(id="core_runtime", macro_slope_scale_readback=0)])
        self.line = "TRUTHTRACKS_COASTAL_OPTICAL_SAMPLE frame=0 sample=0 time=0.003906250000 material=core_runtime macro_scale=0 clock=0.003906250000"

    def test_changed_scalar_and_clock_are_rejected(self):
        self.assertTrue(validate_samples(self.line, self.proof, self.samples)["passed"])
        for altered in [self.line.replace("macro_scale=0", "macro_scale=1"), self.line.replace("clock=0.003906250000", "clock=0.1")]:
            with self.assertRaises(AssertionError):validate_samples(altered, self.proof, self.samples)

    def test_missing_duplicate_and_wrong_material_are_rejected(self):
        for altered in ["", self.line + "\n" + self.line, self.line.replace("core_runtime", "core_native")]:
            with self.assertRaises(AssertionError):validate_samples(altered, self.proof, self.samples)

    def test_falsely_physical_diagnostic_metadata_is_rejected(self):
        proof = copy.deepcopy(self.proof);proof["diagnostic_normal_control"] = False
        with self.assertRaises(AssertionError):validate_samples(self.line, proof, self.samples)


if __name__ == "__main__":unittest.main()
