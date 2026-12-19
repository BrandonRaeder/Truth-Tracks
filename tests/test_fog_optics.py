from pathlib import Path
import hashlib
import json
import math
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from fog_optics import (MOR_OPTICAL_DEPTH, extinction_at_height, optical_depth,
                        transmittance, ue_component_mapping, validate_probe)


class FogLayerReferenceTests(unittest.TestCase):
    def test_mor_is_five_percent_at_reference_and_scales_with_height(self):
        self.assertAlmostEqual(transmittance(2000, 1300, 700, 1300, 1300, 2000), .05, places=14)
        local_range = 2000*math.e
        self.assertAlmostEqual(transmittance(2000, 1300, 700, 2000, 2000, local_range), .05, places=14)
        self.assertAlmostEqual(extinction_at_height(2000, 1300, 700, 2000), MOR_OPTICAL_DEPTH/2000/math.e)

    def test_sloped_ray_matches_independent_numerical_quadrature_and_reverses(self):
        heights = np.linspace(140., 2850., 100001)
        distance = 5100.
        reference = np.trapezoid(MOR_OPTICAL_DEPTH/1700*np.exp(-(heights-850.)/730.), dx=distance/100000)
        result = optical_depth(1700, 850, 730, 140, 2850, distance)
        self.assertAlmostEqual(result, reference, delta=2.e-9)
        self.assertAlmostEqual(result, optical_depth(1700, 850, 730, 2850, 140, distance), places=13)

    def test_horizontal_limit_handles_tiny_height_change_without_cancellation(self):
        for delta in (0., 1.e-11, -1.e-11):
            self.assertAlmostEqual(optical_depth(1000, 100, 1000, 100, 100+delta, 1000), MOR_OPTICAL_DEPTH, places=12)
        self.assertEqual(optical_depth(1000, 100, 1000, 100, 100, 0), 0.)

    def test_source_derived_volume_and_analytic_coefficients_agree(self):
        mapping = ue_component_mapping(2000, 1000)
        analytic_beta = .1*math.log(2.)**2*mapping["component_density"]
        volume_beta = .05*mapping["component_density"]*mapping["matched_volumetric_extinction_scale"]
        self.assertAlmostEqual(analytic_beta, MOR_OPTICAL_DEPTH/2000, places=15)
        self.assertAlmostEqual(analytic_beta, volume_beta, places=15)
        self.assertIn("actual HDR", mapping["status"])

    def test_invalid_quantities_are_not_silently_clamped(self):
        for args in ((0, 0, 1, 0, 0, 1), (1, 0, -1, 0, 0, 1), (1, 0, 1, 0, 0, -1), (1, math.nan, 1, 0, 0, 1)):
            with self.assertRaises(ValueError):
                optical_depth(*args)


class NativeHdrVerifierTests(unittest.TestCase):
    """Synthetic fixtures exercise the verifier; they are not native calibration evidence."""
    def setUp(self):
        temporary_parent = Path(__file__).resolve().parents[1]/"Saved"/"Diagnostics"
        temporary_parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temporary_parent)
        self.root = Path(self.temp.name)
        self.report_path = self.root/"probe.json"
        self.hdr_dir = self.root/"probe"
        self.hdr_dir.mkdir()
        names = ("r.VolumetricFog", "r.VolumetricFog.TemporalReprojection", "r.VolumetricFog.Jitter",
                 "r.VolumetricFog.GridPixelSize", "r.VolumetricFog.GridSizeZ")
        self.report = dict(version=1, passed=True, error="", optical_range_5_percent_m=2000.,
                           reference_altitude_asl_m=100., e_folding_height_m=1000.,
                           fog_component_properties_restored=True, console_variables_restored=True,
                           console_variables=[dict(name=n, original=1, restored=1, original_flags=0,
                                                   restored_flags=0, matches_original=True) for n in names], cases=[])
        for h in (0., 500.):
            for d in (100., 500., 900., 1500., 3000.):
                expected = math.exp(-MOR_OPTICAL_DEPTH/2000*math.exp(-h/1000)*d)
                off = np.ones((128, 128, 4), dtype="<f4")
                on = off.copy();on[..., :3] = expected
                name = f"h{h:g}_d{d:g}"
                self.report["cases"].append(dict(distance_m=d, height_above_reference_m=h,
                    off_linear_rgb_mean=1., on_linear_rgb_mean=float(on[0, 0, 0]),
                    measured_transmittance=float(on[0, 0, 0]), expected_transmittance=expected,
                    off_hdr=self.write_hdr(name+"_off.f32", off), on_hdr=self.write_hdr(name+"_on.f32", on)))

    def tearDown(self):
        self.temp.cleanup()

    def write_hdr(self, name, pixels):
        data = b"TTHDR001"+struct.pack("<II", 128, 128)+pixels.tobytes()
        (self.hdr_dir/name).write_bytes(data)
        return dict(file=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def verify(self):
        self.report_path.write_text(json.dumps(self.report), encoding="utf-8")
        return validate_probe(self.report_path)

    def test_independent_binary_readback_accepts_correct_near_and_far_attenuation(self):
        result = self.verify()
        self.assertTrue(result["passed"], result["failures"])
        self.assertEqual(len(result["cases"]), 10)

    def test_native_pass_flag_cannot_hide_wrong_extinction(self):
        record = self.report["cases"][0]["on_hdr"]
        on = np.ones((128, 128, 4), dtype="<f4")
        self.report["cases"][0]["on_hdr"] = self.write_hdr(record["file"], on)
        self.assertFalse(self.verify()["passed"])

    def test_binary_corruption_and_forged_summary_are_rejected(self):
        self.report["cases"][1]["measured_transmittance"] = .9
        self.assertFalse(self.verify()["passed"])
        self.report["cases"][1]["measured_transmittance"] = self.report["cases"][1]["on_linear_rgb_mean"]
        path = self.hdr_dir/self.report["cases"][2]["on_hdr"]["file"]
        data = bytearray(path.read_bytes());data[400] ^= 1;path.write_bytes(data)
        self.assertFalse(self.verify()["passed"])

    def test_missing_cases_and_unrestored_state_are_rejected(self):
        self.report["cases"].pop()
        self.assertFalse(self.verify()["passed"])
        self.report["console_variables"][0]["restored_flags"] = 0x0e000000
        result = self.verify()
        self.assertTrue(any("state mismatch" in e for e in result["failures"]))

    def test_paths_cannot_read_outside_native_probe_directory(self):
        self.report["cases"][0]["on_hdr"]["file"] = "../outside.f32"
        self.assertFalse(self.verify()["passed"])


if __name__ == "__main__":
    unittest.main()
