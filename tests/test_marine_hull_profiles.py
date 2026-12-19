"""Focused geometry/provenance checks; no renderer or named-vessel calibration."""
import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from marine_hull_profiles import ROOT, make_proxy, load_proxy, write_proxy
from hydrodynamic_hull import load_hull
from spectral_seakeeping import PressureHull, pressure_load


class MarineHullProfiles(unittest.TestCase):
    def test_size_and_displacement_across_fleet(self):
        for length, beam, draft, cb in [(4.5, 1.4, .16, .4), (17.6, 5., 1.5, .5),
                                        (61.9, 9.5, 2.74, .58), (316.992, 40.8432, 11.2776, .7)]:
            with self.subTest(length=length):
                hull = make_proxy(length, beam, draft, block_coefficient=cb)
                vertices = np.asarray(hull['vertices_m'])
                self.assertTrue(np.allclose(np.ptp(vertices, axis=0)[:2], [length, beam], atol=1e-10))
                self.assertEqual(vertices[:, 2].min(), -draft)
                force, moment = pressure_load(vertices[np.asarray(hull['triangles'])], np.zeros(3))
                self.assertLess(np.linalg.norm(force[:2]), force[2]*1e-12)
                self.assertLess(np.linalg.norm(moment), force[2]*length*1e-12)
                self.assertAlmostEqual(force[2]/(1025*9.80665), hull['proxy_definition']['triangulated_displacement_m3'], delta=force[2]*1e-12)
                self.assertLess(hull['proxy_definition']['tessellation_displacement_relative_error'], .025)

    def test_same_geometry_integration_preserves_size_dependence(self):
        # Actual wet-pressure integration on two scaled hulls, not imposed sine bobbing.
        small = PressureHull(make_proxy(8., 2.8, .6, block_coefficient=.5))
        large = PressureHull(make_proxy(80., 28., 6., block_coefficient=.5))
        self.assertTrue((small.omega > 0).all()); self.assertTrue((large.omega > 0).all())
        self.assertTrue(np.allclose(large.mass/small.mass, 1000, rtol=1e-9))
        self.assertTrue(np.allclose(large.omega/small.omega, 1/math.sqrt(10), rtol=1e-5))

    def test_rejects_unsupported_or_nonfinite_inputs(self):
        for override in [dict(length_m=float('nan')), dict(draft_m=0), dict(beam_m=20),
                         dict(block_coefficient=.99), dict(longitudinal_panels=True), dict(freeboard_m=float('inf')),
                         dict(cg_z_over_draft=-.91),dict(cg_z_over_draft=.51),dict(cg_z_over_draft=float('nan')),dict(cg_z_over_draft=True)]:
            values = dict(length_m=8, beam_m=2.5, draft_m=.7)
            values.update(override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                make_proxy(**values)

    def test_opt_in_provenance_and_tamper_rejection(self):
        base = ROOT/'Saved/Diagnostics'; base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='marine_proxy_test_', dir=base) as directory:
            out = Path(directory)/'hull.json'
            source = ROOT/'data/assets/vehicles/original_fleet/Workboat.fbx'
            args = ('TestProxy', source, out, dict(length_m=8, beam_m=2.5, draft_m=.7))
            with self.assertRaises(ValueError):
                write_proxy(*args)
            write_proxy(*args, accept_scenario_proxy=True)
            with self.assertRaises(FileExistsError):
                write_proxy(*args, accept_scenario_proxy=True)
            with self.assertRaises(ValueError):
                load_proxy(out)
            saved = load_proxy(out, allow_scenario_proxy=True)
            self.assertEqual(saved['geometry_match'], 'parametric_scenario_proxy')
            for field in ('vertices_m', 'scenario_loading'):
                bad = copy.deepcopy(saved)
                if field == 'vertices_m': bad[field][0][0] += .01
                else: bad[field]['modal_damping_ratio'] = .05
                out.write_text(json.dumps(bad), encoding='utf-8')
                with self.subTest(field=field), self.assertRaises(ValueError):
                    load_proxy(out, allow_scenario_proxy=True)

    def test_explicit_low_cg_surface_proxy_is_stable_and_original_loading_unchanged(self):
        dimensions=dict(length_m=146.3,beam_m=18.2,draft_m=9.5,block_coefficient=.72)
        with self.assertRaisesRegex(ValueError,'unstable'):PressureHull(make_proxy(**dimensions),spacing=3.)
        hull=PressureHull(make_proxy(**dimensions,cg_z_over_draft=-.5),spacing=3.)
        self.assertAlmostEqual(hull.cg[2],-4.75);self.assertTrue((hull.omega>0).all())
        exact=load_hull('Workboat');exact['scenario_loading']={'cg_z_over_draft':-.5}
        original=PressureHull(exact)
        self.assertAlmostEqual(original.cg[2],.1*exact['draft_m'])

    def test_exact_original_loader_still_excludes_unverified_art(self):
        for model in ('Workboat', 'CargoShip'):
            exact = load_hull(model)
            self.assertNotEqual(exact.get('geometry_match'), 'parametric_scenario_proxy')
        with self.assertRaises(ValueError):
            load_hull('BlendSwap_Nimitz')


if __name__ == '__main__':
    unittest.main()
