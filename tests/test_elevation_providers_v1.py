"""Offline tests for the open elevation registry (tools/elevation_providers.py, tools/location_elevation_v1.py)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import elevation_providers as ep  # noqa: E402
import location_elevation_v1 as le  # noqa: E402
from prepare_location import preparation_steps  # noqa: E402


class Registry(unittest.TestCase):
    def setUp(self):
        self.reg = ep.load_registry()

    def test_licences_and_rejections(self):
        ok = self.reg['accepted_licence_families']
        for p in self.reg['providers']:
            if p['status'] == 'active':
                self.assertIn(p['licence_family'], ok, p['id'])
                self.assertTrue(p['licence_url'].startswith('http') and p.get('licence_evidence'), p['id'])
                self.assertIn('datum', p['vertical'])
        fab = next(p for p in self.reg['providers'] if p['id'] == 'fabdem')
        self.assertEqual(fab['status'], 'rejected'); self.assertNotIn(fab['licence_family'], ok)

    def test_selection_by_coverage_only(self):
        nl = [p['id'] for p in ep.candidates([5.82, 50.86, 5.83, 50.87], self.reg)]
        self.assertEqual(nl[0], 'pdok_nl_ahn')
        self.assertEqual(ep.candidates([57.52, 22.92, 57.53, 22.93], self.reg), [])  # no regional DTM -> baseline kept
        us = [p['id'] for p in ep.candidates([-105.27, 40.01, -105.26, 40.02], self.reg)]
        self.assertNotIn('usgs_3dep_opr', us)  # opt-in only
        self.assertIn('usgs_3dep_opr', [p['id'] for p in ep.candidates([-105.27, 40.01, -105.26, 40.02], self.reg, opt_in=('us_opr',))])
        fr = [p['id'] for p in ep.candidates([2.34, 48.85, 2.35, 48.86], self.reg)]
        self.assertEqual(fr[:2], ['ign_fr_lidarhd_mnt', 'ign_fr_rgealti'])  # finest first

    def test_geoid_grids_registered_for_every_converted_datum(self):
        for p in self.reg['providers']:
            g = (p.get('vertical') or {}).get('geoid')
            if g:
                self.assertIn(g, self.reg['geoid_grids'])
                self.assertTrue(self.reg['geoid_grids'][g]['url'].startswith('https://cdn.proj.org/'))


class Fill(unittest.TestCase):
    def test_push_pull_reproduces_plane(self):
        y, x = np.mgrid[0:64, 0:80].astype(float); plane = 0.3 * x - 0.2 * y + 5
        valid = np.ones_like(plane, bool); valid[20:30, 30:45] = False
        est = ep.push_pull(plane, valid)
        self.assertLess(np.abs(est[~valid] - plane[~valid]).max(), 1.5)

    def test_fill_gaps_small_vs_large(self):
        h = np.full((100, 100), 10.0); valid = np.ones_like(h, bool)
        valid[10:14, 10:14] = False      # 16 px -> small (DTM interpolation)
        valid[50:100, 50:100] = False    # 2500 px -> large (baseline guided)
        base = np.full_like(h, 8.0)
        out, q, rec = ep.fill_gaps(np.where(valid, h, np.nan), valid, base, pixel_area_m2=1.0, small_area_m2=100)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(q[11, 11], 128); self.assertEqual(q[80, 80], 64); self.assertEqual(q[0, 0], 255)
        self.assertAlmostEqual(out[11, 11], 10.0, places=3)
        self.assertAlmostEqual(out[90, 90], 10.0, delta=0.5)  # baseline + residual (+2 m) = DTM level

    def test_native_mosaic_round_trip(self):
        bbox = [5.82, 50.86, 5.83, 50.865]
        m = ep.NativeMosaic('EPSG:28992', bbox, 1.0)
        m.values[:] = 42.0
        out, valid, method = m.to_grid(bbox, 50, 40)
        self.assertTrue(valid.all()); self.assertAlmostEqual(float(out.mean()), 42.0, places=4)


class Location(unittest.TestCase):
    def test_regional_profiles_kept(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 's.json'
            p.write_text(json.dumps({'origin': {'latitude': 46.5, 'longitude': 8.0}, 'terrain': {}, 'raster_profile': {'id': 'swiss_open'}}))
            r = le.prepare(p)
            self.assertEqual(r['status'], 'kept')
            self.assertEqual(json.loads(p.read_text())['location_elevation_v1']['status'], 'kept')

    def test_refuses_after_dependents(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 's.json'
            p.write_text(json.dumps({'origin': {'latitude': 52.0, 'longitude': 5.0}, 'terrain': {}, 'raster_profile': {'id': 'global_baseline'},
                                     'terrain_grading': {}}))
            with self.assertRaises(ValueError):
                le.prepare(p)

    def test_step_order(self):
        args = SimpleNamespace(name='x', latitude=52.0, longitude=5.0, radius=400, cache_gib=2, context_radius_km=10, feature_radius_km=2,
                               tree_spacing=12, quality='native', image_size=1024, utc='2025-07-01T00:00:00Z', utc_explicit=True,
                               legacy_acquisition=False, building_diversity=False, generated_lakebeds=False, wet_banks=False)
        names = [c[0] for _, c in preparation_steps(args, Path('s.json'), Path('c.json'))]
        i = names.index('location_elevation_v1.py')
        self.assertGreater(i, names.index('location_imagery_v1.py'))
        for later in ('enrich_geography.py', 'generate_water_surfaces.py', 'prepare_inland_water_v2.py', 'grade_roads.py',
                      'generate_building_details.py', 'prepare_surroundings_v2.py'):
            self.assertLess(i, names.index(later), later)


if __name__ == '__main__':
    unittest.main()
