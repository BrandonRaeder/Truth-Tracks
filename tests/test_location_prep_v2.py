"""Location preparation v2: imagery/season step order, BOA encoding, tiled OSM budget, water v2, validator versions."""
import hashlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from prepare_location import preparation_steps  # noqa: E402
import sentinel_season_v2 as s2  # noqa: E402
import osm_tiled_overpass_v1 as tiled  # noqa: E402
import prepare_inland_water_v2 as water  # noqa: E402


def args(**kw):
    base = dict(name='t', latitude=20.2, longitude=105.9, radius=600, cache_gib=2, context_radius_km=10, feature_radius_km=3,
                quality='native', tree_spacing=12, utc='2026-07-15T12:00:00Z', utc_explicit=True, image_size=1024,
                generated_lakebeds=False, wet_banks=False, horizon_radius_km=0)
    base.update(kw)
    return SimpleNamespace(**base)


class StepOrder(unittest.TestCase):
    def names(self, **kw):
        return [c for _, c in preparation_steps(args(**kw), Path('s.json'), Path('c.json'))]

    def test_imagery_before_every_imagery_bound_dependent(self):
        commands = self.names(); names = [c[0] for c in commands]
        i = names.index('location_imagery_v1.py')
        self.assertLess(names.index('prepare_global_rasters.py'), i)
        for dependent in ('inland_water_appearance.py', 'prepare_surface_mask.py', 'generate_rocks.py', 'generate_outcrops.py',
                          'generate_shore_outcrops.py', 'prepare_surroundings_v2.py', 'prepare_context_features_v2.py',
                          'prepare_forest_grass.py', 'prepare_context_ground.py'):
            self.assertLess(i, names.index(dependent), dependent)
        self.assertIn('--utc', commands[i])
        self.assertNotIn('--utc', self.names(utc_explicit=False)[i])

    def test_water_v2_before_grading_and_legacy_reproduces_v1(self):
        names = [c[0] for c in self.names()]
        self.assertLess(names.index('prepare_inland_water_v2.py'), names.index('grade_roads.py'))
        self.assertNotIn('prepare_inland_water.py', names)
        legacy = [c[0] for c in self.names(legacy_acquisition=True)]
        for old in ('prepare_inland_water.py', 'prepare_surroundings.py', 'prepare_context_features.py'):
            self.assertIn(old, legacy)
        self.assertNotIn('location_imagery_v1.py', legacy)
        self.assertLess(legacy.index('grade_roads.py'), legacy.index('prepare_inland_water.py'))

    def test_diversity_flags_reach_v2_context_features(self):
        commands = self.names(building_diversity=True, building_seed=7)
        c = next(c for c in commands if c[0] == 'prepare_context_features_v2.py')
        self.assertIn('--building-diversity', c)


class BoaEncoding(unittest.TestCase):
    def test_round_trip_and_no_clipping(self):
        r = np.linspace(0, 1.1, 50)  # 8-bit resolves reflectance to ~0.7 (snow compresses into the shoulder)
        enc = s2.boa_encode(r)
        self.assertTrue(np.all(np.diff(enc) > 0), 'strictly monotonic (bright deserts stay distinct)')
        self.assertLess(enc.max(), 255)
        keep = r <= 0.7
        np.testing.assert_allclose(s2.boa_reflectance(np.round(enc))[keep], r[keep], atol=0.02)

    def test_tci_default_request_unchanged(self):
        import inspect
        self.assertEqual(inspect.signature(s2.mosaic).parameters['product'].default, 'tci')


class TiledBudget(unittest.TestCase):
    def test_fit_radius_shrinks_to_budget(self):
        lat, lon = 35.0, 135.0; rows = []
        for i in range(40000):
            d = (i % 200) * 15.0  # metres east, up to ~3 km
            rows.append({'type': 'way', 'id': i, 'tags': {'building': 'yes'},
                         'geometry': [{'lat': lat, 'lon': lon + d / (111000 * np.cos(np.radians(lat)))}] * 5})
        fitted, count = tiled.fit_radius(rows, lat, lon, 3000)
        self.assertLess(fitted, 3000); self.assertGreaterEqual(fitted, 1000)
        self.assertLessEqual(count, tiled.MAX_STRUCTURES)
        self.assertEqual(tiled.fit_radius(rows[:100], lat, lon, 3000)[0], 3000)


class WaterV2(unittest.TestCase):
    def terrain(self, n=21, spacing=30.0, z=None):
        half = spacing * (n - 1) / 2
        heights = np.zeros((n, n)) if z is None else z
        return {'width': n, 'height': n, 'west_m': -half, 'east_m': half, 'south_m': -half, 'north_m': half,
                'heights_m': heights.ravel().tolist()}

    def test_partial_relation_is_clipped_and_classified_by_observed_water(self):
        origin = {'latitude': 0.0, 'longitude': 0.0}
        deg = 1 / 111000
        # Shoreline way crossing the scene west-east at y = -50 m; the lake (water) is north of it. Other members absent.
        shore = {'type': 'way', 'id': 1, 'geometry': [{'lat': -50 * deg, 'lon': x * deg} for x in (-500, 0, 500)]}
        rel = {'type': 'relation', 'id': 9, 'tags': {'natural': 'water', 'water': 'lake'},
               'members': [{'type': 'way', 'ref': 1, 'role': 'outer'}, {'type': 'way', 'ref': 2, 'role': 'outer'}]}

        class Cover:
            ok = True

            def share(self, polygon):
                return 1.0 if polygon.centroid.y > -50 else 0.0
        domain = shapely.box(-300, -300, 300, 300)
        regions, skipped = water.regions_v2({'elements': [shore, rel]}, origin, domain, Cover())
        self.assertEqual(len(regions), 1, skipped)
        ident, poly, tags, kind, assembly = regions[0]
        self.assertEqual(assembly['assembly'], 'clipped_to_scene_bounds')
        self.assertAlmostEqual(poly.area, 600 * 350, delta=600)

    def test_small_pond_on_coarse_dem_gets_osm_level_and_carved_nodes(self):
        z = np.full((21, 21), 10.0); z[9:12, 9:12] = 10.5  # coarse DSM without a basin
        scene = {'terrain': self.terrain(z=z), 'origin': {'latitude': 0.0, 'longitude': 0.0}, 'buildings': [], 'roads': [],
                 'source': {'raw_sha256': 'x'}}
        deg = 1 / 111000
        ring = [(-45, -45), (45, -45), (45, 45), (-45, 45), (-45, -45)]
        pond = {'type': 'way', 'id': 5, 'tags': {'natural': 'water', 'water': 'pond'},
                'geometry': [{'lat': y * deg, 'lon': x * deg} for x, y in ring]}
        layer = water.prepare(scene, {'elements': [pond]}, water.WaterCover(None))
        self.assertTrue(layer['bodies'], layer['skipped'])
        for body in layer['bodies']:  # planar terraces (native validator: one plane per body)
            self.assertTrue(body['id'].startswith('osm_way_5'))
            self.assertEqual(body['surface_model'], 'osm_shore_level_v2')
            self.assertEqual(len({v[2] for v in body['vertices']}), 1)
        self.assertGreater(layer['terrain_carve']['changed_nodes'], 0)
        heights = np.asarray(scene['terrain']['heights_m']).reshape(21, 21)
        self.assertLess(heights[10, 10], 10.0)
        self.assertEqual(layer['source_dem_sha256'], hashlib.sha256(heights.astype('<f8').tobytes()).hexdigest())
        for body in layer['bodies']:
            zs = np.asarray(body['vertices'])[:, 2]
            tz = water.triangle_heights(scene['terrain'], np.asarray(body['vertices'])[:, :2])
            self.assertGreater(float((zs > tz).mean()), 0.5, 'carved bed keeps most of the pond visible')


class SurroundingsVersions(unittest.TestCase):
    def test_v1_locked_and_v2_named(self):
        v2 = (ROOT / 'tools/prepare_surroundings_v2.py').read_text(encoding='utf-8')
        self.assertIn("'generator':'tools/prepare_surroundings_v2.py'", v2)
        self.assertIn("coast_path.read_bytes().decode('utf-8')", v2)
        validator = (ROOT / 'tools/validate_surroundings.py').read_text(encoding='utf-8')
        self.assertIn("spec['source'].get('generator','tools/prepare_surroundings.py')", validator)


if __name__ == '__main__':
    unittest.main()
