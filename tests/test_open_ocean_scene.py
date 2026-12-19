"""Original MIT open-ocean contract tests; no UE/network/Blender execution."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from prepare_open_ocean import context_mesh, etopo_tile, geographic_nodes, prepare, validate
from grade_roads import render_terrain


class OpenOceanSceneTests(unittest.TestCase):
    def test_location_and_tile_selection_are_generic(self):
        self.assertEqual(etopo_tile(47.5, -126), 'ETOPO_2022_v1_15s_N60W135_surface.tif')
        self.assertEqual(etopo_tile(-20, 151), 'ETOPO_2022_v1_15s_S15E150_surface.tif')
        lat, lon = geographic_nodes(10, 179.999, 1000, 17)
        self.assertLess(lon.min(), -179)
        self.assertGreater(lon.max(), 179)
        self.assertTrue(np.all(np.diff(lat[:, 0]) < 0))

    def test_invalid_domain_fails_before_writing(self):
        for value in (float('nan'), float('inf'), 86):
            with self.assertRaises(ValueError):
                validate(value, 0, 4000, 2000, 40000, 65, 32)
        with self.assertRaises(ValueError):
            validate(0, 0, 10000, 2000, 40000, 65, 8)

    def test_parametric_context_is_wound_up_and_has_exact_flat_seam(self):
        vertices, faces = context_mesh(4000, 10000, 12)
        tri = vertices[faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.assertTrue(np.all(cross[:, 2] > 0))
        at_seam = np.max(np.abs(vertices[:, :2]), axis=1) == 4000
        self.assertTrue(np.all(vertices[at_seam, 2] == 0))
        self.assertLess(vertices[:, 2].min(), 0)
        self.assertTrue(np.all(np.max(np.abs(tri[:, :, :2]), axis=2) >= 4000))

    def test_source_raster_navigation_and_runtime_scene_agree(self):
        scene = prepare('open_ocean_unit_fixture', -20, 151, radius=500, depth=1500,
                        mode='prescribed', context_radius=2000, grid=17, water_step=64)
        self.assertFalse(scene['roads'] or scene['buildings'] or scene['coast']['land_polygons'])
        # Native scene validation treats every present vegetation layer as an
        # object with an instances array. Omit empty optional land layers so
        # none can accidentally take an incompatible array representation.
        self.assertNotIn('vegetation', scene)
        native_schema = (ROOT / 'Source/TruthTracks/TruthSceneValidation.h').read_text()
        self.assertIn('TryGetObjectField(TEXT("vegetation"),O)', native_schema)
        self.assertIn('TryGetArrayField(TEXT("instances"),Instances)', native_schema)
        self.assertEqual(scene['terrain_bathymetry']['source']['source_status'], 'prescribed_unmeasured')
        raster = ROOT / scene['terrain_bathymetry']['file']
        self.assertEqual(hashlib.sha256(raster.read_bytes()).hexdigest(), scene['terrain_bathymetry']['sha256'])
        with np.load(raster) as packed:
            self.assertTrue(np.all(packed['navd88_m'] == -1500))
            np.testing.assert_array_equal(packed['navd88_m'].ravel(), render_terrain(scene)['heights_m'])
        v = np.asarray(scene['water_surfaces']['vertices'])
        f = np.asarray(scene['water_surfaces']['triangles']).reshape(-1, 3)
        t = v[f]
        self.assertTrue(np.all(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2] > 0))
        for kind, item in scene['surroundings']['meshes'].items():
            data = (ROOT / item['file']).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), item['sha256'])
            magic, version, vertices, indices = struct.unpack('<4sIII', data[:16])
            self.assertEqual((magic, version), (b'TTC1', 1))
            self.assertEqual(len(data), 16 + vertices * 16 + indices * 4)
            if kind in ('land', 'seabed'):
                self.assertEqual((vertices, indices), (0, 0))
        # Existing fleet navigation itself verifies the derived terrain/raster
        # maximum and every hull-clearance test. No fake navigable land holes.
        from prepare_fleet import NavigableWater
        nav = NavigableWater(scene, 0)
        nav.for_hull(15)
        self.assertTrue(nav.safe(np.asarray([[0., 0.]]), 100).all())
        self.assertFalse(nav.safe(np.asarray([[499., 499.]]), 100).any())


if __name__ == '__main__':
    unittest.main()
