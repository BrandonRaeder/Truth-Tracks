"""Synthetic tests for tools/surface_classes.py (no network, no scene files)."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import surface_classes as sc  # noqa: E402
from ground_imagery_transients import transient_mask, SHADOW, VEHICLE  # noqa: E402

C = sc.C


def features_from_rgb(rgb, **kw):
    return sc.imagery_features(np.asarray(rgb, np.float32), 1.0, **kw)


def patch(shape, colour):
    a = np.zeros(shape + (3,), np.float32)
    a[:] = colour
    return a


class WeightTests(unittest.TestCase):
    def test_soft_weights_sum_255_on_land_zero_excluded(self):
        rng = np.random.default_rng(1)
        labels = rng.integers(0, sc.N_CLASSES, (64, 64)).astype(np.uint8)
        labels[10:20, 10:20] = sc.EXCLUDED
        w = sc.soft_weights(labels, 1.2)
        total = w.sum(-1, dtype=np.int32)
        land = labels != sc.EXCLUDED
        self.assertTrue((total[land] == 255).all())
        self.assertTrue((total[~land] == 0).all())

    def test_soft_edges_one_to_two_pixels(self):
        labels = np.zeros((20, 40), np.uint8)
        labels[:, 20:] = C['sand']
        w = sc.soft_weights(labels, 1.2)
        row = w[10, :, C['grass']].astype(int)
        self.assertEqual(row[5], 255)
        self.assertEqual(row[35], 0)
        transition = np.nonzero((row > 5) & (row < 250))[0]
        self.assertTrue(2 <= len(transition) <= 6, transition)

    def test_pack_order(self):
        labels = np.full((4, 4), C['crop_bare'], np.uint8)
        packs = sc.pack_weights(sc.soft_weights(labels))
        self.assertEqual(len(packs), 4)
        self.assertTrue((packs[3][..., 1] == 255).all())  # weights3.G = crop_bare
        self.assertEqual(sc.PACKING['weights2']['a'], 'mud_wetland')

    def test_fractions(self):
        labels = np.zeros((10, 10), np.uint8)
        labels[:, 5:] = C['rock']
        f, land = sc.class_fractions(sc.soft_weights(labels, 0.5))
        self.assertAlmostEqual(f['grass'] + f['rock'], 1.0, places=3)
        self.assertEqual(land, 1.0)


class TransientTests(unittest.TestCase):
    def test_flagged_pixels_take_neighbour_class(self):
        labels = np.full((30, 30), C['asphalt'], np.uint8)
        labels[12:15, 12:15] = C['paving']  # 'car' misread
        flagged = np.zeros_like(labels, bool)
        flagged[12:15, 12:15] = True
        out = sc.fill_flagged(labels, flagged)
        self.assertTrue((out == C['asphalt']).all())

    def test_far_flagged_pixels_use_prior(self):
        labels = np.full((60, 60), C['soil'], np.uint8)
        flagged = np.zeros_like(labels, bool)
        flagged[:, 10:] = True
        prior = np.full_like(labels, C['grass'])
        out = sc.fill_flagged(labels, flagged, prior, max_dist_px=5)
        self.assertEqual(out[30, 12], C['soil'])
        self.assertEqual(out[30, 50], C['grass'])

    def test_keep_mask_not_replaced(self):
        labels = np.full((10, 10), C['grass'], np.uint8)
        labels[5, 5] = C['asphalt']
        flagged = np.zeros_like(labels, bool)
        flagged[5, 5] = True
        keep = flagged.copy()
        self.assertEqual(sc.fill_flagged(labels, flagged, keep=keep)[5, 5], C['asphalt'])

    def test_tint_excludes_transients(self):
        # paved lot with a dark-blue shadow and a red car: tint must ignore both
        rgb = patch((60, 60), (150, 145, 135))
        rgb[20:30, 20:30] = (20, 30, 45)        # baked shadow
        rgb[40:43, 40:46] = (220, 30, 30)       # vehicle
        flags = transient_mask(rgb.astype(np.uint8))
        self.assertTrue((flags[25, 25] & SHADOW) and (flags[41, 42] & VEHICLE))
        labels = np.full((60, 60), C['concrete'], np.uint8)
        w = sc.soft_weights(labels)
        clean = sc.clean_mask(flags, np.zeros((60, 60), bool))
        lin = sc.srgb_to_linear(rgb / 255)
        tint, calib, f, _ = sc.build_tint(lin, w, labels, clean, 1.0, sigma_m=5, tint_spacing_m=1.0)
        for y, x in ((25, 25), (41, 42)):
            a, b = tint[y, x, :3].astype(int), tint[5, 5, :3].astype(int)
            self.assertLess(np.abs(a - b).max(), 4)  # no shadow/car imprint
        self.assertAlmostEqual(calib['concrete']['target_albedo'], 0.30)
        self.assertLess(tint[25, 25, 3], tint[5, 5, 3])  # lower confidence where evidence was removed


class CalibrationTests(unittest.TestCase):
    def test_class_median_maps_to_target_and_keeps_hue(self):
        rgb = np.concatenate([patch((40, 40), (200, 120, 60)), patch((40, 40), (60, 60, 60))], axis=1)  # red soil | asphalt
        labels = np.zeros((40, 80), np.uint8)
        labels[:, :40] = C['soil']
        labels[:, 40:] = C['asphalt']
        w = sc.soft_weights(labels)
        lin = sc.srgb_to_linear(rgb / 255)
        tint, calib, _, _ = sc.build_tint(lin, w, labels, np.ones((40, 80), bool), 1.0, sigma_m=3, tint_spacing_m=1.0)
        t_lin = sc.srgb_to_linear(tint[..., :3] / 255.0)
        y_asphalt = sc.luminance(t_lin[20, 70][None])[0]
        # Gains are compressed (eeae723: imagery colour dominates), so the class median moves only part-way to the
        # 0.08 target albedo: obs * (target / obs) ** 0.6, staying between the imagery and the target.
        y_obs = float(sc.luminance(sc.srgb_to_linear(np.array([[60, 60, 60]]) / 255))[0])
        self.assertAlmostEqual(float(y_asphalt), y_obs * (0.08 / y_obs) ** 0.6, delta=0.005)
        self.assertTrue(y_obs < y_asphalt < 0.08)
        soil = t_lin[20, 10]
        self.assertGreater(soil[0], soil[1])
        self.assertGreater(soil[1], soil[2])  # reddish hue kept
        y_soil = sc.luminance(soil[None])[0]
        lo, hi = sc.TARGET_ALBEDO['soil'][1:]
        self.assertTrue(lo - 0.01 <= y_soil <= hi + 0.01)
        self.assertGreater(tint[20, 10, 3], 200)  # confident

    def test_relative_brightness_target(self):
        self.assertGreater(sc.target_albedo('soil', 0.5), sc.target_albedo('soil', 0.05))
        self.assertEqual(sc.target_albedo('asphalt', 0.9), 0.08)
        self.assertLessEqual(sc.target_albedo('soil', 10), 0.26)


class BiomeTests(unittest.TestCase):
    def test_koppen_rules(self):
        cases = [(8.5, 20, 1, {10: .9}, 'tropical_rainforest'), (-24.7, 575, 4, {60: .99}, 'arid_desert'),
                 (78.2, 9, 29, {60: .5, 100: .05}, 'arctic_tundra'), (28.27, 3682, 4, {60: .98}, 'alpine'),
                 (47.6, 5, 9, {50: .4, 10: .2}, 'temperate'), (38.0, 100, 8, {20: .5}, 'mediterranean'),
                 (-1.3, 1671, 12, {50: .4}, 'tropical_savanna'), (64.0, 200, 27, {10: .7}, 'boreal')]
        for lat, elev, code, wc, want in cases:
            got = sc.classify_biome(lat, elev, code, wc, 0.4)
            self.assertEqual(got['id'], want, (lat, code, got))
            self.assertTrue(0 < got['confidence'] <= 1 and got['reasons'])

    def test_wetland_cover_wins(self):
        self.assertEqual(sc.classify_biome(25.9, 2, 3, {90: .6, 30: .3}, 0.6)['id'], 'wetland')

    def test_fallback_without_koppen_or_worldcover(self):
        got = sc.classify_biome(-2.0, 50, None, None, None)
        self.assertIn(got['id'], ('tropical_rainforest', 'tropical_savanna'))
        self.assertEqual(sc.classify_biome(70.0, 10, None, None, None)['id'], 'arctic_tundra')
        self.assertTrue(any('fallback' in r for r in got['reasons']))


class ClassificationTests(unittest.TestCase):
    def base(self, rgb, **extra):
        F = {'excluded': np.zeros(rgb.shape[:2], bool)}
        F.update(features_from_rgb(rgb))
        F.update(extra)
        return F

    def test_green_dry_bare_without_nir_or_worldcover(self):
        rgb = np.concatenate([patch((20, 20), (70, 120, 50)), patch((20, 20), (185, 170, 120)),
                              patch((20, 20), (120, 95, 75))], axis=1)
        lab = sc.classify_pixels(self.base(rgb), 'temperate')
        self.assertEqual(lab[10, 10], C['grass'])
        self.assertEqual(lab[10, 30], C['dry_grass'])
        self.assertEqual(lab[10, 50], C['soil'])

    def test_nir_overrides_rgb(self):
        rgb = patch((10, 10), (110, 105, 90))  # grey-ish in RGB
        red = np.full((10, 10), 60.0)
        nir = np.full((10, 10), 180.0)  # strongly vegetated in NIR
        F = {'excluded': np.zeros((10, 10), bool)}
        F.update(features_from_rgb(rgb, red=red, nir=nir))
        lab = sc.classify_pixels(F, 'temperate')
        self.assertIn(lab[5, 5], (C['grass'], C['dry_grass']))

    def test_mapped_road_and_exclusion(self):
        rgb = patch((10, 10), (70, 120, 50))
        oc = np.zeros((10, 10), np.uint8)
        oc[:, 4] = C['paving'] + 1
        ex = np.zeros((10, 10), bool)
        ex[0, 0] = True
        F = self.base(rgb, osm_class=oc)
        F['excluded'] = ex
        lab = sc.classify_pixels(F, 'temperate')
        self.assertEqual(lab[5, 4], C['paving'])
        self.assertEqual(lab[0, 0], sc.EXCLUDED)

    def test_desert_sand_and_steep_rock(self):
        rgb = patch((10, 20), (215, 150, 95))
        slope = np.zeros((10, 20), np.float32)
        slope[:, 10:] = 45
        lab = sc.classify_pixels(self.base(rgb, wc=np.full((10, 20), 60, np.uint8), slope=slope), 'arid_desert')
        self.assertEqual(lab[5, 2], C['sand'])
        self.assertEqual(lab[5, 15], C['rock'])

    def test_snow_needs_support_beyond_brightness(self):
        rgb = patch((10, 10), (240, 246, 252))
        wc70 = np.full((10, 10), 70, np.uint8)
        self.assertEqual(sc.classify_pixels(self.base(rgb, wc=wc70), 'temperate')[5, 5], C['snow_ice'])
        # coarse (Sentinel-like) imagery, arctic, no WorldCover/SCL snow -> not snow (cloud suspect)
        self.assertNotEqual(sc.classify_pixels(self.base(rgb), 'arctic_tundra')[5, 5], C['snow_ice'])
        # fine imagery above the treeline supports snow
        hi = self.base(rgb, elev=np.full((10, 10), 3000, np.float32), treeline_m=2000, fine_imagery=True)
        self.assertEqual(sc.classify_pixels(hi, 'alpine')[5, 5], C['snow_ice'])
        # warm pale pumice at the same elevation is not snow
        pumice = self.base(patch((10, 10), (235, 225, 205)), elev=np.full((10, 10), 3000, np.float32),
                           treeline_m=2000, fine_imagery=True)
        self.assertNotEqual(sc.classify_pixels(pumice, 'alpine')[5, 5], C['snow_ice'])
        # white urban roofs/concrete never become snow
        urban = self.base(rgb, wc=np.full((10, 10), 50, np.uint8))
        self.assertNotEqual(sc.classify_pixels(urban, 'temperate')[5, 5], C['snow_ice'])

    def test_prior_only_fallback_without_imagery(self):
        wc = np.array([[10, 30, 50, 60, 70, 90, 40, 0]], np.uint8)
        F = {'excluded': np.zeros(wc.shape, bool), 'wc': wc}
        lab = sc.classify_pixels(F, 'temperate')
        self.assertEqual([sc.CLASSES[v] for v in lab[0]],
                         ['forest_floor', 'grass', 'concrete', 'soil', 'snow_ice', 'mud_wetland', 'crop_green', 'soil'])
        # nothing at all: still a valid, all-land soil label
        lab = sc.classify_pixels({'excluded': np.zeros((3, 3), bool)}, 'temperate')
        self.assertTrue((lab == C['soil']).all())

    def test_landuse_crop_green_vs_bare_and_special(self):
        rgb = np.concatenate([patch((10, 10), (70, 130, 50)), patch((10, 10), (130, 100, 80))], axis=1)
        lu = np.full((10, 20), sc.LU_CROP, np.uint8)
        lu[:3, :3] = sc.LU_SPECIAL
        lab = sc.classify_pixels(self.base(rgb, landuse=lu), 'temperate')
        self.assertEqual(lab[5, 5], C['crop_green'])
        self.assertEqual(lab[5, 15], C['crop_bare'])
        self.assertEqual(lab[1, 1], C['special'])


class VolcanicTests(unittest.TestCase):
    def test_dark_rock_is_volcanic_bright_is_not(self):
        f = {'rock': 0.6, 'gravel': 0.1}
        self.assertTrue(sc.volcanic_flag(f, 0.07, 0.03)[0])
        self.assertTrue(sc.volcanic_flag(f, 0.12, 0.12)[0])  # dark reddish scoria
        self.assertFalse(sc.volcanic_flag(f, 0.30, 0.02)[0])  # granite
        self.assertFalse(sc.volcanic_flag({'rock': 0.05}, 0.05, 0.0)[0])  # too little rock


class TagTests(unittest.TestCase):
    def test_road_surfaces(self):
        self.assertEqual(sc.road_class({'highway': 'residential'}), 'asphalt')
        self.assertEqual(sc.road_class({'highway': 'residential', 'surface': 'concrete:plates'}), 'concrete')
        self.assertEqual(sc.road_class({'highway': 'footway', 'surface': 'paving_stones'}), 'paving')
        self.assertEqual(sc.road_class({'highway': 'footway', 'surface:colour': 'red'}), 'paving')
        self.assertEqual(sc.road_class({'highway': 'track', 'tracktype': 'grade2'}), 'gravel')

    def test_landcover_rules(self):
        self.assertEqual(sc.landcover_rule({'landuse': 'farmland', 'crop': 'rice'})[3], 'paddy')
        self.assertEqual(sc.landcover_rule({'landuse': 'vineyard'})[2], sc.LU_SPECIAL)
        self.assertEqual(sc.landcover_rule({'natural': 'water'})[0], 'EXCLUDE')
        self.assertEqual(sc.landcover_rule({'amenity': 'parking', 'surface': 'gravel'})[0], 'gravel')
        self.assertEqual(sc.landcover_rule({'landuse': 'meadow', 'meadow': 'pasture'})[2], sc.LU_PASTURE)
        for name, fb in sc.SPECIAL_FALLBACK.items():
            self.assertIn(fb, sc.CLASSES)


class LandUseAuxTests(unittest.TestCase):
    def test_row_direction_from_stripes(self):
        h = w = 80
        yy, xx = np.mgrid[0:h, 0:w]
        for deg in (0, 45, 90, 135):
            t = np.radians(deg)
            # rows along direction t (east=x, north=-row): intensity varies across rows
            across = -np.sin(t) * xx + np.cos(t) * (-yy)
            Y = (0.15 + 0.05 * np.sin(2 * np.pi * across / 4.0)).astype(np.float32)
            ids = np.ones((h, w), np.int32)
            angle, coh = sc.row_direction(Y, ids, 1.0)
            err = abs(((angle[40, 40] - deg) + 90) % 180 - 90)
            self.assertLess(err, 6, (deg, angle[40, 40]))
            self.assertGreater(coh[40, 40], 0.5)

    def test_season_hemispheres(self):
        self.assertEqual(sc.season_state(7, 42, 'temperate')[0], 'green')
        self.assertEqual(sc.season_state(1, -35, 'temperate')[0], 'green')
        self.assertEqual(sc.season_state(10, 42, 'temperate')[0], 'harvested')

    def test_aux_channels(self):
        labels = np.full((30, 30), C['grass'], np.uint8)
        labels[:, :15] = C['crop_green']
        F = features_from_rgb(patch((30, 30), (70, 130, 50)))
        aux, stats = sc.build_aux(labels, F, None, 1.0, 'green')
        self.assertTrue((aux[:, 20, 1] == 0).all())
        self.assertTrue((aux[:, 5, 1] > 0).all())
        self.assertEqual(int(aux[5, 5, 2]), sc.CROP_STATE['green'])
        self.assertEqual(stats['fields'], 1)


class RowGateTests(unittest.TestCase):
    def test_rows_only_on_explicit_cropland(self):
        h = w = 60
        yy, xx = np.mgrid[0:h, 0:w]
        Y = (0.15 + 0.05 * np.sin(2 * np.pi * xx / 4.0)).astype(np.float32)
        F = {'Y': Y, 'lush': np.ones((h, w), bool), 'sparse': np.zeros((h, w), bool), 'vegp': np.ones((h, w), np.float32)}
        labels = np.full((h, w), C['crop_green'], np.uint8)
        labels[:, 30:] = C['pasture']
        row_ok = np.zeros((h, w), bool)
        aux, _ = sc.build_aux(labels, F, None, 1.0, 'green', row_ok=row_ok)  # WorldCover-only crop
        self.assertEqual(int(aux[..., 3].max()), 0)
        row_ok[:, :30] = True  # explicit OSM/CDL cropland
        aux, _ = sc.build_aux(labels, F, None, 1.0, 'green', row_ok=row_ok)
        self.assertGreater(int(aux[30, 10, 3]), 100)
        self.assertEqual(int(aux[:, 30:, 3].max()), 0)  # pasture never rowed


class OsmFirstTests(unittest.TestCase):
    def test_segment_filter_never_crosses_edges(self):
        x = np.zeros((20, 40, 1), np.float32)
        x[:, 20:] = 1.0
        seg = np.zeros((20, 40), np.int64)
        seg[:, 20:] = 1
        y = sc.segment_filter(x, seg, 8.0)
        self.assertTrue(np.allclose(y[:, :20], 0) and np.allclose(y[:, 20:], 1))
        y2 = sc.segment_filter(x, np.zeros((20, 40), np.int64), 8.0)  # no edge: blends
        self.assertTrue(0.05 < y2[10, 19, 0] < 0.95)

    def test_polygon_family_constraint(self):
        labels = np.full((10, 10), C['grass'], np.uint8)
        labels[2, 2] = C['asphalt']   # unrelated -> category default
        labels[3, 3] = C['dry_grass']  # related variant -> kept
        ids = np.ones((10, 10), np.int32)
        cats = np.array([sc.EXCLUDED, C['grass']], np.uint8)
        out = sc.constrain_to_polygons(labels, ids, cats)
        self.assertEqual(out[2, 2], C['grass'])
        self.assertEqual(out[3, 3], C['dry_grass'])

    def test_segmented_weights_smooth_inside_crisp_at_edge(self):
        rng = np.random.default_rng(0)
        labels = np.where(rng.random((40, 40)) < 0.3, C['dry_grass'], C['grass']).astype(np.uint8)  # speckled field
        labels[:, 30:] = C['asphalt']
        seg = np.where(np.arange(40)[None, :] < 30, 1, 2_000_000 + C['asphalt']).repeat(40, 0).astype(np.int64)
        poly = np.zeros((40, 40), bool)
        poly[:, :30] = True
        w = sc.soft_weights_segmented(labels, seg, poly, sigma_poly_px=4.0)
        self.assertTrue((w.sum(-1, dtype=np.int32) == 255).all())
        inner = w[5:35, 5:25, C['grass']].astype(float)
        self.assertLess(inner.std(), 40)          # no salt-and-pepper (soft blend)
        self.assertEqual(int(w[:, 29, C['asphalt']].max()), 0)  # crisp road edge
        self.assertEqual(int(w[:, 30, C['asphalt']].min()), 255)

    def test_polygon_tint_coherent_with_natural_variation(self):
        rng = np.random.default_rng(3)
        rgb = np.clip(rng.normal((110, 140, 70), 25, (60, 60, 3)), 0, 255)
        rgb[:, 40:] = (60, 60, 62)
        labels = np.full((60, 60), C['grass'], np.uint8)
        labels[:, 40:] = C['asphalt']
        seg = np.where(np.arange(60)[None, :] < 40, 1, 2).repeat(60, 0).astype(np.int64)
        poly = seg == 1
        w = sc.soft_weights_segmented(labels, seg, poly, 4.0)
        lin = sc.srgb_to_linear(rgb / 255)
        tint, calib, f, raw = sc.build_tint(lin, w, labels, np.ones((60, 60), bool), 1.0, seg=seg, poly_mask=poly,
                                            tint_spacing_m=1.0)
        inside = tint[5:55, 5:35, :3].astype(float)
        self.assertLess(inside.std(axis=(0, 1)).max(), raw[5:55, 5:35, :3].astype(float).std(axis=(0, 1)).max())
        self.assertLess(inside.std(axis=(0, 1)).max(), 6)
        self.assertGreater(abs(int(tint[30, 39, 1]) - int(tint[30, 40, 1])), 20)  # sharp edge kept at road


class OverrideFlattenTests(unittest.TestCase):
    def test_grass_polygon_that_is_bare_sand_is_overridden(self):
        ids = np.zeros((20, 40), np.int32)
        ids[:, :20] = 1
        ids[:, 20:] = 2
        cats = np.array([sc.EXCLUDED, C['grass'], C['sand']], np.uint8)
        vegp = np.zeros((20, 40), np.float32)
        vegp[:, 20:] = 0.9  # 'sand' polygon is clearly green
        Y = np.full((20, 40), 0.35, np.float32)
        warm = np.full((20, 40), 0.08, np.float32)
        new, rec = sc.polygon_overrides(ids, cats, np.ones((20, 40), bool), vegp, Y, warm)
        self.assertEqual(new[1], C['sand'])
        self.assertEqual(new[2], C['grass'])
        self.assertEqual(len(rec), 2)
        # genuinely green grass polygon is kept
        new2, rec2 = sc.polygon_overrides(ids, np.array([sc.EXCLUDED, C['grass'], C['grass']], np.uint8),
                                          np.ones((20, 40), bool), np.full((20, 40), 0.9, np.float32), Y, warm)
        self.assertEqual(rec2, [])

    def test_flatten_removes_bump_keeps_slope_and_bounds(self):
        yy, xx = np.mgrid[0:80, 0:80].astype(float)
        h = 0.05 * xx  # 5% real slope
        h[35:45, 35:45] += 4.0  # rubble mound under a plaza
        paved = np.zeros((80, 80), bool)
        paved[20:60, 20:60] = True
        new, alpha, d = sc.flatten_paved_heights(h, paved, np.zeros((80, 80), bool), 1.0)
        self.assertLessEqual(np.abs(d).max(), 2.5 + 1e-9)
        self.assertAlmostEqual(new[40, 40], 0.05 * 40 + 1.5, delta=0.2)  # 4 m bump cut by the 2.5 m bound
        self.assertAlmostEqual(new[25, 25], h[25, 25], delta=0.05)    # planar slope preserved
        self.assertTrue((d[:, :15] == 0).all())                        # outside paving untouched
        keep = np.ones((80, 80), bool)
        self.assertEqual(np.abs(sc.flatten_paved_heights(h, paved, keep, 1.0)[2]).max(), 0)


class SnapTests(unittest.TestCase):
    def test_coarse_categories_snap_to_imagery_edge(self):
        # imagery edge at column 23; coarse 10-px categorical edge at column 20
        guide = np.zeros((40, 40), np.float32)
        guide[:, 23:] = 1.0
        codes = np.zeros((40, 40), np.uint8)
        codes[:, 20:] = 5
        out = sc.snap_categorical(codes, guide, 8.0, 0.6)
        self.assertTrue((out[:, 24:] == 5).all())
        self.assertTrue((out[:, :22] == 0).all())
        self.assertGreater(int((out[:, 20:23] == 0).sum()), 60)  # moved toward the imagery edge

    def test_categorical_fields(self):
        codes = np.zeros((20, 20), np.int32)
        codes[:, 10:] = 1
        ids, fc = sc.categorical_fields(codes, np.ones((20, 20), bool), min_px=10)
        self.assertEqual(len(fc), 3)
        self.assertNotEqual(ids[0, 0], ids[0, 19])


class GridTests(unittest.TestCase):
    def test_grid_and_resample_orientation(self):
        ext = {'west_m': -10, 'east_m': 10, 'south_m': -5, 'north_m': 5}
        g = sc.make_grid(ext, 1.0)
        self.assertEqual((g['width'], g['height']), (20, 10))
        src = np.zeros((10, 20), np.float32)
        src[0, :] = 1  # north row
        out = sc.resample_to_grid(src, ext, g, order=0)
        self.assertTrue((out[0] == 1).all() and (out[-1] == 0).all())
        self.assertLessEqual(sc.make_grid({'west_m': 0, 'east_m': 10000, 'south_m': 0, 'north_m': 10}, 0.5)['width'], 4096)


if __name__ == '__main__':
    unittest.main()
