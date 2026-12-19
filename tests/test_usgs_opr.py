"""Offline tests for tools/usgs_opr.py using small synthetic GeoTIFFs (no network)."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import rasterio
from rasterio.crs import CRS as RioCRS
from rasterio.transform import from_origin
from pyproj import CRS, Transformer
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import usgs_opr as opr
from download_cache import DownloadCache

BASE = 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/OPR/Projects/P1/W1/TIFF/'
NODATA = -999999.0


def write_tile(path, values, crs, west, north, size, nodata=NODATA, point=False, tiled=False):
    profile = dict(driver='GTiff', width=values.shape[1], height=values.shape[0], count=1, dtype='float32',
                   crs=RioCRS.from_user_input(crs), transform=from_origin(west, north, size, size), nodata=nodata)
    if tiled:profile.update(tiled=True, blockxsize=64, blockysize=64, compress='lzw')
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(values.astype(np.float32), 1)
        if point:dst.update_tags(AREA_OR_POINT='Point')


class LocalBudget:
    def __init__(self, files):self.files = files;self.opened = []
    @contextlib.contextmanager
    def open(self, url):
        self.opened.append(url)
        with rasterio.open(self.files[url]) as src:yield src
    def summary(self):return {'local': True, 'opened': self.opened}


def index_row(prefix='P1/W1', gsd=0.45720091440182853, horiz='6597', vert='6360', category='Meets', end=1619222400000, wid=1):
    return {'OBJECTID': wid, 'workunit': prefix.split('/')[-1], 'workunit_id': wid, 'project': prefix.split('/')[0],
            'collect_start': 1617235200000, 'collect_end': end, 'ql': 'QL 1', 'dem_gsd_meters': gsd, 'horiz_crs': horiz,
            'vert_crs': vert, 'geoid': 'GEOID18', 'sourcedem_pub_date': 1637539200000, 'sourcedem_category': category,
            'sourcedem_link': 'https://prd-tnm.s3.amazonaws.com/index.html?prefix=StagedProducts/Elevation/OPR/Projects/' + prefix,
            'metadata_link': None}


def tnm_item(url, box):
    return {'title': url.rsplit('/', 1)[-1], 'sourceId': 'id-' + url[-8:], 'metaUrl': 'https://www.sciencebase.gov/x',
            'publicationDate': '2021-11-17', 'sizeInBytes': 1, 'downloadURL': url,
            'boundingBox': dict(zip(('minX', 'minY', 'maxX', 'maxY'), box))}


def fake_fetch(rows, items, page=None, lie_total=None):
    def fetch(url):
        if url.startswith(opr.INDEX_URL):return {'features': [{'attributes': r} for r in rows]}, {'url': url, 'sha256': 'i'}
        q = dict(p.split('=', 1) for p in url.split('?', 1)[1].split('&'))
        off, size = int(q['offset']), int(q['max'])
        return {'total': lie_total or len(items), 'items': items[off:off + size]}, {'url': url, 'sha256': 't'}
    return fetch


def wgs_box(crs, west, south, east, north):
    return list(opr.transform_bounds(crs, 'EPSG:4326', west, south, east, north))


class StatePlaneCase(unittest.TestCase):
    """Two adjacent PixelIsPoint-free ftUS tiles in EPSG:6597+6360 (King County style)."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();d = Path(self.tmp.name)
        self.crs = 'EPSG:6597+6360';self.size = 1.5
        x0, y0 = 1250700.0, 216300.0   # tile A west edge / north edge (ftUS)
        n = 200
        cols = np.arange(n);rows = np.arange(n)
        def plane(xc, yr):return 10.0 + 0.01 * xc[None, :] + 0.02 * yr[:, None]   # heights in ftUS
        self.plane_ft = lambda x, y: 10.0 + 0.01 * x + 0.02 * y
        xa = x0 + (cols + .5) * self.size;ya = y0 - (rows + .5) * self.size
        xb = xa + n * self.size
        write_tile(d / 'a.tif', plane(xa - x0, y0 - ya), self.crs, x0, y0, self.size)
        write_tile(d / 'b.tif', plane(xb - x0, y0 - ya), self.crs, x0 + n * self.size, y0, self.size)
        self.urls = [BASE + 'a.tif', BASE + 'b.tif']
        self.files = dict(zip(self.urls, [d / 'a.tif', d / 'b.tif']))
        self.x0, self.y0, self.n = x0, y0, n
        h = 'EPSG:6597'
        self.items = [tnm_item(self.urls[0], wgs_box(h, x0, y0 - n * 1.5, x0 + n * 1.5, y0)),
                      tnm_item(self.urls[1], wgs_box(h, x0 + n * 1.5, y0 - n * 1.5, x0 + 2 * n * 1.5, y0))]
        # destination grid in UTM 10N straddling the tile seam
        t = Transformer.from_crs(h, 'EPSG:32610', always_xy=True)
        cx, cy = t.transform(x0 + n * 1.5, y0 - n * 0.75)
        self.grid = opr.Grid('EPSG:32610', cx - 20, cy + 20, 0.5, 81, 81)

    def tearDown(self):self.tmp.cleanup()

    def run_acquire(self, rows=None, items=None, **kw):
        return opr.acquire(self.grid, None, budget=LocalBudget(self.files), fetch=fake_fetch(rows or [index_row()], items or self.items), **kw)

    def test_ftus_vertical_conversion_separate_from_horizontal(self):
        self.assertEqual(opr.FTUS_M, 1200 / 3937)
        heights, r = self.run_acquire()
        self.assertEqual(r['status'], 'ok', r);self.assertEqual(r['coverage_fraction'], 1.0)
        X, Y = self.grid.centres()
        xs, ys = Transformer.from_crs('EPSG:32610', 'EPSG:6597', always_xy=True).transform(X, Y)
        expected_m = self.plane_ft(np.asarray(xs) - self.x0, self.y0 - np.asarray(ys)) * 1200 / 3937
        np.testing.assert_allclose(heights, expected_m, atol=2e-4)
        src = r['sources'][0]
        self.assertAlmostEqual(src['horizontal_metres_per_unit'], 1200 / 3937, places=15)
        self.assertAlmostEqual(src['native_gsd_m'], 0.45720091440182853, places=12)
        self.assertEqual(src['vertical']['epsg'], 6360);self.assertEqual(r['vertical_datum'], opr.NAVD88)
        self.assertIn('not WGS84 ellipsoid', src['vertical']['height_type'])
        # Seam between tile pixel centres is interpolated from the aligned mosaic, and both tiles contribute.
        self.assertEqual(sorted(s['title'] for s in r['sources'] if s['contributed_pixels'] > 0), ['a.tif', 'b.tif'])

    def test_unsupported_or_mismatched_vertical_reference_holds(self):
        for vert in ('5702', '7968', '5703', 'garbage'):
            heights, r = self.run_acquire(rows=[index_row(vert=vert)])
            self.assertIn(r['status'], ('hold',), (vert, r['status']));self.assertTrue(np.isnan(heights).all())
            self.assertTrue(any(h['code'].startswith('vertical_reference') for h in r['holds']), r['holds'])
        _, r = self.run_acquire(rows=[index_row(vert=None)])   # raster's own compound vertical CRS is explicit evidence
        self.assertEqual((r['status'], r['sources'][0]['vertical']['evidence']), ('ok', 'raster_only'))

    def test_gsd_mismatch_and_quality_holds(self):
        _, r = self.run_acquire(rows=[index_row(gsd=1.0)])
        self.assertEqual(r['status'], 'hold');self.assertEqual(r['holds'][-1]['code'], 'gsd_mismatch')
        _, r = self.run_acquire(rows=[index_row(category='Does not meet')])
        self.assertEqual(r['status'], 'hold');self.assertEqual(r['holds'][0]['code'], 'source_dem_quality_not_meets')

    def test_nodata_masked_before_scaling_and_coverage_fraction(self):
        with rasterio.open(self.files[self.urls[1]], 'r+') as dst:
            v = dst.read(1);v[:, :] = NODATA;dst.write(v, 1)
        heights, r = self.run_acquire()
        self.assertEqual(r['status'], 'partial')
        self.assertTrue(0.3 < r['coverage_fraction'] < 0.7, r['coverage_fraction'])
        finite = heights[np.isfinite(heights)]
        self.assertGreater(finite.min(), 0);self.assertLess(finite.max(), 100)   # -999999*0.3048 never appears

    def test_implausible_heights_hold(self):
        with rasterio.open(self.files[self.urls[0]], 'r+') as dst:
            v = dst.read(1);v[:, 150:] = 1e7;dst.write(v, 1)
        _, r = self.run_acquire()
        self.assertTrue(any(h['code'] == 'implausible_heights' for h in r['holds']))

    def test_fallback_paths(self):
        fb_val = np.full((self.grid.height, self.grid.width), 3.0)
        compatible = lambda g, c: (fb_val, {'vertical_datum': opr.NAVD88})
        # No OPR at all -> fallback only
        h, r = opr.acquire_with_fallback(self.grid, None, fallback=compatible, budget=LocalBudget(self.files), fetch=fake_fetch([], []))
        self.assertEqual((r['status'], r['selection']), ('no_coverage', 'fallback_only'));np.testing.assert_array_equal(h, fb_val)
        # Held vertical datum -> fallback only
        h, r = opr.acquire_with_fallback(self.grid, None, fallback=compatible, budget=LocalBudget(self.files), fetch=fake_fetch([index_row(vert='5702')], self.items))
        self.assertEqual(r['selection'], 'fallback_only')
        # Partial OPR + compatible fallback fills only missing pixels; incompatible datum refuses mixing
        with rasterio.open(self.files[self.urls[1]], 'r+') as dst:
            v = dst.read(1);v[:, :] = NODATA;dst.write(v, 1)
        h, r = opr.acquire_with_fallback(self.grid, None, fallback=compatible, budget=LocalBudget(self.files), fetch=fake_fetch([index_row()], self.items))
        self.assertEqual(r['selection'], 'opr_with_fallback_fill');self.assertEqual(r['coverage_fraction'], 1.0)
        self.assertEqual(r['per_source_pixels']['opr'] + r['per_source_pixels']['fallback'], h.size)
        h, r = opr.acquire_with_fallback(self.grid, None, fallback=lambda g, c: (fb_val, {'vertical_datum': 'EGM2008'}),
                                         budget=LocalBudget(self.files), fetch=fake_fetch([index_row()], self.items))
        self.assertEqual(r['selection'], 'opr_incomplete');self.assertTrue(np.isnan(h).any())


class MetreCase(unittest.TestCase):
    def test_metre_utm_navd88_and_priority_finest_then_newest(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d);crs = 'EPSG:6342+5703'
            fine = np.full((100, 100), 1600.0);coarse = np.full((60, 60), 1500.0)
            write_tile(d / 'fine.tif', fine, crs, 480000, 4430000, 0.5)
            write_tile(d / 'coarse.tif', coarse, crs, 479980, 4430020, 1.0)
            fu = 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/OPR/Projects/C/F/TIFF/fine.tif'
            cu = 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/OPR/Projects/C/G/TIFF/coarse.tif'
            items = [tnm_item(cu, wgs_box('EPSG:6342', 479980, 4429960, 480040, 4430020)), tnm_item(fu, wgs_box('EPSG:6342', 480000, 4429950, 480050, 4430000))]
            rows = [index_row('C/G', gsd=1.0, horiz='6342', vert='5703', end=1700000000000, wid=2), index_row('C/F', gsd=0.5, horiz='6342', vert='5703', end=1500000000000, wid=3)]
            grid = opr.Grid('EPSG:6342', 479990.25, 4430010.25, 0.5, 80, 80)
            h, r = opr.acquire(grid, None, budget=LocalBudget({fu: d / 'fine.tif', cu: d / 'coarse.tif'}), fetch=fake_fetch(rows, items))
            self.assertEqual([c['workunit'] for c in r['candidate_workunits']], ['F', 'G'])   # finer GSD wins despite older date
            self.assertEqual(r['sources'][0]['vertical']['metres_per_unit'], 1.0)
            self.assertTrue(np.isclose(h[np.isfinite(h)], 1600).any() and np.isclose(h[np.isfinite(h)], 1500).any())   # coarse fills gaps only
            X, Y = grid.centres();inner = (X > 480001) & (Y < 4429999) & (Y > 4429951) & (X < 480049)
            np.testing.assert_allclose(h[inner], 1600)


class MathAndDiscovery(unittest.TestCase):
    def test_window_math_pixel_centres(self):
        t = from_origin(100, 200, 2, 2)
        c, r = opr.fractional_pixels(t, np.array([101.0, 103.0]), np.array([199.0, 195.0]))
        np.testing.assert_allclose(c, [0, 1]);np.testing.assert_allclose(r, [0, 2])
        self.assertEqual(opr.window_limits(np.array([3.2, 7.9]), np.array([0.1, 2.5]), (0, 0, 9, 9)), (2, 0, 9, 4))
        v = np.array([[0., 1.], [2., 3.]])
        np.testing.assert_allclose(opr.bilinear(v, np.array([0.5, 1.0, 1.5]), np.array([0.5, 1.0, 0.0])), [1.5, 3.0, np.nan])
        v[1, 1] = np.nan
        out = opr.bilinear(v, np.array([0.5, 0.0]), np.array([0.5, 0.0]))
        self.assertTrue(np.isnan(out[0]));self.assertEqual(out[1], 0.0)   # zero-weight NaN neighbour is ignored

    def test_pixel_is_point_georeferencing_keeps_half_cell(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'p.tif';write_tile(p, np.zeros((4, 4)), 'EPSG:6342', 1000, 2000, 1.0, point=True)
            with rasterio.open(p) as src:
                c, r = opr.fractional_pixels(src.transform, np.array([1000.5]), np.array([1999.5]))
                np.testing.assert_allclose([c[0], r[0]], [0, 0], atol=1e-9)

    def test_tnm_pagination_and_url_restrictions(self):
        items = [tnm_item(BASE + f't{i}.tif', (-1, -1, 1, 1)) for i in range(7)] + [tnm_item('https://evil.example/x.tif', (-1, -1, 1, 1))]
        caps = dict(opr.CAPS, page_size=3)
        got, ev = opr.query_tnm([-.1, -.1, .1, .1], fake_fetch([], items), caps)
        self.assertEqual(len(got), 8);self.assertEqual(len(ev), 3)
        with self.assertRaises(opr.OPRHold):opr.query_tnm([0, 0, 1, 1], fake_fetch([], items, lie_total=20), caps)
        groups, holds = opr.plan([index_row()], got, [-.1, -.1, .1, .1])
        self.assertEqual(len(groups[0]['tiles']), 7);self.assertIn('url_not_allowed', [h['code'] for h in holds])
        for bad in ('http://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/OPR/Projects/a.tif', BASE + '../x.tif', BASE + 'x.tif?y=1'):
            self.assertFalse(opr.allowed_tile_url(bad))

    def test_grid_budget(self):
        with self.assertRaises(opr.OPRHold):opr.Grid('EPSG:32610', 0, 0, 1, 3000, 10).validate()


class RangeCacheBudget(unittest.TestCase):
    """Real BoundedCOG + DownloadCache through OPRBudget with a fake 206 server."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();d = Path(self.tmp.name)
        values = np.add.outer(np.arange(256.0), np.arange(256.0)) / 10
        write_tile(d / 't.tif', values, 'EPSG:6342+5703', 480000, 4430000, 0.5, tiled=True)
        self.payload = (d / 't.tif').read_bytes();self.url = BASE + 't.tif';self.requests = 0
        self.items = [tnm_item(self.url, wgs_box('EPSG:6342', 480000, 4429872, 480128, 4430000))]
        self.rows = [index_row(gsd=0.5, horiz='6342', vert='5703')]
        self.grid = opr.Grid('EPSG:6342', 480010.25, 4429990.25, 0.5, 20, 20)
        self.cache = DownloadCache(d / 'cache', 64 * 1024**2)

    def tearDown(self):self.cache.close();self.tmp.cleanup()

    def head(self, url):return {'url': url, 'bytes': len(self.payload), 'etag': '"e1"', 'last_modified': None}

    def opener(self, request, timeout=30, status=206):
        self.requests += 1
        start, end = map(int, request.get_header('Range').split('=')[1].split('-'))
        body = self.payload[start:end + 1]
        class R(io.BytesIO):
            def __enter__(s):return s
            def __exit__(s, *a):return False
        r = R(body);r.status = status;r.headers = {'Content-Range': f'bytes {start}-{end}/{len(self.payload)}', 'ETag': '"e1"'}
        return r

    def run_once(self, caps=None, opener=None):
        caps = dict(opr.CAPS, **(caps or {}))
        budget = opr.OPRBudget(self.cache, caps, head=self.head, opener=opener or self.opener)
        return opr.acquire(self.grid, None, caps=caps, budget=budget, fetch=fake_fetch(self.rows, self.items))

    def test_bounded_ranges_cached_and_budget_enforced(self):
        h, r = self.run_once()
        self.assertEqual(r['status'], 'ok', r['holds']);asset = r['range_budget']['assets'][0]
        self.assertLess(asset['unique_range_bytes'], 16 * 1024**2);self.assertEqual(asset['etag'], '"e1"')
        first = self.requests;self.assertGreater(first, 0)
        h2, r2 = self.run_once()
        self.assertEqual(self.requests, first);self.assertEqual(r2['range_budget']['transferred_bytes'], 0)   # served from cache
        np.testing.assert_array_equal(h, h2)
        _, r3 = self.run_once(caps={'per_tile_unique_range_bytes': 1, 'shared_unique_range_bytes': 1})
        self.assertEqual(r3['status'], 'hold');self.assertEqual(r3['holds'][-1]['code'], 'range_budget_exceeded')

    def test_whole_file_200_rejected(self):
        _, r = self.run_once(opener=lambda req, timeout=30: self.opener(req, timeout, status=200))
        self.assertEqual(r['status'], 'hold');self.assertEqual(r['holds'][-1]['code'], 'bounded_read_failed')


if __name__ == '__main__':
    unittest.main()
