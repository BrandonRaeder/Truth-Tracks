"""Bounded USGS 3DEP Original Product Resolution (OPR) bare-earth DEM windows.

Opt-in source module. It is NOT wired into prepare_location.py / prepare_rasters.py
as a default. A scene whose core DEM changes through this module requires full
downstream regeneration (road grading, building/tree anchors, context ground,
understory/grass/deadwood, paving, canopy, pedestrian/albedo transactions); it
also does not bypass the coastal/cut-boundary fine-collar guard in
prepare_best_context.py.

Pipeline: 3DEP Source DEM workunit index (layer 11, paginated) + TNM products API
(OPR dataset, paginated) -> host/prefix-restricted tile URLs joined to their
workunit -> sort by verified metric GSD, then acquisition/publication date ->
verified HEAD (length + ETag, no redirects) -> BoundedCOG/RasterBudget HTTP range
windows only (206 + Content-Range + If-Match; whole-file 200 is rejected) ->
per-workunit aligned mosaic, nodata masked BEFORE vertical scaling, finite
bilinear sampling onto a destination metric grid.

Units/datums: the horizontal CRS (e.g. EPSG:6597 ftUS) is handled by the PROJ
coordinate operation; the vertical unit factor (ftUS = 1200/3937 m, ft = 0.3048 m)
is applied separately to height samples. Output heights are NAVD88 orthometric
metres, never WGS84 ellipsoid heights. Any other or unknown vertical reference
HOLDs that source; callers fall back to the existing derived DEM.
"""
import argparse
import contextlib
from dataclasses import dataclass, asdict
import datetime
import hashlib
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request
import numpy as np
from pyproj import CRS, Transformer
from pyproj.database import query_utm_crs_info
from pyproj.aoi import AreaOfInterest
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from bounded_cog import BoundedCOG
from raster_budget import RasterBudget

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / 'data/cache/usgs_opr'   # separate dir: a smaller budget never evicts data/cache/http
INDEX_URL = 'https://index.nationalmap.gov/arcgis/rest/services/3DEPElevationIndex/MapServer/11/query'
TNM_URL = 'https://tnmaccess.nationalmap.gov/api/v1/products'
DATASET = 'Original Product Resolution (OPR) Digital Elevation Model (DEM)'
HOST = 'prd-tnm.s3.amazonaws.com'
PATH_PREFIX = 'StagedProducts/Elevation/OPR/Projects/'
FTUS_M = 1200 / 3937
FT_M = 0.3048
NAVD88 = 'North American Vertical Datum of 1988 (NAVD 88)'
# Only explicitly supported vertical references. Everything else holds.
VERTICAL = {5703: (NAVD88, 1.0, 'metre'), 6360: (NAVD88, FTUS_M, 'US survey foot'), 8228: (NAVD88, FT_M, 'international foot')}
PLAUSIBLE_M = (-500.0, 9000.0)
LICENSE = ('USGS 3DEP products are U.S. public domain with no use restrictions; cite USGS (and project partners per metaUrl). '
           'Project-specific dedications (e.g. NOAA InPort CC0 for WA_KingCounty_2021) are retained in metadata links, not inferred.')
CAPS = {'metadata_bytes_each': 2 * 1024**2, 'index_rows': 200, 'tnm_items': 400, 'page_size': 50,
        'source_tiles': 32, 'shared_unique_range_bytes': 96 * 1024**2, 'per_tile_unique_range_bytes': 16 * 1024**2,
        'max_grid_axis': 2049, 'output_dem_bytes': 32 * 1024**2, 'window_pixels': 4096 * 4096,
        'max_source_object_bytes': 8 * 1024**3 - 1}
DOWNSTREAM_NOTE = ('Changed core DEM/origin/land mesh requires full downstream regeneration; appearance-only receipt reforks are '
                   'insufficient. The existing coastal/cut-boundary fine-collar guard still applies.')


class OPRHold(ValueError):
    def __init__(self, code, message):
        super().__init__(f'{code}: {message}');self.code = code;self.message = message


@dataclass(frozen=True)
class Grid:
    """North-up metric grid; (west, north) is the first pixel CENTRE."""
    crs: str
    west: float
    north: float
    spacing: float
    width: int
    height: int

    def validate(self, caps=CAPS):
        if not (self.spacing > 0 and math.isfinite(self.spacing)) or min(self.width, self.height) < 2:
            raise ValueError('Invalid destination grid')
        if max(self.width, self.height) > caps['max_grid_axis'] or self.width * self.height * 4 > caps['output_dem_bytes']:
            raise OPRHold('grid_budget_exceeded', 'Destination grid exceeds axis/output byte caps')
        if not CRS.from_user_input(self.crs).is_projected:
            raise ValueError('Destination grid CRS must be projected metres')

    @property
    def transform(self):
        s = self.spacing;return Affine(s, 0, self.west - s / 2, 0, -s, self.north + s / 2)

    def centres(self):
        return np.meshgrid(self.west + np.arange(self.width) * self.spacing, self.north - np.arange(self.height) * self.spacing)

    def bbox_wgs84(self, margin_m=0.0):
        h = self.spacing / 2 + margin_m
        return list(transform_bounds(self.crs, 'EPSG:4326', self.west - h, self.north - (self.height - 1) * self.spacing - h,
                                     self.west + (self.width - 1) * self.spacing + h, self.north + h, densify_pts=21))


def utm_grid(bbox, spacing):
    """WGS84 UTM grid whose pixel centres cover bbox (lon/lat), snapped to the spacing."""
    info = query_utm_crs_info(datum_name='WGS 84', area_of_interest=AreaOfInterest(*bbox))
    crs = f'EPSG:{info[0].code}'
    w, s, e, n = transform_bounds('EPSG:4326', crs, *bbox, densify_pts=21)
    west = math.floor(w / spacing) * spacing;north = math.ceil(n / spacing) * spacing
    return Grid(crs, west, north, spacing, int(math.ceil((e - west) / spacing)) + 1, int(math.ceil((north - s) / spacing)) + 1)


# ---------------------------------------------------------------- math helpers
def fractional_pixels(transform, x, y):
    """Source coords -> fractional (col, row) where integers are pixel CENTRES.
    GDAL already converts PixelIsPoint rasters to a corner-based affine, so the
    same half-pixel rule applies to both raster types."""
    inv = ~transform
    col = inv.a * x + inv.b * y + inv.c - 0.5
    row = inv.d * x + inv.e * y + inv.f - 0.5
    return col, row


def window_limits(col, row, bounds, margin=1):
    """Inclusive pixel window covering fractional points plus a stencil margin, clipped to bounds (c0,r0,c1,r1)."""
    c0 = max(bounds[0], int(math.floor(col.min())) - margin);c1 = min(bounds[2], int(math.floor(col.max())) + 1 + margin)
    r0 = max(bounds[1], int(math.floor(row.min())) - margin);r1 = min(bounds[3], int(math.floor(row.max())) + 1 + margin)
    return c0, r0, c1, r1


def bilinear(values, col, row):
    """Finite-only bilinear: NaN if any neighbour with non-zero weight is NaN or outside."""
    h, w = values.shape
    out = np.full(col.shape, np.nan)
    inside = (col >= 0) & (row >= 0) & (col <= w - 1) & (row <= h - 1)
    c = col[inside];r = row[inside]
    c0 = np.minimum(np.floor(c).astype(int), max(w - 2, 0));r0 = np.minimum(np.floor(r).astype(int), max(h - 2, 0))
    fc = c - c0;fr = r - r0
    total = np.zeros(c.shape);bad = np.zeros(c.shape, bool)
    for dr, dc, wt in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
        v = values[np.minimum(r0 + dr, h - 1), np.minimum(c0 + dc, w - 1)]
        used = wt > 0;bad |= used & ~np.isfinite(v);total += np.where(used & np.isfinite(v), wt * v, 0)
    total[bad] = np.nan;out[inside] = total
    return out


def vertical_reference(source_vertical, index_vert):
    """Resolve vertical datum + unit factor. Returns dict; raises OPRHold if unsupported/ambiguous."""
    index_code = None
    if index_vert not in (None, ''):
        try:index_code = int(str(index_vert).strip())
        except ValueError:raise OPRHold('vertical_reference_unknown', f'Index vertical CRS {index_vert!r} is not an EPSG code')
    raster_code = source_vertical.to_epsg() if source_vertical is not None else None
    if source_vertical is not None and raster_code is None:
        raise OPRHold('vertical_reference_unknown', 'Raster vertical CRS has no EPSG identity')
    if raster_code is not None and index_code is not None and raster_code != index_code:
        raise OPRHold('vertical_reference_mismatch', f'Raster vertical EPSG:{raster_code} != index EPSG:{index_code}')
    code = raster_code if raster_code is not None else index_code
    if code not in VERTICAL:
        raise OPRHold('vertical_reference_unsupported', f'Vertical reference {code!r} is not an explicitly supported NAVD88 realisation')
    datum, factor, unit = VERTICAL[code]
    if source_vertical is not None:
        actual = source_vertical.axis_info[0].unit_conversion_factor
        if abs(actual - factor) > 1e-12:raise OPRHold('vertical_unit_mismatch', f'Vertical unit factor {actual} != {factor}')
    return {'epsg': code, 'datum': datum, 'unit': unit, 'metres_per_unit': factor,
            'evidence': 'raster_and_index' if source_vertical is not None and index_code is not None else
            ('raster_only' if source_vertical is not None else 'index_only'),
            'height_type': 'orthometric (NAVD88), not WGS84 ellipsoid; no geoid applied'}


def split_crs(crs):
    if crs.is_compound:
        horizontal = [c for c in crs.sub_crs_list if not c.is_vertical];vertical = [c for c in crs.sub_crs_list if c.is_vertical]
        if len(horizontal) != 1 or len(vertical) != 1:raise OPRHold('crs_unsupported', 'Unsupported compound CRS')
        return horizontal[0], vertical[0]
    if crs.is_vertical:raise OPRHold('crs_unsupported', 'Raster has no horizontal CRS')
    return crs, None


# ---------------------------------------------------------------- discovery
def allowed_tile_url(url):
    p = urllib.parse.urlparse(url or '')
    return (p.scheme == 'https' and p.netloc == HOST and p.path.startswith('/' + PATH_PREFIX) and p.path.lower().endswith('.tif')
            and not p.query and not p.fragment and '..' not in p.path and '%' not in p.path and not p.params)


def cache_fetch(cache, caps):
    def fetch(url):
        path, meta = cache.fetch(url, max_bytes=caps['metadata_bytes_each'])
        return json.loads(path.read_bytes()), {'url': url, 'sha256': meta['sha256'], 'bytes': meta['bytes']}
    return fetch


def query_index(bbox, fetch, caps):
    rows, evidence, offset = [], [], 0
    fields = ('OBJECTID,workunit,workunit_id,project,project_id,collect_start,collect_end,ql,dem_gsd_meters,horiz_crs,'
              'vert_crs,geoid,sourcedem_pub_date,sourcedem_category,sourcedem_link,metadata_link')
    while True:
        params = {'f': 'json', 'geometry': ','.join(map(repr, bbox)), 'geometryType': 'esriGeometryEnvelope', 'inSR': 4326,
                  'spatialRel': 'esriSpatialRelIntersects', 'where': '1=1', 'outFields': fields, 'returnGeometry': 'false',
                  'orderByFields': 'OBJECTID', 'resultOffset': offset, 'resultRecordCount': caps['page_size']}
        page, record = fetch(INDEX_URL + '?' + urllib.parse.urlencode(params));evidence.append(record)
        if 'error' in page:raise OPRHold('discovery_incomplete', f'Index error {page["error"]}')
        features = page.get('features', []);rows += [f['attributes'] for f in features];offset += len(features)
        if len(rows) > caps['index_rows']:raise OPRHold('discovery_budget_exceeded', 'Too many workunits intersect the request')
        if not page.get('exceededTransferLimit'):break
        if not features:raise OPRHold('discovery_incomplete', 'Index pagination stalled')
    if len({r.get('OBJECTID') for r in rows}) != len(rows):raise OPRHold('discovery_incomplete', 'Duplicate index rows across pages')
    return rows, evidence


def query_tnm(bbox, fetch, caps):
    items, evidence, offset, total = [], [], 0, None
    while total is None or offset < total:
        params = {'datasets': DATASET, 'bbox': ','.join(map(repr, bbox)), 'prodFormats': 'GeoTIFF',
                  'max': caps['page_size'], 'offset': offset, 'outputFormat': 'JSON'}
        page, record = fetch(TNM_URL + '?' + urllib.parse.urlencode(params));evidence.append(record)
        if not isinstance(page.get('total'), int) or 'errorMessage' in page:raise OPRHold('discovery_incomplete', 'TNM response lacks total')
        total = page['total']
        if total > caps['tnm_items']:raise OPRHold('discovery_budget_exceeded', f'TNM reports {total} OPR items')
        got = page.get('items', [])
        if not got and offset < total:raise OPRHold('discovery_incomplete', 'TNM pagination stalled before total')
        items += got;offset += len(got)
    if len(items) != total:raise OPRHold('discovery_incomplete', 'TNM item count disagrees with total')
    return items, evidence


def _date(ms):
    if isinstance(ms, (int, float)) and not isinstance(ms, bool) and math.isfinite(ms):
        return datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone.utc).date().isoformat()
    return None


def _intersects(box, bbox):
    try:return box['minX'] < bbox[2] and box['maxX'] > bbox[0] and box['minY'] < bbox[3] and box['maxY'] > bbox[1]
    except (KeyError, TypeError):return False


def plan(rows, items, bbox):
    """Join TNM tiles to index workunits; return (ordered groups, holds). No raster bytes are read."""
    holds, workunits = [], []
    for r in rows:
        link = urllib.parse.parse_qs(urllib.parse.urlparse(r.get('sourcedem_link') or '').query).get('prefix', [''])[0].rstrip('/')
        gsd = r.get('dem_gsd_meters')
        unit = {'workunit': r.get('workunit'), 'workunit_id': r.get('workunit_id'), 'project': r.get('project'), 'prefix': link,
                'dem_gsd_meters': gsd, 'collect_start': _date(r.get('collect_start')), 'collect_end': _date(r.get('collect_end')),
                'collect_end_ms': r.get('collect_end'), 'sourcedem_pub_date': _date(r.get('sourcedem_pub_date')),
                'pub_ms': r.get('sourcedem_pub_date'), 'ql': r.get('ql'), 'horiz_crs': r.get('horiz_crs'), 'vert_crs': r.get('vert_crs'),
                'geoid': r.get('geoid'), 'sourcedem_category': r.get('sourcedem_category'), 'metadata_link': r.get('metadata_link'), 'tiles': []}
        if not link.startswith(PATH_PREFIX):holds.append({**unit, 'code': 'no_opr_link'});continue
        if not (isinstance(gsd, (int, float)) and not isinstance(gsd, bool) and math.isfinite(gsd) and 0 < gsd <= 30):
            holds.append({**unit, 'code': 'gsd_undocumented'});continue
        if not str(unit['sourcedem_category'] or '').startswith('Meets'):holds.append({**unit, 'code': 'source_dem_quality_not_meets'});continue
        workunits.append(unit)
    unmatched = []
    for item in {i.get('downloadURL'): i for i in items}.values():
        url = item.get('downloadURL')
        if not allowed_tile_url(url):unmatched.append({'url': url, 'code': 'url_not_allowed'});continue
        if not _intersects(item.get('boundingBox'), bbox):continue
        path = urllib.parse.urlparse(url).path.lstrip('/')
        owners = [u for u in workunits + [h for h in holds if h.get('prefix')] if path.startswith(u['prefix'] + '/')]
        if not owners:unmatched.append({'url': url, 'code': 'tile_without_indexed_workunit'});continue
        max(owners, key=lambda u: len(u['prefix']))['tiles'].append(
            {'url': url, 'title': item.get('title'), 'sourceId': item.get('sourceId'), 'metaUrl': item.get('metaUrl'),
             'publicationDate': item.get('publicationDate'), 'catalog_size_bytes': item.get('sizeInBytes'), 'boundingBox': item.get('boundingBox')})
    for u in workunits:u['tiles'].sort(key=lambda t: t['url'])
    groups = [u for u in workunits if u['tiles']]
    ms = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    groups.sort(key=lambda u: (u['dem_gsd_meters'], ms(u['collect_end_ms']) is None, -(ms(u['collect_end_ms']) or 0),
                               -(ms(u['pub_ms']) or 0), str(u['workunit_id'])))
    return groups, holds + unmatched


# ---------------------------------------------------------------- bounded reads
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def head_identity(url):
    request = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'TruthTracks/0.1 bounded geospatial acquisition', 'Accept-Encoding': 'identity'})
    with _OPENER.open(request, timeout=30) as response:
        if response.status != 200 or response.geturl() != url:raise OPRHold('source_identity', 'HEAD redirected or failed')
        size = int(response.headers.get('Content-Length') or 0);etag = response.headers.get('ETag')
        if not etag or size <= 0 or response.headers.get('Accept-Ranges') != 'bytes':raise OPRHold('source_identity', 'HEAD lacks length/ETag/byte ranges')
        return {'url': url, 'bytes': size, 'etag': etag, 'last_modified': response.headers.get('Last-Modified')}


class OPRBudget(RasterBudget):
    """RasterBudget whose sources pass a host check and a verified no-redirect HEAD first."""
    def __init__(self, cache, caps=CAPS, head=head_identity, opener=_OPENER.open):
        super().__init__(cache, maximum=caps['shared_unique_range_bytes'], per_asset=caps['per_tile_unique_range_bytes'], max_assets=caps['source_tiles'])
        self.caps = caps;self.head = head;self.opener = opener;self.identities = {}

    @contextlib.contextmanager
    def open(self, url, **options):
        if not allowed_tile_url(url):raise OPRHold('url_not_allowed', url)
        if url not in self.readers:
            if len(self.readers) >= self.max_assets:raise OPRHold('tile_budget_exceeded', 'Source tile count cap reached')
            identity = self.head(url)
            if identity['bytes'] > self.caps['max_source_object_bytes']:raise OPRHold('source_too_large', 'Object exceeds bounded reader size')
            self.identities[url] = identity
            self.readers[url] = BoundedCOG(url, identity['bytes'], identity['etag'], self.cache,
                                           max_bytes=max(65536, min(self.per_asset, self.maximum - self.used)), opener=self.opener)
        reader = self.readers[url]
        # Exceptions raised inside GDAL's Python opener callback during open can abort the
        # interpreter, so the header block's budget and 206/ETag identity are checked here first.
        reader.max_bytes = min(self.per_asset, reader.requested_bytes + self.maximum - self.used)
        if 0 not in reader.served_blocks and reader.max_bytes - reader.requested_bytes < min(reader.block_size, reader.size):
            raise OPRHold('range_budget_exceeded', 'Remaining range budget cannot cover the header block')
        reader.block(0)
        with super().open(url, **options) as source:yield source

    def summary(self):
        out = super().summary()
        for asset in out['assets']:asset['head'] = self.identities.get(asset['url'])
        return out


def _sample_group(group, budget, grid, X, Y, lonlat, need, caps):
    """Read one workunit's needed tiles as an aligned mosaic and sample it. Raises OPRHold."""
    lon, lat = lonlat
    tiles = []
    for t in group['tiles']:
        b = t.get('boundingBox') or {};pad = 1e-4
        hit = need & (lon >= b.get('minX', 0) - pad) & (lon <= b.get('maxX', 0) + pad) & (lat >= b.get('minY', 0) - pad) & (lat <= b.get('maxY', 0) + pad)
        if hit.any():tiles.append(t)
    if not tiles:return None
    with contextlib.ExitStack() as stack:
        opened = [(t, stack.enter_context(budget.open(t['url']))) for t in tiles]
        ref = None;records = []
        for t, src in opened:
            if src.count != 1:raise OPRHold('raster_unsupported', 'Expected single-band DEM')
            crs = CRS.from_wkt(src.crs.to_wkt());horizontal, vertical = split_crs(crs)
            if horizontal.is_geographic:raise OPRHold('geographic_source_crs_unsupported', 'Geographic OPR CRS not supported')
            tr = src.transform
            if tr.b or tr.d or tr.a <= 0 or tr.e >= 0 or abs(abs(tr.e) - tr.a) > 1e-9 * tr.a:raise OPRHold('raster_unsupported', 'Rotated or non-square source grid')
            hfactor = horizontal.axis_info[0].unit_conversion_factor;gsd = tr.a * hfactor
            if abs(gsd - group['dem_gsd_meters']) > 0.01 * group['dem_gsd_meters']:
                raise OPRHold('gsd_mismatch', f'Raster {gsd:.6f} m vs index {group["dem_gsd_meters"]} m')
            try:hcode = int(group['horiz_crs'])
            except (TypeError, ValueError):hcode = None
            if hcode is not None and not horizontal.equals(CRS.from_epsg(hcode), ignore_axis_order=True) and horizontal.to_epsg() != hcode:
                raise OPRHold('horizontal_crs_mismatch', f'Raster horizontal CRS != index EPSG:{hcode}')
            vref = vertical_reference(vertical, group['vert_crs'])
            if ref is None:ref = (tr, horizontal, vref)
            else:
                if not horizontal.equals(ref[1]) or tr.a != ref[0].a or tr.e != ref[0].e or vref != ref[2]:
                    raise OPRHold('workunit_inconsistent', 'Tiles in one workunit disagree on CRS/grid/vertical reference')
            oc = (tr.c - ref[0].c) / tr.a;orow = (tr.f - ref[0].f) / tr.e
            if abs(oc - round(oc)) > 1e-6 or abs(orow - round(orow)) > 1e-6:raise OPRHold('grid_phase_mismatch', 'Tiles are not on one pixel lattice')
            records.append({'tile': t, 'src': src, 'col_off': int(round(oc)), 'row_off': int(round(orow)),
                            'area_or_point': src.tags().get('AREA_OR_POINT'), 'nodata': src.nodata, 'width': src.width, 'height': src.height,
                            'pixel_size_crs_units': tr.a, 'horizontal_metres_per_unit': hfactor, 'native_gsd_m': gsd,
                            'horizontal_crs': horizontal.name, 'horizontal_epsg': horizontal.to_epsg()})
        tr, horizontal, vref = ref
        if group.get('required_datum') and vref['datum'] != group['required_datum']:raise OPRHold('datum_mixing_refused', vref['datum'])
        transformer = Transformer.from_crs(CRS.from_user_input(grid.crs), horizontal, always_xy=True)
        xs, ys = transformer.transform(X[need], Y[need]);col, row = fractional_pixels(tr, np.asarray(xs), np.asarray(ys))
        bounds = (min(r['col_off'] for r in records), min(r['row_off'] for r in records),
                  max(r['col_off'] + r['width'] for r in records) - 1, max(r['row_off'] + r['height'] for r in records) - 1)
        inside = (col >= bounds[0]) & (col <= bounds[2]) & (row >= bounds[1]) & (row <= bounds[3])
        if not inside.any():return None
        c0, r0, c1, r1 = window_limits(col[inside], row[inside], bounds)
        if (c1 - c0 + 1) * (r1 - r0 + 1) > caps['window_pixels']:raise OPRHold('window_budget_exceeded', 'Source window exceeds pixel cap')
        mosaic = np.full((r1 - r0 + 1, c1 - c0 + 1), np.nan);owner = np.full(mosaic.shape, -1, np.int16)
        for k, rec in enumerate(records):
            ic0 = max(c0, rec['col_off']);ic1 = min(c1, rec['col_off'] + rec['width'] - 1)
            ir0 = max(r0, rec['row_off']);ir1 = min(r1, rec['row_off'] + rec['height'] - 1)
            if ic0 > ic1 or ir0 > ir1:rec['window'] = None;continue
            win = Window(ic0 - rec['col_off'], ir0 - rec['row_off'], ic1 - ic0 + 1, ir1 - ir0 + 1)
            data = rec['src'].read(1, window=win, masked=True)
            raw = np.ma.filled(data.astype(np.float64), np.nan);raw[~np.isfinite(raw)] = np.nan
            metres = raw * vref['metres_per_unit']          # nodata already NaN: never scaled into fake heights
            finite = metres[np.isfinite(metres)]
            if finite.size and (finite.min() < PLAUSIBLE_M[0] or finite.max() > PLAUSIBLE_M[1]):
                raise OPRHold('implausible_heights', f'{rec["tile"]["url"]} has heights outside {PLAUSIBLE_M} m after masking')
            mosaic[ir0 - r0:ir1 - r0 + 1, ic0 - c0:ic1 - c0 + 1] = metres;owner[ir0 - r0:ir1 - r0 + 1, ic0 - c0:ic1 - c0 + 1] = k
            rec['window'] = {'col_off': int(win.col_off), 'row_off': int(win.row_off), 'width': int(win.width), 'height': int(win.height),
                             'valid_fraction': float(np.isfinite(metres).mean())}
        sampled = bilinear(mosaic, col - c0, row - r0)
        values = np.full(X.shape, np.nan);values[need] = sampled
        nearest = owner[np.clip(np.rint(row - r0), 0, owner.shape[0] - 1).astype(int), np.clip(np.rint(col - c0), 0, owner.shape[1] - 1).astype(int)]
        owners = np.full(X.shape, -1, np.int16);owners[need] = np.where(np.isfinite(sampled), nearest, -1)
        out = [{k: v for k, v in r.items() if k != 'src'} for r in records]
        op = {'description': transformer.description, 'accuracy_m': transformer.accuracy}
    return values, owners, out, vref, op


def _stats(h):
    f = h[np.isfinite(h)]
    return {'min_m': float(f.min()), 'max_m': float(f.max()), 'mean_m': float(f.mean())} if f.size else None


def acquire(grid, cache=None, *, caps=None, budget=None, fetch=None, bbox_wgs84=None):
    """Return (heights float64 HxW metres NAVD88 with NaN where uncovered, receipt). Never raises for coverage/datum holds."""
    caps = {**CAPS, **(caps or {})};grid.validate(caps)
    bbox = bbox_wgs84 or grid.bbox_wgs84(margin_m=2 * grid.spacing)
    receipt = {'version': 'truthtracks_usgs_opr_acquisition_v1', 'grid': asdict(grid), 'bbox_wgs84': bbox, 'caps': caps,
               'license': LICENSE, 'downstream_note': DOWNSTREAM_NOTE, 'holds': [], 'sources': [],
               'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    heights = np.full((grid.height, grid.width), np.nan)
    def finish(status, code, message):
        cov = float(np.isfinite(heights).mean())
        receipt.update(status=status, code=code, message=message, coverage_fraction=cov, stats=_stats(heights))
        if budget is not None and hasattr(budget, 'summary'):receipt['range_budget'] = budget.summary()
        return heights, receipt
    fetch = fetch or cache_fetch(cache, caps)
    try:
        rows, receipt['index_queries'] = query_index(bbox, fetch, caps)
        items, receipt['tnm_queries'] = query_tnm(bbox, fetch, caps)
    except OPRHold as hold:
        return finish('hold', hold.code, hold.message)
    groups, holds = plan(rows, items, bbox)
    receipt['holds'] += [{k: v for k, v in h.items() if k not in ('tiles', 'collect_end_ms', 'pub_ms')} | {'tile_count': len(h.get('tiles', []))} for h in holds]
    receipt['candidate_workunits'] = [{k: v for k, v in g.items() if k not in ('tiles', 'collect_end_ms', 'pub_ms')} | {'tiles': [t['url'] for t in g['tiles']]} for g in groups]
    if not groups:return finish('no_coverage' if not any(h.get('tile_count') for h in receipt['holds']) else 'hold', 'no_supported_opr_tiles', 'No indexed, quality-meeting OPR tile intersects the request')
    if sum(len(g['tiles']) for g in groups) > caps['source_tiles']:return finish('hold', 'tile_budget_exceeded', 'Candidate tiles exceed the source-tile cap')
    budget = budget or OPRBudget(cache, caps)
    X, Y = grid.centres()
    lon, lat = Transformer.from_crs(grid.crs, 'EPSG:4326', always_xy=True).transform(X, Y)
    datum = None
    for g in groups:
        need = ~np.isfinite(heights)
        if not need.any():break
        g['required_datum'] = datum
        try:result = _sample_group(g, budget, grid, X, Y, (np.asarray(lon), np.asarray(lat)), need, caps)
        except OPRHold as hold:receipt['holds'].append({'workunit': g['workunit'], 'code': hold.code, 'message': hold.message});continue
        except (ValueError, OSError) as error:   # range/identity/budget failures from BoundedCOG/RasterBudget
            receipt['holds'].append({'workunit': g['workunit'], 'code': 'bounded_read_failed', 'message': str(error)});continue
        if result is None:continue
        values, owners, tiles, vref, op = result
        datum = vref['datum'];fill = need & np.isfinite(values);heights[fill] = values[fill]
        for k, t in enumerate(tiles):
            t['contributed_pixels'] = int((fill & (owners == k)).sum())
            receipt['sources'].append({'workunit': g['workunit'], 'project': g['project'], 'collect_start': g['collect_start'], 'collect_end': g['collect_end'],
                                       'sourcedem_pub_date': g['sourcedem_pub_date'], 'ql': g['ql'], 'geoid': g['geoid'],
                                       'index_dem_gsd_meters': g['dem_gsd_meters'], 'vertical': vref, 'coordinate_operation': op,
                                       **{k: v for k, v in t['tile'].items() if k != 'boundingBox'}, **{k: v for k, v in t.items() if k != 'tile'}})
    receipt['vertical_datum'] = datum;receipt['height_unit'] = 'metre'
    cov = float(np.isfinite(heights).mean())
    if not receipt['sources'] or cov == 0:return finish('hold' if receipt['holds'] else 'no_coverage', 'no_valid_opr_samples', 'OPR tiles yielded no valid samples')
    return finish('ok' if cov == 1 else 'partial', 'opr_' + ('complete' if cov == 1 else 'partial'), f'OPR coverage {cov:.4f}')


# ---------------------------------------------------------------- fallback
def derived_3dep_fallback(grid, cache):
    """Existing derived 3DEP ImageServer DEM (same catalog/datum checks as context_elevation) resampled onto grid."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds
    from context_elevation import us_source
    from prepare_rasters import download, SERVICES
    bbox = grid.bbox_wgs84(margin_m=30)
    spacing, selected, catalog = us_source(bbox, cache)
    extent = max(grid.width, grid.height) * grid.spacing + 60
    size = min(2049, max(33, math.ceil(extent / spacing) + 1))
    mosaic = {'mosaicMethod': 'esriMosaicLockRaster', 'lockRasterIds': [s['OBJECTID'] for s in selected], 'mosaicOperation': 'MT_FIRST'}
    path, meta = download('dem', bbox, size, cache, mosaic)
    e = meta['response']['extent']
    with rasterio.open(path) as src:
        data = src.read(1, masked=True).filled(np.nan).astype(np.float64)
    data[~np.isfinite(data) | (data < PLAUSIBLE_M[0]) | (data > PLAUSIBLE_M[1])] = np.nan
    out = np.full((grid.height, grid.width), np.nan)
    reproject(data, out, src_transform=from_bounds(e['xmin'], e['ymin'], e['xmax'], e['ymax'], data.shape[1], data.shape[0]), src_crs='EPSG:4326',
              src_nodata=np.nan, dst_transform=grid.transform, dst_crs=grid.crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out, {'provider': SERVICES['dem'], 'vertical_datum': NAVD88, 'nominal_source_spacing_m': spacing,
                 'selected_catalog_items': [{k: s.get(k) for k in ('OBJECTID', 'Name', 'LowPS', 'EndDate', 'VerticalDatum')} for s in selected],
                 'request': meta['request'], 'sha256': meta['sha256'], 'bytes': meta['bytes'], 'catalog': catalog,
                 'limitations': 'Derived service product; EPSG:4326 service extent treated as NAD83~WGS84 as in prepare_rasters.'}


def acquire_with_fallback(grid, cache=None, fallback=derived_3dep_fallback, **kwargs):
    """OPR first; fill only from an explicitly compatible (same vertical datum) fallback, else retain fallback whole."""
    heights, receipt = acquire(grid, cache, **kwargs)
    if receipt['status'] == 'ok':return heights, dict(receipt, selection='opr_only')
    try:fb, fb_meta = fallback(grid, cache)
    except (OSError, RuntimeError, ValueError) as error:
        return heights, dict(receipt, selection='unavailable' if receipt['status'] != 'partial' else 'opr_incomplete', fallback_error=str(error))
    receipt['fallback'] = fb_meta
    if receipt['status'] == 'partial':
        if fb_meta.get('vertical_datum') != receipt.get('vertical_datum'):
            return heights, dict(receipt, selection='opr_incomplete', fallback_rejected='vertical datum differs; no mixing')
        fill = ~np.isfinite(heights) & np.isfinite(fb);out = heights.copy();out[fill] = fb[fill]
        receipt.update(selection='opr_with_fallback_fill', per_source_pixels={'opr': int(np.isfinite(heights).sum()), 'fallback': int(fill.sum())},
                       coverage_fraction=float(np.isfinite(out).mean()), stats=_stats(out))
        return out, receipt
    receipt.update(selection='fallback_only', per_source_pixels={'opr': 0, 'fallback': int(np.isfinite(fb).sum())},
                   coverage_fraction=float(np.isfinite(fb).mean()), stats=_stats(fb), vertical_datum=fb_meta.get('vertical_datum'))
    return fb, receipt


def open_cache(budget_bytes=512 * 1024**2):
    from download_cache import DownloadCache
    return DownloadCache(CACHE_DIR, budget_bytes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Opt-in bounded OPR DEM crop to a staging folder (does not modify scenes).')
    p.add_argument('--bbox', type=float, nargs=4, required=True, metavar=('W', 'S', 'E', 'N'))
    p.add_argument('--spacing', type=float, default=0.5)
    p.add_argument('--output', type=Path, required=True, help='Receipt JSON path; heights written alongside as .tif')
    p.add_argument('--no-fallback', action='store_true')
    a = p.parse_args()
    import rasterio
    cache = open_cache()
    try:
        g = utm_grid(a.bbox, a.spacing)
        h, r = (acquire(g, cache) if a.no_fallback else acquire_with_fallback(g, cache))
    finally:cache.close()
    tif = a.output.with_suffix('.tif')
    with rasterio.open(tif, 'w', driver='GTiff', width=g.width, height=g.height, count=1, dtype='float32', crs=g.crs, transform=g.transform, nodata=np.nan) as dst:
        dst.write(h.astype(np.float32), 1)
    r['heights_file'] = str(tif);a.output.write_text(json.dumps(r, indent=2, default=str))
    print(json.dumps({k: r.get(k) for k in ('status', 'selection', 'coverage_fraction', 'stats', 'vertical_datum')}))
