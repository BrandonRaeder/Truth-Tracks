"""MIT. Data-driven open elevation provider registry: coverage screening, ranking, generic adapters, datum alignment.

Registry: data/providers/elevation_registry_v1.json (licence evidence, attribution, endpoints, coverage envelopes, vertical
reference + PROJ CDN geoid grid). Provider choice is by coverage metadata only: registry envelopes pre-screen, the live
fetch decides (per-pixel provider no-data on the requested window). Only official open WCS / WMS / STAC-COG endpoints,
sequential polite requests (tools/imagery_providers.Fetcher: per-provider minimum interval, retries, byte bounds, cache).

acquire(provider, bbox, size, product, cache) -> (heights float64 HxW, valid bool HxW, meta)
  on the EPSG:4326 output grid rasterio.transform.from_bounds(*bbox, W, H) (row 0 north; pixel areas, like every scene
  raster) in the provider's OWN vertical reference (metres). align(...) converts it to the scene's datum:
    target EGM2008:  H_egm = H_national + N_national(ETRS89/NZGD2000/... ellipsoid) - N_EGM2008(WGS84)
    target == source datum: identity.   Anything else: DatumUnsupported (caller keeps its baseline).
Geoid grids are sampled with tools/geoid_alignment.sample_grid (full interpolation stencil, saved under data/geoid/).
Downsampling to the output grid averages source pixels (Resampling.average); otherwise bilinear. Nothing is
location-specific.
"""
import datetime as dt
import hashlib
import io
import json
import math
import urllib.parse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import reproject, transform_bounds

import geoid_alignment
from global_rasters import validate_bbox
from imagery_providers import Fetcher, linz_items_for
from prepare_scene import local_point

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'data/providers/elevation_registry_v1.json'
MAX_NATIVE_PIXELS = 8000 * 8000
PLAUSIBLE_M = (-500.0, 9000.0)
EGM2008 = 'EGM2008 orthometric height (EPSG:3855)'


class CoverageUnavailable(ValueError):
    pass


class DatumUnsupported(ValueError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_registry(path=REGISTRY):
    reg = json.loads(Path(path).read_text(encoding='utf-8'))
    if reg.get('schema_version') != 1:
        raise ValueError('Unsupported elevation registry schema')
    return reg


def _inside(bbox, env):
    return env[0] <= bbox[0] and env[1] <= bbox[1] and bbox[2] <= env[2] and bbox[3] <= env[3]


def _intersects(bbox, env):
    return env[0] < bbox[2] and bbox[0] < env[2] and env[1] < bbox[3] and bbox[1] < env[3]


def candidates(bbox, registry=None, opt_in=()):
    """Active providers whose envelope contains bbox, best first (GSD, vintage, licence rank). Opt-in providers only
    when their opt_in flag is given."""
    reg = registry or load_registry(); ranks = reg['accepted_licence_families']; out = []
    country = None
    for p in reg['providers']:
        if p['status'] != 'active' or p.get('licence_family') not in ranks:
            continue
        if p.get('opt_in') and p['opt_in'] not in opt_in:
            continue
        if not any(_inside(bbox, e) for e in p.get('envelopes', [])):
            continue
        if p.get('countries'):  # national services: Natural Earth admin-0 country of the window centre
            if country is None:
                from country_lookup_v1 import country_code
                country = country_code((bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2) or ''
            if country not in p['countries']:
                continue
        out.append(p)
    out.sort(key=lambda p: (p.get('rank_gsd_m', p['native_gsd_m']), -p.get('vintage_year', 0), ranks[p['licence_family']], p['id']))
    return out


def screen(bbox, registry=None):
    reg = registry or load_registry(); rows = []
    for p in reg['providers']:
        if not any(_intersects(bbox, e) for e in p.get('envelopes', [])):
            continue
        rows.append({'id': p['id'], 'status': p['status'], 'native_gsd_m': p.get('native_gsd_m'), 'product_type': p.get('product_type'),
                     'licence_family': p.get('licence_family'), 'contains_bbox': any(_inside(bbox, e) for e in p.get('envelopes', [])),
                     'reason': p.get('reason') or p.get('notes')})
    return rows


# ------------------------------------------------------------------ native mosaic -> output grid
class NativeMosaic:
    """North-up float mosaic in a projected source CRS, snapped to the source pixel lattice."""

    def __init__(self, crs, bbox, res, margin_px=3):
        xmin, ymin, xmax, ymax = transform_bounds('EPSG:4326', crs, *bbox, densify_pts=21)
        m = margin_px * res
        self.crs, self.res = crs, res
        self.xmin = math.floor((xmin - m) / res) * res; self.ymax = math.ceil((ymax + m) / res) * res
        self.width = int(math.ceil((xmax + m - self.xmin) / res)); self.height = int(math.ceil((self.ymax - (ymin - m)) / res))
        if self.width * self.height > MAX_NATIVE_PIXELS:
            raise ValueError('Native elevation window exceeds the pixel bound')
        self.values = np.full((self.height, self.width), np.nan, np.float32)

    @property
    def transform(self):
        return from_origin(self.xmin, self.ymax, self.res, self.res)

    def tiles(self, step):
        for r0 in range(0, self.height, step):
            for c0 in range(0, self.width, step):
                r1 = min(self.height, r0 + step); c1 = min(self.width, c0 + step)
                yield r0, c0, r1, c1, (self.xmin + c0 * self.res, self.ymax - r1 * self.res, self.xmin + c1 * self.res, self.ymax - r0 * self.res)

    def paste(self, data, transform):
        if abs(transform.a - self.res) > 1e-6 * self.res or abs(-transform.e - self.res) > 1e-6 * self.res or transform.b or transform.d:
            data, transform = _resample_to(data, transform, self.res)
        c = (transform.c - self.xmin) / self.res; r = (self.ymax - transform.f) / self.res
        c0, r0 = int(round(c)), int(round(r))
        if abs(c - c0) > 0.02 or abs(r - r0) > 0.02:  # off-lattice tile: resample onto the mosaic lattice
            data, transform = _resample_to(data, transform, self.res, (self.xmin, self.ymax)); c0 = int(round((transform.c - self.xmin) / self.res)); r0 = int(round((self.ymax - transform.f) / self.res))
        h, w = data.shape
        rs0, cs0 = max(0, -r0), max(0, -c0); rs1 = min(h, self.height - r0); cs1 = min(w, self.width - c0)
        if rs1 <= rs0 or cs1 <= cs0:
            return 0
        block = data[rs0:rs1, cs0:cs1]; dst = self.values[r0 + rs0:r0 + rs1, c0 + cs0:c0 + cs1]
        take = np.isfinite(block) & ~np.isfinite(dst)
        dst[take] = block[take]
        return int(take.sum())

    def to_grid(self, bbox, width, height):
        out = np.full((height, width), np.nan, np.float64)
        dst_t = from_bounds(*bbox, width, height)
        lat = (bbox[1] + bbox[3]) / 2
        out_spacing = min((bbox[2] - bbox[0]) * 111320 * math.cos(math.radians(lat)) / width, (bbox[3] - bbox[1]) * 110540 / height)
        method = Resampling.average if out_spacing > 1.5 * self.res else Resampling.bilinear
        reproject(self.values.astype(np.float64), out, src_transform=self.transform, src_crs=self.crs, src_nodata=np.nan,
                  dst_transform=dst_t, dst_crs='EPSG:4326', dst_nodata=np.nan, resampling=method)
        valid = np.isfinite(out) & (out > PLAUSIBLE_M[0]) & (out < PLAUSIBLE_M[1])
        out[~valid] = np.nan
        return out, valid, method.name


def _resample_to(data, transform, res, origin=None):
    h, w = data.shape
    x0, y1 = transform.c, transform.f; x1 = x0 + w * transform.a; y0 = y1 + h * transform.e
    if origin is not None:
        x0 = origin[0] + math.floor((x0 - origin[0]) / res) * res; y1 = origin[1] - math.floor((origin[1] - y1) / res) * res
    nw = max(1, int(round((x1 - x0) / res))); nh = max(1, int(round((y1 - y0) / res)))
    out = np.full((nh, nw), np.nan, np.float32); t = from_origin(x0, y1, res, res)
    reproject(data.astype(np.float32), out, src_transform=transform, src_crs='EPSG:3857', dst_transform=t, dst_crs='EPSG:3857',
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)  # same CRS: only the lattice changes
    return out, t


def _clean(arr, nodata, provider):
    a = arr.astype(np.float32)
    if nodata is not None and np.isfinite(nodata):
        a[a == np.float32(nodata)] = np.nan
    a[~np.isfinite(a) | (np.abs(a) > 1e30)] = np.nan
    floor = provider.get('nodata_below_m', PLAUSIBLE_M[0])
    a[(a < floor) | (a > PLAUSIBLE_M[1])] = np.nan
    return a


# ------------------------------------------------------------------ adapters (native CRS mosaics)
def _service(p, product):
    """(endpoint, coverage/layer) of a product; DSMs may live on a sibling endpoint."""
    if product in p.get('products', {}):
        return p['endpoint'], p['products'][product]
    if product == 'dsm' and p.get('dsm_provider'):
        return p['dsm_provider']['endpoint'], p['dsm_provider']['coverage']
    raise CoverageUnavailable(f'{p["id"]}: no {product} product registered')


def _tiff(payload, provider, url):
    if not payload or payload[:2] not in (b'II', b'MM'):
        raise CoverageUnavailable('Service returned no GeoTIFF (' + (payload[:120].decode('latin-1', 'replace') if payload else 'empty') + ')')
    with rasterio.io.MemoryFile(payload) as mem, mem.open() as src:
        if src.count != 1:
            raise ValueError('Expected a single-band elevation coverage')
        return _clean(src.read(1), src.nodata, provider), src.transform, src.crs


def fetch_wcs20(p, bbox, product, fetcher):
    endpoint, cov = _service(p, product); mos = NativeMosaic(p['request_crs'], bbox, p['native_gsd_m']); requests = []
    ax = p.get('subset_axes', ['x', 'y'])
    for r0, c0, r1, c1, b in mos.tiles(p.get('max_request_px', 2000)):
        q = [('SERVICE', 'WCS'), ('VERSION', '2.0.1'), ('REQUEST', 'GetCoverage'), ('COVERAGEID', cov), ('FORMAT', p.get('format', 'image/tiff')),
             ('SUBSET', f'{ax[0]}({b[0]:.3f},{b[2]:.3f})'), ('SUBSET', f'{ax[1]}({b[1]:.3f},{b[3]:.3f})')]
        url = endpoint + '?' + urllib.parse.urlencode(q)
        payload, meta = fetcher.get(url)
        data, t, crs = _tiff(payload, p, url)
        if crs is not None and crs.to_epsg() and f'EPSG:{crs.to_epsg()}' != p['request_crs']:
            raise ValueError('WCS returned an unexpected CRS ' + str(crs))
        n = mos.paste(data, t)
        requests.append({'request': url, 'sha256': meta['sha256'], 'bytes': meta.get('bytes'), 'pasted_pixels': n})
    return mos, requests, {'coverage': cov, 'endpoint': endpoint}


def fetch_wcs10(p, bbox, product, fetcher):
    endpoint, cov = _service(p, product); mos = NativeMosaic(p['request_crs'], bbox, p['native_gsd_m']); requests = []
    for r0, c0, r1, c1, b in mos.tiles(p.get('max_request_px', 2000)):
        q = {'SERVICE': 'WCS', 'VERSION': '1.0.0', 'REQUEST': 'GetCoverage', 'COVERAGE': cov, 'CRS': p['request_crs'],
             'BBOX': ','.join('%.3f' % v for v in b), 'WIDTH': c1 - c0, 'HEIGHT': r1 - r0, 'FORMAT': p.get('format', 'GeoTIFF')}
        url = endpoint + '?' + urllib.parse.urlencode(q)
        payload, meta = fetcher.get(url)
        data, t, crs = _tiff(payload, p, url)
        if data.shape != (r1 - r0, c1 - c0):
            raise ValueError('WCS returned an unexpected size')
        n = mos.paste(data, from_origin(b[0], b[3], mos.res, mos.res))
        requests.append({'request': url, 'sha256': meta['sha256'], 'bytes': meta.get('bytes'), 'pasted_pixels': n})
    return mos, requests, {'coverage': cov, 'endpoint': endpoint}


def fetch_wms_bil(p, bbox, product, fetcher):
    endpoint, layer = _service(p, product); mos = NativeMosaic(p['request_crs'], bbox, p['native_gsd_m']); requests = []
    for r0, c0, r1, c1, b in mos.tiles(p.get('max_request_px', 2048)):
        w, h = c1 - c0, r1 - r0
        q = {'SERVICE': 'WMS', 'VERSION': '1.3.0', 'REQUEST': 'GetMap', 'LAYERS': layer, 'STYLES': '', 'CRS': p['request_crs'],
             'BBOX': ','.join('%.3f' % v for v in b), 'WIDTH': w, 'HEIGHT': h, 'FORMAT': p['format']}
        url = endpoint + '?' + urllib.parse.urlencode(q)
        payload, meta = fetcher.get(url)
        if not payload or len(payload) != w * h * 4:
            raise CoverageUnavailable('BIL response has an unexpected size (service exception?)')
        data = _clean(np.frombuffer(payload, '<f4').reshape(h, w), None, p)
        n = mos.paste(data, from_origin(b[0], b[3], mos.res, mos.res))
        requests.append({'request': url, 'sha256': meta['sha256'], 'bytes': meta.get('bytes'), 'pasted_pixels': n})
    return mos, requests, {'layer': layer, 'endpoint': endpoint}


def fetch_linz(p, bbox, product, fetcher):
    from pyproj import Transformer
    from shapely.geometry import box, shape
    folder = p['products'][product]
    payload, cmeta = fetcher.get(p['catalog'], max_bytes=16 * 1024**2)
    base = p['catalog'].rsplit('/', 1)[0] + '/'
    children = [urllib.parse.urljoin(base, l['href']) for l in json.loads(payload)['links'] if l['rel'] == 'child' and f'/{folder}/' in l['href']]
    target = box(*bbox); options = []
    for url in children:
        if not url.startswith(p['asset_host']):
            continue
        data, _ = fetcher.get(url, max_bytes=16 * 1024**2); c = json.loads(data)
        if c.get('license') != 'CC-BY-4.0':
            continue
        cb = c['extent']['spatial']['bbox'][0]
        if not _intersects(bbox, cb):
            continue
        end = (c['extent'].get('temporal', {}).get('interval') or [[None, None]])[0][1] or ''
        options.append((end, url, c))
    options.sort(key=lambda o: o[0], reverse=True)  # newest survey first; older collections fill gaps
    to2193 = Transformer.from_crs('EPSG:4326', 'EPSG:2193', always_xy=True)
    mos = NativeMosaic(p['request_crs'], bbox, p['native_gsd_m']); requests = []; used = []
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_TIMEOUT='60', GDAL_HTTP_MAX_RETRY='3', CPL_VSIL_CURL_CACHE_SIZE=64 * 1024**2)
    for end, url, c in options:
        if np.isfinite(mos.values).mean() > 0.999:
            break
        cap = c.get('assets', {}).get('capture_area')
        if cap:
            data, _ = fetcher.get(urllib.parse.urljoin(url, cap['href']), max_bytes=32 * 1024**2); fc = json.loads(data)
            if fc.get('features') and not any(shape(f['geometry']).intersects(target) for f in fc['features']):
                continue
        items = [urllib.parse.urljoin(url, l['href']) for l in c['links'] if l['rel'] == 'item']
        chosen = linz_items_for(items, bbox, fetcher, to2193, p['max_items'])
        pasted = 0
        with rasterio.Env(**env):
            for item_url, it in chosen:
                href = urllib.parse.urljoin(item_url, (it['assets'].get('visual') or next(iter(it['assets'].values())))['href'])
                if not href.startswith(p['asset_host']):
                    raise ValueError('Unexpected LINZ asset host')
                with rasterio.open(href) as src:
                    if f'EPSG:{src.crs.to_epsg()}' != p['request_crs']:
                        raise ValueError('LINZ elevation COG in an unexpected CRS')
                    xmin = mos.xmin; ymax = mos.ymax; xmax = xmin + mos.width * mos.res; ymin = ymax - mos.height * mos.res
                    win = rasterio.windows.from_bounds(max(xmin, src.bounds.left), max(ymin, src.bounds.bottom), min(xmax, src.bounds.right),
                                                       min(ymax, src.bounds.top), src.transform).round_offsets().round_lengths()
                    if win.width <= 0 or win.height <= 0:
                        continue
                    data = _clean(src.read(1, window=win), src.nodata, p)
                    n = mos.paste(data, src.window_transform(win)); pasted += n
                    requests.append({'request': href, 'window': [int(win.col_off), int(win.row_off), int(win.width), int(win.height)], 'pasted_pixels': n})
        if pasted:
            lic = [pr['name'] for pr in c.get('providers', []) if 'licensor' in pr.get('roles', [])]
            used.append({'collection': url, 'title': c.get('title'), 'temporal': c['extent'].get('temporal'), 'licensors': lic,
                         'collection_license': c.get('license'), 'pasted_pixels': pasted})
    if not used:
        raise CoverageUnavailable('No CC-BY-4.0 LINZ ' + folder + ' collection intersects the window')
    return mos, requests, {'collections': used, 'catalog_sha256': cmeta['sha256']}


def fetch_usgs_opr(p, bbox, product, fetcher):
    if product != 'dtm':
        raise CoverageUnavailable('OPR adapter provides bare-earth DEMs only')
    import usgs_opr as opr
    cache = opr.open_cache()
    try:
        grid = opr.utm_grid(bbox, max(p['native_gsd_m'], 1.0))
        heights, receipt = opr.acquire(grid, cache)
    finally:
        cache.close()
    if receipt['status'] not in ('ok', 'partial'):
        raise CoverageUnavailable(f'OPR {receipt["status"]}: {receipt.get("code")}')
    mos = NativeMosaic.__new__(NativeMosaic)
    mos.crs, mos.res = grid.crs, grid.spacing; mos.xmin = grid.west - grid.spacing / 2; mos.ymax = grid.north + grid.spacing / 2
    mos.width, mos.height = grid.width, grid.height; mos.values = heights.astype(np.float32)
    return mos, [{'request': s.get('url'), 'contributed_pixels': s.get('contributed_pixels')} for s in receipt['sources']], \
        {'opr_receipt': {k: receipt.get(k) for k in ('status', 'code', 'coverage_fraction', 'vertical_datum', 'holds', 'range_budget')}}


ADAPTERS = {'wcs20': fetch_wcs20, 'wcs10': fetch_wcs10, 'wms_bil': fetch_wms_bil, 'linz_stac': fetch_linz, 'usgs_opr': fetch_usgs_opr}


# ------------------------------------------------------------------ public API
def acquire(provider, bbox, size, product, cache, registry=None):
    """One provider's elevation product on the EPSG:4326 output grid (own vertical reference, metres)."""
    validate_bbox(bbox)
    reg = registry or load_registry(); p = provider; width, height = size
    request = {'schema': 1, 'provider': p['id'], 'product': product, 'bbox': list(bbox), 'size': list(size),
               'service': _service(p, product) if p['adapter'] not in ('linz_stac', 'usgs_opr') else p.get('catalog', p['adapter'])}
    key = 'truthtracks://open-elevation-v1/' + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    hit = cache.get(key)
    if hit:
        meta = hit[1]
        with rasterio.io.MemoryFile(hit[0].read_bytes()) as mem, mem.open() as src:
            h = src.read(1).astype(np.float64)
        return h, np.isfinite(h), meta
    fetcher = Fetcher(cache, p, reg.get('user_agent', 'TruthTracks/0.1'))
    mos, requests, detail = ADAPTERS[p['adapter']](p, bbox, product, fetcher)
    heights, valid, method = mos.to_grid(bbox, width, height)
    lat = (bbox[1] + bbox[3]) / 2; lon = (bbox[0] + bbox[2]) / 2
    sw = local_point(bbox[1], bbox[0], lat, lon, digits=None); ne = local_point(bbox[3], bbox[2], lat, lon, digits=None)
    meta = {'provider': p['name'], 'provider_id': p['id'], 'product': product, 'source_profile': 'open_elevation_registry_v1',
            'elevation_type': 'bare-earth terrain (DTM)' if product == 'dtm' else 'surface model (DSM, first/last return incl. vegetation and buildings)',
            'license': p['licence_family'], 'license_url': p['licence_url'], 'licence_evidence': p.get('licence_evidence'),
            'attribution': p['attribution'], 'vintage': p.get('vintage'), 'vintage_year': p.get('vintage_year'),
            'native_resolution_m': p['native_gsd_m'], 'native_crs': mos.crs, 'resampling': method,
            'output_spacing_m': [(ne[0] - sw[0]) / width, (ne[1] - sw[1]) / height],
            'source_vertical_datum': p['vertical']['datum'], 'height_unit': 'metre',
            'response': {'extent': dict(zip(('xmin', 'ymin', 'xmax', 'ymax'), bbox)), 'width': width, 'height': height},
            'adapter': p['adapter'], 'adapter_detail': detail, 'sources': requests[:400], 'source_count': len(requests),
            'response_bytes': fetcher.bytes, 'observed_fraction': float(valid.mean()),
            'fetched_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}
    buf = io.BytesIO()
    with rasterio.io.MemoryFile() as mem:
        with mem.open(driver='GTiff', width=width, height=height, count=1, dtype='float32', crs='EPSG:4326',
                      transform=from_bounds(*bbox, width, height), nodata=np.nan, compress='deflate') as dst:
            dst.write(heights.astype(np.float32), 1)
        buf.write(mem.read())
    cache.put(key, buf.getvalue(), meta)
    return heights, valid, meta


def align(heights, provider, bbox, size, target_datum, cache, registry=None):
    """Convert provider heights to target_datum. Returns (heights, record). Raises DatumUnsupported."""
    reg = registry or load_registry(); v = provider['vertical']
    if v['datum'] == target_datum:
        return heights, {'operation': 'identity (same vertical datum)', 'source_datum': v['datum'], 'target_datum': target_datum}
    if target_datum != EGM2008 or not v.get('geoid'):
        raise DatumUnsupported(f'No documented conversion {v["datum"]} -> {target_datum}')
    grids = reg['geoid_grids']
    for k in (v['geoid'], 'egm2008'):
        g = grids[k]; geoid_alignment.GRIDS[k] = (g['url'], g['licence'], g['licence_url'])
    budget = geoid_alignment.RasterBudget(cache, maximum=48 * 1024**2, per_asset=24 * 1024**2, max_assets=2)
    # Geoids are smooth (arc-minute grids): sample them on a coarse lattice of the same bbox, then interpolate.
    coarse = (max(2, min(size[0], 65)), max(2, min(size[1], 65)))
    nat, nat_ref = geoid_alignment.sample_grid(v['geoid'], bbox, coarse, budget)
    egm, egm_ref = geoid_alignment.sample_grid('egm2008', bbox, coarse, budget)
    delta_c = nat - egm
    if not np.isfinite(delta_c).all() or np.abs(delta_c).max() > 30:
        raise DatumUnsupported('Unexpected national/global geoid difference')
    delta = np.zeros((size[1], size[0]))
    reproject(delta_c, delta, src_transform=from_bounds(*bbox, *coarse), src_crs='EPSG:4326', dst_transform=from_bounds(*bbox, *size),
              dst_crs='EPSG:4326', resampling=Resampling.bilinear)
    return heights + delta, {
        'operation': 'H_target = H_source + N_source_geoid - N_EGM2008 (bilinear PROJ CDN geoid grids; national ellipsoid frame '
                     '(ETRS89/NZGD2000/RGF93...) treated as WGS84 at the geoid-grid level)',
        'source_datum': v['datum'], 'target_datum': target_datum, 'shift_min_m': float(delta.min()), 'shift_max_m': float(delta.max()),
        'shift_mean_m': float(delta.mean()), 'grids': [dict(nat_ref, ellipsoid_frame=grids[v['geoid']]['ellipsoid_frame']),
                                                      dict(egm_ref, ellipsoid_frame='WGS84')],
        'range_budget': budget.summary(),
        'limitations': 'Geoid-model alignment, not surveyed accuracy (~cm-dm); no epoch/plate-motion or tide-system refinement.'}


def push_pull(values, valid):
    """Smooth harmonic-like fill of invalid pixels from valid ones (multiresolution push-pull)."""
    w = valid.astype(np.float64); v = np.where(valid, values, 0.0) * w
    levels = [(v, w)]
    while min(levels[-1][0].shape) > 2:
        a, b = levels[-1]; h, wd = a.shape
        ph, pw = h + (h & 1), wd + (wd & 1)
        a = np.pad(a, ((0, ph - h), (0, pw - wd))); b = np.pad(b, ((0, ph - h), (0, pw - wd)))
        levels.append((a.reshape(ph // 2, 2, pw // 2, 2).sum((1, 3)), b.reshape(ph // 2, 2, pw // 2, 2).sum((1, 3))))
    est = np.where(levels[-1][1] > 0, levels[-1][0] / np.maximum(levels[-1][1], 1e-12), np.nan)
    if np.isnan(est).all():
        return np.full(values.shape, np.nan)
    est[np.isnan(est)] = np.nanmean(est)
    for a, b in reversed(levels[:-1]):
        h, wd = a.shape
        up = np.kron(est, np.ones((2, 2)))[:h, :wd]
        from scipy.ndimage import uniform_filter
        up = uniform_filter(up, 3, mode='nearest')
        local = np.where(b > 0, a / np.maximum(b, 1e-12), up)
        alpha = np.clip(b, 0, 1)
        est = alpha * local + (1 - alpha) * up
    return est


def relax(est, holes, iterations=300):
    """Harmonic smoothing of the push-pull estimate inside holes (4-neighbour Jacobi, observed pixels fixed)."""
    if not holes.any():
        return est
    from scipy.ndimage import binary_dilation, find_objects, label
    out = est.copy(); lab, n = label(holes)
    for k, sl in enumerate(find_objects(lab), 1):
        r0, r1 = max(0, sl[0].start - 1), min(est.shape[0], sl[0].stop + 1); c0, c1 = max(0, sl[1].start - 1), min(est.shape[1], sl[1].stop + 1)
        sub = out[r0:r1, c0:c1]; m = lab[r0:r1, c0:c1] == k
        span = max(r1 - r0, c1 - c0)  # Jacobi needs ~span^2 sweeps to remove push-pull block structure
        for _ in range(int(min(iterations * 6, max(iterations, 0.6 * span * span))) if m.sum() < 250000 else iterations):
            p = np.pad(sub, 1, mode='edge')
            avg = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4
            sub[m] = avg[m]
        out[r0:r1, c0:c1] = sub
    return out


def fill_gaps(heights, valid, baseline, pixel_area_m2, surface_valid=None, small_area_m2=2500.0, structure_area_m2=60000.0):
    """Fill provider no-data. Holes whose surface model has data (building footprints, incl. joined urban blocks) or that
    are small (voids) are interpolated from the DTM itself (push-pull + harmonic relaxation); large holes without surface
    data (water, out-of-survey) follow the baseline + push-pulled residual. Returns (filled, quality uint8: 255 observed,
    128 interpolated, 64 baseline-guided, record)."""
    from scipy.ndimage import label
    filled = heights.copy(); q = np.full(heights.shape, 255, np.uint8)
    holes = ~valid
    if not holes.any():
        return filled, q, {'holes': 0}
    lab, n = label(holes); areas = np.bincount(lab.ravel()) * pixel_area_m2
    interp = holes & (areas[lab] <= small_area_m2)
    if surface_valid is not None:  # hole pixels the DSM sees = land under structures (not water / out of survey)
        seen = holes & surface_valid
        slab, sn = label(seen); sareas = np.bincount(slab.ravel()) * pixel_area_m2
        interp |= seen & (sareas[slab] <= structure_area_m2)
    big = holes & ~interp
    if interp.any():
        pp = relax(push_pull(heights, valid), interp); filled[interp] = pp[interp]; q[interp] = 128
    if big.any():
        res = relax(push_pull(np.where(valid, heights - baseline, 0), valid), big); filled[big] = baseline[big] + res[big]; q[big] = 64
    return filled, q, {'holes': int(n), 'interpolated_pixels': int(interp.sum()), 'baseline_guided_pixels': int(big.sum()),
                       'small_hole_max_area_m2': small_area_m2, 'structure_hole_max_area_m2': structure_area_m2,
                       'rule': 'interpolate from the DTM: holes <= small area, or hole pixels the DSM sees (structures; connected <= structure area); '
                               'else baseline DEM + push-pulled residual; harmonic relaxation inside every hole'}
