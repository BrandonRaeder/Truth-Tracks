"""MIT. Data-driven open imagery provider registry: coverage screening, ranking and generic adapters.

Registry: data/providers/imagery_registry_v1.json (licence evidence, attribution, endpoints, coverage envelopes).
Provider choice is by coverage metadata only: registry envelopes pre-screen, the live fetch decides (per-pixel no-data
/ alpha / HTTP 404 coverage, STAC/OAM footprints). Never Google/Bing/Esri/Mapbox basemaps; only official open
WMS/WMTS(XYZ)/COG/STAC endpoints, sequential polite requests with a per-provider minimum interval.

Adapters return (path, metadata) from tools/download_cache.DownloadCache exactly like spain_imagery/regional_imagery:
a PNG RGB on an EPSG:4326 output grid (bbox lon/lat, row 0 north) plus provider/licence/attribution/sources/coverage.
`existing_pipeline` providers (NAIP, DRAPP, PNOA, SWISSIMAGE) keep their dedicated tools and are only ranked here.
"""
import concurrent.futures as cf
import datetime as dt
import hashlib
import io
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from shapely.geometry import box, shape

from global_rasters import validate_bbox
from prepare_scene import local_point

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'data/providers/imagery_registry_v1.json'
MAX_BYTES_PER_REQUEST = 48 * 1024**2
MAX_BYTES_TOTAL = 768 * 1024**2
NODATA_TOLERANCE = 0.001


class CoverageUnavailable(ValueError):
    pass


def load_registry(path=REGISTRY):
    reg = json.loads(Path(path).read_text(encoding='utf-8'))
    if reg.get('schema_version') != 1:
        raise ValueError('Unsupported imagery registry schema')
    return reg


def _inside(bbox, env):
    return env[0] <= bbox[0] and env[1] <= bbox[1] and bbox[2] <= env[2] and bbox[3] <= env[3]


def _intersects(bbox, env):
    return env[0] < bbox[2] and bbox[0] < env[2] and env[1] < bbox[3] and bbox[1] < env[3]


def candidates(bbox, registry=None, statuses=('active',)):
    """Providers whose coverage envelope contains bbox, best first (GSD, vintage, licence rank)."""
    reg = registry or load_registry()
    ranks = reg['accepted_licence_families']
    out = []
    for p in reg['providers']:
        if p['status'] not in statuses or p.get('licence_family') not in ranks:
            continue
        if not any(_inside(bbox, e) for e in p.get('envelopes', [])):
            continue
        if any(_intersects(bbox, e) for e in p.get('exclusion_envelopes', [])):
            continue
        out.append(p)
    out.sort(key=lambda p: (p.get('rank_gsd_m', p['native_gsd_m']), -p.get('vintage_year', 0), ranks[p['licence_family']], p['id']))
    return out


def screen(bbox, registry=None):
    """Every registry entry whose envelope touches bbox, with the reason it is or is not used (for provenance)."""
    reg = registry or load_registry()
    rows = []
    for p in reg['providers']:
        if not any(_intersects(bbox, e) for e in p.get('envelopes', [])):
            continue
        rows.append({'id': p['id'], 'status': p['status'], 'native_gsd_m': p.get('native_gsd_m'),
                     'licence_family': p.get('licence_family'), 'contains_bbox': any(_inside(bbox, e) for e in p.get('envelopes', [])),
                     'reason': p.get('reason') or p.get('notes')})
    return rows


# ------------------------------------------------------------------ output grid
def output_grid(bbox, gsd, max_size):
    if not 256 <= max_size <= 8192:
        raise ValueError('Output dimension cap must be 256-8192')
    lat = (bbox[1] + bbox[3]) / 2; lon = (bbox[0] + bbox[2]) / 2
    sw = local_point(bbox[1], bbox[0], lat, lon, digits=None); ne = local_point(bbox[3], bbox[2], lat, lon, digits=None)
    metres = [ne[0] - sw[0], ne[1] - sw[1]]
    if max(metres) > 50000:
        raise ValueError('Imagery window exceeds the 50 km acquisition bound')
    native = [max(2, math.ceil(v / gsd)) for v in metres]
    scale = max(1.0, max(native) / max_size)
    size = [max(2, math.ceil(v / scale)) for v in native]
    return size, [metres[0] / size[0], metres[1] / size[1]], scale > 1


# ------------------------------------------------------------------ polite HTTP
class Fetcher:
    def __init__(self, cache, provider, user_agent):
        self.cache, self.p, self.ua = cache, provider, user_agent
        self.last = 0.0; self.bytes = 0; self.requests = 0

    def get(self, url, max_bytes=MAX_BYTES_PER_REQUEST, missing_ok=False):
        hit = self.cache.get(url)
        if hit:
            payload = hit[0].read_bytes(); self.bytes += len(payload)
            return payload, hit[1]
        wait = self.p.get('min_interval_s', 0.1) - (time.monotonic() - self.last)
        if wait > 0:
            time.sleep(wait)
        request = urllib.request.Request(url, headers={'User-Agent': self.ua})
        for attempt in range(4):
            try:
                self.last = time.monotonic(); self.requests += 1
                with urllib.request.urlopen(request, timeout=90) as r:
                    payload = r.read(max_bytes + 1)
                    ctype = r.headers.get('Content-Type')
                break
            except urllib.error.HTTPError as e:
                if missing_ok and e.code in (204, 404):
                    return None, {'status': e.code}
                if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                    raise
                time.sleep(min(30, 2 ** attempt * (3 if e.code == 429 else 1)))
            except (urllib.error.URLError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        if len(payload) > max_bytes:
            raise ValueError('Provider response exceeds the per-request byte bound')
        self.bytes += len(payload)
        if self.bytes > MAX_BYTES_TOTAL:
            raise ValueError('Provider responses exceed the total acquisition byte bound')
        _, meta = self.cache.put(url, payload, {'content_type': ctype})
        return payload, meta


def decode(payload, provider):
    """RGB + validity from a provider image (alpha, declared no-data colours)."""
    with Image.open(io.BytesIO(payload)) as im:
        im.load()
        has_alpha = im.mode in ('RGBA', 'LA') or (im.mode == 'P' and 'transparency' in im.info)
        rgba = np.asarray(im.convert('RGBA'))
    rgb = rgba[..., :3]
    valid = rgba[..., 3] == 255 if has_alpha else np.ones(rgb.shape[:2], bool)
    for colour in provider.get('nodata_rgb', []):
        flat = np.all(rgb == np.asarray(colour, np.uint8), axis=-1)
        if flat.any():
            # Only extended runs are no-data (a saturated roof pixel is not); 9x9 box of the exact colour.
            from scipy.ndimage import uniform_filter
            run = uniform_filter(flat.astype(np.float32), size=9, mode='nearest') > 0.999
            from scipy.ndimage import binary_dilation
            valid &= ~binary_dilation(run, iterations=4)
    return rgb, valid


def warp_to_grid(rgb, valid, src_transform, src_crs, bbox, width, height):
    dst_t = from_bounds(*bbox, width, height)
    out = np.zeros((3, height, width), np.float32)
    for b in range(3):
        reproject(rgb[..., b].astype(np.float32), out[b], src_transform=src_transform, src_crs=src_crs,
                  dst_transform=dst_t, dst_crs='EPSG:4326', resampling=Resampling.bilinear)
    v = np.zeros((height, width), np.float32)
    reproject(valid.astype(np.float32), v, src_transform=src_transform, src_crs=src_crs, dst_transform=dst_t,
              dst_crs='EPSG:4326', resampling=Resampling.bilinear, src_nodata=None, dst_nodata=0)
    return out, v > 0.999


# ------------------------------------------------------------------ adapters
def fetch_wms(p, bbox, width, height, spacing, fetcher):
    crs = p['request_crs']
    xmin, ymin, xmax, ymax = transform_bounds('EPSG:4326', crs, *bbox, densify_pts=21)
    lat = math.radians((bbox[1] + bbox[3]) / 2)
    unit = min(spacing) / (math.cos(lat) if crs == 'EPSG:3857' else 1.0)  # request at output spacing
    margin = 3 * unit
    xmin -= margin; ymin -= margin; xmax += margin; ymax += margin
    W = max(2, math.ceil((xmax - xmin) / unit)); H = max(2, math.ceil((ymax - ymin) / unit))
    if W * H > 12000 * 12000:
        raise ValueError('WMS window too large')
    rgb = np.zeros((H, W, 3), np.uint8); valid = np.zeros((H, W), bool)
    step = p.get('max_request_px', 2048); requests = []
    axis_swap = crs in ('EPSG:4326', 'EPSG:3301') and p.get('wms_version') == '1.3.0'  # northing-first CRS
    for r0 in range(0, H, step):
        for c0 in range(0, W, step):
            r1 = min(H, r0 + step); c1 = min(W, c0 + step)
            bx = [xmin + c0 * unit, ymax - r1 * unit, xmin + c1 * unit, ymax - r0 * unit]
            order = [bx[1], bx[0], bx[3], bx[2]] if axis_swap else bx
            q = {'SERVICE': 'WMS', 'VERSION': p.get('wms_version', '1.3.0'), 'REQUEST': 'GetMap', 'LAYERS': p['layer'],
                 'STYLES': '', 'CRS' if p.get('wms_version', '1.3.0') == '1.3.0' else 'SRS': crs,
                 'BBOX': ','.join('%.4f' % v for v in order), 'WIDTH': c1 - c0, 'HEIGHT': r1 - r0,
                 'FORMAT': p.get('format', 'image/png'), 'TRANSPARENT': 'TRUE'}
            url = p['endpoint'] + '?' + urllib.parse.urlencode(q)
            payload, meta = fetcher.get(url)
            if not payload or not payload[:8].startswith((b'\x89PNG', b'\xff\xd8')):
                raise CoverageUnavailable('WMS returned no image (service exception)')
            a, v = decode(payload, p)
            if a.shape[:2] != (r1 - r0, c1 - c0):
                raise ValueError('WMS returned an unexpected image size')
            rgb[r0:r1, c0:c1] = a; valid[r0:r1, c0:c1] = v
            requests.append({'request': url, 'sha256': meta['sha256'], 'bytes': meta.get('bytes'), 'valid_fraction': round(float(v.mean()), 5)})
    src_t = rasterio.transform.from_origin(xmin, ymax, unit, unit)
    out, ok = warp_to_grid(rgb, valid, src_t, crs, bbox, width, height)
    return out, ok, requests, {'request_crs': crs, 'request_spacing': unit}


def _lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def fetch_xyz(p, bbox, width, height, spacing, fetcher):
    lat = (bbox[1] + bbox[3]) / 2
    z = min(p['max_zoom'], max(1, math.ceil(math.log2(156543.03392 * math.cos(math.radians(lat)) / min(spacing)))))
    x0, y0 = _lonlat_to_tile(bbox[0], bbox[3], z); x1, y1 = _lonlat_to_tile(bbox[2], bbox[1], z)
    tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
    count = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
    if count > p.get('max_tiles', 1600):
        raise ValueError('XYZ window needs too many tiles; lower the output cap')
    rgb = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    valid = np.zeros(rgb.shape[:2], bool); requests = []; missing = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            url = p['template'].format(z=z, x=tx, y=ty)
            payload, meta = fetcher.get(url, max_bytes=4 * 1024**2, missing_ok=True)
            if payload is None:
                missing += 1; continue
            a, v = decode(payload, p)
            if a.shape[:2] != (256, 256):
                raise ValueError('Unexpected tile size')
            r0 = (ty - ty0) * 256; c0 = (tx - tx0) * 256
            rgb[r0:r0 + 256, c0:c0 + 256] = a; valid[r0:r0 + 256, c0:c0 + 256] = v
            requests.append({'request': url, 'sha256': meta['sha256']})
    world = 2 * math.pi * 6378137; res = world / 256 / 2 ** z
    src_t = rasterio.transform.from_origin(-world / 2 + tx0 * 256 * res, world / 2 - ty0 * 256 * res, res, res)
    out, ok = warp_to_grid(rgb, valid, src_t, 'EPSG:3857', bbox, width, height)
    return out, ok, requests, {'zoom': z, 'tiles': count, 'missing_tiles': missing, 'tile_spacing_m_at_lat': res * math.cos(math.radians(lat))}


COG_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_TIMEOUT='60', GDAL_HTTP_MAX_RETRY='3', GDAL_HTTP_RETRY_DELAY='2',
               GDAL_HTTP_MULTIRANGE='YES', GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES', CPL_VSIL_CURL_CACHE_SIZE=64 * 1024**2,
               VSI_CACHE='TRUE', VSI_CACHE_SIZE=32 * 1024**2)
COG_WINDOW_CACHE = 'truthtracks://cog-window-v1/'


def _cog_window(url, bbox, width, height):
    """One COG read for an EPSG:4326 output grid: the coarsest overview level whose pixels are not coarser than the
    output spacing (a 20 km context at ~10 m reads a ~5 m overview, never the 7.5 cm base), only the window covering bbox
    (+2 px margin; HTTP range requests of the COG's internal tiles), RGB + validity (own alpha / mask). Returns
    (rgb uint8 [3,h,w], valid bool [h,w], window transform, crs, info) or None when the COG misses the bbox / is not RGB8."""
    from rasterio.enums import ColorInterp
    from rasterio.windows import from_bounds as win_from_bounds, Window
    with rasterio.Env(**COG_ENV):
        with rasterio.open(url) as src:
            if src.count < 3 or src.dtypes[0] != 'uint8':
                return None
            left, bottom, right, top = transform_bounds('EPSG:4326', src.crs, *bbox, densify_pts=21)
            target = min((right - left) / width, (top - bottom) / height)   # output spacing in source units
            native = abs(src.res[0])
            factors = [f for f in (src.overviews(1) or []) if native * f <= 1.05 * target]
            level = len(factors) - 1 if factors else -1
            factor = factors[-1] if factors else 1
            own_alpha = ColorInterp.alpha in src.colorinterp
            alpha_band = list(src.colorinterp).index(ColorInterp.alpha) + 1 if own_alpha else None
        kw = {'overview_level': level} if level >= 0 else {}
        with rasterio.open(url, **kw) as src:
            res = abs(src.transform.a)
            m = 2 * res
            l, b_, r, t = max(left - m, src.bounds.left), max(bottom - m, src.bounds.bottom), min(right + m, src.bounds.right), min(top + m, src.bounds.top)
            if r <= l or t <= b_:
                return None
            win = win_from_bounds(l, b_, r, t, src.transform)
            c0, r0 = max(0, int(math.floor(win.col_off))), max(0, int(math.floor(win.row_off)))
            c1 = min(src.width, int(math.ceil(win.col_off + win.width))); r1 = min(src.height, int(math.ceil(win.row_off + win.height)))
            if c1 - c0 < 1 or r1 - r0 < 1:
                return None
            win = Window(c0, r0, c1 - c0, r1 - r0)
            rgb = src.read([1, 2, 3], window=win)
            valid = (src.read(alpha_band, window=win) > 0) if alpha_band else (src.read_masks(1, window=win) > 0)
            return rgb, valid, src.window_transform(win), src.crs, {'overview_factor': int(factor), 'read_px': [int(c1 - c0), int(r1 - r0)],
                                                                     'read_gsd_m': round(res, 4), 'native_gsd_m': native}


def _read_cogs(urls, bbox, width, height, cache=None, workers=4):
    """Mosaic RGB COGs (first URL wins per pixel) onto the EPSG:4326 output grid. Overview level matched to the output
    spacing, windowed range reads, `workers` concurrent COG reads (provider limit), decoded windows cached in the download
    cache (keyed by URL + bbox + output size) so re-runs and retries do not touch the network."""
    out = np.zeros((3, height, width), np.float32); ok = np.zeros((height, width), bool); used = []
    dst_t = from_bounds(*bbox, width, height)
    keys = {u: COG_WINDOW_CACHE + hashlib.sha256(json.dumps([u, [round(v, 9) for v in bbox], width, height]).encode()).hexdigest() for u in urls}
    windows = {}
    for u in urls:  # the SQLite-backed cache is used from this thread only
        hit = cache.get(keys[u]) if cache is not None else None
        if hit:
            z = np.load(io.BytesIO(hit[0].read_bytes()), allow_pickle=False)
            windows[u] = (z['rgb'], z['valid'], rasterio.Affine(*z['transform'][:6]), rasterio.crs.CRS.from_wkt(str(z['crs'])),
                          json.loads(str(z['info']))) if z['rgb'].size else None
    todo = [u for u in urls if u not in windows]
    if todo:
        with cf.ThreadPoolExecutor(max(1, min(int(workers), len(todo)))) as pool:
            for u, w in zip(todo, pool.map(lambda x: _cog_window(x, bbox, width, height), todo)):
                windows[u] = w
                if cache is not None:
                    buf = io.BytesIO()
                    if w is None:
                        np.savez(buf, rgb=np.zeros(0, np.uint8))
                    else:
                        np.savez_compressed(buf, rgb=w[0], valid=w[1], transform=np.array(tuple(w[2])[:6]), crs=np.array(w[3].to_wkt()),
                                            info=np.array(json.dumps(w[4])))
                    cache.put(keys[u], buf.getvalue(), {'kind': 'cog_window_v1', 'source': u})
    for u in urls:
        w = windows.get(u)
        if w is None or ok.all():
            continue
        rgb, valid, src_t, src_crs, info = w
        vals = np.zeros((3, height, width), np.float32); vf = valid.astype(np.float32)
        for k in range(3):  # validity-premultiplied: tile seams / masked edges never darken (no blend with no-data pixels)
            reproject(rgb[k].astype(np.float32) * vf, vals[k], src_transform=src_t, src_crs=src_crs, dst_transform=dst_t, dst_crs='EPSG:4326',
                      resampling=Resampling.bilinear, src_nodata=None, dst_nodata=0)
        v = np.zeros((height, width), np.float32)
        reproject(vf, v, src_transform=src_t, src_crs=src_crs, dst_transform=dst_t, dst_crs='EPSG:4326',
                  resampling=Resampling.bilinear, src_nodata=None, dst_nodata=0)
        take = (v > 0.25) & ~ok
        vals[:, take] /= v[take]
        take &= vals.sum(0) > 0
        out[:, take] = vals[:, take]; ok |= take
        used.append({'url': u, 'contributed_pixels': int(take.sum()), **info})
    return out, ok, used


def fetch_oam(p, bbox, width, height, spacing, fetcher):
    q = urllib.parse.urlencode({'bbox': ','.join('%.6f' % v for v in bbox), 'limit': 100})
    payload, meta = fetcher.get(p['endpoint'] + '?' + q, max_bytes=8 * 1024**2)
    results = json.loads(payload).get('results', [])
    target = box(*bbox); chosen = []
    for r in results:
        lic = (r.get('license') or (r.get('properties') or {}).get('license') or '').strip()
        if not lic:
            # OIN policy (openaerialmap.org/about): "All imagery contained in OIN is licensed CC-BY 4.0".
            lic = p.get('missing_licence_default', '')
        url = r.get('uuid') or ''
        if lic not in p['accept_licences'] or not url.startswith(tuple(p['asset_hosts'])) or not url.endswith('.tif'):
            continue
        if not r.get('gsd') or r['gsd'] > p['max_gsd_m'] or not r.get('geojson'):
            continue
        if not shape(r['geojson']).buffer(1e-7).covers(target):
            continue
        chosen.append(r)
    if not chosen:
        raise CoverageUnavailable('No openly licensed OpenAerialMap image covers the whole window')
    chosen.sort(key=lambda r: (r['gsd'], -(dt.datetime.fromisoformat(r['acquisition_end'].replace('Z', '+00:00')).timestamp() if r.get('acquisition_end') else 0)))
    out, ok, used = _read_cogs([r['uuid'] for r in chosen[:3]], bbox, width, height, fetcher.cache, p.get('max_concurrency', 2))
    detail = [{'title': r.get('title'), 'provider': r.get('provider'), 'license': r.get('license') or p.get('missing_licence_default'),
               'license_source': 'image record' if r.get('license') else 'OIN default (no per-image licence field)', 'gsd': r.get('gsd'),
               'acquisition_start': r.get('acquisition_start'), 'acquisition_end': r.get('acquisition_end'), 'url': r['uuid']}
              for r in chosen[:3]]
    return out, ok, used, {'catalog_request': meta.get('request'), 'catalog_sha256': meta['sha256'], 'images': detail}


def fetch_linz(p, bbox, width, height, spacing, fetcher):
    from pyproj import Transformer
    base = p['catalog'].rsplit('/', 1)[0] + '/'
    payload, cmeta = fetcher.get(p['catalog'], max_bytes=16 * 1024**2)
    children = [l['href'] for l in json.loads(payload)['links'] if l['rel'] == 'child'][:p['max_collections']]
    children = [c for c in children if '/rgb/' in c]

    urls = [u for u in (urllib.parse.urljoin(base, h) for h in children) if u.startswith(p['asset_host'])]
    cols, missing = [], []
    for u in urls:  # the SQLite-backed cache is used from this thread only
        hit = fetcher.cache.get(u)
        if hit:
            cols.append((u, json.loads(hit[0].read_bytes())))
        else:
            missing.append(u)
    with cf.ThreadPoolExecutor(4) as pool:  # public S3 static catalogue; bounded one-time listing
        for u, (data, _) in zip(missing, pool.map(lambda x: fetch_plain(x, fetcher.ua), missing)):
            fetcher.cache.put(u, data, {}); cols.append((u, json.loads(data)))
    target = box(*bbox); options = []
    for url, c in cols:
        if c.get('license') != 'CC-BY-4.0' or not c.get('gsd'):
            continue
        cb = c['extent']['spatial']['bbox'][0]
        if not _inside(bbox, cb):
            continue
        end = (c['extent'].get('temporal', {}).get('interval') or [[None, None]])[0][1] or ''
        options.append((float(c['gsd']), end, url, c))
    # Rank by the GSD the output can use: a 20 km context at ~10 m reads overviews, so every collection finer than half the
    # output spacing ties and the newest survey (fewest tiles on ties: coarser GSD) wins; core windows keep finest-first.
    usable = 0.5 * min(spacing)
    options.sort(key=lambda o: (max(o[0], usable), ''.join(chr(255 - ord(ch)) for ch in o[1]), -o[0]))
    overview = min(spacing) >= 8 * min(o[0] for o in options) if options else False
    limit = p['max_items'] * (4 if overview else 1)   # overview reads are a few hundred KB per COG
    to2193 = Transformer.from_crs('EPSG:4326', 'EPSG:2193', always_xy=True)
    for gsd, end, url, c in options[:6]:
        cap = c.get('assets', {}).get('capture_area')
        if cap:
            data, _ = fetcher.get(urllib.parse.urljoin(url, cap['href']), max_bytes=32 * 1024**2)
            area = shape(json.loads(data)['features'][0]['geometry']) if json.loads(data).get('features') else None
            if area is not None and not area.buffer(1e-7).covers(target):
                continue
        items = [urllib.parse.urljoin(url, l['href']) for l in c['links'] if l['rel'] == 'item']
        try:
            chosen = linz_items_for(items, bbox, fetcher, to2193, limit)
        except ValueError:  # too many tiles at this collection's sheet scale: try the next collection
            continue
        if not chosen:
            continue
        from shapely.ops import unary_union
        if not unary_union([box(*it['bbox']) for _, it in chosen if it.get('bbox')]).buffer(1e-6).covers(target):
            continue  # the collection has no tiles over part of the window (sea, outside the survey): no COG reads
        hrefs = [urllib.parse.urljoin(u, it['assets']['visual']['href']) for u, it in chosen]
        if not all(h.startswith(p['asset_host']) for h in hrefs):
            raise ValueError('Unexpected LINZ asset host')
        out, ok, used = _read_cogs(hrefs, bbox, width, height, fetcher.cache, p.get('max_concurrency', 4))
        if ok.mean() < 1 - NODATA_TOLERANCE:
            continue
        lic = [pr['name'] for pr in c.get('providers', []) if 'licensor' in pr.get('roles', [])]
        return out, ok, used, {'collection': url, 'title': c.get('title'), 'gsd': gsd, 'temporal': c['extent'].get('temporal'),
                               'licensors': lic, 'collection_license': c.get('license'), 'catalog_sha256': cmeta['sha256']}
    raise CoverageUnavailable('No CC-BY-4.0 LINZ RGB collection fully covers the window')


def fetch_plain(url, ua):
    req = urllib.request.Request(url, headers={'User-Agent': ua})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read(32 * 1024**2), {}
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 4:
                raise
            time.sleep(1.5 * 2 ** attempt)


def linz_items_for(items, bbox, fetcher, to2193, limit):
    """LINZ tiles are named SHEET_SCALE_RRCC (NZ Topo50 sheet 24 x 36 km split into (50000/scale)^2 tiles).
    One item per sheet calibrates that sheet's origin; only tiles intersecting the bbox are then fetched."""
    import re
    sheets = {}
    for u in items:
        m = re.search(r'/([A-Z]{2}\d{2})_(\d+)_(\d+)\.json$', u)
        if m:
            sheets.setdefault(m.group(1), []).append((u, int(m.group(2)), m.group(3)))
    xs, ys = to2193.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    tb = (min(xs), min(ys), max(xs), max(ys)); chosen = []

    def load(u):
        hit = fetcher.cache.get(u)
        if hit:
            return json.loads(hit[0].read_bytes())
        data, _ = fetch_plain(u, fetcher.ua); fetcher.cache.put(u, data, {}); return json.loads(data)
    for sheet, entries in sorted(sheets.items()):
        u, scale, rc = entries[0]
        n = 50000 // scale; half = len(rc) // 2
        if n <= 0 or half == 0:
            continue
        tw, th = 24000 / n, 36000 / n
        it = load(u); b = it['bbox']
        cx, cy = to2193.transform((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        r, c = int(rc[:half]), int(rc[half:])
        west = cx - (c - 0.5) * tw; north = cy + (r - 0.5) * th
        if west > tb[2] or west + 24000 < tb[0] or north < tb[1] or north - 36000 > tb[3]:
            continue
        want = {(rr, cc) for rr in range(1, n + 1) for cc in range(1, n + 1)
                if west + (cc - 1) * tw < tb[2] and west + cc * tw > tb[0] and north - rr * th < tb[3] and north - (rr - 1) * th > tb[1]}
        for u2, s2, rc2 in entries:
            h2 = len(rc2) // 2
            if (int(rc2[:h2]), int(rc2[h2:])) in want:
                chosen.append((u2, load(u2)))
                if len(chosen) > limit:
                    raise ValueError('LINZ window needs too many tiles')
    return chosen


ADAPTERS = {'wms': fetch_wms, 'xyz': fetch_xyz, 'oam': fetch_oam, 'linz_stac': fetch_linz}


# ------------------------------------------------------------------ public API
def acquire(provider, bbox, cache, max_size=8192, registry=None):
    """Fetch one provider's RGB window on the EPSG:4326 output grid; raise CoverageUnavailable if not fully covered."""
    validate_bbox(bbox)
    reg = registry or load_registry()
    p = provider
    size, spacing, capped = output_grid(bbox, p['native_gsd_m'], max_size)
    width, height = size
    request = {'schema': 1, 'provider': p['id'], 'endpoint': p.get('endpoint') or p.get('template') or p.get('catalog'),
               'layer': p.get('layer'), 'bbox': list(bbox), 'size': size}
    key = 'truthtracks://open-imagery-v1/' + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    hit = cache.get(key)
    if hit:
        return hit
    fetcher = Fetcher(cache, p, reg.get('user_agent', 'TruthTracks/0.1'))
    out, ok, requests, detail = ADAPTERS[p['adapter']](p, bbox, width, height, spacing, fetcher)
    missing = float((~ok).mean())
    if missing > NODATA_TOLERANCE:
        raise CoverageUnavailable(f'{p["id"]}: {missing:.2%} of the window has no imagery (> {NODATA_TOLERANCE:.1%})')
    quality = np.full((height, width), 255, np.uint8)
    if missing:
        from scipy.ndimage import distance_transform_edt
        _, (iy, ix) = distance_transform_edt(~ok, return_indices=True)
        out[:, ~ok] = out[:, iy[~ok], ix[~ok]]; quality[~ok] = 64
    buf = io.BytesIO(); Image.fromarray(np.moveaxis(np.clip(np.rint(out), 0, 255).astype(np.uint8), 0, 2)).save(buf, format='PNG')
    qb = io.BytesIO(); Image.fromarray(quality).save(qb, format='PNG'); qp = qb.getvalue(); qh = hashlib.sha256(qp).hexdigest()
    qpath = ROOT / 'data/rasters' / ('open_imagery_quality_' + qh[:16] + '.png'); qpath.parent.mkdir(parents=True, exist_ok=True); qpath.write_bytes(qp)
    meta = {'provider': p['name'], 'provider_id': p['id'], 'source_profile': 'open_imagery_registry_v1',
            'license': p['licence_family'], 'license_url': p['licence_url'], 'licence_evidence': p.get('licence_evidence'),
            'attribution': p['attribution'], 'vintage': p.get('vintage'), 'vintage_year': p.get('vintage_year'),
            'native_resolution_m': p['native_gsd_m'], 'output_spacing_m': spacing, 'runtime_resolution_capped': capped,
            'maximum_dimension': max_size, 'format': 'PNG',
            'response': {'extent': dict(zip(('xmin', 'ymin', 'xmax', 'ymax'), bbox)), 'width': width, 'height': height},
            'crop': request, 'adapter': p['adapter'], 'adapter_detail': detail,
            'sources': requests[:400], 'source_count': len(requests), 'response_bytes': fetcher.bytes,
            'coverage': {'required_pixels': width * height, 'observed_pixels': int(ok.sum()), 'filled_pixels': int((~ok).sum()),
                         'verification': 'Per-pixel provider alpha / declared no-data colour runs / missing tiles / COG alpha warped to the output grid; <= 0.1% gaps filled from the nearest observed pixel (quality 64).'},
            'quality_mask': {'file': qpath.relative_to(ROOT).as_posix(), 'sha256': qh, 'observed_value': 255, 'filled_value': 64},
            'fetched_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'selection': 'tools/imagery_providers.py: registry candidates by envelope, ranked by native GSD, vintage, licence; first fully covered provider wins.',
            'limitations': ['Orthorectified display RGB with baked lighting; not calibrated albedo.',
                            'Vintage is the provider-declared campaign range unless the adapter reports per-source dates (OAM, LINZ).',
                            'Output spacing and runtime texture cap can be coarser than the native GSD.',
                            'Aerial date/season can differ from terrain, OSM and land-cover evidence.']}
    return cache.put(key, buf.getvalue(), meta)


def best_available(bbox, cache, max_size=8192, registry=None, exclude=()):
    """Try ranked active providers; returns (path, meta, attempts) or (None, None, attempts)."""
    reg = registry or load_registry(); attempts = []
    for p in candidates(bbox, reg):
        if p['id'] in exclude:
            continue
        try:
            path, meta = acquire(p, bbox, cache, max_size, reg)
            attempts.append({'id': p['id'], 'status': 'selected'})
            return path, meta, attempts
        except CoverageUnavailable as error:
            attempts.append({'id': p['id'], 'status': 'incomplete_coverage', 'reason': str(error)[:200]})
        except (urllib.error.URLError, OSError, ValueError, rasterio.errors.RasterioError) as error:
            attempts.append({'id': p['id'], 'status': 'error', 'reason': (type(error).__name__ + ': ' + str(error))[:200]})
    return None, None, attempts
