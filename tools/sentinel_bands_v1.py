"""MIT. Sentinel-2 red / near-infrared (B04 / B08, 10 m) evidence for a scene whose core imagery is a Sentinel-2 mosaic.

  sentinel_bands_v1.py data/scenes/<parent>.json [...]

Reads B04 + B08 of the overpass that supplied most of the scene's RGB mosaic (`terrain.imagery_source.sources[0]`, the
same tile(s) and the same EPSG:4326 output grid / bilinear warp as the RGB request), checks per pixel that the red band
matches the published RGB (pixels filled from other overpasses, cloud, or other dates are marked invalid), and writes
data/rasters/sentinel_bands_v1/bands_<sha16>.npz (red, nir = BOA reflectance float32; valid bool) plus an index entry
keyed by the sha256 of the scene's imagery file. The parent scene is never modified; tools/prepare_surface_classes.py
picks the evidence up through that index (NDVI on the guided 1 m grid, tools/guided_upsample_v1.py).
Licence: Copernicus Sentinel data, free, full and open; attribution 'Contains modified Copernicus Sentinel data'.
"""
import datetime as dt
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
OUT = ROOT / 'data/rasters/sentinel_bands_v1'
INDEX = OUT / 'index.json'
SCALE = 1e-4  # Earth Search sentinel-2-l2a COGs: reflectance x 10000, offset-free (see sentinel_season_v2.BOA_OFFSET_POLICY)
PREFIX = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def index():
    return json.loads(INDEX.read_text()) if INDEX.exists() else {}


def tile_dirs(source):
    urls = list(source.get('urls') or []) + ([source['url']] if source.get('url') else [])
    dirs = []
    for u in urls:
        if not u.startswith(PREFIX) or '..' in u:
            raise ValueError('unexpected Sentinel-2 asset URL')
        d = u.rsplit('/', 1)[0]
        if d not in dirs:
            dirs.append(d)
    return dirs


def read_band(dirs, band, bbox, width, height):
    import global_rasters as gr
    out = np.full((height, width), np.nan, np.float32)
    urls = []
    for d in dirs:
        v, _, url = gr.read_asset({'href': f'{d}/{band}.tif'}, 'imagery', bbox, width, height, [1])
        take = np.isnan(out) & np.isfinite(v[0]) & (v[0] > 0)
        out[take] = v[0][take] * SCALE
        urls.append(url)
        if np.isfinite(out).all():
            break
    return out, urls


def red_from_rgb(img, provider):
    """Published red channel -> BOA reflectance (BOA mosaics exactly; TCI mosaics only up to a monotone stretch)."""
    if 'BOA' in (provider or ''):
        import sentinel_season_v2 as s2
        return s2.boa_reflectance(img[..., 0]), 'boa_exact'
    return img[..., 0].astype(np.float32), 'tci_display'


def consistency(red_rgb, red_ref, kind):
    ok = np.isfinite(red_ref)
    if kind == 'boa_exact':
        return ok & (np.abs(red_rgb - red_ref) <= 0.006 + 0.08 * red_ref)
    # TCI: display stretch of the same reflectance -> robust linear fit on the unclipped range, 3 MAD residual gate
    m = ok & (red_rgb > 2) & (red_rgb < 250)
    if m.sum() < 200:
        return ok
    a, b = np.polyfit(red_ref[m], red_rgb[m], 1)
    res = red_rgb - (a * red_ref + b)
    mad = float(np.median(np.abs(res[m] - np.median(res[m])))) + 1e-3
    return ok & ((np.abs(res) <= 3 * 1.4826 * mad + 2) | (red_rgb >= 250))


def fetch(scene_path):
    import rasterio
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8-sig'))
    t = scene['terrain']; src = t.get('imagery_source') or {}
    if 'Sentinel-2' not in (src.get('provider') or '') or not src.get('sources'):
        return {'scene': str(scene_path), 'status': 'not_sentinel'}
    img_path = ROOT / t['imagery_file']; img_sha = sha(img_path)
    idx = index()
    if img_sha in idx and (ROOT / idx[img_sha]['file']).exists():
        return dict(idx[img_sha], status='cached')
    img = np.asarray(Image.open(img_path).convert('RGB'))
    resp = src['response']; e = resp['extent']
    bbox = (e['xmin'], e['ymin'], e['xmax'], e['ymax']); width, height = int(resp['width']), int(resp['height'])
    if (height, width) != img.shape[:2]:
        raise ValueError('imagery size differs from the recorded Sentinel-2 request')
    primary = src['sources'][0]
    dirs = tile_dirs(primary)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='2', GDAL_HTTP_TIMEOUT='60'):
        red, ru = read_band(dirs, 'B04', bbox, width, height)
        nir, nu = read_band(dirs, 'B08', bbox, width, height)
    red_rgb, kind = red_from_rgb(img, src.get('provider'))
    valid = consistency(red_rgb, red, kind) & np.isfinite(nir) & (nir > 0)
    buf = io.BytesIO()
    np.savez_compressed(buf, red=np.nan_to_num(red).astype(np.float32), nir=np.nan_to_num(nir).astype(np.float32), valid=valid)
    data = buf.getvalue(); digest = hashlib.sha256(data).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'bands_{digest[:16]}.npz'
    path.write_bytes(data)
    rec = {'file': path.relative_to(ROOT).as_posix(), 'sha256': digest, 'imagery_file': t['imagery_file'], 'imagery_sha256': img_sha,
           'overpass': primary.get('overpass') or primary.get('acquisition_datetime'), 'bands': {'red': 'B04', 'nir': 'B08'},
           'urls': ru + nu, 'grid': {'bbox_lonlat': list(bbox), 'width': width, 'height': height, 'warp': 'EPSG:4326 bilinear (as the RGB request)'},
           'units': 'BOA reflectance (DN x 1e-4, offset-free)', 'red_check': kind, 'valid_share': round(float(valid.mean()), 4),
           'licence': 'Copernicus Sentinel data, free, full and open', 'attribution': 'Contains modified Copernicus Sentinel data',
           'generator': 'tools/sentinel_bands_v1.py', 'generator_sha256': sha(__file__),
           'fetched_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}
    idx = index(); idx[img_sha] = rec
    INDEX.write_text(json.dumps(idx, indent=1) + '\n')
    return dict(rec, status='fetched')


def lookup(scene):
    """(red, nir, valid) on the scene imagery grid + record, or (None, None) when no evidence was fetched."""
    t = scene['terrain']
    f = ROOT / (t.get('imagery_file') or '')
    if not f.is_file():
        return None, None
    rec = index().get(sha(f))
    if not rec or not (ROOT / rec['file']).exists() or sha(ROOT / rec['file']) != rec['sha256']:
        return None, None
    with np.load(ROOT / rec['file'], allow_pickle=False) as z:
        return (z['red'], z['nir'], z['valid']), rec


if __name__ == '__main__':
    for p in sys.argv[1:]:
        r = fetch(p)
        print(json.dumps({k: r.get(k) for k in ('status', 'file', 'overpass', 'valid_share', 'red_check')}))
