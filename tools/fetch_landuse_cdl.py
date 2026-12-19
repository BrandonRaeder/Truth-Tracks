"""Bounded USDA NASS Cropland Data Layer crop for a CONUS scene (optional land-use input).

Reads one small window of the CDL COG published on Microsoft Planetary Computer
(collection usda-cdl, public domain) and resamples it (nearest, categorical) to
a 10 m grid on the scene's ground_materials extent. Writes
data/landuse/cdl_<scene>_<sha16>.png + data/landuse/cdl_<scene>.json (spec read by
tools/prepare_surface_classes.py). The scene file itself is never modified.

  python tools/fetch_landuse_cdl.py data/scenes/farm_iowa_rural.json [--year 2021]
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/landuse'
STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
SIGN = 'https://planetarycomputer.microsoft.com/api/sas/v1/sign?'
LICENSE = 'Public domain (USDA NASS Cropland Data Layer); attribution: USDA National Agricultural Statistics Service'


def local_lonlat(origin, east, north):
    lat0, lon0 = origin['latitude'], origin['longitude']
    phi = math.radians(lat0)
    den = 1 - 6.69437999014e-3 * math.sin(phi) ** 2
    meridian = 6378137 * (1 - 6.69437999014e-3) / den ** 1.5
    prime = 6378137 / math.sqrt(den)
    return lon0 + east / (prime * math.cos(phi)) * 180 / math.pi, lat0 + north / meridian * 180 / math.pi


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('scene', type=Path)
    ap.add_argument('--year', type=int, default=2021)
    ap.add_argument('--spacing', type=float, default=10.0)
    a = ap.parse_args()
    scene = json.loads(a.scene.read_text(encoding='utf-8-sig'))
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    if not (24 <= lat <= 50 and -125 <= lon <= -66):
        print(json.dumps({'status': 'outside_conus'}))
        return 0
    ext = scene['ground_materials']['extent_m']
    W = math.ceil((ext['east_m'] - ext['west_m']) / a.spacing)
    H = math.ceil((ext['north_m'] - ext['south_m']) / a.spacing)
    east = ext['west_m'] + (np.arange(W) + .5) / W * (ext['east_m'] - ext['west_m'])
    north = ext['north_m'] - (np.arange(H) + .5) / H * (ext['north_m'] - ext['south_m'])
    lons, _ = local_lonlat(scene['origin'], east, 0.0)
    _, lats = local_lonlat(scene['origin'], 0.0, north)
    bbox = [float(lons.min()), float(lats.min()), float(lons.max()), float(lats.max())]
    body = json.dumps({'collections': ['usda-cdl'], 'bbox': bbox, 'limit': 50}).encode()
    req = urllib.request.Request(STAC, data=body, headers={'Content-Type': 'application/json'})
    feats = json.load(urllib.request.urlopen(req, timeout=60))['features']
    items = [f for f in feats if f['id'].startswith('cropland_%d_' % a.year) and 'cropland' in f['assets']]
    if not items:
        print(json.dumps({'status': 'no_item', 'year': a.year}))
        return 1
    item = items[0]
    href = item['assets']['cropland']['href']
    signed = json.load(urllib.request.urlopen(SIGN + urllib.parse.urlencode({'href': href}), timeout=30))['href']
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import from_bounds
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='2', GDAL_HTTP_TIMEOUT='60'):
        with rasterio.open(signed) as src:
            tr = Transformer.from_crs(4326, src.crs, always_xy=True)
            LON, LAT = np.meshgrid(lons, lats)
            X, Y = tr.transform(LON, LAT)
            pad = 2 * abs(src.transform.a)
            win = from_bounds(X.min() - pad, Y.min() - pad, X.max() + pad, Y.max() + pad, src.transform).round_offsets().round_lengths()
            if win.width * win.height > 4_000_000:
                raise ValueError('CDL window unexpectedly large')
            data = src.read(1, window=win)
            wt = src.window_transform(win)
            col = np.floor((X - wt.c) / wt.a).astype(int)
            row = np.floor((Y - wt.f) / wt.e).astype(int)
            ok = (row >= 0) & (row < data.shape[0]) & (col >= 0) & (col < data.shape[1])
            out = np.zeros((H, W), np.uint8)
            out[ok] = data[row[ok], col[ok]]
            native = abs(src.transform.a)
            crs = str(src.crs)
    buf = io.BytesIO()
    Image.fromarray(out, 'L').save(buf, format='PNG')
    payload = buf.getvalue()
    sha = hashlib.sha256(payload).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    name = scene['name']
    png = OUT / ('cdl_%s_%s.png' % (name, sha[:16]))
    png.write_bytes(payload)
    vals, counts = np.unique(out, return_counts=True)
    spec = {'schema_version': 1, 'file': png.relative_to(ROOT).as_posix(), 'sha256': sha, 'width': W, 'height': H,
            'extent_m': dict(ext), 'year': a.year, 'item_id': item['id'], 'source_url': href.split('?')[0],
            'collection': 'usda-cdl (Microsoft Planetary Computer)', 'license': LICENSE,
            'license_url': 'https://www.nass.usda.gov/Research_and_Science/Cropland/sarsfaqs2.php',
            'native_resolution_m': native, 'source_crs': crs, 'resampling': 'nearest (categorical), %.0f m grid' % a.spacing,
            'class_pixels': {int(v): int(c) for v, c in zip(vals, counts)},
            'fetched_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
            'limitations': ['CDL %d crop map (30 m); crop rotation means the current-year crop may differ' % a.year]}
    (OUT / ('cdl_%s.json' % name)).write_text(json.dumps(spec, indent=1), encoding='utf-8')
    print(json.dumps({k: spec[k] for k in ('file', 'year', 'class_pixels', 'native_resolution_m')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
