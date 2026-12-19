"""Acquire bounded, source-prioritized elevation for a detailed terrain collar.

This prepares source evidence only. It does not replace a display mesh, invent
height detail, or silently reinterpret a vertical datum.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.parse
import numpy as np
from download_cache import DownloadCache
from prepare_rasters import SERVICES, download, select_dem_sources
from prepare_surroundings import ROOT, raster_terrain
from global_rasters import conus, download_global


def us_source(bbox, cache):
    endpoint = SERVICES['dem']
    service_path, service_meta = cache.fetch(endpoint + '?f=json')
    service = json.loads(service_path.read_bytes())
    params = {'f': 'json', 'geometry': ','.join(map(str, bbox)), 'geometryType': 'esriGeometryEnvelope',
              'inSR': 4326, 'spatialRel': 'esriSpatialRelIntersects', 'where': 'Category=1',
              'outFields': '*', 'returnGeometry': 'false', 'resultRecordCount': 1000}
    url = endpoint + '/query?' + urllib.parse.urlencode(params)
    path, meta = cache.fetch(url)
    catalog = json.loads(path.read_bytes())
    if 'error' in catalog or catalog.get('exceededTransferLimit'):
        raise ValueError('DEM catalog is incomplete; no source selection published')
    spacing, selected = select_dem_sources([f['attributes'] for f in catalog.get('features', [])])
    maximum = service.get('maxMosaicImageCount')
    if not maximum or len(selected) > maximum:
        raise ValueError('Selected DEM sources exceed the documented mosaic limit')
    datums = {x.get('VerticalDatum') for x in selected}
    if datums != {'North American Vertical Datum of 1988 (NAVD 88)'}:
        raise ValueError('US collar requires explicit consistent NAVD88 source heights')
    return spacing, selected, {'catalog_query': url, 'catalog_sha256': meta['sha256'],
                               'service_sha256': service_meta['sha256'], 'max_mosaic_image_count': maximum}


def acquire(scene, margin=600, cap=2049, cache_gib=2):
    if not 200 <= margin <= 1000 or not 257 <= cap <= 2049:
        raise ValueError('Collar source margin must be 200–1000 m; raster cap 257–2049')
    bounds = scene['surroundings']['core_bounds_m']
    radius = math.ceil((max(map(abs, bounds)) + margin + 10) / 60) * 60
    if radius >= scene['surroundings']['radius_m']:
        raise ValueError('Source collar must stay inside the surrounding scene')
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    dy = radius / 111000
    dx = dy / math.cos(math.radians(lat))
    bbox = [lon - dx, lat - dy, lon + dx, lat + dy]
    profile = scene.get('raster_profile', {}).get('id')
    cache = DownloadCache(ROOT / 'data/cache/http', int(cache_gib * 1024**3))
    try:
        catalog = None
        if profile == 'swiss_open':
            from swiss_rasters import download_swiss, DATUM
            if scene['origin'].get('vertical_datum') != DATUM:
                raise ValueError('Swiss collar must share the core LN02 datum')
            path, metadata = download_swiss('dem', bbox, cap, cache)
            datum = DATUM
        elif scene.get('raster_profile',{}).get('regional_elevation',{}).get('id')=='ign_mdt05_egm2008':
            from spain_elevation import download as download_ign
            path,metadata=download_ign(bbox,cap,cache);datum=metadata['vertical_datum']
            if datum!=scene['origin'].get('vertical_datum'):raise ValueError('Spanish collar requires the aligned core datum')
        elif profile == 'global_baseline':
            path, metadata = download_global('dem', bbox, cap, cache)
            datum = metadata.get('vertical_datum')
            if not datum or datum != scene['origin'].get('vertical_datum'):
                raise ValueError('Global collar datum must explicitly match the core')
        elif conus(lat, lon):
            if scene['terrain']['dem_source'].get('provider') != SERVICES['dem']:
                raise ValueError('US collar requires a core from the same USGS elevation datum')
            if 'NAVD 88' not in scene['origin'].get('vertical_datum', ''):
                raise ValueError('US core origin must explicitly declare NAVD88 heights')
            spacing, selected, catalog = us_source(bbox, cache)
            size = min(cap, max(257, math.ceil(2 * radius / spacing) + 1))
            mosaic = {'mosaicMethod': 'esriMosaicLockRaster', 'lockRasterIds': [s['OBJECTID'] for s in selected], 'mosaicOperation': 'MT_FIRST'}
            path, metadata = download('dem', bbox, size, cache, mosaic)
            datum = 'North American Vertical Datum of 1988 (NAVD 88)'
            metadata = {**metadata, 'selected_catalog_items': selected, 'nominal_source_spacing_m': spacing,
                        'vertical_datum': datum, 'source_selection': 'finest_catalog_resolution_then_newest_acquisition_v1'}
        else:
            raise ValueError('No supported elevation profile; prepare one before a collar')
        field, values = raster_terrain(path, metadata, lat, lon)
        if [field['width'], field['height']] != [metadata['response']['width'], metadata['response']['height']]:
            raise ValueError('DEM pixels disagree with response dimensions')
        if not np.isfinite(values).all() or values.min() < -12000 or values.max() > 10000:
            raise ValueError('Collar DEM has missing or unsupported elevation values')
        if field['west_m'] > bounds[0] - margin or field['east_m'] < bounds[2] + margin or field['south_m'] > bounds[1] - margin or field['north_m'] < bounds[3] + margin:
            raise ValueError('DEM pixel-centre coverage does not contain the requested collar')
        payload = path.read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        if sha != metadata['sha256'] or len(payload) > 32 * 1024**2:
            raise ValueError('DEM file identity or bounded size check failed')
        folder = ROOT / 'data/surroundings' / ('elevation_' + sha[:20])
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / 'dem.tif'
        output.write_bytes(payload)
        record = {'schema_version': 1, 'file': output.relative_to(ROOT).as_posix(), 'sha256': sha,
                  'bytes': len(payload), 'origin': scene['origin'], 'core_bounds_m': bounds,
                  'requested_margin_m': margin, 'source_radius_m': radius, 'pixel_cap': cap,
                  'metadata': metadata, 'catalog': catalog, 'vertical_datum': datum,
                  'width': field['width'], 'height': field['height'],
                  'extent_m': {k: field[k] for k in ('west_m', 'east_m', 'south_m', 'north_m')},
                  'output_pixel_spacing_m': [(field['east_m'] - field['west_m']) / (field['width'] - 1),
                                             (field['north_m'] - field['south_m']) / (field['height'] - 1)],
                  'minimum_elevation_m': float(values.min()), 'maximum_elevation_m': float(values.max()),
                  'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'scope': 'Bounded source elevation only. Output sampling is not vertical accuracy or newly surveyed detail; scene geometry and anchors are not changed.'}
        (folder / 'provenance.json').write_text(json.dumps(record, indent=2))
        return record
    finally:
        cache.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--margin', type=float, default=600)
    p.add_argument('--cap', type=int, default=2049)
    a = p.parse_args()
    result = acquire(json.loads(a.scene.read_bytes()), a.margin, a.cap)
    a.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ('file', 'bytes', 'width', 'height', 'output_pixel_spacing_m', 'vertical_datum')}))
