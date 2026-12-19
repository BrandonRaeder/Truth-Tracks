"""MIT. Best open bare-earth elevation (DTM) + surface model (DSM -> nDSM) for NEW location preparations.

Runs inside tools/prepare_location.py right after the raster and imagery steps and BEFORE every terrain-dependent layer
(coast/water meshing, inland water levels, road grading, buildings, vegetation, rocks, surroundings), so nothing has
to be re-anchored:

    python tools/location_elevation_v1.py <staging.json> [--cache-gib G] [--max-axis 1025] [--us-opr]

Selection (tools/elevation_providers.py, data/providers/elevation_registry_v1.json): registry providers whose coverage
envelope contains the core DEM window, ranked by native GSD / vintage / licence; the first whose fetched DTM window is
>= min_observed_fraction valid wins. Its heights are converted to the scene's existing vertical datum (global
baseline: EGM2008 via the national + EGM2008 PROJ geoid grids), so the context ring (Copernicus GLO-30, EGM2008), which
prepare_surroundings_v2 blends from the core edge over 120 m, shares one datum with the core. Gaps (buildings / water
/ voids) are filled from the DTM itself (small) or the baseline DEM + residual (large) and flagged in a quality mask.

Scene keys written (only these): terrain (grid, heights, dem_source, dem_file, datum, spacing, status), origin
(altitude), raster_profile.regional_elevation, limitations, location_elevation_v1 (provenance) and, when the provider
has a DSM, elevation_ndsm_v1 (nDSM = DSM - DTM on the terrain grid + per-OSM-building p50/p90/max: height evidence for
building height models). Kept unchanged: Swiss / Spanish regional profiles, CONUS 3DEP native scenes (unless --us-opr),
and any scene with terrain-dependent layers already built. Nothing is location-specific.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import elevation_providers as ep  # noqa: E402
from download_cache import DownloadCache  # noqa: E402
from global_rasters import conus  # noqa: E402
from prepare_scene import local_point  # noqa: E402

SCHEMA = 1
DEPENDENTS = ('road_surfaces', 'terrain_grading', 'road_elevation', 'ground_materials', 'surroundings', 'vegetation', 'water_surfaces',
              'inland_water', 'rocks', 'outcrops', 'shrubs', 'deadwood', 'street_lighting', 'utilities')
OLD_LIMIT = '30 m surface elevation'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish(array, name):
    buf = io.BytesIO(); Image.fromarray(np.asarray(array)).save(buf, format='TIFF' if array.dtype != np.uint8 else 'PNG')
    data = buf.getvalue(); h = hashlib.sha256(data).hexdigest()
    target = ROOT / 'data/rasters' / name.format(sha=h[:16]); target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(data)
    return target.relative_to(ROOT).as_posix(), h


def baseline_on_grid(terrain, bbox, size):
    """The scene's current (baseline) DEM in absolute heights, bilinear on the new grid (same bbox, pixel areas)."""
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject, Resampling
    w0, h0 = terrain['width'], terrain['height']
    src = np.asarray(terrain['heights_m'], np.float64).reshape(h0, w0) + terrain['origin_source_elevation_m']
    out = np.full((size[1], size[0]), np.nan)
    reproject(src, out, src_transform=from_bounds(*bbox, w0, h0), src_crs='EPSG:4326', dst_transform=from_bounds(*bbox, *size),
              dst_crs='EPSG:4326', resampling=Resampling.bilinear)
    if not np.isfinite(out).all():  # edge half-pixels: nearest valid
        from scipy.ndimage import distance_transform_edt
        _, (iy, ix) = distance_transform_edt(~np.isfinite(out), return_indices=True); out = out[iy, ix]
    return out


def edge_stats(diff):
    e = np.concatenate([diff[0], diff[-1], diff[1:-1, 0], diff[1:-1, -1]]); e = e[np.isfinite(e)]
    return {'mean_m': float(e.mean()), 'abs_p50_m': float(np.percentile(abs(e), 50)), 'abs_p95_m': float(np.percentile(abs(e), 95))} if e.size else None


def building_ndsm(scene, ndsm, terrain):
    """Per-building nDSM statistics inside each OSM footprint (local metres)."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    sx, sy = terrain['sample_spacing_m']
    t = from_origin(terrain['west_m'] - sx / 2, terrain['north_m'] + sy / 2, sx, sy)
    shapes = []; ids = []
    for b in scene.get('buildings') or []:
        fp = b.get('footprint') or []
        if len(fp) >= 3:
            ids.append(b['id']); shapes.append(({'type': 'Polygon', 'coordinates': [[(float(p[0]), float(p[1])) for p in fp] + [(float(fp[0][0]), float(fp[0][1]))]]}, len(ids)))
    out = {}
    if not shapes:
        return out
    lab = rasterize(shapes, out_shape=ndsm.shape, transform=t, fill=0, dtype='int32', all_touched=False)
    for k, bid in enumerate(ids, 1):
        m = lab == k
        if not m.any():
            continue
        v = ndsm[m]; f = v[np.isfinite(v)]
        if f.size < 3:
            continue
        out[bid] = {'p50_m': round(float(np.percentile(f, 50)), 2), 'p90_m': round(float(np.percentile(f, 90)), 2),
                    'max_m': round(float(f.max()), 2), 'pixels': int(m.sum()), 'valid_fraction': round(f.size / v.size, 3)}
    return out


def kept(scene_path, scene, base, status, reason, extra=None):
    scene['location_elevation_v1'] = {**base, 'status': status, 'reason': reason, **(extra or {})}
    tmp = scene_path.with_suffix('.elevation.tmp'); tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); tmp.replace(scene_path)
    return {k: v for k, v in scene['location_elevation_v1'].items() if k not in ('generator_sha256', 'provider_screening')}


def prepare(scene_path, cache_gib=2, max_axis=1025, us_opr=False):
    scene_path = Path(scene_path); scene = json.loads(scene_path.read_text(encoding='utf-8'))
    t = scene['terrain']; profile = scene.get('raster_profile') or {}
    base = {'schema_version': SCHEMA, 'generator': 'tools/location_elevation_v1.py', 'generator_sha256': sha(__file__),
            'providers_module_sha256': sha(ROOT / 'tools/elevation_providers.py'),
            'prepared_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    if profile.get('id') == 'swiss_open' or profile.get('regional_elevation'):
        return kept(scene_path, scene, base, 'kept', 'dedicated regional elevation pipeline retained (' + str(profile.get('regional_elevation', {}).get('id') or profile.get('id')) + ')')
    if profile.get('id') != 'global_baseline' and conus(lat, lon) and not us_opr:
        return kept(scene_path, scene, base, 'kept', 'CONUS USGS 3DEP pipeline retained (OPR replacement is opt-in: --us-opr)')
    present = [k for k in DEPENDENTS if k in scene]
    if present:
        raise ValueError('Elevation must be prepared before terrain-dependent layers; already present: ' + ', '.join(present))
    e = t['dem_source']['response']['extent']; bbox = [e['xmin'], e['ymin'], e['xmax'], e['ymax']]
    reg = ep.load_registry(); target = scene['origin'].get('vertical_datum') or t.get('vertical_datum')
    sw = local_point(bbox[1], bbox[0], lat, lon, digits=None); ne = local_point(bbox[3], bbox[2], lat, lon, digits=None)
    extent = [ne[0] - sw[0], ne[1] - sw[1]]
    record = {**base, 'registry': ep.REGISTRY.relative_to(ROOT).as_posix(), 'registry_sha256': sha(ep.REGISTRY),
              'provider_screening': ep.screen(bbox, reg), 'target_vertical_datum': target, 'core_bbox': bbox, 'attempts': []}
    cache = DownloadCache(ROOT / 'data/cache/http', int(cache_gib * 1024**3))
    chosen = None
    try:
        for p in ep.candidates(bbox, reg, opt_in=('us_opr',) if us_opr else ()):
            spacing = max(p['native_gsd_m'], max(extent) / (max_axis - 1))
            size = (max(2, int(round(extent[0] / spacing))), max(2, int(round(extent[1] / spacing))))
            try:
                h, valid, meta = ep.acquire(p, bbox, size, 'dtm', cache, reg)
                if valid.mean() < reg['min_observed_fraction']:
                    record['attempts'].append({'id': p['id'], 'status': 'incomplete_coverage', 'observed_fraction': round(float(valid.mean()), 4)}); continue
                aligned, vrec = ep.align(h, p, bbox, size, target, cache, reg)
            except ep.DatumUnsupported as error:
                record['attempts'].append({'id': p['id'], 'status': 'datum_unsupported', 'reason': str(error)[:200]}); continue
            except ep.CoverageUnavailable as error:
                record['attempts'].append({'id': p['id'], 'status': 'no_coverage', 'reason': str(error)[:200]}); continue
            except Exception as error:  # network/service errors: next provider, recorded
                record['attempts'].append({'id': p['id'], 'status': 'error', 'reason': (type(error).__name__ + ': ' + str(error))[:200]}); continue
            record['attempts'].append({'id': p['id'], 'status': 'selected', 'observed_fraction': round(float(valid.mean()), 4)})
            chosen = (p, size, aligned, valid, meta, vrec); break
        if chosen is None:
            return kept(scene_path, scene, record, 'kept', 'No registry DTM fully supports the core window; global baseline DEM retained')
        p, size, dtm, valid, meta, vrec = chosen
        dsm = dsm_meta = None
        if 'dsm' in p.get('products', {}) or p.get('dsm_provider'):
            try:
                hs, vs, dsm_meta = ep.acquire(p, bbox, size, 'dsm', cache, reg)
                dsm, _ = ep.align(hs, p, bbox, size, target, cache, reg); dsm[~vs] = np.nan
            except Exception as error:
                dsm_meta = {'status': 'unavailable', 'reason': (type(error).__name__ + ': ' + str(error))[:200]}
    finally:
        cache.close()
    w, hgt = size; sx, sy = extent[0] / w, extent[1] / hgt
    baseline = baseline_on_grid(t, bbox, size)
    filled, quality, gaps = ep.fill_gaps(dtm, valid, baseline, sx * sy, surface_valid=np.isfinite(dsm) if dsm is not None else None)
    if not np.isfinite(filled).all():
        raise ValueError('Gap fill left non-finite heights')
    origin = float(np.mean(filled[(hgt - 1) // 2:hgt // 2 + 1, (w - 1) // 2:w // 2 + 1]))
    old = {'dem_file': t['dem_file'], 'dem_sha256': t['dem_source'].get('sha256'), 'grid': [t['width'], t['height']],
           'native_dem_spacing_m': t.get('native_dem_spacing_m'), 'provider': t['dem_source'].get('provider'),
           'origin_altitude_m': scene['origin'].get('altitude_m')}
    dem_file, dem_sha = publish(filled.astype(np.float32), 'elev_' + p['id'] + '_{sha}.tif')
    q_file, q_sha = publish(quality, 'elev_quality_{sha}.png')
    diff = filled - baseline
    dem_meta = {**meta, 'vertical_datum': target, 'alignment': vrec, 'sha256': dem_sha, 'gap_fill': gaps,
                'quality_mask': {'file': q_file, 'sha256': q_sha, 'observed': 255, 'interpolated': 128, 'baseline_guided': 64}}
    t.update(width=w, height=hgt, west_m=sw[0] + sx / 2, east_m=ne[0] - sx / 2, south_m=sw[1] + sy / 2, north_m=ne[1] - sy / 2,
             heights_m=np.round(filled - origin, 4).ravel().tolist(), origin_source_elevation_m=origin, vertical_datum=target,
             dem_source=dem_meta, dem_file=dem_file, sample_spacing_m=[sx, sy], native_dem_spacing_m=p['native_gsd_m'],
             resolution_status=f'Open regional bare-earth DTM {p["native_gsd_m"]} m ({p["name"]}), aligned to {target}; delivered grid '
                               f'{sx:.2f} m. Imagery resolution recorded separately; context ring keeps its coarser DEM (120 m seam blend).')
    scene['origin'].update(altitude_m=origin, vertical_datum=target)
    profile['regional_elevation'] = {'id': 'elevation_registry_v1:' + p['id'], 'source': 'elevation_registry_v1', 'vertical_datum': target,
                                     'product': 'dtm', 'native_gsd_m': p['native_gsd_m']}
    scene['raster_profile'] = profile
    scene['limitations'] = [v for v in scene.get('limitations', []) if not v.startswith(OLD_LIMIT)] + [
        f'Core terrain is the {p["name"]} bare-earth DTM; building/water gaps are interpolated (quality mask). '
        'The context ring keeps the coarser baseline DEM (a surface model in the global case) blended over 120 m.']
    record.update(status='replaced', provider=p['name'], provider_id=p['id'], licence=p['licence_family'], licence_url=p['licence_url'],
                  attribution=p['attribution'], native_gsd_m=p['native_gsd_m'], grid=[w, hgt], spacing_m=[sx, sy], vertical=vrec,
                  gap_fill=gaps, observed_fraction=float(valid.mean()), replaced=old,
                  dtm={'file': dem_file, 'sha256': dem_sha}, quality_mask={'file': q_file, 'sha256': q_sha},
                  vs_baseline={'mean_m': float(diff.mean()), 'abs_p95_m': float(np.percentile(abs(diff), 95)), 'core_edge': edge_stats(diff),
                               'note': 'DTM minus the baseline DEM (a DSM for global scenes: canopy/buildings make this negative). '
                                       'core_edge = the step the 120 m context seam blend absorbs.'})
    if dsm is not None:
        ndsm = dsm - filled; ndsm[valid & np.isfinite(dsm)] = np.maximum(ndsm[valid & np.isfinite(dsm)], -1.0)
        ndsm[~(valid & np.isfinite(dsm))] = np.nan  # no nDSM where the DTM is interpolated (under buildings use DSM - filled)
        under = ~valid & np.isfinite(dsm) & (quality == 128)  # building footprints: DSM over interpolated ground = building height
        ndsm[under] = np.maximum(dsm[under] - filled[under], 0)
        nd_file, nd_sha = publish(np.where(np.isfinite(ndsm), ndsm, -9999).astype(np.float32), 'elev_ndsm_' + p['id'] + '_{sha}.tif')
        ds_file, ds_sha = publish(np.where(np.isfinite(dsm), dsm - origin, -9999).astype(np.float32), 'elev_dsm_' + p['id'] + '_{sha}.tif')
        per_building = building_ndsm(scene, ndsm, t)
        scene['elevation_ndsm_v1'] = {
            'schema_version': 1, 'generator': 'tools/location_elevation_v1.py', 'provider_id': p['id'], 'licence': p['licence_family'],
            'attribution': p['attribution'], 'grid': 'terrain (same width/height/west_m/north_m/sample_spacing_m)', 'width': w, 'height': hgt,
            'west_m': t['west_m'], 'north_m': t['north_m'], 'sample_spacing_m': [sx, sy], 'nodata': -9999, 'unit': 'metre above the DTM',
            'ndsm': {'file': nd_file, 'sha256': nd_sha}, 'dsm_local': {'file': ds_file, 'sha256': ds_sha, 'note': 'DSM minus origin altitude'},
            'dsm_source': {k: v for k, v in (dsm_meta or {}).items() if k not in ('sources',)},
            'buildings': per_building, 'building_count_with_evidence': len(per_building),
            'consumer_note': 'Height evidence for building models (e.g. tools/buildings_v4 StoreyModel): per-building p90 of DSM - DTM '
                             'inside the OSM footprint. Survey date can differ from OSM; trees over roofs and recent construction bias it.'}
        record['ndsm'] = {'file': nd_file, 'buildings_with_evidence': len(per_building)}
    elif dsm_meta:
        record['dsm'] = dsm_meta
    scene['location_elevation_v1'] = record
    tmp = scene_path.with_suffix('.elevation.tmp'); tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); tmp.replace(scene_path)
    return {'status': 'replaced', 'provider': p['id'], 'grid': [w, hgt], 'spacing_m': [round(sx, 3), round(sy, 3)],
            'observed_fraction': round(float(valid.mean()), 4), 'geoid_shift_mean_m': vrec.get('shift_mean_m'),
            'origin_m': origin, 'old_origin_m': old['origin_altitude_m'], 'core_edge_vs_baseline': record['vs_baseline']['core_edge'],
            'ndsm_buildings': record.get('ndsm', {}).get('buildings_with_evidence')}


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument('scene', type=Path); a.add_argument('--cache-gib', type=float, default=2)
    a.add_argument('--max-axis', type=int, default=1025, help='terrain grid samples per axis cap (257-2049)')
    a.add_argument('--us-opr', action='store_true', help='also replace CONUS 3DEP cores with USGS OPR (loses the fine context collar)')
    args = a.parse_args()
    if not 257 <= args.max_axis <= 2049:
        a.error('--max-axis must be 257-2049')
    print(json.dumps(prepare(args.scene, args.cache_gib, args.max_axis, args.us_opr), indent=1), flush=True)


if __name__ == '__main__':
    main()
