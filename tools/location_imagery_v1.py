"""MIT. Best open imagery + right season for NEW location preparations (tools/prepare_location.py), before any
hash-bound dependent exists.

prepare_open_imagery.py upgrades an already prepared scene into a derived *_img1 scene and must refuse when grass
appearance, rock/outcrop appearance, observed snow reference or forest-grass fields were built from the old imagery.
This module runs INSIDE the preparation transaction instead, so every dependent is built from the final imagery:

  core   (step right after the raster step; before lake appearance, surface masks, rocks, outcrops, forest grass)
         python tools/location_imagery_v1.py <staging.json> --context-radius M [--utc ISO] [--cache-gib G]
         Registry providers (tools/imagery_providers.py: national/regional open orthophotos ranked by GSD, vintage,
         licence; the fetched window must be fully covered) else the season-aware single-date Sentinel-2 v2 mosaic
         (tools/sentinel_season_v2.py) from L2A BOA reflectance (B04/B03/B02, product='boa': no TCI clipping on bright
         deserts / pans / pale towns). Season policy = scene month (explicit --utc, recorded as scene_utc) or
         the representative no-date rule, hemisphere, the location's own Koppen class and WorldCover snow share (read
         here from a separate state file with the same tools/sources the chain uses later). The ranked overpass dates
         (core + context footprints) are stored in scene['location_imagery_v1'].
  rings  context_download(scene, bbox, size, cache): imagery callback used by tools/prepare_surroundings_v2.py
         (context ring + seam collar) and tools/prepare_context_features_v2.py (feature collar). Same provider when it
         covers the window, otherwise the same ranked Sentinel dates / BOA encoding as the core, so ring and core match.

Only global-baseline scenes are changed (raster_profile.id == 'global_baseline' with no regional imagery). CONUS
(NAIP/DRAPP), Swiss (SWISSIMAGE) and Spanish (PNOA) preparations keep their dedicated pipelines; the step records why.
Nothing is location-specific. Licences: registry-vetted open providers and Copernicus Sentinel only.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from download_cache import DownloadCache  # noqa: E402
import global_rasters as gr  # noqa: E402
import imagery_providers as ip  # noqa: E402
import sentinel_season_v2 as s2  # noqa: E402

SCHEMA = 1
PRODUCT = 'boa'
CONTEXT_CAP = 4096          # native context loader limit (TruthSurroundings.cpp)
CORE_MAX = 8192


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def square_bbox(lat, lon, radius_m):
    dy = radius_m / 111000; dx = dy / math.cos(math.radians(lat))
    return [lon - dx, lat - dy, lon + dx, lat + dy]


def evidence_scene(scene, cache_gib=2, landcover=True, ecology=True):
    """Copy of the scene's identity with WorldCover / Koppen evidence attached, prepared through a separate state file
    (same tools and cached sources the chain uses later). The staging scene itself is not modified."""
    state = ROOT / 'data/preparation' / ('location_evidence_' + hashlib.sha256(json.dumps(
        [scene['origin'], scene['radius_m']], sort_keys=True).encode()).hexdigest()[:16] + '.json')
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({'name': scene.get('name', 'location'), 'origin': scene['origin'],
                                 'radius_m': scene['radius_m']}), encoding='utf-8')
    errors = {}
    for enabled, tool in ((landcover, 'prepare_landcover.py'), (ecology, 'prepare_ecology.py')):
        if not enabled:
            continue
        p = subprocess.run([sys.executable, str(ROOT / 'tools' / tool), str(state), '--cache-gib', str(cache_gib)],
                           capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=600)
        if p.returncode:
            errors[tool] = (p.stdout + p.stderr)[-300:]
    data = json.loads(state.read_text(encoding='utf-8'))
    state.unlink(missing_ok=True)
    out = dict(scene)
    for k in ('landcover_raster', 'ecology'):
        if k in data:
            out[k] = data[k]
    return out, errors


def publish(payload_path, folder, name):
    data = Path(payload_path).read_bytes(); h = hashlib.sha256(data).hexdigest()
    target = ROOT / folder / name.format(sha=h[:16]); target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(data)
    return target.relative_to(ROOT).as_posix(), h


def ranked_from_record(record, cache):
    """Rebuild the ranked overpass list (groups with STAC items) from the stored keys; STAC pages are cached."""
    season = record['season']
    months = sorted({m for w in season['policy']['windows'] for m in w})
    groups, _ = s2.date_groups(season['union_bbox'], cache, season['years_searched'], set(months))
    by_key = {g['key']: g for g in groups}
    ranked = [(r['score'], by_key[r['key']], r['detail']) for r in season['ranked'] if r['key'] in by_key]
    if not ranked:
        raise ValueError('Stored Sentinel-2 overpass ranking cannot be rebuilt from the catalog')
    return ranked


def with_provenance(meta, crop):
    return {**meta, 'format': 'PNG', 'location_imagery_v1': {'crop': crop, 'generator': 'tools/location_imagery_v1.py',
                                                              'generator_sha256': sha(__file__)}}


def sentinel_crop(record, bbox, size, cache, label):
    width, height, _ = gr.grid_dimensions(bbox, size, 10)
    ranked = ranked_from_record(record, cache)
    path, meta = s2.mosaic(bbox, width, height, ranked, record['season']['policy'], cache, label, product=PRODUCT)
    return path, with_provenance(meta, label)


def context_download(scene, bbox, size, cache):
    """Imagery callback for the v2 context generators (same signature as tools/context_imagery.download)."""
    record = scene.get('location_imagery_v1') or {}
    if record.get('status') != 'replaced':
        from context_imagery import download
        return download(scene, bbox, size, cache)
    label = 'context' if (bbox[2] - bbox[0]) * 111000 * math.cos(math.radians((bbox[1] + bbox[3]) / 2)) > 9000 else 'collar'
    pid = record.get('core_provider_id')
    if pid:
        reg = ip.load_registry(); p = next(x for x in reg['providers'] if x['id'] == pid)
        try:
            path, meta = ip.acquire(p, bbox, cache, min(CONTEXT_CAP, size), reg)
            return path, with_provenance(meta, label)
        except (ip.CoverageUnavailable, OSError, ValueError) as error:
            record.setdefault('context_fallbacks', []).append({'crop': label, 'provider': pid, 'reason': str(error)[:160]})
    return sentinel_crop(record, bbox, size, cache, label)


def prepare(scene_path, context_radius_m=0.0, utc=None, cache_gib=2, max_size=CORE_MAX):
    month = dt.datetime.fromisoformat(utc.replace('Z', '+00:00')).month if utc else None
    scene_path = Path(scene_path); scene = json.loads(scene_path.read_text(encoding='utf-8'))
    t = scene['terrain']; profile = scene.get('raster_profile') or {}
    base = {'schema_version': SCHEMA, 'generator': 'tools/location_imagery_v1.py', 'generator_sha256': sha(__file__),
            'prepared_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}
    if profile.get('id') != 'global_baseline' or profile.get('regional_imagery'):
        scene['location_imagery_v1'] = {**base, 'status': 'kept', 'reason': 'dedicated regional pipeline (' + str(
            profile.get('regional_imagery', {}).get('id') or profile.get('id') or 'CONUS NAIP/DRAPP') + ') retained'}
        scene_path.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8')
        return {k: v for k, v in scene['location_imagery_v1'].items() if k != 'generator_sha256'}
    src = t['imagery_source']; e = src['response']['extent']
    core = [e['xmin'], e['ymin'], e['xmax'], e['ymax']]; cw, ch = src['response']['width'], src['response']['height']
    lat, lon = scene['origin']['latitude'], scene['origin']['longitude']
    cache = DownloadCache(ROOT / 'data/cache/http', int(cache_gib * 1024**3))
    reg = ip.load_registry()
    record = {**base, 'status': 'replaced', 'registry': ip.REGISTRY.relative_to(ROOT).as_posix(), 'registry_sha256': sha(ip.REGISTRY),
              'provider_screening': ip.screen(core, reg), 'product': PRODUCT}
    if utc:  # explicit scene date: the season of every later imagery-dependent step (prepare_surface_classes reads it)
        record['scene_utc'] = utc
    try:
        path, meta, attempts = ip.best_available(core, cache, max_size, reg)
        record['provider_attempts'] = attempts
        ev, ev_errors = evidence_scene(scene, cache_gib)
        policy = s2.season_policy(ev, month)
        footprints = [('core', core, cw, ch, 0.6 if context_radius_m else 1.0)]
        union = list(core)
        if context_radius_m:
            ring = square_bbox(lat, lon, context_radius_m); union = ring
            footprints.append(('context', ring, 200, 200, 0.4))
        ranked, selection = s2.select_dates(footprints, cache, policy)
        record['season'] = {'policy': policy, 'evidence_errors': ev_errors, 'union_bbox': union,
                            'window_used': selection['window_used'], 'years_searched': selection['years_searched'],
                            'scored_dates': len(selection['scored_dates']), 'catalog_pages': len(selection['catalog_pages']),
                            'ranked': [{'key': g['key'], 'score': sc, 'detail': d} for sc, g, d in ranked[:24]]}
        if path is None:
            path, meta = s2.mosaic(core, cw, ch, ranked, policy, cache, 'core', product=PRODUCT)
        meta = with_provenance(meta, 'core')
    finally:
        cache.close()
    old_file, old_sha = t['imagery_file'], src.get('sha256') or sha(ROOT / t['imagery_file'])
    prefix = ('open_' + meta['provider_id']) if meta.get('provider_id') else 'global_s2boa'
    f, h = publish(path, 'data/rasters', prefix + '_{sha}.png')
    t['imagery_file'] = f; t['imagery_source'] = meta; t['imagery_resolution_m'] = meta['output_spacing_m']
    record.update(core_provider=meta['provider'], core_provider_id=meta.get('provider_id'), core_licence=meta.get('license'),
                  core_licence_url=meta.get('license_url'), core_attribution=meta.get('attribution'),
                  replaced={'core': {'old_file': old_file, 'old_sha256': old_sha, 'file': f, 'sha256': h}})
    if meta.get('provider_id'):
        profile['regional_imagery'] = {'id': meta['provider_id'], 'source': 'imagery_registry_v1'}
        scene['limitations'] = [v for v in scene.get('limitations', []) if not v.startswith('Global 10 m imagery')]
        t['resolution_status'] = ('Global 30 m DSM / open regional orthophoto ' + str(meta['native_resolution_m']) +
                                  ' m (' + meta['provider'] + '); finer regional elevation discovery pending.')
    else:
        profile['imagery_selection'] = 'sentinel_season_v2_boa'
        profile['imagery_year'] = meta.get('acquisition_year') or profile.get('imagery_year')
    scene['raster_profile'] = profile
    scene['location_imagery_v1'] = record
    from prepare_open_imagery import walk_refs
    stale = [p for p in walk_refs(scene, [old_file, old_sha]) if not p.startswith('.location_imagery_v1')]
    if stale:  # nothing may be built from the replaced baseline yet
        raise ValueError('Baseline imagery already referenced at ' + ', '.join(stale[:8]) + '; run this step right after the raster step')
    tmp = scene_path.with_suffix('.imagery.tmp'); tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); tmp.replace(scene_path)
    return {'status': 'replaced', 'core_provider': meta['provider'], 'file': f, 'season_rule': record['season']['policy']['rule'],
            'target_month': record['season']['policy']['target_month'], 'koppen': record['season']['policy']['koppen'],
            'primary_overpass': meta.get('primary_overpass'), 'distinct_overpasses': meta.get('distinct_overpasses')}


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument('scene', type=Path); a.add_argument('--context-radius', type=float, default=0.0)
    a.add_argument('--utc', help='explicit scene UTC (ISO 8601); omitted = representative season'); a.add_argument('--cache-gib', type=float, default=2)
    a.add_argument('--max-size', type=int, default=CORE_MAX); args = a.parse_args()
    print(json.dumps(prepare(args.scene, args.context_radius, args.utc, args.cache_gib, args.max_size), indent=1), flush=True)


if __name__ == '__main__':
    main()
