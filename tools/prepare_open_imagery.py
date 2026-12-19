"""MIT. Re-acquire a scene's imagery from the best OPEN source and publish it as a DERIVED scene (parent untouched).

  python tools/prepare_open_imagery.py data/scenes/<parent>.json [--suffix _img1] [--provider auto|sentinel_season_v2|<id>]
                                       [--month M] [--max-size 8192] [--dry-run]

Provider choice is coverage-driven (tools/imagery_providers.py registry: national/regional open orthophotos ranked by
GSD, vintage, licence; per-pixel coverage of the actual fetch decides). Without a covering open aerial source the
season-aware single-date Sentinel-2 v2 mosaic (tools/sentinel_season_v2.py) is used. The same footprints and grids as
the parent are re-acquired, so geometry, extents and every non-imagery layer stay identical:
  terrain.imagery_file/_source          core display imagery (aerial providers may use a finer grid, same extent)
  surroundings.imagery_file + source    context ring (Sentinel v2 with the same ranked overpass dates)
  surroundings.collar_imagery_file      seam collar
  surroundings.features.collar_imagery  feature-ring collar
Output: data/scenes/<parent stem><suffix>.json with `imagery_upgrade_v1` provenance (parent path + sha256, replaced
files, provider/licence/attribution, season policy). Any remaining reference to a replaced file/hash is an error (a
hash-bound dependent would silently go stale). Afterwards run the V3 chain on the derived scene (docs/SCENERY_OVERHAUL_V3.md),
e.g. tools/run_open_imagery_chain.py.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from download_cache import DownloadCache  # noqa: E402
import imagery_providers as ip  # noqa: E402
import sentinel_season_v2 as s2  # noqa: E402

CONTEXT_CAP = 4096  # native context loader limit (TruthSurroundings.cpp)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bbox_of(meta):
    e = meta['response']['extent']
    return [e['xmin'], e['ymin'], e['xmax'], e['ymax']], meta['response']['width'], meta['response']['height']


def crops(scene):
    """(name, bbox, width, height, old_file, old_sha) for every imagery product the scene renders."""
    t = scene['terrain']; out = []
    src = t.get('imagery_source') or {}
    if 'response' in src:
        b, w, h = bbox_of(src)
    else:
        e = t['dem_source']['response']['extent']; b = [e[k] for k in ('xmin', 'ymin', 'xmax', 'ymax')]
        from PIL import Image
        w, h = Image.open(ROOT / t['imagery_file']).size
    out.append(('core', b, w, h, t['imagery_file'], src.get('sha256') or sha(ROOT / t['imagery_file'])))
    su = scene.get('surroundings') or {}
    if su.get('imagery_file'):
        b, w, h = bbox_of(su['source']['imagery']); out.append(('context', b, w, h, su['imagery_file'], su['imagery_sha256']))
        if su.get('collar_imagery_file'):
            b, w, h = bbox_of(su['source']['collar_imagery'])
            out.append(('context_collar', b, w, h, su['collar_imagery_file'], su['collar_imagery_sha256']))
        f = su.get('features') or {}
        if f.get('collar_imagery_file'):
            fs = json.loads((ROOT / f['file']).read_text(encoding='utf-8'))
            b, w, h = bbox_of(fs['source']['imagery'])
            out.append(('feature_collar', b, w, h, f['collar_imagery_file'], f['collar_imagery_sha256']))
    return out


def walk_refs(obj, needles, path='', found=None):
    found = [] if found is None else found
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk_refs(v, needles, path + '.' + k, found)
    elif isinstance(obj, list):
        if obj and not isinstance(obj[0], (dict, list, str)):
            return found
        for i, v in enumerate(obj):
            walk_refs(v, needles, path + '[%d]' % i, found)
    elif isinstance(obj, str):
        for n in needles:
            if n and n in obj:
                found.append(path)
    return found


def publish(payload_path, folder, name):
    data = Path(payload_path).read_bytes(); h = hashlib.sha256(data).hexdigest()
    target = ROOT / folder / name.format(sha=h[:16]); target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(data)
    return target.relative_to(ROOT).as_posix(), h


def prepare(parent, suffix='_img1', provider='auto', month=None, max_size=8192, cache_gib=2, dry_run=False):
    parent = Path(parent).resolve(); scene = json.loads(parent.read_text(encoding="utf-8"))
    parent_sha = sha(parent)
    out_path = parent.with_name(parent.stem + suffix + '.json')
    if out_path.resolve() == parent.resolve():
        raise ValueError('refusing to overwrite the parent scene')
    items = crops(scene); core = items[0]
    reg = ip.load_registry(); cache = DownloadCache(ROOT / 'data/cache/http', int(cache_gib * 1024**3))
    screening = ip.screen(core[1], reg); attempts = []; results = {}; season = None
    try:
        aerial = None
        if provider not in ('auto', 'sentinel_season_v2'):
            p = next(p for p in reg['providers'] if p['id'] == provider)
            aerial = (*ip.acquire(p, core[1], cache, max_size, reg), [{'id': provider, 'status': 'selected (explicit)'}])
        elif provider == 'auto':
            path, meta, attempts = ip.best_available(core[1], cache, max_size, reg)
            if path:
                aerial = (path, meta, attempts)
        if aerial:
            results['core'] = aerial[:2]; attempts = aerial[2]
            pid = aerial[1]['provider_id']; p = next(x for x in reg['providers'] if x['id'] == pid)
            for name, b, w, h, _, _ in items[1:]:
                try:
                    results[name] = ip.acquire(p, b, cache, min(CONTEXT_CAP, max(w, h) * 4), reg)
                except ip.CoverageUnavailable as error:
                    attempts.append({'id': pid, 'crop': name, 'status': 'incomplete_coverage', 'reason': str(error)[:160]})
        missing = [it for it in items if it[0] not in results]
        if missing:
            policy = s2.season_policy(scene, month)
            ring = next((it for it in items if it[0] == 'context'), None)
            footprints = [('core', core[1], core[2], core[3], 0.6 if ring else 1.0)]
            if ring:
                footprints.append(('context', ring[1], min(ring[2], 200), min(ring[3], 200), 0.4))
            ranked, selection = s2.select_dates(footprints, cache, policy)
            season = {**policy, 'selection': {k: v for k, v in selection.items() if k != 'catalog_pages'},
                      'catalog_pages': len(selection['catalog_pages'])}
            for name, b, w, h, _, _ in missing:
                results[name] = s2.mosaic(b, w, h, ranked, policy, cache, name)
    finally:
        cache.close()
    if dry_run:
        return {name: {k: m.get(k) for k in ('provider', 'primary_overpass', 'primary_share', 'distinct_overpasses', 'output_spacing_m')}
                for name, (_, m) in results.items()}
    old = [it[4] for it in items] + [it[5] for it in items] + [it[5][:16] for it in items]
    replaced = {}
    t = scene['terrain']
    path, meta = results['core']
    prefix = 'open_' + meta.get('provider_id', 's2v2') if meta.get('provider_id') else 'global_s2v2'
    f, h = publish(path, 'data/rasters', prefix + '_{sha}.png')
    replaced['core'] = {'old_file': t['imagery_file'], 'old_sha256': core[5], 'file': f, 'sha256': h}
    t['imagery_file'] = f; t['imagery_source'] = meta; t['imagery_resolution_m'] = meta['output_spacing_m']
    su = scene.get('surroundings') or {}
    for name in ('context', 'context_collar', 'feature_collar'):
        if name not in results:
            continue
        path, meta = results[name]
        f, h = publish(path, 'data/surroundings/open_imagery_v1', name + '_{sha}.png')
        if name == 'context':
            replaced[name] = {'old_file': su['imagery_file'], 'old_sha256': su['imagery_sha256'], 'file': f, 'sha256': h}
            su['imagery_file'] = f; su['imagery_sha256'] = h; su['source']['imagery'] = meta
        elif name == 'context_collar':
            replaced[name] = {'old_file': su['collar_imagery_file'], 'old_sha256': su['collar_imagery_sha256'], 'file': f, 'sha256': h}
            su['collar_imagery_file'] = f; su['collar_imagery_sha256'] = h; su['source']['collar_imagery'] = meta
        else:
            fe = su['features']
            replaced[name] = {'old_file': fe['collar_imagery_file'], 'old_sha256': fe['collar_imagery_sha256'], 'file': f, 'sha256': h,
                              'note': 'features JSON (' + fe['file'] + ') keeps its original imagery provenance; this collar supersedes it for display.'}
            fe['collar_imagery_file'] = f; fe['collar_imagery_sha256'] = h; fe['collar_imagery_source'] = meta
    ev = scene.get('vegetation_evidence') or {}
    if ev.get('status') == 'ready' and (ev.get('source') or {}).get('rgb_sha256') == core[5] and not ev.get('reference_imagery'):
        ev['reference_imagery'] = {'file': replaced['core']['old_file'], 'sha256': core[5],
                                   'interpretation': 'Independent red/NIR observation of the parent imagery; not a band of the new display imagery.'}
    stale = sorted(set(p for p in walk_refs(scene, old) if not p.startswith(('.imagery_upgrade_v1', '.vegetation_evidence.reference_imagery'))))
    if stale:
        raise ValueError('Replaced imagery is still referenced by hash/file at: ' + ', '.join(stale[:12]) +
                         ' (regenerate those dependents from the derived scene instead)')
    core_meta = results['core'][1]
    scene['imagery_upgrade_v1'] = {
        'schema_version': 1, 'parent_scene': parent.relative_to(ROOT).as_posix() if parent.is_absolute() else parent.as_posix(),
        'parent_sha256': parent_sha, 'generator': 'tools/prepare_open_imagery.py', 'generator_sha256': sha(__file__),
        'registry': ip.REGISTRY.relative_to(ROOT).as_posix(), 'registry_sha256': sha(ip.REGISTRY),
        'provider_screening': screening, 'provider_attempts': attempts,
        'core_provider': core_meta['provider'], 'core_licence': core_meta.get('license'), 'core_licence_url': core_meta.get('license_url'),
        'core_attribution': core_meta.get('attribution'), 'season_policy': season, 'replaced': replaced,
        'unchanged': 'terrain heights/extents, OSM layers, land cover, vegetation, buildings; all derived V3 layers must be regenerated from this scene',
        'prepared_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}
    profile = scene.setdefault('raster_profile', {})
    if core_meta.get('provider_id'):
        profile['regional_imagery'] = {'id': core_meta['provider_id'], 'source': 'imagery_registry_v1'}
        scene['limitations'] = [v for v in scene.get('limitations', []) if not v.startswith('Global 10 m imagery')]
    else:
        profile['imagery_selection'] = 'sentinel_season_v2'
    tmp = out_path.with_suffix('.tmp'); tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); tmp.replace(out_path)
    return {'scene': out_path.relative_to(ROOT).as_posix(), 'core_provider': core_meta['provider'],
            'core': {k: core_meta.get(k) for k in ('primary_overpass', 'primary_share', 'distinct_overpasses', 'output_spacing_m', 'native_resolution_m')},
            'replaced': {k: v['file'] for k, v in replaced.items()}}


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument('scene', type=Path); a.add_argument('--suffix', default='_img1')
    a.add_argument('--provider', default='auto'); a.add_argument('--month', type=int)
    a.add_argument('--max-size', type=int, default=8192); a.add_argument('--cache-gib', type=float, default=2)
    a.add_argument('--dry-run', action='store_true'); args = a.parse_args()
    print(json.dumps(prepare(args.scene, args.suffix, args.provider, args.month, args.max_size, args.cache_gib, args.dry_run), indent=1))


if __name__ == '__main__':
    main()
