"""Acquire the v3 biome x surface-class CC0 PBR ground library.

Sources: Poly Haven (per-file md5 + size from api.polyhaven.com/files) and
ambientCG (zip size from the v2 full_json API; sha256 recorded after download).
Existing Poly Haven assets in data/assets/surfaces/ are reused in place (their
sha256 is re-verified against the hash-locked provenance files) and only the
missing AO / displacement maps are fetched into surfaces_v3.

Usage:  .venv\\Scripts\\python.exe tools\\fetch_surface_library_v3.py plan|fetch
Then:   .venv\\Scripts\\python.exe tools\\build_surface_library_v3.py
"""
import hashlib
import io
import json
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/assets/surfaces_v3'
CACHE = OUT / '_api_cache'
UA = {'User-Agent': 'TruthTracks/0.3 CC0 surface library preparation'}
ALLOWED_HOSTS = {'api.polyhaven.com', 'dl.polyhaven.org', 'ambientcg.com',
                 'acg-download.struffelproductions.com'}
BUDGET_BYTES = 4 * 1024 ** 3          # hard ceiling on new download bytes
HI_RES_CLASSES = {'grass', 'soil', 'sand', 'asphalt', 'concrete', 'paving'}

# (source, id, class, variant, biome hints, tier override or None, note)
SELECTION = [
    # grass ------------------------------------------------------------------
    ('polyhaven', 'leafy_grass', 'grass', 'lush', ['temperate', 'tropical_rainforest', 'wetland'], None, 'scan; trampled green blades + leaves'),
    ('polyhaven', 'sparse_grass', 'grass', 'sparse', ['tropical_savanna', 'mediterranean', 'alpine', 'arctic_tundra'], None, 'scan; thin tufts over soil'),
    ('ambientcg', 'Grass004', 'grass', 'lush_lawn', ['temperate', 'tropical_rainforest'], None, 'ambientCG PBRProcedural (substance-derived), dense lawn'),
    # dry grass ----------------------------------------------------------------
    ('polyhaven', 'withered_grass', 'dry_grass', 'dry_meadow_savanna', ['tropical_savanna', 'mediterranean', 'arid_desert'], None, 'sun-bleached blades'),
    ('polyhaven', 'forrest_ground_01', 'dry_grass', 'dead_grass_litter', ['temperate', 'boreal', 'arctic_tundra'], None, 'dry grass with twigs + leaves'),
    # forest floor ---------------------------------------------------------------
    ('polyhaven', 'forest_leaves_03', 'forest_floor', 'broadleaf_litter', ['temperate', 'mediterranean'], None, 'dense dry leaf litter'),
    ('polyhaven', 'forrest_sand_01', 'forest_floor', 'needles_on_sand', ['boreal', 'mediterranean'], None, 'pine needles on sandy soil'),
    ('polyhaven', 'mud_forest', 'forest_floor', 'tropical_wet_litter', ['tropical_rainforest', 'wetland'], None, 'dark wet mud with leaves'),
    ('ambientcg', 'ScatteredLeaves009', 'forest_floor', 'tropical_litter', ['tropical_rainforest'], None, 'photogrammetry; green+brown fallen leaves'),
    ('ambientcg', 'Moss001', 'forest_floor', 'moss', ['boreal', 'arctic_tundra', 'wetland'], None, 'photogrammetry; 0.45 m tile, needs macro breakup'),
    ('ambientcg', 'Ground037', 'forest_floor', 'mossy_grass', ['boreal', 'arctic_tundra', 'wetland'], None, 'photogrammetry; damp overgrown moss/grass'),
    # forest floor v1 components (GroundClassV3 forest floor: needle / broadleaf litter, moss, bare soil near trunks)
    ('polyhaven', 'forest_leaves_04', 'forest_floor', 'needle_litter', ['boreal', 'temperate', 'alpine'], '2k', 'pine forest litter: needles, twigs, bark flakes'),
    ('polyhaven', 'dry_decay_leaves', 'forest_floor', 'broadleaf_litter_decayed', ['temperate', 'boreal'], '2k', 'decaying broadleaf litter with twigs'),
    ('polyhaven', 'brown_mud_leaves_01', 'forest_floor', 'moss_on_humus', ['temperate', 'wetland', 'tropical_rainforest'], '2k', 'moss patches on dark humus'),
    ('polyhaven', 'forest_ground_04', 'soil', 'stony_forest_soil', ['boreal', 'temperate', 'alpine'], '2k', 'dark forest soil with stones (root zone, compacted)'),
    # soil -----------------------------------------------------------------------
    ('polyhaven', 'red_laterite_soil_stones', 'soil', 'red_laterite', ['tropical_rainforest', 'tropical_savanna'], None, 'red laterite + gravel'),
    ('polyhaven', 'forest_ground_06', 'soil', 'dark_humus', ['temperate', 'boreal', 'wetland'], None, 'compacted dark forest soil'),
    ('polyhaven', 'dry_ground_01', 'soil', 'pale_calcareous_arid', ['arid_desert', 'mediterranean'], None, 'baked cracked sandy-brown earth, 4 m'),
    ('polyhaven', 'cracked_red_ground', 'soil', 'red_clay_terra_rossa', ['mediterranean', 'tropical_savanna', 'arid_desert'], None, 'cracked red clay'),
    ('polyhaven', 'burned_ground_01', 'soil', 'volcanic_dark_proxy', ['volcanic'], '2k', 'charred ash ground; proxy for black volcanic soil'),
    # sand -----------------------------------------------------------------------
    ('polyhaven', 'dense_sand', 'sand', 'yellow_tan', ['arid_desert', 'mediterranean', 'temperate'], None, 'compacted tan sand'),
    ('polyhaven', 'red_sand', 'sand', 'red_desert', ['arid_desert', 'tropical_savanna'], None, 'dusty red sand (trampled, footprints)'),
    ('ambientcg', 'Ground052', 'sand', 'white_coral_beach', ['tropical_rainforest', 'tropical_savanna'], None, 'photogrammetry; white beach sand'),
    ('polyhaven', 'coast_sand_03', 'sand', 'coral_pebble_beach', ['tropical_rainforest', 'mediterranean'], '2k', 'coarse sand with coral + pebbles'),
    # rock -----------------------------------------------------------------------
    ('polyhaven', 'rock_01', 'rock', 'granite_grey', ['alpine', 'boreal', 'temperate'], None, 'grey smooth weathered rock (granite-like)'),
    ('polyhaven', 'tiger_rock', 'rock', 'granite_weathered_warm', ['tropical_savanna', 'arid_desert'], None, 'Namaqualand weathered granite boulder'),
    ('polyhaven', 'dark_rock', 'rock', 'basalt_volcanic', ['volcanic', 'arctic_tundra', 'alpine'], None, 'charcoal fractured rock (basalt proxy)'),
    ('polyhaven', 'worn_rock_natural_01', 'rock', 'sandstone_yellow', ['arid_desert', 'mediterranean'], None, 'yellow-brown sandstone'),
    ('polyhaven', 'rock_pitted_mossy', 'rock', 'sandstone_red', ['arid_desert', 'tropical_savanna'], None, 'red pitted sandstone; 1.0 m tile'),
    ('polyhaven', 'cliff_side', 'rock', 'sedimentary_orange', ['arid_desert'], None, 'orange layered sedimentary cliff'),
    ('polyhaven', 'marble_rock_01', 'rock', 'limestone_pale', ['mediterranean', 'alpine'], None, 'light grey-beige veined rock (limestone/marble proxy)'),
    ('polyhaven', 'lichen_rock', 'rock', 'lichen_boreal', ['boreal', 'arctic_tundra', 'alpine'], None, 'pale-green lichen patches'),
    ('polyhaven', 'mossy_rock', 'rock', 'mossy_wet', ['tropical_rainforest', 'temperate', 'wetland'], None, 'moss + lichen striated rock'),
    # snow / ice -------------------------------------------------------------------
    ('polyhaven', 'snow_01', 'snow_ice', 'trampled', ['temperate', 'boreal', 'alpine'], None, 'powdery snow with ruts'),
    ('polyhaven', 'snow_04', 'snow_ice', 'patchy_over_soil', ['arctic_tundra', 'boreal'], None, 'field snow with muddy furrows, 4 m'),
    ('ambientcg', 'Snow006', 'snow_ice', 'icy_compacted', ['arctic_tundra', 'alpine'], None, 'photogrammetry; flat stomped ice/snow'),
    # gravel -----------------------------------------------------------------------
    ('polyhaven', 'gravel_stones', 'gravel', 'grey_crushed', ['temperate', 'alpine', 'arctic_tundra'], None, 'coarse grey gravel'),
    ('polyhaven', 'gravelly_sand', 'gravel', 'desert_pavement', ['arid_desert', 'tropical_savanna', 'mediterranean'], None, 'Namaqualand gravelly sand'),
    ('polyhaven', 'coral_gravel', 'gravel', 'coral_coastal', ['tropical_rainforest'], None, 'coastal coral gravel'),
    ('polyhaven', 'rocky_trail', 'gravel', 'trail_mixed', ['boreal', 'alpine', 'mediterranean'], None, 'pine forest rocky trail'),
    ('ambientcg', 'Gravel024', 'gravel', 'black_volcanic', ['volcanic'], None, 'ambientCG PBRProcedural; black gravel (volcanic proxy)'),
    # asphalt ----------------------------------------------------------------------
    ('polyhaven', 'clean_asphalt', 'asphalt', 'neutral_dark', ['global'], None, 'clean dark-grey fine asphalt'),
    ('polyhaven', 'asphalt_04', 'asphalt', 'weathered_dry', ['arid_desert', 'tropical_savanna', 'mediterranean'], None, 'dry discoloured weathered asphalt, 4 m'),
    ('ambientcg', 'Asphalt020L', 'asphalt', 'smooth_large', ['global'], None, 'photogrammetry; 4.6 m tile'),
    # concrete ---------------------------------------------------------------------
    ('polyhaven', 'gravel_embedded_concrete', 'concrete', 'exposed_aggregate', ['global'], None, 'neutral grey-brown'),
    ('polyhaven', 'concrete_floor_03', 'concrete', 'weathered_exterior', ['global'], None, 'rough exterior slab'),
    ('polyhaven', 'cracked_concrete', 'concrete', 'cracked_plates', ['global'], None, 'large fractured plates'),
    # paving -----------------------------------------------------------------------
    ('polyhaven', 'concrete_tiles_02', 'paving', 'sidewalk_slabs', ['global'], None, 'rectangular concrete sidewalk tiles'),
    ('polyhaven', 'interlocking_concrete_pavers', 'paving', 'interlocking_pavers', ['global'], None, 'earthy interlocking pavers'),
    ('polyhaven', 'herringbone_brick_02', 'paving', 'herringbone_pavers', ['temperate'], None, 'herringbone concrete pavers'),
    ('polyhaven', 'cobblestone_pavement', 'paving', 'stone_setts', ['mediterranean', 'temperate'], None, 'square stone setts'),
    # mud / wetland ----------------------------------------------------------------
    ('polyhaven', 'brown_mud_03', 'mud_wetland', 'wet_mud', ['temperate', 'wetland', 'boreal'], None, 'glossy wet brown mud'),
    ('ambientcg', 'Ground106', 'mud_wetland', 'riverbed_mud_leaves', ['wetland', 'boreal', 'arctic_tundra'], None, 'photogrammetry; 2.5 m riverbed mud'),
    ('polyhaven', 'coral_mud_01', 'mud_wetland', 'coastal_tropical_sediment', ['tropical_rainforest', 'wetland'], None, 'coral coastal sediment (mangrove proxy)'),
    # land-use / niche classes (2k; each also falls back to a generic class) -------------
    ('polyhaven', 'farm_furrows', 'crop_bare', 'tilled_furrows', ['temperate', 'mediterranean', 'global'], '2k', 'ploughed furrows with straw bits'),
    ('polyhaven', 'farm_soil', 'crop_bare', 'ploughed_dark', ['temperate', 'boreal'], '2k', 'dark ploughed cloddy soil'),
    ('polyhaven', 'dry_mud_field_001', 'crop_bare', 'harvested_dry_field', ['arid_desert', 'tropical_savanna', 'mediterranean'], '2k', 'dry rutted farm field (harvested/fallow proxy)'),
    ('polyhaven', 'raked_dirt', 'vineyard_orchard', 'raked_inter_row', ['mediterranean', 'temperate'], '2k', 'raked dirt with leaves (vine/orchard inter-row)'),
    ('polyhaven', 'roots', 'mangrove', 'exposed_roots', ['tropical_rainforest', 'wetland'], '2k', 'exposed root mat; blend over coastal mud'),
    ('polyhaven', 'rocks_ground_09', 'quarry', 'crushed_aggregate', ['global'], '2k', 'broken crushed rock / gravel'),
    ('polyhaven', 'mud_cracked_dry_riverbed_002', 'salt_pan', 'cracked_pale_crust_proxy', ['arid_desert'], '2k', 'pale cracked riverbed; recolour toward white salt crust'),
    ('ambientcg', 'Grass001', 'golf', 'fine_turf', ['global'], '2k', 'ambientCG PBRProcedural; dense short turf (fairway/cemetery lawn)'),
    # macro variation (large-scale albedo / height breakup) ---------------------------
    ('polyhaven', 'rocky_terrain_02', 'macro_variation', 'grassy_rocky_90m', ['global'], 'macro', '90 m aerial terrain scan'),
    ('polyhaven', 'dirt_aerial_03', 'macro_variation', 'dry_dirt_25m', ['arid_desert', 'tropical_savanna', 'mediterranean'], 'macro', '25 m aerial dirt scan'),
]

# Existing hash-locked Poly Haven assets reused in place (role -> provenance file).
REUSE = [
    ('asphalt_02', 'asphalt', 'cracked_warm', 'provenance.json', 'asphalt'),
    ('concrete_floor_01', 'concrete', 'exposed_aggregate_warm', 'provenance.json', 'concrete'),
    ('brown_mud_dry', 'soil', 'brown_temperate', 'provenance.json', 'soil'),
    ('grass_ground', 'dry_grass', 'dry_turf', 'provenance.json', 'grass'),
    ('sand_02', 'sand', 'dark_coastal', 'provenance.json', 'sand'),
    ('clean_pebbles', 'gravel', 'river_pebbles', 'provenance.json', 'gravel'),
    ('rock_face_03', 'rock', 'warm_cliff', 'provenance.json', 'rock'),
    ('snow_02', 'snow_ice', 'fresh_powder', 'provenance.json', 'snow'),
    ('leaves_forest_ground', 'forest_floor', 'broadleaf_litter_yellow', 'forest_provenance.json', None),
    ('forrest_ground_03', 'forest_floor', 'pine_needles', 'forest_provenance.json', None),
    ('forest_leaves_02', 'forest_floor', 'mossy_twigs', 'humid_forest_provenance.json', None),
    ('forest_ground_05', 'forest_floor', 'compact_soil_leaves', 'humid_forest_provenance.json', None),
]

PH_MAPS = {  # map -> (Poly Haven key, colorspace)
    'albedo': ('Diffuse', 'sRGB'), 'normal': ('nor_dx', 'linear'), 'roughness': ('Rough', 'linear'),
    'ao': ('AO', 'linear'), 'displacement': ('Displacement', 'linear')}
# (resolution, format) per map per tier.  4k tier uses JPG for colour/normal/rough/AO to
# stay inside the 4 GiB budget and keeps displacement as 16-bit-capable 2k PNG.
PH_TIERS = {
    '4k': {'albedo': ('4k', 'jpg'), 'normal': ('4k', 'jpg'), 'roughness': ('4k', 'jpg'), 'ao': ('4k', 'jpg'), 'displacement': ('2k', 'png')},
    '2k': {'albedo': ('2k', 'png'), 'normal': ('2k', 'png'), 'roughness': ('2k', 'jpg'), 'ao': ('2k', 'jpg'), 'displacement': ('2k', 'png')},
    'macro': {'albedo': ('2k', 'png'), 'normal': ('2k', 'jpg'), 'roughness': ('2k', 'jpg'), 'displacement': ('2k', 'png')},
    'supplement': {'ao': ('2k', 'jpg'), 'displacement': ('2k', 'png')},
}
ACG_SUFFIX = {'albedo': 'Color', 'normal': 'NormalDX', 'roughness': 'Roughness', 'ao': 'AmbientOcclusion', 'displacement': 'Displacement'}


def _check_host(url):
    host = urllib.parse.urlparse(url).hostname
    if urllib.parse.urlparse(url).scheme != 'https' or host not in ALLOWED_HOSTS:
        raise ValueError('Host not allowlisted: ' + url)


def _get(url, timeout=120):
    _check_host(url)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        _check_host(r.geturl())  # also validates the redirect target
        return r.read()


def _cached_json(name, url):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        path.write_bytes(_get(url))
    return json.loads(path.read_text(encoding='utf-8'))


def _ph_pick(files, key, res, fmt):
    """Requested (res, fmt) or the nearest fallback; (res, fmt, None) if the map is absent."""
    for r, f in [(res, fmt), (res, 'png' if fmt == 'jpg' else 'jpg'), ('2k', 'png'), ('2k', 'jpg')]:
        node = files.get(key, {}).get(r, {}).get(f)
        if node:
            if not node['url'].startswith('https://dl.polyhaven.org/'):
                raise ValueError('unexpected Poly Haven asset host ' + node['url'])
            return r, f, node
    return res, fmt, None


def tier_for(cls, override):
    return override or ('4k' if cls in HI_RES_CLASSES else '2k')


def plan():
    acg = {a['assetId']: a for a in _cached_json(
        'ambientcg_materials.json',
        'https://ambientcg.com/api/v2/full_json?type=Material&limit=3000&include=tagData,displayData,dimensionsData,downloadData')['foundAssets']}
    jobs, assets = [], []
    for source, aid, cls, variant, biomes, override, note in SELECTION:
        tier = tier_for(cls, override)
        target = OUT / f'{source}_{aid}'
        entry = {'source': source, 'id': aid, 'class': cls, 'variant': variant, 'biome_hints': biomes, 'tier': tier, 'note': note, 'dir': target}
        if source == 'polyhaven':
            info = _cached_json(f'polyhaven_info_{aid}.json', 'https://api.polyhaven.com/info/' + aid)
            files = _cached_json(f'polyhaven_files_{aid}.json', 'https://api.polyhaven.com/files/' + aid)
            entry['info'] = info
            for m, (res, fmt) in PH_TIERS[tier].items():
                key, cs = PH_MAPS[m]
                res, fmt, f = _ph_pick(files, key, res, fmt)
                if f is None:
                    entry.setdefault('missing_maps', []).append(m)
                    continue
                jobs.append({'kind': 'file', 'url': f['url'], 'md5': f['md5'], 'size': f['size'],
                             'target': target / f'{m}_{res}.{fmt}', 'asset': aid, 'map': m, 'res': res, 'fmt': fmt, 'colorspace': cs})
        else:
            a = acg[aid]
            entry['info'] = {k: a[k] for k in ('assetId', 'displayName', 'displayCategory', 'tags', 'creationMethod', 'dimensionX', 'dimensionY', 'shortLink', 'releaseDate')}
            attr = '4K-JPG' if tier == '4k' else '2K-JPG'
            dl = [d for d in a['downloadFolders']['default']['downloadFiletypeCategories']['zip']['downloads'] if d['attribute'] == attr][0]
            jobs.append({'kind': 'zip', 'url': dl['downloadLink'], 'size': dl['size'], 'md5': None, 'target': target,
                         'asset': aid, 'attr': attr, 'zipname': dl['fileName']})
        assets.append(entry)
    for aid, cls, variant, prov, role in REUSE:
        files = _cached_json(f'polyhaven_files_{aid}.json', 'https://api.polyhaven.com/files/' + aid)
        target = OUT / f'polyhaven_{aid}'
        for m, (res, fmt) in PH_TIERS['supplement'].items():
            key, cs = PH_MAPS[m]
            res, fmt, f = _ph_pick(files, key, res, fmt)
            if f is None:
                continue
            jobs.append({'kind': 'file', 'url': f['url'], 'md5': f['md5'], 'size': f['size'],
                         'target': target / f'{m}_{res}.{fmt}', 'asset': aid, 'map': m, 'res': res, 'fmt': fmt, 'colorspace': cs})
    total = sum(j['size'] for j in jobs)
    return assets, jobs, total


def _fetch_file(job):
    target = job['target']
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        payload = _get(job['url'], timeout=300)
        if len(payload) != job['size'] or hashlib.md5(payload).hexdigest() != job['md5']:
            raise ValueError('checksum/size mismatch ' + job['url'])
        tmp = target.with_suffix('.partial')
        tmp.write_bytes(payload)
        tmp.replace(target)
    payload = target.read_bytes()
    if len(payload) != job['size'] or hashlib.md5(payload).hexdigest() != job['md5']:
        raise ValueError('existing file mismatch ' + str(target))
    return {'asset': job['asset'], 'map': job['map'], 'path': target.relative_to(ROOT).as_posix(), 'source_url': job['url'],
            'md5': job['md5'], 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload),
            'resolution': job['res'], 'format': job['fmt'], 'colorspace': job['colorspace'],
            'normal_convention': 'DirectX' if job['map'] == 'normal' else None}


def _fetch_zip(job):
    target = job['target']
    target.mkdir(parents=True, exist_ok=True)
    record = target / '_zip_record.json'
    if record.exists():
        return json.loads(record.read_text(encoding='utf-8'))
    payload = _get(job['url'], timeout=600)
    if len(payload) != job['size']:
        raise ValueError('zip size mismatch ' + job['url'])
    out = {'asset': job['asset'], 'zip': job['zipname'], 'zip_url': job['url'], 'zip_bytes': len(payload),
           'zip_sha256': hashlib.sha256(payload).hexdigest(), 'files': []}
    res = job['attr'].split('-')[0].lower()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = z.namelist()
        for m, suffix in ACG_SUFFIX.items():
            want = f"{job['asset']}_{job['attr']}_{suffix}.jpg"
            if want not in names:
                continue
            info = z.getinfo(want)
            if info.file_size > 200 * 1024 ** 2 or '/' in want or '\\' in want:
                raise ValueError('unexpected zip member ' + want)
            data = z.read(want)
            dest = target / f'{m}_{res}.jpg'
            dest.write_bytes(data)
            out['files'].append({'asset': job['asset'], 'map': m, 'path': dest.relative_to(ROOT).as_posix(),
                                 'source_url': job['url'] + '#' + want, 'md5': None, 'sha256': hashlib.sha256(data).hexdigest(),
                                 'bytes': len(data), 'resolution': res, 'format': 'jpg',
                                 'colorspace': 'sRGB' if m == 'albedo' else 'linear',
                                 'normal_convention': 'DirectX' if m == 'normal' else None})
        out['zip_members'] = names
    record.write_text(json.dumps(out, indent=2), encoding='utf-8')
    return out


def fetch():
    assets, jobs, total = plan()
    print('planned download bytes', total, f'({total / 1024 ** 3:.2f} GiB)', flush=True)
    if total > BUDGET_BYTES:
        raise ValueError('plan exceeds 4 GiB budget')

    def run(job):
        r = _fetch_file(job) if job['kind'] == 'file' else _fetch_zip(job)
        print('ok', job['asset'], job.get('map', job.get('attr')), flush=True)
        return r
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run, jobs))
    files = []
    for r in results:
        files.extend(r['files'] if 'zip' in r else [r])
    manifest = {'fetched_utc': datetime.now(timezone.utc).isoformat(), 'download_bytes': total,
                'budget_bytes': BUDGET_BYTES, 'files': files,
                'zips': [{k: v for k, v in r.items() if k != 'files'} for r in results if 'zip' in r]}
    (OUT / '_fetch_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('files', len(files), 'bytes on disk', sum(f['bytes'] for f in files))
    return manifest


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'plan'
    if cmd == 'plan':
        a, j, t = plan()
        print(len(a), 'new assets,', len(j), 'jobs,', t, 'bytes', f'({t / 1024 ** 3:.2f} GiB)')
    elif cmd == 'fetch':
        fetch()
