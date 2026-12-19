"""Acquire the CC0 bark / leaf / straw textures for procedural vegetation v1.

Sources (CC0 only):
  * ambientCG  - leaf atlases (LeafSetNNN / FoliageNNN, 2K-JPG zips incl. Opacity)
                 and ThatchedRoof001A (straw for hay bales).  Zip size verified
                 against the v2 full_json API; sha256 recorded after download.
  * Poly Haven - bark scans (2k JPG diffuse / nor_gl / nor_dx / rough); each file
                 verified against the md5 + size published by api.polyhaven.com/files.

Every request is https and restricted to ALLOWED_HOSTS (redirect targets too).
Total new download is capped at BUDGET_BYTES (1.5 GiB).

Usage:  .venv\\Scripts\\python.exe tools\\fetch_vegetation_textures_v1.py plan|fetch
Output: data/assets/vegetation_procedural_v1/_sources/<source>_<id>/<map>_2k.jpg
        data/assets/vegetation_procedural_v1/_sources/provenance_v1.json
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
OUT = ROOT / 'data/assets/vegetation_procedural_v1/_sources'
CACHE = OUT / '_api_cache'
UA = {'User-Agent': 'TruthTracks/0.3 CC0 procedural vegetation preparation'}
ALLOWED_HOSTS = {'api.polyhaven.com', 'dl.polyhaven.org', 'ambientcg.com',
                 'acg-download.struffelproductions.com'}
BUDGET_BYTES = int(1.5 * 1024 ** 3)
MAX_MEMBER_BYTES = 64 * 1024 ** 2

# (source, id, role, note)
SELECTION = [
    ('ambientcg', 'LeafSet024', 'leaf_birch', 'small serrated ovate leaves (birch proxy)'),
    ('ambientcg', 'LeafSet016', 'leaf_oak', 'lobed oak leaves'),
    ('ambientcg', 'LeafSet005', 'leaf_apple', 'serrated elliptic leaves with petiole (apple proxy)'),
    ('ambientcg', 'LeafSet002', 'leaf_acacia', 'small compound leaflets (acacia proxy)'),
    ('ambientcg', 'LeafSet013', 'leaf_olive', 'narrow lanceolate leaves (olive proxy, tinted silver-green)'),
    ('ambientcg', 'LeafSet022', 'leaf_mangrove', 'elliptic entire leaves (mangrove proxy)'),
    ('ambientcg', 'LeafSet029', 'leaf_grape', 'lobed ivy-like leaves (grapevine proxy)'),
    ('ambientcg', 'Foliage001', 'blade_grass', 'long green blades (reed / corn / rice leaf texture)'),
    ('ambientcg', 'Foliage002', 'seedhead', 'grass seed heads (reed plume / rice panicle texture)'),
    ('ambientcg', 'ThatchedRoof001A', 'straw', 'straw thatch (hay bale surface)'),
    ('ambientcg', 'Foliage003', 'seedhead_weeds', 'weed / grass stems with seed heads (meadow heads, grass v1)'),
    ('ambientcg', 'Moss001', 'moss', 'moss surface (tundra moss cushions, grass v1)'),
    ('polyhaven', 'reed_roof_04', 'straw_cut_ends', 'thatch butt ends (photo of cut straw/reed stubble; hay bale end faces)'),
    ('polyhaven', 'bark_willow', 'bark_oak', 'deeply furrowed bark (oak proxy)'),
    ('polyhaven', 'bark_brown_02', 'bark_apple', 'brown bark with knots (apple proxy)'),
    ('polyhaven', 'bark_willow_02', 'bark_acacia', 'rough dry fissured bark (acacia proxy) + vine posts'),
    ('polyhaven', 'jolcham_oak_bark_01', 'bark_olive', 'grey fissured weathered bark (olive proxy)'),
    ('polyhaven', 'palm_tree_bark', 'bark_palm_coconut', 'ringed grey palm trunk'),
    ('polyhaven', 'palm_bark', 'bark_palm_date', 'ridged palm trunk (date palm proxy)'),
    ('polyhaven', 'chinese_hackberry_bark', 'bark_mangrove', 'smooth grey-brown bark with lenticels (mangrove proxy)'),
    ('polyhaven', 'bark_brown_01', 'bark_grape', 'fibrous brown bark (grapevine trunk proxy)'),
]

PH_MAPS = {'albedo': ('Diffuse', 'sRGB'), 'normal_gl': ('nor_gl', 'linear'),
           'normal_dx': ('nor_dx', 'linear'), 'roughness': ('Rough', 'linear')}
ACG_MAPS = {'albedo': ('Color', 'sRGB'), 'opacity': ('Opacity', 'linear'), 'normal_gl': ('NormalGL', 'linear'),
            'normal_dx': ('NormalDX', 'linear'), 'roughness': ('Roughness', 'linear')}


def _check_host(url):
    p = urllib.parse.urlparse(url)
    if p.scheme != 'https' or p.hostname not in ALLOWED_HOSTS:
        raise ValueError('Host not allowlisted: ' + url)


def _get(url, timeout=120):
    _check_host(url)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        _check_host(r.geturl())
        return r.read()


def _cached_json(name, url):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        path.write_bytes(_get(url))
    return json.loads(path.read_text(encoding='utf-8'))


def plan():
    acg = {}
    for typ in ('Atlas', 'Material'):
        data = _cached_json(f'ambientcg_{typ.lower()}.json',
                            f'https://ambientcg.com/api/v2/full_json?type={typ}&limit=3000&include=tagData,displayData,dimensionsData,downloadData')
        acg.update({a['assetId']: a for a in data['foundAssets']})
    jobs, assets = [], []
    for source, aid, role, note in SELECTION:
        target = OUT / f'{source}_{aid}'
        entry = {'source': source, 'id': aid, 'role': role, 'note': note, 'dir': target.relative_to(ROOT).as_posix(),
                 'license': 'CC0-1.0'}
        if source == 'polyhaven':
            info = _cached_json(f'polyhaven_info_{aid}.json', 'https://api.polyhaven.com/info/' + aid)
            files = _cached_json(f'polyhaven_files_{aid}.json', 'https://api.polyhaven.com/files/' + aid)
            entry['page'] = 'https://polyhaven.com/a/' + aid
            entry['authors'] = info.get('authors')
            entry['dimensions_mm'] = info.get('dimensions')
            for m, (key, cs) in PH_MAPS.items():
                node = files[key]['2k']['jpg']
                if not node['url'].startswith('https://dl.polyhaven.org/'):
                    raise ValueError('unexpected host ' + node['url'])
                jobs.append({'kind': 'file', 'url': node['url'], 'md5': node['md5'], 'size': node['size'],
                             'target': target / f'{m}_2k.jpg', 'asset': aid, 'map': m, 'colorspace': cs})
        else:
            a = acg[aid]
            entry['page'] = a['shortLink']
            entry['dimensions_cm'] = [a.get('dimensionX'), a.get('dimensionY')]
            entry['data_type'] = a['dataType']
            dl = [d for d in a['downloadFolders']['default']['downloadFiletypeCategories']['zip']['downloads']
                  if d['attribute'] == '2K-JPG'][0]
            jobs.append({'kind': 'zip', 'url': dl['downloadLink'], 'size': dl['size'], 'target': target,
                         'asset': aid, 'zipname': dl['fileName']})
        assets.append(entry)
    return assets, jobs, sum(j['size'] for j in jobs)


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
    return [{'asset': job['asset'], 'map': job['map'], 'path': target.relative_to(ROOT).as_posix(),
             'source_url': job['url'], 'md5': job['md5'], 'sha256': hashlib.sha256(payload).hexdigest(),
             'bytes': len(payload), 'colorspace': job['colorspace'], 'license': 'CC0-1.0'}]


def _fetch_zip(job):
    target = job['target']
    target.mkdir(parents=True, exist_ok=True)
    record = target / '_zip_record.json'
    if record.exists():
        return json.loads(record.read_text(encoding='utf-8'))['files']
    payload = _get(job['url'], timeout=600)
    if len(payload) != job['size']:
        raise ValueError('zip size mismatch ' + job['url'])
    zip_sha = hashlib.sha256(payload).hexdigest()
    files = []
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = z.namelist()
        for m, (suffix, cs) in ACG_MAPS.items():
            want = f"{job['asset']}_2K-JPG_{suffix}.jpg"
            if want not in names:
                continue
            info = z.getinfo(want)
            if info.file_size > MAX_MEMBER_BYTES or '/' in want or '\\' in want or '..' in want:
                raise ValueError('unexpected zip member ' + want)
            data = z.read(want)
            dest = target / f'{m}_2k.jpg'
            dest.write_bytes(data)
            files.append({'asset': job['asset'], 'map': m, 'path': dest.relative_to(ROOT).as_posix(),
                          'source_url': job['url'] + '#' + want, 'zip_sha256': zip_sha, 'zip_bytes': len(payload),
                          'md5': None, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data),
                          'colorspace': cs, 'license': 'CC0-1.0'})
    record.write_text(json.dumps({'zip': job['zipname'], 'zip_members': names, 'files': files}, indent=2), encoding='utf-8')
    return files


def main(mode):
    assets, jobs, total = plan()
    print(f'{len(assets)} assets, {len(jobs)} downloads, {total / 1024 ** 2:.1f} MiB')
    if total > BUDGET_BYTES:
        raise SystemExit('budget exceeded')
    if mode == 'plan':
        for j in jobs:
            print(f"  {j['asset']:24s} {j.get('map', 'zip'):10s} {j['size'] / 1024 ** 2:7.2f} MiB  {j['url']}")
        return
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(lambda j: _fetch_file(j) if j['kind'] == 'file' else _fetch_zip(j), jobs))
    files = [f for r in results for f in r]
    for a in assets:
        a['files'] = [f for f in files if f['asset'] == a['id']]
    prov = {'schema': 'truthtracks.vegetation_texture_sources.v1', 'generated_utc': datetime.now(timezone.utc).isoformat(),
            'tool': 'tools/fetch_vegetation_textures_v1.py', 'license_policy': 'CC0-1.0 only',
            'allowed_hosts': sorted(ALLOWED_HOSTS), 'total_bytes': sum(f['bytes'] for f in files), 'assets': assets}
    (OUT / 'provenance_v1.json').write_text(json.dumps(prov, indent=2), encoding='utf-8')
    print('wrote', OUT / 'provenance_v1.json', prov['total_bytes'] / 1024 ** 2, 'MiB')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'plan')
