"""Acquire the CC0 textures for regional trees v1 (Mediterranean cypress, stone pine, eucalyptus).

Reuses the download / verification code of tools/fetch_vegetation_textures_v1.py (https only, host allowlist,
Poly Haven md5 + size check, ambientCG zip size check + sha256, zip-member sanity checks); only the selection and the
output directory differ. v1 sources (data/assets/vegetation_procedural_v1/_sources) are read, never written.

Sources (CC0-1.0 only):
  * ambientCG LeafSet019   - scale-leaf / needle conifer sprays (cypress foliage card)
  * Poly Haven bark_bluegum - smooth, pale, patchy Eucalyptus globulus bark (eucalyptus)
  * Poly Haven pine_bark    - plated pine bark (stone pine)
  * Poly Haven chinese_cedar_bark - fibrous, stringy cypress-family bark (cypress)
  The eucalyptus leaf card reuses ambientCG LeafSet013 (lanceolate leaves) already fetched by the v1 tool.

Usage:  .venv\\Scripts\\python.exe tools\\fetch_regional_tree_textures_v1.py plan|fetch
Output: data/assets/vegetation_regional_v1/_sources/<source>_<id>/<map>_2k.jpg
        data/assets/vegetation_regional_v1/_sources/provenance_regional_v1.json
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import fetch_vegetation_textures_v1 as fv  # noqa: E402

OUT = ROOT / 'data/assets/vegetation_regional_v1/_sources'
SELECTION = [
    ('ambientcg', 'LeafSet019', 'leaf_cypress', 'conifer scale-leaf sprays (Cupressus sempervirens foliage proxy, tinted dark green)'),
    ('polyhaven', 'bark_bluegum', 'bark_eucalyptus', 'smooth pale patchy blue gum bark (Eucalyptus globulus scan)'),
    ('polyhaven', 'pine_bark', 'bark_stone_pine', 'plated fissured pine bark (Pinus pinea proxy)'),
    ('polyhaven', 'chinese_cedar_bark', 'bark_cypress', 'fibrous stringy cypress-family bark (Cupressus proxy)'),
]
REUSED = [('ambientcg', 'LeafSet013', 'leaf_eucalyptus', 'lanceolate leaves (eucalyptus adult leaf proxy, tinted grey-green)',
           'data/assets/vegetation_procedural_v1/_sources/provenance_v1.json')]


def main(mode):
    fv.OUT, fv.CACHE, fv.SELECTION = OUT, OUT / '_api_cache', SELECTION
    assets, jobs, total = fv.plan()
    print(f'{len(assets)} assets, {len(jobs)} downloads, {total / 1024 ** 2:.1f} MiB')
    if total > fv.BUDGET_BYTES:
        raise SystemExit('budget exceeded')
    # licence check: Poly Haven publishes everything CC0 (no per-asset licence field); ambientCG likewise. Refuse any
    # asset whose API record names another licence.
    for a in assets:
        cache = OUT / '_api_cache' / (f"polyhaven_info_{a['id']}.json" if a['source'] == 'polyhaven' else 'ambientcg_atlas.json')
        info = json.loads(cache.read_text(encoding='utf-8'))
        if a['source'] == 'ambientcg':
            info = next(x for x in info['foundAssets'] if x['assetId'] == a['id'])
        lic = str(info.get('license') or info.get('licence') or 'CC0')
        if 'CC0' not in lic.upper():
            raise SystemExit(f"non-CC0 licence for {a['id']}: {lic}")
        a['license_check'] = 'API record carries no non-CC0 licence; provider terms: all assets CC0-1.0'
    if mode == 'plan':
        for j in jobs:
            print(f"  {j['asset']:24s} {j.get('map', 'zip'):10s} {j['size'] / 1024 ** 2:7.2f} MiB  {j['url']}")
        return
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(lambda j: fv._fetch_file(j) if j['kind'] == 'file' else fv._fetch_zip(j), jobs))
    files = [f for r in results for f in r]
    for a in assets:
        a['files'] = [f for f in files if f['asset'] == a['id']]
    v1 = {a['id']: a for a in json.loads((ROOT / REUSED[0][4]).read_text(encoding='utf-8'))['assets']}
    reused = []
    for source, aid, role, note, prov in REUSED:
        e = dict(v1[aid]); e.update(role=role, note=note, reused_from=prov)
        reused.append(e)
    prov = {'schema': 'truthtracks.vegetation_texture_sources.v1', 'generated_utc': datetime.now(timezone.utc).isoformat(),
            'tool': 'tools/fetch_regional_tree_textures_v1.py', 'license_policy': 'CC0-1.0 only',
            'allowed_hosts': sorted(fv.ALLOWED_HOSTS), 'total_bytes': sum(f['bytes'] for f in files), 'assets': assets + reused}
    (OUT / 'provenance_regional_v1.json').write_text(json.dumps(prov, indent=2), encoding='utf-8')
    print('wrote', OUT / 'provenance_regional_v1.json', round(prov['total_bytes'] / 1024 ** 2, 1), 'MiB')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'plan')
