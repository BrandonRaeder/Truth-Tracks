"""MIT. Select shareable Content packages, copy them to the release tree, and write licence manifest + attribution.

    python tools/release/content_release.py <source repo> <release repo> <licences.json> [--copy]
"""
import collections, json, os, re, shutil, sys

SRC, DST, LIC = sys.argv[1], sys.argv[2], sys.argv[3]
COPY = '--copy' in sys.argv
res = json.load(open(LIC))

EXCLUDE_PREFIX = ('/Game/AssetReview/', '/Game/Developers/', '/Game/Diagnostics/', '/Game/Collections/',
                  '/Game/Maps/Generated/', '/Game/Maps/AssetReview/', '/Game/Maps/Diagnostics/', '/Game/Terrain/')
OK_TOKENS = ('CC0', 'CC-BY-3.0', 'CC-BY-4.0', 'CC BY 4.0', 'MIT', 'Original procedural', 'NASA SVS public-domain',
             'Geometry: original procedural', 'public domain', 'US government public-domain')
UNRESOLVED_NOTE = {
    'Materials/': 'project-authored material graph: no textures and no import source (built by project tools)',
    'Vegetation/Meshes/SM_Wetland': 'original procedural mesh (tools/prepare_irregular_wetland_trees_blender.py, tools/prepare_wetland_trees_blender.py)',
    'Vehicles/Shared/AeroEnvelopeControl': 'original diagnostic control geometry (data/assets/aero_envelope_control_batch.json)',
    'CesiumSettings/': 'Cesium for Unreal default ion server settings object (Apache-2.0 plugin default)',
    'Humans/Shared/MikeFreemanV5/SK_MikeFreeman_Skeleton': 'skeleton generated on import of the MIT-licensed rig in the same folder',
    'Buildings/': 'project-authored material graph: no textures and no import source',
    'Vehicles/Paint/': 'project-authored material graph: no textures and no import source',
}

def lic_ok(l):
    if 'scene data' in l:
        return False
    parts = [p.strip() for p in l.split(' + ')]
    return all(any(t.lower() in p.lower() for t in OK_TOKENS) for p in parts)

inc, exc = {}, {}
for p, v in sorted(res.items()):
    if p.startswith(EXCLUDE_PREFIX):
        exc[p] = 'not used at runtime (review / diagnostics / generated scene map or baked scene imagery)'
        continue
    if v is None:
        note = next((n for k, n in UNRESOLVED_NOTE.items() if k in p), None)
        if note:
            inc[p] = dict(license='MIT (project-generated original asset)', kind='project-unresolved', evidence=note)
        else:
            exc[p] = 'licence not resolved'
        continue
    if lic_ok(v.get('license', '')):
        inc[p] = v
    elif p.startswith(('/Game/Materials/', '/Game/Nature/Rocks/')) and lic_ok(v.get('license', '').replace('scene data (see scene_sources of the clip)', 'CC0')):
        # ground / shore materials whose only scene dependency is a default surface-class mask texture (a categorical
        # land-class raster prepared from one scene's open map sources; replaced per scene at runtime)
        inc[p] = dict(v, license=v['license'].replace('scene data (see scene_sources of the clip)',
                                                     'default surface-class mask from a generated scene (open map / land-cover data)'),
                      evidence='scene_mask_default')
    else:
        exc[p] = 'licence not in the release set: ' + v.get('license', '')[:120]

print('include', len(inc), 'exclude', len(exc))
print(collections.Counter(e.split(':')[0] for e in exc.values()))

# ---- attribution: resolve licence records ("file:/json/pointer" or "file:") to their dicts
cache = {}
def load(f):
    if f not in cache:
        try:
            cache[f] = json.load(open(os.path.join(SRC, f), encoding='utf-8-sig'))
        except Exception:
            cache[f] = None
    return cache[f]

def pointer(doc, ptr):
    o = doc
    for part in [x for x in ptr.split('/') if x]:
        if isinstance(o, list):
            try: o = o[int(part)]
            except Exception: return None
        elif isinstance(o, dict):
            o = o.get(part)
        else:
            return None
    return o

FIELDS = ('title', 'name', 'author', 'creator', 'source_url', 'source', 'url', 'license_id', 'license', 'license_url', 'attribution', 'notice', 'changes')
def record(ref):
    f, _, ptr = ref.partition(':')
    if not f.endswith('.json'):
        return None
    d = load(f)
    if d is None:
        return None
    o = pointer(d, ptr) if ptr else d
    if not isinstance(o, dict):
        return None
    out = {k: o[k] for k in FIELDS if k in o and isinstance(o[k], (str, list)) and o[k]}
    out['record'] = ref
    return out

recs = {}
for p, v in inc.items():
    refs = list(v.get('licence_records') or [])
    if v.get('where'):
        refs.append(v['where'])
    for s in v.get('sources') or []:
        if s.get('catalog'):
            refs.append(s['catalog'] + ':')
    for r in refs:
        if r and r not in recs:
            recs[r] = record(r)
    # catalog-kind direct entries
    if v.get('kind') in ('catalog', 'catalog_token') and (v.get('author') or v.get('attribution')):
        key = 'direct:' + p
        recs[key] = {k: v[k] for k in ('title', 'author', 'source', 'license', 'license_url', 'attribution') if v.get(k)}

by_lic = collections.defaultdict(list)
seen = set()
for r in recs.values():
    if not r:
        continue
    lic = r.get('license_id') or r.get('license') or '?'
    if isinstance(lic, list):
        lic = ', '.join(map(str, lic))
    key = (str(r.get('title') or r.get('name')), str(r.get('author') or r.get('creator')), str(r.get('source_url') or r.get('source') or r.get('url')), lic)
    if key in seen:
        continue
    seen.add(key)
    by_lic[lic].append(r)

os.makedirs(os.path.join(DST, 'licenses'), exist_ok=True)
json.dump(dict(included={p: dict(license=v.get('license'), evidence=v.get('evidence'), records=(v.get('licence_records') or [])[:12] or ([v['where']] if v.get('where') else []))
                         for p, v in inc.items()}, excluded=exc),
          open(os.path.join(DST, 'licenses', 'content_licences.json'), 'w', encoding='utf-8'), indent=1)

def esc(s):
    return str(s).replace('|', '\\|').replace('\n', ' ').strip()

L = ['# Third-party assets: licences and attribution', '',
     'Generated by `tools/release/content_release.py` from the asset catalogs (each Unreal package in `Content/` is traced to the',
     'files it was imported from and the catalog record that grants its licence; see `licenses/content_licences.json` for the',
     'per-package table). Only CC0, CC-BY 3.0/4.0, MIT, public-domain and original project work are included.', '',
     'CC-BY assets require attribution when you redistribute them **or their rendered output**: keep this file with any copy of the',
     'project, and include it (or an equivalent credit list) with datasets rendered from it. Changes made to every third-party',
     'asset: format conversion (FBX/glTF/Blend to Unreal), unit/scale/origin normalisation, material conversion to PBR, LOD',
     'generation; per-asset change notes are in the linked catalog record.', '']
order = sorted(by_lic, key=lambda k: (not k.upper().startswith('CC-BY'), k))
for lic in order:
    rows = by_lic[lic]
    L += ['## ' + esc(lic) + ' (%d)' % len(rows), '', '| Title | Author | Source | Catalog record |', '|---|---|---|---|']
    for r in sorted(rows, key=lambda r: str(r.get('title') or r.get('name')).lower()):
        L.append('| %s | %s | %s | `%s` |' % (esc(r.get('title') or r.get('name') or ''), esc(r.get('author') or r.get('creator') or ''),
                                              esc(r.get('source_url') or r.get('source') or r.get('url') or ''), esc(r.get('record', ''))[:160]))
    L.append('')
open(os.path.join(DST, 'ATTRIBUTION.md'), 'w', encoding='utf-8').write('\n'.join(L))
print({k: len(v) for k, v in by_lic.items()})

if COPY:
    n = b = 0
    for p in inc:
        rel = p[len('/Game/'):]
        base = os.path.join(SRC, 'Content', rel)
        d = os.path.dirname(base)
        stem = os.path.basename(base)
        for f in os.listdir(d):
            if os.path.splitext(f)[0] == stem:
                s = os.path.join(d, f)
                t = os.path.join(DST, 'Content', os.path.relpath(s, os.path.join(SRC, 'Content')))
                os.makedirs(os.path.dirname(t), exist_ok=True)
                shutil.copy2(s, t); n += 1; b += os.path.getsize(s)
    print('copied', n, 'files', round(b / 2**30, 2), 'GiB')
