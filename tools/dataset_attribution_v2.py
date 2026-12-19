"""MIT. Dataset attribution v2: v1 (tools/dataset_attribution_v1.py) + tracing of what rendered assets are made of.

v1 resolved meshes / materials only against the /Game paths and ids named in the asset catalogs and reported project
material graphs without their texture inputs. v2 traces every asset that v1 could not resolve (or reported as a project graph):

  * the Unreal package (Content/<path>.uasset) is read: its import source files ("RelativeFilename" of the texture / mesh
    import data, e.g. data/assets/buildings/brick_wall_001/color_4k.jpg) and the /Game packages it references (material ->
    parent material / textures, mesh -> materials) are followed recursively (depth 4);
  * a source file resolves to the catalog record that names it (any data/assets/**.json record with a licence containing the
    file path) or to the catalog of the asset directory that contains it (the nearest data/assets/<dir>/**.json with a top-level
    licence, e.g. vegetation_procedural_v1/catalog_v1.json: "Geometry: original procedural output. Textures: CC0-1.0 ...");
  * a package without any imported source (geometry / graph built in the editor by a project tool) resolves as project-
    generated original work (MIT) when a project authoring tool (tools/*.py) names it (its folder and asset stem) - the tool is
    recorded as evidence; its referenced packages are still traced;
  * material lists truncated in labels/components.json (600 characters) leave fragments that are not packages: these are
    reported as truncated references, not as unresolved assets.
An asset is resolved when all of its sources and references are; anything else stays unresolved (never guessed).
"""
import functools
import json
import re
from pathlib import Path

import dataset_attribution_v1 as A1

ROOT = A1.ROOT
CONTENT = ROOT / 'Content'
REL = re.compile(rb'"RelativeFilename"\s*:\s*"([^"]+)"')
GAME = re.compile(rb'/Game/[A-Za-z0-9_/\-]+')
DATA = re.compile(r'data/assets/[A-Za-z0-9_./\- ]+\.[A-Za-z0-9]{2,5}')


@functools.lru_cache(maxsize=1)
def file_index():
    """data/assets source file -> licence record; asset directory -> catalog licence record."""
    files, dirs = {}, {}
    for f in sorted((ROOT / 'data/assets').rglob('*.json')):
        if f.stat().st_size > 64 * 2 ** 20 or '_api_cache' in f.parts:
            continue
        try:
            d = json.loads(f.read_text(encoding='utf-8-sig'))
        except (ValueError, OSError, UnicodeDecodeError):
            continue
        rel = f.relative_to(ROOT).as_posix()
        top = A1._record(d, f'{rel}:') if isinstance(d, dict) else None
        gen = d.get('generator') if isinstance(d, dict) else None
        gen = gen if isinstance(gen, str) else (gen.get('geometry') if isinstance(gen, dict) and isinstance(gen.get('geometry'), str) else None)
        if top is None and gen and gen.startswith('tools/') and (ROOT / gen).is_file():
            top = dict(license='MIT (project-generated original asset)', license_url=None, source=gen, author='TruthTracks contributors',
                       title=f.parent.name, attribution=None, where=f'{rel}: generator {gen}')
        if top:
            dirs.setdefault(f.parent.relative_to(ROOT).as_posix(), dict(top, catalog=rel))

        def walk(o, inherited, depth):
            if depth > 12:
                return
            if isinstance(o, dict):
                r = A1._record(o, rel) or inherited
                for v in o.values():
                    if isinstance(v, str) and r is not None:
                        for m in DATA.findall(v.replace('\\', '/')):
                            files.setdefault(m, dict(r, catalog=rel))
                    elif isinstance(v, (dict, list)):
                        walk(v, r, depth + 1)
            elif isinstance(o, list):
                for v in o:
                    if isinstance(v, str) and inherited is not None:
                        for m in DATA.findall(v.replace('\\', '/')):
                            files.setdefault(m, dict(inherited, catalog=rel))
                    else:
                        walk(v, inherited, depth + 1)
        walk(d, top, 0)
    return files, dirs


def resolve_file(path):
    files, dirs = file_index()
    p = path.replace('\\', '/')
    i = p.find('data/assets/')
    if i < 0:
        return generated_file(p)
    p = p[i:]
    if p in files:
        return dict(files[p], kind='source_file')
    d = Path(p).parent.as_posix()
    while d.startswith('data/assets/') and d != 'data/assets':
        if d in dirs:
            return dict(dirs[d], kind='asset_directory_catalog')
        d = Path(d).parent.as_posix()
    return generated_file(p)   # a file in data/assets without a catalog, written by a project tool (e.g. water/ocean_zero.png)


def generated_file(p):
    """Import sources outside data/assets (Saved/AssetStaging/<set>/..., data/rasters/...) are written by project tools:
    project-generated (MIT) when a tool names the staging set / file stem; the tool is the evidence."""
    parts = [x for x in p.split('/') if x and x != '..']
    if 'rasters' in parts and parts[max(0, parts.index('rasters') - 1)] == 'data':
        # scene rasters (imagery / masks prepared from the scene's own sources): covered by the scene data sources of the clip
        return dict(license='scene data (see scene_sources of the clip)', source='data/rasters', author=None, title=Path(p).name, attribution=None,
                    where='prepared scene raster', catalog='scene_sources', kind='scene_raster')
    keys = []
    if 'AssetStaging' in parts:
        k = parts.index('AssetStaging'); keys = ['/'.join(parts[k + 1:k + 3]), parts[k + 1] if len(parts) > k + 1 else '']
    stem = re.sub(r'_[0-9a-f]{12,}$', '_', Path(p).stem)
    keys += [stem] if len(stem) >= 6 else []
    for key in [k for k in keys if k]:
        for rel, text in tool_texts().items():
            if key in text:
                return dict(license='MIT (project-generated original asset)', source=rel, author='TruthTracks contributors', title=key, attribution=None,
                            where=f'{rel} writes {key}', catalog=rel, kind='generated_file')
    return None


@functools.lru_cache(maxsize=1)
def tool_texts():
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding='utf-8', errors='replace') for p in sorted((ROOT / 'tools').glob('*.py'))}


def authoring_tool(pkg):
    """Project tool that authors this package (names its folder and its asset stem), if any."""
    folder, name = pkg.rsplit('/', 1)
    stem = re.sub(r'^(SM|M|MI|T|SK|BP)_', '', name)
    for rel, text in tool_texts().items():
        if pkg in text or (folder in text and re.search(r'(^|[^A-Za-z0-9])' + re.escape(stem) + r'([^A-Za-z0-9]|$)', text)):
            doc = text.split('"""')[1][:200] if text.count('"""') >= 2 else ''
            return rel, doc.strip().split('\n')[0]
    return None


@functools.lru_cache(maxsize=20000)
def trace(pkg, depth=0):
    """dict(licences, sources, unresolved, evidence) for one /Game package."""
    f = CONTENT / (pkg[len('/Game/'):] + '.uasset')
    if not f.is_file():
        f = f.with_suffix('.umap')
        if not f.is_file():
            return dict(missing=True)
    b = f.read_bytes()
    srcs = sorted({m.decode('utf-8', 'replace') for m in REL.findall(b)})
    deps = sorted({m.decode() for m in GAME.findall(b)} - {pkg})
    out = dict(licences={}, sources=[], unresolved=[], evidence=None)
    for s in srcs:
        r = resolve_file(s)
        if r is None:
            out['unresolved'].append(f'{pkg} <- {s}')
        else:
            out['licences'].setdefault(r['license'], set()).add(r.get('catalog') or r.get('where'))
            out['sources'].append(dict(file=s.split('data/assets/')[-1], license=r['license'], catalog=r.get('catalog'), source=r.get('source'), author=r.get('author')))
    if depth < 4:
        idx = index()
        for d in deps:
            if (CONTENT / (d[len('/Game/'):] + '.uasset')).is_file() is False:
                continue
            r = A1.resolve(d, idx)
            if r is not None and r.get('kind') in ('catalog', 'catalog_token', 'engine'):
                out['licences'].setdefault(r['license'], set()).add(r.get('where') or r.get('title')); continue
            t = trace(d, depth + 1)
            if t.get('missing'):
                continue
            for k, v in t['licences'].items():
                out['licences'].setdefault(k, set()).update(v)
            out['sources'] += t['sources'][:20]; out['unresolved'] += t['unresolved']
    if not srcs:
        tool = authoring_tool(pkg)
        if tool:
            out['licences'].setdefault('MIT (project-generated original asset)', set()).add(tool[0]); out['evidence'] = dict(tool=tool[0], doc=tool[1])
        elif deps and not out['unresolved'] and out['licences']:
            out['evidence'] = dict(editor_built='no import source; built in the editor from the referenced (resolved) packages')
        elif not deps and pkg.startswith(A1.PROJECT_PREFIXES):
            out['licences'].setdefault('MIT (project-authored material graph)', set()).add(pkg); out['evidence'] = dict(project_graph='pure material graph (no textures, no imports) in a project folder')
        elif depth == 0:
            out['unresolved'].append(f'{pkg} (no import source, no authoring tool found)')
    return out


_INDEX = {}


def index(cache=None):
    if 'i' not in _INDEX:
        _INDEX['i'] = A1.build_index(cache)
    return _INDEX['i']


def resolve(path, idx=None):
    if idx is not None:
        _INDEX['i'] = idx
    r = A1.resolve(path, index())
    if r is not None and r.get('kind') != 'project':
        return r
    p = path.split(':')[0].split('.')[0]
    t = trace(p)
    if t.get('missing'):
        return dict(kind='truncated_reference', license='n/a', title=p)
    if t['unresolved'] or not t['licences']:
        return None if not (r and not t['unresolved']) else dict(r, kind='project', sources=[])
    lic = ' + '.join(sorted(t['licences']))
    return dict(license=lic, kind='traced', title=p, source=None, author=None, attribution=None,
                licence_records=sorted({x for v in t['licences'].values() for x in v if x})[:12], sources=t['sources'][:12], evidence=t['evidence'])


def clip_assets(run, idx):
    comps = json.loads((Path(run) / 'labels/components.json').read_text(encoding='utf-8'))['components']
    used = set()
    for c in comps:
        if c.get('mesh'):
            used.add(c['mesh'])
        for m in (c.get('materials') or '').split('|'):
            if m and not m.startswith('/Game/Maps/'):
                used.add(m)
    resolved, unresolved, truncated = {}, [], []
    for u in sorted(used):
        r = resolve(u, idx)
        if r is None:
            unresolved.append(u.split('.')[0])
        elif r.get('kind') == 'truncated_reference':
            truncated.append(u.split('.')[0])
        else:
            resolved[u.split('.')[0]] = r
    if truncated:
        resolved['_truncated_material_references'] = dict(license='n/a', kind='truncated_reference', title=f'{len(truncated)} truncated references (components.json material list cut at 600 characters)')
    return resolved, sorted(set(unresolved))


build_index = A1.build_index
scene_sources = A1.scene_sources


def aggregate(per_clip):
    return A1.aggregate([dict(c, assets={k: v for k, v in (c.get('assets') or {}).items() if v.get('kind') != 'truncated_reference'}) for c in per_clip])


def markdown(agg, title='TruthTracks dataset'):
    return A1.markdown(agg, title).replace('Generated by tools/dataset_attribution_v1.py', 'Generated by tools/dataset_attribution_v2.py (textures and import sources traced)')


if __name__ == '__main__':
    import sys
    idx = index(ROOT / 'Saved/Diagnostics/asset_licence_index_v2.json')
    res, un = clip_assets(sys.argv[1], idx)
    from collections import Counter
    print(Counter(v['kind'] for v in res.values())); print(len(un), 'unresolved'); print('\n'.join(un[:60]))
