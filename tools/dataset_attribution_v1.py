"""MIT. Dataset attribution v1: licence / attribution records for every clip of a dataset.

Two sources of obligations are aggregated:
  * scene data: every record of the prepared scene file that carries a licence (OSM, elevation, imagery, land cover,
    canopy height, climate, crop maps, ...): provider, licence, URL, attribution text, where it is used (key path);
  * rendered assets: the meshes and materials of every component in the clip's label inventory
    (labels/components.json), resolved against the licence records of the project's asset catalogs (data/assets/**.json:
    any record with a licence field covers the /Game paths and asset ids inside it; the smallest enclosing record wins).
    Engine content (/Engine/...) is reported as Unreal Engine content (Epic EULA, not open). Project-authored material
    graphs (/Game/Materials, /Game/Labels, ...) are listed as project-authored; their texture inputs are not traced by this
    version. Anything that cannot be resolved is listed as unresolved (needs review before publishing), never guessed.
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LICENCE_KEYS = ('license', 'licence', 'license_id', 'license_spdx', 'spdx', 'license_label')
GAME = re.compile(r'/Game/[A-Za-z0-9_/.\-]+')
PROJECT_PREFIXES = ('/Game/Materials/', '/Game/Labels/', '/Game/Maps/', '/Game/Buildings/RoofSurfaceV1/', '/Game/Traffic2/Signals/',
                    '/Game/Weather', '/Game/Atmosphere', '/Game/Water')
OPEN_LICENCES = re.compile(r'cc0|public.?domain|pd\b|us government|mit\b', re.I)


def _lic_value(v):
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        for k in ('spdx', 'id', 'name', 'label', 'license'):
            if isinstance(v.get(k), str):
                return v[k]
    return None


def _record(d, path):
    lic = next((_lic_value(d[k]) for k in LICENCE_KEYS if k in d and _lic_value(d[k])), None)
    if not lic:
        return None
    url = next((d[k] for k in ('license_url', 'licence_url') if isinstance(d.get(k), str)), None)
    src = next((d[k] for k in ('source_url', 'url', 'source', 'attribution_url', 'repository', 'provider') if isinstance(d.get(k), str)), None)
    author = d.get('author') or d.get('creator') or d.get('artist') or d.get('authors')
    if isinstance(author, dict):
        author = ', '.join(author)
    title = next((d[k] for k in ('title', 'name', 'asset', 'asset_id', 'id', 'provider') if isinstance(d.get(k), str)), None)
    return dict(license=lic, license_url=url, source=src, author=author if isinstance(author, (str, type(None))) else str(author)[:200],
                title=title, attribution=d.get('attribution') if isinstance(d.get('attribution'), str) else None, where=path)


# ------------------------------------------------------------------------------------------------------- scene sources
def scene_sources(scene):
    out = {}

    def walk(o, p, depth):
        if depth > 7:
            return
        if isinstance(o, dict):
            r = _record(o, p)
            if r:
                r['title'] = r['title'] or (r['source'] if r['source'] and not r['source'].startswith('http') else None) or p.rstrip('/').split('/')[-1]
                key =(r['source'] or r['title'] or '')[:120] + '|' + r['license']
                key = re.sub(r'https?://[^ ]*/(v\d+/)?\d{4}/.*', '', key)   # collapse per-tile URLs of one product
                e = out.setdefault(key, dict(r, used_in=[]))
                if p not in e['used_in'] and len(e['used_in']) < 8:
                    e['used_in'].append(p)
            for k, v in o.items():
                if k in ('vertices', 'triangles', 'heights_m', 'instances', 'footprint', 'points', 'buildings', 'roads'):
                    if k in ('buildings', 'roads') and isinstance(v, list) and v and isinstance(v[0], dict):
                        walk(v[0], f'{p}/{k}[0]', depth + 1)
                    continue
                walk(v, f'{p}/{k}', depth + 1)
        elif isinstance(o, list):
            for i, v in enumerate(o[:6]):
                walk(v, f'{p}[{i}]', depth + 1)
    walk(scene, '', 0)
    return sorted(out.values(), key=lambda r: (r['license'], r['title'] or ''))


# ------------------------------------------------------------------------------------------------------- asset index
def build_index(cache=None):
    files = sorted(p for p in (ROOT / 'data/assets').rglob('*.json') if p.stat().st_size < 64 * 2 ** 20)
    sig = hashlib.sha256(''.join(f'{p}|{p.stat().st_size}|{p.stat().st_mtime_ns}' for p in files).encode()).hexdigest()[:16]
    if cache and Path(cache).exists():
        d = json.loads(Path(cache).read_text(encoding='utf-8'))
        if d.get('signature') == sig:
            return d
    paths, tokens = {}, {}

    def walk(o, parent_paths, file, p, depth):
        if depth > 12:
            return
        if isinstance(o, dict):
            r = _record(o, f'{file}:{p}')
            if r:
                sub = set(GAME.findall(json.dumps(o))) or parent_paths
                size = len(sub)
                for g in sub:
                    g = g.split('.')[0]
                    if g not in paths or paths[g][0] > size:
                        paths[g] = (size, r)
                for k in ('asset', 'asset_id', 'id', 'slug', 'model_id'):
                    v = o.get(k)
                    if isinstance(v, str) and len(v) >= 5 and not v.isdigit():
                        tokens.setdefault(v.lower(), r)
            for k, v in o.items():
                if isinstance(v, (dict, list)):
                    walk(v, parent_paths, file, f'{p}/{k}', depth + 1)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, parent_paths, file, f'{p}[{i}]', depth + 1)
    for f in files:
        try:
            d = json.loads(f.read_text(encoding='utf-8-sig'))
        except (ValueError, OSError, UnicodeDecodeError):
            continue
        rel = f.relative_to(ROOT).as_posix()
        # records nested in a model entry cover that entry's paths (e.g. vehicle 'credits' inside the catalog row)
        if isinstance(d, dict):
            for key, coll in d.items():
                if isinstance(coll, dict):
                    for name, row in coll.items():
                        if isinstance(row, dict):
                            rec = next((_record(v, f'{rel}:/{key}/{name}/{k}') for k, v in row.items() if isinstance(v, dict) and _record(v, '')), None)
                            if rec:
                                for g in set(GAME.findall(json.dumps(row))):
                                    g = g.split('.')[0]
                                    if g not in paths or paths[g][0] > 1:
                                        paths[g] = (1, rec)
                                tokens.setdefault(name.lower(), rec)
        walk(d, set(), rel, '', 0)
    index = dict(signature=sig, files=len(files), paths={k: v[1] for k, v in paths.items()}, tokens=tokens)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True); Path(cache).write_text(json.dumps(index) + '\n', encoding='utf-8')
    return index


def resolve(path, index):
    p = path.split(':')[0].split('.')[0]
    if p.startswith('/Engine/'):
        return dict(license='Unreal Engine content (Epic Content License / EULA)', source='Epic Games', title=p, kind='engine')
    if p in index['paths']:
        return dict(index['paths'][p], kind='catalog')
    low = p.lower(); best = None
    for t, r in index['tokens'].items():
        if len(t) >= 5 and re.search(r'(^|[^a-z0-9])' + re.escape(t) + r'([^a-z0-9]|$)', low.replace('/', ' / ')):
            if best is None or len(t) > len(best[0]):
                best = (t, r)
    if best:
        return dict(best[1], kind='catalog_token', token=best[0])
    if p.startswith(PROJECT_PREFIXES) or '/Game/Maps/' in path:
        return dict(license='project-authored (MIT code/graphs; texture inputs not traced by v1)', kind='project', title=p)
    return None


def clip_assets(run, index):
    comps = json.loads((Path(run) / 'labels/components.json').read_text(encoding='utf-8'))['components']
    used = set()
    for c in comps:
        if c.get('mesh'):
            used.add(c['mesh'])
        for m in (c.get('materials') or '').split('|'):
            if m and not m.startswith('/Game/Maps/'):
                used.add(m)
    resolved, unresolved = {}, []
    for u in sorted(used):
        r = resolve(u, index)
        if r is None:
            unresolved.append(u.split('.')[0])
        else:
            resolved[u.split('.')[0]] = r
    return resolved, sorted(set(unresolved))


def aggregate(per_clip):
    """per_clip: list of dict(scene_sources=[...], assets={path: rec}, unresolved=[...]) -> dataset attribution."""
    sources, assets, unresolved = {}, {}, {}
    for c in per_clip:
        for s in c.get('scene_sources') or []:
            key = (s.get('title') or '') + '|' + s['license'] + '|' + (s.get('source') or '')[:80]
            e = sources.setdefault(key, dict({k: s.get(k) for k in ('title', 'license', 'license_url', 'source', 'attribution', 'author')}, clips=0)); e['clips'] += 1
        for path, r in (c.get('assets') or {}).items():
            key = (r.get('title') or path) + '|' + r['license']
            e = assets.setdefault(key, dict({k: r.get(k) for k in ('title', 'license', 'license_url', 'source', 'author', 'attribution', 'kind')}, paths=set(), clips=0))
            e['paths'].add(path)
        for key in {(r.get('title') or p) + '|' + r['license'] for p, r in (c.get('assets') or {}).items()}:
            assets[key]['clips'] += 1
        for u in c.get('unresolved') or []:
            unresolved[u] = unresolved.get(u, 0) + 1
    for e in assets.values():
        e['paths'] = sorted(e['paths'])[:20]
    needs = [e for e in list(sources.values()) + list(assets.values()) if not OPEN_LICENCES.search(e['license'] or '') and e.get('kind') != 'project']
    return dict(scene_sources=sorted(sources.values(), key=lambda e: -e['clips']), assets=sorted(assets.values(), key=lambda e: (e['license'], e['title'] or '')),
                unresolved_assets=dict(sorted(unresolved.items())), attribution_required=len(needs),
                licences=sorted({e['license'] for e in list(sources.values()) + list(assets.values())}))


def markdown(agg, title='TruthTracks dataset'):
    lines = [f'# {title}: data and asset attribution', '',
             'Generated by tools/dataset_attribution_v1.py from the scene files and the rendered component inventories. '
             'Unresolved assets must be reviewed before publication.', '', '## Scene data sources', '',
             '| source | licence | attribution | clips |', '|---|---|---|---|']
    for s in agg['scene_sources']:
        lines.append(f"| {(s.get('title') or s.get('source') or '')[:80]} | {s['license']} | {(s.get('attribution') or s.get('license_url') or '')[:160]} | {s['clips']} |")
    lines += ['', '## Rendered assets', '', '| asset | licence | author | source | clips |', '|---|---|---|---|---|']
    for a in agg['assets']:
        lines.append(f"| {(a.get('title') or '')[:70]} | {a['license']} | {(a.get('author') or '')[:40]} | {(a.get('source') or '')[:80]} | {a['clips']} |")
    lines += ['', f"## Unresolved assets ({len(agg['unresolved_assets'])})", '']
    lines += [f'- `{p}` ({n} clips)' for p, n in list(agg['unresolved_assets'].items())[:300]]
    return '\n'.join(lines) + '\n'
