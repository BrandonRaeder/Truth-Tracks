"""MIT. Facades v1 scene step (V3 step 7d, after 7b placement / 7c open structures; also run on derived lanes / infra
scenes): writes ONLY the top-level scene key facades_v1 = {schema_version, region, meshes, buildings: {record id: spec},
stats} from tools/facades_v1.py. Building records are read, never modified; the key is written only if the scene's
'buildings' are unchanged since they were read (other tools may edit the same file), atomically (temp + os.replace).

    .venv/Scripts/python.exe tools/prepare_facades_v1.py data/scenes/<scene>.json [...] [--report reports/facades/prepare_v1.json]

Native: Source/TruthTracks/TruthFacadesV1.cpp (TT_FACADES_V1=0 / -TTNoFacadesV1 disables). docs/FACADES_V1.md.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import facades_v1 as fv  # noqa: E402

SCENE_ITEM_CAP = 600000


def buildings_hash(scene):
    return hashlib.sha256(json.dumps(scene.get('buildings'), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def region_of(scene):
    r = scene.get('regional_buildings_v1') or {}
    if r.get('region'):
        return r['region'], r.get('country')
    import building_library_v2 as lib2
    reg, cc, _ = lib2.region_for_scene(scene)
    return reg, cc


def pois(scene):
    """[(x, y, category)] of the OSM shop / amenity / craft / healthcare nodes in the scene's street-furniture extract."""
    import shop_signs_v1 as ss
    from prepare_scene import local_point
    f = ((scene.get('street_furniture_v1') or {}).get('osm') or {}).get('file')
    if not f or not (ROOT / f).exists():
        return []
    lat0, lon0 = scene['origin']['latitude'], scene['origin']['longitude']; out = []
    for n in json.loads((ROOT / f).read_text(encoding='utf-8')).get('nodes') or []:
        tags = n.get('tags') or {}
        for k in ('shop', 'amenity', 'craft', 'healthcare'):
            v = str(tags.get(k, '')).lower().split(';')[0].strip()
            if v in ss.TAGS:
                x, y = local_point(n['lat'], n['lon'], lat0, lon0)[:2]
                out.append((float(x), float(y), ss.TAGS[v])); break
    return out


def sign_key(bid, xy):
    """Key of one sign item (TruthFacadesV1.cpp SignCell builds the same string)."""
    return f'{bid}@{math.floor(float(xy[0]) * 10 + .5)},{math.floor(float(xy[1]) * 10 + .5)}'


def assign_signs(scene, recs, block):
    """Per-shopfront words: a building's own shop / amenity tag; else the nearest unused POI within 15 m (no reuse while
    nearby POIs remain); else a hash draw weighted by the area's POI category mix that avoids the categories of signs
    within 10 m. Blade signs take the word of the nearest fascia of their building."""
    import shop_signs_v1 as ss
    items = [it for it in ((scene.get('street_furniture_v1') or {}).get('items') or []) if it.get('kind') in ('fascia', 'blade_sign') and it.get('bld')]
    P = pois(scene); used = [False] * len(P)
    mix = collections.Counter({c: w * .5 for c, w in ss.FALLBACK.items()})
    for _, _, c in P:
        mix[c] += 1
    signs = {}; src = collections.Counter(); placed = []   # (x, y, category)
    fas = sorted((it for it in items if it['kind'] == 'fascia'), key=lambda it: (it['bld'], it['xy'][0], it['xy'][1]))
    for it in fas:
        x, y = it['xy']; tags = (recs.get(it['bld']) or {}).get('tags') or {}
        cat = None
        if any(k in tags for k in ('shop', 'amenity', 'craft', 'healthcare')):
            c0, how = ss.category(tags, it['bld'])
            if how != 'hash':
                cat = c0; src['tag'] += 1
        if cat is None and P:
            best = min((math.hypot(px - x, py - y), k) for k, (px, py, _) in enumerate(P) if not used[k])[1] if not all(used) else None
            if best is not None and math.hypot(P[best][0] - x, P[best][1] - y) <= 15:
                used[best] = True; cat = P[best][2]; src['poi'] += 1
        if cat is None:
            near = {c for px, py, c in placed if math.hypot(px - x, py - y) < 10}
            key = sign_key(it['bld'], it['xy'])
            for k in range(12):
                tot = sum(mix.values()); r = fv.unit(key, f'sign{k}') * tot
                for c, w in mix.items():
                    r -= w
                    if r < 0:
                        cat = c; break
                if cat not in near:
                    break
            src['area_mix'] += 1
        placed.append((x, y, cat)); signs[sign_key(it['bld'], it['xy'])] = ss.cell(block, cat)
    for it in items:
        if it['kind'] != 'blade_sign':
            continue
        same = [(math.hypot(f['xy'][0] - it['xy'][0], f['xy'][1] - it['xy'][1]), f) for f in fas if f['bld'] == it['bld']]
        if same:
            signs[sign_key(it['bld'], it['xy'])] = signs[sign_key(it['bld'], min(same, key=lambda d: d[0])[1]['xy'])]; src['blade'] += 1
    return signs, src


def build(scene):
    region, cc = region_of(scene)
    mod = ROOT / 'data/assets/facades_v1/wall_modules_v1.json'   # facades v2: measured masonry module sizes
    modules = json.loads(mod.read_text(encoding='utf-8'))['assets'] if mod.exists() else {}
    ctx = dict(region=region, cc=cc, lat=float(scene['origin']['latitude']), modules=modules,
               koppen=(scene.get('regional_buildings_v1') or {}).get('koppen'))
    out = {}; stats = collections.Counter(); eras = collections.Counter(); frames = collections.Counter(); n_items = 0
    for b in scene.get('buildings') or []:
        recs = [b] + list(((b.get('massing_v1') or {}).get('parts') or []))
        for rec in recs:
            if not rec.get('id') or not rec.get('facade_detail'):
                continue
            spec, st = fv.building_spec(rec, ctx)
            if spec is None:
                continue
            out[rec['id']] = spec; n_items += len(spec['i'])
            eras[st.pop('era')] += 1; frames[st.pop('frame')] += 1; st.pop('group', None)
            stats.update(st)
    dropped = 0
    if n_items > SCENE_ITEM_CAP:   # drop the smallest pieces first (AC units, grilles) deterministically
        order = sorted(((fv.unit(bid, f'drop{k}'), bid, k) for bid, s in out.items() for k, it in enumerate(s['i'])
                        if it[0] in (fv.MI['ac_split'], fv.MI['ac_window'], fv.MI['rail'])))
        kill = collections.defaultdict(set)
        for _, bid, k in order[:n_items - SCENE_ITEM_CAP]:
            kill[bid].add(k)
        for bid, ks in kill.items():
            out[bid]['i'] = [it for k, it in enumerate(out[bid]['i']) if k not in ks]; dropped += len(ks)
    # facades v2 shop signs: street-furniture fascia / blade signs show a business word for the building's OSM shop /
    # amenity tag (hash fallback) in the country's script (tools/shop_signs_v1.py; native TruthStreetFurniture.cpp)
    import shop_signs_v1 as ss
    block = ss.script_for(cc); signs = {}; sign_src = collections.Counter()
    recs = {b.get('id'): b for b in scene.get('buildings') or []}
    signs, sign_src = assign_signs(scene, recs, block)
    return dict(schema_version=1, generator='tools/prepare_facades_v1.py', region=region, country=cc, meshes=fv.MESHES,
                frame_kinds=fv.FRAME_KINDS, buildings=out, signs=signs, sign_script=block,
                stats=dict(records=len(out), items=n_items - dropped, items_dropped_for_cap=dropped, eras=dict(eras), frames=dict(frames),
                           signs=len(signs), sign_sources=dict(sign_src),
                           pieces=dict(stats)),
                source='Procedural inference from OSM tags (start_date, building, levels, shop), region, typology and wall material; '
                       'plausible regional conventions, not surveyed facades')


def write_key(path, key, before_hash):
    for attempt in range(3):
        current = json.loads(path.read_text(encoding='utf-8'))
        if buildings_hash(current) != before_hash:
            raise RuntimeError(f'{path.name}: buildings changed since they were read; re-run')
        current['facades_v1'] = key
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(current, separators=(',', ':')), encoding='utf-8')
        os.replace(tmp, path)
        return


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('scenes', nargs='+', type=Path); ap.add_argument('--report', type=Path)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(); rows = []
    for p in a.scenes:
        t = time.time()
        scene = json.loads(p.read_text(encoding='utf-8'))
        if not scene.get('buildings'):
            rows.append(dict(scene=p.as_posix(), skipped='no buildings')); continue
        h = buildings_hash(scene)
        key = build(scene)
        if not a.dry_run:
            write_key(p, key, h)
        row = dict(scene=p.as_posix(), seconds=round(time.time() - t, 1), region=key['region'], **key['stats'])
        rows.append(row); print(json.dumps(row), flush=True)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(rows, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
