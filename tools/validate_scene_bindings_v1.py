"""MIT. Offline check of the hash bindings between scene layers that the native loader enforces.

A layer prepared against one state of the terrain / ground masks becomes invalid natively (TRUTHTRACKS_*_INVALID, the
scene's surroundings are rejected) when a later step changes what it was bound to (terrain bank shaping, road grading,
paving flattening, a regenerated ground mask ...). This mirrors those native checks without starting Unreal:

  deadwood          TruthDeadwood.cpp: terrain_sha256 (rendered heights incl. overrides, with the 6-double header),
                    ground_sha256 = ground_materials.mask_sha256, natural_sha256 = natural_surfaces.sha256,
                    asset_catalog_sha256 = data/assets/deadwood_catalog.json
  inland_water_v3   TruthInlandWaterV3.cpp: source_terrain_sha256 = sha256 of the rendered heights (<f8, no header)
  ground_materials.{grass_appearance, grass_forms, forest_floor}: source_mask_sha256 / source_natural_mask_sha256 /
                    source_landcover_sha256 (TruthGrassAppearance.cpp, TruthGrassForms.cpp, TruthTerrain.cpp)
  shrubs            TruthShrubs.cpp: source_natural_mask_sha256
  files             every {file, sha256} / {<x>_file, <x>_sha256} pair: the file exists and its hash matches

Usage: validate_scene_bindings_v1.py [scene.json ...] [--glob '*_classes_v3*.json'] [--fix] [--report PATH]
--fix regenerates failing hash-bound dependents with their canonical generators (tools/terrain_dependents_v1.py:
deadwood via tools/prepare_deadwood.py with the layer's own budget/spacing, inland_water_v3 via its apply()) and writes
only those keys back (re-read + input check + atomic replace, tools/scene_io_v1.py). Old proof hashes are never
relabelled. File-hash mismatches of provenance receipts (source_* / raw_* / parent_* files, run reports) are listed
separately (provenance_changed): they are not loaded natively.
"""
import argparse
import fnmatch
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
_FILE_HASH = {}


def file_sha(path):
    p = ROOT / path
    try:
        st = p.stat()
    except OSError:
        return None
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _FILE_HASH:
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
        _FILE_HASH[key] = h.hexdigest()
    return _FILE_HASH[key]


def rendered_heights(scene):
    from grade_roads import render_terrain
    return render_terrain(scene)


def check_scene(scene):
    """Returns a list of failures: dict(layer, check, expected, actual)."""
    from prepare_deadwood import terrain_digest
    fails, notes = [], []
    gm = scene.get('ground_materials') or {}
    natural = gm.get('natural_surfaces')
    nat_sha = natural.get('sha256') if isinstance(natural, dict) else None
    lc_sha = ((scene.get('landcover_raster') or {}).get('source') or {}).get('sha256')
    rendered = None
    # The scene's raw OSM extract (source.raw_sha256). Layers that record it as their input (e.g.
    # relation_buildings_v5.source) hold a receipt, not a natively loaded file: legacy scenes point it into the
    # disposable HTTP cache (data/cache/http, evictable), newer ones into data/osm_sources.
    raw_osm_sha = (scene.get('source') or {}).get('raw_sha256')

    def bad(layer, check, expected, actual):
        fails.append(dict(layer=layer, check=check, expected=expected, actual=actual))

    def provenance(layer, check, expected, actual):
        notes.append(dict(layer=layer, check=check, expected=expected, actual=actual))

    def terrain():
        nonlocal rendered
        if rendered is None:
            rendered = rendered_heights(scene)
        return rendered

    dw = scene.get('deadwood')
    if isinstance(dw, dict) and 'terrain' in scene:
        t = terrain()
        if dw.get('terrain_sha256') != terrain_digest(t):
            bad('deadwood', 'terrain_sha256', dw.get('terrain_sha256'), terrain_digest(t))
        if dw.get('ground_sha256') != gm.get('mask_sha256'):
            bad('deadwood', 'ground_sha256', dw.get('ground_sha256'), gm.get('mask_sha256'))
        if (dw.get('natural_sha256') is not None) != (nat_sha is not None) or (nat_sha and dw.get('natural_sha256') != nat_sha):
            bad('deadwood', 'natural_sha256', dw.get('natural_sha256'), nat_sha)
        cat = file_sha('data/assets/deadwood_catalog.json')
        if dw.get('asset_catalog_sha256') != cat:
            bad('deadwood', 'asset_catalog_sha256', dw.get('asset_catalog_sha256'), cat)
    iw = scene.get('inland_water_v3')
    if isinstance(iw, dict) and 'terrain' in scene:
        h = hashlib.sha256(np.asarray(terrain()['heights_m'], '<f8').tobytes()).hexdigest()
        if iw.get('source_terrain_sha256') != h:
            bad('inland_water_v3', 'source_terrain_sha256', iw.get('source_terrain_sha256'), h)
    for name in ('grass_appearance', 'grass_forms', 'forest_floor'):
        layer = gm.get(name)
        if not isinstance(layer, dict):
            continue
        if 'source_mask_sha256' in layer and layer['source_mask_sha256'] != gm.get('mask_sha256'):
            bad('ground_materials.' + name, 'source_mask_sha256', layer['source_mask_sha256'], gm.get('mask_sha256'))
        if 'source_natural_mask_sha256' in layer and nat_sha and layer['source_natural_mask_sha256'] != nat_sha:
            bad('ground_materials.' + name, 'source_natural_mask_sha256', layer['source_natural_mask_sha256'], nat_sha)
        if name != 'grass_appearance' and 'source_landcover_sha256' in layer and lc_sha and layer['source_landcover_sha256'] != lc_sha:
            bad('ground_materials.' + name, 'source_landcover_sha256', layer['source_landcover_sha256'], lc_sha)
    sh = scene.get('shrubs')
    if isinstance(sh, dict) and sh.get('source_natural_mask_sha256') and nat_sha and sh['source_natural_mask_sha256'] != nat_sha:
        bad('shrubs', 'source_natural_mask_sha256', sh['source_natural_mask_sha256'], nat_sha)

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and (k == 'file' or k.endswith('_file')):
                    hk = 'sha256' if k == 'file' else k[:-5] + '_sha256'
                    if isinstance(o.get(hk), str) and len(o[hk]) == 64 and not v.startswith(('/', 'http')):
                        actual = file_sha(v)
                        if actual != o[hk]:
                            # provenance receipts of upstream inputs (raw OSM, parent scene, run reports) record what a
                            # step consumed; they are not loaded natively, so a later change there is informational.
                            # Audit receipts (e.g. street_ground_v1.audit.ramps.crowd_file) and recorded input extracts
                            # (a layer's 'osm' record / kind '*_extract', e.g. street_furniture_v1.osm) are the same kind of record.
                            # So is any receipt of the scene's raw OSM extract (raw_osm_sha above).
                            prov = k.startswith(('source', 'raw', 'parent')) or path.startswith('/source') or '/report' in path or \
                                '/audit' in path or path.endswith('/osm') or str(o.get('kind', '')).endswith('_extract') or \
                                (raw_osm_sha is not None and o[hk] == raw_osm_sha)
                            (provenance if prov else bad)(path or '/', 'file ' + k, o[hk], actual or 'missing: ' + v)
                if k in ('heights_m', 'heights_m_original', 'instances', 'points', 'vertex_overrides', 'roads', 'buildings'):
                    continue
                walk(v, path + '/' + k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                if isinstance(v, (dict, list)):
                    walk(v, f'{path}[{i}]')
    walk(scene, '')
    check_scene.provenance = notes
    return fails


def fix_scene(path, fails):
    """Regenerate failing hash-bound dependents canonically (tools/terrain_dependents_v1.py); only their keys are
    written back, after checking that the inputs they were derived from did not change meanwhile."""
    import scene_io_v1
    import terrain_dependents_v1
    layers = sorted({f['layer'] for f in fails} & {'deadwood', 'inland_water_v3'})
    out = {}
    if layers:
        scene = json.loads(Path(path).read_text(encoding='utf-8'))
        inputs = {k: scene.get(k) for k in ('terrain', 'terrain_grading', 'ground_materials', 'landcover_raster', 'vegetation')}
        out = terrain_dependents_v1.regenerate(scene, Path(path).stem, layers)
        scene_io_v1.update_scene_keys(path, {k: scene[k] for k in layers if k in scene}, expect=inputs,
                                      remove=[k for k in layers if k not in scene])
    rest = sorted({f['layer'] for f in fails} - set(layers))
    if rest:
        out['not_fixed'] = rest
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='*')
    ap.add_argument('--glob', action='append', default=[])
    ap.add_argument('--fix', action='store_true')
    ap.add_argument('--report')
    a = ap.parse_args()
    paths = [Path(s) for s in a.scenes]
    for g in a.glob:
        paths += sorted(p for p in (ROOT / 'data/scenes').glob('*.json') if fnmatch.fnmatch(p.name, g))
    seen, results = set(), []
    for p in paths:
        p = p.resolve()
        if p in seen:
            continue
        seen.add(p)
        try:
            scene = json.loads(p.read_text(encoding='utf-8'))
            fails = check_scene(scene)
            del scene
        except Exception as e:  # report and continue
            results.append(dict(scene=p.name, error=f'{type(e).__name__}: {e}'))
            print(p.name, 'ERROR', e, flush=True)
            continue
        r = dict(scene=p.name, passed=not fails, failures=fails, provenance_changed=check_scene.provenance)
        if fails and a.fix:
            r['fix'] = fix_scene(p, fails)
            scene = json.loads(p.read_text(encoding='utf-8'))
            r['failures_after_fix'] = check_scene(scene)
            r['passed_after_fix'] = not r['failures_after_fix']
            del scene
        results.append(r)
        print(p.name, 'ok' if not fails else 'FAIL ' + '; '.join(f"{f['layer']}:{f['check']}" for f in fails),
              ('-> fixed' if r.get('passed_after_fix') else '-> STILL FAILING' if 'fix' in r else ''), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(dict(tool='tools/validate_scene_bindings_v1.py', results=results), indent=1) + '\n')
    sys.exit(0 if all(r.get('passed') or r.get('passed_after_fix') for r in results) else 1)


if __name__ == '__main__':
    main()
