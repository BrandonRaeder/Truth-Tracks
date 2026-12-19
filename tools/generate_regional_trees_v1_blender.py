"""Procedurally generate regional trees v1: Mediterranean cypress, stone (umbrella) pine, eucalyptus.

Run headless (no UI, CPU Cycles only):
  "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec
      --python-exit-code 1 -P tools/generate_regional_trees_v1_blender.py -- [--only cypress] [--no-impostor]
      [--no-render] [--samples 48]
Normally driven by tools/run_regional_trees_v1.py.

Reuses the v1 parametric branching model (tools/generate_procedural_vegetation_v1_blender.py, imported as a module;
its main() is not run and nothing of v1 is written): gen_tree / mesh_tree / leaf cards / LODs / 3-plane impostor /
FBX export / contact-sheet rendering. Only the species configs, the seeds and the output paths are new:
  outputs  data/assets/vegetation_regional_v1/<species>/<asset>_LOD0..3.fbx, textures/impostors/,
           _build/assets_regional_v1.json, reports/screenshots/progress/regional_trees_v1_panels/*.png
Conventions as v1: metres, +Z up, pivot at the base, FBX -Y forward / Z up, slot 0 bark, slot 1 leaf card,
vertex colour Col = (crown AO proxy, normalised height, per-element random, hierarchy level).
"""
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import generate_procedural_vegetation_v1_blender as g  # noqa: E402  (module import: v1 main() is not executed)

OUT = ROOT / 'data/assets/vegetation_regional_v1'
TEX = OUT / 'textures'
GENERATOR = 'tools/generate_regional_trees_v1_blender.py'
g.OUT, g.TEX, g.IMP = OUT, TEX, TEX / 'impostors'
g.PANELS = ROOT / 'reports/screenshots/progress/regional_trees_v1_panels'

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ONLY = set((argv[argv.index('--only') + 1] if '--only' in argv else '').split(',')) - {''}
DO_IMPOSTOR = '--no-impostor' not in argv
DO_RENDER = '--no-render' not in argv

# extra crown envelopes (v1 env_fn kinds stay available)
_ENV = {
    # Cupressus sempervirens 'Stricta': widest in the lower third, tapering to a pointed top, slightly pinched at the base
    'columnar': lambda u: (.80 + .20 * math.sin(math.pi * min(1., u * 2.2))) * (1 - .72 * u ** 1.6),
}
_env_v1 = g.env_fn
g.env_fn = lambda kind: _ENV[kind] if kind in _ENV else _env_v1(kind)

g.BARK_TILE.update({'cypress': (2.27, 2.27), 'stone_pine': (2.0, 2.0), 'eucalyptus': (1.82, 1.82)})

TREES = {
    'cypress': dict(height=(16, 20), trunk=dict(len=.97, r=.011, lean=2), min_r=.004,
                    lobe=lambda t, a, z: 1 + .3 * math.exp(-z / .4) + .06 * math.sin(5 * a + 7 * t),
                    levels=[dict(segs=24, gnarl=.015, trop=.02, radial=10, tip=.1, taper_exp=.9),
                            dict(count=(60, 72), start=.03, angle=20, angle_jit=7, len=.11, rad=.4, segs=4, gnarl=.06, trop=.14,
                                 radial=4, env='columnar', tip=.3, phyllo=137.5),
                            dict(count=(3, 5), start=.2, angle=28, len=.55, rad=.5, segs=2, gnarl=.1, trop=.12, radial=3, env='uniform', tip=.4)],
                    leaf=dict(levels=[1, 2], density=22, card=.45, t0=.08, along=.85, up=.35, droop=.04, parent_factor=.7)),
    'stone_pine': dict(height=(14, 17), trunk=dict(len=.68, r=.03, lean=9), min_r=.005, ceiling=.88,
                       lobe=lambda t, a, z: 1 + .3 * math.exp(-z / .5) + .05 * math.sin(4 * a + 9 * t),
                       levels=[dict(segs=12, gnarl=.05, trop=.0, radial=12, tip=.45, taper_exp=.8),
                               dict(count=(5, 7), start=.72, angle=40, angle_jit=10, len=.62, rad=.6, segs=10, gnarl=.08, trop=.03,
                                    trop_tip=-.04, radial=8, env='uniform', tip=.2),
                               dict(count=(7, 10), start=.25, angle=52, len=.55, rad=.5, segs=6, gnarl=.10, trop=.02, flatten=.3,
                                    radial=4, env='flat', tip=.3),
                               dict(count=(5, 7), start=.2, angle=50, len=.5, rad=.5, segs=3, gnarl=.12, trop=.05, flatten=.5,
                                    radial=3, env='uniform', tip=.4)],
                       leaf=dict(levels=[2, 3], density=20, card=.80, t0=.25, mode='horizontal', droop=.03, parent_factor=.4)),
    'eucalyptus': dict(height=(20, 24), trunk=dict(len=.5, r=.02, n=[1, 2], tilt=12, tilt_jit=5, spread=.1, lean=6), min_r=.004,
                       lobe=lambda t, a, z: 1 + .25 * math.exp(-z / .5) + .05 * math.sin(3 * a + 5 * t),
                       levels=[dict(segs=14, gnarl=.06, trop=.02, radial=12, tip=.35, taper_exp=.8),
                               dict(count=(4, 6), start=.45, angle=28, angle_jit=12, len=.75, rad=.62, segs=10, gnarl=.10, trop=.06,
                                    radial=8, env='spread', tip=.2),
                               dict(count=(6, 8), start=.25, angle=42, len=.45, rad=.5, segs=6, gnarl=.15, trop=.03, radial=4, env='taper', tip=.3),
                               dict(count=(6, 9), start=.25, angle=40, len=.45, rad=.5, segs=4, gnarl=.12, trop=-.18, trop_tip=-.15,
                                    radial=3, env='uniform', tip=.4)],
                       leaf=dict(levels=[2, 3], density=13, card=.60, t0=.25, along=.3, up=-.7, droop=.3, parent_factor=.35)),
}
# per-variant overrides (height range etc.) so the four variants span the species' size range
VARIANTS = {
    'cypress': {'a': dict(height=(18, 21)), 'b': dict(height=(14, 16)), 'c': dict(height=(10, 12)), 'd': dict(height=(21, 24))},
    'stone_pine': {'a': dict(height=(15, 17)), 'b': dict(height=(12, 14)), 'c': dict(height=(17, 19)), 'd': dict(height=(9, 11))},
    'eucalyptus': {'a': dict(height=(22, 25)), 'b': dict(height=(16, 19)), 'c': dict(height=(12, 14)), 'd': dict(height=(26, 30))},
}
SPECIES = {
    'cypress': dict(latin="Cupressus sempervirens 'Stricta' (Mediterranean / Italian cypress)", kind='conifer',
                    biomes=['mediterranean'], land_use=['roadside', 'cemetery', 'villa_garden', 'field_boundary', 'windbreak']),
    'stone_pine': dict(latin='Pinus pinea (stone / umbrella pine)', kind='conifer',
                       biomes=['mediterranean'], land_use=['coastal_dune', 'park', 'avenue', 'pine_forest']),
    'eucalyptus': dict(latin='Eucalyptus spp. (generic; river red gum E. camaldulensis / blue gum E. globulus habit)', kind='broadleaf',
                       biomes=['mediterranean', 'tropical_savanna', 'arid_desert', 'temperate'], land_use=['woodland', 'plantation', 'riparian', 'roadside']),
}
ASSETS = [(sp, v, i) for sp in TREES for i, v in enumerate('abcd')]
SPECIES_INDEX = {s: k for k, s in enumerate(TREES)}


def seed_for(sp, i):
    return 20261018 + 7000 + 1000 * SPECIES_INDEX[sp] + 17 * i  # disjoint from the v1 seed range


def build(sp, variant, i):
    cfg = dict(TREES[sp]); cfg.update(VARIANTS[sp][variant])
    seed = seed_for(sp, i)
    plan = g.gen_tree(cfg, seed)
    mats = [g.material(f'{sp}_Bark', f'T_{sp}_Bark_BaseColor.jpg', f'T_{sp}_Bark_Normal_GL.jpg', f'T_{sp}_Bark_Roughness.jpg'),
            g.material(f'{sp}_Leaf', f'T_{sp}_LeafCard_BaseColor.png', f'T_{sp}_LeafCard_Normal_GL.png', alpha=True, roughness=.55)]
    lods, meta = {}, {'seed': seed, 'branches': len(plan['branches'])}
    for lod in (0, 1, 2):
        mb, ncards = g.mesh_tree(plan, cfg, sp, lod)
        lods[lod] = mb; meta[f'cards_lod{lod}'] = ncards
    meta['generator_params'] = {k: v for k, v in cfg.items() if k != 'lobe'}
    return lods, mats, meta


def rel(p):
    return Path(p).relative_to(ROOT).as_posix()


def main():
    t_start = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    g.COLL = bpy.data.collections.new('Vegetation'); bpy.context.scene.collection.children.link(g.COLL)
    tex_by_name = {t['name']: t for t in json.loads((TEX / 'textures_regional_v1.json').read_text(encoding='utf-8'))['textures']}
    prov = json.loads((OUT / '_sources/provenance_regional_v1.json').read_text(encoding='utf-8'))
    src_by_id = {f"{a['source']}:{a['id']}": a for a in prov['assets']}
    tmp = g.PANELS / '_tmp'; tmp.mkdir(parents=True, exist_ok=True)
    records, objects = [], {}
    for sp, variant, i in ASSETS:
        if ONLY and sp not in ONLY:
            continue
        t0 = time.time()
        asset_id = f'{sp}_{variant}'
        lods, mats, meta = build(sp, variant, i)
        S = SPECIES[sp]
        rec = {'asset_id': asset_id, 'species': sp, 'variant': variant, 'subtype': None, 'latin': S['latin'], 'kind': S['kind'],
               'biomes': S['biomes'], 'land_use': S['land_use'], 'placement': None, 'generator': GENERATOR, 'seed': meta['seed'],
               'lods': [], 'material_slots': [m.name for m in mats], 'license': 'CC0-1.0', 'attribution': None}
        objs = {lod: g.to_object(mb, f'SM_{asset_id}_LOD{lod}', mats) for lod, mb in lods.items()}
        v = g.verts_world(objs[0])
        rec['height_m'] = round(float(v[:, 2].max()), 3)
        rec['crown_diameter_m'] = round(float(max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))), 3)
        rec['bounds_m'] = [v.min(0).round(3).tolist(), v.max(0).round(3).tolist()]
        if DO_IMPOSTOR:
            mb3, m3, imp = g.render_impostor(objs[0], asset_id, tmp)
            objs[3] = g.to_object(mb3, f'SM_{asset_id}_LOD3', [m3])
            rec['impostor'] = imp
            p = g.IMP / imp['atlas']
            rec['impostor']['texture'] = {'path': rel(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
        for lod, ob in sorted(objs.items()):
            f = g.export_fbx(ob, OUT / sp / f'{asset_id}_LOD{lod}.fbx')
            rec['lods'].append({'lod': lod, 'tris': g.tri_count(ob), 'vertices': len(ob.data.vertices),
                                'kind': 'impostor_billboard_3x' if lod == 3 else 'mesh', 'file': f})
            ob.hide_render = True
        rec['tris_per_lod'] = {f"LOD{l['lod']}": l['tris'] for l in rec['lods']}
        for k in ('cards_lod0', 'cards_lod1', 'cards_lod2', 'branches'):
            rec[k] = meta[k]
        rec['generator_params'] = json.loads(json.dumps(meta['generator_params'], default=str))
        tex = []
        for ts in (f'T_{sp}_Bark', f'T_{sp}_LeafCard'):
            t = tex_by_name[ts]
            srcs = []
            for s in t['derived_from']:
                a = src_by_id.get(s.split(' ')[0])
                if a:
                    srcs.append({'source': a['source'], 'id': a['id'], 'page': a.get('page'), 'license': a['license'],
                                 'files': [{'source_url': f['source_url'], 'sha256': f['sha256']} for f in a['files']]})
            tex.append({'texture_set': ts, 'files': t['files'], 'license': t['license'], 'generator': t['generator'], 'sources': srcs})
        rec['textures'] = tex
        # explicit per-slot textures for the UE import (tools/import_regional_trees_v1.py)
        tdir = rel(TEX)
        rec['slot_textures'] = {
            f'M_{sp}_Bark': dict(color=f'{tdir}/T_{sp}_Bark_BaseColor.jpg', normal_dx=f'{tdir}/T_{sp}_Bark_Normal_DX.jpg', masked=False, roughness_factor=.85),
            f'M_{sp}_Leaf': dict(color=f'{tdir}/T_{sp}_LeafCard_BaseColor.png', normal_dx=f'{tdir}/T_{sp}_LeafCard_Normal_DX.png', masked=True, roughness_factor=.6),
        }
        rec['build_seconds'] = round(time.time() - t0, 1)
        records.append(rec); objects[asset_id] = objs
        print('TT_REG', asset_id, rec['tris_per_lod'], rec['height_m'], rec['crown_diameter_m'], rec['build_seconds'], 's', flush=True)
    (OUT / '_build').mkdir(parents=True, exist_ok=True)
    build_file = OUT / '_build/assets_regional_v1.json'
    all_records = records
    if ONLY and build_file.exists():
        old = json.loads(build_file.read_text(encoding='utf-8'))['assets']
        new = {r['asset_id']: r for r in records}
        all_records = [new.pop(r['asset_id'], r) for r in old] + list(new.values())
    build_file.write_text(json.dumps({'generated_utc': datetime.now(timezone.utc).isoformat(), 'blender': bpy.app.version_string,
                                      'partial_rebuild': sorted(ONLY) or None, 'assets': all_records,
                                      'seconds': round(time.time() - t_start, 1)}, indent=2), encoding='utf-8')
    if DO_RENDER:
        render_panels(records, objects)
    print('TT_REG_DONE', len(records), round(time.time() - t_start, 1))


def render_panels(records, objects):
    g.PANELS.mkdir(parents=True, exist_ok=True)
    g.render_translucency(True)
    layout = []
    for sp in TREES:
        ids = [r['asset_id'] for r in records if r['species'] == sp]
        if not ids:
            continue
        p = g.PANELS / f'{sp}.png'
        g.render_row([objects[a][0] for a in ids], p)
        layout.append({'species': sp, 'panel': rel(p), 'assets': ids})
        print('TT_REG_PANEL', sp, flush=True)
        aid = ids[0]
        p = g.PANELS / f'lods_{aid}.png'
        g.render_row([objects[aid][l] for l in sorted(objects[aid])], p, res=(1600, 800))
        layout.append({'lod_row': aid, 'panel': rel(p)})
    pf = OUT / '_build/panels_regional_v1.json'
    if ONLY and pf.exists():
        old = json.loads(pf.read_text(encoding='utf-8'))
        keyf = lambda e: e.get('species') or 'lods:' + e.get('lod_row', '')
        new = {keyf(e): e for e in layout}
        layout = [new.pop(keyf(e), e) for e in old] + list(new.values())
    pf.write_text(json.dumps(layout, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
