"""MIT. Asset sandbox v1: one standalone review map that lays out every runtime asset of the project by category.

    .venv/Scripts/python.exe tools/asset_sandbox_v1.py plan            # Saved/AssetReview/asset_sandbox_v1/plan.json
    .venv/Scripts/python.exe tools/ue_lock.py --label sandbox -- .venv/Scripts/python.exe tools/asset_sandbox_v1.py build
    .venv/Scripts/python.exe tools/ue_lock.py --label sandbox -- .venv/Scripts/python.exe tools/asset_sandbox_v1.py views

The map /Game/Maps/AssetReview/AssetSandboxV1 is a new, empty level (own sun, sky, fog) - not a duplicate of the scene map,
no simulation actor, no scene data. It is review only: no dataset export, no scene reads it, nothing else is modified.
Districts (each a labelled area on an 18 % grey plaza): road vehicles, aircraft (floating 15 m up), boats and ships (on a flat
water basin, origin = waterline), trains (rolling-stock parts on rails), animals (one fenced pen per species, VAT idle pose),
people (every outfit, VAT stand pose, plus accessories / props / bike), street furniture, industrial and port parts,
vegetation / rocks / deadwood (every static mesh under those folders), the 9 biomes (ground class tiles + their grasses and
trees), and material swatches (every ground surface and building wall / roof texture set on a plain swatch material).
Catalog-driven districts read the same catalogs the runtime reads; scan districts list every StaticMesh / texture set under
their Content folders, so new assets appear on the next build without code changes.
"""
from tt_paths import UE_EDITOR, UE_EDITOR_CMD  # release: configurable tool locations (TT_UE_ROOT, TT_BLENDER)
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'Saved/AssetReview/asset_sandbox_v1'
EDITOR_CMD = str(UE_EDITOR_CMD)
EDITOR = str(UE_EDITOR)
MAP = '/Game/Maps/AssetReview/AssetSandboxV1'
BIOMES = ['tropical_rainforest', 'tropical_savanna', 'arid_desert', 'mediterranean', 'temperate', 'boreal', 'arctic_tundra', 'alpine', 'wetland']


def j(p):
    return json.loads((ROOT / p).read_text(encoding='utf-8'))


def item(label, parts, **kw):
    return dict(label=label, parts=parts, **kw)


def part(mesh, pos=(0, 0, 0), scale=(1, 1, 1), **kw):
    return dict(mesh=mesh.split('.')[0] if mesh else None, pos=list(pos), scale=list(scale), **kw)


def road_vehicles():
    groups = {}
    for k, r in sorted(j('data/assets/vehicles/ground_catalog_v4.json')['models'].items()):
        if not r.get('runtime_ready'):
            continue
        ps = [part(r['mesh_path'])]
        for w in r.get('wheels') or []:
            ps.append(part(w['mesh_path'], w['centre_m'], (1, -1 if w.get('mirror') else 1, 1)))
        groups.setdefault(r.get('body_type') or r.get('vehicle_class') or 'other', []).append(item(r.get('title') or k, ps))
    return [dict(title=g.replace('_', ' '), items=v) for g, v in sorted(groups.items())]


def fleet(roles):
    f = j('data/assets/vehicles/fleet_catalog.json')['models']
    gear_f = ROOT / 'data/assets/vehicles/aircraft_gear_v1.json'
    gear = json.loads(gear_f.read_text())['models'] if gear_f.exists() else {}
    groups = {}
    for k, r in sorted(f.items(), key=lambda kv: -(kv[1].get('length_m') or 0)):
        if r.get('fleet_role') not in roles or not r.get('geometry_ready'):
            continue
        ps = []
        for role, p in (r.get('parts') or {}).items():
            if not p.get('path'):
                continue
            x, y, z = p.get('position_flu_m') or (0, 0, 0)
            ps.append(part(p['path'], (x, -y, z)))
        for gp in (gear.get(k) or {}).get('primitives', []):
            c = gp['centre']
            ps.append(dict(cyl=gp['kind'], pos=[c[0], -c[1], c[2]], axis=gp['axis'], scale=[gp['diameter'], gp['diameter'], gp['length']]))
        if not ps:
            continue
        groups.setdefault(r['fleet_role'], []).append(item(r.get('display_name') or k, ps, keep_origin_z=r['fleet_role'] != 'aircraft'))
    names = dict(aircraft='aircraft', boat='boats', large_ship='large ships')
    return [dict(title=names[g], items=v) for g, v in groups.items()]


def rolling_stock():
    m = j('data/assets/rolling_stock_v1/rolling_stock_assets_v1.json')['meshes']
    order = [('locomotives', ('loco',)), ('passenger cars and multiple units', ('coach', 'bilevel', 'emu', 'dmu', 'metro', 'lrv', 'tram', 'hs_')),
             ('freight cars', ('boxcar', 'autorack', 'coal', 'flat', 'gondola', 'hopper', 'reefer', 'tank', 'well')),
             ('containers and loads', ('container', 'load_')), ('bogies, couplers, pantographs and parts', ('',))]
    seen, out = set(), []
    for title, keys in order:
        ks = [k for k in sorted(m) if k not in seen and any(s in k for s in keys)]
        seen |= set(ks)
        out.append(dict(title=title, items=[item(k.replace('rs_', ''), [part(m[k]['mesh'])]) for k in ks]))
    return out


def simple_meshes(path, prefix):
    m = j(path)['meshes']
    return [dict(title=prefix, items=[item(k.replace('_', ' '), [part(v['mesh'])]) for k, v in sorted(m.items())])]


def animals():
    v1 = j('data/assets/wildlife_v1/wildlife_assets_v1.json')['models']
    v3 = j('data/assets/wildlife_v3/wildlife_assets_v3.json')['models']
    groups = {}
    for k in sorted(set(v1) | set(v3)):
        for ver, cat in (('v3', v3), ('v1', v1)):
            if k not in cat:
                continue
            r = cat[k]
            clips = r.get('clips') or {}
            clip = clips.get('stand') or clips.get('idle') or clips.get('perch') or (next(iter(clips.values())) if clips else {'row': 0})
            row = float(clip.get('row', 0))
            floats = [0.0] * 22
            floats[0] = floats[1] = floats[3] = row; floats[5] = floats[6] = floats[8] = row
            floats[11] = floats[12] = floats[13] = 1.0
            cls = r.get('body_class') or 'other'
            groups.setdefault(cls, []).append(item(f'{k} ({ver})', [part(r['mesh'], vat=floats)], keep_origin_z=True, pen=True))
    return [dict(title=g.replace('_', ' '), items=v) for g, v in sorted(groups.items())]


def people():
    c = j('data/assets/crowd_v7/crowd_assets_v7.json')
    stand = c['frames'].index('idle_stand') if 'idle_stand' in c['frames'] else 0
    its = []
    for o in c['outfits']:
        row = float(o['row_base'] + stand * o.get('rows_per_frame', 1))
        f = [0.0] * 56
        for k in (21, 22, 24, 26, 27, 29):
            f[k] = row
        its.append(item(f"{o['body']} {o['outfit']}", [part(o['mesh'], vat=f)], keep_origin_z=True))
    extras = [item(k, [part(v['mesh'])]) for k, v in sorted({**c['accessories'], **c['props']}.items()) if v.get('mesh')]
    extras += [item('bike ' + k, [part(v['mesh'])]) for k, v in c['bike']['parts'].items() if v.get('mesh')]
    return [dict(title='people (crowd v7, Rocketbox)', items=its), dict(title='accessories, props and bike parts', items=extras)]


def biome_plots():
    s = j('data/assets/surfaces_v3/library_v3.json')
    veg = j('data/assets/vegetation_procedural_v1/catalog_v1.json')['assets']
    reg = j('data/assets/vegetation_regional_v1/catalog_regional_v1.json')['assets']
    opq = j('data/assets/vegetation_opaque_v2/catalog_v2.json')['assets']
    plots = []
    for b in BIOMES:
        pal = (s.get('resolved') or s['palette']).get(b) or s['palette'].get(b) or {}
        tiles = [dict(ground_class=cls, surface=ids[0]) for cls, ids in pal.items() if ids]
        trees = [a['asset_id'] for a in veg + reg if b in (a.get('biomes') or [])]
        grass_types = {'tropical_rainforest': [], 'tropical_savanna': ['savanna_tussock'], 'arid_desert': ['arid_sparse'], 'mediterranean': ['arid_sparse', 'temperate_meadow'],
                       'temperate': ['temperate_lawn', 'temperate_meadow', 'tallgrass_prairie'], 'boreal': ['temperate_meadow'], 'arctic_tundra': ['tundra_sedge'],
                       'alpine': ['alpine_tussock'], 'wetland': ['wetland_sedge']}[b]
        grasses = [a['asset_id'] for a in opq if any(a['asset_id'].startswith('gb2_' + g) for g in grass_types)]
        # conifer / broadleaf / understory meshes the runtime places by forest type (not in the procedural catalogs)
        extra = {'tropical_rainforest': ['WarmBroadleafA', 'understory_shrub_01_a', 'fern_02_a', 'fern_02_b'], 'tropical_savanna': ['understory_shrub_03_a'],
                 'arid_desert': ['Rock07', 'Boulder01'], 'mediterranean': ['understory_shrub_03_b', 'Rock09'],
                 'temperate': ['BroadleafA', 'understory_nettle_plant_tall_a', 'fern_02_c', 'tree_stump_01', 'dead_tree_trunk'],
                 'boreal': ['FirA', 'FirB', 'OpenPineB', 'FirYoungA', 'understory_moss_cushion_a', 'understory_pine_sapling_small_a'],
                 'arctic_tundra': ['understory_lichen_mat_a', 'understory_lichen_mat_b', 'understory_moss_cushion_b', 'Boulder01'],
                 'alpine': ['FirYoungB', 'FirYoungC', 'understory_pine_sapling_small_b', 'Rock07', 'Boulder01'],
                 'wetland': ['WetlandCrown12', 'WetlandNeedle12', 'Grass_wetland']}[b]
        plots.append(dict(biome=b, tiles=tiles, trees=trees + extra, grasses=grasses))
    return plots


def plan():
    districts = [
        dict(key='vehicles', title='ROAD VEHICLES', width_m=320, groups=road_vehicles()),
        dict(key='aircraft', title='AIRCRAFT', width_m=700, lift_m=15, groups=[g for g in fleet({'aircraft'})]),
        dict(key='ships', title='BOATS AND SHIPS', width_m=900, water=True, groups=fleet({'boat', 'large_ship'})),
        dict(key='trains', title='TRAINS', width_m=320, rails=True, groups=rolling_stock()),
        dict(key='animals', title='ANIMALS', width_m=320, groups=animals()),
        dict(key='people', title='PEOPLE', width_m=160, groups=people()),
        dict(key='street', title='STREET FURNITURE', width_m=160, groups=simple_meshes('data/assets/street_furniture_v1/street_furniture_assets_v1.json', 'street furniture')),
        dict(key='industrial', title='INDUSTRIAL AND PORT', width_m=420, groups=simple_meshes('data/assets/industrial_v1/industrial_assets_v1.json', 'industrial and port parts')),
        dict(key='vegetation', title='VEGETATION, ROCKS, DEADWOOD', width_m=420, scan=['/Game/Vegetation', '/Game/Nature']),
        dict(key='biomes', title='BIOMES', width_m=700, biomes=biome_plots()),
        dict(key='materials', title='MATERIALS', width_m=420, swatches=[('ground surfaces', '/Game/Materials/SurfacesV3'), ('building walls and roofs', '/Game/Buildings/MaterialV2/Textures')]),
    ]
    data = dict(schema='truthtracks_asset_sandbox_v1', map=MAP, districts=districts)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'plan.json').write_text(json.dumps(data, indent=1))
    for d in districts:
        n = sum(len(g['items']) for g in d.get('groups', []))
        print(f"{d['key']:<11} groups={len(d.get('groups', []))} items={n}" + (f" biomes={len(d['biomes'])}" if 'biomes' in d else ''))


def run_editor(script, label, extra_env, gui=False):
    log = OUT / f'{label}.log'
    if gui:
        cmd = [EDITOR, str(ROOT / 'TruthTracks.uproject'), MAP, '-ExecutePythonScript=' + (ROOT / 'tools' / script).as_posix(), '-nosound', '-nosplash', '-abslog=' + log.as_posix()]
    else:
        cmd = [EDITOR_CMD, str(ROOT / 'TruthTracks.uproject'), '-run=pythonscript', '-script=' + (ROOT / 'tools' / script).as_posix(),
               '-unattended', '-nosound', '-nosplash', '-noxgeshadercompile', '-abslog=' + log.as_posix()]
    env = dict(os.environ, TT_SANDBOX_PLAN=str(OUT / 'plan.json'), TT_SANDBOX_OUT=str(OUT), **extra_env)
    code = subprocess.run(cmd, cwd=ROOT, env=env, timeout=7200).returncode
    text = log.read_text(errors='replace') if log.exists() else ''
    tag = 'TT_SANDBOX_' + label.upper() + '_DONE'
    ok = tag in text
    for line in text.splitlines():
        if 'TT_SANDBOX' in line:
            print(line[-400:])
    print(label, 'ok' if ok else f'FAILED code={code} see {log}')
    raise SystemExit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['plan', 'build', 'gamemode', 'views'])
    a = ap.parse_args()
    if a.mode == 'plan':
        plan()
    elif a.mode == 'build':
        run_editor('asset_sandbox_v1_unreal.py', 'build', {})
    elif a.mode == 'gamemode':
        run_editor('asset_sandbox_v1_gamemode.py', 'gamemode', {})
    else:
        run_editor('asset_sandbox_v1_views.py', 'views', {}, gui=True)


if __name__ == '__main__':
    main()
