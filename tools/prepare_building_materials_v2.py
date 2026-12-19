"""MIT. Resolve regional CC0 wall/roof materials for core buildings (facade_detail/roof_detail.material_v2).

Uses tools/building_library_v2.select (OSM building:material/roof:material/colour tags win over regional
priors). Each spec names UE texture packages (imported by tools/author_building_material_v2.py), the scan's
real-world tile size and a precomputed linear colour multiplier (albedo gain x confidence-weighted tint).
Writes derived scenes in place (data/scenes/*_classes_v3.json) and the set of needed assets.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import building_library_v2 as lib2  # noqa: E402

FOLDER = '/Game/Buildings/MaterialV2/Textures'
NEEDED = ROOT / 'data/assets/buildings_v2/ue_needed_assets.json'


def package(asset_id, kind):
    safe = ''.join(c if c.isalnum() else '_' for c in asset_id)
    name = f'T_{safe}_{kind}'
    return f'{FOLDER}/{name}.{name}'


def spec(library, surface):
    asset = library['assets'][surface['asset']]
    mean = asset.get('mean_linear_rgb') or [.3, .3, .3]
    gain = float(surface.get('albedo_gain') or 1.)
    neutral = asset.get('neutralise_rgb_gain') or [1., 1., 1.]
    mul = [gain * n for n in neutral]
    tint, conf = surface.get('tint_linear'), float(surface.get('tint_confidence') or 0.)
    if tint and surface.get('tint_carrier'):
        lum = max(.2126 * mean[0] + .7152 * mean[1] + .0722 * mean[2], 1e-3)
        mul = [m * (1 - conf + conf * min(3., max(.2, t / lum))) for m, t in zip(mul, tint)]
    return dict(asset=surface['asset'], role=surface['role'], color_texture=package(surface['asset'], 'color'),
                normal_texture=package(surface['asset'], 'normal'), roughness_texture=package(surface['asset'], 'roughness'),
                tile_m=float(surface.get('tile_m') or asset.get('tile_m') or 2.), mul=[round(min(4., max(.05, m)), 5) for m in mul],
                normal_convention=surface.get('normal_convention', 'DirectX'))


# Context ring: one regional asset per legacy v1 role bucket (walls/roofs are merged per role natively).
WALL_V1_TO_V2 = {'brick': 'brick', 'plaster': 'stucco', 'timber': 'wood_siding', 'metal': 'metal_corrugated', 'concrete': 'concrete', 'glass': 'glass_curtain'}
PITCHED = {'north_america_suburban': 'asphalt_shingle', 'north_america_downtown': 'asphalt_shingle', 'latin_america': 'clay_tile',
           'western_europe': 'clay_tile', 'mediterranean_europe': 'clay_tile', 'east_asia': 'clay_tile', 'south_asia': 'metal_corrugated',
           'sub_saharan_africa': 'metal_corrugated', 'middle_east_north_africa': 'membrane_flat', 'nordic_arctic': 'metal_corrugated',
           'japan': 'clay_tile', 'southeast_asia': 'metal_corrugated', 'himalaya_high_asia': 'metal_corrugated', 'australia_oceania': 'metal_corrugated',
           'middle_east_gulf': 'membrane_flat'}
# Regions whose low-rise stock is overwhelmingly pitched clay tile: the context ring's flat-roof bucket ('membrane') is mostly
# small tiled roofs flattened by the context generator, so it takes the regional tile too (regional buildings v1).
TILE_CONTEXT = {'mediterranean_europe', 'latin_america'}


def context_roles(library, region, needed):
    roof_map = {'membrane': 'clay_tile' if region in TILE_CONTEXT else 'membrane_flat', 'shingle': PITCHED.get(region, 'asphalt_shingle'),
                'slate': 'slate', 'metal': 'metal_corrugated', 'grass': 'green_roof'}
    out = {'wall': {}, 'roof': {}}
    for kind, mapping in (('wall', WALL_V1_TO_V2), ('roof', roof_map)):
        for v1, v2 in mapping.items():
            ids, _ = lib2.resolve(library, region, '*', kind, v2)
            asset_id = ids[0]; a = library['assets'][asset_id]
            gain = float(a.get('target_albedo_gain') or 1.); neutral = a.get('neutralise_rgb_gain') or [1., 1., 1.]
            out[kind][v1] = dict(asset=asset_id, role=v2, color_texture=package(asset_id, 'color'), normal_texture=package(asset_id, 'normal'),
                                 roughness_texture=package(asset_id, 'roughness'), tile_m=float(a.get('tile_m') or 2.),
                                 mul=[round(min(4., max(.05, gain * n)), 5) for n in neutral])
            needed.add(asset_id)
    return out


def regional_hints(library, b, region):
    """select() hints from tools/prepare_regional_buildings_v1.py annotations (absent -> plain regional prior)."""
    rv = (b.get('roof_detail') or {}).get('regional_v1') or {}
    lm = (b.get('facade_detail') or {}).get('landmark_v1') or {}
    out = {}
    if lm.get('wall_weights'):
        out['wall_weights'] = lm['wall_weights']
    if rv.get('exclude_wall_roles'):
        out['exclude_wall_roles'] = rv['exclude_wall_roles']
    if rv.get('roof_role_hint') or lm.get('roof_role_hint'):
        out['roof_role_hint'] = rv.get('roof_role_hint') or lm.get('roof_role_hint')
    return out


def prepare(scene_path, library, needed):
    scene = json.loads(Path(scene_path).read_text(encoding='utf-8'))
    region, country, region_source = lib2.region_for_scene(scene)
    count = 0
    for b in scene.get('buildings') or []:
        if 'facade_detail' not in b:
            continue
        roof = b.get('roof_detail') or {}
        hints = regional_hints(library, b, region)
        out = lib2.select(library, b, region, height_m=float(b.get('height_m') or 6), roof_shape=roof.get('shape'), **hints)
        b['facade_detail']['material_v2'] = spec(library, out['wall'])
        needed.add(out['wall']['asset'])
        if roof:
            roof['material_v2'] = spec(library, out['roof']); needed.add(out['roof']['asset'])
        count += 1
    scene['building_material_v2'] = dict(region=region, country=country, region_source=region_source, buildings=count, context_roles=context_roles(library, region, needed), library='data/assets/buildings_v2/library_v1.json',
                                         scope='Regional CC0 facade/roof appearance; OSM tags win; plausible, not surveyed materials.')
    tmp = Path(str(scene_path) + '.tmp')  # replace, never rewrite in place (scene files may be hard-linked into run snapshots)
    tmp.write_text(json.dumps(scene, separators=(',', ':')), encoding='utf-8'); os.replace(tmp, scene_path)
    return region, count


if __name__ == '__main__':
    library = lib2.load_library()
    needed = set(json.loads(NEEDED.read_text())['assets']) if NEEDED.exists() else set()
    for p in sys.argv[1:]:
        print(p, prepare(p, library, needed))
    files = {a: {k: library['assets'][a]['files'][k]['path'] for k in ('color', 'normal', 'roughness') if k in library['assets'][a]['files']} for a in sorted(needed)}
    NEEDED.write_text(json.dumps(dict(assets=sorted(needed), files=files,
                                      normal_gl=[a for a in needed if str(library['assets'][a].get('normal_convention', '')).lower().startswith(('gl', 'opengl'))]), indent=2) + '\n')
    print('needed assets', len(needed))
