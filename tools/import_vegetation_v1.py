"""MIT. UE entry: import procedural vegetation LOD0 FBX as Nanite meshes with project foliage/bark materials.

Writes data/assets/vegetation_procedural_v1/ue_imports_v1.json {asset_id: {mesh, height_m, min_z_m, species, biomes, land_use}}.
Run: UnrealEditor-Cmd TruthTracks.uproject -run=pythonscript -script=tools/import_vegetation_v1.py -NullRHI
"""
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir())
ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Vegetation/BiomeV1'
import os
CATALOG_FILE = os.environ.get('TT_VEG_CATALOG', 'data/assets/vegetation_procedural_v1/catalog_v1.json')
OUTPUT_FILE = os.environ.get('TT_VEG_OUTPUT', 'data/assets/vegetation_procedural_v1/ue_imports_v1.json')
CATALOG = json.loads((ROOT / CATALOG_FILE).read_text())
TEXTURES = {t['name']: t for t in json.loads((ROOT / 'data/assets/vegetation_procedural_v1/textures/textures_v1.json').read_text())['textures']}
MASKED_PARTS = ('Leaf', 'Frond', 'Plume', 'Panicle', 'Tassel')


def texture(path, kind):
    name = Path(path).stem.replace('.', '_'); asset = f'{BASE}/Textures/{name}'
    tex = ASSETS.load_asset(asset) if ASSETS.does_asset_exist(asset) else None
    if not tex:
        task = unreal.AssetImportTask(); task.filename = str(ROOT / path); task.destination_path = f'{BASE}/Textures'
        task.destination_name = name; task.automated = True; task.save = True; task.replace_existing = True
        TOOLS.import_asset_tasks([task]); tex = ASSETS.load_asset(asset)
    assert tex, asset
    tex.set_editor_property('srgb', kind == 'color')
    tex.set_editor_property('compression_settings', {'color': unreal.TextureCompressionSettings.TC_DEFAULT, 'normal': unreal.TextureCompressionSettings.TC_NORMALMAP,
                                                     'roughness': unreal.TextureCompressionSettings.TC_GRAYSCALE}[kind])
    if kind == 'normal':
        tex.set_editor_property('flip_green_channel', False)  # *_Normal_DX files
    tex.set_editor_property('max_texture_size', 2048)
    ASSETS.save_loaded_asset(tex)
    return tex


def usage(mat):
    for prop in ('used_with_nanite', 'used_with_instanced_static_meshes'):
        mat.set_editor_property(prop, True)
    EDIT.recompile_material(mat); ASSETS.save_loaded_asset(mat)


def grass_master():
    path = f'{BASE}/M_VegGrass'
    if ASSETS.does_asset_exist(path):
        return ASSETS.load_asset(path)
    mat = TOOLS.create_asset('M_VegGrass', BASE, unreal.Material, unreal.MaterialFactoryNew())
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED); mat.set_editor_property('two_sided', True)
    mat.set_editor_property('opacity_mask_clip_value', .4); mat.set_editor_property('tangent_space_normal', False)
    def n(kind, **kw):
        x = EDIT.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in kw.items(): x.set_editor_property(k, v)
        return x
    color = n('TextureSampleParameter2D', parameter_name='BaseColorMap', texture=unreal.load_object(None, '/Engine/EngineResources/DefaultTexture.DefaultTexture'))
    color.set_editor_property('parameter_name', 'BaseColorMap')
    tint = n('VectorParameter', parameter_name='Tint', default_value=unreal.LinearColor(1, 1, 1, 1))
    mul = n('Multiply'); EDIT.connect_material_expressions(color, 'RGB', mul, 'A'); EDIT.connect_material_expressions(tint, '', mul, 'B')
    EDIT.connect_material_property(mul, '', unreal.MaterialProperty.MP_BASE_COLOR)
    EDIT.connect_material_property(color, 'A', unreal.MaterialProperty.MP_OPACITY_MASK)
    up = n('Constant3Vector', constant=unreal.LinearColor(0, 0, 1, 1))  # blades shade like the ground they cover
    EDIT.connect_material_property(up, '', unreal.MaterialProperty.MP_NORMAL)
    EDIT.connect_material_property(n('ScalarParameter', parameter_name='Roughness', default_value=.75), '', unreal.MaterialProperty.MP_ROUGHNESS)
    n('VectorParameter', parameter_name='NormalMap_unused')
    for prop in ('used_with_nanite', 'used_with_instanced_static_meshes'):
        mat.set_editor_property(prop, True)
    EDIT.recompile_material(mat); ASSETS.save_loaded_asset(mat)
    return mat


def master(name, masked):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        mat = ASSETS.load_asset(path); usage(mat); return mat
    mat = TOOLS.create_asset(name, BASE, unreal.Material, unreal.MaterialFactoryNew())
    if masked:
        mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED); mat.set_editor_property('two_sided', True)
        mat.set_editor_property('opacity_mask_clip_value', .4)
    def param(cls, pname, **kw):
        n = EDIT.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + cls))
        n.set_editor_property('parameter_name', pname)
        for k, v in kw.items():
            n.set_editor_property(k, v)
        return n
    color = param('TextureSampleParameter2D', 'BaseColorMap', texture=unreal.load_object(None, '/Engine/EngineResources/DefaultTexture.DefaultTexture'))
    normal = param('TextureSampleParameter2D', 'NormalMap', texture=unreal.load_object(None, '/Engine/EngineMaterials/FlatNormal.FlatNormal'), sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
    tint = param('VectorParameter', 'Tint', default_value=unreal.LinearColor(1, 1, 1, 1))
    rough = param('ScalarParameter', 'Roughness', default_value=.8)
    mul = EDIT.create_material_expression(mat, unreal.MaterialExpressionMultiply)
    EDIT.connect_material_expressions(color, 'RGB', mul, 'A'); EDIT.connect_material_expressions(tint, '', mul, 'B')
    EDIT.connect_material_property(mul, '', unreal.MaterialProperty.MP_BASE_COLOR)
    EDIT.connect_material_property(normal, 'RGB', unreal.MaterialProperty.MP_NORMAL)
    EDIT.connect_material_property(rough, '', unreal.MaterialProperty.MP_ROUGHNESS)
    if masked:
        EDIT.connect_material_property(color, 'A', unreal.MaterialProperty.MP_OPACITY_MASK)
    usage(mat)
    return mat


def _path(v):
    return v.get('path') if isinstance(v, dict) else v


def instance(slot, parents, slot_spec=None):
    name = 'MI_' + slot[2:] if slot.startswith('M_') else 'MI_' + slot
    path = f'{BASE}/Materials/{name}'
    part = slot.rsplit('_', 1)[-1]
    masked = any(part.startswith(p) for p in MASKED_PARTS)
    mi = ASSETS.load_asset(path) if ASSETS.does_asset_exist(path) else TOOLS.create_asset(name, f'{BASE}/Materials', unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    EDIT.set_material_instance_parent(mi, parents['masked' if masked else 'opaque'])
    tex_name = 'T_' + slot[2:]
    spec = TEXTURES.get(tex_name) or TEXTURES.get(tex_name + 'Card')  # leaf slots use *_LeafCard texture sets
    if slot_spec is not None:  # externally normalised assets (e.g. Sketchfab) carry explicit per-slot textures
        EDIT.set_material_instance_parent(mi, parents['masked' if slot_spec.get('masked') else 'opaque'])
        if slot_spec.get('color'):
            EDIT.set_material_instance_texture_parameter_value(mi, 'BaseColorMap', texture(_path(slot_spec['color']), 'color'))
        else:
            EDIT.set_material_instance_texture_parameter_value(mi, 'BaseColorMap', unreal.load_object(None, '/Engine/EngineResources/WhiteSquareTexture.WhiteSquareTexture'))
            f = slot_spec.get('base_color_factor') or [.5, .5, .5]
            EDIT.set_material_instance_vector_parameter_value(mi, 'Tint', unreal.LinearColor(f[0], f[1], f[2], 1))
        if slot_spec.get('normal_dx'):
            EDIT.set_material_instance_texture_parameter_value(mi, 'NormalMap', texture(_path(slot_spec['normal_dx']), 'normal'))
        EDIT.set_material_instance_scalar_parameter_value(mi, 'Roughness', float(slot_spec.get('roughness_factor') or .8))
    elif spec:
        EDIT.set_material_instance_vector_parameter_value(mi, 'Tint', unreal.LinearColor(1, 1, 1, 1))
        files = {Path(f['path']).stem: f['path'] for f in spec['files']}
        for stem, path_ in files.items():
            if stem.endswith('_BaseColor'):
                EDIT.set_material_instance_texture_parameter_value(mi, 'BaseColorMap', texture(path_, 'color'))
            elif stem.endswith('_Normal_DX'):
                EDIT.set_material_instance_texture_parameter_value(mi, 'NormalMap', texture(path_, 'normal'))
    else:  # untextured fruit/berries: plausible flat colours
        colours = {'Fruit': (.45, .05, .03), 'Berry': (.12, .03, .15), 'End': (.55, .45, .2), 'Post': (.25, .18, .1), 'Spike': (.22, .12, .05),
                   'Stalk': (.16, .22, .07), 'Stem': (.18, .2, .08), 'Leaf': (.1, .18, .05), 'Tassel': (.45, .38, .2), 'Ear': (.5, .42, .2)}
        rgb = next((v for k, v in colours.items() if part.startswith(k)), (.3, .3, .3))
        EDIT.set_material_instance_vector_parameter_value(mi, 'Tint', unreal.LinearColor(*rgb, 1))
        EDIT.set_material_instance_texture_parameter_value(mi, 'BaseColorMap', unreal.load_object(None, '/Engine/EngineResources/WhiteSquareTexture.WhiteSquareTexture'))
    ASSETS.save_loaded_asset(mi)
    return mi


def import_mesh(fbx, folder, name):
    task = unreal.AssetImportTask(); task.filename = str(ROOT / fbx); task.destination_path = folder; task.destination_name = name
    task.automated = True; task.save = True; task.replace_existing = True
    TOOLS.import_asset_tasks([task])
    meshes = [ASSETS.load_asset(p) for p in ASSETS.list_assets(folder, recursive=False) if Path(p.split('.')[0]).name.startswith(name)]
    meshes = [m for m in meshes if isinstance(m, unreal.StaticMesh)]
    assert meshes, 'No static mesh imported from ' + fbx
    return meshes[0]


def main():
    parents = dict(opaque=master('M_VegOpaque', False), masked=master('M_VegMasked', True))
    grass_parents = dict(opaque=grass_master(), masked=grass_master())
    out = {}
    for asset in CATALOG['assets']:
        lod0 = next(l for l in asset['lods'] if l['lod'] == 0)['file']['path']
        folder = f'{BASE}/{asset["species"]}'; name = 'SM_' + asset['asset_id']
        mesh = import_mesh(lod0, folder, name)
        materials = mesh.get_editor_property('static_materials')
        for i, sm in enumerate(materials):
            slot = str(sm.get_editor_property('material_slot_name'))
            key = slot if slot.startswith('M_') else 'M_' + slot
            slot_spec = (asset.get('slot_textures') or {}).get(slot) or (asset.get('slot_textures') or {}).get(key)
            use = grass_parents if str(asset.get('species', '')).startswith('grass_') else parents
            mesh.set_material(i, instance(key, use, slot_spec) if asset.get('slot_textures') else instance(key, use))
        nanite = mesh.get_editor_property('nanite_settings'); nanite.set_editor_property('enabled', True)
        mesh.set_editor_property('nanite_settings', nanite)
        ASSETS.save_loaded_asset(mesh)
        b = mesh.get_bounds()
        out[asset['asset_id']] = dict(mesh=mesh.get_path_name(), species=asset['species'], biomes=asset['biomes'], land_use=asset['land_use'],
                                      height_m=asset['height_m'], crown_diameter_m=asset.get('crown_diameter_m'), placement=asset.get('placement'),
                                      geometry_height_m=b.box_extent.z * 2 / 100, geometry_min_z_m=(b.origin.z - b.box_extent.z) / 100, license=asset.get('license', 'CC0-1.0'), attribution=asset.get('attribution'))
        unreal.log(f'TRUTHTRACKS_VEG_IMPORTED {asset["asset_id"]} {mesh.get_path_name()}')
    (ROOT / OUTPUT_FILE).write_text(json.dumps(dict(assets=out), indent=2) + '\n')
    unreal.log('TRUTHTRACKS_VEG_IMPORT_DONE count=' + str(len(out)))


try:
    main()
except Exception:
    unreal.log_error('TRUTHTRACKS_VEG_IMPORT_FAILED ' + traceback.format_exc())
