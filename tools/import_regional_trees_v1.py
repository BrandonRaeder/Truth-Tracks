"""MIT. UE entry: import regional trees v1 LOD0 FBX as Nanite meshes under /Game/Vegetation/RegionalV1/<species>/.

Material instances (/Game/Vegetation/RegionalV1/Materials/MI_<species>_Bark|Leaf) are parented to the existing BiomeV1
masters M_VegOpaque / M_VegMasked (loaded only, never modified) and get the per-slot textures named in the catalog
(slot_textures). Writes data/assets/vegetation_regional_v1/ue_imports_regional_v1.json.
Run all UE steps in ONE lock call:
  .venv/Scripts/python.exe tools/ue_lock.py --label regional_trees -- .venv/Scripts/python.exe tools/run_ue_regional_trees_v1.py
"""
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
A = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Vegetation/RegionalV1'
MASTERS = '/Game/Vegetation/BiomeV1'
CATALOG = json.loads((ROOT / 'data/assets/vegetation_regional_v1/catalog_regional_v1.json').read_text())
OUTPUT = ROOT / 'data/assets/vegetation_regional_v1/ue_imports_regional_v1.json'


def texture(path, kind):
    name = Path(path).stem.replace('.', '_'); asset = f'{BASE}/Textures/{name}'
    task = unreal.AssetImportTask(); task.filename = str(ROOT / path); task.destination_path = f'{BASE}/Textures'
    task.destination_name = name; task.automated = True; task.save = True; task.replace_existing = True
    TOOLS.import_asset_tasks([task]); tex = A.load_asset(asset)
    assert tex, asset
    tex.set_editor_property('srgb', kind == 'color')
    tex.set_editor_property('compression_settings', unreal.TextureCompressionSettings.TC_NORMALMAP if kind == 'normal' else unreal.TextureCompressionSettings.TC_DEFAULT)
    if kind == 'normal':
        tex.set_editor_property('flip_green_channel', False)  # *_Normal_DX files
    tex.set_editor_property('max_texture_size', 2048)
    assert A.save_loaded_asset(tex)
    return tex


def instance(slot, spec, parents):
    name = 'MI_' + slot[2:]
    path = f'{BASE}/Materials/{name}'
    mi = A.load_asset(path) if A.does_asset_exist(path) else TOOLS.create_asset(name, f'{BASE}/Materials', unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    MEL.set_material_instance_parent(mi, parents['masked' if spec['masked'] else 'opaque'])
    MEL.set_material_instance_vector_parameter_value(mi, 'Tint', unreal.LinearColor(1, 1, 1, 1))
    MEL.set_material_instance_texture_parameter_value(mi, 'BaseColorMap', texture(spec['color'], 'color'))
    MEL.set_material_instance_texture_parameter_value(mi, 'NormalMap', texture(spec['normal_dx'], 'normal'))
    MEL.set_material_instance_scalar_parameter_value(mi, 'Roughness', float(spec['roughness_factor']))
    assert A.save_loaded_asset(mi)
    return mi


def import_mesh(fbx, folder, name):
    ui = unreal.FbxImportUI()
    ui.set_editor_property('import_mesh', True); ui.set_editor_property('import_materials', False)
    ui.set_editor_property('import_textures', False); ui.set_editor_property('import_as_skeletal', False)
    smd = ui.get_editor_property('static_mesh_import_data')
    smd.set_editor_property('combine_meshes', True)
    smd.set_editor_property('vertex_color_import_option', unreal.VertexColorImportOption.REPLACE)
    try:
        smd.set_editor_property('build_nanite', True)
    except Exception:
        pass
    task = unreal.AssetImportTask(); task.filename = str(ROOT / fbx); task.destination_path = folder; task.destination_name = name
    task.automated = True; task.save = True; task.replace_existing = True; task.options = ui
    TOOLS.import_asset_tasks([task])
    mesh = A.load_asset(f'{folder}/{name}')
    assert isinstance(mesh, unreal.StaticMesh), 'No static mesh imported from ' + fbx
    return mesh


def main():
    parents = dict(opaque=A.load_asset(f'{MASTERS}/M_VegOpaque'), masked=A.load_asset(f'{MASTERS}/M_VegMasked'))
    assert parents['opaque'] and parents['masked'], 'BiomeV1 masters missing (run tools/import_vegetation_v1.py first)'
    out, failures = {}, []
    for asset in CATALOG['assets']:
        try:
            lod0 = next(l for l in asset['lods'] if l['lod'] == 0)['file']['path']
            folder = f'{BASE}/{asset["species"]}'; name = 'SM_' + asset['asset_id']
            mesh = import_mesh(lod0, folder, name)
            slots = list(asset['slot_textures'].items())  # [bark, leaf] = FBX material order (slot 0 bark, slot 1 leaf)
            static = mesh.get_editor_property('static_materials')
            assert len(static) == len(slots), (asset['asset_id'], len(static))
            for i, sm in enumerate(static):
                sname = str(sm.get_editor_property('material_slot_name'))
                key = sname if sname in asset['slot_textures'] else slots[i][0]
                mesh.set_material(i, instance(key, asset['slot_textures'][key], parents))
            ns = mesh.get_editor_property('nanite_settings'); ns.set_editor_property('enabled', True)
            mesh.set_editor_property('nanite_settings', ns)
            assert A.save_loaded_asset(mesh)
            b = mesh.get_bounds()
            out[asset['asset_id']] = dict(mesh=mesh.get_path_name(), species=asset['species'], kind=asset['kind'], biomes=asset['biomes'],
                                          land_use=asset['land_use'], height_m=asset['height_m'], crown_diameter_m=asset['crown_diameter_m'],
                                          geometry_height_m=b.box_extent.z * 2 / 100, geometry_min_z_m=(b.origin.z - b.box_extent.z) / 100,
                                          license='CC0-1.0', attribution=None)
            unreal.log(f'TRUTHTRACKS_REGIONAL_IMPORTED {asset["asset_id"]} {mesh.get_path_name()}')
        except Exception:
            failures.append(asset['asset_id'])
            unreal.log_error('TRUTHTRACKS_REGIONAL_IMPORT_FAILED ' + asset['asset_id'] + ' ' + traceback.format_exc())
    OUTPUT.write_text(json.dumps(dict(assets=out, failures=failures), indent=2) + '\n')
    unreal.log(f'TRUTHTRACKS_REGIONAL_IMPORT_DONE count={len(out)} failures={len(failures)}')


try:
    main()
except Exception:
    unreal.log_error('TRUTHTRACKS_REGIONAL_IMPORT_FAILED ' + traceback.format_exc())
