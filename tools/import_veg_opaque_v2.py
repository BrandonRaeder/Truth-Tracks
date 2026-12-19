"""MIT. UE entry: import opaque vegetation v2 (data/assets/vegetation_opaque_v2/catalog_v2.json) as Nanite Foliage meshes.

* Meshes /Game/Vegetation/OpaqueV2/<species>/SM_<asset_id>: Nanite on, ShapePreservation = Voxelize (UE 5.8 Nanite
  Foliage: full geometry near, voxel aggregate far; the blades are opaque triangles, so the voxel coverage is true).
* Master /Game/Vegetation/OpaqueV2/M_VegBladeV2 (opaque, two-sided, Nanite + instanced + voxel usage):
  BaseColor = BaseColorMap (palette, u = entry, v = along the blade) x Tint x PerInstanceCustomData[0..2] (imagery colour,
  default 1); world normal = normalize(lerp(facing vertex normal, +Z, UpBlend)) (blades shade between their own
  orientation and the ground they cover; default 0.5); Roughness, Specular parameters.
  veg3: shading model Two Sided Foliage, SubsurfaceColor = base colour x `Transmission` (thin-blade forward scattering:
  only seen looking toward the sun, i.e. at eye level - a nadir view has V.L > 0 and gets none, so altitude
  consistency is kept). Defaults UPBLEND / TRANSMISSION, tuned on Konza/Iowa eye vs 70 m/120 m (tools/ff_consistency.py).
  Env TT_BLADE_UPBLEND / TT_BLADE_TRANSMISSION override them (tuning runs); TT_VEG_V2_MASTER_ONLY=1 rebuilds only the
  master (tools/author_veg_blade_v3.py), TT_VEG_V2_NO_MAIN=1 makes the module importable.
  Slot 'M_v2pal_<x>' -> MI with T_v2pal_<x>; slot 'M_v2flat_<x>' -> MI with white texture and Tint = catalog flat colour.
Writes data/assets/vegetation_opaque_v2/ue_imports_v2.json.
Run: ue_lock.py --label nfol -- UnrealEditor-Cmd TruthTracks.uproject -run=pythonscript -script=tools/import_veg_opaque_v2.py -NullRHI
"""
import json
import os
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir())
A = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Vegetation/OpaqueV2'
CAT = json.loads((ROOT / 'data/assets/vegetation_opaque_v2/catalog_v2.json').read_text())
UPBLEND = float(os.environ.get('TT_BLADE_UPBLEND', '0.5'))  # veg3 tuning: 0.58 overshot eye level once the per-type stand calibration was in
TRANSMISSION = float(os.environ.get('TT_BLADE_TRANSMISSION', '0.0'))


def master():
    path = f'{BASE}/M_VegBladeV2'
    mat = A.load_asset(path) if A.does_asset_exist(path) else TOOLS.create_asset('M_VegBladeV2', BASE, unreal.Material, unreal.MaterialFactoryNew())
    MEL.delete_all_material_expressions(mat)
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_OPAQUE); mat.set_editor_property('two_sided', True)
    mat.set_editor_property('tangent_space_normal', False)
    mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE)

    def n(kind, **kw):
        x = MEL.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in kw.items():
            x.set_editor_property(k, v)
        return x
    tex = n('TextureSampleParameter2D', parameter_name='BaseColorMap', texture=unreal.load_object(None, '/Engine/EngineResources/WhiteSquareTexture.WhiteSquareTexture'))
    tint = n('VectorParameter', parameter_name='Tint', default_value=unreal.LinearColor(1, 1, 1, 1))
    inst = n('PerInstanceCustomData3Vector', data_index=0, const_default_value=unreal.LinearColor(1, 1, 1, 1))
    m1 = n('Multiply'); MEL.connect_material_expressions(tex, 'RGB', m1, 'A'); MEL.connect_material_expressions(tint, '', m1, 'B')
    m2 = n('Multiply', desc='VegBladeV2 per-instance colour'); MEL.connect_material_expressions(m1, '', m2, 'A'); MEL.connect_material_expressions(inst, '', m2, 'B')
    MEL.connect_material_property(m2, '', unreal.MaterialProperty.MP_BASE_COLOR)
    m3 = n('Multiply', desc='VegBladeV3 transmission'); MEL.connect_material_expressions(m2, '', m3, 'A')
    MEL.connect_material_expressions(n('ScalarParameter', parameter_name='Transmission', default_value=TRANSMISSION), '', m3, 'B')
    MEL.connect_material_property(m3, '', unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    nrm = n('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, description='VegBladeV2Normal',
            code='float3 f = normalize(N) * S; return normalize(lerp(f, float3(0, 0, 1), saturate(K)));')
    ins = []
    for name in ('N', 'S', 'K'):
        ci = unreal.CustomInput(); ci.set_editor_property('input_name', name); ins.append(ci)
    nrm.set_editor_property('inputs', ins)
    MEL.connect_material_expressions(n('VertexNormalWS'), '', nrm, 'N'); MEL.connect_material_expressions(n('TwoSidedSign'), '', nrm, 'S')
    MEL.connect_material_expressions(n('ScalarParameter', parameter_name='UpBlend', default_value=UPBLEND), '', nrm, 'K')
    MEL.connect_material_property(nrm, '', unreal.MaterialProperty.MP_NORMAL)
    MEL.connect_material_property(n('ScalarParameter', parameter_name='Roughness', default_value=.8), '', unreal.MaterialProperty.MP_ROUGHNESS)
    MEL.connect_material_property(n('ScalarParameter', parameter_name='Specular', default_value=.3), '', unreal.MaterialProperty.MP_SPECULAR)
    for u in (unreal.MaterialUsage.MATUSAGE_NANITE, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES, unreal.MaterialUsage.MATUSAGE_VOXELS):
        MEL.set_material_usage(mat, u)
    MEL.layout_material_expressions(mat); MEL.recompile_material(mat); assert A.save_loaded_asset(mat)
    return mat


def texture(rel):
    name = Path(rel).stem; asset = f'{BASE}/Palettes/{name}'
    task = unreal.AssetImportTask(); task.filename = str(ROOT / rel); task.destination_path = f'{BASE}/Palettes'; task.destination_name = name
    task.automated = True; task.save = True; task.replace_existing = True
    TOOLS.import_asset_tasks([task]); tex = A.load_asset(asset)
    assert tex, asset
    tex.set_editor_property('srgb', True)
    if '/palettes/' in rel:  # uncompressed BGRA8: tiny, exact palette colours
        tex.set_editor_property('compression_settings', unreal.TextureCompressionSettings.TC_EDITOR_ICON)
    tex.set_editor_property('lod_group', unreal.TextureGroup.TEXTUREGROUP_WORLD)
    A.save_loaded_asset(tex)
    return tex


def instance(slot, parent, flats, texfiles):
    key = slot[2:] if slot.startswith('M_') else slot
    path = f'{BASE}/Materials/MI_{key}'
    mi = A.load_asset(path) if A.does_asset_exist(path) else TOOLS.create_asset(f'MI_{key}', f'{BASE}/Materials', unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    MEL.set_material_instance_parent(mi, parent)
    if key.startswith('v2pal_'):
        MEL.set_material_instance_texture_parameter_value(mi, 'BaseColorMap', texture(f'data/assets/vegetation_opaque_v2/palettes/T_{key}.png'))
        MEL.set_material_instance_vector_parameter_value(mi, 'Tint', unreal.LinearColor(1, 1, 1, 1))
    elif key.startswith('v2tex_'):  # opaque textured part (palm bark): the v1 texture on the blade master
        MEL.set_material_instance_texture_parameter_value(mi, 'BaseColorMap', texture(texfiles[key[6:]]))
        MEL.set_material_instance_vector_parameter_value(mi, 'Tint', unreal.LinearColor(1, 1, 1, 1))
        MEL.set_material_instance_scalar_parameter_value(mi, 'UpBlend', 0.)
        MEL.set_material_instance_scalar_parameter_value(mi, 'Transmission', 0.)
    else:
        c = flats.get(key.replace('v2flat_', ''), (.3, .3, .2))
        MEL.set_material_instance_vector_parameter_value(mi, 'Tint', unreal.LinearColor(c[0], c[1], c[2], 1))
    A.save_loaded_asset(mi)
    return mi


def import_mesh(fbx, folder, name):
    ui = unreal.FbxImportUI()
    ui.set_editor_property('import_materials', False); ui.set_editor_property('import_textures', False); ui.set_editor_property('import_as_skeletal', False)
    sm = ui.get_editor_property('static_mesh_import_data')
    sm.set_editor_property('combine_meshes', True); sm.set_editor_property('auto_generate_collision', False)
    sm.set_editor_property('normal_import_method', unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
    sm.set_editor_property('build_nanite', True)
    task = unreal.AssetImportTask(); task.filename = str(ROOT / fbx); task.destination_path = folder; task.destination_name = name
    task.automated = True; task.save = True; task.replace_existing = True; task.options = ui
    TOOLS.import_asset_tasks([task])
    mesh = A.load_asset(f'{folder}/{name}')
    assert isinstance(mesh, unreal.StaticMesh), 'No static mesh imported from ' + fbx
    return mesh


def main():
    parent = master()
    out = {}
    for a in CAT['assets']:
        try:
            folder = f'{BASE}/{a["species"]}'; name = 'SM_' + a['asset_id']
            mesh = import_mesh(a['file']['path'], folder, name)
            flats = a.get('flat_colors_lin') or {}
            for i, sm in enumerate(mesh.get_editor_property('static_materials')):
                texfiles = {Path(x[4:]).stem: 'data/assets/vegetation_procedural_v1/textures/' + x[4:] for x in a['slots'] if x.startswith('tex:')}
                mesh.set_material(i, instance(str(sm.get_editor_property('material_slot_name')), parent, flats, texfiles))
            ns = mesh.get_editor_property('nanite_settings')
            ns.enabled = True
            ns.shape_preservation = unreal.NaniteShapePreservation.VOXELIZE
            mesh.set_editor_property('nanite_settings', ns)
            assert A.save_loaded_asset(mesh)
            b = mesh.get_bounds()
            out[a['asset_id']] = dict(mesh=mesh.get_path_name(), species=a['species'], height_m=a['height_m'], tris=a['tris'],
                                      geometry_height_m=b.box_extent.z * 2 / 100, geometry_min_z_m=(b.origin.z - b.box_extent.z) / 100,
                                      shape_preservation='Voxelize', license='CC0-1.0')
            unreal.log(f'TRUTHTRACKS_VEG_V2_IMPORTED {a["asset_id"]} {mesh.get_path_name()}')
        except Exception:
            unreal.log_error('TRUTHTRACKS_VEG_V2_FAILED ' + a['asset_id'] + ' ' + traceback.format_exc())
    (ROOT / 'data/assets/vegetation_opaque_v2/ue_imports_v2.json').write_text(json.dumps(dict(assets=out, blade_mean_top_lin=CAT['blade_mean_top_lin']), indent=1) + '\n')
    unreal.log('TRUTHTRACKS_VEG_V2_DONE count=' + str(len(out)))


try:
    if os.environ.get('TT_VEG_V2_MASTER_ONLY') == '1':
        master(); unreal.log('TRUTHTRACKS_VEG_V2_MASTER_DONE upblend=%.3f transmission=%.3f' % (UPBLEND, TRANSMISSION))
    elif os.environ.get('TT_VEG_V2_NO_MAIN') != '1':
        main()
except Exception:
    unreal.log_error('TRUTHTRACKS_VEG_V2_FAILED ' + traceback.format_exc())
