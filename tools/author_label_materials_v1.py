"""MIT. Author the dataset-label post-process materials /Game/Labels/M_TTLabel_* (run inside UnrealEditor-Cmd
-run=pythonscript; runner tools/run_author_label_materials_v1.py). Used only by the opt-in label pass
(Source/TruthTracks/TruthLabels.cpp), written as float32 EXR layers by MRQ:
  M_TTLabel_label_data : (CustomStencil, SceneDepth cm, CustomDepth cm)
  M_TTLabel_normal     : WorldNormal + 1 (UE axes; offset because MRQ post-process outputs clamp negative values to 0)
  M_TTLabel_velocity   : (Velocity.x + 4, Velocity.y + 4, 0) - screen-position delta current - previous in NDC (|v| <= 2), offset as above
"""
import unreal

AT = unreal.AssetToolsHelpers.get_asset_tools()
MEL = unreal.MaterialEditingLibrary
EAL = unreal.EditorAssetLibrary
FOLDER = '/Game/Labels'


def scene_texture(material, ident, x, y):
    node = MEL.create_material_expression(material, unreal.MaterialExpressionSceneTexture, x, y)
    node.set_editor_property('scene_texture_id', ident)
    return node


def mask(material, source, r, g, b, x, y):
    node = MEL.create_material_expression(material, unreal.MaterialExpressionComponentMask, x, y)
    node.set_editor_property('r', r); node.set_editor_property('g', g); node.set_editor_property('b', b); node.set_editor_property('a', False)
    MEL.connect_material_expressions(source, 'Color', node, '')
    return node


def append(material, a, b, x, y):
    node = MEL.create_material_expression(material, unreal.MaterialExpressionAppendVector, x, y)
    MEL.connect_material_expressions(a, '', node, 'A'); MEL.connect_material_expressions(b, '', node, 'B')
    return node


def make(name, build):
    path = f'{FOLDER}/{name}'
    if EAL.does_asset_exist(path):
        EAL.delete_asset(path)
    material = AT.create_asset(name, FOLDER, unreal.Material, unreal.MaterialFactoryNew())
    material.set_editor_property('material_domain', unreal.MaterialDomain.MD_POST_PROCESS)
    material.set_editor_property('blendable_location', unreal.BlendableLocation.BL_SCENE_COLOR_AFTER_TONEMAPPING)
    try:
        material.set_editor_property('float_precision_mode', unreal.MaterialFloatPrecisionMode.MFPM_FULL)
    except Exception as error:  # older property name
        unreal.log_warning(f'float precision: {error}')
    out = build(material)
    MEL.connect_material_property(out, '', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    MEL.recompile_material(material)
    EAL.save_asset(path)
    unreal.log(f'TRUTHTRACKS_LABEL_MATERIAL {path}')


def label_data(m):
    s = mask(m, scene_texture(m, unreal.SceneTextureId.PPI_CUSTOM_STENCIL, -900, 0), True, False, False, -600, 0)
    d = mask(m, scene_texture(m, unreal.SceneTextureId.PPI_SCENE_DEPTH, -900, 200), True, False, False, -600, 200)
    c = mask(m, scene_texture(m, unreal.SceneTextureId.PPI_CUSTOM_DEPTH, -900, 400), True, False, False, -600, 400)
    return append(m, append(m, s, d, -400, 100), c, -200, 200)


def offset(m, source, value, x, y):
    c = MEL.create_material_expression(m, unreal.MaterialExpressionConstant3Vector, x, y + 150)
    c.set_editor_property('constant', unreal.LinearColor(*value, 0.0))
    node = MEL.create_material_expression(m, unreal.MaterialExpressionAdd, x + 150, y)
    MEL.connect_material_expressions(source, '', node, 'A'); MEL.connect_material_expressions(c, '', node, 'B')
    return node


def normal(m):
    n = mask(m, scene_texture(m, unreal.SceneTextureId.PPI_WORLD_NORMAL, -600, 0), True, True, True, -400, 0)
    return offset(m, n, (1.0, 1.0, 1.0), -250, 0)


def velocity(m):
    v = mask(m, scene_texture(m, unreal.SceneTextureId.PPI_VELOCITY, -900, 0), True, True, False, -600, 0)
    zero = MEL.create_material_expression(m, unreal.MaterialExpressionConstant, -600, 200)
    zero.set_editor_property('r', 0.0)
    return offset(m, append(m, v, zero, -400, 100), (4.0, 4.0, 0.0), -250, 100)


if not EAL.does_directory_exist(FOLDER):
    EAL.make_directory(FOLDER)
make('M_TTLabel_label_data', label_data)
make('M_TTLabel_normal', normal)
make('M_TTLabel_velocity', velocity)
unreal.log('TRUTHTRACKS_LABEL_MATERIALS_AUTHORED')
