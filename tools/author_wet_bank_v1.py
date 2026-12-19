"""MIT. Author /Game/Materials/WetBankV1/M_WetBankV1 (run inside UnrealEditor-Cmd -run=pythonscript; runner
tools/run_author_wet_bank_v1.py).

Wet shore band for `inland_water_v3.wet_band` meshes (tools/prepare_inland_water_v3.py, native
Source/TruthTracks/TruthInlandWaterV3.cpp): a modulate-blend overlay draped a few cm above the shaped bank. Vertex colour
R = wetness (1 at the waterline, 0 at the band's landward edge); the landward edge is broken up by world-space value
noise (~0.6 m and ~2.5 m) so the wet line is irregular, and the darkening tends to the wet-soil ratio (~0.6 of the dry
albedo, Lobell & Asner 2002 range 0.5-0.7) at full wetness. Far away (footprint > ~1 m/px) the noise averages out.
A WPO slides each vertex toward the camera along its view ray (depth bias without moving it on screen). New asset; no
shared material is changed.
"""
import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
MATERIAL = '/Game/Materials/WetBankV1/M_WetBankV1'

PIXEL = r'''
// WetBankV1 (MIT). Returns the modulate multiplier (1 = unchanged ground).
#define WB_HASH(C) (float(((asuint(int((C).x)) * 1597334677u) ^ (asuint(int((C).y)) * 3812015801u)) * 2246822519u >> 8 & 0x00ffffffu) / 16777216.0)
#define WB_VN(Q, OUT) { float2 qi = floor(Q); float2 qf = frac(Q); qf = qf * qf * (3.0 - 2.0 * qf); \
    OUT = lerp(lerp(WB_HASH(qi), WB_HASH(qi + float2(1, 0)), qf.x), lerp(WB_HASH(qi + float2(0, 1)), WB_HASH(qi + float2(1, 1)), qf.x), qf.y); }
float2 P = WP.xy / 100.0;
float n1, n2;
WB_VN(P / 2.5, n1)
WB_VN(P / 0.6 + 17.0, n2)
float px = max(length(ddx(P)), length(ddy(P)));
float n = lerp(0.6 * n1 + 0.4 * n2, 0.5, saturate(px - 0.3));
float wet = saturate(Wet * 1.35 - 0.55 * (n - 0.5) * 2.0 - 0.1);
wet = smoothstep(0.0, 1.0, wet);
return lerp(1.0, Darken, wet);
'''
WPO = r'''
float3 toCam = CamPos - WP;
float dcm = length(toCam);
return toCam / max(dcm, 1.0) * (2.0 + dcm * 0.0008);
'''


def node(mat, kind, **props):
    n = EDIT.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
    for k, v in props.items():
        n.set_editor_property(k, v)
    return n


def connect(a, b, pin, out=''):
    assert EDIT.connect_material_expressions(a, out, b, pin), (a.get_name(), b.get_name(), pin, out)


def custom(mat, code, kind, sources):
    c = node(mat, 'Custom', output_type=kind, code=code, description='WetBankV1')
    inputs = []
    for name, _, _ in sources:
        item = unreal.CustomInput(); item.set_editor_property('input_name', name); inputs.append(item)
    c.set_editor_property('inputs', inputs)
    for name, source, out in sources:
        connect(source, c, name, out)
    return c


def author():
    mat = ASSETS.load_asset(MATERIAL) if ASSETS.does_asset_exist(MATERIAL) else None
    if not mat:
        folder, name = MATERIAL.rsplit('/', 1)
        mat = TOOLS.create_asset(name, folder, unreal.Material, unreal.MaterialFactoryNew())
    remaining = EDIT.get_num_material_expressions(mat)
    while remaining:
        EDIT.delete_all_material_expressions(mat)
        count = EDIT.get_num_material_expressions(mat); assert count < remaining; remaining = count
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MODULATE)
    mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_UNLIT)
    mat.set_editor_property('two_sided', False)
    mat.set_editor_property('max_world_position_offset_displacement', 200.)
    world = node(mat, 'WorldPosition')
    darken = node(mat, 'ScalarParameter', parameter_name='WetDarken', default_value=.6)
    wet = node(mat, 'VertexColor')
    pixel = custom(mat, PIXEL, unreal.CustomMaterialOutputType.CMOT_FLOAT1, [('WP', world, ''), ('Wet', wet, 'R'), ('Darken', darken, '')])
    wpo = custom(mat, WPO, unreal.CustomMaterialOutputType.CMOT_FLOAT3, [('WP', world, ''), ('CamPos', node(mat, 'CameraPositionWS'), '')])
    assert EDIT.connect_material_property(pixel, '', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    assert EDIT.connect_material_property(wpo, '', unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)
    EDIT.layout_material_expressions(mat)
    EDIT.recompile_material(mat)
    assert ASSETS.save_loaded_asset(mat)


author()
unreal.log('TRUTHTRACKS_WET_BANK_V1_AUTHORED')
