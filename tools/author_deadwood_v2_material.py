"""MIT. UE entry: deadwood v2 decay / moss materials M_DeadwoodV2_<mesh> (one per deadwood_catalog_v2 mesh), read by
TruthDeadwood.cpp for schema-2 layers. Per-instance custom data: 0 moss cover (0-1), 1 decay stage (0 sound bark,
1 bark sloughing, 2 softened / mossy, 3 collapsed). The scan's own textures stay the base; decay weathers it toward a grey-
brown, exposes lighter wood where bark sloughs, darkens soft wet wood; moss (CC0 Moss001 scan, world-projected, mean-
normalised and tinted to a moss albedo) grows on upward faces in noise patches scaled by the moss value.
Run headless inside tools/ue_lock.py (tools/run_author_deadwood_v2_material.py)."""
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
A = unreal.EditorAssetLibrary; T = unreal.AssetToolsHelpers.get_asset_tools(); M = unreal.MaterialEditingLibrary
PREFIX = {'SM_dead_tree_trunk': 'dead_tree_trunk', 'SM_dead_tree_trunk_02': 'dead_tree_trunk_02', 'SM_tree_stump_01': 'tree_stump_01',
          'SM_tree_stump_02': 'tree_stump_02', 'SM_dry_branches_medium_01_a': 'dry_branches_medium_01',
          'SM_dry_branches_medium_01_b': 'dry_branches_medium_01', 'SM_dry_branches_medium_01_c': 'dry_branches_medium_01'}
HLSL = r'''
#define DW_H(C) frac(sin(dot(C, float2(127.1, 311.7))) * 43758.5453)
#define DW_VN(Q) lerp(lerp(DW_H(floor(Q)), DW_H(floor(Q) + float2(1, 0)), smoothstep(0, 1, frac(Q).x)), lerp(DW_H(floor(Q) + float2(0, 1)), DW_H(floor(Q) + float2(1, 1)), smoothstep(0, 1, frac(Q).x)), smoothstep(0, 1, frac(Q).y))
float3 b = Base; float lum = dot(b, float3(0.2126, 0.7152, 0.0722));
float2 q = Wp.xy / 100.0 + Wp.z / 170.0;
// decay: weathered grey-brown bark, sloughed patches of paler wood, softened wet wood darker
float3 weathered = lerp(b, lum * float3(1.0, 0.93, 0.82) * 0.9, saturate(Decay * 0.3));
float slough = smoothstep(0.55, 0.78, DW_VN(q * 2.3)) * saturate(Decay - 0.4) * (Decay > 2.5 ? 0.5 : 1.0);
float3 wood = lum * float3(1.3, 1.08, 0.8) * 1.25;
b = lerp(weathered, wood, slough) * (1.0 - 0.18 * saturate(Decay - 1.0));
// moss on upward faces, patchy
float up = saturate((normalize(N).z + 0.2) / 0.9);
float mm = smoothstep(0.42, 0.72, up * 0.75 + DW_VN(q * 3.1) * 0.5 - 0.12 + 0.25 * Moss) * Moss;
float3 mossC = MossTex / max(dot(MossTex, float3(0.2126, 0.7152, 0.0722)), 0.03) * float3(0.072, 0.088, 0.035);
b = lerp(b, mossC, saturate(mm * 1.2));
RoughOut = lerp(Rough, 0.92, saturate(mm + 0.2 * saturate(Decay - 1.0)));
return b;
'''


def tex(stem):
    for folder in ('/Game/Vegetation/Textures/', '/Game/Nature/Deadwood/'):
        p = folder + 'T_' + stem
        if A.does_asset_exist(p):
            return A.load_asset(p)
    raise RuntimeError('missing texture ' + stem)


try:
    cat = json.loads((ROOT / 'data/assets/deadwood_catalog_v2.json').read_text())
    moss = A.load_asset('/Game/Materials/SurfacesV3/T_Moss001_color'); assert moss
    done = 0
    for row in cat:
        mesh_name = row['mesh'].rsplit('/', 1)[1].split('.')[0]; prefix = PREFIX[mesh_name]
        path = f'/Game/Nature/Deadwood/M_DeadwoodV2_{mesh_name}'
        mat = A.load_asset(path) if A.does_asset_exist(path) else T.create_asset(f'M_DeadwoodV2_{mesh_name}', '/Game/Nature/Deadwood', unreal.Material, unreal.MaterialFactoryNew())
        M.delete_all_material_expressions(mat)
        M.set_material_usage(mat, unreal.MaterialUsage.MATUSAGE_NANITE); M.set_material_usage(mat, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)
        def node(kind, **p):
            n = M.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
            for k, v in p.items():
                n.set_editor_property(k, v)
            return n
        diff = node('TextureSample', texture=tex(f'{prefix}_diff_2k'))
        nor = node('TextureSample', texture=tex(f'{prefix}_nor_gl_2k'), sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        rgh = node('TextureSample', texture=tex(f'{prefix}_rough_2k'), sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        wp = node('WorldPosition'); wxy = node('ComponentMask', r=True, g=True, b=False, a=False); M.connect_material_expressions(wp, '', wxy, '')
        div = node('Divide'); M.connect_material_expressions(wxy, '', div, 'A'); M.connect_material_expressions(node('Constant', r=55.), '', div, 'B')
        mtex = node('TextureSample', texture=moss); M.connect_material_expressions(div, '', mtex, 'UVs')
        custom = node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, code=HLSL, description='DeadwoodV2')
        ins = []
        for nm in ('Base', 'Rough', 'MossTex', 'N', 'Wp', 'Moss', 'Decay'):
            it = unreal.CustomInput(); it.set_editor_property('input_name', nm); ins.append(it)
        custom.set_editor_property('inputs', ins)
        out = unreal.CustomOutput(); out.set_editor_property('output_name', 'RoughOut'); out.set_editor_property('output_type', unreal.CustomMaterialOutputType.CMOT_FLOAT1)
        custom.set_editor_property('additional_outputs', [out])
        for src, pin, o in ((diff, 'Base', 'RGB'), (rgh, 'Rough', 'R'), (mtex, 'MossTex', 'RGB'), (node('VertexNormalWS'), 'N', ''), (wp, 'Wp', ''),
                            (node('PerInstanceCustomData', data_index=0), 'Moss', ''), (node('PerInstanceCustomData', data_index=1), 'Decay', '')):
            assert M.connect_material_expressions(src, o, custom, pin), pin
        assert M.connect_material_property(custom, '', unreal.MaterialProperty.MP_BASE_COLOR)
        assert M.connect_material_property(custom, 'RoughOut', unreal.MaterialProperty.MP_ROUGHNESS)
        assert M.connect_material_property(nor, 'RGB', unreal.MaterialProperty.MP_NORMAL)
        M.layout_material_expressions(mat); M.recompile_material(mat); assert A.save_loaded_asset(mat); done += 1
    unreal.log(f'TRUTHTRACKS_DEADWOOD_V2_MATERIALS {done}')
except Exception:
    unreal.log_error('TRUTHTRACKS_DEADWOOD_V2_MATERIALS_FAILED ' + traceback.format_exc())
