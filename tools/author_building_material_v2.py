"""MIT. UE entry: import needed regional building textures and author M_WallV2 / M_RoofV2 masters.

Walls sample UV0 (metres along wall, metres up); roofs use world-planar XY so they ignore roof UVs.
Run: UnrealEditor-Cmd TruthTracks.uproject -run=pythonscript -script=tools/author_building_material_v2.py -NullRHI
"""
import json
import sys
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()); sys.path.insert(0, str(ROOT / 'tools'))
ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Buildings/MaterialV2'


def master(name, planar):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)  # masters are recreated with their instances' parents set at runtime (MIDs only)
    mat = TOOLS.create_asset(name, BASE, unreal.Material, unreal.MaterialFactoryNew())

    def node(kind, **kw):
        n = EDIT.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in kw.items():
            n.set_editor_property(k, v)
        return n
    if planar:
        world = node('WorldPosition'); xy = node('ComponentMask', r=True, g=True, b=False, a=False)
        EDIT.connect_material_expressions(world, '', xy, '')
        metres = node('Divide'); EDIT.connect_material_expressions(xy, '', metres, 'A'); EDIT.connect_material_expressions(node('Constant', r=100.), '', metres, 'B')
        coords = metres
    else:
        coords = node('TextureCoordinate')
    tile = node('ScalarParameter', parameter_name='TileM', default_value=2.)
    uv = node('Divide'); EDIT.connect_material_expressions(coords, '', uv, 'A'); EDIT.connect_material_expressions(tile, '', uv, 'B')
    color = node('TextureSampleParameter2D', parameter_name='ColorTex', texture=unreal.load_object(None, '/Engine/EngineResources/DefaultTexture.DefaultTexture'))
    normal = node('TextureSampleParameter2D', parameter_name='NormalTex', texture=unreal.load_object(None, '/Engine/EngineMaterials/FlatNormal.FlatNormal'),
                  sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
    rough = node('TextureSampleParameter2D', parameter_name='RoughTex', texture=ASSETS.load_asset(f'{BASE}/Textures/T_Bricks034_roughness'),
                 sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_GRAYSCALE)
    for t in (color, normal, rough):
        t.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_WRAP_WORLD_GROUP_SETTINGS)
        EDIT.connect_material_expressions(uv, '', t, 'UVs')
    mul = node('VectorParameter', parameter_name='ColorMul', default_value=unreal.LinearColor(1, 1, 1, 1))
    base = node('Multiply'); EDIT.connect_material_expressions(color, 'RGB', base, 'A'); EDIT.connect_material_expressions(mul, '', base, 'B')
    rough_out = rough
    if not planar:  # context facades: procedural window grid on UV1 (x = bays, y = floors), per-bay seeded variation
        win = node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT4, description='WindowGrid', code=r'''
// Per-building style from a ~18 m world cell (context buildings are merged per role, so no object id): window
// proportions, ground-floor shopfront, frame tone and glass family vary between buildings, not between bays.
float2 sc = floor(WorldXY / 1800.0);
uint hs = asuint(int(sc.x)) * 2654435761u ^ asuint(int(sc.y)) * 2246822519u; hs ^= hs >> 13; hs *= 3266489917u; hs ^= hs >> 16;
float s0 = float(hs & 255u) / 255.0, s1 = float((hs >> 8) & 255u) / 255.0, s2 = float((hs >> 16) & 255u) / 255.0, s3 = float((hs >> 24) & 255u) / 255.0;
if (Curtain > 0.5) {
    // Typology v1 context curtain wall (glass role): two panes per bay, per-building glass family, spandrel band,
    // mullion colour; near-mirror vision glass (Lumen reflections), opaque coated spandrels.
    float2 pc = BayFloor * float2(2.0, 1.0); float2 pf = frac(pc);
    uint ph = asuint(int(floor(pc.x))) * 1597334677u ^ asuint(int(floor(pc.y))) * 3812015801u ^ hs; ph ^= ph >> 15; ph *= 2246822519u; ph ^= ph >> 13;
    float pr = float(ph & 1023u) / 1023.0;
    float spand = s1 < 0.35 ? 0.0 : lerp(0.22, 0.38, s0);
    float3 tintA = lerp(float3(0.025, 0.045, 0.07), float3(0.035, 0.06, 0.055), step(0.5, s3));    // blue / green low-e
    float3 tintB = lerp(float3(0.05, 0.04, 0.03), float3(0.11, 0.12, 0.125), step(0.5, s0));        // bronze / silver mirror
    float3 vis = lerp(tintA, tintB, step(0.72, s2)) * (0.85 + 0.3 * pr);
    float3 spc = s2 < 0.4 ? float3(0.45, 0.45, 0.43) : (s2 < 0.7 ? float3(0.05, 0.055, 0.06) : vis * 2.5);
    float3 mul = s3 < 0.5 ? float3(0.45, 0.46, 0.47) : float3(0.03, 0.03, 0.03);
    float sp = step(pf.y, spand);
    float mull = saturate(step(pf.x, 0.03) + step(0.97, pf.x) + step(pf.y, 0.02) + step(0.98, pf.y));
    float3 cc = lerp(lerp(vis, spc, sp), mul, mull);
    return float4(cc, lerp(lerp(0.05, 0.35, sp), 0.4, mull));
}
float2 cell = floor(BayFloor); float2 f = frac(BayFloor);
uint h = asuint(int(cell.x)) * 1597334677u ^ asuint(int(cell.y)) * 3812015801u ^ hs; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
float r0 = float(h & 1023u) / 1023.0, r1 = float((h >> 10) & 1023u) / 1023.0;
float halfW = lerp(0.2, 0.36, s0), y0 = lerp(0.18, 0.3, s1), y1 = lerp(0.78, 0.9, s1 * 0.5 + s0 * 0.5);
bool shop = cell.y < 0.5 && s2 > 0.55;                                   // retail ground floor: wide, tall glazing
if (shop) { halfW = 0.46; y0 = 0.06; y1 = 0.9; }
float inX = step(0.5 - halfW, f.x) * step(f.x, 0.5 + halfW), inY = step(y0, f.y) * step(f.y, y1);
float mask = inX * inY * Enabled;
float3 glassA = lerp(float3(0.02, 0.03, 0.04), float3(0.06, 0.07, 0.075), r0);        // clear/tinted
float3 glassB = lerp(float3(0.03, 0.045, 0.05), float3(0.05, 0.065, 0.06), r0);       // green-grey low-e
float3 glass = lerp(glassA, glassB, step(0.6, s3));
float blind = step(0.7, r1) * step(f.y, y1) * step(y0 + (1.0 - r1) * (y1 - y0) * 1.3, f.y) * (shop ? 0.0 : 1.0);
glass = lerp(glass, lerp(float3(0.55, 0.52, 0.47), float3(0.42, 0.36, 0.3), s3), blind);
float fw = 0.035;
float frame = saturate((step(0.5 - halfW - fw, f.x) * step(f.x, 0.5 + halfW + fw) * step(y0 - fw, f.y) * step(f.y, y1 + fw)) - inX * inY);
float sill = step(y0 - 0.06, f.y) * step(f.y, y0 - fw) * step(0.5 - halfW - 0.05, f.x) * step(f.x, 0.5 + halfW + 0.05) * (shop ? 0.0 : 1.0);
float3 frameCol = lerp(Wall * 0.7, lerp(float3(0.75, 0.75, 0.72), float3(0.08, 0.08, 0.08), step(0.5, s2)), 0.6);
float3 c = lerp(Wall, glass, mask);
c = lerp(c, frameCol, frame * Enabled);
c = lerp(c, Wall * 1.15, sill * Enabled * 0.6);
return float4(c, lerp(Rough, 0.08, mask * (1.0 - blind)));''')
        ins = []
        for nm in ('BayFloor', 'Wall', 'Rough', 'Enabled', 'WorldXY', 'Curtain'):
            it = unreal.CustomInput(); it.set_editor_property('input_name', nm); ins.append(it)
        win.set_editor_property('inputs', ins)
        uv1 = node('TextureCoordinate', coordinate_index=1)
        EDIT.connect_material_expressions(uv1, '', win, 'BayFloor'); EDIT.connect_material_expressions(base, '', win, 'Wall')
        EDIT.connect_material_expressions(rough, 'R', win, 'Rough')
        EDIT.connect_material_expressions(node('ScalarParameter', parameter_name='ContextWindows', default_value=0.), '', win, 'Enabled')
        wpos = node('WorldPosition'); wxy = node('ComponentMask', r=True, g=True, b=False, a=False)
        EDIT.connect_material_expressions(wpos, '', wxy, ''); EDIT.connect_material_expressions(wxy, '', win, 'WorldXY')
        EDIT.connect_material_expressions(node('ScalarParameter', parameter_name='ContextCurtain', default_value=0.), '', win, 'Curtain')  # typology v1
        rgb = node('ComponentMask', r=True, g=True, b=True, a=False); EDIT.connect_material_expressions(win, '', rgb, '')
        alpha = node('ComponentMask', r=False, g=False, b=False, a=True); EDIT.connect_material_expressions(win, '', alpha, '')
        base, rough_out = rgb, alpha
    EDIT.connect_material_property(base, '', unreal.MaterialProperty.MP_BASE_COLOR)
    if planar:  # world-projected normal on pitched roofs: soften to avoid wrong-axis bump
        flat = node('Constant3Vector', constant=unreal.LinearColor(0, 0, 1, 1)); soft = node('LinearInterpolate')
        EDIT.connect_material_expressions(flat, '', soft, 'A'); EDIT.connect_material_expressions(normal, 'RGB', soft, 'B')
        EDIT.connect_material_expressions(node('Constant', r=.5), '', soft, 'Alpha')
        EDIT.connect_material_property(soft, '', unreal.MaterialProperty.MP_NORMAL)
    else:
        EDIT.connect_material_property(normal, 'RGB', unreal.MaterialProperty.MP_NORMAL)
    EDIT.connect_material_property(rough_out, '' if rough_out is not rough else 'R', unreal.MaterialProperty.MP_ROUGHNESS)
    mat.set_editor_property('used_with_instanced_static_meshes', True)
    EDIT.recompile_material(mat); ASSETS.save_loaded_asset(mat)
    return mat


try:
    import ground_class_material as gcm
    gcm.TEXTURES = f'{BASE}/Textures'
    needed = json.loads((ROOT / 'data/assets/buildings_v2/ue_needed_assets.json').read_text())
    gl = set(needed.get('normal_gl', []))
    count = 0
    for asset, files in needed['files'].items():
        for kind in ('color', 'normal', 'roughness'):
            if kind in files:
                gcm.import_texture(files[kind], gcm.package_name(asset, kind), kind, asset in gl); count += 1
    master('M_WallV2', planar=False); master('M_RoofV2', planar=True)
    unreal.log(f'TRUTHTRACKS_BUILDING_V2_AUTHORED textures={count}')
except Exception:
    unreal.log_error('TRUTHTRACKS_BUILDING_V2_FAILED ' + traceback.format_exc())
