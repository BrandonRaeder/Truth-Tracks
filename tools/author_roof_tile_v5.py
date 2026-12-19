"""MIT. UE entry (buildings v5): author /Game/Buildings/RoofV5/M_RoofTileV5, the pitched-roof scan master.

M_RoofV2 projects roof scans on world X/Y. On a pitched roof that stretches the tile rows along the slope and turns them
diagonal on every roof that is not axis-aligned, which reads as striped moire from altitude. M_RoofTileV5 (new asset; the
shared M_RoofV2 is unchanged) keeps the same parameters (ColorTex, NormalTex, RoughTex, TileM, ColorMul) and:
  * projects in the roof plane from the face normal: U along the eaves (horizontal), V up the slope, metres / TileM
    (identical to the native roof UVs, so the tangent-space normal map is in the right frame); near-flat faces keep the
    world X/Y projection of M_RoofV2;
  * fades colour, roughness and normal with the pixel footprint (|ddx/ddy world position|, 4 cm -> 30 cm per pixel) to a
    mip-biased (+2, relative to the hardware mip, so it never aliases) sample and beyond ~25 cm/px to the scan's
    1x1 mean, so regular tile rows never beat into moire at distance.
roof7: roughness floor (RoughMin 0.6), far-roughness boost where the normal map fades (FarRoughMin 0.8), Specular 0.35,
albedo clamp (AlbedoMax 0.85) against the steep sun-facing sheen / glare.
Opt-in per roof via material_v2.master (tools/prepare_buildings_v5_placement.py); missing asset -> M_RoofV2 fallback.
Run: tools/run_author_roof_tile_v5.py (UnrealEditor-Cmd -run=pythonscript).
"""
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Buildings/RoofV5'
TEX = '/Game/Buildings/MaterialV2/Textures'

UV_CODE = r'''
float3 n = normalize(N);
float2 uv;
if (n.z > 0.985) {
    uv = W.xy / 100.0;                        // flat: world planar (as M_RoofV2)
} else {
    float3 along = normalize(float3(-n.y, n.x, 0.0));   // horizontal, parallel to the eaves
    float3 upS = cross(n, along);                        // up the slope, in the roof plane
    uv = float2(dot(W, along), -dot(W, upS)) / 100.0;
}
uv /= max(TileM, 0.05);
float fp = max(length(ddx(W)), length(ddy(W))) / 100.0;  // metres per pixel
float fade = saturate((fp - 0.04) / 0.21);
float fade2 = saturate((fp - 0.25) / 0.5);
return float4(uv, fade, fade2);
'''


def main():
    path = f'{BASE}/M_RoofTileV5'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)
    mat = TOOLS.create_asset('M_RoofTileV5', BASE, unreal.Material, unreal.MaterialFactoryNew())

    def node(kind, **kw):
        n = EDIT.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in kw.items():
            n.set_editor_property(k, v)
        return n

    def connect(a, ao, b, bi):
        EDIT.connect_material_expressions(a, ao, b, bi)

    tile = node('ScalarParameter', parameter_name='TileM', default_value=2.)
    custom = node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT4, description='RoofPlaneUV', code=UV_CODE)
    ins = []
    for nm in ('W', 'N', 'TileM'):
        it = unreal.CustomInput(); it.set_editor_property('input_name', nm); ins.append(it)
    custom.set_editor_property('inputs', ins)
    connect(node('WorldPosition'), '', custom, 'W'); connect(node('VertexNormalWS'), '', custom, 'N'); connect(tile, '', custom, 'TileM')
    uv = node('ComponentMask', r=True, g=True, b=False, a=False); connect(custom, '', uv, '')
    fade = node('ComponentMask', r=False, g=False, b=True, a=False); connect(custom, '', fade, '')
    fade2 = node('ComponentMask', r=False, g=False, b=False, a=True); connect(custom, '', fade2, '')
    white = unreal.load_object(None, '/Engine/EngineResources/DefaultTexture.DefaultTexture')
    flatn = unreal.load_object(None, '/Engine/EngineMaterials/FlatNormal.FlatNormal')
    rough_default = ASSETS.load_asset(f'{TEX}/T_Bricks034_roughness')

    def sample(name, tex, stype, mip=None, bias=None):
        s = node('TextureSampleParameter2D', parameter_name=name, texture=tex, sampler_type=stype)
        s.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_WRAP_WORLD_GROUP_SETTINGS)
        if mip is not None:  # absolute mip: only the 1x1 mean (cannot alias)
            s.set_editor_property('mip_value_mode', unreal.TextureMipValueMode.TMVM_MIP_LEVEL)
            s.set_editor_property('const_mip_value', mip)
        if bias is not None:  # relative to the hardware mip: always at least as blurred, never aliases
            s.set_editor_property('mip_value_mode', unreal.TextureMipValueMode.TMVM_MIP_BIAS)
            s.set_editor_property('const_mip_value', bias)
        connect(uv, '', s, 'UVs')
        return s
    color = sample('ColorTex', white, unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    color_far = sample('ColorTex', white, unreal.MaterialSamplerType.SAMPLERTYPE_COLOR, bias=2)
    color_mean = sample('ColorTex', white, unreal.MaterialSamplerType.SAMPLERTYPE_COLOR, 13)
    normal = sample('NormalTex', flatn, unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
    rough = sample('RoughTex', rough_default, unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_GRAYSCALE)
    rough_far = sample('RoughTex', rough_default, unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_GRAYSCALE, bias=2)

    def lerp(a, ao, b, bo, alpha):
        l = node('LinearInterpolate'); connect(a, ao, l, 'A'); connect(b, bo, l, 'B'); connect(alpha, '', l, 'Alpha'); return l
    col = lerp(lerp(color, 'RGB', color_far, 'RGB', fade), '', color_mean, 'RGB', fade2)
    mul = node('VectorParameter', parameter_name='ColorMul', default_value=unreal.LinearColor(1, 1, 1, 1))
    base = node('Multiply'); connect(col, '', base, 'A'); connect(mul, '', base, 'B')
    flat = node('Constant3Vector', constant=unreal.LinearColor(0, 0, 1, 1))
    nrm = lerp(normal, 'RGB', flat, '', fade)
    rgh = lerp(rough, 'R', rough_far, 'R', fade)
    # roof7 glare fix: scan roughness maps of glazed / dark tiles go down to ~0.4 and the faded (flat) far normal removes
    # the tile-scale facets, so a steep sun-facing plane became one mirror-like sheen. Floor the roughness (RoughMin),
    # give back the lost normal variance where the normal fades (Toksvig-style: towards >= FarRoughMin), lower the
    # dielectric F0 (Specular 0.35 = ~2.8 %, fired clay / slate) and clamp the imagery-scaled albedo (ColorMul can reach
    # 8 per channel) to a physical maximum so a lit plane never exceeds a bright white render.
    rmin = node('ScalarParameter', parameter_name='RoughMin', default_value=0.6)
    rfar = node('ScalarParameter', parameter_name='FarRoughMin', default_value=0.8)
    floor1 = node('Max'); connect(rgh, '', floor1, 'A'); connect(rmin, '', floor1, 'B')
    floor2 = node('Max'); connect(floor1, '', floor2, 'A'); connect(rfar, '', floor2, 'B')
    rgh2 = lerp(floor1, '', floor2, '', fade)
    spec = node('ScalarParameter', parameter_name='SpecularF0', default_value=0.35)
    amax = node('ScalarParameter', parameter_name='AlbedoMax', default_value=0.85)
    clamp = node('Min'); connect(base, '', clamp, 'A'); connect(amax, '', clamp, 'B')
    EDIT.connect_material_property(clamp, '', unreal.MaterialProperty.MP_BASE_COLOR)
    EDIT.connect_material_property(nrm, '', unreal.MaterialProperty.MP_NORMAL)
    EDIT.connect_material_property(rgh2, '', unreal.MaterialProperty.MP_ROUGHNESS)
    EDIT.connect_material_property(spec, '', unreal.MaterialProperty.MP_SPECULAR)
    EDIT.recompile_material(mat); ASSETS.save_loaded_asset(mat)
    unreal.log('TRUTHTRACKS_ROOF_TILE_V5_AUTHORED')


try:
    main()
except Exception:
    unreal.log_error('TRUTHTRACKS_ROOF_TILE_V5_FAILED ' + traceback.format_exc())
