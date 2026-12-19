"""MIT. GroundClassV3 material: imagery-driven soft surface classes rendered with CC0 PBR sets.

Run inside Unreal's Python (UnrealEditor-Cmd -run=pythonscript). Lengths in cm in shaders.
Near the camera every class shows its own scanned albedo/normal/roughness, calibrated to a
target albedo and nudged toward the regional colour of a clean low-pass aerial tint; far away
the colour converges on that tint. Raw aerial pixels are never magnified as close-up albedo.
"""
import json
from pathlib import Path

import unreal
import veg_canopy_v1 as vc


def veg_hlsl(code):
    """Insert the shared vegetation canopy block (tools/veg_canopy_v1.py): noise helpers after GC_HASH, block before bumps."""
    anchor = code.index(chr(10), code.index('#define GC_HASH')) + 1
    code = code[:anchor] + vc.hlsl_prologue() + code[anchor:]
    assert '// @@VEG_CANOPY@@' in code
    return code.replace('// @@VEG_CANOPY@@', vc.hlsl())

ROOT = Path(unreal.Paths.project_dir())
ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
MATERIAL = '/Game/Materials/GroundClassV3/M_GroundClassV3'
TEXTURES = '/Game/Materials/SurfacesV3'
CLASSES = ['grass', 'dry_grass', 'forest_floor', 'soil', 'sand', 'rock', 'snow_ice', 'gravel', 'asphalt', 'concrete', 'paving', 'mud_wetland', 'crop_green', 'crop_bare', 'pasture', 'special']
DEFAULT_ROLE = {'grass': 'grass', 'dry_grass': 'grass', 'forest_floor': 'forest_leaf', 'soil': 'soil', 'sand': 'sand', 'rock': 'rock',
                'snow_ice': 'snow', 'gravel': 'gravel', 'asphalt': 'asphalt', 'concrete': 'concrete', 'paving': 'concrete', 'mud_wetland': 'soil',
                'crop_green': 'grass', 'crop_bare': 'soil', 'pasture': 'grass', 'special': 'soil'}


def package_name(asset_id, kind):
    safe = ''.join(c if c.isalnum() else '_' for c in asset_id)
    return f'T_{safe}_{kind}'


def import_texture(path, name, kind, normal_gl=False):
    asset_path = TEXTURES + '/' + name
    texture = ASSETS.load_asset(asset_path) if ASSETS.does_asset_exist(asset_path) else None
    if not texture:
        task = unreal.AssetImportTask()
        task.filename = str(ROOT / path); task.destination_path = TEXTURES; task.destination_name = name
        task.automated = True; task.save = True; task.replace_existing = True
        TOOLS.import_asset_tasks([task]); texture = ASSETS.load_asset(asset_path)
    assert texture, 'Texture import failed: ' + asset_path
    texture.set_editor_property('srgb', kind == 'color')
    settings = texture.get_editor_property('source_color_settings')
    settings.set_editor_property('encoding_override', unreal.TextureSourceEncoding.TSE_S_RGB if kind == 'color' else unreal.TextureSourceEncoding.TSE_LINEAR)
    texture.set_editor_property('source_color_settings', settings)
    texture.set_editor_property('compression_settings', {'color': unreal.TextureCompressionSettings.TC_DEFAULT,
        'normal': unreal.TextureCompressionSettings.TC_NORMALMAP, 'roughness': unreal.TextureCompressionSettings.TC_GRAYSCALE}[kind])
    if kind == 'normal':
        texture.set_editor_property('flip_green_channel', bool(normal_gl))  # store DirectX convention
    texture.set_editor_property('max_texture_size', 4096)
    assert ASSETS.save_loaded_asset(texture)
    return asset_path + '.' + name


def import_library(library_file):
    """Import every library asset's colour/normal/roughness; returns {asset_id: {kind: object path}}."""
    library = json.loads((ROOT / library_file).read_text(encoding='utf-8'))
    imported = {}
    for asset_id, spec in library['assets'].items():
        files = spec['files']; gl = str(spec.get('normal_convention', 'dx')).lower() in ('gl', 'opengl')
        if not all(k in files for k in ('color', 'normal', 'roughness')):
            continue
        imported[asset_id] = {kind: import_texture(files[kind]['path'], package_name(asset_id, kind), kind, gl) for kind in ('color', 'normal', 'roughness')}
    return imported


FF_ARRAY = '/Game/Materials/ForestFloorV1/T_ForestFloorV1_Array'


def ensure_ff_array():
    """Import the forest floor v1 slices (data/assets/forest_floor_v1/array_v1.json) and build the Texture2DArray."""
    manifest = json.loads((ROOT / 'data/assets/forest_floor_v1/array_v1.json').read_text(encoding='utf-8'))
    folder = '/Game/Materials/ForestFloorV1'; slices = []
    for row in manifest['slices']:
        name = 'T_FFV1_' + Path(row['file']).stem
        path = folder + '/' + name
        # always re-import: the slices follow data/assets/forest_floor_v1 (rebuilt by tools/build_forest_floor_array_v1.py)
        task = unreal.AssetImportTask(); task.filename = str(ROOT / row['file']); task.destination_path = folder; task.destination_name = name
        task.automated = True; task.save = True; task.replace_existing = True
        TOOLS.import_asset_tasks([task]); tex = ASSETS.load_asset(path)
        assert tex, 'slice import failed ' + path
        tex.set_editor_property('srgb', False)
        tex.set_editor_property('compression_settings', unreal.TextureCompressionSettings.TC_BC7)
        assert ASSETS.save_loaded_asset(tex); slices.append(tex)
    for tex in slices:   # finish every slice's platform data before the array copies it
        tex.update_resource() if hasattr(tex, 'update_resource') else None
    arr = ASSETS.load_asset(FF_ARRAY) if ASSETS.does_asset_exist(FF_ARRAY) else None
    if not arr:
        arr = TOOLS.create_asset('T_ForestFloorV1_Array', folder, unreal.Texture2DArray, None)
    arr.set_editor_property('source_textures', [])
    arr.set_editor_property('srgb', False)
    arr.set_editor_property('compression_settings', unreal.TextureCompressionSettings.TC_BC7)
    arr.set_editor_property('source_textures', slices)   # PostEditChange rebuilds the array source from the slices
    assert ASSETS.save_loaded_asset(arr)
    unreal.log(f'TRUTHTRACKS_FOREST_FLOOR_V1_ARRAY slices={len(slices)} size={manifest["size"]}')
    return arr


class Graph:
    def __init__(self, path):
        self.mat = ASSETS.load_asset(path) if ASSETS.does_asset_exist(path) else None
        if not self.mat:
            folder, name = path.rsplit('/', 1)
            self.mat = TOOLS.create_asset(name, folder, unreal.Material, unreal.MaterialFactoryNew())
        remaining = EDIT.get_num_material_expressions(self.mat)
        while remaining:
            EDIT.delete_all_material_expressions(self.mat)
            count = EDIT.get_num_material_expressions(self.mat); assert count < remaining; remaining = count

    def node(self, kind, **props):
        n = EDIT.create_material_expression(self.mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in props.items():
            n.set_editor_property(k, v)
        return n

    def connect(self, a, b, pin, out=''):
        assert EDIT.connect_material_expressions(a, out, b, pin), (a.get_name(), b.get_name(), pin, out)

    def vector(self, name, value):
        return self.node('VectorParameter', parameter_name=name, default_value=unreal.LinearColor(*value))

    def scalar(self, name, value):
        return self.node('ScalarParameter', parameter_name=name, default_value=value)


HLSL = r'''
// ---- GroundClassV3 (MIT). Inputs: UVm (world metres xy), Dist (cm), W0..W3, Aux (row angle/field id/state/row strength), Tint, C*Color/Normal/Rough, C*Tile (cm), C*Mean, C*Scale, Sn* (seasons v1 MPC).
float2 P = UVm;
float2 dPx = ddx(P), dPy = ddy(P);
// Smooth value noise with an integer lattice hash (sin-based hashes band diagonally at large coordinates).
#define GC_HASH(C, SEED) (float((((asuint(int((C).x)) * 1597334677u) ^ (asuint(int((C).y)) * 3812015801u) ^ SEED) * 2246822519u >> 8) & 0x00ffffffu) / 16777216.0)
float2 q = P / 17.0; float2 i0 = floor(q); float2 f0 = frac(q); f0 = f0 * f0 * (3.0 - 2.0 * f0);
float noise = lerp(lerp(GC_HASH(i0, 11u), GC_HASH(i0 + float2(1, 0), 11u), f0.x), lerp(GC_HASH(i0 + float2(0, 1), 11u), GC_HASH(i0 + float2(1, 1), 11u), f0.x), f0.y);
float2 q2 = P / 83.0; float2 i2 = floor(q2); float2 f2 = frac(q2); f2 = f2 * f2 * (3.0 - 2.0 * f2);
float noise2 = lerp(lerp(GC_HASH(i2, 977u), GC_HASH(i2 + float2(1, 0), 977u), f2.x), lerp(GC_HASH(i2 + float2(0, 1), 977u), GC_HASH(i2 + float2(1, 1), 977u), f2.x), f2.y);
float footprint = max(max(length(dPx), length(dPy)), 1e-4); // metres per pixel
// Anisotropic footprint: the pixel's ground parallelogram (dPx, dPy) has area |det|; area / major axis = its minor axis,
// the finest ground detail the pixel resolves. An eye-level view resolves centimetres across the view but metres along
// it: a nadir photo (or the tint, a resampled photo) magnified across the view smears into streaks along it.
float fpMin = clamp(abs(dPx.x * dPy.y - dPx.y * dPy.x) / footprint, 1e-5, footprint);
float grazing = smoothstep(2.5, 6.0, footprint / fpMin); // 1 = strongly stretched footprint (grazing / side-on)
// Coarse rasters (calibrated tint, 10 m photo) magnified by 10-100x: bilinear is only C0, so every texel prints a
// diamond/cross crease. Clamped Catmull-Rom (9 bilinear taps): C1, interpolating (each texel keeps its value, so the
// colour at the source resolution is unchanged), no ringing (clamped to the 2x2 texel neighbourhood). LVL = mip level
// (TSZ = that level's size). OUT = float4.
#define GC_CATMULL(T, UV, TSZ, LVL, OUT) {     float2 crP = (UV) * (TSZ); float2 crT1 = floor(crP - 0.5) + 0.5; float2 crF = crP - crT1;     float2 crW0 = crF * (-0.5 + crF * (1.0 - 0.5 * crF)), crW1 = 1.0 + crF * crF * (-2.5 + 1.5 * crF);     float2 crW2 = crF * (0.5 + crF * (2.0 - 1.5 * crF)), crW3 = crF * crF * (-0.5 + 0.5 * crF);     float2 crW12 = crW1 + crW2; float2 crT12 = (crT1 + crW2 / crW12) / (TSZ); float2 crT0 = (crT1 - 1.0) / (TSZ), crT3 = (crT1 + 2.0) / (TSZ);     OUT = (T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(crT0.x, crT0.y), LVL) * crW0.x + T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(crT12.x, crT0.y), LVL) * crW12.x + T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(crT3.x, crT0.y), LVL) * crW3.x) * crW0.y         + (T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(crT0.x, crT12.y), LVL) * crW0.x + T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(crT12.x, crT12.y), LVL) * crW12.x + T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(crT3.x, crT12.y), LVL) * crW3.x) * crW12.y         + (T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(crT0.x, crT3.y), LVL) * crW0.x + T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(crT12.x, crT3.y), LVL) * crW12.x + T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(crT3.x, crT3.y), LVL) * crW3.x) * crW3.y;     float4 crA = T.SampleLevel(View.MaterialTextureBilinearClampedSampler, crT1 / (TSZ), LVL), crB = T.SampleLevel(View.MaterialTextureBilinearClampedSampler, (crT1 + float2(1, 0)) / (TSZ), LVL);     float4 crC = T.SampleLevel(View.MaterialTextureBilinearClampedSampler, (crT1 + float2(0, 1)) / (TSZ), LVL), crD = T.SampleLevel(View.MaterialTextureBilinearClampedSampler, (crT1 + 1.0) / (TSZ), LVL);     OUT = clamp(OUT, min(min(crA, crB), min(crC, crD)), max(max(crA, crB), max(crC, crD))); }
// Calibrated tint: Catmull-Rom while magnified, ordinary trilinear once minified (no aliasing far away).
float3 Tint; float Tint_A;
{
    uint ctW, ctH; CTint.GetDimensions(ctW, ctH); float2 ctSz = float2(max(ctW, 1u), max(ctH, 1u));
    float2 ctDx = ddx(ClassUV), ctDy = ddy(ClassUV);
    float ctLod = 0.5 * log2(max(max(dot(ctDx * ctSz, ctDx * ctSz), dot(ctDy * ctSz, ctDy * ctSz)), 1e-8));
    float4 ctS = CTint.SampleGrad(View.MaterialTextureBilinearClampedSampler, ClassUV, ctDx, ctDy);
    BRANCH if (ctLod < 1.0) {
        float4 ctC; GC_CATMULL(CTint, ClassUV, ctSz, 0, ctC)
        ctS = lerp(ctC, ctS, saturate(ctLod));
    }
    Tint = ctS.rgb; Tint_A = ctS.a;
}
// Class weights: B-spline bicubic + noise-warped coordinates so coarse (10 m) class cells never show square edges.
float2 qa = P / 6.0; float2 ia = floor(qa); float2 fa = frac(qa); fa = fa * fa * (3.0 - 2.0 * fa);
float2 warpA = float2(lerp(lerp(GC_HASH(ia, 3u), GC_HASH(ia + float2(1, 0), 3u), fa.x), lerp(GC_HASH(ia + float2(0, 1), 3u), GC_HASH(ia + float2(1, 1), 3u), fa.x), fa.y),
                      lerp(lerp(GC_HASH(ia, 7u), GC_HASH(ia + float2(1, 0), 7u), fa.x), lerp(GC_HASH(ia + float2(0, 1), 7u), GC_HASH(ia + float2(1, 1), 7u), fa.x), fa.y)) - 0.5;
float2 warpB = float2(noise, noise2) - 0.5;
float2 wuv = ClassUV + (warpA * 1.6 + warpB * 4.0) / max(ClassSizeCm / 100.0, 1.0);
uint gtw, gth; CW0.GetDimensions(gtw, gth); float2 gts = float2(max(gtw, 1u), max(gth, 1u));
float2 gst = wuv * gts - 0.5; float2 gi = floor(gst); float2 gf = gst - gi;
float2 gf2 = gf * gf, gf3 = gf2 * gf;
float2 bw0 = (-gf3 + 3.0 * gf2 - 3.0 * gf + 1.0) / 6.0, bw1 = (3.0 * gf3 - 6.0 * gf2 + 4.0) / 6.0, bw2 = (-3.0 * gf3 + 3.0 * gf2 + 3.0 * gf + 1.0) / 6.0, bw3 = gf3 / 6.0;
float2 bs0 = bw0 + bw1, bs1 = bw2 + bw3;
float2 bh0 = (gi - 0.5 + bw1 / bs0) / gts, bh1 = (gi + 1.5 + bw3 / bs1) / gts;
#define GC_BICUBIC(T) (bs0.y * (bs0.x * T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(bh0.x, bh0.y), 0) + bs1.x * T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(bh1.x, bh0.y), 0)) + bs1.y * (bs0.x * T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(bh0.x, bh1.y), 0) + bs1.x * T.SampleLevel(View.MaterialTextureBilinearClampedSampler, float2(bh1.x, bh1.y), 0)))
float4 W0 = GC_BICUBIC(CW0), W1 = GC_BICUBIC(CW1), W2 = GC_BICUBIC(CW2), W3 = GC_BICUBIC(CW3);
float4 Aux = CAux.SampleLevel(View.MaterialTextureBilinearClampedSampler, ClassUV, 0); // rows need the unwarped field angle/id
// Grazing views: the tint's own sub-~6 m band (a resampled photo: stains, tyre marks, blurred markings, car shadows) is
// magnified across the view and stretched along it, like the photo. Where the footprint is strongly anisotropic and finer
// than a tint texel, colour comes from the tint's ~6 m mip (linear-light box mips: the same low-frequency colour seen from
// altitude) and the class scans carry the detail. Never across a class edge (class mix at +-3 m must match the pixel's)
// or a hue edge (painted surface, verge beside paving): only the luminance mottling inside one surface is low-passed.
{
    uint ltW, ltH, ltN; CTint.GetDimensions(0u, ltW, ltH, ltN);
    float ltTexel = ClassSizeCm.x / 100.0 / max(ltW, 1u);
    uint ltLvl = (uint)clamp(round(log2(6.0 / max(ltTexel, 0.05))), 0.0, float(max(ltN, 1u) - 1u));
    float lowW = 0.0 * grazing * (1.0 - smoothstep(0.1, 0.35, fpMin / ltTexel)) * step(0.5, float(ltLvl)); // off: the colour is the tint at every distance and angle (no footprint switch)
    BRANCH if (lowW > 0.001) {
        uint lw, lh, ln; CTint.GetDimensions(ltLvl, lw, lh, ln);
        float4 lo; GC_CATMULL(CTint, ClassUV, float2(max(lw, 1u), max(lh, 1u)), ltLvl, lo)
        float2 o = 3.0 / max(ClassSizeCm / 100.0, 1.0);
        float4 n0 = 0, n1 = 0, n2 = 0, n3 = 0;
        [unroll] for (int t = 0; t < 4; ++t) {
            float2 uvT = ClassUV + o * float2((t & 1) != 0 ? 1.0 : -1.0, (t & 2) != 0 ? 1.0 : -1.0);
            n0 += CW0.SampleLevel(View.MaterialTextureBilinearClampedSampler, uvT, 0); n1 += CW1.SampleLevel(View.MaterialTextureBilinearClampedSampler, uvT, 0);
            n2 += CW2.SampleLevel(View.MaterialTextureBilinearClampedSampler, uvT, 0); n3 += CW3.SampleLevel(View.MaterialTextureBilinearClampedSampler, uvT, 0);
        }
        float sP = max(dot(W0 + W1 + W2 + W3, 1.0), 1e-4), sN = max(dot(n0 + n1 + n2 + n3, 1.0), 1e-4);
        float purity = dot(min(W0 / sP, n0 / sN) + min(W1 / sP, n1 / sN) + min(W2 / sP, n2 / sN) + min(W3 / sP, n3 / sN), 1.0);
        float3 W3l = float3(0.2126, 0.7152, 0.0722);
        float hueEdge = length(Tint / max(dot(Tint, W3l), 1e-3) - lo.rgb / max(dot(lo.rgb, W3l), 1e-3));
        Tint = lerp(Tint, lo.rgb, lowW * smoothstep(0.8, 0.95, purity) * (1.0 - smoothstep(0.08, 0.2, hueEdge)));
    }
}
// Street surfaces v2.1: paved ground is never green. 0.6 m imagery puts tree-canopy / lawn bleed and green-lit shade into the
// tint of plazas and forecourts; where the pixel is confidently paved (asphalt + concrete + paving >= 60-90 % of the class
// mix) green is capped at 1.02 x the brighter of red / blue, luminance kept (like the tint's blue-cast guard).
{
    float pvS = max(dot(W0 + W1 + W2 + W3, 1.0), 1e-4);
    float pvW = smoothstep(0.6, 0.9, (W2.x + W2.y + W2.z) / pvS);
    float3 pvL = float3(0.2126, 0.7152, 0.0722);
    float3 pvC = Tint; pvC.g = min(pvC.g, 1.02 * max(pvC.r, pvC.b));
    pvC *= dot(Tint, pvL) / max(dot(pvC, pvL), 1e-5);
    Tint = lerp(Tint, pvC, pvW);
}
// Seasons v1 (tools/seasons_v1.py, TruthSeasons.cpp; MPC_SeasonsV1, SnGrass.w = 0 = off): the tint is the imagery's
// acquisition season. Vegetation classes move from that state to the render date's: grass / dry grass / pasture by the
// greenness delta (per-pixel photo greenness shifted toward dormant straw or green, luminance kept relative), crop
// classes to the crop-calendar stage colour (bare, emergence, green, ripe, stubble), the forest-floor class (deciduous
// canopy seen from above) toward autumn colour or leafless branches / litter. Other classes keep the photo colour.
BRANCH if (SnGrass.w > 0.5) {
    float snS = max(dot(W0 + W1 + W2 + W3, 1.0), 1e-4);
    float3 snL = float3(0.2126, 0.7152, 0.0722);
    float snLum = max(dot(Tint, snL), 1e-4);
    float snWG = saturate((W0.x + W0.y + W3.z) / snS), snW12 = saturate(W3.x / snS), snW13 = saturate(W3.y / snS), snWC = saturate(W0.z / snS);
    float3 snT = Tint;
    float gx = saturate((2.0 * snT.g - snT.r - snT.b) / max(snT.r + snT.g + snT.b, 1e-4) / 0.3);
    float gt = saturate(gx + SnGrass.x);
    float3 gSrc = lerp(SnDormant.rgb, SnGreen.rgb, gx), gDst = lerp(SnDormant.rgb, SnGreen.rgb, gt);
    float3 snC = gDst * clamp(snLum / max(dot(gSrc, snL), 1e-4), 0.5, 2.0);
    Tint = lerp(Tint, snC, snWG * saturate(abs(gt - gx) * 3.0));
    Tint = lerp(Tint, SnCropA.rgb * clamp(snLum / max(SnCropL.x, 1e-4), 0.5, 2.0), snW12 * SnCropA.a);
    Tint = lerp(Tint, SnCropB.rgb * clamp(snLum / max(SnCropL.y, 1e-4), 0.5, 2.0), snW13 * SnCropB.a);
    float snR = clamp(snLum / 0.045, 0.5, 2.0);
    float3 snCC = Tint;
    snCC = lerp(snCC, float3(0.13, 0.075, 0.03) * snR, saturate(SnCanopy.y));
    snCC = lerp(snCC, float3(0.085, 0.072, 0.058) * snR * 1.35, saturate(SnCanopy.x));
    snCC = lerp(snCC, float3(0.035, 0.06, 0.022) * snR, saturate(SnCanopy.z));
    Tint = lerp(Tint, snCC, snWC);
}
float weights[16] = {W0.x, W0.y, W0.z, W0.w, W1.x, W1.y, W1.z, W1.w, W2.x, W2.y, W2.z, W2.w, W3.x, W3.y, W3.z, W3.w};
float total = 0;
[unroll] for (int k = 0; k < 16; ++k) {
    float jitter = 1.0 + 0.3 * sin(6.2831853 * (noise * 1.3 + k * 0.618)); // continuous, no frac() contours
    weights[k] = pow(saturate(weights[k]), 1.6) * jitter; total += weights[k];
}
float3 albedo = 0, bump = 0, expected = 0, detail = 0; float rough = 0;
float noLand = step(total, 1e-4); // water/building footprint: never paint the photographed water surface onto the seabed
if (total < 1e-4) { albedo = float3(0.17, 0.16, 0.13); rough = 0.9; expected = albedo; detail = 1; total = 1; }
// Aux R = row direction counter-clockwise from east toward NORTH; P is UE metres (Y = -north), so the row direction in
// P is (cos a, -sin a) (matches the imagery the angle was measured on and the crop scatter rows).
float rowAngle = Aux.r * 3.14159265; float2 along = float2(cos(rowAngle), -sin(rowAngle)); float2 across = float2(sin(rowAngle), cos(rowAngle));
float rowPhase = dot(P, across) / 0.76 + Aux.g * 37.0;
float fieldOn = step(0.5 / 255.0, Aux.g); // inside an agricultural field (per-field id > 0)
float rowWave = 0.5 + 0.5 * cos(6.2831853 * rowPhase);
float rowStrength = saturate(Aux.a);
float ca = cos(0.73), sa = sin(0.73);
float2 R = float2(ca * P.x - sa * P.y, sa * P.x + ca * P.y);
float2 dRx = float2(ca * dPx.x - sa * dPx.y, sa * dPx.x + ca * dPx.y), dRy = float2(ca * dPy.x - sa * dPy.y, sa * dPy.x + ca * dPy.y);
float cb = cos(2.11), sb = sin(2.11);
float2 R2 = float2(cb * P.x - sb * P.y, sb * P.x + cb * P.y) + 37.3;
float2 dR2x = float2(cb * dPx.x - sb * dPx.y, sb * dPx.x + cb * dPx.y), dR2y = float2(cb * dPy.x - sb * dPy.y, sb * dPy.x + cb * dPy.y);
#define GC_SAMPLE(T, U, DX, DY) T.SampleGrad(GetMaterialSharedSampler(T##Sampler, View.MaterialTextureBilinearWrapedSampler), U, DX, DY)
// Steep faces (cliffs, couloirs): a top-down projection smears scans into vertical streaks, so project along the
// dominant world axes (as the legacy rock/soil layers did). Flat ground keeps the single XY plane (no extra cost).
float3 Nt = normalize(VertexN);
float3 tw3 = pow(abs(Nt), 4.0); tw3 /= max(tw3.x + tw3.y + tw3.z, 1e-5);
tw3 = saturate(tw3 - 0.05); tw3 /= max(tw3.x + tw3.y + tw3.z, 1e-5);
float triW[3] = {tw3.z, tw3.x, tw3.y};
float2 triQ[3] = {P, float2(P.y, Zm), float2(P.x, Zm)};
float2 triQx[3] = {dPx, ddx(triQ[1]), ddx(triQ[2])};
float2 triQy[3] = {dPy, ddy(triQ[1]), ddy(triQ[2])};
float2 triR[3], triRx[3], triRy[3], triR2[3], triR2x[3], triR2y[3];
[unroll] for (int tp = 0; tp < 3; ++tp) {
    float2 Q = triQ[tp], Qx = triQx[tp], Qy = triQy[tp];
    triR[tp] = float2(ca * Q.x - sa * Q.y, sa * Q.x + ca * Q.y);
    triRx[tp] = float2(ca * Qx.x - sa * Qx.y, sa * Qx.x + ca * Qx.y); triRy[tp] = float2(ca * Qy.x - sa * Qy.y, sa * Qy.x + ca * Qy.y);
    triR2[tp] = float2(cb * Q.x - sb * Q.y, sb * Q.x + cb * Q.y) + 37.3;
    triR2x[tp] = float2(cb * Qx.x - sb * Qx.y, sb * Qx.x + cb * Qx.y); triR2y[tp] = float2(cb * Qy.x - sb * Qy.y, sb * Qy.x + cb * Qy.y);
}
// Directional scans (furrows, ruts; DIR = C<i>Dir from tools/scan_structure_v1.py: run angle rad, directionality, seam
// centre, seam half-width in tile units) are not stochastic: the tiling breakers below (two rotated, 5.3x / 8.9x
// magnified copies, fully mixed in at distance) turned their stripes and tile seam into a coarse cross-hatch. They are
// sampled in ONE frame instead (on a field: stripes along the field's row direction), the seam column cross-faded away
// along the stripes, without the rotated copies. DIROK = 0 for paved classes (patterns follow the streets).
#define GC_LAYER(I, CT, NT, RT, TILE, MEAN, SCALE, ROWS, DIR, DIROK) \
if (weights[I] > 0.02 * total) { \
    float w = weights[I] / total; float tile = TILE / 100.0; \
    float tilePx = tile / footprint; float farMix = smoothstep(220.0, 35.0, tilePx); \
    float3 m = max(MEAN, 1e-3); \
    float3 cSum = 0, nSum = 0; float rSum = 0; \
    bool dirOn = DIROK * DIR.y >= 0.4; \
    BRANCH if (dirOn && triW[0] > 0.0) { \
        float phi = ROWS * fieldOn * (atan2(along.y, along.x) - DIR.x); float cph = cos(phi), sph = sin(phi); \
        float2 uv = float2(cph * P.x + sph * P.y, -sph * P.x + cph * P.y) / tile; \
        float2 gx = float2(cph * dPx.x + sph * dPx.y, -sph * dPx.x + cph * dPx.y) / tile, gy = float2(cph * dPy.x + sph * dPy.y, -sph * dPy.x + cph * dPy.y) / tile; \
        float2 rd = abs(cos(DIR.x)) >= abs(sin(DIR.x)) ? float2(1, 0) : float2(0, 1); float st = dot(uv, rd) - DIR.z; /* tile seam: texture-axis aligned */ \
        float sdA = min(frac(st), 1.0 - frac(st)), sdB = min(frac(st + 0.5), 1.0 - frac(st + 0.5)); \
        float swA = DIR.w > 0.0 ? smoothstep(DIR.w, DIR.w + 0.1, sdA) : 1.0, swB = DIR.w > 0.0 ? smoothstep(DIR.w, DIR.w + 0.1, sdB) : 0.0; \
        swA /= max(swA + swB, 1e-4); \
        float2 uvB = uv + 0.5 * rd; \
        float3 c1 = lerp(GC_SAMPLE(CT, uvB, gx, gy).rgb, GC_SAMPLE(CT, uv, gx, gy).rgb, swA); \
        float2 n = lerp(GC_SAMPLE(NT, uvB, gx, gy).rg, GC_SAMPLE(NT, uv, gx, gy).rg, swA) * 2.0 - 1.0; \
        n = float2(cph * n.x - sph * n.y, sph * n.x + cph * n.y); \
        float dirAmp = 0.6 * lerp(1.0, 0.5, smoothstep(40.0, 12.0, tilePx)); /* furrow relief is subtle under a crop; less where sub-pixel */ \
        c1 = m + (c1 - m) * dirAmp; n *= dirAmp; \
        cSum += triW[0] * c1; rSum += triW[0] * lerp(GC_SAMPLE(NT, uvB, gx, gy).b, GC_SAMPLE(NT, uv, gx, gy).b, swA); /* NT.b = roughness (packed) */ \
        nSum += triW[0] * float3(n.x, n.y, 0); \
    } \
    [unroll] for (int pl = 0; pl < 3; ++pl) { \
        if (triW[pl] > 0.0 && !(pl == 0 && dirOn)) { \
            float2 Q = triQ[pl]; \
            float2 uv = Q / tile; float2 uv2 = triR[pl] / (tile * 5.3); \
            float2 cellA = floor(uv / 3.0), cellB = floor(uv / 3.0 + 0.5); \
            float2 offA = float2(GC_HASH(cellA, 101u + I), GC_HASH(cellA, 211u + I)), offB = float2(GC_HASH(cellB, 307u + I), GC_HASH(cellB, 401u + I)); \
            float2 fA = frac(uv / 3.0), fB = frac(uv / 3.0 + 0.5); \
            float dA = min(min(fA.x, 1.0 - fA.x), min(fA.y, 1.0 - fA.y)), dB = min(min(fB.x, 1.0 - fB.x), min(fB.y, 1.0 - fB.y)); \
            float wA = pow(dA, 2.0) / max(pow(dA, 2.0) + pow(dB, 2.0), 1e-5); \
            float2 gx = triQx[pl] / tile, gy = triQy[pl] / tile; \
            float3 c1 = lerp(GC_SAMPLE(CT, uv + offB * 7.0, gx, gy).rgb, GC_SAMPLE(CT, uv + offA * 7.0, gx, gy).rgb, wA); \
            float3 c2; \
            if (DIROK > 0.5) { \
                c2 = 0.5 * (GC_SAMPLE(CT, uv2, triRx[pl] / (tile * 5.3), triRy[pl] / (tile * 5.3)).rgb + GC_SAMPLE(CT, triR2[pl] / (tile * 8.9), triR2x[pl] / (tile * 8.9), triR2y[pl] / (tile * 8.9)).rgb); \
            } else { /* paved: magnified copies printed 10-20 cm white "pebbles"; keep only their >= 0.5 m tone, finer detail softened */ \
                uint ptw, pth; CT.GetDimensions(ptw, pth); float pts = float(max(ptw, 1u)); \
                float2 sAx = triRx[pl] / (tile * 5.3) * pts, sAy = triRy[pl] / (tile * 5.3) * pts, sBx = triR2x[pl] / (tile * 8.9) * pts, sBy = triR2y[pl] / (tile * 8.9) * pts; \
                float lA = max(0.5 * log2(max(max(dot(sAx, sAx), dot(sAy, sAy)), 1e-8)), log2(0.5 * pts / (tile * 5.3))); \
                float lB = max(0.5 * log2(max(max(dot(sBx, sBx), dot(sBy, sBy)), 1e-8)), log2(0.5 * pts / (tile * 8.9))); \
                c2 = 0.5 * (CT.SampleLevel(GetMaterialSharedSampler(CT##Sampler, View.MaterialTextureBilinearWrapedSampler), uv2, lA).rgb \
                          + CT.SampleLevel(GetMaterialSharedSampler(CT##Sampler, View.MaterialTextureBilinearWrapedSampler), triR2[pl] / (tile * 8.9), lB).rgb); \
                c1 = m + (c1 - m) * 0.7; \
            } \
            float2 n = lerp(GC_SAMPLE(NT, uv + offB * 7.0, gx, gy).rg, GC_SAMPLE(NT, uv + offA * 7.0, gx, gy).rg, wA) * 2.0 - 1.0; \
            float r = lerp(GC_SAMPLE(NT, uv + offB * 7.0, gx, gy).b, GC_SAMPLE(NT, uv + offA * 7.0, gx, gy).b, wA); \
            cSum += triW[pl] * (DIROK > 0.5 ? lerp(c1 * lerp(1.0, c2 / m, 0.3), c2, farMix) : c1 * lerp(1.0, c2 / m, lerp(0.3, 0.6, farMix))); rSum += triW[pl] * r; \
            nSum += triW[pl] * (pl == 0 ? float3(n.x, n.y, 0) : (pl == 1 ? float3(0, n.x, n.y) : float3(n.x, 0, n.y))); \
        } \
    } \
    float3 c = cSum * SCALE; float rowMod = ROWS * rowStrength * triW[0]; c *= lerp(1.0, 0.7 + 0.6 * rowWave, rowMod); \
    nSum.xy += ROWS * rowStrength * triW[0] * 0.6 * sin(6.2831853 * rowPhase) * across; \
    albedo += w * c; detail += w * c / max(MEAN * SCALE, 1e-3); bump += w * nSum * (1.0 - 0.6 * farMix); rough += w * rSum; expected += w * MEAN * SCALE; \
}
GC_LAYER(0, C0Color, C0Normal, C0Rough, C0Tile, C0Mean, C0Scale, 0.0, C0Dir, 1.0)
GC_LAYER(1, C1Color, C1Normal, C1Rough, C1Tile, C1Mean, C1Scale, 0.0, C1Dir, 1.0)
// ---- Forest floor v1 (tools/prepare_forest_floor_v1.py, scene key forest_floor_v1; FFOn = 0: the class scan above).
// Mask over the class extent (bound into the C2Normal slot while FFOn: no extra SRV): R needle-litter fraction (rendered trees + woodland prior), G moss potential (humidity x
// shade), B canopy cover, A trunk distance / (4 x root-flare radius). Four CC0 scans (broadleaf / needle litter, moss,
// root-zone soil) supply pattern, relief and roughness only (normalised by their own mean, 35 % of their hue kept);
// colour = per-scene prior (litter by canopy type and season, moss by climate). Imagery still decides colour where the
// photo sees the ground (gaps, altitude); see canopyGuard below.
float ffCover = 0.0, ffProx = 1.0;
BRANCH if (FFOn > 0.5 && noLand < 0.5) {
    float4 FMk = C2Normal.SampleLevel(View.MaterialTextureBilinearClampedSampler, ClassUV, 0);
    ffCover = FMk.b; ffProx = FMk.a;
}
// All forest-floor scans live in one Texture2DArray (FFArr; SM6 allows 64 SRVs and GroundClassV3 is at the limit):
// colour slices are sRGB-encoded (decoded with pow 2.2, as their FFMean* were measured), normal slices hold the DirectX
// normal in RG and roughness in B.
#define FF_ARR(SL, U, DX, DY) FFArr.SampleGrad(GetMaterialSharedSampler(FFArrSampler, View.MaterialTextureBilinearWrapedSampler), float3(U, SL), DX, DY)
#define FF_COMP(SC, SN, TILECM, MEAN, OC, ON, OR) { \
    float tile = (TILECM) / 100.0; float tilePx = tile / footprint; float farMix = smoothstep(220.0, 35.0, tilePx); \
    float3 m = max(MEAN, 1e-3); OC = 0; ON = 0; OR = 0; \
    [unroll] for (int pl = 0; pl < 3; ++pl) { \
        if (triW[pl] > 0.0) { \
            float2 uv = triQ[pl] / tile; float2 uv2 = triR[pl] / (tile * 5.3); \
            float2 cellA = floor(uv / 3.0), cellB = floor(uv / 3.0 + 0.5); \
            float2 offA = float2(GC_HASH(cellA, 131u), GC_HASH(cellA, 233u)), offB = float2(GC_HASH(cellB, 337u), GC_HASH(cellB, 439u)); \
            float2 fA = frac(uv / 3.0), fB = frac(uv / 3.0 + 0.5); \
            float ffDA = min(min(fA.x, 1.0 - fA.x), min(fA.y, 1.0 - fA.y)), ffDB = min(min(fB.x, 1.0 - fB.x), min(fB.y, 1.0 - fB.y)); /* not dA/dB: the caller's outputs are dB.. */ \
            float wA = ffDA * ffDA / max(ffDA * ffDA + ffDB * ffDB, 1e-5); \
            float2 gx = triQx[pl] / tile, gy = triQy[pl] / tile; \
            float3 c1 = pow(max(lerp(FF_ARR(SC, uv + offB * 7.0, gx, gy).rgb, FF_ARR(SC, uv + offA * 7.0, gx, gy).rgb, wA), 0.0), 2.2); \
            float3 c2 = pow(max(FF_ARR(SC, uv2, triRx[pl] / (tile * 5.3), triRy[pl] / (tile * 5.3)).rgb, 0.0), 2.2); \
            float3 nr = lerp(FF_ARR(SN, uv + offB * 7.0, gx, gy).rgb, FF_ARR(SN, uv + offA * 7.0, gx, gy).rgb, wA); float2 n = nr.rg * 2.0 - 1.0; \
            OC += triW[pl] * lerp(c1 * lerp(1.0, c2 / m, 0.3), c2, farMix) / m; \
            OR += triW[pl] * nr.b; \
            ON += triW[pl] * (1.0 - 0.6 * farMix) * (pl == 0 ? float3(n.x, n.y, 0) : (pl == 1 ? float3(0, n.x, n.y) : float3(n.x, 0, n.y))); \
        } \
    } \
    OC = lerp(dot(OC, float3(0.2126, 0.7152, 0.0722)).xxx, OC, 0.35); }
BRANCH if (FFOn > 0.5) {
    BRANCH if (weights[2] > 0.02 * total) {
        float w = weights[2] / total;
        float4 FMk = C2Normal.SampleLevel(View.MaterialTextureBilinearClampedSampler, ClassUV, 0);
        float nA = GC_VNoise(P / 2.7, 811u), nB = GC_VNoise(P / 0.8, 823u), nC = GC_VNoise(P / 7.9, 827u);
        // litter type: needles vs broadleaf, mixed in ragged patches where the stand is mixed
        float needleW = saturate((FMk.r - 0.5) * 1.8 + 0.5 + (0.65 * nA + 0.35 * nB - 0.5) * 0.7);
        float dd = frac((FFDayOfYear - FFSeason.x) / 365.0 + 2.0);
        float fresh = FFSeason.y * exp(-dd * 365.0 / 85.0);                          // fresh fall litter darkens as it decays
        float3 colLitter = lerp(lerp(FFColAged.rgb, FFColFresh.rgb, fresh), FFColNeedle.rgb, needleW);
        // moss: humidity x shade potential thresholded against noise (cushions and carpets, never a uniform tint)
        float mn = 0.55 * nC + 0.3 * nA + 0.15 * nB;
        float mnU = saturate((mn - 0.5) * 2.6 + 0.5);                                // ~uniform: potential ~ area share
        float mossW = smoothstep(1.0 - FMk.g - 0.06, 1.0 - FMk.g + 0.06, mnU) * smoothstep(0.04, 0.2, FMk.g);
        // root zone: bare compacted soil / exposed roots around each trunk (ragged), stony soil on steep ground
        float rootW = (1.0 - smoothstep(0.10, 0.27, FMk.a + (nB - 0.5) * 0.10 + (nA - 0.5) * 0.06)) * 0.9;
        float steepW = smoothstep(0.80, 0.62, Nt.z) * (0.3 + 0.5 * nA);
        float soilW = saturate(max(rootW, steepW));
        mossW *= 1.0 - 0.6 * soilW;
        float3 dB, dN, dM, dS, nBv, nNv, nMv, nSv; float rB, rN, rM, rS;
        FF_COMP(FFSlices.x, FFSlices.x + FFSlices2.x, FFTile.x, FFMeanB.rgb, dB, nBv, rB)
        FF_COMP(FFSlices.y, FFSlices.y + FFSlices2.x, FFTile.y, FFMeanN.rgb, dN, nNv, rN)
        float3 dL = lerp(dB, dN, needleW), nL = lerp(nBv, nNv, needleW); float rL = lerp(rB, rN, needleW);
        float3 dF = dL, nF = nL; float rF = rL; float3 cF = colLitter;
        BRANCH if (mossW > 0.003) {
            FF_COMP(FFSlices.z, FFSlices.z + FFSlices2.x, FFTile.z, FFMeanM.rgb, dM, nMv, rM)
            dF = lerp(dF, dM, mossW); nF = lerp(nF, nMv, mossW); rF = lerp(rF, rM, mossW); cF = lerp(cF, FFColMoss.rgb, mossW);
        }
        BRANCH if (soilW > 0.003) {
            FF_COMP(FFSlices.w, FFSlices.w + FFSlices2.x, FFTile.w, FFMeanS.rgb, dS, nSv, rS)
            float rockFrac = steepW / max(max(rootW, steepW), 1e-3);                // steep ground: regional rock colour, not soil
            dS = lerp(1.0, dS, 0.6);                                                   // stones in the scan: tamed contrast (no pale patch)
            dF = lerp(dF, dS, soilW); nF = lerp(nF, nSv * 1.3, soilW); rF = lerp(rF, rS, soilW); cF = lerp(cF, lerp(FFColSoil.rgb, FFColRock.rgb, rockFrac), soilW);
        }
        // decomposed / damp humus patches and lighter dry litter mats (0.8-8 m): the floor is never one uniform carpet
        float nD = GC_VNoise(P / 1.3, 829u), nE = GC_VNoise(P / 3.7, 839u);
        float humusW = smoothstep(0.56, 0.76, 0.6 * nE + 0.4 * nD) * (1.0 - mossW) * (1.0 - soilW) * 0.65;
        cF = lerp(cF, FFColSoil.rgb * 1.2, humusW);
        cF *= (0.76 + 0.48 * (0.5 * nC + 0.3 * nE + 0.2 * nD)) * lerp(1.0, 0.88, FMk.b);   // accumulation / damp-shade mottling
        float3 c = cF * clamp(dF, 0.15, 3.0);
        albedo += w * c; detail += w * c / max(cF, 1e-3); bump += w * nF; rough += w * rF; expected += w * cF;
    }
} else {
GC_LAYER(2, C2Color, C2Normal, C2Rough, C2Tile, C2Mean, C2Scale, 0.0, C2Dir, 1.0)
}
#undef FF_COMP
#undef FF_ARR
GC_LAYER(3, C3Color, C3Normal, C3Rough, C3Tile, C3Mean, C3Scale, 0.0, C3Dir, 1.0)
GC_LAYER(4, C4Color, C4Normal, C4Rough, C4Tile, C4Mean, C4Scale, 0.0, C4Dir, 1.0)
GC_LAYER(5, C5Color, C5Normal, C5Rough, C5Tile, C5Mean, C5Scale, 0.0, C5Dir, 1.0)
GC_LAYER(6, C6Color, C6Normal, C6Rough, C6Tile, C6Mean, C6Scale, 0.0, C6Dir, 1.0)
GC_LAYER(7, C7Color, C7Normal, C7Rough, C7Tile, C7Mean, C7Scale, 0.0, C7Dir, 1.0)
GC_LAYER(8, C8Color, C8Normal, C8Rough, C8Tile, C8Mean, C8Scale, 0.0, C8Dir, 0.0)
GC_LAYER(9, C9Color, C9Normal, C9Rough, C9Tile, C9Mean, C9Scale, 0.0, C9Dir, 0.0)
GC_LAYER(10, C10Color, C10Normal, C10Rough, C10Tile, C10Mean, C10Scale, 0.0, C10Dir, 0.0)
GC_LAYER(11, C11Color, C11Normal, C11Rough, C11Tile, C11Mean, C11Scale, 0.0, C11Dir, 1.0)
GC_LAYER(12, C12Color, C12Normal, C12Rough, C12Tile, C12Mean, C12Scale, 1.0, C12Dir, 1.0)
GC_LAYER(13, C13Color, C13Normal, C13Rough, C13Tile, C13Mean, C13Scale, 1.0, C13Dir, 1.0)
GC_LAYER(14, C14Color, C14Normal, C14Rough, C14Tile, C14Mean, C14Scale, 0.0, C14Dir, 1.0)
GC_LAYER(15, C15Color, C15Normal, C15Rough, C15Tile, C15Mean, C15Scale, 0.0, C15Dir, 1.0)
#undef GC_LAYER
// Colour IS the cleaned, calibrated imagery tint (shadows, vehicles, glint, clouds removed and filled; per-class albedo
// calibration). The CC0 scan only supplies detail: its colour normalised by its own mean, reduced to luminance (15% hue),
// so a red dune scan, lime lawn or orange litter never colours the ground. Holds for 10 m Sentinel tints too: there the
// colour is the regional imagery colour and the pattern is the scan's. The scan's own (imagery-corrected) colour is
// only the fallback where the imagery does not show this ground: canopy over litter at eye level, and no-imagery cells.
float3 ratio = clamp(Tint / max(expected, 1e-3), 0.25, 4.0); // fallback: scan recoloured toward the imagery
float far = smoothstep(TintNear, TintFar, Dist);
float macro = (0.94 + 0.12 * noise) * (0.93 + 0.14 * noise2);
float3 detailN = dot(detail, float3(0.2126, 0.7152, 0.0722)).xxx; // colour-neutral scan detail: luminance only, mean-normalised (the imagery alone sets the hue)
float3 imageryColor = Tint * clamp(detailN, 0.2, 3.0);
float underCanopy = saturate(weights[2] / max(total, 1e-4)); // forest floor: aerial colour is canopy, not ground
// No view-dependent colour (the project owner, 2026-10-27): the eye-level forest-floor exception (litter prior within 80-200 m when not
// looking down) switched the ground between the imagery colour and brown with distance and look angle. The tint under
// crowns is now the ground seen in nearby gaps (prepare_surface_classes: crowns removed from tint evidence), so the
// imagery colour holds everywhere; the litter / moss scans still supply pattern and relief (luminance only).
float canopyGuard = 0.0 * underCanopy;
float imageryConf = max(Tint_A, 0.95 * (1.0 - canopyGuard)) * (1.0 - 0.9 * canopyGuard); // imagery decides colour except canopy-over-litter close up
float3 nearColor = lerp(albedo * lerp(1.0, ratio, imageryConf), imageryColor, saturate(ImageryColorStrength * imageryConf)) * macro;
float lumNear = dot(nearColor, float3(0.2126, 0.7152, 0.0722));
float lumFlat = dot(Tint, float3(0.2126, 0.7152, 0.0722));
float3 farColor = Tint * clamp(lumNear / max(lumFlat, 1e-3), 0.6, 1.5);
float3 color = saturate(lerp(nearColor, farColor, far * imageryConf));
// Under water: the bed is the neighbouring ground's own colour (the tint over water is filled from the shore) darkened
// as wet sediment - a fixed pale sediment colour read as a bright halo through the shallow water along every shore. Mostly
// neutral (35 % of the ground's hue): a lawn's green under clear water reads as grass growing on the lake bed.
color = lerp(color, lerp(dot(Tint, float3(0.2126, 0.7152, 0.0722)).xxx, Tint, 0.35) * 0.55 * macro, noLand);
// Materials only, at every distance (the project owner, 2026-10-26): the visible ground is the classified scan materials coloured by the
// cleaned imagery tint per area; photo pixels are never shown as ground (the footprint-driven sharp-photo blend of 7dba3b8
// switched to raw photo detail beyond ~30 m and changed the ground's colour there). The photo is still read below for
// the water colour over core seabed.
{
    uint iw, ih; ImgTex.GetDimensions(iw, ih);
    float imgGsd = max(ImgSizeCm.x / 100.0 / max(iw, 1u), 0.05);
    float meanMip = log2(max(6.0 / imgGsd, 1.0));
    // Seabed under core water: the lidar floor is often only ~0.5 m deep, so from altitude a sediment colour reads as a
    // bright shelf against the context ring (which shows the photographed water). Blend to the photo's own water colour
    // as the footprint grows, matching the context; near views keep the sediment (appearance match, not bathymetry).
    float3 photoWater = ImgTex.SampleLevel(View.MaterialTextureBilinearClampedSampler, ImgUV, max(meanMip - 2.0, 0.0)).rgb;
    BRANCH if (imgGsd >= 1.5 && noLand > 0.0) { float4 pw; GC_CATMULL(ImgTex, ImgUV, float2(max(iw, 1u), max(ih, 1u)), 0, pw) photoWater = pw.rgb; } // coarse photo: no texel diamonds
    color = lerp(color, photoWater, noLand * 0.5); // fixed share at every distance (the footprint-driven blend changed the shallow
    // shore colour with distance); depth then hides the bed through the water's own absorption
}
// ---- Street surfaces v2.1: slab joints / finish on paved ground (concrete class; tools/ground_paving_v1.py PavingField: joint
// direction mod 90 deg of the nearest kerb / building line, point-sampled 4 m cells; PaveSlab = slab u, v, joint width m).
// Saw-cut joints (coverage-preserving: a sub-pixel joint darkens by its area share only), per-slab tone, mean-neutral
// stains, gum spots. Everything fades once a pixel's finer axis exceeds ~0.15-0.6 m, so altitude keeps the imagery colour.
BRANCH if (PaveOn > 0.5 && noLand < 0.5) {
    float pcw = saturate(weights[9] / max(total, 1e-4));
    float pres = 1.0 - smoothstep(0.15, 0.6, fpMin);
    BRANCH if (pcw > 0.05 && pres > 0.0) {
        uint pfw, pfh; CPave.GetDimensions(pfw, pfh);
        int2 pfi = int2(clamp(ClassUV * float2(pfw, pfh), 0.0, float2(pfw, pfh) - 1.0));
        float4 PF = CPave.Load(int3(pfi, 0));
        BRANCH if (PF.g > 0.5) {
            float pth = PF.r * 1.5707963;                                           // ENU, counter-clockwise from east
            float2 pax = float2(cos(pth), -sin(pth)), pay = float2(sin(pth), cos(pth)); // P is (east, south)
            float2 pq = float2(dot(P, pax), dot(P, pay));
            float2 pJ = max(PaveSlab.xy, 0.3);
            float2 pcell = floor(pq / pJ); float2 pf = pq - pcell * pJ; float2 pdist = min(pf, pJ - pf);
            float pjw = max(PaveSlab.z, 0.003) * 0.6;                               // saw-cut
            float2 pwpx = max(float2(length(float2(dot(dPx, pax), dot(dPy, pax))), length(float2(dot(dPx, pay), dot(dPy, pay)))), 1e-4);
            float2 pjm = (1.0 - smoothstep(0.5 * pjw, 0.5 * pjw + pwpx, pdist)) * saturate(1.5 * pjw / pwpx);
            float pjoint = max(pjm.x, pjm.y);
            float ph1 = GC_HASH(pcell + 4096.0, 941u), ph2 = GC_HASH(pcell + 4096.0, 947u);
            float ptone = 1.0 + 0.12 * (ph1 - 0.5) * (1.0 - smoothstep(0.08, 0.5, footprint));  // per-slab tone (pour / age)
            ptone *= lerp(1.0, 1.08, step(ph2, 0.05));                              // replaced slabs: lighter
            float pst = smoothstep(0.55, 0.78, 0.6 * GC_VNoise(pq / 1.6 + 17.0, 953u) + 0.4 * GC_VNoise(pq / 0.5 + 5.0, 967u));
            float pstain = lerp(1.0, 0.8, pst) / 0.975;                             // mean-neutral stains
            float2 pgq = pq / 0.22; float2 pgc = floor(pgq); float2 pgf = pgq - pgc;
            float pgd = length(pgf - (float2(GC_HASH(pgc + 4096.0, 971u), GC_HASH(pgc + 4096.0, 977u)) * 0.7 + 0.15)) / (0.03 + 0.04 * GC_HASH(pgc + 4096.0, 983u));
            float pgum = step(GC_HASH(pgc + 4096.0, 991u), 0.08) * (1.0 - smoothstep(0.85, 1.0, pgd)) * (1.0 - smoothstep(0.006, 0.02, sqrt(footprint * fpMin)));
            float pk = pcw * pres;
            color = lerp(color, color * lerp(ptone * pstain, 0.42, pjoint) * lerp(1.0, 0.5, pgum), pk);
            bump.xy += pk * 0.5 * (pax * sign(pf.x - 0.5 * pJ.x) * pjm.x + pay * sign(pf.y - 0.5 * pJ.y) * pjm.y);   // joint arris
        }
    }
}
// @@VEG_CANOPY@@
// ---- Rice paddy water film (paddy_v1, tools/prepare_paddy_state_v1.py). PaddyOn = 0 on every scene without a wet
// paddy state and the mask's R = 0 outside wet paddy fields, so every other pixel keeps the previous result exactly.
// Mask: R per-field water fraction, G distance to the field edge / 8 m, B drained-plot share, A terrace strength.
float paddyFilm = 0, paddyWet = 0;
BRANCH if (PaddyOn > 0.5 && noLand < 0.5) {
    float4 PM = CPaddy.SampleLevel(View.MaterialTextureBilinearClampedSampler, ClassUV, 0);
    float pdW = saturate(weights[15] / max(total, 1e-4)) * saturate(PM.r * 6.0);
    BRANCH if (pdW > 0.002) {
        float fid = Aux.g * 255.0;
        float bundD = PM.g * 8.0; // metres to the mapped field edge
        float plotDry = 0, plotSeed = fid;
        if (PaddyPlotM > 1.0) { // unmapped plots inside a large mapped block: field-aligned staggered strips
            float v = dot(P, across) / PaddyPlotM + fid * 0.37; float strip = floor(v);
            float u = dot(P, along) / (1.6 * PaddyPlotM) + GC_HASH(float2(strip, fid), 61u);
            float2 cell = float2(floor(u), strip); float fu = frac(u), fv = frac(v);
            bundD = min(bundD, min(min(fu, 1.0 - fu) * 1.6 * PaddyPlotM, min(fv, 1.0 - fv) * PaddyPlotM));
            plotSeed = GC_HASH(cell + fid, 83u) * 251.0;
            plotDry = step(GC_HASH(cell + fid, 89u), PM.b); // asynchronous plots already drained / not yet flooded
        }
        if (PaddyTerraceStepM > 0.05 && PM.a > 0.01) { // terraces: bunds follow contours (a riser every step of height)
            float zt = Zm / PaddyTerraceStepM; float dz = min(frac(zt), 1.0 - frac(zt)) * PaddyTerraceStepM;
            float tanS = max(length(Nt.xy) / max(Nt.z, 0.2), 0.02);
            bundD = min(bundD, lerp(1e3, dz / tanS, PM.a));
            plotSeed += floor(zt) * 7.0;
        }
        float bund = 1.0 - smoothstep(0.3, 0.45 + footprint, bundD); // ~0.6-0.9 m wide dry earth/grass bunds
        // Visible water between plants: low-frequency per-plot noise thresholded at the water fraction; rows stay drier.
        float pn = 0.65 * GC_VNoise(P / 4.0 + plotSeed, 211u) + 0.35 * GC_VNoise(P / 1.3 + plotSeed, 223u);
        float tw = 1.0 - PM.r;
        float cover = smoothstep(tw - 0.1, tw + 0.1, pn) * (1.0 - PaddyRowDry * rowStrength * smoothstep(0.6, 0.95, rowWave));
        paddyFilm = pdW * cover * (1.0 - bund) * (1.0 - plotDry);
        paddyWet = pdW * (1.0 - 0.7 * bund) * (1.0 - plotDry); // saturated mud around the water
        float3 mud = color * lerp(1.0, 0.72, paddyWet);
        // Thin turbid water: wet-mud colour under a per-scene water tone (imagery-derived), slightly varied per plot.
        float3 film = lerp(color * 0.5, PaddyWaterColor.rgb * (0.85 + 0.3 * GC_HASH(float2(plotSeed, fid), 97u)), 0.6);
        color = lerp(mud, film, paddyFilm);
    }
}
// ---- Trails & barriers (TruthTrailsBarriers.cpp TreadMask, docs/TRAILS_BARRIERS_V1.md): pixel-exact soil treads. The mask
// (class-grid extent, ~0.4 m) holds the signed distance to the tread edge (R: (t + 3.2 m) * 40 / 255) and the edge feather
// (G: metres / 2.55). The tread is THIS ground, compacted: 40 % less saturated and x1.18 lighter in the open; under
// canopy (litter close up) a smoother, compacted neutral dark-brown soil ~20 % darker than the litter. A ragged, noise-modulated
// edge fades into the ground over the feather. Faded out once a pixel spans ~0.6 m (altitude keeps the photographed colour).
float treadM = 0.0;
BRANCH if (TreadOn > 0.5 && noLand < 0.5) {
    float2 tg = CTread.SampleLevel(View.MaterialTextureBilinearClampedSampler, ClassUV, 0).rg;
    if (tg.g > 0.002) {
        float tE = tg.r * 255.0 / 40.0 - 3.2, fe = max(tg.g * 2.55, 0.05);
        float2 qa = P / 0.4 + 3.0, qb = P / 2.3 + 9.0;
        float2 ia = floor(qa), fa = qa - ia, ib = floor(qb), fb = qb - ib;
        fa = fa * fa * (3.0 - 2.0 * fa); fb = fb * fb * (3.0 - 2.0 * fb);
        float na = lerp(lerp(GC_HASH(ia, 5u), GC_HASH(ia + float2(1, 0), 5u), fa.x), lerp(GC_HASH(ia + float2(0, 1), 5u), GC_HASH(ia + float2(1, 1), 5u), fa.x), fa.y);
        float nb = lerp(lerp(GC_HASH(ib, 7u), GC_HASH(ib + float2(1, 0), 7u), fb.x), lerp(GC_HASH(ib + float2(0, 1), 7u), GC_HASH(ib + float2(1, 1), 7u), fb.x), fb.y);
        float rag = ((na - 0.5) * 0.55 + (nb - 0.5) * 0.9) * fe;
        treadM = (1.0 - smoothstep(-0.25 * fe, fe, tE + rag)) * (1.0 - smoothstep(0.15, 0.6, fpMin));
        float L = dot(color, float3(0.2126, 0.7152, 0.0722));
        float3 open = lerp(L.xxx, color, 0.6) * 1.18;
        float3 soil = float3(0.13, 0.10, 0.078) * (L / 0.103) * 0.8;           // compacted forest soil: neutral dark brown, darker than the orange litter
        float3 tread = lerp(open, soil, saturate(canopyGuard * 1.5));
        color = lerp(color, tread, treadM * TreadStrength);
    }
}
float bumpFade = (1.0 - 0.7 * far * lerp(0.3, 1.0, triW[0])) * (1.0 - 0.6 * treadM); // treads are compacted: less relief // cliffs keep scan relief at distance (seen side-on, not from altitude)
float3 Nv = normalize(VertexN);
float3 b = bump * bumpFade;
NormalOut = normalize(Nv + b - Nv * dot(Nv, b));
// Vegetated ground (grass, litter, crops, pasture) is a diffuse canopy of blades: no broad grazing-angle sun sheen.
float veg = saturate((weights[0] + weights[1] + weights[2] + weights[12] + weights[14]) / max(total, 1e-4)) * (1.0 - noLand);
RoughOut = saturate(max(lerp(rough, 0.92, 0.5 * far), lerp(0.45, 0.85, veg))); // ground never mirror-like (no paddy/mud sun-glint blobs)
SpecOut = lerp(0.5, 0.2, veg);
RoughOut = lerp(RoughOut, min(RoughOut, 0.8), treadM);   // compacted tread: a little smoother than litter / grass
if (paddyFilm > 0.0) { // still water reflects sky/Lumen with Fresnel; from altitude rougher + weaker so no sun-glint blobs
    float pdFar = smoothstep(0.02, 0.2, footprint); // drone/aerial footprints: no mirror (sun disc would glint as a blob)
    NormalOut = normalize(lerp(NormalOut, Nv, paddyFilm));
    RoughOut = lerp(RoughOut, lerp(PaddyFilmRough * (0.8 + 0.5 * noise), 0.45, pdFar), paddyFilm);
    SpecOut = lerp(SpecOut, lerp(0.25, 0.08, pdFar), paddyFilm); // water F0 0.02
}
// Forest floor v1 sky occlusion: the canopy hides most of the sky hemisphere (material AO scales indirect/sky light only;
// sun and its dappled crown shadows stay), deepest at the trunk base. 1 wherever FFOn = 0.
AOOut = 1.0;
if (FFOn > 0.5) AOOut = (1.0 - FFSeason.z * ffCover * (1.0 - noLand)) * lerp(0.82, 1.0, smoothstep(0.02, 0.18, ffProx));
return color;
'''


def author(default_role_textures=True):
    g = Graph(MATERIAL)
    g.mat.set_editor_property('tangent_space_normal', False)
    world = g.node('WorldPosition')
    xy = g.node('ComponentMask', r=True, g=True, b=False, a=False); g.connect(world, xy, '')
    metres = g.node('Divide'); g.connect(xy, metres, 'A'); g.connect(g.node('Constant', r=100.), metres, 'B')
    dist = g.node('Distance'); g.connect(world, dist, 'A'); g.connect(g.node('CameraPositionWS'), dist, 'B')
    origin = g.vector('ClassOrigin', (0, 0, 0, 0)); size = g.vector('ClassSize', (100000, 100000, 1, 1))
    masks = []
    for v in (origin, size):
        m = g.node('ComponentMask', r=True, g=True, b=False, a=False); g.connect(v, m, ''); masks.append(m)
    sub = g.node('Subtract'); g.connect(xy, sub, 'A'); g.connect(masks[0], sub, 'B')
    uv = g.node('Divide'); g.connect(sub, uv, 'A'); g.connect(masks[1], uv, 'B')
    black = ASSETS.load_asset('/Game/Materials/Surfaces/T_SurfaceMask_13750003c0aa7cc1')  # linear TC_Masks default
    samples = {}
    objects = {}
    for name in ('ClassWeights0', 'ClassWeights1', 'ClassWeights2', 'ClassWeights3', 'ClassAux'):
        o = g.node('TextureObjectParameter', parameter_name=name, texture=black, sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
        o.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS); objects[name] = o
    # ClassTint is sampled in HLSL (clamped Catmull-Rom while magnified): a texture object with the same parameter name.
    tint_obj = g.node('TextureObjectParameter', parameter_name='ClassTint', texture=ASSETS.load_asset('/Engine/EngineResources/DefaultTexture'),
                      sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    tint_obj.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS); objects['ClassTint'] = tint_obj
    custom = g.node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, code=veg_hlsl(HLSL), description='GroundClassV3')
    inputs, sources = [], []

    def add(name, source, out=''):
        item = unreal.CustomInput(); item.set_editor_property('input_name', name); inputs.append(item); sources.append((name, source, out))
    add('UVm', metres); add('Dist', dist); add('VertexN', g.node('VertexNormalWS'))
    z = g.node('ComponentMask', r=False, g=False, b=True, a=False); g.connect(world, z, '')
    zm = g.node('Divide'); g.connect(z, zm, 'A'); g.connect(g.node('Constant', r=100.), zm, 'B'); add('Zm', zm)  # triplanar on steep faces
    add('CamV', g.node('CameraVectorWS'))
    img_origin = g.vector('ImageOrigin', (0, 0, 0, 0)); img_size = g.vector('ImageSize', (100000, 100000, 1, 1))
    img_masks = []
    for v in (img_origin, img_size):
        m = g.node('ComponentMask', r=True, g=True, b=False, a=False); g.connect(v, m, ''); img_masks.append(m)
    img_sub = g.node('Subtract'); g.connect(xy, img_sub, 'A'); g.connect(img_masks[0], img_sub, 'B')
    img_uv = g.node('Divide'); g.connect(img_sub, img_uv, 'A'); g.connect(img_masks[1], img_uv, 'B')
    img_tex = g.node('TextureObjectParameter', parameter_name='TerrainTexture', texture=unreal.load_object(None, '/Engine/EngineResources/DefaultTexture.DefaultTexture'),
                     sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    img_tex.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS)
    add('ImgTex', img_tex); add('ImgUV', img_uv); add('ImgSizeCm', img_masks[1])
    mpc = vc.ensure_mpc()  # vegetation canopy LOD (clump lattice/fade) filled per scene by TruthCropScatter.cpp
    for pname in ('VegA', 'VegB'):
        add(pname, g.node('CollectionParameter', collection=mpc, parameter_name=pname))
    import seasons_mpc_v1  # seasons v1: render-date vegetation colour (TruthSeasons.cpp; defaults = unchanged)
    smpc = seasons_mpc_v1.ensure_mpc()
    for pname in ('SnGrass', 'SnDormant', 'SnGreen', 'SnCropA', 'SnCropB', 'SnCropL', 'SnCanopy'):
        add(pname, g.node('CollectionParameter', collection=smpc, parameter_name=pname))
    add('ImagerySharpStrength', g.scalar('ImagerySharpStrength', 0.85))
    pave = g.node('TextureObjectParameter', parameter_name='PavingField', texture=ASSETS.load_asset('/Game/Materials/Surfaces/T_SurfaceMask_13750003c0aa7cc1'),
                  sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
    pave.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS)
    add('CPave', pave); add('PaveOn', g.scalar('PaveOn', 0.)); add('PaveSlab', g.vector('PaveSlab', (1.5, 1.5, .012, 0)))  # street surfaces v2.1 (TruthGroundClass.cpp)
    add('ClassUV', uv); add('ClassSizeCm', masks[1])
    for i in range(4):
        add(f'CW{i}', objects[f'ClassWeights{i}'])
    add('CAux', objects['ClassAux']); add('CTint', objects['ClassTint'])
    paddy = g.node('TextureObjectParameter', parameter_name='PaddyMask', texture=black, sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
    paddy.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS)
    add('CPaddy', paddy)  # paddy_v1 water film (TruthGroundClass.cpp binds it only for wet paddy states)
    for pname, value in (('PaddyOn', 0.), ('PaddyPlotM', 0.), ('PaddyTerraceStepM', 0.), ('PaddyRowDry', 0.), ('PaddyFilmRough', .08)):
        add(pname, g.scalar(pname, value))
    add('PaddyWaterColor', g.vector('PaddyWaterColor', (.05, .045, .035, 1)))
    tread = g.node('TextureObjectParameter', parameter_name='TreadMask', texture=black, sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
    tread.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS)
    add('CTread', tread)  # trails & barriers soil treads (TruthTrailsBarriers.cpp TruthTrailsTreadMask, bound by TruthGroundClass.cpp)
    add('TreadOn', g.scalar('TreadOn', 0.)); add('TreadStrength', g.scalar('TreadStrength', 1.))
    add('ImageryColorStrength', g.scalar('ImageryColorStrength', 1.0)); add('TintNear', g.scalar('TintNearCm', 6000.)); add('TintFar', g.scalar('TintFarCm', 45000.))
    # forest floor v1 (TruthGroundClass.cpp binds them from the scene key forest_floor_v1; FFOn = 0 elsewhere)
    # The forest floor mask needs no SRV of its own (SM6: 64, GroundClassV3 is at the limit): with FFOn the forest_floor
    # class scan is replaced by the array scans, so TruthGroundClass.cpp binds the mask into the C2Normal slot.
    add('FFOn', g.scalar('FFOn', 0.)); add('FFDayOfYear', g.scalar('FFDayOfYear', 172.))
    add('FFSeason', g.vector('FFSeason', (288., 1., .45, 0.)), 'RGBA'); add('FFTile', g.vector('FFTile', (160., 140., 90., 240.)), 'RGBA')
    ffarr = g.node('TextureObjectParameter', parameter_name='ForestFloorArray', texture=ensure_ff_array(), sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
    ffarr.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_WRAP_WORLD_GROUP_SETTINGS)
    add('FFArr', ffarr)  # static array of every forest-floor scan slice (tools/build_forest_floor_array_v1.py)
    add('FFSlices', g.vector('FFSlices', (0., 2., 3., 5.)), 'RGBA'); add('FFSlices2', g.vector('FFSlices2', (7., 0., 0., 0.)), 'RGBA')
    for comp in 'BNMS':
        add(f'FFMean{comp}', g.vector(f'FFMean{comp}', (.2, .2, .2, 1)))
    for name, value in (('FFColAged', (.105, .074, .05, 1)), ('FFColFresh', (.185, .11, .052, 1)), ('FFColNeedle', (.118, .083, .056, 1)),
                        ('FFColMoss', (.05, .082, .024, 1)), ('FFColSoil', (.064, .05, .038, 1)), ('FFColRock', (.12, .115, .105, 1))):
        add(name, g.vector(name, value))
    for i, cls in enumerate(CLASSES):
        role = DEFAULT_ROLE[cls]
        # SRV budget (SM6: 64): two textures per class - colour + packed normal (RG) / roughness (B), tools/pack_surface_nr_v1.py
        for suffix, asset, sampler in (('Color', f'/Game/Materials/Surfaces/T_{role}_color', unreal.MaterialSamplerType.SAMPLERTYPE_COLOR),
                                       ('Normal', '/Game/Materials/SurfacesV3/T_clean_asphalt_nr', unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)):
            tex = g.node('TextureObjectParameter', parameter_name=f'C{i}{suffix}', texture=ASSETS.load_asset(asset), sampler_type=sampler)
            tex.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_WRAP_WORLD_GROUP_SETTINGS)
            add(f'C{i}{suffix}', tex)
        add(f'C{i}Tile', g.scalar(f'C{i}Tile', 200.))
        add(f'C{i}Mean', g.vector(f'C{i}Mean', (.2, .2, .2, 1))); add(f'C{i}Scale', g.vector(f'C{i}Scale', (1, 1, 1, 1)))
        add(f'C{i}Dir', g.vector(f'C{i}Dir', (0, 0, 0, 0)), 'RGBA')  # scan_structure_v1 (TruthGroundClass.cpp); 0 = stochastic scan
    custom.set_editor_property('inputs', inputs)
    outs = []
    for name, t in (('NormalOut', unreal.CustomMaterialOutputType.CMOT_FLOAT3), ('RoughOut', unreal.CustomMaterialOutputType.CMOT_FLOAT1),
                    ('SpecOut', unreal.CustomMaterialOutputType.CMOT_FLOAT1), ('AOOut', unreal.CustomMaterialOutputType.CMOT_FLOAT1)):
        o = unreal.CustomOutput(); o.set_editor_property('output_name', name); o.set_editor_property('output_type', t); outs.append(o)
    custom.set_editor_property('additional_outputs', outs)
    for name, source, out in sources:
        g.connect(source, custom, name, out)
    assert EDIT.connect_material_property(custom, '', unreal.MaterialProperty.MP_BASE_COLOR)
    assert EDIT.connect_material_property(custom, 'NormalOut', unreal.MaterialProperty.MP_NORMAL)
    assert EDIT.connect_material_property(custom, 'RoughOut', unreal.MaterialProperty.MP_ROUGHNESS)
    assert EDIT.connect_material_property(custom, 'SpecOut', unreal.MaterialProperty.MP_SPECULAR)
    assert EDIT.connect_material_property(custom, 'AOOut', unreal.MaterialProperty.MP_AMBIENT_OCCLUSION)
    EDIT.layout_material_expressions(g.mat)
    EDIT.recompile_material(g.mat)
    assert ASSETS.save_loaded_asset(g.mat)
    return g.mat
