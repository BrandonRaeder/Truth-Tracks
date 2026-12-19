"""MIT. UE entry: author M_AerowaySurfaceV1 under /Game/Materials/AerowayV1 (original procedural work).

Run via tools/run_author_aeroway_surfaces_v1.py (wrapped in tools/ue_lock.py). Only scenes with the aeroway_surfaces_v1 key
(tools/prepare_aeroway_surfaces_v1.py, Source/TruthTracks/TruthAerowaySurfaces.cpp) use it; no existing material changes.

Vertex data (procedural mesh, half-float UVs kept small): uv0 slab axis (UE frame), uv1 slab joint offsets, uv2 (signed
distance to the piece's marking line, distance to the pavement edge), uv3 (half width, overlay coordinate), vertex colour
rgb = sqrt(linear albedo) from the imagery, a = code (kind + 8 * overlay). Runway frames are full-precision parameters.

  colour   = imagery pavement colour x CC0 scan detail (luminance normalised to the scan mean, HueKeep of its hue)
             x slab tone / dark joint sealant (box-filtered: fades physically into the mean when sub-pixel)
             x mean-preserving tyre-rubber streaks (runway touchdown zones)
  paint    = ICAO/FAA marking geometry, box-filtered against the pixel footprint (no shimmer, correct far average)
  far      = seen from above and footprint ~ photo GSD: vertex colour x photo / its 12 m mean (the photo's own markings), as GroundClassV3
"""
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Materials/AerowayV1'
TEX = '/Game/Materials/SurfacesV3'

HLSL = r'''
// ---- AerowaySurfaceV1 (MIT)
#define AW_HASH(C, SEED) (float((((asuint(int((C).x)) * 1597334677u) ^ (asuint(int((C).y)) * 3812015801u) ^ (SEED)) * 2246822519u >> 8) & 0x00ffffffu) / 16777216.0)
#define AW_S(F) ((F) * (F) * (3.0 - 2.0 * (F)))
#define AW_VN(Q, SEED) lerp(lerp(AW_HASH(floor(Q), SEED), AW_HASH(floor(Q) + float2(1, 0), SEED), AW_S(frac(Q)).x), lerp(AW_HASH(floor(Q) + float2(0, 1), SEED), AW_HASH(floor(Q) + float2(1, 1), SEED), AW_S(frac(Q)).x), AW_S(frac(Q)).y)
// box filter of the indicator of [A, B] over a footprint FW centred on X
#define AW_BAND(X, A, B, FW) saturate((clamp((X) + 0.5 * (FW), (A), (B)) - clamp((X) - 0.5 * (FW), (A), (B))) / max((FW), 1e-5))
// box-filtered square wave (period PER, on for the first DUTY fraction); X must already be reduced to [0, PER)
#define AW_SQI(X, PER, DUTY) (floor((X) / (PER)) * (PER) * (DUTY) + min(((X) - floor((X) / (PER)) * (PER)), (PER) * (DUTY)))
#define AW_SQW(X, PER, DUTY, FW) saturate((AW_SQI((X) + 0.5 * (FW), PER, DUTY) - AW_SQI((X) - 0.5 * (FW), PER, DUTY)) / max((FW), 1e-5))
#define AW_RED(X, PER) ((X) - (PER) * floor((X) / (PER)))
#define AW_FW(X) max(abs(ddx(X)) + abs(ddy(X)), 0.004)
#define AW_SAMPLE(T, U, DX, DY) T.SampleGrad(GetMaterialSharedSampler(T##Sampler, View.MaterialTextureBilinearWrapedSampler), U, DX, DY)
float3 W3 = float3(0.2126, 0.7152, 0.0722);
int code = (int)round(VC.a * 255.0);
int kind = code & 7; int overlay = code >> 3;
bool apronFrame = (kind == 0 || kind == 3);
float2 J = apronFrame ? float2(ApronJU, ApronJV) : float2(StripJU, StripJV);
float2 ax = UV0; float2 ay = float2(-UV0.y, UV0.x);
float u = dot(P, ax) - UV1.x, v = dot(P, ay) - UV1.y;
float2 dPx = ddx(P), dPy = ddy(P);
float fpMin = max(min(length(dPx), length(dPy)), 1e-4);
float fwu = max(abs(dot(dPx, ax)) + abs(dot(dPy, ax)), 0.004);
float fwv = max(abs(dot(dPx, ay)) + abs(dot(dPy, ay)), 0.004);
// ---- CC0 scan detail in the slab frame: two hash-offset copies per 3-tile cell (no visible repeat)
float2 q = float2(u, v) / TileM;
float2 gx = float2(dot(dPx, ax), dot(dPx, ay)) / TileM, gy = float2(dot(dPy, ax), dot(dPy, ay)) / TileM;
float2 cA = floor(q / 3.0), cB = floor(q / 3.0 + 0.5);
float2 oA = float2(AW_HASH(cA, 101u), AW_HASH(cA, 211u)) * 7.0, oB = float2(AW_HASH(cB, 307u), AW_HASH(cB, 401u)) * 7.0;
float2 fA = frac(q / 3.0), fB = frac(q / 3.0 + 0.5);
float dA = min(min(fA.x, 1.0 - fA.x), min(fA.y, 1.0 - fA.y)), dB = min(min(fB.x, 1.0 - fB.x), min(fB.y, 1.0 - fB.y));
float wA = dA * dA / max(dA * dA + dB * dB, 1e-5);
float3 sc = lerp(AW_SAMPLE(BaseTex, q + oB, gx, gy).rgb, AW_SAMPLE(BaseTex, q + oA, gx, gy).rgb, wA);
float2 sn = lerp(AW_SAMPLE(NormalTex, q + oB, gx, gy).rg, AW_SAMPLE(NormalTex, q + oA, gx, gy).rg, wA) * 2.0 - 1.0;
float sr = lerp(AW_SAMPLE(RoughTex, q + oB, gx, gy).r, AW_SAMPLE(RoughTex, q + oA, gx, gy).r, wA);
float lumD = dot(sc, W3) / max(dot(ScanMean, W3), 1e-3);
float3 det = clamp(lerp(lumD.xxx, sc / max(ScanMean, 1e-3), HueKeep), 0.3, 2.5);
float3 base = VC.rgb * VC.rgb;                                     // imagery pavement colour (sqrt-encoded linear albedo)
float macro = 0.96 + 0.08 * AW_VN(P / 23.0 + 311.0, 17u);
float3 col = base * det * macro;
float rough = saturate(sr * RoughMul);
float2 nb = sn * 0.6;
// ---- PCC slabs: dark sealed joints (box-filtered), per-slab tone, chamfer normal
if (J.x > 0.01 || J.y > 0.01) {
    float jw = max(JointW, 0.002); float joint = 0.0;
    if (J.x > 0.01) {
        float uu = AW_RED(u, J.x); float du = min(uu, J.x - uu);
        joint = max(joint, AW_BAND(du, -0.5 * jw, 0.5 * jw, fwu));
        nb.x += (uu < 0.5 * J.x ? 1.0 : -1.0) * (1.0 - smoothstep(0.5 * jw, 3.0 * jw + fwu, du)) * 0.5;
    }
    if (J.y > 0.01) {
        float vv = AW_RED(v, J.y); float dv = min(vv, J.y - vv);
        joint = max(joint, AW_BAND(dv, -0.5 * jw, 0.5 * jw, fwv));
        nb.y += (vv < 0.5 * J.y ? 1.0 : -1.0) * (1.0 - smoothstep(0.5 * jw, 3.0 * jw + fwv, dv)) * 0.5;
    }
    float2 cell = float2(J.x > 0.01 ? floor(u / J.x) : 0.0, J.y > 0.01 ? floor(v / J.y) : 0.0);
    float tone = 1.0 + SlabVar * (2.0 * AW_HASH(cell + 7.0, 59u) - 1.0);
    tone = lerp(tone, 1.0, saturate(fwu / max(J.x, 0.5)));             // unresolved slabs -> their mean
    col *= tone * (1.0 - 0.55 * joint);
    rough = lerp(rough, 0.85, joint);
}
// ---- asphalt paving lanes: faint seams and per-lane tone
if (LaneSeamM > 0.01) {
    float lane = floor(v / LaneSeamM);
    col *= lerp(1.0 + 0.03 * (2.0 * AW_HASH(float2(lane, 3.0), 71u) - 1.0), 1.0, saturate(fwv / LaneSeamM));
    float vv = AW_RED(v, LaneSeamM); float dv = min(vv, LaneSeamM - vv);
    col *= 1.0 - 0.10 * AW_BAND(dv, -0.04, 0.04, fwv);
}
float paintW = 0.0, paintY = 0.0, dens = 0.0, streak = 0.5;
// ---- runway (frame from full-precision parameters): ICAO Annex 14 markings + touchdown rubber
if (IsRunway > 0.5) {
    float2 rd = RwyDir.xy; float2 rr = float2(-rd.y, rd.x);
    float s = dot(P, rd) - RwyS0; float d = dot(P, rr) - RwyC0; float ad = abs(d);
    float fws = max(abs(dot(dPx, rd)) + abs(dot(dPy, rd)), 0.004), fwd = max(abs(dot(dPx, rr)) + abs(dot(dPy, rr)), 0.004);
    float hw = RwyHW, L = RwyLen; float wide = step(22.5, hw);
    float sideW = lerp(0.45, 0.9, wide), cw = lerp(0.45, 0.9, wide);
    float inLen = AW_BAND(s, 0.0, L, fws);
    paintW = max(paintW, AW_BAND(ad, hw - sideW, hw + 0.5, fwd) * inLen);                     // side stripes
    float sc0 = s - 60.0;
    paintW = max(paintW, AW_BAND(d, -0.5 * cw, 0.5 * cw, fwd) * AW_SQW(AW_RED(sc0, 50.0), 50.0, 0.6, fws) * AW_BAND(s, 60.0, L - 60.0, fws)); // centreline 30 m / 20 m
    float rubT = 0.0;
    float a0 = L >= 2400.0 ? 400.0 : (L >= 1500.0 ? 300.0 : (L >= 1200.0 ? 250.0 : 150.0));
    float alen = L >= 2400.0 ? 50.0 : 45.0, aw = L >= 2400.0 ? 10.0 : 6.0, ai = min(9.0, 0.3 * hw);
    float nHalf = hw >= 30.0 ? 8.0 : (hw >= 22.5 ? 6.0 : (hw >= 15.0 ? 4.0 : (hw >= 11.5 ? 3.0 : 2.0)));
    [unroll] for (int e = 0; e < 2; ++e) {
        float t = e == 0 ? s : L - s; float ok = e == 0 ? RwyEnds.x : RwyEnds.y;
        if (ok > 0.5) {
            float a = ad - 1.8;                                                                 // threshold stripes
            paintW = max(paintW, AW_SQW(AW_RED(a, 3.6), 3.6, 0.5, fwd) * AW_BAND(a, 0.0, nHalf * 3.6 - 1.8, fwd) * AW_BAND(t, 6.0, 36.0, fws));
            paintW = max(paintW, step(800.0, L) * AW_BAND(t, a0, a0 + alen, fws) * AW_BAND(ad, ai, ai + aw, fwd));   // aiming point
            float b = ad - ai;
            [unroll] for (int k = 0; k < 6; ++k) {                                              // touchdown zone pairs
                float tk = 150.0 * (k + 1); float nbar = k < 2 ? 3.0 : (k < 4 ? 2.0 : 1.0);
                float keep = step(1200.0, L) * step(50.0, abs(tk - a0)) * step(tk + 22.5, 0.5 * L);
                paintW = max(paintW, keep * AW_BAND(t, tk, tk + 22.5, fws) * AW_SQW(AW_RED(b, 4.5), 4.5, 3.0 / 4.5, fwd) * AW_BAND(b, 0.0, nbar * 4.5 - 1.5, fwd));
            }
            rubT = max(rubT, smoothstep(80.0, 260.0, t) * (1.0 - smoothstep(600.0, 1100.0, t)) * step(0.0, t));
        }
    }
    float across = exp(-pow((ad - 4.5) / 2.6, 2.0)) + 0.5 * exp(-pow(ad / 1.3, 2.0));    // main gear tracks + nose gear
    dens = saturate(rubT * across);
    streak = AW_VN(float2(s / 35.0, d / 0.28), 37u) * 0.65 + AW_VN(float2(s / 9.0, d / 0.09), 41u) * 0.35;
    streak = lerp(streak, 0.5, saturate(fwd / 0.3));
    float kr = 0.6 * dens;
    col *= (1.0 - kr * streak) / max(1.0 - kr * 0.5, 0.2);                                    // mean-preserving: the photo keeps the broad tone
    rough = lerp(rough, 0.7, dens * streak);
}
// ---- taxiways: continuous yellow centreline, edge line where the taxiway edge is a pavement edge
if (kind == 2 || kind == 3) {
    float d = UV2.x; float fwd = AW_FW(d);
    paintY = max(paintY, AW_BAND(d, -0.075, 0.075, fwd));
    if (kind == 2) { float ed = UV2.y; paintY = max(paintY, AW_BAND(ed, 0.30, 0.45, AW_FW(ed)) * AW_BAND(abs(d), 0.5 * UV3.x, 999.0, fwd)); }
}
if (overlay == 1) {                                     // runway holding position: 2 solid (holding side) + 2 dashed lines
    float a = UV3.y; float fwa = AW_FW(a); float d = UV2.x; float fwd = AW_FW(d);
    float lines = AW_SQW(AW_RED(a + 1.2, 0.6), 0.6, 0.5, fwa) * AW_BAND(a, -1.2, 0.9, fwa);
    float dashed = AW_SQW(AW_RED(d + 0.45, 1.8), 1.8, 0.5, fwd);
    paintY = max(paintY, lines * lerp(1.0, dashed, AW_BAND(a, 0.0, 9.0, fwa)) * AW_BAND(abs(d), 0.0, UV3.x - 0.6, fwd));
}
if (overlay == 2) { float ds = UV3.y; paintY = max(paintY, AW_BAND(ds, -0.075, 0.075, AW_FW(ds))); }   // stand lead-in line
// ---- paint: worn retroreflective paint over the pavement texture, under the rubber
float wearN = AW_VN(P / 0.6 + 53.0, 91u);
float wear = 1.0 - 0.35 * smoothstep(0.55, 0.9, wearN) * (1.0 - saturate(fpMin / 0.05));
float rub = 1.0 - 0.75 * dens * streak;
float pw = saturate(paintW * wear * rub), py = saturate(paintY * wear * rub);
float pd = lerp(1.0, clamp(lumD, 0.6, 1.4), 0.5);
col = lerp(col, PaintWhite.rgb * pd, pw);
col = lerp(col, PaintYellow.rgb * pd, py);
rough = lerp(rough, 0.6, max(pw, py));
nb *= 1.0 - 0.7 * max(pw, py);
// ---- far: the photo's own detail once the pixel footprint reaches its GSD (grazing views keep the procedural detail)
float mixP = 0.0;
{
    uint iw, ih; ImgTex.GetDimensions(iw, ih);
    float gsd = max(ImgSizeCm.x / 100.0 / max(iw, 1u), 0.05);
    float meanMip = log2(max(12.0 / gsd, 1.0));                         // same scale as the vertex colour (12 m medians): crisp photo edges
    float3 sharp = ImgTex.SampleGrad(View.MaterialTextureBilinearClampedSampler, ImgUV, ddx(ImgUV), ddy(ImgUV)).rgb;
    float3 mean = ImgTex.SampleLevel(View.MaterialTextureBilinearClampedSampler, ImgUV, meanMip).rgb;
    float3 photo = base * clamp(sharp / max(mean, 0.02), 0.25, 3.0);
    // the photo is a nadir image: only from above (never stretched along grazing eye-level views)
    mixP = saturate(PhotoStrength) * smoothstep(0.25, 0.7, fpMin / gsd) * smoothstep(0.25, 0.6, abs(normalize(CamV).z));
    col = lerp(col, photo, mixP);
}
float3 Nv = normalize(VN);
float2 w2 = (nb.x * ax + nb.y * ay) * (1.0 - smoothstep(0.03, 0.4, fpMin)) * (1.0 - mixP);
float3 bvec = float3(w2, 0.0);
NormalOut = normalize(Nv + bvec - Nv * dot(Nv, bvec));
RoughOut = saturate(lerp(rough, 0.85, mixP));
SpecOut = 0.5;
return saturate(col);
'''


def make(name):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)
    return TOOLS.create_asset(name, BASE, unreal.Material, unreal.MaterialFactoryNew())


class G:
    def __init__(self, mat):
        self.mat = mat

    def node(self, kind, **kw):
        n = EDIT.create_material_expression(self.mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in kw.items():
            n.set_editor_property(k, v)
        return n

    def link(self, a, out, b, inp):
        assert EDIT.connect_material_expressions(a, out, b, inp), (out, inp)

    def op(self, kind, a, b):
        n = self.node(kind); self.link(a, '', n, 'A'); self.link(b, '', n, 'B'); return n

    def mask2(self, src):
        m = self.node('ComponentMask', r=True, g=True, b=False, a=False); self.link(src, '', m, ''); return m

    def scalar(self, name, v):
        return self.node('ScalarParameter', parameter_name=name, default_value=v)

    def vector(self, name, v):
        return self.node('VectorParameter', parameter_name=name, default_value=unreal.LinearColor(*v))

    def texobj(self, name, asset, sampler, wrap=True):
        t = self.node('TextureObjectParameter', parameter_name=name, texture=asset, sampler_type=sampler)
        t.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_WRAP_WORLD_GROUP_SETTINGS if wrap else unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS)
        return t


def build():
    g = G(make('M_AerowaySurfaceV1'))
    g.mat.set_editor_property('tangent_space_normal', False)
    world = g.node('WorldPosition')
    xy = g.mask2(world)
    P = g.op('Divide', xy, g.node('Constant', r=100.))
    vcn = g.node('VertexColor')
    vc = g.node('AppendVector'); g.link(vcn, '', vc, 'A'); g.link(vcn, 'A', vc, 'B')
    img_origin = g.vector('ImageOrigin', (0, 0, 0, 0)); img_size = g.vector('ImageSize', (100000, 100000, 1, 1))
    io = g.mask2(img_origin); isz = g.mask2(img_size)
    img_uv = g.op('Divide', g.op('Subtract', xy, io), isz)
    S = unreal.MaterialSamplerType
    inputs = [
        ('P', P, ''), ('VN', g.node('VertexNormalWS'), ''), ('CamV', g.node('CameraVectorWS'), ''), ('VC', vc, ''),
        ('UV0', g.node('TextureCoordinate', coordinate_index=0), ''), ('UV1', g.node('TextureCoordinate', coordinate_index=1), ''),
        ('UV2', g.node('TextureCoordinate', coordinate_index=2), ''), ('UV3', g.node('TextureCoordinate', coordinate_index=3), ''),
        ('BaseTex', g.texobj('BaseTex', ASSETS.load_asset(f'{TEX}/T_concrete_floor_03_color'), S.SAMPLERTYPE_COLOR), ''),
        ('NormalTex', g.texobj('NormalTex', ASSETS.load_asset(f'{TEX}/T_concrete_floor_03_normal'), S.SAMPLERTYPE_NORMAL), ''),
        ('RoughTex', g.texobj('RoughTex', ASSETS.load_asset(f'{TEX}/T_concrete_floor_03_roughness'), S.SAMPLERTYPE_LINEAR_GRAYSCALE), ''),
        ('ImgTex', g.texobj('TerrainTexture', unreal.load_object(None, '/Engine/EngineResources/DefaultTexture.DefaultTexture'), S.SAMPLERTYPE_COLOR, False), ''),
        ('ImgUV', img_uv, ''), ('ImgSizeCm', isz, ''),
        ('ScanMean', g.vector('ScanMean', (.28, .2, .15, 1)), ''), ('TileM', g.scalar('TileM', 2.5), ''),
        ('StripJU', g.scalar('StripJU', 6.), ''), ('StripJV', g.scalar('StripJV', 7.5), ''),
        ('ApronJU', g.scalar('ApronJU', 5.), ''), ('ApronJV', g.scalar('ApronJV', 5.), ''),
        ('JointW', g.scalar('JointW', .016), ''), ('SlabVar', g.scalar('SlabVar', .035), ''), ('LaneSeamM', g.scalar('LaneSeamM', 0.), ''),
        ('HueKeep', g.scalar('HueKeep', .12), ''), ('RoughMul', g.scalar('RoughMul', 1.), ''),
        ('IsRunway', g.scalar('IsRunway', 0.), ''), ('RwyDir', g.vector('RwyDir', (1, 0, 0, 0)), ''),
        ('RwyS0', g.scalar('RwyS0', 0.), ''), ('RwyC0', g.scalar('RwyC0', 0.), ''), ('RwyLen', g.scalar('RwyLen', 0.), ''),
        ('RwyHW', g.scalar('RwyHW', 22.5), ''), ('RwyEnds', g.vector('RwyEnds', (0, 0, 0, 0)), ''),
        ('PaintWhite', g.vector('PaintWhite', (.62, .62, .6, 1)), ''), ('PaintYellow', g.vector('PaintYellow', (.62, .42, .045, 1)), ''),
        ('PhotoStrength', g.scalar('PhotoStrength', 0.), ''),
    ]
    custom = g.node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, code=HLSL, description='AerowaySurfaceV1')
    ins = []
    for name, _, _ in inputs:
        it = unreal.CustomInput(); it.set_editor_property('input_name', name); ins.append(it)
    custom.set_editor_property('inputs', ins)
    outs = []
    for name, typ in (('NormalOut', 'CMOT_FLOAT3'), ('RoughOut', 'CMOT_FLOAT1'), ('SpecOut', 'CMOT_FLOAT1')):
        o = unreal.CustomOutput(); o.set_editor_property('output_name', name)
        o.set_editor_property('output_type', getattr(unreal.CustomMaterialOutputType, typ)); outs.append(o)
    custom.set_editor_property('additional_outputs', outs)
    for name, src, out in inputs:
        g.link(src, out, custom, name)
    assert EDIT.connect_material_property(custom, '', unreal.MaterialProperty.MP_BASE_COLOR)
    assert EDIT.connect_material_property(custom, 'NormalOut', unreal.MaterialProperty.MP_NORMAL)
    assert EDIT.connect_material_property(custom, 'RoughOut', unreal.MaterialProperty.MP_ROUGHNESS)
    assert EDIT.connect_material_property(custom, 'SpecOut', unreal.MaterialProperty.MP_SPECULAR)
    EDIT.layout_material_expressions(g.mat); EDIT.recompile_material(g.mat); assert ASSETS.save_loaded_asset(g.mat)
    unreal.log('TRUTHTRACKS_AEROWAY_MATERIAL M_AerowaySurfaceV1')


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    build()
    unreal.log('TRUTHTRACKS_AEROWAY_SURFACES_V1_AUTHORED')
except Exception:
    unreal.log_error('TRUTHTRACKS_AEROWAY_SURFACES_V1_FAILED ' + traceback.format_exc())
