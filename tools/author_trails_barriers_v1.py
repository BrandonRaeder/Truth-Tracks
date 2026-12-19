"""MIT. UE entry: author M_TrailSurfaceV1 and M_BarrierV1 under /Game/Materials/TrailsBarriersV1 (original procedural work).

Run via tools/run_author_trails_barriers_v1.py (wrapped in tools/ue_lock.py). Only scenes with the trails_barriers_v1 key
(tools/prepare_trails_barriers_v1.py, Source/TruthTracks/TruthTrailsBarriers.cpp) use them; no existing material changes.

M_TrailSurfaceV1 (masked, temporal dither; world-space normal): vertex colour rgb = sqrt(linear albedo) from the imagery
(type from OSM, colour from imagery), a = flags (1 roots, 2 paved); uv0 = (across m, along m mod 64), uv1 = (half width,
edge feather), uv2 = (ruts, centre-strip half width), uv3 = (exposed rock, wetness).
  colour = vertex albedo x CC0 scan detail (luminance normalised to the scan mean + HueKeep of its hue) x 9 m macro noise
           x worn centre / loose edge tone; wheel ruts (darker, compacted, cross-slope groove normal); exposed rock patches
           (scene rock-class scan, regional rock albedo); roots across forest trails; puddles in ruts / trail lows by wetness
  edge   = static ragged cut (three noise octaves) a quarter of the feather beyond the half width, darker loose rim; the
           centre strip opened the same way: the ground class (and its grass) shows through. No temporal dither (dithered
           GBuffer edges darkened under Lumen)
  far    = seen from above at the photo GSD: vertex colour x photo / its 12 m mean (the photo's own trail), as GroundClassV3
M_BarrierV1 (masked, temporal dither; tangent-space normal): instanced Engine cube / cylinder pieces; per-instance custom data
  0-2 linear colour, 3-5 piece size (m, mesh local X Y Z). Box-mapped in the piece frame (texel density constant on every
  piece). Kind 0 = CC0 scan (stone / brick / concrete / planks; luminance detail x instance colour), 1 = chain-link diamond
  mesh, 2 = vertical bars / pickets, 3 = plain metal / paint. Patterns are box-filtered against the pixel footprint (a
  distant chain-link fence is a faint grey veil of the right coverage, not a shimmering moire).
"""
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Materials/TrailsBarriersV1'
TEX = '/Game/Materials/SurfacesV3'

COMMON = r'''
#define TR_HASH(C, SEED) (float((((asuint(int((C).x)) * 1597334677u) ^ (asuint(int((C).y)) * 3812015801u) ^ (SEED)) * 2246822519u >> 8) & 0x00ffffffu) / 16777216.0)
#define TR_S(F) ((F) * (F) * (3.0 - 2.0 * (F)))
#define TR_VN(Q, SEED) lerp(lerp(TR_HASH(floor(Q), SEED), TR_HASH(floor(Q) + float2(1, 0), SEED), TR_S(frac(Q)).x), lerp(TR_HASH(floor(Q) + float2(0, 1), SEED), TR_HASH(floor(Q) + float2(1, 1), SEED), TR_S(frac(Q)).x), TR_S(frac(Q)).y)
#define TR_SAMPLE(T, U, DX, DY) T.SampleGrad(GetMaterialSharedSampler(T##Sampler, View.MaterialTextureBilinearWrapedSampler), U, DX, DY)
float3 W3 = float3(0.2126, 0.7152, 0.0722);
'''

TRAIL = COMMON + r'''
// ---- TrailSurfaceV1 (MIT)
int flags = (int)round(VC.a * 255.0);
bool roots = (flags & 1) != 0; bool paved = (flags & 2) != 0; bool litter = (flags & 4) != 0; bool relative = (flags & 8) != 0;
float a = UV0.x, along = UV0.y, hw = max(UV1.x, 0.1), fe = max(UV1.y, 0.02);
float ruts = UV2.x, strip = UV2.y, rocky = UV3.x, wet = UV3.y;
float ad = abs(a);
float2 dPx = ddx(P), dPy = ddy(P);
float fpMin = max(min(length(dPx), length(dPy)), 1e-4);
float fwa = max(abs(ddx(a)) + abs(ddy(a)), 1e-4);
float fwl = max(abs(ddx(along)) + abs(ddy(along)), 1e-4);
// world-space direction of increasing |across| (for groove normals): grad(a) from screen derivatives
float det2 = dPx.x * dPy.y - dPx.y * dPy.x;
float2 ga = abs(det2) > 1e-10 ? float2(dPy.y * ddx(a) - dPx.y * ddy(a), -dPy.x * ddx(a) + dPx.x * ddy(a)) / det2 : float2(0, 0);
ga = length(ga) > 1e-5 ? normalize(ga) : float2(0, 0);
float sgn = a >= 0.0 ? 1.0 : -1.0;
// ---- CC0 scan detail: two hash-offset copies per 3-tile cell (no visible repeat)
float2 q = P / TileM, gx = dPx / TileM, gy = dPy / TileM;
float2 cA = floor(q / 3.0), cB = floor(q / 3.0 + 0.5);
float2 oA = float2(TR_HASH(cA, 101u), TR_HASH(cA, 211u)) * 7.0, oB = float2(TR_HASH(cB, 307u), TR_HASH(cB, 401u)) * 7.0;
float2 fA = frac(q / 3.0), fB = frac(q / 3.0 + 0.5);
float dA = min(min(fA.x, 1.0 - fA.x), min(fA.y, 1.0 - fA.y)), dB = min(min(fB.x, 1.0 - fB.x), min(fB.y, 1.0 - fB.y));
float wA = dA * dA / max(dA * dA + dB * dB, 1e-5);
float3 sc = lerp(TR_SAMPLE(BaseTex, q + oB, gx, gy).rgb, TR_SAMPLE(BaseTex, q + oA, gx, gy).rgb, wA);
float2 sn = lerp(TR_SAMPLE(NormalTex, q + oB, gx, gy).rg, TR_SAMPLE(NormalTex, q + oA, gx, gy).rg, wA) * 2.0 - 1.0;
float sr = lerp(TR_SAMPLE(RoughTex, q + oB, gx, gy).r, TR_SAMPLE(RoughTex, q + oA, gx, gy).r, wA);
float lumD = dot(sc, W3) / max(dot(ScanMean, W3), 1e-3);
float3 det = clamp(lerp(lumD.xxx, sc / max(ScanMean, 1e-3), HueKeep), 0.3, 2.5);
float3 base = VC.rgb * VC.rgb;
float macro = 0.94 + 0.12 * TR_VN(P / 9.0 + 311.0, 17u);
float3 col = base * det * macro;
float rough = saturate(sr);
float2 nb = sn * 0.7;
// ---- worn, compacted centre vs loose edges (unpaved)
float centre = 1.0 - saturate(ad / hw);
if (!paved) col *= 1.0 + 0.07 * centre - 0.06 * saturate((ad - 0.6 * hw) / (0.4 * hw));
// ---- wheel ruts (tracks): two lanes at the vehicle half gauge
float rut = 0.0;
if (ruts > 0.01) {
    float g = min(0.78, 0.62 * hw);
    float wob = (TR_VN(P / 4.0 + 17.0, 23u) - 0.5) * 0.16;
    float rdd = ad - g + wob;
    float rw = 0.30;
    rut = ruts * (1.0 - smoothstep(0.35 * rw, rw + fwa, abs(rdd)));
    rut = lerp(rut, ruts * 0.45, saturate(fwa / 0.5));                  // unresolved: the rut lanes' mean
    col *= 1.0 - 0.2 * rut;
    rough = lerp(rough, rough * 0.85, rut);
    float slope = ruts * (abs(rdd) < rw ? -sign(rdd) * (1.0 - abs(rdd) / rw) : 0.0) * 0.35;  // groove walls
    nb += ga * sgn * slope * (1.0 - saturate(fpMin / 0.08));
}
// ---- exposed rock (eroded / alpine / rough trails)
float rockM = 0.0;
if (rocky > 0.01) {
    float rn = TR_VN(P / 0.8 + 41.0, 83u) * 0.65 + TR_VN(P / 0.27 + 7.0, 89u) * 0.35;
    float thr = 1.0 - 0.6 * rocky;
    rockM = smoothstep(thr, thr + 0.07, rn) * (1.0 - smoothstep(hw * 0.75, hw + 0.5 * fe, ad + 0.08));
    float2 rq = P / RockTileM; float2 rgx = dPx / RockTileM, rgy = dPy / RockTileM;
    float3 rs = TR_SAMPLE(RockTex, rq + oA * 0.31, rgx, rgy).rgb;
    float2 rnm = TR_SAMPLE(RockNTex, rq + oA * 0.31, rgx, rgy).rg * 2.0 - 1.0;
    float rl = clamp(dot(rs, W3) / max(dot(RockMean, W3), 1e-3), 0.35, 2.2);
    col = lerp(col, RockAlb * rl * macro, rockM);
    nb = lerp(nb, rnm * 1.1, rockM);
    rough = lerp(rough, 0.75, rockM);
}
// ---- roots across forest trails (along cells)
if (roots && !paved) {
    float cellL = 1.7; float cs = floor(along / cellL);
    float h1 = TR_HASH(float2(cs, 3.0), 61u);
    if (h1 < 0.42) {
        float off = (TR_HASH(float2(cs, 5.0), 67u) * 0.6 + 0.2) * cellL;
        float tilt = (TR_HASH(float2(cs, 7.0), 71u) - 0.5) * 0.9;
        float d = abs(along - cs * cellL - off - a * tilt - sin(a * 3.1 + h1 * 20.0) * 0.08);
        float rw = 0.025 + 0.035 * TR_HASH(float2(cs, 9.0), 73u);
        float rootM = (1.0 - smoothstep(rw, rw + fwl, d)) * (1.0 - smoothstep(hw * 0.85, hw + 0.5 * fe, ad));
        rootM *= 1.0 - saturate(fpMin / 0.06);
        col = lerp(col, float3(0.05, 0.032, 0.02) * (0.8 + 0.4 * TR_VN(P / 0.3, 79u)), rootM * 0.9);
        rough = lerp(rough, 0.55, rootM);
    }
}
// ---- puddles (in ruts on tracks, trail lows on paths) and general dampness
float pud = 0.0;
float damp = saturate(max(WxWet, 0.3 * wet));                   // weather v2 wetness; dry weather keeps a climate dampness
float pondAmt = saturate(WxPuddles) * (0.35 + 0.65 * wet);      // weather v2 puddles x site susceptibility (climate, flat)
if (damp > 0.01 || pondAmt > 0.01) {
    float pn = TR_VN(P / 1.6 + 91.0, 97u) * 0.7 + TR_VN(P / 0.45 + 13.0, 101u) * 0.3;
    float zone = ruts > 0.05 ? saturate(rut / max(ruts, 1e-3)) : (1.0 - smoothstep(hw * 0.45, hw * 0.85, ad));
    float pthr = 1.0 - 0.42 * pondAmt;
    pud = pondAmt > 0.01 ? smoothstep(pthr, pthr + 0.025, pn) * zone * (paved ? 0.3 : 1.0) : 0.0;
    col *= 1.0 - (paved ? 0.08 : 0.3) * damp;
    rough = lerp(rough, rough * 0.7, damp);
    col = lerp(col, col * 0.32, pud);
    rough = lerp(rough, 0.04, pud);
    nb *= 1.0 - pud;
}
// ---- edges (v2). Two components share this graph: the tread core (opaque masked, AlphaCore: a clean cut inside the
// tread - no dither, dithered GBuffer edges darkened under Lumen in v1) and a DBuffer mesh decal (AlphaSoft) that fades the
// tread into the ground class over the feather with noise-modulated opacity, litter openings under canopy and scattered
// loose grains at the margin. The decal writes no depth, so the transition has no depth step and no shading artefact.
float n1 = TR_VN(P / 0.4 + 3.0, 5u), n2 = TR_VN(P / 2.3 + 9.0, 11u), n3 = TR_VN(P / 0.11 + 5.0, 13u);
float rag = paved ? 0.0 : ((n1 - 0.5) * 0.6 + (n2 - 0.5) * 0.9 + (n3 - 0.5) * 0.25 * (1.0 - saturate(fpMin / 0.05))) * fe;
float lit = litter && !paved ? 1.0 : 0.0;
// core: inside the tread, narrower under canopy (litter encroaches)
// v3: a narrow core (labels / depth) well inside the decal's fully opaque zone: no visible core boundary
float coreW = paved ? hw : hw * (0.5 - 0.15 * lit);
float alphaCore = ad < coreW ? 1.0 : 0.0;
// soft margin: full opacity up to the core, noise-modulated fade to 0 at hw + feather
float t = ad + rag;
float soft = paved ? 1.0 - smoothstep(hw - 0.01, hw + fe, ad) : 1.0 - smoothstep(hw * 0.92, hw + fe, t);
soft = pow(saturate(soft), 1.3);
// litter openings in the tread under canopy (more toward the edges): the ground class' needles / leaves show through
float hole = lit * smoothstep(0.55, 0.72, TR_VN(P / 0.33 + 41.0, 37u) * 0.6 + TR_VN(P / 1.1 + 17.0, 43u) * 0.4) * (0.35 + 0.65 * saturate(ad / max(hw, 0.05))) * step(coreW + 0.08, ad);
soft *= 1.0 - hole;
// loose grains / crumbs scattered beyond the tread edge (box-filtered away once sub-pixel)
float2 gc = floor(P / 0.035);
float grain = step(0.86, TR_HASH(gc, 151u)) * (1.0 - smoothstep(hw + 0.2 * fe, hw + 1.1 * fe, ad)) * step(hw * 0.9, ad);
grain *= 1.0 - saturate(fpMin / 0.02);
soft = max(soft, grain * 0.85);
if (!paved) col *= 1.0 - 0.12 * saturate((t - hw * 0.8) / max(fe, 0.05)) * (1.0 - grain);   // trampled, shaded rim
if (strip > 0.01) {
    float sn2 = (TR_VN(P / 0.7 + 21.0, 29u) - 0.5) * 0.25 + (n3 - 0.5) * 0.06;
    alphaCore *= ad + sn2 > strip * 1.25 ? 1.0 : 0.0;
    soft *= smoothstep(strip * 0.55, strip * 1.3, ad + sn2);
}
// ---- far: the photo's own detail once the pixel footprint reaches its GSD (grazing views keep the procedural detail)
float mixP = 0.0;
{
    uint iw, ih; ImgTex.GetDimensions(iw, ih);
    float gsd = max(ImgSizeCm.x / 100.0 / max(iw, 1u), 0.05);
    float meanMip = log2(max(12.0 / gsd, 1.0));
    float3 sharp = ImgTex.SampleGrad(View.MaterialTextureBilinearClampedSampler, ImgUV, ddx(ImgUV), ddy(ImgUV)).rgb;
    float3 mean = ImgTex.SampleLevel(View.MaterialTextureBilinearClampedSampler, ImgUV, meanMip).rgb;
    float3 photo = base * clamp(sharp / max(mean, 0.02), 0.25, 3.0);
    mixP = saturate(PhotoStrength) * smoothstep(0.25, 0.7, fpMin / gsd) * smoothstep(0.25, 0.6, abs(normalize(CamV).z));
    col = lerp(col, photo, mixP);
}
float3 Nv = normalize(VN);
float2 w2 = nb * (1.0 - smoothstep(0.03, 0.4, fpMin)) * (1.0 - mixP);
float3 bvec = float3(w2, 0.0);
NormalOut = normalize(Nv + bvec - Nv * dot(Nv, bvec));
RoughOut = saturate(lerp(max(rough, 0.04), 0.9, mixP * (1.0 - pud)));
SpecOut = 0.5;
if (EdgeHard > 0.5) { alphaCore = (ad < hw && (strip < 0.01 || ad > strip)) ? 1.0 : 0.0; soft = 0.0; }   // diagnostic: TT_TRAILS_EDGE=hard
if (DebugFlat > 0.5) col = base;   // diagnostic: TT_TRAILS_FLAT=1 (vertex albedo only)
AlphaOut = alphaCore;
SoftOut = saturate(soft) * (relative ? RelOpacity : 1.0);   // relative treads keep 40 % of the rendered ground
return saturate(col);
'''

BARRIER = COMMON + r'''
// ---- BarrierV1 (MIT): box mapping in the piece frame (metres)
float3 sz = max(CD1, 0.001);
float3 s = LP / 100.0 * sz;
float3 an = abs(LN);
bool top = an.z > 0.5;
bool sideX = !top && an.x > an.y;                  // end faces (normal along the piece length)
float2 uv = top ? s.xy : (sideX ? s.yz : s.xz);
if (Rot90 > 0.5) uv = uv.yx;
float2 dux = ddx(uv), duy = ddy(uv);
float fp = max(length(dux) + length(duy), 1e-4);
float3 col = CD0;
float rough = RoughP;
float3 nrm = float3(0, 0, 1);
float alpha = 1.0;
if (HasScan > 0.5) {
    float2 q = uv / TileM;
    float2 o = float2(Rnd, frac(Rnd * 7.31 + 0.17)) * 5.0;   // per-piece scan offset: no repeat between pieces
    float3 sc = TR_SAMPLE(BaseTex, q + o, dux / TileM, duy / TileM).rgb;
    float2 sn = TR_SAMPLE(NormalTex, q + o, dux / TileM, duy / TileM).rg * 2.0 - 1.0;
    float sr = TR_SAMPLE(RoughTex, q + o, dux / TileM, duy / TileM).r;
    float lumD = clamp(dot(sc, W3) / max(dot(ScanMean, W3), 1e-3), 0.3, 2.5);
    col = CD0 * lerp(lumD.xxx, clamp(sc / max(ScanMean, 1e-3), 0.3, 2.5), 0.12);
    rough = sr;
    nrm = normalize(float3(sn * 0.8, 1.0));
}
float noise = TR_VN(P.xy / 0.5 + P.z / 0.7, 7u);
if (HasScan < 0.5) col *= 0.93 + 0.14 * noise;
int kind = (int)round(Kind);
if (kind == 1) {                                         // chain-link diamonds on the panel faces
    if (top || sideX) { alpha = 0.0; }
    else {
        float2 d45 = float2(uv.x + uv.y, uv.x - uv.y) * 0.70710678 / Pitch;
        float fw = fp * 0.70710678 / Pitch;
        float2 f = abs(frac(d45) - 0.5);                     // 0.5 on the wires
        float w = BarW / Pitch;
        float2 on = saturate((f - (0.5 - w) + 0.5 * fw) / max(fw, 1e-4));
        float cov = 1.0 - (1.0 - on.x) * (1.0 - on.y);
        float avg = 1.0 - (1.0 - 2.0 * w) * (1.0 - 2.0 * w);
        alpha = lerp(cov, avg, saturate(fw * 2.0 - 0.5));
        nrm = float3(0, 0, 1);
        rough = 0.45;
    }
}
if (kind == 2) {                                         // vertical bars / pickets along the piece length
    if (sideX) { alpha = 1.0; }
    else {
        float u = (top ? s.x : uv.x) / Pitch; float fw = (top ? max(abs(ddx(s.x)) + abs(ddy(s.x)), 1e-4) : fp) / Pitch;
        float w = BarW / Pitch;
        float x = frac(u);
        float on = saturate((min(x, 1.0 - x) * -1.0 + 0.5 * w + 0.5 * fw) / max(fw, 1e-4));
        alpha = lerp(on, w, saturate(fw * 2.0 - 0.5));
    }
}
if (kind == 3) { rough = RoughP * (0.85 + 0.3 * noise); }
NormalOut = nrm;
RoughOut = saturate(rough);
AlphaOut = saturate(alpha);
return saturate(col);
'''

DITHER = ('float n = frac(52.9829189 * frac(dot(Parameters.SvPosition.xy + float(View.StateFrameIndexMod8) * float2(47.0, 17.0), '
          'float2(0.06711056, 0.00583715)))); return saturate(M) > n ? 1.0 : 0.0;')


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

    def mask(self, src, r=True, g=True, b=False, a=False):
        m = self.node('ComponentMask', r=r, g=g, b=b, a=a); self.link(src, '', m, ''); return m

    def scalar(self, name, v):
        return self.node('ScalarParameter', parameter_name=name, default_value=v)

    def vector(self, name, v):
        return self.node('VectorParameter', parameter_name=name, default_value=unreal.LinearColor(*v))

    def texobj(self, name, asset, sampler, wrap=True):
        t = self.node('TextureObjectParameter', parameter_name=name, texture=asset, sampler_type=sampler)
        t.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_WRAP_WORLD_GROUP_SETTINGS if wrap else unreal.SamplerSourceMode.SSM_CLAMP_WORLD_GROUP_SETTINGS)
        return t

    def custom(self, code, inputs, outputs, desc, out_type='CMOT_FLOAT3'):
        c = self.node('Custom', output_type=getattr(unreal.CustomMaterialOutputType, out_type), code=code, description=desc)
        ins = []
        for name, _, _ in inputs:
            it = unreal.CustomInput(); it.set_editor_property('input_name', name); ins.append(it)
        c.set_editor_property('inputs', ins)
        outs = []
        for name, typ in outputs:
            o = unreal.CustomOutput(); o.set_editor_property('output_name', name)
            o.set_editor_property('output_type', getattr(unreal.CustomMaterialOutputType, typ)); outs.append(o)
        c.set_editor_property('additional_outputs', outs)
        for name, src, out in inputs:
            self.link(src, out, c, name)
        return c

    def dither(self, src, pin):
        d = self.custom(DITHER, [('M', src, pin)], [], 'TemporalDither', 'CMOT_FLOAT1')
        assert EDIT.connect_material_property(d, '', unreal.MaterialProperty.MP_OPACITY_MASK)


def tex(name, kind):
    a = ASSETS.load_asset(f'{TEX}/T_{name}_{kind}')
    assert a, name
    return a


def build_trail(name='M_TrailSurfaceV1', decal=False):
    g = G(make(name))
    g.mat.set_editor_property('tangent_space_normal', False)
    if decal:   # DBuffer mesh decal: soft tread-to-ground margin (no depth write -> no Lumen / AO edge artefacts)
        g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_TRANSLUCENT)   # before the domain (as author_weather_v1)
        g.mat.set_editor_property('material_domain', unreal.MaterialDomain.MD_DEFERRED_DECAL)
    else:
        g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED)
        g.mat.set_editor_property('opacity_mask_clip_value', .5)
    world = g.node('WorldPosition')
    xy = g.mask(world)
    P = g.op('Divide', xy, g.node('Constant', r=100.))
    vcn = g.node('VertexColor')
    vc = g.node('AppendVector'); g.link(vcn, '', vc, 'A'); g.link(vcn, 'A', vc, 'B')
    io = g.mask(g.vector('ImageOrigin', (0, 0, 0, 0))); isz = g.mask(g.vector('ImageSize', (100000, 100000, 1, 1)))
    img_uv = g.op('Divide', g.op('Subtract', xy, io), isz)
    S = unreal.MaterialSamplerType
    inputs = [
        ('P', P, ''), ('VN', g.node('VertexNormalWS'), ''), ('CamV', g.node('CameraVectorWS'), ''), ('VC', vc, ''),
        ('UV0', g.node('TextureCoordinate', coordinate_index=0), ''), ('UV1', g.node('TextureCoordinate', coordinate_index=1), ''),
        ('UV2', g.node('TextureCoordinate', coordinate_index=2), ''), ('UV3', g.node('TextureCoordinate', coordinate_index=3), ''),
        ('BaseTex', g.texobj('BaseTex', tex('brown_mud_dry', 'color'), S.SAMPLERTYPE_COLOR), ''),
        ('NormalTex', g.texobj('NormalTex', tex('brown_mud_dry', 'normal'), S.SAMPLERTYPE_NORMAL), ''),
        ('RoughTex', g.texobj('RoughTex', tex('brown_mud_dry', 'roughness'), S.SAMPLERTYPE_LINEAR_GRAYSCALE), ''),
        ('RockTex', g.texobj('RockTex', tex('rocks_ground_09', 'color'), S.SAMPLERTYPE_COLOR), ''),
        ('RockNTex', g.texobj('RockNTex', tex('rocks_ground_09', 'normal'), S.SAMPLERTYPE_NORMAL), ''),
        ('ImgTex', g.texobj('TerrainTexture', unreal.load_object(None, '/Engine/EngineResources/DefaultTexture.DefaultTexture'), S.SAMPLERTYPE_COLOR, False), ''),
        ('ImgUV', img_uv, ''), ('ImgSizeCm', isz, ''),
        ('ScanMean', g.vector('ScanMean', (.2, .12, .06, 1)), ''), ('TileM', g.scalar('TileM', 1.3), ''),
        ('RockMean', g.vector('RockMean', (.24, .21, .18, 1)), ''), ('RockTileM', g.scalar('RockTileM', 3.), ''),
        ('RockAlb', g.vector('RockAlb', (.22, .21, .19, 1)), ''), ('HueKeep', g.scalar('HueKeep', .15), ''),
        ('PhotoStrength', g.scalar('PhotoStrength', 0.), ''), ('EdgeHard', g.scalar('EdgeHard', 0.), ''),
        ('WxWet', g.scalar('WxWet', 0.), ''), ('WxPuddles', g.scalar('WxPuddles', 0.), ''), ('DebugFlat', g.scalar('DebugFlat', 0.), ''), ('RelOpacity', g.scalar('RelOpacity', .6), ''),
    ]
    custom = g.custom(TRAIL, inputs, [('NormalOut', 'CMOT_FLOAT3'), ('RoughOut', 'CMOT_FLOAT1'), ('SpecOut', 'CMOT_FLOAT1'), ('AlphaOut', 'CMOT_FLOAT1'),
                                      ('SoftOut', 'CMOT_FLOAT1')], 'TrailSurfaceV1')
    assert EDIT.connect_material_property(custom, '', unreal.MaterialProperty.MP_BASE_COLOR)
    if not decal:   # v3: the decal keeps the ground's own normal (a written decal normal was lit as if facing up: bright treads on slopes)
        assert EDIT.connect_material_property(custom, 'NormalOut', unreal.MaterialProperty.MP_NORMAL)
    assert EDIT.connect_material_property(custom, 'RoughOut', unreal.MaterialProperty.MP_ROUGHNESS)
    if decal:
        assert EDIT.connect_material_property(custom, 'SoftOut', unreal.MaterialProperty.MP_OPACITY)
    else:
        assert EDIT.connect_material_property(custom, 'SpecOut', unreal.MaterialProperty.MP_SPECULAR)
        assert EDIT.connect_material_property(custom, 'AlphaOut', unreal.MaterialProperty.MP_OPACITY_MASK)
    EDIT.layout_material_expressions(g.mat); EDIT.recompile_material(g.mat); assert ASSETS.save_loaded_asset(g.mat)
    unreal.log('TRUTHTRACKS_TRAILS_MATERIAL ' + name)


def build_barrier():
    g = G(make('M_BarrierV1'))
    g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED)
    g.mat.set_editor_property('opacity_mask_clip_value', .5)
    g.mat.set_editor_property('two_sided', False)
    for flag in ('used_with_instanced_static_meshes',):
        g.mat.set_editor_property(flag, True)
    cd = []
    for i in range(6):
        cd.append(g.node('PerInstanceCustomData', data_index=i, const_default_value=(.4 if i < 3 else 1.)))
    def v3(a, b, c):
        ab = g.node('AppendVector'); g.link(a, '', ab, 'A'); g.link(b, '', ab, 'B')
        abc = g.node('AppendVector'); g.link(ab, '', abc, 'A'); g.link(c, '', abc, 'B'); return abc
    S = unreal.MaterialSamplerType
    # piece-local normal in the pixel shader: world normal -> instance local (dominant axis picks the box-mapping face)
    ln = g.node('Transform', transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_WORLD,
                transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_LOCAL)
    g.link(g.node('VertexNormalWS'), '', ln, '')
    plank = '/Game/Buildings/MaterialV2/Textures/T_weathered_plank_siding'
    inputs = [
        ('LP', g.node('LocalPosition'), ''), ('Rnd', g.node('PerInstanceRandom'), ''), ('LN', ln, ''), ('P', g.op('Divide', g.node('WorldPosition'), g.node('Constant', r=100.)), ''),
        ('CD0', v3(cd[0], cd[1], cd[2]), ''), ('CD1', v3(cd[3], cd[4], cd[5]), ''),
        ('BaseTex', g.texobj('BaseTex', ASSETS.load_asset(plank + '_color'), S.SAMPLERTYPE_COLOR), ''),
        ('NormalTex', g.texobj('NormalTex', ASSETS.load_asset(plank + '_normal'), S.SAMPLERTYPE_NORMAL), ''),
        ('RoughTex', g.texobj('RoughTex', ASSETS.load_asset(plank + '_roughness'), S.SAMPLERTYPE_LINEAR_GRAYSCALE), ''),
        ('ScanMean', g.vector('ScanMean', (.2, .2, .2, 1)), ''), ('TileM', g.scalar('TileM', 1.), ''),
        ('Kind', g.scalar('Kind', 0.), ''), ('Pitch', g.scalar('Pitch', .06), ''), ('BarW', g.scalar('BarW', .004), ''),
        ('Rot90', g.scalar('Rot90', 0.), ''), ('HasScan', g.scalar('HasScan', 0.), ''), ('RoughP', g.scalar('RoughP', .55), ''),
    ]
    custom = g.custom(BARRIER, inputs, [('NormalOut', 'CMOT_FLOAT3'), ('RoughOut', 'CMOT_FLOAT1'), ('AlphaOut', 'CMOT_FLOAT1')], 'BarrierV1')
    assert EDIT.connect_material_property(custom, '', unreal.MaterialProperty.MP_BASE_COLOR)
    assert EDIT.connect_material_property(custom, 'NormalOut', unreal.MaterialProperty.MP_NORMAL)
    assert EDIT.connect_material_property(custom, 'RoughOut', unreal.MaterialProperty.MP_ROUGHNESS)
    assert EDIT.connect_material_property(g.node('Constant', r=.5), '', unreal.MaterialProperty.MP_SPECULAR)
    g.dither(custom, 'AlphaOut')
    EDIT.layout_material_expressions(g.mat); EDIT.recompile_material(g.mat); assert ASSETS.save_loaded_asset(g.mat)
    unreal.log('TRUTHTRACKS_TRAILS_MATERIAL M_BarrierV1')


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    build_trail()
    build_trail('M_TrailDecalV1', decal=True)
    build_barrier()
    unreal.log('TRUTHTRACKS_TRAILS_BARRIERS_V1_AUTHORED')
except Exception:
    unreal.log_error('TRUTHTRACKS_TRAILS_BARRIERS_V1_FAILED ' + traceback.format_exc())
