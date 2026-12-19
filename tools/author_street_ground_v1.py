"""MIT. UE entry: author street ground v1 materials under /Game/Materials/StreetGroundV1 (original procedural work).

Run via tools/run_author_street_ground_v1.py (wrapped in tools/ue_lock.py). Only scenes with the street_ground_v1 key
(tools/prepare_street_ground_v1.py) use these materials; no existing material is modified.

  M_StreetSurfaceV1  opaque: a CC0 scan (texture parameters BaseTex / NormalTex / RoughTex from /Game/Materials/SurfacesV3,
                     tiled in the layer's road-aligned UV metres / TileM) supplies detail only: luminance normalised to the
                     scan's own mean (ScanMean) with 15 % of its hue (HueKeep); colour = vertex colour (sqrt-encoded linear
                     albedo from the imagery / regional prior) x a 11 m world-noise macro variation. Pattern 1 = slabs with
                     tooled joints every JointU x JointV m (per-slab tone SlabVar, groove normal), 2 = stones in a row (joints
                     along u only: kerb stones, gutter pans). UV1.x = 1 paints alternating kerb stripes (PaintA / PaintB every
                     StripeM, worn by noise); UV1.y = per-group seed.
                     Street surfaces v2 (Role, set natively per layer kind: 1 sidewalk, 2 kerb / edging, 3 gutter, 4
                     carriageway): cast-in-place slabs get saw-cut or tooled joints (trowelled margin) per street, an
                     expansion joint every 4th (wider, dark filler), broom / tining strokes across the travel direction,
                     replaced (lighter), cracked and heaved slabs; mean-neutral stains; gum spots on walks (denser at the
                     kerb) and a kerb-side dust band; gutter flow line, silt edge and grit / leaf debris; kerb-face grime
                     and tyre scuffs. Every feature fades to its mean once smaller than a pixel (altitude keeps the
                     imagery colour).
  M_StreetEdgeV1    the same graph, masked: opacity = vertex alpha through a temporal dither (TSR resolves a soft fade into
                     the terrain) for shoulders, unpaved road edges and verge berms.
"""
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Materials/StreetGroundV1'
TEX = '/Game/Materials/SurfacesV3'

COMMON = r'''
#define TT_H2(vv) frac(sin(dot(vv, float2(127.1, 311.7))) * 43758.5453)
#define TT_S(ff) ((ff) * (ff) * (3 - 2 * (ff)))
#define TT_VN(qq) (lerp(lerp(TT_H2(floor(qq)), TT_H2(floor(qq) + float2(1, 0)), TT_S(frac(qq)).x), lerp(TT_H2(floor(qq) + float2(0, 1)), TT_H2(floor(qq) + float2(1, 1)), TT_S(frac(qq)).x), TT_S(frac(qq)).y))
#define TT_FBM(qq) (0.5 * TT_VN(qq) + 0.25 * TT_VN((qq) * 2.03 + 17.1) + 0.125 * TT_VN((qq) * 4.01 + 31.7) + 0.0625 * TT_VN((qq) * 8.07 + 5.3))
'''

SURFACE = r'''
float3 albedo = VC.rgb * VC.rgb;                                   // vertex colour = sqrt(linear albedo)
float3 w = float3(0.2126, 0.7152, 0.0722);
float lumS = dot(C, w);
float lumM = max(dot(ScanMean, w), 1e-3);
float l = lumS / lumM;
float3 d = lerp(float3(l, l, l), C / max(ScanMean, 1e-3), HueKeep);
d = clamp(d, 0.0, 3.0);
float macro = 0.93 + 0.14 * TT_FBM(P / 11.0 + UV1.y);
float3 c = albedo * d * macro;
float rough = saturate(R * RoughMul);
float gx = 0.0, gy = 0.0;
// v2 street wear. Footprint (m / pixel, coarsest axis) fades every feature smaller than a pixel to its mean, so the
// imagery colour (vertex colour) is what remains from altitude.
float fpx = max(max(length(float2(ddx(UV.x), ddy(UV.x))), length(float2(ddx(UV.y), ddy(UV.y)))), 1e-5);
float resMm = 1.0 - smoothstep(0.003, 0.012, fpx);                // broom / tining strokes
float fpMin = max(min(length(float2(ddx(UV.x), ddy(UV.x))), length(float2(ddx(UV.y), ddy(UV.y)))), 1e-5);   // finer axis: grazing views still resolve cm across
float resCm = 1.0 - smoothstep(0.006, 0.02, sqrt(fpx * fpMin));  // gum, cracks, grit
float resDm = 1.0 - smoothstep(0.05, 0.25, fpx);                  // stains, scuffs
float walk = (Role > 0.5 && Role < 1.5) ? 1.0 : 0.0;              // Role: 1 sidewalk, 2 kerb / edging, 3 gutter, 4 carriageway
float kerbR = (Role > 1.5 && Role < 2.5) ? 1.0 : 0.0;
float gutter = (Role > 2.5 && Role < 3.5) ? 1.0 : 0.0;
float roadR = (Role > 3.5 && Role < 4.5) ? 1.0 : 0.0;
float seed = UV1.y;
float castIn = (Pattern > 0.5 && Pattern < 1.5 && JointU >= 1.2) ? 1.0 : 0.0;   // cast-in-place concrete slabs (not flags / stone)
if (Pattern > 0.5) {
    float2 J = float2(max(JointU, 0.05), (Pattern < 1.5 && JointV > 0.05) ? JointV : 10000.0);
    float2 q = UV / J;
    float2 cell = floor(q);
    float2 f = (q - cell) * J;                                      // metres inside the slab
    float2 dist = min(f, J - f);                                    // metres to the nearest joint
    float sawcut = castIn * step(0.5, TT_H2(float2(seed, 3.7)));      // per street: saw-cut (thin, sharp) or tooled joints
    float jw = max(JointW, 0.001) * lerp(1.0, 0.55, sawcut);
    float jx = (f.x < J.x * 0.5) ? cell.x : cell.x + 1.0;           // nearest transverse joint index
    float expJ = castIn * (walk + roadR) * step(abs(jx - 4.0 * floor(jx / 4.0 + 0.5)), 0.1);   // expansion joint every 4th: wider, sealant / dirt filled
    float jwx = jw * lerp(1.0, 1.9, expJ);
    float mu = 1.0 - smoothstep(jwx * 0.5, jwx * 1.6, dist.x);
    float mv = (Pattern < 1.5) ? 1.0 - smoothstep(jw * 0.5, jw * 1.6, dist.y) : 0.0;
    float joint = max(mu, mv);
    float h1 = TT_H2(cell + UV1.y * 7.31), h2 = TT_H2(cell * 1.37 + seed * 3.17 + 11.0), h3 = TT_H2(cell * 0.71 + seed * 5.3 + 29.0);
    float tone = 1.0 + SlabVar * lerp(2.0, 4.0, castIn) * (h1 - 0.5);  // poured slabs differ visibly (batch, curing, age)
    float replaced = (walk + roadR) * step(h2, 0.06);               // replaced slab / patch: newer, lighter, cleaner, smoother
    float cracked = (walk + roadR) * step(0.06, h2) * step(h2, 0.13);
    tone *= lerp(1.0, 1.12, replaced);
    float3 slabHue = lerp(float3(1.0, 1.0, 1.0), float3(0.98, 1.0, 1.03), replaced);
    float margin = castIn * (1.0 - sawcut) * (1.0 - smoothstep(0.025, 0.045, min(dist.x, dist.y)));   // trowelled picture-frame edge
    float jointDark = lerp(0.5, lerp(0.42, 0.24, expJ), castIn);
    c *= slabHue * lerp(tone, jointDark, joint) * lerp(1.0, 1.04, margin);
    rough = saturate(rough + joint * 0.08 - margin * 0.08 - replaced * 0.04);
    gx = mu * ((f.x < J.x * 0.5) ? 1.0 : -1.0);                     // height rises away from each joint
    gy = mv * ((f.y < J.y * 0.5) ? 1.0 : -1.0);
    if (castIn > 0.5) {                                               // broom (walks) / tining (roads) across the travel direction
        float skew = (h3 - 0.5) * 0.12;
        float bu = (UV.x + UV.y * skew) * lerp(110.0, 45.0, roadR);
        float bn = TT_VN(float2(bu, UV.y * 2.5 + h1 * 13.0)) - 0.5;
        float bA = resMm * (1.0 - margin) * (1.0 - joint) * lerp(1.0, 0.5, replaced);
        gx += bn * 1.1 * bA;
        c *= 1.0 + bn * 0.08 * bA;
        rough = saturate(rough + 0.04 * bA);
    }
    float heave = walk * step(0.93, h3);                            // a few slabs tilted by roots / frost
    gx += heave * (h1 - 0.5) * 0.25; gy += heave * (h2 - 0.5) * 0.25;
    if (cracked > 0.5) {                                            // one wandering crack through the slab
        float a = h3 * 6.2831853;
        float2 t = float2(cos(a), sin(a)), nrm = float2(-t.y, t.x);
        float2 rel = f - J * float2(0.3 + 0.4 * h1, 0.3 + 0.4 * TT_H2(cell + 5.0));
        float sd = dot(rel, nrm) + (TT_VN(float2(dot(rel, t) * 9.0, h1 * 31.0)) - 0.5) * 0.03;
        float crack = (1.0 - smoothstep(0.0012, 0.004, abs(sd))) * resCm;
        c *= lerp(1.0, 0.35, crack);
        gx += crack * sign(sd) * nrm.x * 0.5; gy += crack * sign(sd) * nrm.y * 0.5;
    }
}
// stains (spills, rust, tannin, dirt): blotches at 0.3-3 m, mean-neutral overall
float stain = smoothstep(0.5, 0.74, TT_FBM(UV * 0.85 + seed * 3.1 + 40.0)) * (walk + roadR + 0.5 * gutter + 0.6 * kerbR) * lerp(0.4, 1.0, resDm);
c *= lerp(1.0, 0.74, stain) / (1.0 - 0.045 * (walk + roadR));
if (walk > 0.5 && resCm > 0.01) {                                   // chewing gum: flattened dark discs 0.7-1.5 cm, denser near the kerb
    float2 gq = UV / 0.22; float2 gc = floor(gq); float2 gf = frac(gq);
    float dens = 0.16 * lerp(1.6, 1.0, smoothstep(0.5, 2.0, UV.y));
    float2 gcen = float2(TT_H2(gc + 3.3), TT_H2(gc + 8.1)) * 0.7 + 0.15;
    float gd = length(gf - gcen) / (0.03 + 0.04 * TT_H2(gc + 13.0));
    float gum = step(TT_H2(gc + seed * 1.9 + 71.0), dens) * (1.0 - smoothstep(0.85, 1.0, gd)) * resCm;
    c = lerp(c, c * lerp(0.42, 0.62, TT_H2(gc + 17.0)), gum);
    rough = lerp(rough, 0.55, gum);
}
c *= lerp(1.0, lerp(0.84, 1.0, smoothstep(0.0, 0.4, UV.y)), walk);  // splash / dust band behind the kerb
if (gutter > 0.5) {                                                 // gutter pan: flow line, silt edge, grit / leaf debris at the kerb
    float v = UV.y;
    float flow = 1.0 - smoothstep(0.02, 0.16, v);
    c *= lerp(1.0, 0.62, flow * (0.55 + 0.45 * TT_FBM(float2(UV.x * 0.6, seed))) * lerp(0.6, 1.0, resDm));
    float silt = (1.0 - smoothstep(0.0, 0.03, abs(v - 0.13 - 0.04 * TT_VN(float2(UV.x * 0.8, seed))))) * resCm;
    c = lerp(c, c * float3(0.85, 0.8, 0.72), silt * 0.6);
    float2 dq = UV / 0.06; float2 dc = floor(dq); float2 df = frac(dq) - 0.5;
    float dm = step(TT_H2(dc + seed * 2.3 + 91.0), 0.35 * flow + 0.03) * (1.0 - smoothstep(0.15, 0.3, length(df * float2(1.0, 1.6)))) * resCm;
    float3 dcol = lerp(float3(0.12, 0.08, 0.045), float3(0.2, 0.19, 0.17), TT_H2(dc + 5.0));   // leaf fragment brown / grit grey
    c = lerp(c, dcol, dm * 0.85);
    rough = saturate(rough - 0.1 * flow);
}
if (kerbR > 0.5) {                                                  // kerb face: road grime rising from the gutter, tyre scuffs
    float faceD = UV.y - 0.155;                                     // metres down the face (regional kerb top band 0.15 m)
    c *= lerp(1.0, 0.72, smoothstep(0.0, 0.16, faceD) * (0.6 + 0.4 * TT_FBM(float2(UV.x * 0.7, seed))));
    float scuff = step(0.82, TT_VN(float2(UV.x / 1.9, seed * 3.0))) * smoothstep(0.03, 0.07, faceD) * resDm;
    c = lerp(c, float3(0.035, 0.034, 0.033), scuff * 0.55 * (0.5 + 0.5 * TT_VN(float2(UV.x * 6.0, faceD * 40.0))));
    c *= 1.0 + 0.08 * (1.0 - smoothstep(0.0, 0.02, abs(faceD)));    // worn arris
}
if (UV1.x > 0.5) {                                                  // painted kerb stripes
    float k = frac(UV.x / (2.0 * max(StripeM, 0.05)));
    float3 paint = k < 0.5 ? PaintA : PaintB;
    float worn = smoothstep(0.58, 0.82, TT_FBM(P * 4.0 + 3.0));
    c = lerp(paint, c, worn * 0.6);
    rough = lerp(0.55, rough, worn);
}
Rough = rough; Gx = gx; Gy = gy; Alpha = VC.a;
return max(c, 0.0);
'''

NORMAL = r'''
float3 n = float3(NS.xy - float2(Gx, Gy) * 0.45, max(NS.z, 0.2));
return normalize(n);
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

    def scalar(self, name, v):
        return self.node('ScalarParameter', parameter_name=name, default_value=v)

    def vector(self, name, v):
        return self.node('VectorParameter', parameter_name=name, default_value=unreal.LinearColor(*v, 1))

    def texparam(self, name, asset, kind, uv):
        sampler = {'color': unreal.MaterialSamplerType.SAMPLERTYPE_COLOR, 'normal': unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL,
                   'roughness': unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_GRAYSCALE}[kind]
        t = self.node('TextureSampleParameter2D', parameter_name=name, texture=ASSETS.load_asset(f'{TEX}/T_{asset}_{kind}'), sampler_type=sampler)
        t.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_WRAP_WORLD_GROUP_SETTINGS)
        self.link(uv, '', t, 'UVs')
        return t

    def custom(self, code, inputs, outputs, desc, otype='CMOT_FLOAT3'):
        c = self.node('Custom', output_type=getattr(unreal.CustomMaterialOutputType, otype), description=desc, code=code)
        ins = []
        for nm in inputs:
            it = unreal.CustomInput(); it.set_editor_property('input_name', nm); ins.append(it)
        c.set_editor_property('inputs', ins)
        outs = []
        for nm, typ in outputs:
            o = unreal.CustomOutput(); o.set_editor_property('output_name', nm)
            o.set_editor_property('output_type', getattr(unreal.CustomMaterialOutputType, typ)); outs.append(o)
        c.set_editor_property('additional_outputs', outs)
        return c


def build(name, masked):
    g = G(make(name))
    if masked:
        g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED)
        g.mat.set_editor_property('opacity_mask_clip_value', .5)
    uv0 = g.node('TextureCoordinate', coordinate_index=0)
    uv1 = g.node('TextureCoordinate', coordinate_index=1)
    seed = g.node('ComponentMask', r=False, g=True, b=False, a=False); g.link(uv1, '', seed, '')
    # scan UV: metres / tile, decorrelated per group by the seed
    off = g.op('Multiply', seed, g.node('Constant2Vector', r=.37, g=.61))
    uvt = g.op('Add', g.op('Divide', uv0, g.scalar('TileM', 2.)), off)
    c = g.texparam('BaseTex', 'concrete_floor_03', 'color', uvt)
    n = g.texparam('NormalTex', 'concrete_floor_03', 'normal', uvt)
    r = g.texparam('RoughTex', 'concrete_floor_03', 'roughness', uvt)
    world = g.node('WorldPosition'); xy = g.node('ComponentMask', r=True, g=True, b=False, a=False); g.link(world, '', xy, '')
    P = g.op('Divide', xy, g.node('Constant', r=100.))
    vcn = g.node('VertexColor')                       # default output is RGB: append A for the fade
    vc = g.node('AppendVector'); g.link(vcn, '', vc, 'A'); g.link(vcn, 'A', vc, 'B')
    surf = g.custom(COMMON + SURFACE, ['C', 'R', 'UV', 'UV1', 'VC', 'P', 'ScanMean', 'HueKeep', 'Pattern', 'JointU', 'JointV', 'JointW',
                                       'SlabVar', 'RoughMul', 'PaintA', 'PaintB', 'StripeM', 'Role'],
                    [('Rough', 'CMOT_FLOAT1'), ('Gx', 'CMOT_FLOAT1'), ('Gy', 'CMOT_FLOAT1'), ('Alpha', 'CMOT_FLOAT1')], 'StreetSurfaceV1')
    for src, pin, nm in ((c, 'RGB', 'C'), (r, 'R', 'R'), (uv0, '', 'UV'), (uv1, '', 'UV1'), (vc, '', 'VC'), (P, '', 'P'),
                         (g.vector('ScanMean', (.28, .2, .15)), '', 'ScanMean'), (g.scalar('HueKeep', .15), '', 'HueKeep'),
                         (g.scalar('Pattern', 0.), '', 'Pattern'), (g.scalar('JointU', 1.5), '', 'JointU'), (g.scalar('JointV', 1.5), '', 'JointV'),
                         (g.scalar('JointW', .01), '', 'JointW'), (g.scalar('SlabVar', .05), '', 'SlabVar'), (g.scalar('RoughMul', 1.), '', 'RoughMul'),
                         (g.vector('PaintA', (.02, .02, .02)), '', 'PaintA'), (g.vector('PaintB', (.72, .72, .69)), '', 'PaintB'),
                         (g.scalar('StripeM', .5), '', 'StripeM'), (g.scalar('Role', 0.), '', 'Role')):
        g.link(src, pin, surf, nm)
    nm = g.custom(NORMAL, ['NS', 'Gx', 'Gy'], [], 'StreetNormalV1')
    g.link(n, 'RGB', nm, 'NS'); g.link(surf, 'Gx', nm, 'Gx'); g.link(surf, 'Gy', nm, 'Gy')
    EDIT.connect_material_property(surf, '', unreal.MaterialProperty.MP_BASE_COLOR)
    EDIT.connect_material_property(surf, 'Rough', unreal.MaterialProperty.MP_ROUGHNESS)
    EDIT.connect_material_property(nm, '', unreal.MaterialProperty.MP_NORMAL)
    EDIT.connect_material_property(g.node('Constant', r=.5), '', unreal.MaterialProperty.MP_SPECULAR)
    if masked:
        dith = g.custom('float n = frac(52.9829189 * frac(dot(Parameters.SvPosition.xy + float(View.StateFrameIndexMod8) * float2(47.0, 17.0), float2(0.06711056, 0.00583715))));'
                        ' return saturate(M) > n ? 1.0 : 0.0;', ['M'], [], 'TemporalDither', 'CMOT_FLOAT1')
        g.link(surf, 'Alpha', dith, 'M')
        EDIT.connect_material_property(dith, '', unreal.MaterialProperty.MP_OPACITY_MASK)
    EDIT.layout_material_expressions(g.mat); EDIT.recompile_material(g.mat); assert ASSETS.save_loaded_asset(g.mat)
    unreal.log(f'TRUTHTRACKS_STREET_GROUND_MATERIAL {name}')


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    build('M_StreetSurfaceV1', False)
    build('M_StreetEdgeV1', True)
    unreal.log('TRUTHTRACKS_STREET_GROUND_V1_AUTHORED')
except Exception:
    unreal.log_error('TRUTHTRACKS_STREET_GROUND_V1_FAILED ' + traceback.format_exc())
