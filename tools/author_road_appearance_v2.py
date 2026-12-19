"""MIT. UE entry: author traffic v2 road materials under /Game/Materials/Traffic2 (original procedural work).

Run via tools/run_author_road_appearance_v2.py (wrapped in tools/ue_lock.py). Only scenes with the road_appearance_v2
key (tools/prepare_traffic_v2.py) use these materials; the shared M_Surface_* road materials are not modified.

Scans (CC0, already imported by the surface library v3): Poly Haven clean_asphalt (2.1 m tile), ambientCG Asphalt020L
(4.6 m tile), Poly Haven asphalt_02 (3 m tile; only its crack network, at a stretched 9 m scale and macro-masked).
  M_RoadAsphaltV2    opaque; two scans at unrelated scales/rotations blended by world noise (no visible tile grid),
                     normalised to an aged-asphalt albedo prior (AsphaltAlbedo, default 0.10), macro ageing/oxidation
                     variation (6-60 m), sparse sealed crack networks; v2: black crack-sealant bands over a wandering
                     4-7 m block-crack network on maintained stretches (area-weighted when sub-pixel); AsphaltAlbedo is set
                     natively from the scene's imagery-calibrated asphalt class (TruthRoadWear.cpp)
  M_RoadWheelPathV2  masked overlay (dithered): polished, darker, smoother wheel tracks; uv.x across, colour.r strength;
                     v2: drawn above the lane paint so markings wear through in the wheel paths
  M_RoadStainV2      masked overlay: oil/rubber drip blotches behind stop lines
  M_RoadDripV2       masked overlay (street surfaces v2, sidecar tools/road_wear_v3.py): intermittent oil drip band on lane centres
  M_RoadPatchV2      masked overlay: repaired cuts - fresher (darker) or aged asphalt with tar-sealed seams
  M_RoadManholeV2    masked overlay: cast-iron cover with frame, rings and chequer studs (procedural normal)
  M_RoadPaintV2      masked (dithered) lane paint: PaintColor, worn-through by world noise and wheel traffic, glass-bead
                     retroreflection approximated as emissive PaintColor * RetroGain * Night (set natively)
All overlays sample the asphalt exactly like M_RoadAsphaltV2 (same HLSL) so they blend seamlessly.
"""
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Materials/Traffic2'
TEX = '/Game/Materials/SurfacesV3'

COMMON = r'''
#define TT_H2(vv) frac(sin(dot(vv, float2(127.1, 311.7))) * 43758.5453)
#define TT_S(ff) ((ff) * (ff) * (3 - 2 * (ff)))
#define TT_VN(qq) (lerp(lerp(TT_H2(floor(qq)), TT_H2(floor(qq) + float2(1, 0)), TT_S(frac(qq)).x), lerp(TT_H2(floor(qq) + float2(0, 1)), TT_H2(floor(qq) + float2(1, 1)), TT_S(frac(qq)).x), TT_S(frac(qq)).y))
#define TT_FBM(qq) (0.5 * TT_VN(qq) + 0.25 * TT_VN((qq) * 2.03 + 17.1) + 0.125 * TT_VN((qq) * 4.01 + 31.7) + 0.0625 * TT_VN((qq) * 8.07 + 5.3))
'''

# Asphalt: inputs C1/C2 (scan colours), R1/R2 (roughness), K (asphalt_02 colour at crack scale), P (metres), Albedo.
ASPHALT = r'''
float w = smoothstep(0.35, 0.65, TT_FBM(P / 23.0 + 3.1));                      // which scan dominates (no tile grid)
float3 a = C1 / 0.0627, b = C2 / 0.1604;                                        // mean-normalised scans
float3 c = lerp(a, b, w);
float macro = TT_FBM(P / 41.0) * 0.6 + TT_FBM(P / 7.3 + 9.2) * 0.4;             // ageing / oxidation / resurfacing
float age = saturate(macro * 1.4 - 0.2);
float3 tint = lerp(float3(0.93, 0.95, 1.0), float3(1.05, 1.03, 0.98), age);      // fresh blue-black -> aged grey-tan
float alb = Albedo * lerp(0.72, 1.28, age) * (0.94 + 0.12 * TT_VN(P / 1.7));
c = c * alb * tint;
// sparse block/fatigue cracks from the asphalt_02 crack network, only where the macro field is old
float kl = dot(K, float3(0.3, 0.59, 0.11)) / 0.114;
float crack = saturate((0.55 - kl) * 2.2) * smoothstep(0.62, 0.8, TT_FBM(P / 31.0 + 50.0));
c = lerp(c, c * 0.35, crack * CrackAmount);
float rgh = saturate(lerp(R1, R2, w) * lerp(0.92, 1.05, age) + crack * 0.08);
// v2 crack sealing: routine maintenance bands of black sealant (2-4 cm) over a wandering block-crack network (4-7 m cells),
// only on stretches that have been sealed (separate macro field); area-weighted once the band is sub-pixel (no shift at altitude)
float fpA = max(length(float2(ddx(P.x), ddy(P.x))), length(float2(ddx(P.y), ddy(P.y))));
float sealZone = smoothstep(0.56, 0.7, TT_FBM(P / 37.0 + 71.0)) * CrackAmount;
if (sealZone > 0.001 && fpA < 0.3) {
    float2 sp = P / 5.5 + (float2(TT_FBM(P / 3.1 + 7.0), TT_FBM(P / 3.1 + 19.0)) - 0.5) * 0.9;
    float2 scl = floor(sp); float2 sfr = sp - scl;
    float e1 = 8.0, e2 = 8.0;
    for (int yy = -1; yy <= 1; ++yy) {
        for (int xx = -1; xx <= 1; ++xx) {
            float2 o = float2(xx, yy);
            float2 pt = o + float2(TT_H2(scl + o), TT_H2(scl + o + 17.3)) * 0.8 + 0.1;
            float dd = length(pt - sfr);
            if (dd < e1) { e2 = e1; e1 = dd; } else if (dd < e2) { e2 = dd; }
        }
    }
    float edgeM = (e2 - e1) * 0.5 * 5.5 + (TT_VN(P * 4.0) - 0.5) * 0.02;   // metres to the network
    float bw = 0.008 + 0.006 * TT_VN(P * 1.7 + 3.0);
    float seal = (1.0 - smoothstep(bw, bw + 0.002 + 0.5 * fpA, abs(edgeM))) * sealZone * (1.0 - smoothstep(0.08, 0.3, fpA));
    c = lerp(c, float3(0.045, 0.043, 0.041), seal * 0.85);   // weathered sealant: black-grey, not ink
    rgh = lerp(rgh, 0.42, seal);
}
Rough = rgh;
Crack = crack * CrackAmount;
return max(c, 0.0);
'''

LAYER = {
    'WheelPath': r'''
float across = 1.0 - abs(2.0 * UV.x - 1.0);
float m = smoothstep(0.0, 0.7, across) * (0.65 + 0.35 * TT_FBM(float2(UV.y / 2.7, Seed))) * Strength;
Mask = m * 1.3;                                                                   // v2: drawn over the paint, wearing it through
Rough = saturate(RoughIn - 0.3 * m);                                              // tyre-polished: smoother, darker binder
return Base * lerp(1.0, 0.6, m) * float3(0.97, 0.98, 1.02);
''',
    'Stain': r'''
float across = 1.0 - abs(2.0 * UV.x - 1.0);
float blot = TT_FBM(P * 0.9 + 13.0) * 0.7 + TT_VN(P * 3.1) * 0.3;
float drip = smoothstep(0.45, 0.62, blot) * smoothstep(0.0, 0.5, across) * smoothstep(0.0, 3.0, UV.y);
float m = drip * Strength;
Mask = m * 1.4;
Rough = lerp(RoughIn, 0.32, m);
return Base * lerp(1.0, 0.42, m);
''',
    'Drip': r'''
float across = 1.0 - abs(2.0 * UV.x - 1.0);
float core = smoothstep(0.0, 0.8, across);
float blot = TT_FBM(P * 1.3 + 5.0) * 0.6 + TT_VN(P * 4.2 + 2.0) * 0.4;
float spots = smoothstep(0.42, 0.62, blot);
float run = 0.6 + 0.4 * TT_FBM(float2(UV.y / 6.0, Seed * 3.0));                 // intermittent along the lane
float m = core * spots * run * Strength;
Mask = m * 1.6;
Rough = lerp(RoughIn, 0.38, m);                                                  // oil film: smoother, darker
return Base * lerp(1.0, 0.45, m);
''',
    'Patch': r'''
float2 q = UV;
float edge = min(min(q.x, 1 - q.x), min(q.y, 1 - q.y));
float inside = step(0.0, edge);
float seam = 1.0 - smoothstep(0.0, 0.035, edge);                                // tar-sealed joint
float fresh = Strength;
float3 c = Base * lerp(1.15, 0.62, fresh) * (0.93 + 0.14 * TT_VN(P * 1.3 + 7.0));
c = lerp(c, Base * 0.28, seam * 0.85);
Mask = inside;
Rough = saturate(lerp(RoughIn, RoughIn * 0.85, fresh) - seam * 0.15);
return c;
''',
    'Manhole': r'''
float2 d = (UV - 0.5) * 2.0;
float r = length(d);
Mask = step(r, 1.0);
float frame = smoothstep(0.86, 0.9, r);
float ring = step(0.5, frac(r * 6.0)) * (1 - frame);
float2 g = frac(d * 5.5) - 0.5;
float stud = step(max(abs(g.x), abs(g.y)), 0.22) * (1 - frame) * step(r, 0.8);
float h = frame * 0.6 + stud * 0.5 + ring * 0.15;
float3 iron = float3(0.055, 0.052, 0.05) * (0.85 + 0.3 * TT_VN(d * 9.0 + Seed));
float3 c = lerp(iron, iron * 1.9 + 0.02, stud * 0.6 + frame * 0.5);                // worn tops are polished
Rough = lerp(0.62, 0.38, stud * 0.7 + frame * 0.5);
Height = h;
return c;
''',
    'Paint': r'''
float wearN = TT_FBM(P * 3.7) * 0.65 + TT_FBM(P * 0.35 + 4.0) * 0.35;
float worn = smoothstep(0.62 - 0.25 * Wear, 0.85 - 0.25 * Wear, wearN);
Mask = 1.0 - worn;
Rough = 0.58 + 0.15 * worn;
float3 c = PaintColor * lerp(1.0, 0.78, TT_VN(P * 11.0)) + 0.01;
Emit = PaintColor * RetroGain * Night * (0.6 + 0.4 * TT_VN(P * 40.0));            // glass-bead retroreflection prior
return c;
''',
}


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

    def tex(self, name, kind, uv):
        sampler = {'color': unreal.MaterialSamplerType.SAMPLERTYPE_COLOR, 'normal': unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL,
                   'roughness': unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_GRAYSCALE}[kind]
        t = self.node('TextureSample', texture=ASSETS.load_asset(f'{TEX}/T_{name}_{kind}'), sampler_type=sampler)
        t.set_editor_property('sampler_source', unreal.SamplerSourceMode.SSM_WRAP_WORLD_GROUP_SETTINGS)
        self.link(uv, '', t, 'UVs')
        return t

    def custom(self, code, inputs, outputs, desc):
        c = self.node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, description=desc, code=code)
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


def asphalt_graph(g):
    """World-planar asphalt: returns (base colour node, roughness output (node, pin), normal node, P metres node)."""
    world = g.node('WorldPosition'); xy = g.node('ComponentMask', r=True, g=True, b=False, a=False)
    g.link(world, '', xy, '')
    P = g.op('Divide', xy, g.node('Constant', r=100.))
    uv1 = g.op('Divide', P, g.node('Constant', r=2.1))
    # second scan rotated ~37 deg and offset, at its own 4.6 m tile: (ca x - sa y, sa x + ca y)
    ca, sa = 0.7986, 0.6018
    rx = g.op('Add', g.op('Multiply', P, g.node('Constant2Vector', r=ca, g=ca)), g.op('Multiply', g.node('Constant2Vector', r=-sa, g=sa), g.swiz(P)))
    uv2 = g.op('Divide', g.op('Add', rx, g.node('Constant2Vector', r=13.7, g=-5.3)), g.node('Constant', r=4.6))
    uvk = g.op('Divide', g.op('Multiply', P, g.node('Constant2Vector', r=1.0, g=0.92)), g.node('Constant', r=9.0))
    c1 = g.tex('clean_asphalt', 'color', uv1); r1 = g.tex('clean_asphalt', 'roughness', uv1); n1 = g.tex('clean_asphalt', 'normal', uv1)
    c2 = g.tex('Asphalt020L', 'color', uv2); r2 = g.tex('Asphalt020L', 'roughness', uv2); n2 = g.tex('Asphalt020L', 'normal', uv2)
    k = g.tex('asphalt_02', 'color', uvk)
    cust = g.custom(COMMON + ASPHALT, ['C1', 'C2', 'R1', 'R2', 'K', 'P', 'Albedo', 'CrackAmount'],
                    [('Rough', 'CMOT_FLOAT1'), ('Crack', 'CMOT_FLOAT1')], 'RoadAsphaltV2')
    for src, pin, nm in ((c1, 'RGB', 'C1'), (c2, 'RGB', 'C2'), (r1, 'R', 'R1'), (r2, 'R', 'R2'), (k, 'RGB', 'K'), (P, '', 'P'),
                         (g.node('ScalarParameter', parameter_name='AsphaltAlbedo', default_value=.10), '', 'Albedo'),
                         (g.node('ScalarParameter', parameter_name='CrackAmount', default_value=1.), '', 'CrackAmount')):
        g.link(src, pin, cust, nm)
    nb = g.node('LinearInterpolate'); g.link(n1, 'RGB', nb, 'A'); g.link(n2, 'RGB', nb, 'B')
    g.link(g.node('Constant', r=.5), '', nb, 'Alpha')
    flat = g.node('Constant3Vector', constant=unreal.LinearColor(0, 0, 1, 1))
    soft = g.node('LinearInterpolate'); g.link(flat, '', soft, 'A'); g.link(nb, '', soft, 'B'); g.link(g.node('Constant', r=.7), '', soft, 'Alpha')
    return cust, soft, P


def _swiz(self, p):
    """(y, x) of a 2-vector."""
    y = self.node('ComponentMask', r=False, g=True, b=False, a=False); self.link(p, '', y, '')
    x = self.node('ComponentMask', r=True, g=False, b=False, a=False); self.link(p, '', x, '')
    app = self.node('AppendVector'); self.link(y, '', app, 'A'); self.link(x, '', app, 'B')
    return app


G.swiz = _swiz


def finish(g, base, rough_pin, normal, mask=None, emissive=None):
    EDIT.connect_material_property(base[0], base[1], unreal.MaterialProperty.MP_BASE_COLOR)
    EDIT.connect_material_property(rough_pin[0], rough_pin[1], unreal.MaterialProperty.MP_ROUGHNESS)
    EDIT.connect_material_property(normal, '', unreal.MaterialProperty.MP_NORMAL)
    EDIT.connect_material_property(g.node('Constant', r=.5), '', unreal.MaterialProperty.MP_SPECULAR)
    if mask is not None:
        # temporal interleaved-gradient dither (TSR resolves it into a soft blend)
        dith = g.custom('float n = frac(52.9829189 * frac(dot(Parameters.SvPosition.xy + float(View.StateFrameIndexMod8) * float2(47.0, 17.0), float2(0.06711056, 0.00583715))));'
                        ' return saturate(M) > n ? 1.0 : 0.0;',
                        ['M'], [], 'TemporalDither')
        dith.set_editor_property('output_type', unreal.CustomMaterialOutputType.CMOT_FLOAT1)
        g.link(mask[0], mask[1], dith, 'M')
        EDIT.connect_material_property(dith, '', unreal.MaterialProperty.MP_OPACITY_MASK)
    if emissive is not None:
        EDIT.connect_material_property(emissive[0], emissive[1], unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    EDIT.layout_material_expressions(g.mat); EDIT.recompile_material(g.mat); assert ASSETS.save_loaded_asset(g.mat)


def asphalt():
    g = G(make('M_RoadAsphaltV2'))
    cust, normal, P = asphalt_graph(g)
    finish(g, (cust, ''), (cust, 'Rough'), normal)


def overlay(name, layer):
    g = G(make(name))
    g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED)
    g.mat.set_editor_property('opacity_mask_clip_value', .5)
    cust, normal, P = asphalt_graph(g)
    uv = g.node('TextureCoordinate', coordinate_index=0)
    vc = g.node('VertexColor')
    code = COMMON + LAYER[layer]
    outs = [('Rough', 'CMOT_FLOAT1'), ('Mask', 'CMOT_FLOAT1')] + ([('Height', 'CMOT_FLOAT1')] if layer == 'Manhole' else [])
    lay = g.custom(code, ['Base', 'RoughIn', 'UV', 'P', 'Strength', 'Seed'], outs, 'Road' + layer + 'V2')
    for src, pin, nm in ((cust, '', 'Base'), (cust, 'Rough', 'RoughIn'), (uv, '', 'UV'), (P, '', 'P'), (vc, 'R', 'Strength'),
                         (g.node('Constant', r=3.7), '', 'Seed')):
        g.link(src, pin, lay, nm)
    nrm = normal
    if layer == 'Manhole':
        # procedural relief: perturb the normal with the screen-space gradient of the cast pattern height
        ddx = g.node('DDX'); g.link(lay, 'Height', ddx, ''); ddy = g.node('DDY'); g.link(lay, 'Height', ddy, '')
        app = g.node('AppendVector'); g.link(g.op('Multiply', ddx, g.node('Constant', r=-6.)), '', app, 'A'); g.link(g.op('Multiply', ddy, g.node('Constant', r=6.)), '', app, 'B')
        n3 = g.node('AppendVector'); g.link(app, '', n3, 'A'); g.link(g.node('Constant', r=1.), '', n3, 'B')
        nrm = g.node('Normalize'); g.link(n3, '', nrm, '')
        EDIT.connect_material_property(g.node('Constant', r=.55), '', unreal.MaterialProperty.MP_METALLIC)
    finish(g, (lay, ''), (lay, 'Rough'), nrm, mask=(lay, 'Mask'))


def paint():
    g = G(make('M_RoadPaintV2'))
    g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED)
    g.mat.set_editor_property('opacity_mask_clip_value', .5)
    world = g.node('WorldPosition'); xy = g.node('ComponentMask', r=True, g=True, b=False, a=False); g.link(world, '', xy, '')
    P = g.op('Divide', xy, g.node('Constant', r=100.))
    lay = g.custom(COMMON + LAYER['Paint'], ['P', 'PaintColor', 'Wear', 'RetroGain', 'Night'],
                   [('Rough', 'CMOT_FLOAT1'), ('Mask', 'CMOT_FLOAT1'), ('Emit', 'CMOT_FLOAT3')], 'RoadPaintV2')
    for src, nm in ((P, 'P'), (g.node('VectorParameter', parameter_name='PaintColor', default_value=unreal.LinearColor(.6, .6, .58, 1)), 'PaintColor'),
                    (g.node('ScalarParameter', parameter_name='Wear', default_value=.35), 'Wear'),
                    (g.node('ScalarParameter', parameter_name='RetroGain', default_value=2.), 'RetroGain'),
                    (g.node('ScalarParameter', parameter_name='Night', default_value=0.), 'Night')):
        g.link(src, '', lay, nm)
    flat = g.node('Constant3Vector', constant=unreal.LinearColor(0, 0, 1, 1))
    finish(g, (lay, ''), (lay, 'Rough'), flat, mask=(lay, 'Mask'), emissive=(lay, 'Emit'))


SIGNALS = '/Game/Traffic2/Signals'


def import_signal_meshes():
    """Signal-head meshes generated by tools/signal_heads_v2_blender.py (original work)."""
    import os
    src = os.path.join(unreal.Paths.project_dir(), 'Saved/AssetStaging/traffic2_signals')
    if not ASSETS.does_directory_exist(SIGNALS):
        ASSETS.make_directory(SIGNALS)
    for name in ('SM_SignalHeadV2', 'SM_SignalBackplateV2', 'SM_SignalLensV2'):
        path = f'{SIGNALS}/{name}'
        if ASSETS.does_asset_exist(path):
            ASSETS.delete_asset(path)
        task = unreal.AssetImportTask(); task.filename = os.path.join(src, name + '.fbx'); task.destination_path = SIGNALS
        task.destination_name = name; task.automated = True; task.save = True; task.replace_existing = True
        opt = unreal.FbxImportUI(); opt.import_mesh = True; opt.import_materials = False; opt.import_textures = False
        opt.import_as_skeletal = False; opt.static_mesh_import_data.combine_meshes = True
        opt.static_mesh_import_data.generate_lightmap_u_vs = False
        opt.static_mesh_import_data.set_editor_property('normal_import_method', unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
        task.options = opt; TOOLS.import_asset_tasks([task])
        mesh = ASSETS.load_asset(path); assert mesh, 'import failed ' + name
        b = mesh.get_bounding_box()
        unreal.log(f'TRUTHTRACKS_SIGNAL_MESH {name} min={b.min} max={b.max} slots={len(mesh.static_materials)}')
        assert ASSETS.save_loaded_asset(mesh)


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    asphalt()
    overlay('M_RoadWheelPathV2', 'WheelPath')
    overlay('M_RoadStainV2', 'Stain')
    overlay('M_RoadDripV2', 'Drip')
    overlay('M_RoadPatchV2', 'Patch')
    overlay('M_RoadManholeV2', 'Manhole')
    paint()
    import os as _os
    if _os.environ.get('TT_ROAD_APPEARANCE_MATERIALS_ONLY') != '1':  # materials-only re-author keeps the imported signal meshes
        import_signal_meshes()
    unreal.log('TRUTHTRACKS_ROAD_APPEARANCE_V2_AUTHORED')
except Exception:
    unreal.log_error('TRUTHTRACKS_ROAD_APPEARANCE_V2_FAILED ' + traceback.format_exc())
