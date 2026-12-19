"""MIT. UE entry: import facades v1 meshes and author their materials under /Game/Buildings/FacadesV1 (original work, no
external textures; all patterns are procedural in world space).

Run via tools/run_author_facades_v1.py (wrapped in tools/ue_lock.py). Inputs: Saved/AssetStaging/facades_v1/SM_FAC_*.fbx
(tools/facades_v1_blender.py). Materials:
  M_FAC_Paint    opaque painted / masonry trim. PerInstanceCustomData (UseInstance = 1): 0-2 linear rgb, 3 roughness,
                 4 metallic, 5 pattern (0 plain, 1 louvres, 2 ashlar joints, 3 brick bond, 4 panel grid, 5 timber staves),
                 6 weathering (rain streaks / grime, 0..1). MIs with UseInstance = 0 give the fixed 'dark', 'iron', 'cap' slots.
  M_FAC_Rail     masked two-sided bar panel (railings, grilles, fire-escape guards): CD 0-2 rgb, 3 horizontal bar spacing m
                 (0 = none), 4 metallic, 5 vertical bar spacing m, 6 bar width m; bars are laid out in world metres along the
                 instance's local X, so stretched panels keep their bar pitch.
  M_FAC_Glazing  opaque reflective window pane with an interior-mapped room (16 floats): 0-2 glass tint, 3 coating
                 reflectivity, 4 room kind (0 home, 1 office, 2 shop, 3 stair / dark), 5 curtain share, 6 blind share,
                 7 muntin columns, 8 pane width m, 9 pane height m, 10 interior level, 11 room depth m, 12 muntin rows,
                 13 muntin lightness, 14 building seed, 15 night lit bias. Reflections come from Lumen (opaque, low roughness);
                 night lighting reads the shared interior hook MPC_WeatherV1 (InteriorNight, InteriorLitFraction).
Writes data/assets/facades_v1/facades_assets_v1.json (mesh paths, slots, bounds, FBX hashes).
"""
import hashlib
import json
import os
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Buildings/FacadesV1'
PROJ = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
SRC = os.path.join(PROJ, 'Saved/AssetStaging/facades_v1')

NOISE = r'''
#define FAC_H2(vv) frac(sin(dot(vv, float2(127.1, 311.7))) * 43758.5453)
#define FAC_S(ff) ((ff) * (ff) * (3 - 2 * (ff)))
#define FAC_VN(qq) (lerp(lerp(FAC_H2(floor(qq)), FAC_H2(floor(qq) + float2(1, 0)), FAC_S(frac(qq)).x), lerp(FAC_H2(floor(qq) + float2(0, 1)), FAC_H2(floor(qq) + float2(1, 1)), FAC_S(frac(qq)).x), FAC_S(frac(qq)).y))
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

    def custom(self, code, inputs, otype='CMOT_FLOAT3', outputs=(), desc='FAC'):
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

    def scalar(self, name, v):
        return self.node('ScalarParameter', parameter_name=name, default_value=v)

    def vector(self, name, c):
        return self.node('VectorParameter', parameter_name=name, default_value=unreal.LinearColor(*c, 1))

    def cd(self, i, default=(.5, .5, .5)):
        return self.node('PerInstanceCustomData3Vector', data_index=i, const_default_value=unreal.LinearColor(*default, 1))

    def cd1(self, i, default=0.):
        return self.node('PerInstanceCustomData', data_index=i, const_default_value=default)

    def local_x(self):
        ax = self.node('Transform', transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL,
                       transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD)
        assert EDIT.connect_material_expressions(self.node('Constant3Vector', constant=unreal.LinearColor(1, 0, 0, 0)), '', ax, '')
        norm = self.node('Normalize'); assert EDIT.connect_material_expressions(ax, '', norm, '')
        return norm

    def finish(self, base, rough, metal=None, emissive=None, normal=None, spec=None, opacity_mask=None):
        EDIT.connect_material_property(base[0], base[1], unreal.MaterialProperty.MP_BASE_COLOR)
        EDIT.connect_material_property(rough[0], rough[1], unreal.MaterialProperty.MP_ROUGHNESS)
        if metal is not None:
            EDIT.connect_material_property(metal[0], metal[1], unreal.MaterialProperty.MP_METALLIC)
        if emissive is not None:
            EDIT.connect_material_property(emissive[0], emissive[1], unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        if normal is not None:
            EDIT.connect_material_property(normal[0], normal[1], unreal.MaterialProperty.MP_NORMAL)
        if spec is not None:
            EDIT.connect_material_property(spec[0], spec[1], unreal.MaterialProperty.MP_SPECULAR)
        if opacity_mask is not None:
            EDIT.connect_material_property(opacity_mask[0], opacity_mask[1], unreal.MaterialProperty.MP_OPACITY_MASK)
        EDIT.layout_material_expressions(self.mat); EDIT.recompile_material(self.mat); assert ASSETS.save_loaded_asset(self.mat)


def usage(mat):
    for u in (unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES, unreal.MaterialUsage.MATUSAGE_NANITE):
        try:
            EDIT.set_material_usage(mat, u)
        except Exception:
            pass
    mat.set_editor_property('used_with_instanced_static_meshes', True)
    try:
        mat.set_editor_property('used_with_nanite', True)
    except Exception:
        pass


PAINT_CODE = NOISE + r'''
float3 n = normalize(Nw);
float3 t = cross(float3(0, 0, 1), n); float tl = length(t);
float vert = tl > 0.3 ? 1.0 : 0.0;
t = tl > 1e-3 ? t / tl : float3(1, 0, 0);
float3 pm = P / 100.0;
float u = dot(pm, t), v = pm.z;
if (vert < 0.5) { u = pm.x; v = pm.y; }
float use = saturate(UseInst);
float3 c = lerp(Col, RGB, use);
float pid = floor(lerp(PatP, Pat, use) + 0.5);
float r = lerp(RoughP, Rough, use), mt = lerp(MetalP, Metal, use), wx = lerp(WeatherP, Weather, use);
float n1 = FAC_VN(float2(u, v) * 2.3), n2 = FAC_VN(float2(u, v) * 13.0 + 7.1);
float shade = 0.92 + 0.12 * n1 + 0.05 * n2;
if (pid == 1) {                                                   // louvres (3 cm pitch)
    shade *= lerp(1.0, 0.5, step(frac(v / 0.03), 0.45));
} else if (pid == 2) {                                            // ashlar: 36 cm courses, 74 cm blocks, half bond
    float ch = 0.36, bl = 0.74; float row = floor(v / ch);
    float bu = u / bl + 0.5 * fmod(abs(row), 2.0);
    float fu = frac(bu), fv = frac(v / ch);
    float jw = 0.008;
    float joint = 1 - smoothstep(0, jw / bl, fu) * smoothstep(0, jw / bl, 1 - fu) * smoothstep(0, jw / ch, fv) * smoothstep(0, jw / ch, 1 - fv);
    float bid = FAC_H2(float2(floor(bu), row));
    shade *= lerp(0.9 + 0.2 * bid, 0.62, joint * vert);
} else if (pid == 3) {                                            // brick, running bond, 7.5 cm courses
    float ch = 0.075, bl = 0.225; float row = floor(v / ch);
    float bu = u / bl + 0.5 * fmod(abs(row), 2.0);
    float fu = frac(bu), fv = frac(v / ch);
    float joint = 1 - step(0.045, fu) * step(fu, 0.955) * step(0.14, fv);
    float bid = FAC_H2(float2(floor(bu), row));
    c = lerp(c * (0.78 + 0.4 * bid) * float3(1.0, 0.97 - 0.06 * bid, 0.95 - 0.08 * bid), float3(0.42, 0.4, 0.37), joint * vert);
} else if (pid == 4) {                                            // sectional panel tank: 1 m grid with raised joints
    float fu = frac(u), fv = frac(v);
    float joint = 1 - step(0.015, fu) * step(fu, 0.985) * step(0.015, fv) * step(fv, 0.985);
    shade *= lerp(1.0, 0.72, joint * vert);
} else if (pid == 5) {                                            // timber staves 12 cm
    float fu = frac(u / 0.12);
    float bid = FAC_H2(float2(floor(u / 0.12), 3.1));
    shade *= lerp(0.8 + 0.35 * bid, 0.45, (1 - step(0.06, fu) * step(fu, 0.96)) * vert) * (0.9 + 0.2 * FAC_VN(float2(u * 8, v * 0.6)));
}
// weathering: vertical rain streaks and a darker band toward the bottom of each piece (wall-relative grime)
float streak = FAC_VN(float2(u * 3.0, v * 0.22)) * FAC_VN(float2(u * 11.0, v * 0.5) + 3.3);
float grime = saturate(wx) * (0.1 + 0.45 * streak * vert + 0.1 * (1 - vert));
c *= shade * (1 - grime);
R = saturate(r + 0.2 * grime);
Mt = mt;
return max(c, 0.0);
'''

RAIL_CODE = r'''
float u = dot(P / 100.0, normalize(Ax));
float zz = P.z / 100.0;
float sp = max(Spacing, 0.03), bw = clamp(Width, 0.004, sp * 0.8);
float bar = step(frac(u / sp) * sp, bw);
float hb = HSp > 0.05 ? step(frac(zz / HSp) * HSp, bw * 1.3) : 0.0;
return max(bar, hb);
'''

GLAZING_CODE = r'''
float W = max(Size.x, 0.2), H = max(Size.y, 0.2);
float3 ax = normalize(Ax - dot(Ax, Nw) * Nw);
float3 up = normalize(cross(Nw, ax));
if (up.z < 0) up = -up;
float3 d = -Cam;
float dx = dot(d, ax), dy = dot(d, Nw), dz = dot(d, up);
float px = saturate(UV.x) * W, pz = (1.0 - saturate(UV.y)) * H;
float r1 = frac(Rnd * 7.13), r2 = frac(Rnd * 13.7), r3 = frac(Rnd * 31.1), r4 = frac(Rnd * 57.3), r5 = frac(Rnd * 91.7), r6 = frac(Rnd * 123.9);
float kind = floor(Kind + 0.5);
// room box: wider than the pane (side walls 0.5-1.8 m beyond it), floor ~0.9 m below the sill, ceiling 0.35 m above the head
float sideL = -0.5 - 1.3 * r5, sideR = W + 0.5 + 1.3 * r6;
float floorZ = -0.85 - 0.15 * r2, ceilZ = H + 0.3 + 0.15 * r4;
float tx = dx > 1e-4 ? (sideR - px) / dx : (dx < -1e-4 ? (sideL - px) / dx : 1e6);
float tz = dz > 1e-4 ? (ceilZ - pz) / dz : (dz < -1e-4 ? (floorZ - pz) / dz : 1e6);
float ty = dy < -1e-4 ? Depth / -dy : 1e6;
float t = min(tx, min(ty, tz));
float3 hit = float3(px + dx * t, -dy * t, pz + dz * t);   // along, depth, height above the pane bottom
float hz = hit.z - floorZ;                                // height above the room floor
// ---- room palette per kind
float3 wallC, floorC, ceilC = float3(0.78, 0.77, 0.74);
if (kind == 0) {          // home: warm whites, beige, pastel, occasional wallpaper
    float3 pal0 = float3(0.72, 0.68, 0.6), pal1 = float3(0.62, 0.55, 0.45), pal2 = float3(0.55, 0.6, 0.6), pal3 = float3(0.68, 0.58, 0.55);
    wallC = r1 < 0.35 ? pal0 : (r1 < 0.6 ? pal1 : (r1 < 0.8 ? pal2 : pal3));
    floorC = lerp(float3(0.22, 0.13, 0.07), float3(0.42, 0.3, 0.18), r3);
} else if (kind == 1) {   // office: grey / white, carpet
    wallC = lerp(float3(0.62, 0.62, 0.6), float3(0.75, 0.74, 0.71), r1);
    floorC = lerp(float3(0.12, 0.12, 0.13), float3(0.25, 0.24, 0.22), r3);
} else if (kind == 2) {   // shop: bright walls, pale floor tiles
    wallC = lerp(float3(0.8, 0.79, 0.76), float3(0.7, 0.66, 0.6), r1);
    floorC = float3(0.6, 0.58, 0.55);
    ceilC = float3(0.85, 0.85, 0.83);
} else {                  // stair / storage: dim
    wallC = float3(0.35, 0.34, 0.32); floorC = float3(0.15, 0.15, 0.15);
}
float3 c;
float lamp = 0;          // ceiling luminaire hit (night glow)
if (t == ty) {                                            // back wall: furniture, shelves, doors, pictures
    c = wallC * 0.9;
    float bx = hit.x;
    if (kind == 0) {
        if (r2 < 0.5) {   // wallpaper stripes on some walls
            c *= 0.94 + 0.06 * step(0.5, frac(bx / 0.12)) * step(r2, 0.2);
        }
        float sofa = step(hz, 0.85) * step(abs(bx - (W * 0.5 + (r3 - 0.5) * 1.2)), 0.9 + 0.4 * r4);
        float3 sofaC = r4 < 0.33 ? float3(0.12, 0.13, 0.16) : (r4 < 0.66 ? float3(0.35, 0.3, 0.22) : float3(0.18, 0.22, 0.15));
        float shelf = step(hz, 1.95) * step(abs(bx - (sideL + 0.5)), 0.42) * step(0.4, r6);
        float books = shelf * step(0.15, frac(hz / 0.33)) * FAC_H2(floor(float2(bx / 0.04, hz / 0.33)));
        float3 bookC = lerp(float3(0.5, 0.15, 0.1), float3(0.1, 0.2, 0.45), FAC_H2(floor(float2(bx / 0.04, hz / 0.33)) + 0.3));
        float pic = step(abs(hz - 1.6), 0.28) * step(abs(bx - (W * 0.5 + (r1 - 0.5) * 0.8)), 0.38) * step(0.35, r2);
        float door = step(hz, 2.05) * step(abs(bx - (sideR - 0.6)), 0.42) * step(r5, 0.6);
        c = lerp(c, float3(0.3, 0.2, 0.12), door * 0.8);
        c = lerp(c, lerp(float3(0.25, 0.22, 0.18), float3(0.55, 0.45, 0.3), r3), pic);
        c = lerp(c, float3(0.2, 0.13, 0.08), shelf);
        c = lerp(c, bookC, books * 0.9);
        c = lerp(c, sofaC, sofa * (1 - shelf));
    } else if (kind == 1) {
        float desk = step(abs(hz - 0.74), 0.025) + step(hz, 0.72) * step(frac(bx / 1.6 + r3), 0.06);
        float mon = step(abs(hz - 1.0), 0.18) * step(abs(frac(bx / 1.6 + r3) - 0.5), 0.17);
        float part = step(hz, 1.3) * step(1.2, hz) * 0.5;
        float door = step(hz, 2.1) * step(abs(frac(bx / max(W + 3.0, 4.0) + r2) - 0.5), 0.09);
        c = lerp(c, float3(0.07, 0.07, 0.08), saturate(desk) * 0.85);
        c = lerp(c, float3(0.02, 0.02, 0.025), mon);
        c = lerp(c, float3(0.4, 0.42, 0.44), part);
        c = lerp(c, float3(0.25, 0.25, 0.27), door);
    } else if (kind == 2) {
        float rows = step(0.25, hz) * step(hz, 2.0);
        float shelfLine = step(frac(hz / 0.42), 0.06) * rows;
        float prod = rows * (1 - shelfLine) * step(0.25, FAC_H2(floor(float2(bx / 0.18, hz / 0.42))));
        float3 prodC = lerp(lerp(float3(0.75, 0.2, 0.12), float3(0.15, 0.35, 0.7), FAC_H2(floor(float2(bx / 0.18, hz / 0.42)) + 1.7)),
                            float3(0.85, 0.75, 0.2), step(0.7, FAC_H2(floor(float2(bx / 0.18, hz / 0.42)) + 4.1)));
        c = lerp(c, float3(0.5, 0.5, 0.5), shelfLine);
        c = lerp(c, prodC, prod * 0.85);
    }
} else if (t == tz) {
    if (dz > 0) {                                         // ceiling: panels / pendant lamp
        c = ceilC;
        if (kind == 1 || kind == 2) {
            float panel = step(frac(hit.y / 1.2 + r3), 0.25) * step(frac(hit.x / 1.2 + r1), 0.5);
            c = lerp(c, float3(1.4, 1.4, 1.35), panel); lamp = panel;
        } else {
            float pend = step(length(float2(hit.x - W * 0.5, hit.y - Depth * 0.45)), 0.18);
            c = lerp(c, float3(0.9, 0.85, 0.7), pend); lamp = pend;
        }
    } else {
        c = floorC;
        if (kind == 0) {                                  // rug
            float rug = step(abs(hit.x - W * 0.5), 0.9) * step(abs(hit.y - Depth * 0.5), 0.7) * step(0.4, r4);
            c = lerp(c, lerp(float3(0.35, 0.12, 0.1), float3(0.2, 0.22, 0.3), r1), rug);
        }
    }
} else {                                                  // side walls
    c = wallC * 0.78;
    if (kind == 2) c = lerp(c, float3(0.6, 0.6, 0.6), step(frac(hz / 0.42), 0.06) * step(hz, 2.0));
    if (kind == 0) {
        float wardrobe = step(hz, 2.0) * step(hit.y, Depth * 0.55) * step(0.55, r6);
        c = lerp(c, float3(0.42, 0.33, 0.24), wardrobe);
    }
}
c *= lerp(0.4, 1.0, saturate(1.0 - hit.y / (Depth * 1.6)));
// ---- window coverings (at the glass: no parallax)
float u = px / W, zf = pz / H;
float hc = frac(Rnd * 211.3 + Seed * 7.7), hb = frac(Rnd * 307.9 + Seed * 3.1);
float curtains = step(hc, Curt);
float blinds = step(hb, Blind) * (1 - curtains);
float3 drapeC;
{
    float k = frac(Seed * 5.3 + r2 * 0.35);
    drapeC = k < 0.3 ? float3(0.75, 0.72, 0.64) : (k < 0.5 ? float3(0.55, 0.47, 0.36) : (k < 0.65 ? float3(0.36, 0.12, 0.1) :
             (k < 0.8 ? float3(0.12, 0.17, 0.3) : (k < 0.9 ? float3(0.25, 0.3, 0.2) : float3(0.6, 0.6, 0.58)))));
}
float folds = 0.82 + 0.18 * sin(px * 26.0 + r3 * 6.0) * sin(px * 9.0 + r1 * 3.0);
float3 cover = c; float coverA = 0;
if (curtains > 0.5) {
    float mode = frac(Rnd * 17.3);
    if (mode < 0.45) {                                    // side drapes, gap in the middle
        float open = 0.25 + 0.45 * r4;
        float side = step(u, (1 - open) * 0.5) + step(1 - (1 - open) * 0.5, u);
        cover = drapeC * folds; coverA = side;
        float sheer = 1 - side;                           // sheer net behind the drapes
        c = lerp(c, float3(0.82, 0.81, 0.78) * (0.9 + 0.1 * folds), sheer * 0.55 * step(0.5, r6));
    } else if (mode < 0.8) {                              // full sheer net curtain
        cover = float3(0.85, 0.84, 0.8) * (0.88 + 0.12 * folds); coverA = 0.55;
    } else {                                              // closed heavy curtain
        cover = drapeC * folds; coverA = 1;
    }
}
if (blinds > 0.5) {
    float low = lerp(0.15, 1.0, frac(Rnd * 29.1));
    float slat = (kind == 1) ? (0.82 + 0.18 * step(0.5, frac(pz / 0.05))) : 1.0;
    float3 bl = (kind == 1) ? float3(0.62, 0.62, 0.6) : lerp(float3(0.72, 0.68, 0.6), float3(0.42, 0.4, 0.37), r5);
    float on = step(1 - low, zf);
    cover = lerp(cover, bl * slat, on); coverA = max(coverA, on);
}
float3 tintP = Tint * (0.9 + 0.2 * r6) * float3(1.0 - 0.05 * r2, 1.0, 1.0 + 0.05 * (r2 - 0.5));
float3 vision = c * tintP * Interior * Gain;
float3 coverLit = cover * Tint * Interior * Gain * 1.1;   // coverings sit at the glass: brighter than the room behind
vision = lerp(vision, coverLit, coverA);
// ---- muntins (glazing bars inside the frame lights), drawn opaque
float mc = max(floor(MCols + 0.5), 1.0), mr = max(floor(MRows + 0.5), 1.0);
float bwid = 0.022;
float gx = frac(px / (W / mc)) * (W / mc), gz = frac(pz / (H / mr)) * (H / mr);
float mun = (mc > 1.5 ? (1 - step(bwid, gx) * step(gx, W / mc - bwid)) * step(bwid * 2, px) * step(px, W - bwid * 2) : 0)
          + (mr > 1.5 ? (1 - step(bwid, gz) * step(gz, H / mr - bwid)) * step(bwid * 2, pz) * step(pz, H - bwid * 2) : 0);
mun = saturate(mun);
float3 munC = lerp(float3(0.03, 0.03, 0.032), float3(0.7, 0.7, 0.68), saturate(MLum));
// ---- glass optics (Lumen supplies the reflection through the low-roughness opaque lobe)
float dirt = 0.04 * FAC_VN(float2(px, pz) * 3.0 + r1 * 10.0);
Rough = lerp(0.025 + 0.08 * r4 * r4 + dirt, 0.5, mun);
Metal = lerp(saturate(Reflect * (0.7 + 0.6 * r6)), 0.0, mun);
Spec = lerp(1.0, 0.5, mun);
float tilt = 0.024;
float wv = 0.006 + 0.012 * r5;                      // drawn / float glass waviness (old panes wavier)
float2 wave = float2(sin(pz * 2.1 + r1 * 6.3) + 0.5 * sin(px * 5.3 + r3 * 4.1), sin(px * 1.7 + r2 * 6.3) + 0.5 * sin(pz * 4.6 + r4 * 3.7)) * wv;
NormalOut = normalize(float3((r1 - 0.5) * tilt + wave.x, (r3 - 0.5) * tilt + wave.y, 1.0));
float3 visionBase = lerp(vision, tintP * 0.8, Reflect);
// downward reflections (camera above the pane): Lumen's software traces return the dark lower hemisphere for procedural
// streets; replace that part by the reflected sunlit ground as a lit term (same model as M_GlazingV1).
float3 R = reflect(-Cam, Nw);
float down = saturate(-R.z * 2.5) * (1 - mun);
float cosV = saturate(dot(Cam, Nw));
float F0 = lerp(0.06, dot(Tint * 0.8, float3(0.2126, 0.7152, 0.0722)), Reflect);
float Fr = F0 + (1 - F0) * pow(1 - cosV, 5);
float3 Lground = float3(0.2, 0.19, 0.175) * (SunE * saturate(SunDir.z) / 3.14159265 + SkyUp);
Emis = down * Fr * Lground * (0.85 + 0.3 * r2);
visionBase = lerp(visionBase, vision * (1 - Fr) * 0.5, down);
Metal = lerp(Metal, 0.0, down);
Spec = lerp(Spec, 0.04, down);
Rough = lerp(Rough, 0.3, down);
// ---- night: shared interior hook (MPC_WeatherV1 InteriorNight / InteriorLitFraction, 0 by day). Lit share per pane,
// clustered per dwelling-sized zone; homes warm, offices / shops neutral; coverings glow when lit.
float3 wq = floor(WP / float3(500.0, 500.0, 320.0));
float zone = frac(sin(dot(wq, float3(12.9898, 78.233, 37.719))) * 43758.5453);
float litKey = frac(zone * 0.65 + r5 * 0.35);
float lit = step(litKey, saturate(LitFrac * LitBias)) * NightOn * (1 - mun) * step(kind, 2.5);
float3 warm = kind == 0 ? float3(1.0, 0.72, 0.45) : (kind == 1 ? float3(0.95, 0.95, 0.9) : float3(1.0, 0.93, 0.82));
float3 room = (c + lamp * 2.0) * warm * (5.0 + 5.0 * r3) * (kind == 2 ? 1.8 : 1.0);
float3 glow = cover * warm * (3.0 + 3.0 * r3);
Emis += lit * Tint * lerp(room, glow, coverA * (coverA > 0.9 ? 0.85 : 0.6));
return lerp(visionBase, munC, mun);
'''


def paint_material():
    g = G(make('M_FAC_Paint')); usage(g.mat)
    c = g.custom(PAINT_CODE, ['Nw', 'P', 'UseInst', 'Col', 'RGB', 'PatP', 'Pat', 'RoughP', 'Rough', 'MetalP', 'Metal', 'WeatherP', 'Weather'],
                 outputs=[('R', 'CMOT_FLOAT1'), ('Mt', 'CMOT_FLOAT1')], desc='FACPaint')
    for src, nm in ((g.node('VertexNormalWS'), 'Nw'), (g.node('WorldPosition'), 'P'), (g.scalar('UseInstance', 1.), 'UseInst'),
                    (g.vector('Color', (.5, .5, .5)), 'Col'), (g.cd(0), 'RGB'), (g.scalar('Pattern', 0.), 'PatP'), (g.cd1(5, 0.), 'Pat'),
                    (g.scalar('Roughness', .6), 'RoughP'), (g.cd1(3, .6), 'Rough'), (g.scalar('Metallic', 0.), 'MetalP'), (g.cd1(4, 0.), 'Metal'),
                    (g.scalar('Weathering', 0.), 'WeatherP'), (g.cd1(6, 0.), 'Weather')):
        g.link(src, '', c, nm)
    g.finish((c, ''), (c, 'R'), metal=(c, 'Mt'))
    return g.mat


def rail_material():
    g = G(make('M_FAC_Rail')); usage(g.mat)
    g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED)
    g.mat.set_editor_property('two_sided', True)
    c = g.custom(RAIL_CODE, ['P', 'Ax', 'Spacing', 'Width', 'HSp'], otype='CMOT_FLOAT1', desc='FACRail')
    for src, nm in ((g.node('WorldPosition'), 'P'), (g.local_x(), 'Ax'), (g.cd1(5, .12), 'Spacing'), (g.cd1(6, .016), 'Width'), (g.cd1(3, 0.), 'HSp')):
        g.link(src, '', c, nm)
    g.finish((g.cd(0, (.03, .03, .03)), ''), (g.scalar('Roughness', .5), ''), metal=(g.cd1(4, .3), ''), opacity_mask=(c, ''))
    return g.mat


def glazing_material():
    g = G(make('M_FAC_Glazing')); usage(g.mat)
    names = ['UV', 'Cam', 'Ax', 'Nw', 'Rnd', 'Tint', 'Reflect', 'Kind', 'Curt', 'Blind', 'MCols', 'Size', 'Interior', 'Depth', 'MRows', 'MLum',
             'Seed', 'LitBias', 'Gain', 'SunE', 'SunDir', 'SkyUp', 'WP', 'NightOn', 'LitFrac']
    c = g.custom(NOISE + GLAZING_CODE, names, outputs=[('Rough', 'CMOT_FLOAT1'), ('Metal', 'CMOT_FLOAT1'), ('Spec', 'CMOT_FLOAT1'),
                                                       ('NormalOut', 'CMOT_FLOAT3'), ('Emis', 'CMOT_FLOAT3')], desc='FACGlazing')
    size = g.node('AppendVector'); g.link(g.cd1(8, 1.3), '', size, 'A'); g.link(g.cd1(9, 1.5), '', size, 'B')
    sky = g.node('SkyLightEnvMapSample')
    g.link(g.node('Constant3Vector', constant=unreal.LinearColor(0, 0, 1, 0)), '', sky, 'Direction'); g.link(g.node('Constant', r=1.0), '', sky, 'Roughness')
    mpc = unreal.load_asset('/Game/Materials/WeatherV1/MPC_WeatherV1')
    assert mpc, 'MPC_WeatherV1 missing'
    srcs = {'UV': g.node('TextureCoordinate', coordinate_index=0), 'Cam': g.node('CameraVectorWS'), 'Ax': g.local_x(), 'Nw': g.node('VertexNormalWS'),
            'Rnd': g.node('PerInstanceRandom'), 'Tint': g.cd(0, (.6, .66, .68)), 'Reflect': g.cd1(3, .08), 'Kind': g.cd1(4, 0.),
            'Curt': g.cd1(5, .4), 'Blind': g.cd1(6, .2), 'MCols': g.cd1(7, 1.), 'Size': size, 'Interior': g.cd1(10, .8), 'Depth': g.cd1(11, 4.),
            'MRows': g.cd1(12, 1.), 'MLum': g.cd1(13, .8), 'Seed': g.cd1(14, .5), 'LitBias': g.cd1(15, 1.), 'Gain': g.scalar('InteriorGain', .55),
            'SunE': g.node('SkyAtmosphereLightIlluminance', light_index=0), 'SunDir': g.node('SkyAtmosphereLightDirection', light_index=0),
            'SkyUp': sky, 'WP': g.node('WorldPosition'),
            'NightOn': g.node('CollectionParameter', collection=mpc, parameter_name='InteriorNight'),
            'LitFrac': g.node('CollectionParameter', collection=mpc, parameter_name='InteriorLitFraction')}
    for nm in names:
        g.link(srcs[nm], '', c, nm)
    g.mat.set_editor_property('two_sided', False)
    g.finish((c, ''), (c, 'Rough'), metal=(c, 'Metal'), emissive=(c, 'Emis'), normal=(c, 'NormalOut'), spec=(c, 'Spec'))
    return g.mat


WALL_CODE = NOISE + r"""
// facades v2 wall master: real-scale scan (TileM from the measured module size), desaturation toward real-world
// albedo, low-frequency tone variation (no visible tiling), deterministic weathering in wall metres (UV0: x along the
// wall, y = -height above the wall base).
float2 uvm = UV; float z = max(-UV.y, 0.0);
float2 t = uvm / max(TileM, 0.05);
float3 col = ColorTex.Sample(ColorTexSampler, t).rgb;
float2 nxy = NormalTex.Sample(NormalTexSampler, t).xy * 2.0 - 1.0;
float rr = RoughTex.Sample(RoughTexSampler, t).r;
float3 c = col * Mul;
float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
c = lerp(lum.xxx, c, Sat);
float sd = Seed * 17.31;
float m1 = FAC_VN(uvm / 4.7 + sd), m2 = FAC_VN(uvm / 1.3 + sd * 1.7 + 5.2);
c *= (0.9 + 0.14 * m1) * (0.96 + 0.08 * m2);
c *= float3(1.0 + 0.04 * (m2 - 0.5), 1.0, 1.0 - 0.04 * (m1 - 0.5));
// weathering
float streakN = FAC_VN(float2(uvm.x * 3.1 + sd, z * 0.11)) * FAC_VN(float2(uvm.x * 8.7 + 5.0 + sd, z * 0.33));
float topd = max(WallTop - z, 0.0);
float cop = Grime * exp(-topd / 2.4) * saturate(streakN * 1.7);
float rain = Grime * saturate(streakN * 1.5 - 0.3);
float splash = Splash * exp(-z / 0.55) * (0.75 + 0.25 * FAC_VN(float2(uvm.x * 1.3 + sd, z * 0.35)));   // smooth band, vertical drips
float dark = saturate(splash * 0.42 + cop * 0.38 + rain * 0.14);
c *= 1.0 - dark;
float ef = Efflor * smoothstep(0.55, 0.85, FAC_VN(float2(uvm.x * 0.7 + sd, z * 2.5 + 3.1))) * smoothstep(1.3, 0.2, z);   // salt bloom: low, mortar-following
c = lerp(c, float3(0.6, 0.59, 0.55), saturate(ef * 0.28));
float bio = Bio * saturate(exp(-z / 0.9) * 0.8 + cop * 0.7) * smoothstep(0.35, 0.75, FAC_VN(uvm * 0.8 + 7.0 + sd));
c = lerp(c, c * float3(0.5, 0.62, 0.42), saturate(bio));
Rough = saturate(rr + dark * 0.12 + bio * 0.1);
float nz = sqrt(saturate(1.0 - dot(nxy, nxy)));
NormalOut = normalize(float3(nxy * NormalK, nz));
return max(c, 0.0);
"""

STREAK_CODE = NOISE + r"""
// grime / rust streak card (modulate): darkest under its top edge, streaky columns, soft sides
float u = saturate(UV.x), v = saturate(UV.y);
float r1 = frac(Rnd * 13.17);
float n = FAC_VN(float2(u * Cols + r1 * 37.0, v * 1.7)) * 0.65 + FAC_VN(float2(u * Cols * 2.7 + 3.0, v * 4.0 + r1 * 9.0)) * 0.35;
float prof = smoothstep(0.0, 0.22, u) * smoothstep(0.0, 0.22, 1.0 - u);
float fade = pow(1.0 - v, 1.4);
float a = saturate(Dark * prof * fade * saturate(n * 1.8 - 0.35));
float3 tint = lerp(float3(0.5, 0.49, 0.47), float3(0.72, 0.5, 0.33), saturate(Rust));
return lerp(float3(1, 1, 1), tint, a);
"""


def wall_material():
    g = G(make('M_WallV3')); usage(g.mat)
    tex = lambda name, path, kind: g.node('TextureObjectParameter', parameter_name=name, texture=unreal.load_asset(path),
                                          sampler_type=kind)
    ct = tex('ColorTex', '/Game/Buildings/MaterialV2/Textures/T_Bricks034_color', unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    nt = tex('NormalTex', '/Game/Buildings/MaterialV2/Textures/T_Bricks034_normal', unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
    rt = tex('RoughTex', '/Game/Buildings/MaterialV2/Textures/T_Bricks034_roughness', unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_GRAYSCALE)
    names = ['UV', 'ColorTex', 'NormalTex', 'RoughTex', 'TileM', 'Mul', 'Sat', 'Seed', 'Grime', 'Splash', 'Efflor', 'Bio', 'WallTop', 'NormalK']
    c = g.custom(WALL_CODE, names, outputs=[('Rough', 'CMOT_FLOAT1'), ('NormalOut', 'CMOT_FLOAT3')], desc='FACWallV3')
    srcs = {'UV': g.node('TextureCoordinate', coordinate_index=0), 'ColorTex': ct, 'NormalTex': nt, 'RoughTex': rt,
            'TileM': g.scalar('TileM', 2.), 'Mul': g.vector('ColorMul', (1, 1, 1)), 'Sat': g.scalar('Sat', .75), 'Seed': g.scalar('Seed', .5),
            'Grime': g.scalar('Grime', .3), 'Splash': g.scalar('Splash', .4), 'Efflor': g.scalar('Efflor', 0.), 'Bio': g.scalar('Bio', 0.),
            'WallTop': g.scalar('WallTop', 10.), 'NormalK': g.scalar('NormalK', .8)}
    for nm in names:
        g.link(srcs[nm], '', c, nm)
    g.finish((c, ''), (c, 'Rough'), normal=(c, 'NormalOut'))
    return g.mat


def streak_material():
    g = G(make('M_FAC_Streak'))
    g.mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MODULATE)
    g.mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_UNLIT)
    try:
        g.mat.set_editor_property('used_with_instanced_static_meshes', True)
        EDIT.set_material_usage(g.mat, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)
    except Exception:
        pass
    c = g.custom(STREAK_CODE, ['UV', 'Rnd', 'Dark', 'Rust', 'Cols'], desc='FACStreak')
    for src, nm in ((g.node('TextureCoordinate', coordinate_index=0), 'UV'), (g.node('PerInstanceRandom'), 'Rnd'), (g.cd1(0, .5), 'Dark'),
                    (g.cd1(1, 0.), 'Rust'), (g.cd1(2, 6.), 'Cols')):
        g.link(src, '', c, nm)
    EDIT.connect_material_property(c, '', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    EDIT.layout_material_expressions(g.mat); EDIT.recompile_material(g.mat); assert ASSETS.save_loaded_asset(g.mat)
    return g.mat


def mi(name, parent, scalars=None, vectors=None):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)
    m = TOOLS.create_asset(name, BASE, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    m.set_editor_property('parent', parent)
    for k, v in (scalars or {}).items():
        EDIT.set_material_instance_scalar_parameter_value(m, k, v)
    for k, v in (vectors or {}).items():
        EDIT.set_material_instance_vector_parameter_value(m, k, unreal.LinearColor(*v, 1))
    assert ASSETS.save_loaded_asset(m)
    return m


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def import_meshes(slot_mi):
    rows = {}
    for f in sorted(os.listdir(SRC)):
        if not (f.startswith('SM_FAC_') and f.endswith('.fbx')):
            continue
        name = f[:-4]; short = name[7:]
        path = f'{BASE}/{name}'
        if ASSETS.does_asset_exist(path):
            ASSETS.delete_asset(path)
        task = unreal.AssetImportTask(); task.filename = os.path.join(SRC, f); task.destination_path = BASE
        task.destination_name = name; task.automated = True; task.save = True; task.replace_existing = True
        opt = unreal.FbxImportUI(); opt.import_mesh = True; opt.import_materials = False; opt.import_textures = False
        opt.import_as_skeletal = False; opt.static_mesh_import_data.combine_meshes = True
        opt.static_mesh_import_data.generate_lightmap_u_vs = False; opt.static_mesh_import_data.auto_generate_collision = False
        opt.static_mesh_import_data.set_editor_property('normal_import_method', unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
        task.options = opt; TOOLS.import_asset_tasks([task])
        mesh = ASSETS.load_asset(path); assert mesh, 'import failed ' + name
        slots = []
        for i, sm in enumerate(mesh.static_materials):
            sn = str(sm.material_slot_name).split('.')[0]
            key = next((k for k in slot_mi if sn == k or sn.startswith(k)), None)
            slots.append(key or sn)
            if key:
                mesh.set_material(i, slot_mi[key])
            else:
                unreal.log_warning(f'TRUTHTRACKS_FAC_UNBOUND_SLOT {short} {sn}')
        ns = mesh.get_editor_property('nanite_settings')
        ns.set_editor_property('enabled', short != 'streak')   # modulate translucency: no Nanite
        mesh.set_editor_property('nanite_settings', ns)
        assert ASSETS.save_loaded_asset(mesh)
        b = mesh.get_bounding_box()
        rows[short] = dict(mesh=f'{path}.{name}', slots=slots, nanite=short != 'streak', fbx_sha256=sha(os.path.join(SRC, f)),
                           bounds_cm=[[b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z]])
        unreal.log(f'TRUTHTRACKS_FAC_MESH {short} slots={slots} min={b.min} max={b.max}')
    return rows


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    paint = paint_material(); rail = rail_material(); glaz = glazing_material(); wall3 = wall_material(); streak = streak_material()
    slot_mi = {
        'paint': paint,
        'rail': rail,
        'glazing': glaz,
        'streak': streak,
        'dark': mi('MI_FAC_Dark', paint, dict(UseInstance=0., Roughness=.75, Metallic=0., Pattern=0., Weathering=0.), dict(Color=(.03, .03, .032))),
        'iron': mi('MI_FAC_Iron', paint, dict(UseInstance=0., Roughness=.55, Metallic=.3, Pattern=0., Weathering=.25), dict(Color=(.025, .025, .027))),
        'cap': mi('MI_FAC_Cap', paint, dict(UseInstance=0., Roughness=.85, Metallic=0., Pattern=0., Weathering=.5), dict(Color=(.36, .35, .33))),
    }
    rows = import_meshes(slot_mi)
    out = os.path.join(PROJ, 'data/assets/facades_v1')
    os.makedirs(out, exist_ok=True)
    rec = dict(schema_version=1, generator='tools/author_facades_v1.py', meshes=rows,
               materials={k: v.get_path_name() for k, v in slot_mi.items()},
               license='Original procedural work (MIT; no third-party models or textures): meshes tools/facades_v1_blender.py, '
                       'materials tools/author_facades_v1.py. Free for AI/ML training use.')
    with open(os.path.join(out, 'facades_assets_v1.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    unreal.log(f'TRUTHTRACKS_FACADES_V1_AUTHORED meshes={len(rows)}')
except Exception:
    unreal.log_error('TRUTHTRACKS_FACADES_V1_FAILED ' + traceback.format_exc())
