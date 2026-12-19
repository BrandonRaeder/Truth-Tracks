"""MIT. UE entry: import the rolling stock v1 parts as Nanite meshes and author their materials under /Game/RollingStockV1.

Run via tools/run_author_rolling_stock_v1.py (wrapped in tools/ue_lock.py). Inputs: Saved/AssetStaging/rolling_stock_v1/SM_RS_*.fbx
(tools/rolling_stock_v1_blender.py; original procedural geometry, MIT / CC0-equivalent; no third-party textures).

M_RS_Master (opaque, ISM + Nanite usage): one HLSL graph, the slot kind chosen by the MI scalar `Kind`. Everything is evaluated
in the car frame from UV1 = (local x, local z) and UV2 = (local y, zone) baked into the meshes, so liveries and dirt ride with
the vehicle. Per-instance custom data (tools/rolling_stock_v1.py NCD = 20): 0-2 primary, 3-5 secondary, 6-8 accent,
9 livery pattern, 10 grime, 11 head-lamp radiance, 12 tail-lamp radiance, 13 seed, 14-15 stripe band z, 16-17 window band z,
18 half length, 19 flags (1 stainless, 2 cab warning panel, 4 contrasting doors, 8 roof in body colour).
Kinds: 0 body 1 door 2 roof 3 under 4 frame 5 gap 6 window 7 lamp_head 8 lamp_tail 9 metal 10 wheel 11 sign 12 grille
13 freight 14 container 15 yellow 16 tread 17 load.
  body / door / roof   livery patterns (plain, stripe, dark window band, two-tone, stainless + stripes with fluting normal,
                       swoosh rising to the cab ends, wide lower band), cab warning panel, contrasting doors; lower-body dirt,
                       rain streaks under the windows, roof soot; roughness rises with grime
  window               MI_RS_WindowGlazing (label pass: glass owned by the train) - opaque glazing: glossy reflection + interior mapping in the window's tangent frame (opposite wall
                       with its windows, seat rows, floor, ceiling with a light strip); dark cab behind windscreens
  freight / container  base colour + rust patches and streaks, dust, stencilled reporting-mark blocks; container ribs
  lamps / sign         emissive radiance from custom data 11 / 12 (head white, tail red); LED destination text
  under / wheel / tread / metal   dark steel with brake dust, polished wheel treads
Writes data/assets/rolling_stock_v1/rolling_stock_assets_v1.json.
"""
import hashlib
import json
import os
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/RollingStockV1'
PROJ = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
SRC = os.path.join(PROJ, 'Saved/AssetStaging/rolling_stock_v1')
KINDS = ['body', 'door', 'roof', 'under', 'frame', 'gap', 'window', 'lamp_head', 'lamp_tail', 'metal', 'wheel', 'sign', 'grille',
         'freight', 'container', 'yellow', 'tread', 'load']

HLSL = r'''
#define RS_H(vv) frac(sin(dot(vv, float2(127.1, 311.7))) * 43758.5453)
#define RS_S(ff) ((ff) * (ff) * (3 - 2 * (ff)))
#define RS_VN(qq) (lerp(lerp(RS_H(floor(qq)), RS_H(floor(qq) + float2(1, 0)), RS_S(frac(qq)).x), lerp(RS_H(floor(qq) + float2(0, 1)), RS_H(floor(qq) + float2(1, 1)), RS_S(frac(qq)).x), RS_S(frac(qq)).y))
// the FBX importer flips V (v_ue = 1 - v): undo it for the metre-valued channels
UV0.y = 1.0 - UV0.y;
float x = UV1.x, z = 1.0 - UV1.y, y = UV2.x, zone = floor(1.0 - UV2.y + 0.5);
float k = floor(Kind + 0.5);
float pat = floor(D9 + 0.5), grime = saturate(D10), seed = D13;
float zs0 = D14, zs1 = D15, zw0 = D16, zw1 = D17, hl = max(D18, 1.0), fl = D19;
float stainless = fmod(fl, 2.0) >= 1.0 ? 1.0 : 0.0;
float warn = fmod(floor(fl / 2.0), 2.0) >= 1.0 ? 1.0 : 0.0;
float doorc = fmod(floor(fl / 4.0), 2.0) >= 1.0 ? 1.0 : 0.0;
float roofp = fmod(floor(fl / 8.0), 2.0) >= 1.0 ? 1.0 : 0.0;
float3 c = C0; float rough = 0.34; float metal = 0.0; float spec = 0.5; float3 em = 0; float3 nt = float3(0, 0, 1);
float n1 = RS_VN(float2(x * 1.7 + seed, z * 0.9));
float n2 = RS_VN(float2(x * 11.0 + seed * 3.1, z * 0.32));
float n3 = RS_VN(float2(x * 4.3 + seed * 1.7, z * 3.1));
float3 dirt = float3(0.105, 0.088, 0.07);
float lower = saturate((1.95 - z) / 1.3);
float side = abs(y) > 1.0 ? 1.0 : 0.0;
if (k < 2.5) {
    float ax = abs(x); float endu = saturate((ax - (hl - 7.5)) / 6.5);
    if (pat < 0.5) { }
    else if (pat < 1.5) { if (z > zs0 && z < zs1) c = C1; if (z > zs1 + 0.05 && z < zs1 + 0.11) c = C2; }
    else if (pat < 2.5) { if (z > zw0 - 0.13 && z < zw1 + 0.15) c = float3(0.028, 0.03, 0.033); if (z > zs0 && z < zs1) c = C1; }
    else if (pat < 3.5) { if (z < zs1) c = C1; if (abs(z - zs1) < 0.035) c = C2; }
    else if (pat < 4.5) {
        c = float3(0.50, 0.51, 0.52); metal = 1.0; rough = 0.3;
        if (z > zs0 && z < zs1) { c = C1; metal = 0.0; rough = 0.36; }
        if (z > zw1 + 0.09 && z < zw1 + 0.21) { c = C2; metal = 0.0; rough = 0.36; }
        if (k < 0.5 && side > 0.5 && z < zw0 - 0.12 && z > zs1 + 0.04) nt = normalize(float3(0.22 * sin(x * 6.2831853 / 0.065), 0, 1));
    }
    else if (pat < 5.5) {
        float lift = endu * endu * (zw1 - zs1 + 0.25);
        float a0 = zs0 + lift, a1 = zs1 + lift * 1.3;
        if (z > a0 && z < a1) c = C1;
        if (z > a1 + 0.05 && z < a1 + 0.11) c = C2;
    }
    else { if (z < zs1 + 0.3) c = C1; if (z > zs1 + 0.36 && z < zs1 + 0.43) c = C2; }
    if (k > 0.5 && k < 1.5) { if (doorc > 0.5) { c = C2; metal = 0.0; } c *= 0.97; }
    if (zone > 0.5 && zone < 1.5 && warn > 0.5 && z < zw0 - 0.06) { c = float3(0.78, 0.53, 0.02); metal = 0.0; rough = 0.4; }
    if (k > 1.5) {
        c = roofp > 0.5 ? c * 0.9 : (stainless > 0.5 ? float3(0.42, 0.43, 0.44) : float3(0.19, 0.195, 0.2));
        metal = stainless > 0.5 ? 0.8 : 0.0; rough = 0.5;
        c = lerp(c, dirt * 0.8, saturate(grime * (0.35 + 0.6 * n1)));
    }
    // dirt: lower body + rain streaks under the windows
    float streak = smoothstep(0.55, 0.92, RS_VN(float2(x * 15.0 + seed, z * 0.18))) * saturate((zw0 - z) / 1.1) * (z < zw0 ? 1.0 : 0.0);
    c = lerp(c, dirt * (0.75 + 0.5 * n1), saturate(grime * (0.62 * lower * lower * (0.6 + 0.7 * n1) + 0.32 * streak)));
    rough = lerp(rough, 0.72, grime * (0.35 + 0.4 * lower));
    metal *= 1.0 - 0.6 * grime * lower;
}
else if (k < 3.5) {                                     // underframe / bogie paint
    c = lerp(float3(0.045, 0.043, 0.04), float3(0.13, 0.08, 0.05), saturate(grime * (0.4 + 0.8 * n3)));
    rough = 0.72; metal = 0.25;
}
else if (k < 4.5) { c = float3(0.016, 0.016, 0.017); rough = 0.45; }
else if (k < 5.5) { c = float3(0.006, 0.006, 0.006); rough = 0.85; }
else if (k < 6.5) {                                     // opaque glazing with interior mapping
    float3 N = normalize(Nw); float3 T = Tw - N * dot(Tw, N); T = normalize(T + float3(1e-5, 0, 0)); float3 B = cross(N, T);
    if (B.z < 0) B = -B;
    float3 d = -normalize(Cv);
    float dN = dot(d, N), dT = dot(d, T), dB = dot(d, B);
    float3 ci = float3(0.02, 0.021, 0.024);
    if (zone < 0.5 && dN < -0.02) {
        float W = max(2.0 * abs(y), 1.6), D = W - 0.16;
        float flo = zw0 - 0.82, cei = zw1 + 0.38;
        float tw = D / max(-dN, 1e-3);
        float tf = dB < -1e-3 ? (z - flo) / -dB : 1e4;
        float tc = dB > 1e-3 ? (cei - z) / dB : 1e4;
        float t = min(tw, min(tf, tc));
        float hx = x + dT * t, hz = z + dB * t;
        // smooth saloon lighting: a ceiling light line along the car centre; surfaces are lit by distance to it
        // (no stepped bands); seat backs are soft-edged silhouettes against the lit far wall / floor
        float latH = -dN * t;                                    // lateral depth of the hit from the glass
        float dl = length(float2(latH - D * 0.5, cei - 0.05 - (z + dB * t)));
        float lit = 0.25 + 0.75 / (1.0 + dl * dl * 0.9);         // smooth falloff from the light line
        float post = smoothstep(0.06, 0.13, frac((hx + seed * 0.37) / 1.9)) * smoothstep(1.0, 0.94, frac((hx + seed * 0.37) / 1.9));
        float winF = smoothstep(zw0, zw0 + 0.05, hz) * smoothstep(zw1, zw1 - 0.05, hz) * post;
        float3 wall = lerp(float3(0.30, 0.29, 0.27), float3(0.08, 0.09, 0.11), (t == tw) ? winF : 0.0);   // far windows: dark night outside
        ci = (t == tf) ? float3(0.06, 0.06, 0.065) : wall;
        if (t == tc) ci = float3(0.40, 0.40, 0.38);
        float strip = exp(-pow((latH - D * 0.5) / 0.10, 2.0)) * ((t == tc) ? 1.0 : 0.0);
        ci *= lit;
        float3 lightEm = strip * float3(1.0, 0.97, 0.9) * (20.0 + 200.0 * Night);
        // seat rows (pitch 0.92 m): the nearest seat back crossing the ray darkens it (soft edges, no hard cut)
        float p = 0.92;
        float sh_ = frac(seed * 0.13);
        float3 seatc = lerp(float3(0.045, 0.05, 0.06), float3(0.03, 0.05, 0.11), sh_) * (0.8 + 0.4 * frac(seed * 0.71));
        float occ = 0.0;
        for (int s = 0; s < 3; s++) {
            if (abs(dT) < 1e-3) break;
            float xs = dT > 0 ? (floor(x / p) + 1 + s) * p : (ceil(x / p) - 1 - s) * p;
            float ts = (xs - x) / dT;
            if (ts <= 0 || ts >= t) break;
            float lat = -dN * ts, hzs = z + dB * ts;
            float inH = smoothstep(flo + 0.40, flo + 0.46, hzs) * smoothstep(flo + 1.20, flo + 1.12, hzs);
            float inL = max(smoothstep(1.34, 1.24, lat), smoothstep(D - 1.34, D - 1.24, lat));
            occ = max(occ, inH * inL);
            if (occ > 0.99) break;
        }
        ci = lerp(ci, seatc * (0.4 + 0.6 * lit), occ);
        lightEm *= 1.0 - occ;
        ci *= exp(-t * 0.05);
        em += lightEm + ci * Night * 35.0;               // after dusk the saloon is lit from inside
    }
    c = ci * 0.42; rough = 0.035; spec = 0.5; metal = 0.0;
    c = lerp(c, dirt * 0.5, grime * 0.25 * (1.0 - smoothstep(zw0, zw0 + 0.25, z)));
}
else if (k < 7.5) { c = float3(0.55, 0.55, 0.52); rough = 0.12; em = float3(1.0, 0.96, 0.86) * D11; }
else if (k < 8.5) { c = float3(0.22, 0.012, 0.01); rough = 0.15; em = float3(1.0, 0.03, 0.01) * D12; }
else if (k < 9.5) { c = lerp(float3(0.11, 0.11, 0.115), float3(0.12, 0.07, 0.045), saturate(grime * n3)); rough = 0.5; metal = 0.6; }
else if (k < 10.5) { c = lerp(float3(0.09, 0.07, 0.055), float3(0.15, 0.08, 0.045), n3); rough = 0.62; metal = 0.4; }
else if (k < 11.5) {                                    // LED destination display
    float2 q = float2(UV0.x, UV0.y);
    float2 cell = floor(q / 0.012);
    float row = frac(q.y / 0.24);
    float ch = RS_H(floor(float2(q.x / 0.085, seed)));
    float on = (row > 0.2 && row < 0.8 && RS_H(cell + seed) > 0.45 && ch > 0.2 && frac(q.x / 0.085) < 0.8) ? 1.0 : 0.0;
    c = float3(0.01, 0.01, 0.01); rough = 0.1; em = float3(1.0, 0.55, 0.08) * on * 220.0;
}
else if (k < 12.5) {                                    // louvres / grilles
    c = C0 * 0.35 + 0.01; rough = 0.55; metal = 0.3;
    nt = normalize(float3(0, 0.6 * sin(UV0.y * 6.2831853 / 0.045), 1));
    c = lerp(c, dirt * 0.6, grime * 0.5);
}
else if (k < 13.5) {                                    // freight car body: paint, weathering style, rust, dust, stencils
    // weathering style per car (seed): faded / sun-bleached paint, rust amount, repaint patch over the reporting marks
    float st1 = frac(seed * 0.371), st2 = frac(seed * 0.713), st3 = frac(seed * 0.519);
    float lum0 = dot(c, float3(0.2126, 0.7152, 0.0722));
    if (st1 < 0.3) c = lerp(c, lum0 * 1.15 + float3(0.05, 0.045, 0.04), 0.35 + 0.3 * st2);
    float rustk = 0.45 + 1.1 * st2;
    float rust = smoothstep(0.58, 0.85, 0.6 * RS_VN(float2(x * 2.3 + seed, z * 2.1)) + 0.5 * RS_VN(float2(x * 7.0 + seed * 2.0, z * 0.45)));
    float rs = smoothstep(0.62, 0.95, RS_VN(float2(x * 19.0 + seed, z * 0.22)));
    float3 rc = float3(0.16, 0.065, 0.03) * (0.7 + 0.6 * n3);
    float3 paint = c;
    rough = lerp(0.45, 0.85, grime);
    if (side > 0.5) {
        // stencils read left to right from either side: u runs from the viewer's left end of the car
        float u = (y > 0 ? -x : x) + hl;
        if (st3 < 0.35 && u > 0.6 && u < 4.9 && z > 1.9 && z < 2.62) c = paint * float3(0.82 + 0.3 * st2, 0.8 + 0.25 * st1, 0.78 + 0.3 * st3);  // repaint patch
        static const uint RS_FLO[36] = {714286,135364,279086,266527,305544,539711,492620,139807,476718,1001006,1033774,509487,34350,574759,492607,492607,951854,1033777,135310,270620,103729,33825,710513,708145,575022,509487,575022,509487,459838,135327,575025,575025,706097,141873,345649,139807};
        static const uint RS_FHI[36] = {14899,14468,31812,14896,8479,14896,14897,2114,14897,6416,17969,15921,14881,7473,31777,1057,31281,17969,14468,6440,17701,31777,17969,17977,14897,1057,22837,17701,15888,4228,14897,4433,10933,17962,4228,31778};
        // layouts: 36 random letter, 37 random digit, 38 space, else glyph 0-9 / 10-35 A-Z
        static const uint L0[11] = {36,36,36,36,38,37,37,37,37,37,37};                       // reporting mark + car number
        static const uint L1[13] = {21,13,38,21,22,29,38,37,37,37,37,37,37};                 // LD LMT dddddd
        static const uint L2[12] = {12,10,25,34,38,37,37,37,37,38,12,15};                    // CAPY dddd CF
        static const uint L3[12] = {21,29,38,32,29,38,37,37,37,37,37,38};                    // LT WT ddddd
        static const uint L4[12] = {11,21,29,38,37,37,38,37,37,38,38,38};                    // BLT dd dd
        float chh = 0, z0 = 0, u0 = 0; int n = 0, kind = -1;
        if (z > 2.28 && z < 2.53 && u > 0.9) { chh = 0.25; z0 = 2.28; u0 = 0.9; n = 11; kind = 0; }
        else if (z > 1.97 && z < 2.15 && u > 0.9) { chh = 0.18; z0 = 1.97; u0 = 0.9; n = 13; kind = 1; }
        else if (z > 1.94 && z < 2.3 && u > 2.0 * hl - 3.3) { int ln = (int)floor((2.3 - z) / 0.12); chh = 0.085; z0 = 2.3 - (ln + 1) * 0.12 + 0.02; u0 = 2.0 * hl - 3.3; n = 12; kind = 2 + ln; }
        if (kind >= 0) {
            float cw = chh * 5.0 / 7.0, pitch = cw * 1.32;
            int ci = (int)floor((u - u0) / pitch);
            float px = (u - u0 - ci * pitch) / cw, py = (z0 + chh - z) / chh;
            if (ci >= 0 && ci < n && px < 1.0 && py >= 0.0 && py < 1.0) {
                uint code = kind == 0 ? L0[ci] : (kind == 1 ? L1[ci] : (kind == 2 ? L2[ci] : (kind == 3 ? L3[ci] : L4[ci])));
                float hsh = RS_H(float2(ci * 1.37 + kind * 11.0, seed * 0.917));
                uint g = code == 36 ? 10 + (uint)floor(hsh * 25.999) : (code == 37 ? (uint)floor(hsh * 9.999) : code);
                if (kind == 0 && code == 36) g = 10 + (uint)floor(RS_H(float2(ci * 1.37, floor(seed * 0.21))) * 25.999);   // same owner prefix on sister cars
                int col = (int)floor(px * 5.0), row = (int)floor(py * 7.0);
                uint bits = row < 4 ? RS_FLO[g] : RS_FHI[g];
                int bi = (row < 4 ? row : row - 4) * 5 + col;
                if (code != 38 && ((bits >> bi) & 1u) != 0u) {
                    float ink = dot(paint, float3(0.2126, 0.7152, 0.0722)) > 0.33 ? 0.03 : 0.62;
                    c = lerp(c, float3(ink, ink, ink * 0.97), 0.92 - 0.45 * grime * RS_VN(float2(x * 3.0, z * 9.0)));
                }
            }
        }
    }
    c = lerp(c, rc, saturate(grime * rustk * (0.8 * rust + 0.45 * rs)));
    c = lerp(c, float3(0.2, 0.17, 0.13), saturate(grime * 0.5 * lower * (0.5 + n1)));
}
else if (k < 14.5) {                                    // container: corrugated steel, dirt, small marks
    nt = normalize(float3(0.45 * sin(UV0.x * 6.2831853 / 0.28), 0, 1));
    float rs = smoothstep(0.62, 0.95, RS_VN(float2(UV0.x * 9.0 + seed, UV0.y * 0.3)));
    c = lerp(c, c * 0.55 + float3(0.05, 0.03, 0.015), saturate(grime * (0.5 * rs + 0.3 * n1)));
    rough = 0.55;
    float mk = (frac(UV0.x / 0.12) < 0.7 && RS_H(floor(float2(UV0.x / 0.12, UV0.y / 0.15) + seed)) > 0.4 && UV0.y > 2.3 && UV0.y < 2.6 && frac(UV0.x / 6.0) > 0.8) ? 1.0 : 0.0;
    c = lerp(c, float3(0.6, 0.6, 0.58), mk);
}
else if (k < 15.5) { c = lerp(float3(0.72, 0.5, 0.02), dirt, saturate(grime * (0.3 + 0.5 * n1))); rough = 0.45; }
else if (k < 16.5) { c = float3(0.55, 0.54, 0.53); rough = 0.22; metal = 1.0; }
else { c = C0 * (0.65 + 0.7 * RS_VN(UV0.xy * 9.0 + seed)); rough = 0.88; }
R = saturate(rough); M = saturate(metal); S = spec; E = em; NT = nt;
return max(c, 0.0);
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

    def custom(self, code, inputs, otype='CMOT_FLOAT3', outputs=(), desc='RS'):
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


def master():
    g = G(make('M_RS_Master'))
    for u in (unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES, unreal.MaterialUsage.MATUSAGE_NANITE):
        try:
            EDIT.set_material_usage(g.mat, u)
        except Exception:
            pass
    g.mat.set_editor_property('used_with_instanced_static_meshes', True)
    try:
        g.mat.set_editor_property('used_with_nanite', True)
    except Exception:
        pass
    ins = ['UV0', 'UV1', 'UV2', 'C0', 'C1', 'C2'] + [f'D{i}' for i in range(9, 20)] + ['Cv', 'Nw', 'Tw', 'Kind', 'Night']
    c = g.custom(HLSL, ins, outputs=[('R', 'CMOT_FLOAT1'), ('M', 'CMOT_FLOAT1'), ('S', 'CMOT_FLOAT1'), ('E', 'CMOT_FLOAT3'), ('NT', 'CMOT_FLOAT3')], desc='RSMaster')
    srcs = [(g.node('TextureCoordinate', coordinate_index=0), 'UV0'), (g.node('TextureCoordinate', coordinate_index=1), 'UV1'),
            (g.node('TextureCoordinate', coordinate_index=2), 'UV2')]
    for i, nm in ((0, 'C0'), (3, 'C1'), (6, 'C2')):
        srcs.append((g.node('PerInstanceCustomData3Vector', data_index=i, const_default_value=unreal.LinearColor(.5, .5, .5, 1)), nm))
    for i in range(9, 20):
        srcs.append((g.node('PerInstanceCustomData', data_index=i, const_default_value=0.), f'D{i}'))
    srcs += [(g.node('CameraVectorWS'), 'Cv'), (g.node('VertexNormalWS'), 'Nw'), (g.node('VertexTangentWS'), 'Tw'),
             (g.node('ScalarParameter', parameter_name='Kind', default_value=0.), 'Kind'), (g.node('ScalarParameter', parameter_name='Night', default_value=0.), 'Night')]
    for src, nm in srcs:
        g.link(src, '', c, nm)
    P = unreal.MaterialProperty
    EDIT.connect_material_property(c, '', P.MP_BASE_COLOR)
    EDIT.connect_material_property(c, 'R', P.MP_ROUGHNESS)
    EDIT.connect_material_property(c, 'M', P.MP_METALLIC)
    EDIT.connect_material_property(c, 'S', P.MP_SPECULAR)
    EDIT.connect_material_property(c, 'E', P.MP_EMISSIVE_COLOR)
    EDIT.connect_material_property(c, 'NT', P.MP_NORMAL)
    EDIT.layout_material_expressions(g.mat); EDIT.recompile_material(g.mat); assert ASSETS.save_loaded_asset(g.mat)
    return g.mat


def mi(name, parent, kind):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)
    m = TOOLS.create_asset(name, BASE, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    m.set_editor_property('parent', parent)
    EDIT.set_material_instance_scalar_parameter_value(m, 'Kind', float(kind))
    assert ASSETS.save_loaded_asset(m)
    return m


def cap(s):
    return ''.join(p[:1].upper() + p[1:] for p in s.split('_'))


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def import_meshes(slot_mi):
    rows = {}
    for f in sorted(os.listdir(SRC)):
        if not (f.startswith('SM_RS_') and f.endswith('.fbx')):
            continue
        name = f[:-4]; short = name[6:]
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
            key = next((k for k in sorted(slot_mi, key=len, reverse=True) if sn == k or sn.startswith(k)), None)
            slots.append(key or sn)
            if key:
                mesh.set_material(i, slot_mi[key])
            else:
                unreal.log_warning(f'TRUTHTRACKS_RS_SLOT_UNBOUND {short} {sn}')
        ns = mesh.get_editor_property('nanite_settings')
        ns.set_editor_property('enabled', True)
        mesh.set_editor_property('nanite_settings', ns)
        assert ASSETS.save_loaded_asset(mesh)
        b = mesh.get_bounding_box()
        try:
            uvs = unreal.EditorStaticMeshLibrary.get_num_uv_channels(mesh, 0)
        except Exception:
            uvs = -1
        rows[short] = dict(mesh=f'{path}.{name}', slots=slots, nanite=True, uv_channels=uvs, fbx_sha256=sha(os.path.join(SRC, f)),
                           bounds_cm=[[b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z]])
        unreal.log(f'TRUTHTRACKS_RS_MESH {short} slots={slots} uv={uvs} min={b.min} max={b.max}')
        if 0 <= uvs < 3:
            unreal.log_warning(f'TRUTHTRACKS_RS_UV_COUNT {short} uv_channels={uvs} (editor query; FBX carries UVMap, UV1, UV2)')
    return rows


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    mm = master()
    if ASSETS.does_asset_exist(f'{BASE}/MI_RS_Window'):          # renamed to MI_RS_WindowGlazing (labels: glass)
        ASSETS.delete_asset(f'{BASE}/MI_RS_Window')
    mats = {s: mi('MI_RS_WindowGlazing' if s == 'window' else f'MI_RS_{cap(s)}', mm, k) for k, s in enumerate(KINDS)}
    rows = import_meshes(mats)
    out = os.path.join(PROJ, 'data/assets/rolling_stock_v1')
    os.makedirs(out, exist_ok=True)
    rec = dict(schema_version=1, generator='tools/author_rolling_stock_v1.py', meshes=rows, materials={k: v.get_path_name() for k, v in mats.items()},
               master=mm.get_path_name(), kinds=KINDS,
               license='Original procedural geometry and materials (MIT / CC0-equivalent): tools/rolling_stock_geom_v1.py, '
                       'tools/rolling_stock_v1_blender.py, tools/author_rolling_stock_v1.py. No third-party models or textures.')
    with open(os.path.join(out, 'rolling_stock_assets_v1.json'), 'w') as fh:
        json.dump(rec, fh, indent=1)
    unreal.log(f'TRUTHTRACKS_ROLLING_STOCK_V1_AUTHORED meshes={len(rows)} materials={len(mats)}')
except Exception:
    unreal.log_error('TRUTHTRACKS_ROLLING_STOCK_V1_FAILED ' + traceback.format_exc())
