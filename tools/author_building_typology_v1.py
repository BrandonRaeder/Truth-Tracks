"""MIT. UE entry: author building typology v1 masters (original work, no external textures).

M_GlazingV1 (opaque reflective glazing for kit glass panes; per-instance custom data, 12 floats):
  0-2 glass tint (linear), 3 coating reflectivity (metallic), 4 spandrel fraction of pane height, 5-7 spandrel rgb,
  8 pane width m, 9 pane height m, 10 interior level, 11 room depth m.
  Interior mapping: a ray-box room behind each pane (back wall, side walls, floor, ceiling with light panels, blinds),
  lit through the surface (sunlit facades show brighter rooms); vision glass is a near-mirror (Lumen reflections);
  spandrel band = opaque coated panel; tiny per-pane normal tilt breaks the perfect mirror (real pane distortion).
M_SolidV1 (rooftop penthouses, crowns, awnings, mullions; 6 floats): 0-2 rgb, 3 roughness, 4 metallic, 5 louvre stripes.
Run via tools/run_author_building_typology_v1.py (wrapped in tools/ue_lock.py).
"""
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Buildings/TypologyV1'

GLAZING_HLSL = r'''
float W = max(Size.x, 0.2), H = max(Size.y, 0.2);
float3 ax = normalize(Ax - dot(Ax, Nw) * Nw);
float3 up = normalize(cross(Nw, ax));
if (up.z < 0) up = -up;
float3 d = -Cam;                                   // view ray into the facade
float dx = dot(d, ax), dy = dot(d, Nw), dz = dot(d, up);
float px = saturate(UV.x) * W, pz = (1.0 - saturate(UV.y)) * H;
float spH = Spandrel * H;
float sp = step(pz, spH);
float floorZ = spH - 0.85, ceilZ = H + 0.3;
float tx = dx > 1e-4 ? (W - px) / dx : (dx < -1e-4 ? -px / dx : 1e6);
float tz = dz > 1e-4 ? (ceilZ - pz) / dz : (dz < -1e-4 ? (floorZ - pz) / dz : 1e6);
float ty = dy < -1e-4 ? Depth / -dy : 1e6;
float t = min(tx, min(ty, tz));
float3 hit = float3(px + dx * t, -dy * t, pz + dz * t);   // along, depth, height
float r1 = frac(Rnd * 7.13), r2 = frac(Rnd * 13.7), r3 = frac(Rnd * 31.1), r4 = frac(Rnd * 57.3);
float3 wallC = lerp(float3(0.5, 0.48, 0.44), float3(0.68, 0.66, 0.62), r1);
float3 c;
if (t == ty) {                                      // back wall: partitions / furniture silhouettes
    c = wallC * 0.85;
    float furn = step(hit.z, floorZ + 0.75 + 0.5 * r2) * step(frac(hit.x / (1.4 + r3) + r4), 0.55);
    float door = step(abs(frac(hit.x / max(W, 1.0) + r2) - 0.5), 0.12) * step(hit.z, floorZ + 2.1);
    c = lerp(c, float3(0.08, 0.07, 0.06), furn * 0.8);
    c = lerp(c, float3(0.22, 0.2, 0.18), door * (1 - furn));
} else if (t == tz) {
    if (dz > 0) {                                   // ceiling with light panels
        c = float3(0.78, 0.78, 0.76);
        float panel = step(frac(hit.y / 1.8 + r3), 0.3) * step(frac(hit.x / 1.2 + r1), 0.5);
        c = lerp(c, float3(1.6, 1.58, 1.5), panel * step(0.25, r2));
    } else {
        c = lerp(float3(0.1, 0.085, 0.07), float3(0.25, 0.23, 0.2), r4);   // floor / carpet
    }
} else {
    c = wallC * 0.7;
}
c *= lerp(0.45, 1.0, saturate(1.0 - hit.y / (Depth * 1.5)));
// blinds: per pane, partially lowered from the top of the vision area
float blind = step(r2, 0.38) * lerp(0.12, 0.85, r3);
float zf = (pz - spH) / max(H - spH, 0.1);
float slat = 0.85 + 0.15 * step(0.5, frac(pz / 0.06));
c = lerp(c, float3(0.6, 0.58, 0.53) * slat, step(1.0 - blind, zf));
float3 vision = c * Tint * Interior * Gain;
float3 spandrelC = SpandrelRGB * (0.92 + 0.16 * r1);
// mullion-like dark seam at the spandrel / vision transition
float seam = (1 - sp) * step(pz, spH + 0.05) * step(0.001, Spandrel);
Rough = lerp(0.025 + 0.035 * r4, 0.34, sp);
Metal = lerp(Reflect, 0.25, sp);
Spec = lerp(1.0, 0.5, sp);
float tilt = 0.012;
NormalOut = normalize(float3((r1 - 0.5) * tilt, (r3 - 0.5) * tilt, 1.0));
float3 visionBase = lerp(vision, Tint * 0.8, Reflect);    // coated glass: F0 ~ lerp(0.08, tint, metallic); faint tinted body colour
// Downward reflections (camera above the pane) see streets and the lower floors of neighbours. Lumen's software traces
// cannot hit those (procedural ground/walls carry no distance field) and return the black lower sky hemisphere: towers
// read as black slabs from altitude. Replace that part of the mirror by the reflected sunlit ground as a lit diffuse term
// (F * ground albedo * horizontal/vertical irradiance ratio), so it follows the scene exposure and sun.
float3 R = reflect(-Cam, Nw);
float down = saturate(-R.z * 2.5) * (1 - sp);
float cosV = saturate(dot(Cam, Nw));
float F0 = lerp(0.06, dot(Tint * 0.8, float3(0.2126, 0.7152, 0.0722)), Reflect);
float Fr = F0 + (1 - F0) * pow(1 - cosV, 5);
// buildings v4: the reflected street is lit by the sun and sky, not by this facade's own irradiance (the old lit diffuse
// term made shaded facades read as black glass from altitude under a bright hazy sky). Reflected ground radiance =
// albedo x (sun illuminance at the pane x sun elevation / pi + sky radiance), as emissive luminance (follows exposure, sun
// and sky colour); the Lumen specular lobe is faded out there (it would only add the black lower hemisphere).
float3 Lground = float3(0.2, 0.19, 0.175) * (SunE * saturate(SunDir.z) / 3.14159265 + SkyUp);
Emis = down * (1 - sp) * Fr * Lground * (0.85 + 0.3 * r2);
visionBase = lerp(visionBase, vision * (1 - Fr) * 0.5, down);
Metal = lerp(Metal, 0.0, down);
Spec = lerp(Spec, 0.04, down);
Rough = lerp(Rough, 0.3, down);
// night (MPC_WeatherV1; InteriorNight = 0 by default -> emission unchanged). Curtain-wall towers follow the office schedule
// (night v1: InteriorOfficeFraction by local clock; else the generic InteriorLitFraction). Late-night towers are lit in
// clusters, not uniformly: active floors / tenant zones (cleaning crews, late tenants), scattered single offices on dark
// floors, a dim corridor / emergency share. Light colour per zone 2700-5000 K (mostly warm-neutral), brightness varies;
// the glass tint is kept but normalised (transmission ~0.6), so lit rooms are not blue.
float share = OfficeFrac > 0 ? OfficeFrac : LitFrac;
float flo = floor(WP.z / 350.0);
float2 blk = floor(WP.xy / 3000.0);
float hF = frac(sin(dot(float3(blk, flo), float3(12.9898, 78.233, 37.719))) * 43758.5453);
float3 wq = floor(WP / float3(900.0, 900.0, 350.0));
float hZ = frac(sin(dot(wq, float3(39.346, 11.135, 83.155))) * 24634.6345);
float hP = frac(Rnd * 97.31 + 0.37);
float floorOn = step(hF, min(1.0, share * 1.6));
float key = lerp(hZ, hP, 0.35);
float lit = floorOn * step(key, 0.3 + 0.5 * share) + (1 - floorOn) * step(hP, share * 0.25);
float dim = step(hP, 0.06) * (1 - lit);
float hc = frac(hZ * 7.77 + hF * 3.1);
float3 lc = hc < 0.35 ? float3(1.0, 0.78, 0.55) : (hc < 0.75 ? float3(1.0, 0.88, 0.74) : (hc < 0.92 ? float3(0.96, 0.95, 0.92) : float3(0.86, 0.91, 1.0)));
float3 glassT = lerp(float3(1, 1, 1), Tint / max(dot(Tint, float3(0.2126, 0.7152, 0.0722)), 0.05), 0.35) * 0.6;
float bright = 0.35 + 1.1 * frac(hZ * 13.3 + hP);
Emis += (lit * c * lc * (5.0 + 5.0 * r3) * bright + dim * c * lc * 0.5) * glassT * NightOn * (1 - sp);
return lerp(lerp(visionBase, float3(0.02, 0.02, 0.02), seam), spandrelC, sp);
'''


def make(name):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        ASSETS.delete_asset(path)
    return TOOLS.create_asset(name, BASE, unreal.Material, unreal.MaterialFactoryNew())


def nodef(mat):
    def node(kind, **kw):
        n = EDIT.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in kw.items():
            n.set_editor_property(k, v)
        return n
    return node


def ensure_office_fraction():
    """Night v1: append InteriorOfficeFraction (default 0) to MPC_WeatherV1, keeping the existing parameters (and GUIDs)."""
    mpc = unreal.load_asset('/Game/Materials/WeatherV1/MPC_WeatherV1'); assert mpc
    params = list(mpc.get_editor_property('scalar_parameters'))
    if 'InteriorOfficeFraction' in [str(v.get_editor_property('parameter_name')) for v in params]:
        return
    v = unreal.CollectionScalarParameter(); v.set_editor_property('parameter_name', 'InteriorOfficeFraction'); v.set_editor_property('default_value', 0.)
    params.append(v); mpc.set_editor_property('scalar_parameters', params); assert ASSETS.save_loaded_asset(mpc)


def glazing():
    mat = make('M_GlazingV1'); node = nodef(mat)
    custom = node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, description='GlazingV1', code=GLAZING_HLSL)
    names = ['UV', 'Cam', 'Ax', 'Nw', 'Rnd', 'Tint', 'Reflect', 'Spandrel', 'SpandrelRGB', 'Size', 'Interior', 'Depth', 'Gain', 'SunE', 'SunDir', 'SkyUp',
             'WP', 'NightOn', 'LitFrac', 'OfficeFrac']
    ins = []
    for nm in names:
        it = unreal.CustomInput(); it.set_editor_property('input_name', nm); ins.append(it)
    custom.set_editor_property('inputs', ins)
    outs = []
    for nm, t in (('Rough', unreal.CustomMaterialOutputType.CMOT_FLOAT1), ('Metal', unreal.CustomMaterialOutputType.CMOT_FLOAT1),
                  ('Spec', unreal.CustomMaterialOutputType.CMOT_FLOAT1), ('NormalOut', unreal.CustomMaterialOutputType.CMOT_FLOAT3),
                  ('Emis', unreal.CustomMaterialOutputType.CMOT_FLOAT3)):
        o = unreal.CustomOutput(); o.set_editor_property('output_name', nm); o.set_editor_property('output_type', t); outs.append(o)
    custom.set_editor_property('additional_outputs', outs)

    def link(src, name, out=''):
        assert EDIT.connect_material_expressions(src, out, custom, name), name
    link(node('TextureCoordinate', coordinate_index=0), 'UV')
    link(node('CameraVectorWS'), 'Cam')
    ax = node('Transform', transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL,
              transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD)
    assert EDIT.connect_material_expressions(node('Constant3Vector', constant=unreal.LinearColor(1, 0, 0, 0)), '', ax, '')
    norm = node('Normalize'); assert EDIT.connect_material_expressions(ax, '', norm, '')
    link(norm, 'Ax')
    link(node('VertexNormalWS'), 'Nw')
    link(node('PerInstanceRandom'), 'Rnd')
    link(node('PerInstanceCustomData3Vector', data_index=0, const_default_value=unreal.LinearColor(0.36, 0.39, 0.41, 1)), 'Tint')
    link(node('PerInstanceCustomData', data_index=3, const_default_value=0.15), 'Reflect')
    link(node('PerInstanceCustomData', data_index=4, const_default_value=0.0), 'Spandrel')
    link(node('PerInstanceCustomData3Vector', data_index=5, const_default_value=unreal.LinearColor(0.3, 0.3, 0.3, 1)), 'SpandrelRGB')
    w = node('PerInstanceCustomData', data_index=8, const_default_value=1.5); h = node('PerInstanceCustomData', data_index=9, const_default_value=1.8)
    size = node('AppendVector'); EDIT.connect_material_expressions(w, '', size, 'A'); EDIT.connect_material_expressions(h, '', size, 'B')
    link(size, 'Size')
    link(node('PerInstanceCustomData', data_index=10, const_default_value=0.7), 'Interior')
    link(node('PerInstanceCustomData', data_index=11, const_default_value=4.0), 'Depth')
    link(node('ScalarParameter', parameter_name='InteriorGain', default_value=0.32), 'Gain')
    # buildings v4: sun illuminance / direction from the sky atmosphere (light 0 = sun) and the skylight's zenith radiance
    link(node('SkyAtmosphereLightIlluminance', light_index=0), 'SunE')
    link(node('SkyAtmosphereLightDirection', light_index=0), 'SunDir')
    sky = node('SkyLightEnvMapSample')
    assert EDIT.connect_material_expressions(node('Constant3Vector', constant=unreal.LinearColor(0, 0, 1, 0)), '', sky, 'Direction')
    assert EDIT.connect_material_expressions(node('Constant', r=1.0), '', sky, 'Roughness')
    link(sky, 'SkyUp')
    # weather v1 night interior lights (tools/author_weather_v1.py authors MPC_WeatherV1; defaults 0 = off)
    mpc = unreal.load_asset('/Game/Materials/WeatherV1/MPC_WeatherV1')
    assert mpc, 'MPC_WeatherV1 missing: run tools/run_author_weather_v1.py first'
    link(node('WorldPosition'), 'WP')
    link(node('CollectionParameter', collection=mpc, parameter_name='InteriorNight'), 'NightOn')
    link(node('CollectionParameter', collection=mpc, parameter_name='InteriorLitFraction'), 'LitFrac')
    link(node('CollectionParameter', collection=mpc, parameter_name='InteriorOfficeFraction'), 'OfficeFrac')
    EDIT.connect_material_property(custom, '', unreal.MaterialProperty.MP_BASE_COLOR)
    EDIT.connect_material_property(custom, 'Rough', unreal.MaterialProperty.MP_ROUGHNESS)
    EDIT.connect_material_property(custom, 'Metal', unreal.MaterialProperty.MP_METALLIC)
    EDIT.connect_material_property(custom, 'Spec', unreal.MaterialProperty.MP_SPECULAR)
    EDIT.connect_material_property(custom, 'NormalOut', unreal.MaterialProperty.MP_NORMAL)
    EDIT.connect_material_property(custom, 'Emis', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    mat.set_editor_property('two_sided', False)
    EDIT.set_material_usage(mat, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)
    EDIT.set_material_usage(mat, unreal.MaterialUsage.MATUSAGE_NANITE)
    EDIT.layout_material_expressions(mat); EDIT.recompile_material(mat); assert ASSETS.save_loaded_asset(mat)


def solid():
    mat = make('M_SolidV1'); node = nodef(mat)
    custom = node('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, description='SolidV1', code=r'''
float stripe = Louvre * step(frac(Wz / 14.0), 0.42);          // horizontal louvre blades (14 cm pitch) on mechanical screens
float grime = 0.94 + 0.06 * frac(sin(dot(floor(Wxy / 90.0), float2(12.9898, 78.233))) * 43758.5453);
return RGB * grime * (1.0 - 0.45 * stripe);''')
    ins = []
    for nm in ('RGB', 'Louvre', 'Wz', 'Wxy'):
        it = unreal.CustomInput(); it.set_editor_property('input_name', nm); ins.append(it)
    custom.set_editor_property('inputs', ins)
    wp = node('WorldPosition')
    wz = node('ComponentMask', r=False, g=False, b=True, a=False); EDIT.connect_material_expressions(wp, '', wz, '')
    wxy = node('ComponentMask', r=True, g=True, b=False, a=False); EDIT.connect_material_expressions(wp, '', wxy, '')
    EDIT.connect_material_expressions(node('PerInstanceCustomData3Vector', data_index=0, const_default_value=unreal.LinearColor(0.4, 0.4, 0.4, 1)), '', custom, 'RGB')
    EDIT.connect_material_expressions(node('PerInstanceCustomData', data_index=5, const_default_value=0.0), '', custom, 'Louvre')
    EDIT.connect_material_expressions(wz, '', custom, 'Wz'); EDIT.connect_material_expressions(wxy, '', custom, 'Wxy')
    EDIT.connect_material_property(custom, '', unreal.MaterialProperty.MP_BASE_COLOR)
    EDIT.connect_material_property(node('PerInstanceCustomData', data_index=3, const_default_value=0.6), '', unreal.MaterialProperty.MP_ROUGHNESS)
    EDIT.connect_material_property(node('PerInstanceCustomData', data_index=4, const_default_value=0.0), '', unreal.MaterialProperty.MP_METALLIC)
    EDIT.set_material_usage(mat, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)
    EDIT.set_material_usage(mat, unreal.MaterialUsage.MATUSAGE_NANITE)
    EDIT.layout_material_expressions(mat); EDIT.recompile_material(mat); assert ASSETS.save_loaded_asset(mat)


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    ensure_office_fraction(); glazing(); solid()
    unreal.log('TRUTHTRACKS_BUILDING_TYPOLOGY_V1_AUTHORED')
except Exception:
    unreal.log_error('TRUTHTRACKS_BUILDING_TYPOLOGY_V1_FAILED ' + traceback.format_exc())
