"""MIT. UE entry: author the weather v1 surface layer (run inside UnrealEditor-Cmd -run=pythonscript; runner
tools/run_author_weather_v1.py, wrapped in tools/ue_lock.py).

New assets only (no shared master is changed): /Game/Materials/WeatherV1/
  M_WeatherWetV1     DBuffer decal, colour only:    wet darkening (base colour -> base x (1 - a)).
  M_WeatherGlossV1   DBuffer decal, roughness only: wet gloss (roughness -> lerp(r, 0.10, g)).
  M_WeatherPuddleV1  DBuffer decal, colour + world normal + roughness: standing water on flat ground / flat roofs,
                     deterministic rain-drop ripples (WeatherTime = dataset seconds, not the engine clock).
  M_WeatherSnowV1    DBuffer decal, colour + roughness: snow cover on up-facing surfaces (ground, roofs, crowns), slush
                     with tyre tracks on carriageways.
  M_WeatherFlakeV1   lit translucent sprite (falling snow, vehicle spray): white x vertex colour, soft disc in UV.
Native: Source/TruthTracks/TruthWeather.cpp spawns one decal per layer only when weather is requested, so renders with
weather off are byte-for-byte the old path. Surface orientation comes from the depth-reconstructed normal that UE provides
to DBuffer decals (SceneTexture WorldNormal); surface type comes from the per-scene mask (tools/weather_mask_v1.py):
Mask = (impervious, carriageway, wheel paths, puddle potential), Aux = (open water, canopy, roof, -).
"""
import unreal

ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/Materials/WeatherV1'
F1, F3, F4 = (unreal.CustomMaterialOutputType.CMOT_FLOAT1, unreal.CustomMaterialOutputType.CMOT_FLOAT3,
              unreal.CustomMaterialOutputType.CMOT_FLOAT4)

SHARED = r'''
// WeatherV1 shared (MIT). P: metres, x east, y = -north, z up.
#define WX_HASH(C) (float(((asuint(int((C).x)) * 1597334677u) ^ (asuint(int((C).y)) * 3812015801u)) * 2246822519u >> 8 & 0x00ffffffu) / 16777216.0)
#define WX_VN(Q, OUT) { float2 qi = floor(Q); float2 qf = frac(Q); qf = qf * qf * (3.0 - 2.0 * qf); \
    OUT = lerp(lerp(WX_HASH(qi), WX_HASH(qi + float2(1, 0)), qf.x), lerp(WX_HASH(qi + float2(0, 1)), WX_HASH(qi + float2(1, 1)), qf.x), qf.y); }
float3 P = WP / 100.0;
float3 Nw = normalize(Nrm.xyz + float3(0, 0, 1e-5));
float up = Nw.z;
float foot = max(length(ddx(P)), length(ddy(P)));
float nvar = length(fwidth(Nw));                  // normal variation between pixels: foliage / clutter vs flat surfaces
float2 uv = float2((P.x - Geo.x) * Geo.z, (Geo.y + P.y) * Geo.w);
float fade = MaskOn * saturate(min(min(uv.x, 1 - uv.x), min(uv.y, 1 - uv.y)) * 40.0);
float4 m = Mask.SampleLevel(View.MaterialTextureBilinearClampedSampler, saturate(uv), 0);
float4 x = Aux.SampleLevel(View.MaterialTextureBilinearClampedSampler, saturate(uv), 0);
float imperv = lerp(0.15, m.r, fade), road = m.g * fade, pot = lerp(0.25, m.a, fade);
float lane = lerp(1.0, m.b, fade);
float wheel = road * exp(-((lane - 0.5) / 0.13) * ((lane - 0.5) / 0.13));   // two wheel tracks per lane
float water = x.r * fade, canopy = x.g * fade, roof = x.b * fade;
float2 sp = P.xy + Seed * 0.618;
float nBig, nMid, nFine;
WX_VN(sp / 9.0, nBig)
WX_VN(sp / 2.3 + 41.0, nMid)
WX_VN(sp / 0.45 + 7.0, nFine)
float avg = saturate(foot / 0.6 - 0.3);           // footprint: fine noise averages out far away
nFine = lerp(nFine, 0.5, avg); nMid = lerp(nMid, 0.5, saturate(foot / 2.5 - 0.3));
'''

WET = SHARED + r'''
float side = lerp(0.45, 1.0, saturate(up * 1.5));
float a = Wet * lerp(0.36, 0.24, road) * side * (1 - water) * lerp(1.0, 0.7, canopy * (1 - Rain));
a = lerp(a, Wet * 0.30 * (1 - water), smoothstep(0.08, 0.4, nvar));   // weather v2: wet foliage darkens (absorbs, saturates)
return float4(0, 0, 0, saturate(a));
'''

GLOSS = SHARED + r'''
float g = Wet * lerp(0.22, 0.82, max(imperv, roof)) * lerp(0.5, 1.0, saturate(up * 1.5)) * (1 - water);
g *= 1 - 0.45 * wheel * (1 - Rain);               // tyre tracks dry first once the rain stops
g *= 0.9 + 0.2 * (nMid - 0.5);
float fol = smoothstep(0.08, 0.4, nvar);           // foliage / clutter by normal variation
g *= lerp(1.0, 0.22, fol);                         // weather v2: wet leaves/blades: darker + faint sheen, not a whitish film
return float4(lerp(0.10, 0.42, fol), 0, 0, saturate(g));
'''

PUDDLE = SHARED + r'''
float flat = smoothstep(0.975, 0.996, up);
float field = 0.5 * pot + 0.6 * (0.65 * nBig + 0.35 * nMid) + 0.12 * wheel;   // gutters, hollows, ruts
field *= lerp(0.5, 1.0, max(imperv, roof));
float thr = 1.0 - 0.8 * Puddle;
float p = saturate((field - thr) * 9.0) * flat * (1 - water) * Puddle;
p *= 1.0 - smoothstep(0.03, 0.12, nvar);            // only on continuous flat surfaces
float2 grad = 0;
float detail = saturate(1.0 - foot / 0.05) * Rain * step(0.001, p);
if (detail > 0) {
    const float cell = 0.32;
    float2 q = P.xy / cell; float2 c0 = floor(q);
    float period = 1.0 / (0.7 + 1.6 * Rain);
    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        float2 c = c0 + float2(i, j);
        float h1 = WX_HASH(c), h2 = WX_HASH(c + 31.0), h3 = WX_HASH(c + 77.0);
        float cyc = T / period + h3;
        float age = frac(cyc);
        float on = step(WX_HASH(c + 13.0 + floor(cyc) * 7.0), 0.35 + 0.6 * Rain);
        float2 ctr = (c + float2(h1, h2)) * cell;
        float2 d = P.xy - ctr; float r = max(length(d), 1e-4);
        float k = (r - age * 0.22) / 0.018;
        float dh = -2.0 * k * exp(-k * k) / 0.018;   // d/dr of a gaussian ring
        grad += d / r * dh * (1 - age) * (1 - age) * on;
    }
    grad *= 0.0045 * detail;
}
Col = float3(0.025, 0.025, 0.025);
Rough = 0.03;
float3 n = normalize(float3(-grad, 1.0));
return float4(n, saturate(p * 0.92));
'''

SNOW = SHARED + r'''
float slope = lerp(smoothstep(0.42, 0.78, up), smoothstep(-0.25, 0.45, up), smoothstep(0.1, 0.4, nvar));   // foliage holds snow on its upper side
float patch = 0.55 * nMid + 0.3 * nBig + 0.15 * nFine;
float cov = saturate(Snow * 1.6 - patch * 0.9 * (1 - Snow) - 0.15 * (1 - Snow));
float side = imperv * (1 - road) * (1 - roof);     // sidewalks / plazas are partly cleared
cov *= slope * lerp(1.0, 0.55, side) * (1 - road) * (1 - water) * lerp(1.0, 0.65, canopy);
float sl = Slush * road * smoothstep(0.42, 0.78, up) * (1 - water) * (0.85 + 0.3 * nFine);
float tr = wheel * saturate(Slush * 1.6) * (0.75 + 0.25 * nMid);      // tyre tracks: wet dark asphalt through the slush
float share = sl / max(sl + cov, 1e-3);
float3 slushC = lerp(float3(0.36, 0.345, 0.32), float3(0.55, 0.55, 0.56), 0.5 * nMid * (1 - Slush));
slushC = lerp(slushC, float3(0.04, 0.04, 0.042), tr * 0.9);
Col = lerp(float3(0.80, 0.82, 0.86) * (0.94 + 0.12 * nFine), slushC, share);
Rough = lerp(0.62, lerp(0.3, 0.1, tr), share);
return float4(Col, saturate(max(cov, sl)));
'''


def make(name):
    path = f'{BASE}/{name}'
    if ASSETS.does_asset_exist(path):
        mat = ASSETS.load_asset(path)
        remaining = EDIT.get_num_material_expressions(mat)
        while remaining:
            EDIT.delete_all_material_expressions(mat)
            count = EDIT.get_num_material_expressions(mat); assert count < remaining; remaining = count
        return mat
    return TOOLS.create_asset(name, BASE, unreal.Material, unreal.MaterialFactoryNew())


def nodef(mat):
    def node(kind, **kw):
        n = EDIT.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in kw.items():
            n.set_editor_property(k, v)
        return n
    return node


def connect(a, b, pin, out=''):
    assert EDIT.connect_material_expressions(a, out, b, pin), (a.get_name(), b.get_name(), pin, out)


def decal(name, code, outputs, extra=()):
    """outputs: list of (material property, custom output name, mask channels or '')."""
    mat = make(name); node = nodef(mat)
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_TRANSLUCENT)
    mat.set_editor_property('material_domain', unreal.MaterialDomain.MD_DEFERRED_DECAL)
    mat.set_editor_property('tangent_space_normal', False)
    black = unreal.load_object(None, '/Engine/EngineResources/Black.Black')
    world = node('WorldPosition')
    nrm = node('SceneTexture', scene_texture_id=unreal.SceneTextureId.PPI_WORLD_NORMAL)
    scal = {}
    for pname, dv in (('Wet', 0.), ('Puddle', 0.), ('Rain', 0.), ('Snow', 0.), ('Slush', 0.), ('WeatherTime', 0.), ('MaskOn', 0.), ('Seed', 0.)):
        scal[pname] = node('ScalarParameter', parameter_name=pname, default_value=dv)
    geo_param = node('VectorParameter', parameter_name='MaskGeo', default_value=unreal.LinearColor(0, 0, 0, 0))
    geo = node('AppendVector'); connect(geo_param, geo, 'A', ''); connect(geo_param, geo, 'B', 'A')   # rgb + a -> float4
    mask = node('TextureObjectParameter', parameter_name='MaskTex', texture=black)
    aux = node('TextureObjectParameter', parameter_name='AuxTex', texture=black)
    for t in (mask, aux):
        t.set_editor_property('sampler_type', unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
    c = node('Custom', output_type=F4, code=code, description='WeatherV1 ' + name)
    sources = [('WP', world, ''), ('Nrm', nrm, 'Color'), ('Mask', mask, ''), ('Aux', aux, ''), ('Geo', geo, ''), ('MaskOn', scal['MaskOn'], ''),
               ('Wet', scal['Wet'], ''), ('Puddle', scal['Puddle'], ''), ('Rain', scal['Rain'], ''), ('Snow', scal['Snow'], ''),
               ('Slush', scal['Slush'], ''), ('T', scal['WeatherTime'], ''), ('Seed', scal['Seed'], '')]
    ins = []
    for nm, _, _ in sources:
        it = unreal.CustomInput(); it.set_editor_property('input_name', nm); ins.append(it)
    c.set_editor_property('inputs', ins)
    outs = []
    for nm, t in extra:
        o = unreal.CustomOutput(); o.set_editor_property('output_name', nm); o.set_editor_property('output_type', t); outs.append(o)
    c.set_editor_property('additional_outputs', outs)
    for nm, src, out in sources:
        connect(src, c, nm, out)
    for prop, out, channels in outputs:
        src, pin = c, out
        if channels:
            mask_node = node('ComponentMask', r='r' in channels, g='g' in channels, b='b' in channels, a='a' in channels)
            connect(c, mask_node, '', out); src, pin = mask_node, ''
        assert EDIT.connect_material_property(src, pin, prop), (name, prop)
    EDIT.layout_material_expressions(mat)
    EDIT.recompile_material(mat)
    stats = EDIT.get_statistics(mat)
    unreal.log(f'TRUTHTRACKS_WEATHER_V1_STATS {name} pixel_instructions={stats.num_pixel_shader_instructions} samplers={stats.num_samplers}')
    assert ASSETS.save_loaded_asset(mat), name
    return mat


def flake():
    mat = make('M_WeatherFlakeV1'); node = nodef(mat)
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_TRANSLUCENT)
    mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_DEFAULT_LIT)
    mat.set_editor_property('two_sided', True)
    mat.set_editor_property('translucency_lighting_mode', unreal.TranslucencyLightingMode.TLM_VOLUMETRIC_NON_DIRECTIONAL)
    vc = node('VertexColor'); uv = node('TextureCoordinate')
    c = node('Custom', output_type=F1, description='WeatherV1 flake disc',
             code='float2 d = UV * 2.0 - 1.0; float r = length(float2(d.x, d.y * Stretch)); return saturate(1.0 - smoothstep(0.25, 1.0, r)) * A;')
    stretch = node('ScalarParameter', parameter_name='Stretch', default_value=1.)
    ins = []
    for nm in ('UV', 'A', 'Stretch'):
        it = unreal.CustomInput(); it.set_editor_property('input_name', nm); ins.append(it)
    c.set_editor_property('inputs', ins)
    connect(uv, c, 'UV'); connect(vc, c, 'A', 'A'); connect(stretch, c, 'Stretch')
    gain = node('ScalarParameter', parameter_name='Albedo', default_value=.85)
    col = node('Multiply'); connect(vc, col, 'A', ''); connect(gain, col, 'B')
    assert EDIT.connect_material_property(col, '', unreal.MaterialProperty.MP_BASE_COLOR)
    glow = node('ScalarParameter', parameter_name='Glow', default_value=0.)   # optional self-radiance (cd/m2 per unit colour)
    em = node('Multiply'); connect(col, em, 'A'); connect(glow, em, 'B')
    assert EDIT.connect_material_property(em, '', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    assert EDIT.connect_material_property(c, '', unreal.MaterialProperty.MP_OPACITY)
    assert EDIT.connect_material_property(node('Constant', r=1.), '', unreal.MaterialProperty.MP_ROUGHNESS)
    EDIT.layout_material_expressions(mat); EDIT.recompile_material(mat)
    assert ASSETS.save_loaded_asset(mat)
    return mat


def ensure_mpc():
    """MPC_WeatherV1: InteriorNight (0..1 twilight ramp x scenario), InteriorLitFraction (share of lit interior zones).
    Defaults 0: materials reading it (M_GlazingV1 night lights) are unchanged unless a weather/time scenario sets them."""
    path = BASE + '/MPC_WeatherV1'
    names = ['InteriorNight', 'InteriorLitFraction', 'InteriorOfficeFraction']   # night v1 appended the office share
    if ASSETS.does_asset_exist(path):
        mpc = ASSETS.load_asset(path)
        have = [str(v.get_editor_property('parameter_name')) for v in mpc.get_editor_property('scalar_parameters')]
        if have == names:
            return mpc   # keep parameter GUIDs stable
        if have == names[:len(have)]:   # append the missing ones, existing GUIDs unchanged
            params = list(mpc.get_editor_property('scalar_parameters'))
            for nm in names[len(have):]:
                v = unreal.CollectionScalarParameter(); v.set_editor_property('parameter_name', nm); v.set_editor_property('default_value', 0.); params.append(v)
            mpc.set_editor_property('scalar_parameters', params); assert ASSETS.save_loaded_asset(mpc); return mpc
    else:
        mpc = TOOLS.create_asset('MPC_WeatherV1', BASE, unreal.MaterialParameterCollection, unreal.MaterialParameterCollectionFactoryNew())
    params = []
    for nm in names:
        v = unreal.CollectionScalarParameter(); v.set_editor_property('parameter_name', nm); v.set_editor_property('default_value', 0.); params.append(v)
    mpc.set_editor_property('scalar_parameters', params)
    assert ASSETS.save_loaded_asset(mpc)
    return mpc


MP = unreal.MaterialProperty
ensure_mpc()
decal('M_WeatherWetV1', WET, [(MP.MP_BASE_COLOR, '', 'rgb'), (MP.MP_OPACITY, '', 'a')])
decal('M_WeatherGlossV1', GLOSS, [(MP.MP_ROUGHNESS, '', 'r'), (MP.MP_OPACITY, '', 'a')])
decal('M_WeatherPuddleV1', PUDDLE, [(MP.MP_NORMAL, '', 'rgb'), (MP.MP_OPACITY, '', 'a'), (MP.MP_BASE_COLOR, 'Col', ''), (MP.MP_ROUGHNESS, 'Rough', '')],
      extra=(('Col', F3), ('Rough', F1)))
decal('M_WeatherSnowV1', SNOW, [(MP.MP_BASE_COLOR, '', 'rgb'), (MP.MP_OPACITY, '', 'a'), (MP.MP_ROUGHNESS, 'Rough', '')],
      extra=(('Col', F3), ('Rough', F1)))
flake()
unreal.log('TRUTHTRACKS_WEATHER_V1_AUTHORED')
