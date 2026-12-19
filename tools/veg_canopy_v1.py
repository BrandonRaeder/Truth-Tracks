"""MIT. Distance-consistent vegetation canopy, shared by the grass clump scatter (prepare_crop_scatter_v1.py) and the
GroundClassV3 shader (ground_class_material.py). One definition, two implementations (numpy + generated HLSL):

* Clump lattice: a rotated, hash-jittered square lattice in UE world metres (x = east, y = -north). Every cell has a
  deterministic presence test (vegetated class weight ^ PRESENCE_EXP x outer feather), fade tier, brightness and scale.
  The scatter instantiates exactly these clumps; the shader knows where they are.
* Distance LOD: each clump belongs to one of TIERS fade tiers with Nanite per-instance end-cull distance
  d0 * (FADE_START + (1 - FADE_START) * (tier + 1) / TIERS); the density thins out stochastically (no hard line).
  Wherever a clump's geometry is culled, the ground shader paints that same clump as a ground-level impostor
  (disc of the clump's colour/brightness), so the clump-scale mottling is continuous across the hand-off.
* Patch field: multi-octave value noise (luminance and dryness hue) at 2-20 m scales, the sub-pixel structure that
  10 m imagery cannot show. Octaves coarser than ~the imagery GSD are switched off (the photo already has them), so the
  local mean of the imagery is preserved. Applied identically to clump instance colours and to the ground.
"""
import math

LATTICE_ANGLE = 0.61            # rad; lattice never lines up with world axes or typical view directions
JITTER = 0.9                    # +-0.45 cell
SEEDS = dict(jx=5101, jy=5209, presence=5303, tier=5407, bright=5501, scale=5603)
TIERS = 4
FADE_START = 0.5                # first tier ends at d0 * (0.5 + 0.125)
PRESENCE_EXP = 1.3
BRIGHT_VAR = 0.34               # per-clump brightness factor 1 +- 0.17
SCALE_RANGE = (0.8, 1.2)
GRASS_RADIUS_M = 320.           # masked v1 scatter radius (opaque v2 grass: core-wide, prepare_crop_scatter_v1.v2_radius) ...
GRASS_FEATHER_M = 40.           # ... thinning to zero over the outer 40 m
# Patch field: (scale m, weight, seed). Luminance and a dryness hue axis (green <-> straw).
PATCH_LUM = [(1.9, .30, 611), (4.3, .30, 617), (9.1, .25, 619), (19.0, .15, 631)]
PATCH_DRY = [(5.3, .55, 641), (13.7, .45, 643)]
PATCH_LUM_AMP = 0.42
PATCH_DRY_AMP = 0.30
DRY_AXIS = (0.30, 0.04, -0.40)  # relative RGB shift per unit dryness (roughly luminance-neutral)
FOREST_PATCH = 0.6              # forest floor gets 60 % of the grass patch amplitude
BARE_LUM_AMP = 0.30              # bare-ground patch field (only octaves finer than the imagery GSD, mean-preserving)
BARE_HUE_AMP = 0.25
BARE_AXIS = (0.10, 0.03, -0.12)  # ochre <-> grey mineral hue axis
# Per grass type: lattice spacing (m), impostor disc radius (m, ~ clump footprint radius), geometry fade distance d0 (m).
GRASS_LOD = {
    'temperate_lawn': dict(spacing=.45, radius=.36, d0=70.),  # catalog: 5 clumps/m2 close the turf
    'temperate_meadow': dict(spacing=.5, radius=.36, d0=110.),
    'tallgrass_prairie': dict(spacing=.55, radius=.48, d0=160.),
    'wetland_sedge': dict(spacing=.55, radius=.36, d0=150.),
    'savanna_tussock': dict(spacing=.8, radius=.36, d0=140.),
    'arid_sparse': dict(spacing=.8, radius=.16, d0=90.),
    'alpine_tussock': dict(spacing=.5, radius=.2, d0=80.),
    'tundra_sedge': dict(spacing=1.1, radius=.24, d0=80.),
}
# Mean linear albedo of each type's leaf texture (alpha-masked texels of T_grass_<type>_Leaf_BaseColor).
BLADE_MEAN = {'tallgrass_prairie': (.160, .158, .061), 'temperate_meadow': (.116, .165, .028), 'temperate_lawn': (.039, .115, .007),
              'wetland_sedge': (.083, .126, .020), 'savanna_tussock': (.372, .276, .099), 'arid_sparse': (.381, .314, .155),
              'alpine_tussock': (.183, .172, .051), 'tundra_sedge': (.156, .108, .030)}
CLUMP_GAIN = 1.0                # clump aggregate vs imagery colour (calibrated by tools/ff_consistency.py)


def gc_hash(ix, iy, seed):
    """numpy twin of GC_HASH in ground_class_material.py (integer lattice hash -> [0, 1))."""
    import numpy as np
    ux = (np.asarray(ix, dtype=np.int64) & 0xffffffff).astype(np.uint32)
    uy = (np.asarray(iy, dtype=np.int64) & 0xffffffff).astype(np.uint32)
    with np.errstate(over='ignore'):
        h = (ux * np.uint32(1597334677)) ^ (uy * np.uint32(3812015801)) ^ np.uint32(seed)
        h = h * np.uint32(2246822519)
    return ((h >> np.uint32(8)) & np.uint32(0xffffff)).astype(np.float64) / 16777216.0


def value_noise(x, y, scale, seed):
    import numpy as np
    qx, qy = np.asarray(x) / scale, np.asarray(y) / scale
    ix, iy = np.floor(qx), np.floor(qy); fx, fy = qx - ix, qy - iy
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
    ix = ix.astype(np.int64); iy = iy.astype(np.int64)
    a = gc_hash(ix, iy, seed); b = gc_hash(ix + 1, iy, seed); c = gc_hash(ix, iy + 1, seed); d = gc_hash(ix + 1, iy + 1, seed)
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy


def octave_gate(scale, img_gsd):
    t = min(max((scale - .7 * img_gsd) / (1.3 * img_gsd), 0.), 1.)
    return 1. - t * t * (3 - 2 * t)


def patch_rgb(x, y, img_gsd):
    """Multiplicative RGB patch modulation (mean ~1) at UE-world metres x, y. Returns (..., 3)."""
    import numpy as np
    lum = 0.; dry = 0.
    for scale, w, seed in PATCH_LUM:
        lum = lum + octave_gate(scale, img_gsd) * w * (2 * value_noise(x, y, scale, seed) - 1)
    for scale, w, seed in PATCH_DRY:
        dry = dry + octave_gate(scale, img_gsd) * w * (2 * value_noise(x, y, scale, seed) - 1)
    lum = 1 + PATCH_LUM_AMP * np.asarray(lum); dry = PATCH_DRY_AMP * np.asarray(dry)
    return lum[..., None] * (1 + dry[..., None] * np.asarray(DRY_AXIS))


def lattice(radius_m, spacing):
    """All lattice cells whose jittered centre lies within radius_m. Returns dict of arrays (UE-world metres)."""
    import numpy as np
    n = int(math.ceil(radius_m / spacing)) + 2
    i, j = np.meshgrid(np.arange(-n, n, dtype=np.int64), np.arange(-n, n, dtype=np.int64)); i = i.ravel(); j = j.ravel()
    lx = i + .5 + JITTER * (gc_hash(i, j, SEEDS['jx']) - .5); ly = j + .5 + JITTER * (gc_hash(i, j, SEEDS['jy']) - .5)
    lx *= spacing; ly *= spacing
    keep = np.hypot(lx, ly) < radius_m
    i, j, lx, ly = i[keep], j[keep], lx[keep], ly[keep]
    c, s = math.cos(LATTICE_ANGLE), math.sin(LATTICE_ANGLE)
    x = c * lx - s * ly; y = s * lx + c * ly  # lattice frame -> world (shader applies the inverse rotation)
    u = gc_hash(i, j, SEEDS['tier'])
    return dict(i=i, j=j, x=x, y=y, presence=gc_hash(i, j, SEEDS['presence']), tier=np.minimum((u * TIERS).astype(int), TIERS - 1), fade_u=u,
                bright=1 + BRIGHT_VAR * (gc_hash(i, j, SEEDS['bright']) - .5),
                scale=SCALE_RANGE[0] + (SCALE_RANGE[1] - SCALE_RANGE[0]) * gc_hash(i, j, SEEDS['scale']))


def tier_end_m(d0, tier):
    return d0 * (FADE_START + (1 - FADE_START) * (tier + 1) / TIERS)


def fade_m(d0, u):
    """Per-clump fade distance (continuous): the grass material hides the clump beyond it, the ground shader draws its impostor."""
    return d0 * (FADE_START + (1 - FADE_START) * u)


def feather(r):
    import numpy as np
    return np.clip((GRASS_RADIUS_M - np.asarray(r)) / GRASS_FEATHER_M, 0, 1)


def footprint_gate(x, y, half_extent=None, radius=GRASS_RADIUS_M, feather_m=GRASS_FEATHER_M):
    """Presence factor of the scatter footprint at UE-world metres x, y (twin of the shader's VegB gate): rectangle
    |x| <= hx, |y| <= hy when half_extent = (hx, hy), else circle of radius, feathered inwards over feather_m."""
    import numpy as np
    if half_extent is not None:
        inside = np.minimum(half_extent[0] - np.abs(x), half_extent[1] - np.abs(y))
    else:
        inside = radius - np.hypot(x, y)
    return np.clip(inside / feather_m, 0, 1)


def hlsl():
    """Shader block. Needs P, footprint, weights[16], total, noLand, Dist (cm), ImgTex, ImgSizeCm, VegA, VegB, color.
    VegA = (spacing m, disc radius m, d0 m, enable), VegB = (scatter radius m | east-west half-extent m, feather m,
    north-south half-extent m, 1 = rectangle footprint) from MPC_VegCanopy."""
    lum = '\n'.join(f'    vLum += GC_VGATE({s:.4f}) * {w:.4f} * (2.0 * GC_VNOISE(P, {s:.4f}, {seed}u) - 1.0);' for s, w, seed in PATCH_LUM)
    dry = '\n'.join(f'    vDry += GC_VGATE({s:.4f}) * {w:.4f} * (2.0 * GC_VNOISE(P, {s:.4f}, {seed}u) - 1.0);' for s, w, seed in PATCH_DRY)
    c, s = math.cos(LATTICE_ANGLE), math.sin(LATTICE_ANGLE)
    return f'''
// ---- Vegetation canopy V1 (tools/veg_canopy_v1.py; the clump scatter uses the same lattice, tiers and patch field)
#define GC_VNOISE(PP, SC, SEED) GC_VNoise((PP) / (SC), SEED)
#define GC_VGATE(SC) (1.0 - smoothstep(0.7 * vGsd, 2.0 * vGsd, SC))
{{
    uint vIw, vIh; ImgTex.GetDimensions(vIw, vIh);
    float vGsd = max(ImgSizeCm.x / 100.0 / max(vIw, 1u), 0.05);
    float vegW = saturate((weights[0] + weights[1] + weights[14]) / max(total, 1e-4)) * (1.0 - noLand);
    float forestW = saturate(weights[2] / max(total, 1e-4)) * (1.0 - noLand);
    float vLum = 0, vDry = 0;
{lum}
{dry}
    float3 patchMod = (1.0 + {PATCH_LUM_AMP:.4f} * vLum) * (1.0 + {PATCH_DRY_AMP:.4f} * vDry * float3({DRY_AXIS[0]:.3f}, {DRY_AXIS[1]:.3f}, {DRY_AXIS[2]:.3f}));
    // Bare ground (soil, sand, rock, gravel, mud, bare crop) gets the same mean-preserving sub-GSD patch field with a
    // mineral hue axis (ochre <-> grey), so coarse-imagery deserts, tundra and fields keep texture from the air.
    float bareW = saturate((weights[3] + weights[4] + weights[5] + weights[7] + weights[11] + weights[13]) / max(total, 1e-4)) * (1.0 - noLand);
    float3 bareMod = (1.0 + {BARE_LUM_AMP:.4f} * vLum) * (1.0 + {BARE_HUE_AMP:.4f} * vDry * float3({BARE_AXIS[0]:.3f}, {BARE_AXIS[1]:.3f}, {BARE_AXIS[2]:.3f}));
    float3 vegMod = lerp(1.0, patchMod, saturate(vegW + {FOREST_PATCH:.3f} * forestW)) * lerp(1.0, bareMod, bareW);
    // Ground-level impostors of the clumps whose geometry is culled at this distance (same lattice as the scatter).
    BRANCH if (VegA.w > 0.5 && vegW > 0.02) {{
        float sp = VegA.x, rad = VegA.y, d0 = VegA.z, distM = Dist / 100.0;
        float2 L = float2({c:.8f} * P.x + {s:.8f} * P.y, -{s:.8f} * P.x + {c:.8f} * P.y) / sp;
        float2 c0 = floor(L);
        float presenceW = pow(vegW, {PRESENCE_EXP:.3f});
        float cov = 0, bSum = 0, aSum = 0;
        [unroll] for (int vi = -1; vi <= 1; ++vi) [unroll] for (int vj = -1; vj <= 1; ++vj) {{
            float2 cc = c0 + float2(vi, vj);
            float2 ctr = cc + 0.5 + {JITTER:.3f} * (float2(GC_HASH(cc, {SEEDS['jx']}u), GC_HASH(cc, {SEEDS['jy']}u)) - 0.5);
            // scatter footprint: VegB.w > 0.5 = core rectangle (half-extents VegB.x east-west, VegB.z north-south), else circle VegB.x
            float2 wC = float2({c:.8f} * ctr.x - {s:.8f} * ctr.y, {s:.8f} * ctr.x + {c:.8f} * ctr.y) * sp;
            float inside = VegB.w > 0.5 ? min(VegB.x - abs(wC.x), VegB.z - abs(wC.y)) : VegB.x - length(ctr) * sp;
            float present = step(GC_HASH(cc, {SEEDS['presence']}u), presenceW * saturate(inside / max(VegB.y, 1.0)));
            float culled = step(d0 * ({FADE_START:.4f} + {1 - FADE_START:.4f} * GC_HASH(cc, {SEEDS['tier']}u)), distM);
            float r = rad * ({SCALE_RANGE[0]:.3f} + {SCALE_RANGE[1] - SCALE_RANGE[0]:.3f} * GC_HASH(cc, {SEEDS['scale']}u));
            float d = length(L - ctr) * sp;
            float a = present * culled * smoothstep(r + footprint, 0.2 * r - footprint, d);
            cov = 1.0 - (1.0 - cov) * (1.0 - a);
            bSum += a * (1.0 + {BRIGHT_VAR:.3f} * (GC_HASH(cc, {SEEDS['bright']}u) - 0.5)); aSum += a;
        }}
        // tone: clump tops slightly lighter, the gaps between them (shadowed blades/soil) darker; mean ~1 over the field
        float culledFrac = saturate((distM / max(d0, 1.0) - {FADE_START:.4f}) / {1 - FADE_START:.4f});
        float act = presenceW * culledFrac;
        float clumpTone = 1.0 + 0.6 * (1.03 * bSum / max(aSum, 1e-4) - 1.0);
        float impMod = lerp(lerp(1.0, 0.93, act), clumpTone, cov);
        float aa = smoothstep(0.35 * sp, 1.1 * sp, footprint); // sub-pixel lattice: converge on the field mean
        impMod = lerp(impMod, lerp(1.0, 0.99, act), aa);
        vegMod *= lerp(1.0, impMod, vegW);
    }}
    color = saturate(color * vegMod);
}}
#undef GC_VGATE
#undef GC_VNOISE
'''


HLSL_NOISE_FN = 'GC_VNoise'  # implemented inline in the shader prologue (see ground_class_material.py)


def hlsl_prologue():
    """Value-noise helper as a macro chain (Custom nodes cannot declare functions without a struct)."""
    return r'''
#define GC_VNoise(Q, SEED) (lerp(lerp(GC_HASH(floor(Q), SEED), GC_HASH(floor(Q) + float2(1, 0), SEED), GC_SS(frac(Q).x)), lerp(GC_HASH(floor(Q) + float2(0, 1), SEED), GC_HASH(floor(Q) + float2(1, 1), SEED), GC_SS(frac(Q).x)), GC_SS(frac(Q).y)))
#define GC_SS(T) ((T) * (T) * (3.0 - 2.0 * (T)))
'''


MPC_PATH = '/Game/Materials/GroundClassV3/MPC_VegCanopy'


def ensure_mpc():
    """UE only: the parameter collection the scatter (TruthCropScatter.cpp) fills per scene. Zero = no clumps."""
    import unreal
    assets = unreal.EditorAssetLibrary
    if assets.does_asset_exist(MPC_PATH):
        mpc = assets.load_asset(MPC_PATH)
    else:
        folder, name = MPC_PATH.rsplit('/', 1)
        mpc = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, folder, unreal.MaterialParameterCollection, unreal.MaterialParameterCollectionFactoryNew())
    have = [str(v.get_editor_property('parameter_name')) for v in mpc.get_editor_property('vector_parameters')]
    if have == ['VegA', 'VegB']:
        return mpc  # keep parameter GUIDs stable: materials reference them by id
    params = []
    for pname in ('VegA', 'VegB'):
        v = unreal.CollectionVectorParameter(); v.set_editor_property('parameter_name', pname); v.set_editor_property('default_value', unreal.LinearColor(0, 0, 0, 0)); params.append(v)
    mpc.set_editor_property('vector_parameters', params)
    assert assets.save_loaded_asset(mpc)
    return mpc


def author_grass_master():
    """UE only: rebuild M_VegGrass (parameter names unchanged, so its instances keep their values).
    Base colour = BaseColorMap x Tint x PerInstanceCustomData[0..2] (imagery-matched colour, default 1).
    Opacity = BaseColorMap.A, and 0 beyond the clump's own fade distance PerInstanceCustomData[3] (metres; default 1e6):
    an exact per-instance hand-off to the ground-shader impostor (Nanite's instance draw-distance test is chunk-level)."""
    import unreal
    assets = unreal.EditorAssetLibrary; edit = unreal.MaterialEditingLibrary
    mat = assets.load_asset('/Game/Vegetation/BiomeV1/M_VegGrass')
    edit.delete_all_material_expressions(mat)
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_MASKED); mat.set_editor_property('two_sided', True)
    mat.set_editor_property('opacity_mask_clip_value', .4); mat.set_editor_property('tangent_space_normal', False)

    def n(kind, **kw):
        x = edit.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
        for k, v in kw.items():
            x.set_editor_property(k, v)
        return x
    color = n('TextureSampleParameter2D', parameter_name='BaseColorMap', texture=unreal.load_object(None, '/Engine/EngineResources/DefaultTexture.DefaultTexture'))
    tint = n('VectorParameter', parameter_name='Tint', default_value=unreal.LinearColor(1, 1, 1, 1))
    inst = n('PerInstanceCustomData3Vector', data_index=0, const_default_value=unreal.LinearColor(1, 1, 1, 1))
    m1 = n('Multiply'); edit.connect_material_expressions(color, 'RGB', m1, 'A'); edit.connect_material_expressions(tint, '', m1, 'B')
    m2 = n('Multiply', desc='VegCanopyV2 per-instance colour'); edit.connect_material_expressions(m1, '', m2, 'A'); edit.connect_material_expressions(inst, '', m2, 'B')
    edit.connect_material_property(m2, '', unreal.MaterialProperty.MP_BASE_COLOR)
    fade = n('PerInstanceCustomData', data_index=3, const_default_value=1e6)
    dist = n('Distance'); edit.connect_material_expressions(n('CameraPositionWS'), '', dist, 'A'); edit.connect_material_expressions(n('ObjectPositionWS'), '', dist, 'B')
    keep = n('Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT1, code='return Mask * step(Dist * 0.01, FadeM);', description='VegCanopyFade')
    ins = []
    for name in ('Mask', 'Dist', 'FadeM'):
        ci = unreal.CustomInput(); ci.set_editor_property('input_name', name); ins.append(ci)
    keep.set_editor_property('inputs', ins)
    edit.connect_material_expressions(color, 'A', keep, 'Mask'); edit.connect_material_expressions(dist, '', keep, 'Dist'); edit.connect_material_expressions(fade, '', keep, 'FadeM')
    edit.connect_material_property(keep, '', unreal.MaterialProperty.MP_OPACITY_MASK)
    edit.connect_material_property(n('Constant3Vector', constant=unreal.LinearColor(0, 0, 1, 1)), '', unreal.MaterialProperty.MP_NORMAL)  # blades shade like the ground
    edit.connect_material_property(n('ScalarParameter', parameter_name='Roughness', default_value=.75), '', unreal.MaterialProperty.MP_ROUGHNESS)
    n('VectorParameter', parameter_name='NormalMap_unused')
    for prop in ('used_with_nanite', 'used_with_instanced_static_meshes'):
        mat.set_editor_property(prop, True)
    edit.layout_material_expressions(mat); edit.recompile_material(mat); assert assets.save_loaded_asset(mat)
    unreal.log('TRUTHTRACKS_VEG_GRASS_MASTER authored v2')
    return mat
