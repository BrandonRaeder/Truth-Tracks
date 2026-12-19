"""MIT. UE (commandlet) seasons v1 shading: MPC_SeasonsV1 + phenology on the tree / shrub foliage materials (in place, idempotent).

* /Game/Materials/SeasonsV1/MPC_SeasonsV1 (vectors; defaults = no seasonal change, so renders without -TTSeasons are unchanged):
    SnTree   = days from the render date to budburst / full leaf / colour onset / leaf-fall end (deciduous trees)
    SnTree2  = (deciduous share broadleaf, deciduous share needleleaf, per-tree timing jitter days, regional red multiplier)
    SnTree3  = (evergreen winter tint 0..1, snow on vegetation 0..1, flush strength, brown bias)
    SnGrass / SnDormant / SnGreen / SnCropA / SnCropB / SnCropL / SnCanopy: GroundClassV3 vegetation classes (ground_class_material.py)
  TruthSeasons.cpp sets them from the -TTSeasons tables (tools/seasons_v1.py) at the render date.
* foliage materials (CanopyV1 copies, the Poly Haven tree / shrub palette and its UrbanSwayV1 clones): a "SeasonsV1 leaf" Custom node
  multiplies the base colour (and the two-sided-foliage subsurface colour) and masks leaves:
    - per tree (PerInstanceRandom): deciduous or not (share by leaf kind), event timing jitter, autumn colour (yellow / orange /
      red / brown weights per species proxy x regional red multiplier);
    - per ~35 cm leaf clump (LocalPosition cell hash): colour progress and abscission spread, so a crown thins and turns
      clump by clump instead of fading as a whole; bare crowns keep their branch geometry (bark slots);
    - spring flush (light yellow-green), autumn colours keeping the crown's imagery-calibrated brightness, late browning;
    - evergreen winter tint (bronzing needles), snow on upward-facing foliage.
  SeasonKind (0 never deciduous: palms, 1 broadleaf, 2 needleleaf, 3 evergreen-leaning broadleaf: olive, mangrove,
  tropical shrubs, 4 fern: die-back browning / collapse by SnFern, evergreen share) and SeasonAutumn (yellow, orange, red weights; brown = 1 - their sum) are parameters set per material / instance here.
* bark / branch materials: snow on upward-facing surfaces only.
Run inside ue_lock: UnrealEditor-Cmd TruthTracks.uproject -run=pythonscript -script=tools/author_seasons_v1.py
Writes reports/seasons_v1_materials.json.
"""
import json
import sys
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
sys.path.insert(0, str(ROOT / 'tools'))
from seasons_mpc_v1 import MPC_PATH, ensure_mpc  # noqa: E402

A = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
FOLDERS = ['/Game/Vegetation/CanopyV1/Materials', '/Game/Vegetation/Materials', '/Game/Vegetation/UrbanSwayV1/Materials',
           '/Game/Vegetation/OpaqueV3']      # opaque cut shrubs / ferns / palms (M_VegFoliageV3 + its MI_v3_* instances)
MI_FOLDERS = FOLDERS + ['/Game/Vegetation/OpaqueV3/Materials']
# Only tree / shrub / fern / forb materials of the palette folder (wetland and deadwood are left alone).
# The opaque cut-leaf master (OpaqueV3) takes the colour terms only; its leaves cannot be clipped clump by clump, so
# TruthUnderstoryV2.cpp thins deciduous shrubs natively in the leafless season.
PALETTE = ('fir_tree_01', 'fir_sapling_medium', 'tree_small_02', 'jacaranda_tree', 'shrub_02', 'shrub_04', 'fern_02',
           'understory_celandine_01', 'understory_nettle_plant')   # v1.1: herbaceous forbs die back like ferns (SnFern)
TAG_LEAF = 'SeasonsV1 leaf'
TAG_BARK = 'SeasonsV1 bark'

LEAF_CODE = r'''
// Seasons v1 tree foliage (tools/author_seasons_v1.py; MPC_SeasonsV1 set by TruthSeasons.cpp; defaults = unchanged)
#define SN_H(x) (float((((x) * 2654435761u) >> 8) & 0xffffffu) / 16777216.0)
float3 Lw = float3(0.2126, 0.7152, 0.0722);
float share = K > 3.5 ? 0.0 : (K > 2.5 ? T2.x * 0.15 : (K > 1.5 ? T2.y : (K > 0.5 ? T2.x : 0.0)));
uint hs = uint(PR * 16777215.0) * 747796405u + 2891336453u;
float h1 = SN_H(hs ^ 0x68bc21ebu), h2 = SN_H(hs ^ 0x02e5be93u), h3 = SN_H(hs ^ 0x967a889bu), h4 = SN_H(hs ^ 0x1b56c4e9u);
int3 ci = int3(floor(LP / 35.0));
uint hc0 = (asuint(ci.x) * 73856093u) ^ (asuint(ci.y) * 19349663u) ^ (asuint(ci.z) * 83492791u) ^ (hs * 2246822519u);
float hc = SN_H(hc0 ^ 0x5bd1e995u), hk = SN_H(hc0 * 1664525u + 1013904223u);
float dec = (share > 0.0 && h1 < share) ? 1.0 : 0.0;
float4 E = T1 + (h2 + h3 - 1.0) * 1.7 * T2.z;            // this tree's event days (relative to the render date)
float tc = (hc - 0.5) * 10.0;                             // this clump: turns / drops up to 5 days earlier or later
float grow = smoothstep(E.x, E.y, 0.0);
float present = grow * (1.0 - smoothstep(lerp(E.z, E.w, 0.4), E.w, tc));
float autumn = smoothstep(E.z, lerp(E.z, E.w, 0.6), tc);
float flush = (E.x <= 0.0 ? 1.0 : 0.0) * (1.0 - smoothstep(E.y - 5.0, E.y + 25.0, 0.0));
float L = max(dot(C, Lw), 1e-5);
float4 w = float4(AU.xyz, max(0.0, 1.0 - AU.x - AU.y - AU.z)) * float4(1.0, 1.0, T2.w, 1.0 + 3.0 * T3.w);   // AU: yellow, orange, red (brown = rest)
w /= max(w.x + w.y + w.z + w.w, 1e-4);
float3 ac = h4 < w.x ? float3(0.40, 0.29, 0.035) : (h4 < w.x + w.y ? float3(0.42, 0.16, 0.025) : (h4 < w.x + w.y + w.z ? float3(0.30, 0.045, 0.03) : float3(0.16, 0.09, 0.04)));
ac = lerp(ac, float3(0.16, 0.09, 0.04), smoothstep(0.7, 1.0, autumn) * 0.55);   // late browning
float3 T = C;
float3 fl = float3(0.55, 1.0, 0.22) / dot(float3(0.55, 1.0, 0.22), Lw);
T = lerp(T, L * 1.2 * fl, flush * 0.6 * T3.z * dec);
T = lerp(T, ac * clamp(L / 0.085, 0.5, 1.6), autumn * dec);
float ew = (1.0 - dec) * T3.x * ((K > 1.5 && K < 2.5) ? 1.0 : 0.35);       // evergreen winter: bronzing / olive needles
T = lerp(T, T * float3(1.0, 0.88, 0.74) * 0.9, ew);
float3 Mn = T / max(C, 1e-5);
float snow = T3.y * smoothstep(0.15, 0.65, WN.z) * (0.55 + 0.45 * hk);
T = lerp(T, float3(0.72, 0.74, 0.78), snow);
Keep = dec > 0.5 ? (hk < present ? 1.0 : 0.0) : 1.0;
// dropped clumps also take bare-twig colour: distant Nanite voxel / opaque crowns cannot clip them, so a leafless crown
// reads grey-brown (twigs) from the air instead of keeping its last autumn colour
T = lerp(T, float3(0.085, 0.072, 0.060) * clamp(L / 0.085, 0.6, 1.4), (1.0 - Keep) * (1.0 - snow));
if (K > 3.5) {
    // ferns (SeasonKind 4): deciduous plants (1 - FN.y of them) brown as die-back FN.x rises - green -> russet (bracken)
    // -> pale straw, plant by plant (PerInstanceRandom) and pinna by pinna; ~45 % of the dead pinnae collapse (masked
    // materials); evergreen ferns only take the winter olive tint
    float fdec = h1 < (1.0 - FN.y) ? 1.0 : 0.0;
    float db = saturate(FN.x * 1.25 + (h2 - 0.5) * 0.35 + tc * 0.02) * fdec;
    float3 rus = float3(0.20, 0.085, 0.035) * clamp(L / 0.06, 0.6, 1.5), straw = float3(0.30, 0.22, 0.11) * clamp(L / 0.06, 0.6, 1.4);
    T = lerp(T, lerp(rus, straw, smoothstep(0.55, 1.0, db)), smoothstep(0.05, 0.6, db));
    T = lerp(T, T * float3(1.0, 0.9, 0.78) * 0.92, (1.0 - fdec) * T3.x * 0.6);
    T = lerp(T, float3(0.72, 0.74, 0.78), snow);
    Mn = T / max(C, 1e-5);
    Keep = hk < 1.0 - 0.45 * smoothstep(0.6, 1.0, db) ? 1.0 : 0.0;
}
SssM = Mn * (1.0 - snow);
return clamp(T / max(C, 1e-5), 0.0, 40.0);
'''

BARK_CODE = r'''
// Seasons v1 bark / branches: snow on upward-facing surfaces (MPC_SeasonsV1 SnTree3.y)
float snow = T3.y * 0.85 * smoothstep(0.35, 0.8, WN.z);
return lerp(float3(1.0, 1.0, 1.0), float3(0.72, 0.74, 0.78) / max(C, 1e-4), snow);
'''


def kind_autumn(name):
    """(SeasonKind, SeasonAutumn yellow / orange / red / brown) for a material or instance name."""
    n = name.lower()
    if 'fern' in n and 'palm' not in n:
        return 4., (.3, .2, 0., .5)            # fern die-back (SnFern)
    if 'celandine' in n or 'nettle' in n:
        return 4., (.35, .15, 0., .5)          # herbaceous forbs: die-back browning / collapse with the fern factor
    if any(k in n for k in ('palm', 'frond', 'sf_26e787f2')):
        return 0., (.3, .2, 0., .5)
    if any(k in n for k in ('olive', 'mangrove', 'sf_6afe1892', 'sf_2f093afb')):
        return 3., (.35, .15, 0., .5)
    if any(k in n for k in ('fir', 'cypress', 'stone_pine', 'pine')):
        return 2., (.7, .15, 0., .15)          # deciduous needleleaf (larch-like): golden
    if 'birch' in n:
        return 1., (.8, .12, 0., .08)
    if 'oak' in n:
        return 1., (.2, .3, .2, .3)
    if 'tree_small_02' in n:
        return 1., (.35, .3, .25, .1)          # maple-like small broadleaf
    if 'jacaranda' in n:
        return 1., (.5, .1, 0., .4)
    if 'eucalyptus' in n:
        return 1., (.4, .3, .15, .15)
    if 'shrub' in n:
        return 1., (.3, .3, .25, .15)
    return 1., (.4, .3, .1, .2)


def node(mat, cls, x, y):
    return MEL.create_material_expression(mat, cls, x, y)


def connect(a, out, b, inp):
    assert MEL.connect_material_expressions(a, out, b, inp), (a.get_name(), out, b.get_name(), inp)


def out_name(mat, prop):
    f = getattr(MEL, 'get_material_property_input_node_output_name', None)
    try:
        return f(mat, prop) if f else ''
    except Exception:
        return ''


def custom(mat, code, tag, inputs, outputs, x, y):
    n = node(mat, unreal.MaterialExpressionCustom, x, y)
    n.set_editor_property('code', code); n.set_editor_property('desc', tag)
    n.set_editor_property('output_type', unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    ins = []
    for name in inputs:
        ci = unreal.CustomInput(); ci.set_editor_property('input_name', name); ins.append(ci)
    n.set_editor_property('inputs', ins)
    outs = []
    for name, t in outputs:
        o = unreal.CustomOutput(); o.set_editor_property('output_name', name); o.set_editor_property('output_type', t); outs.append(o)
    n.set_editor_property('additional_outputs', outs)
    return n


def mpc_node(mat, mpc, name, x, y):
    n = node(mat, unreal.MaterialExpressionCollectionParameter, x, y)
    n.set_editor_property('collection', mpc); n.set_editor_property('parameter_name', name)
    return n


def find_tagged(mat, tag):
    """Existing seasons Custom node feeding the base colour multiply (re-runs refresh the HLSL in place)."""
    base = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_BASE_COLOR)
    if base is not None and str(base.get_editor_property('desc')) == 'CalibV1':
        # colour calibration (tools/calibrate_foliage_v1.py) sits after the seasons multiply: Multiply(Desaturation(x), k)
        des = [e for e in MEL.get_inputs_for_material_expression(mat, base) if isinstance(e, unreal.MaterialExpressionDesaturation)]
        ins = MEL.get_inputs_for_material_expression(mat, des[0]) if des else []
        base = ins[0] if ins else None
    if base is None or tag not in str(base.get_editor_property('desc')):
        return None
    for e in MEL.get_inputs_for_material_expression(mat, base):
        if isinstance(e, unreal.MaterialExpressionCustom) and tag in str(e.get_editor_property('desc')):
            return e
    return None


def is_foliage(mat):
    name = mat.get_name().lower()
    if any(k in name for k in ('bark', 'trunk', 'dead', 'fruit', 'branches')):
        return False
    # masked leaf cards, or the opaque cut-leaf master (the geometry carries the outline; colour only, Keep unused)
    return mat.get_editor_property('blend_mode') == unreal.BlendMode.BLEND_MASKED or 'foliagev3' in name


def author(mat, mpc):
    foliage = is_foliage(mat)
    tag = TAG_LEAF if foliage else TAG_BARK
    existing = find_tagged(mat, tag)
    if existing is not None:
        existing.set_editor_property('code', LEAF_CODE if foliage else BARK_CODE)
        if foliage and 'FN' not in [str(i.get_editor_property('input_name')) for i in existing.get_editor_property('inputs')]:
            ins = list(existing.get_editor_property('inputs'))
            ci = unreal.CustomInput(); ci.set_editor_property('input_name', 'FN'); ins.append(ci)
            existing.set_editor_property('inputs', ins)
            connect(mpc_node(mat, mpc, 'SnFern', -2200, 2700), '', existing, 'FN')
        return 'refreshed'
    base = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_BASE_COLOR)
    if base is None:
        return 'no_base_color'
    base_out = out_name(mat, unreal.MaterialProperty.MP_BASE_COLOR)
    wn = node(mat, unreal.MaterialExpressionVertexNormalWS, -2200, 1900)
    t3 = mpc_node(mat, mpc, 'SnTree3', -2200, 2000)
    if not foliage:
        cn = custom(mat, BARK_CODE, TAG_BARK, ['C', 'WN', 'T3'], [], -1900, 1900)
        connect(base, base_out, cn, 'C'); connect(wn, '', cn, 'WN'); connect(t3, '', cn, 'T3')
        m = node(mat, unreal.MaterialExpressionMultiply, -150, 150); m.set_editor_property('desc', TAG_BARK)
        connect(base, base_out, m, 'A'); connect(cn, '', m, 'B')
        assert MEL.connect_material_property(m, '', unreal.MaterialProperty.MP_BASE_COLOR)
        return 'bark'
    kind, aut = kind_autumn(mat.get_name())
    k = node(mat, unreal.MaterialExpressionScalarParameter, -2200, 2100)
    k.set_editor_property('parameter_name', 'SeasonKind'); k.set_editor_property('default_value', kind)
    au = node(mat, unreal.MaterialExpressionVectorParameter, -2200, 2200)
    au.set_editor_property('parameter_name', 'SeasonAutumn'); au.set_editor_property('default_value', unreal.LinearColor(*aut))
    pr = node(mat, unreal.MaterialExpressionPerInstanceRandom, -2200, 2300)
    lp = node(mat, unreal.MaterialExpressionLocalPosition, -2200, 2400)
    t1 = mpc_node(mat, mpc, 'SnTree', -2200, 2500); t2 = mpc_node(mat, mpc, 'SnTree2', -2200, 2600)
    cn = custom(mat, LEAF_CODE, TAG_LEAF, ['C', 'PR', 'LP', 'WN', 'T1', 'T2', 'T3', 'K', 'AU', 'FN'],
                [('Keep', unreal.CustomMaterialOutputType.CMOT_FLOAT1), ('SssM', unreal.CustomMaterialOutputType.CMOT_FLOAT3)], -1900, 2000)
    connect(base, base_out, cn, 'C'); connect(pr, '', cn, 'PR'); connect(lp, '', cn, 'LP'); connect(wn, '', cn, 'WN')
    connect(t1, '', cn, 'T1'); connect(t2, '', cn, 'T2'); connect(t3, '', cn, 'T3'); connect(k, '', cn, 'K'); connect(au, '', cn, 'AU')
    connect(mpc_node(mat, mpc, 'SnFern', -2200, 2700), '', cn, 'FN')
    m = node(mat, unreal.MaterialExpressionMultiply, -150, 150); m.set_editor_property('desc', TAG_LEAF)
    connect(base, base_out, m, 'A'); connect(cn, '', m, 'B')
    assert MEL.connect_material_property(m, '', unreal.MaterialProperty.MP_BASE_COLOR)
    sss = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    if sss is not None:
        so = out_name(mat, unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
        s2 = node(mat, unreal.MaterialExpressionMultiply, -150, 700); s2.set_editor_property('desc', TAG_LEAF + ' sss')
        connect(sss, so, s2, 'A'); connect(cn, 'SssM', s2, 'B')
        assert MEL.connect_material_property(s2, '', unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    om = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_OPACITY_MASK)
    if mat.get_editor_property('blend_mode') != unreal.BlendMode.BLEND_MASKED:
        return 'foliage_opaque'                # opaque cut leaves: colour only (dropped leaves are thinned natively)
    if om is not None:
        oo = out_name(mat, unreal.MaterialProperty.MP_OPACITY_MASK)
        o2 = node(mat, unreal.MaterialExpressionMultiply, -150, 900); o2.set_editor_property('desc', TAG_LEAF + ' mask')
        connect(om, oo, o2, 'A'); connect(cn, 'Keep', o2, 'B')
        assert MEL.connect_material_property(o2, '', unreal.MaterialProperty.MP_OPACITY_MASK)
    else:
        assert MEL.connect_material_property(cn, 'Keep', unreal.MaterialProperty.MP_OPACITY_MASK)
    return 'foliage'


def instances(folder, parents):
    """MaterialInstanceConstants under folder whose parent is one of the authored foliage masters: per-species overrides."""
    out = []
    for path in sorted(A.list_assets(folder, recursive=False, include_folder=False)):
        mi = A.load_asset(path)
        if isinstance(mi, unreal.MaterialInstanceConstant):
            p = mi.get_editor_property('parent')
            if p and p.get_path_name() in parents:
                kind, aut = kind_autumn(mi.get_name())
                MEL.set_material_instance_scalar_parameter_value(mi, 'SeasonKind', kind)
                MEL.set_material_instance_vector_parameter_value(mi, 'SeasonAutumn', unreal.LinearColor(*aut))
                MEL.update_material_instance(mi)
                assert A.save_loaded_asset(mi), path
                out.append(dict(instance=mi.get_path_name(), kind=kind, autumn=aut))
    return out


def main():
    mpc = ensure_mpc()
    out = dict(mpc=MPC_PATH, materials=[], instances=[], failures=[])
    foliage = set()
    for folder in FOLDERS:
        for path in sorted(A.list_assets(folder, recursive=False, include_folder=False)):
            asset = A.load_asset(path)
            if not isinstance(asset, unreal.Material):
                continue
            name = asset.get_name()
            if folder == '/Game/Vegetation/Materials' and not any(p in name for p in PALETTE):
                continue
            if 'UrbanSwayV1' in folder and not any(p in name for p in PALETTE):
                continue
            if folder.endswith('OpaqueV3') and 'FoliageV3' not in name:
                continue
            try:
                state = author(asset, mpc)
                if state != 'no_base_color':
                    MEL.recompile_material(asset)
                    assert A.save_loaded_asset(asset), path
                if is_foliage(asset):
                    foliage.add(asset.get_path_name())
                out['materials'].append(dict(material=asset.get_path_name(), state=state, foliage=is_foliage(asset), kind=kind_autumn(name)[0]))
                unreal.log(f'TRUTHTRACKS_SEASONS_V1_MATERIAL {path} {state}')
            except Exception:
                out['failures'].append(dict(material=path, error=traceback.format_exc()))
                unreal.log_error('TRUTHTRACKS_SEASONS_V1_FAILED ' + path + ' ' + traceback.format_exc())
    for folder in MI_FOLDERS:
        try:
            out['instances'] += instances(folder, foliage)
        except Exception:
            out['failures'].append(dict(material=folder, error=traceback.format_exc()))
    out['scope'] = ('Phenology shading on tree / shrub foliage driven by MPC_SeasonsV1 (tools/seasons_v1.py via TruthSeasons.cpp): '
                    'per-tree deciduous share, timing jitter and autumn palette, per-clump colour / abscission, flush, evergreen winter '
                    'tint, snow on upward-facing foliage and bark. Defaults leave every material unchanged.')
    (ROOT / 'reports/seasons_v1_materials.json').write_text(json.dumps(out, indent=1))
    unreal.log(f"TRUTHTRACKS_SEASONS_V1_DONE materials={len(out['materials'])} instances={len(out['instances'])} failures={len(out['failures'])}")


main()
