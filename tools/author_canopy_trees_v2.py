"""MIT. UE (commandlet) canopy trees v2 shading on the CanopyV1 tree materials (in place, idempotent).

Adds to every /Game/Vegetation/CanopyV1/Materials master (copies made by author_canopy_trees_v1.py; nothing else uses them):
  * in-crown light extinction ("CanopyV2 crown"): Beer-Lambert transmittance exp(-k * LAI * depth) with depth from the
    crown envelope (ellipsoid over the crown part of the tree, from the mesh-local position and local bounds) and from the
    crown top (instance height / base in PerInstanceCustomData[1..2]); LAI = Tint.A (scene leaf-area index, set natively).
    -> Ambient Occlusion pin (sky / Lumen indirect, specular occlusion). Foliage base colour is also multiplied by
       lerp(1, T, 0.25 + 0.55 * PerInstanceCustomData[7]) (direct-light self-shadow stand-in, stronger for the far band
       that casts no VSM shadows).
  * per-crown leaf colour: foliage base colour x PerInstanceCustomData[4..6] (default 1), from tools/canopy_trees_v1.py.
  * foliage transmission: Two Sided Foliage everywhere (BiomeV1 masked master switched from Default Lit); subsurface colour
    gets the same tint x crown colour x occlusion as the base colour (it was untinted, so backlit leaves stayed
    texture-yellow whatever the tint); foliage specular 0.35 (leaf cuticle F0 ~0.028) instead of the 0.5 default.
Bark/trunk/dead-branch materials only get the occlusion term.
Run (one ue_lock call with the test renders): UnrealEditor-Cmd TruthTracks.uproject -run=pythonscript -script=tools/author_canopy_trees_v2.py
Writes reports/canopy_trees_v2_materials.json.
"""
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
A = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
DIR = '/Game/Vegetation/CanopyV1/Materials'
TAG_AO = 'CanopyV2 crown AO'
TAG_DIRECT = 'CanopyV2 crown direct'
TAG_SHADE = 'CanopyV1 shade'
TAG_BASE = 'CanopyV2 base'
TAG_SSS = 'CanopyV2 subsurface'
LEAF_SPECULAR = .35
CODE = '''if (H <= 1.0) return 1.0;
float t = saturate((Z - B) / H);
float v = saturate((t - 0.3) / 0.7);
float r = saturate(length(LP.xy) / max(max(EXT.x, EXT.y), 1.0));
float e = saturate(sqrt(r * r + (2.0 * v - 1.0) * (2.0 * v - 1.0)));
float depth = 0.5 * (1.0 - e) + 0.5 * (1.0 - v);
float T = exp(-0.38 * max(LAI, 0.0) * depth);
'''
CODE_AO = CODE + 'return T;'
CODE_DIRECT = CODE + 'return lerp(1.0, T, 0.15 + 0.6 * saturate(NS));'


def node(mat, cls, x, y):
    return MEL.create_material_expression(mat, cls, x, y)


def connect(a, out, b, inp):
    assert MEL.connect_material_expressions(a, out, b, inp), (a, out, b, inp)


def pic(mat, index, default, x, y):
    n = node(mat, unreal.MaterialExpressionPerInstanceCustomData, x, y); n.set_editor_property('data_index', index)
    c = node(mat, unreal.MaterialExpressionConstant, x - 150, y); c.set_editor_property('r', default)
    connect(c, '', n, 'DefaultValue')
    return n


def custom(mat, code, tag, inputs, x, y):
    n = node(mat, unreal.MaterialExpressionCustom, x, y)
    n.set_editor_property('code', code); n.set_editor_property('desc', tag)
    n.set_editor_property('output_type', unreal.CustomMaterialOutputType.CMOT_FLOAT1)
    ins = []
    for name in inputs:
        ci = unreal.CustomInput(); ci.set_editor_property('input_name', name); ins.append(ci)
    n.set_editor_property('inputs', ins)
    return n


def crown_terms(mat, foliage):
    """Builds the shared inputs once and returns (ao_node, direct_node, colour_node, tint_node)."""
    z = node(mat, unreal.MaterialExpressionWorldPosition, -1600, 900)
    h = pic(mat, 1, 0., -1600, 1000); b = pic(mat, 2, 0., -1600, 1100); ns = pic(mat, 7, 0., -1600, 1500)
    lp = node(mat, unreal.MaterialExpressionLocalPosition, -1600, 1200)
    ext = node(mat, unreal.MaterialExpressionObjectLocalBounds, -1600, 1300)
    tint = node(mat, unreal.MaterialExpressionVectorParameter, -1600, 1400)
    tint.set_editor_property('parameter_name', 'Tint'); tint.set_editor_property('default_value', unreal.LinearColor(1, 1, 1, 1))
    mask_z = node(mat, unreal.MaterialExpressionComponentMask, -1400, 900)
    for c, v in (('r', False), ('g', False), ('b', True), ('a', False)):
        mask_z.set_editor_property(c, v)
    connect(z, '', mask_z, '')
    out = []
    for code, tag, y in ((CODE_AO, TAG_AO, 1000), (CODE_DIRECT, TAG_DIRECT, 1300)):
        names = ['Z', 'H', 'B', 'LP', 'EXT', 'LAI'] + (['NS'] if tag == TAG_DIRECT else [])
        cn = custom(mat, code, tag, names, -1100, y)
        connect(mask_z, '', cn, 'Z'); connect(h, '', cn, 'H'); connect(b, '', cn, 'B'); connect(lp, '', cn, 'LP')
        try:
            connect(ext, 'Half Extents', cn, 'EXT')
        except AssertionError:
            connect(ext, '', cn, 'EXT')
        connect(tint, 'A', cn, 'LAI')
        if tag == TAG_DIRECT:
            connect(ns, '', cn, 'NS')
        out.append(cn)
    colour = None
    if foliage:
        colour = node(mat, unreal.MaterialExpressionPerInstanceCustomData3Vector, -1100, 1600)
        colour.set_editor_property('data_index', 4)
        one = node(mat, unreal.MaterialExpressionConstant3Vector, -1300, 1650); one.set_editor_property('constant', unreal.LinearColor(1, 1, 1, 1))
        connect(one, '', colour, 'DefaultValue')
    return out[0], out[1], colour, tint


def mul(mat, a, b, x, y, tag=''):
    m = node(mat, unreal.MaterialExpressionMultiply, x, y)
    if tag:
        m.set_editor_property('desc', tag)
    connect(a, '', m, 'A'); connect(b, '', m, 'B')
    return m


def is_foliage(mat):
    name = mat.get_name().lower()
    if any(k in name for k in ('bark', 'trunk', 'dead', 'fruit')):
        return False
    return mat.get_editor_property('blend_mode') == unreal.BlendMode.BLEND_MASKED


def refresh(mat, final):
    """Re-run: update the HLSL of the existing crown nodes (iteration on the extinction model without duplicating nodes)."""
    n = 0
    for e in MEL.get_inputs_for_material_expression(mat, final):
        if isinstance(e, unreal.MaterialExpressionCustom) and TAG_DIRECT in str(e.get_editor_property('desc')):
            e.set_editor_property('code', CODE_DIRECT); n += 1
    ao = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_AMBIENT_OCCLUSION)
    cands = [ao] + (list(MEL.get_inputs_for_material_expression(mat, ao)) if isinstance(ao, unreal.MaterialExpressionMultiply) else [])
    for e in cands:
        if isinstance(e, unreal.MaterialExpressionCustom) and TAG_AO in str(e.get_editor_property('desc')):
            e.set_editor_property('code', CODE_AO); n += 1
    if is_foliage(mat):
        n += set_specular(mat)
    return f'refreshed_{n}'


def set_specular(mat):
    """Leaf cuticle F0 ~0.028 (UE specular 0.35) where the material left Specular at the 0.5 default (0.04)."""
    if MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_SPECULAR) is not None:
        return 0
    c = node(mat, unreal.MaterialExpressionConstant, -300, 500); c.set_editor_property('r', LEAF_SPECULAR)
    c.set_editor_property('desc', 'CanopyV2 specular')
    assert MEL.connect_material_property(c, '', unreal.MaterialProperty.MP_SPECULAR)
    return 1


def author(mat):
    base = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_BASE_COLOR)
    if base is not None and TAG_BASE in str(base.get_editor_property('desc')):
        return refresh(mat, base)
    if base is None:
        return 'no_base_color'
    foliage = is_foliage(mat)
    ao, direct, colour, tint = crown_terms(mat, foliage)
    old_ao = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_AMBIENT_OCCLUSION)
    assert MEL.connect_material_property(mul(mat, old_ao, ao, -300, 1000) if old_ao else ao, '', unreal.MaterialProperty.MP_AMBIENT_OCCLUSION)
    if not foliage:
        # keep the base colour wiring, mark it so re-runs skip
        m = mul(mat, base, direct, -150, 300, TAG_BASE)
        assert MEL.connect_material_property(m, '', unreal.MaterialProperty.MP_BASE_COLOR)
        return 'occlusion'
    lit = mul(mat, base, colour, -300, 300)
    final = mul(mat, lit, direct, -150, 300, TAG_BASE)
    assert MEL.connect_material_property(final, '', unreal.MaterialProperty.MP_BASE_COLOR)
    sss = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    if sss is not None:
        t = mul(mat, sss, tint, -500, 700)
        c = mul(mat, t, colour, -350, 700)
        s2 = mul(mat, c, ao, -200, 700, TAG_SSS)
    else:
        k = node(mat, unreal.MaterialExpressionConstant, -350, 760); k.set_editor_property('r', .7)
        s2 = mul(mat, mul(mat, lit, ao, -350, 700), k, -200, 700, TAG_SSS)
        mat.set_editor_property('shading_model', unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE)
    assert MEL.connect_material_property(s2, '', unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    set_specular(mat)
    return 'foliage'


def main():
    out = dict(materials=[], failures=[])
    for path in sorted(A.list_assets(DIR, recursive=False, include_folder=False)):
        asset = A.load_asset(path)
        if not isinstance(asset, unreal.Material):
            continue
        try:
            state = author(asset)
            if state != 'no_base_color':
                MEL.recompile_material(asset)
                assert A.save_loaded_asset(asset), path
            out['materials'].append(dict(material=asset.get_path_name(), state=state, foliage=is_foliage(asset),
                                         shading_model=str(asset.get_editor_property('shading_model'))))
            unreal.log(f'TRUTHTRACKS_CANOPY_V2_MATERIAL {path} {state}')
        except Exception:
            out['failures'].append(dict(material=path, error=traceback.format_exc()))
            unreal.log_error('TRUTHTRACKS_CANOPY_V2_FAILED ' + path + ' ' + traceback.format_exc())
    out['scope'] = ('In-crown light extinction (AO + direct stand-in), per-crown colour from PerInstanceCustomData[4..6], tinted '
                    'two-sided-foliage transmission on the CanopyV1 tree material copies. Not a measured BRDF.')
    (ROOT / 'reports/canopy_trees_v2_materials.json').write_text(json.dumps(out, indent=1))
    unreal.log(f"TRUTHTRACKS_CANOPY_V2_DONE materials={len(out['materials'])} failures={len(out['failures'])}")


main()
