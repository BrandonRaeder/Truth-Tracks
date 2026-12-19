"""MIT. UE (commandlet) opaque vegetation v3: opaque Nanite Foliage palms in the canopy-tree convention, opaque cut
shrubs / ferns for TruthShrubs / TruthUnderstory.

* Master /Game/Vegetation/OpaqueV3/M_VegFoliageV3: a copy of the canopy foliage master CanopyV1/Materials/M_VegMasked_CV1
  (so it follows the canopy per-instance layout exactly: [0] seed, [1] height cm, [2] base z cm, [3] shade, [4..6]
  crown colour, [7] no-dynamic-shadow flag; Tint.rgb leaf tint, Tint.A leaf-area index for the in-crown Beer-Lambert
  extinction of tools/author_canopy_trees_v2.py; Two Sided Foliage with tinted transmission, leaf specular) switched to
  BLEND_OPAQUE (the geometry carries the leaf outline; no alpha test, so the Nanite voxel aggregate is true coverage),
  plus static switch 'Wind' -> the shrub sway of tools/import_shrubs.py (ShrubTime / ShrubPreviousTime /
  ShrubWindStrength; PerInstanceCustomData[0..2] = phase, height, anchor - the shrub layout is the same as the canopy one).
* Palms: the opaque v2 palms (data/assets/vegetation_opaque_v2, incl. veg3 young variants) are copied to
  /Game/Vegetation/CanopyV1/SM_<id>_CV1 (the canopy/core tree paths TruthCanopyTrees / FTruthTreePalette accept) with
  frond MI_v3_palm_<kind>_Frond (M_VegFoliageV3, palette texture), bark / fruit MIs of CanopyV1 M_VegOpaque_CV1.
* Shrubs / ferns: tools/opaque_cutout_v3.py FBX -> /Game/Vegetation/OpaqueV3/<family>/SM_<name>_V3 (Nanite, Voxelize),
  MI_v3_<family> (M_VegFoliageV3 with the Poly Haven diffuse, Wind on).
Writes data/assets/vegetation_opaque_v3/ue_imports_v3.json.
Run (ue_lock): UnrealEditor-Cmd TruthTracks.uproject -run=pythonscript -script=tools/author_veg_opaque_v3.py -NullRHI
"""
import json
import os
import sys
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
sys.path.insert(0, str(ROOT / 'tools'))
os.environ['TT_VEG_V2_NO_MAIN'] = '1'
import import_veg_opaque_v2 as v2  # noqa: E402  (import_mesh, instance, texture)

A = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
BASE = '/Game/Vegetation/OpaqueV3'
CV1 = '/Game/Vegetation/CanopyV1'
SRC_MASTER = f'{CV1}/Materials/M_VegMasked_CV1'
OPAQUE_CV1 = f'{CV1}/Materials/M_VegOpaque_CV1'
MASTER = f'{BASE}/M_VegFoliageV3'
FLAT_NORMAL = '/Engine/EngineMaterials/FlatNormal.FlatNormal'
WHITE = '/Engine/EngineResources/WhiteSquareTexture.WhiteSquareTexture'
WIND_TAG = 'VegFoliageV3 wind'
SHRUB_LAI = 2.0      # shrub / fern leaf-area index (in-crown extinction; generic, not per location)
USAGES = [unreal.MaterialUsage.MATUSAGE_NANITE, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES, unreal.MaterialUsage.MATUSAGE_VOXELS]
CAT3 = json.loads((ROOT / 'data/assets/vegetation_opaque_v3/catalog_v3.json').read_text())
WIND = ('float weight=saturate((World.z-Anchor)/max(1.,Height)); float phase=Seed*6.28318530718; '
        'float sway=.65*sin(Clock*2.3+phase)+.35*sin(Clock*4.7+phase*1.71); float a=min(5.,Height*.035)*weight*weight*sway*Strength; '
        'return float3(a*.9284767,a*.3713907,0);')


def node(mat, kind, **kw):
    x = MEL.create_material_expression(mat, getattr(unreal, 'MaterialExpression' + kind))
    for k, v in kw.items():
        x.set_editor_property(k, v)
    return x


def link(a, b, pin, out=''):
    assert MEL.connect_material_expressions(a, out, b, pin), (a, b, pin, out)


def master():
    if not A.does_asset_exist(MASTER):
        assert A.duplicate_asset(SRC_MASTER, MASTER), MASTER
    mat = A.load_asset(MASTER)
    mat.set_editor_property('blend_mode', unreal.BlendMode.BLEND_OPAQUE)
    mat.set_editor_property('two_sided', True)
    wpo = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)
    if not (wpo is not None and WIND_TAG in str(wpo.get_editor_property('desc'))):
        world = node(mat, 'WorldPosition')
        anchor = node(mat, 'PerInstanceCustomData', data_index=2); seed = node(mat, 'PerInstanceCustomData', data_index=0)
        height = node(mat, 'PerInstanceCustomData', data_index=1)
        strength = node(mat, 'ScalarParameter', parameter_name='ShrubWindStrength', default_value=1.)
        poses = []
        for parameter in ('ShrubTime', 'ShrubPreviousTime'):
            clock = node(mat, 'ScalarParameter', parameter_name=parameter, default_value=0.)
            w = node(mat, 'Custom', output_type=unreal.CustomMaterialOutputType.CMOT_FLOAT3, code=WIND, description='VegFoliageV3Wind')
            ins = []
            for name in ('Seed', 'Clock', 'Height', 'World', 'Anchor', 'Strength'):
                ci = unreal.CustomInput(); ci.set_editor_property('input_name', name); ins.append(ci)
            w.set_editor_property('inputs', ins)
            for value, pin in ((seed, 'Seed'), (clock, 'Clock'), (height, 'Height'), (anchor, 'Anchor'), (strength, 'Strength')):
                link(value, w, pin)
            link(world, w, 'World', 'XYZ')
            poses.append(w)
        prev = node(mat, 'PreviousFrameSwitch'); link(poses[0], prev, 'Current Frame'); link(poses[1], prev, 'Previous Frame')
        zero = node(mat, 'Constant3Vector', constant=unreal.LinearColor(0, 0, 0, 0))
        if wpo is not None:  # keep any existing offset and add the sway to it
            add = node(mat, 'Add'); link(wpo, add, 'A'); link(prev, add, 'B'); prev = add; zero = wpo
        sw = node(mat, 'StaticSwitchParameter', parameter_name='Wind', default_value=False, desc=WIND_TAG)
        link(prev, sw, 'True'); link(zero, sw, 'False')
        assert MEL.connect_material_property(sw, '', unreal.MaterialProperty.MP_WORLD_POSITION_OFFSET)
        mat.set_editor_property('max_world_position_offset_displacement', 5.)
    for u in USAGES:
        MEL.set_material_usage(mat, u)
    MEL.recompile_material(mat); assert A.save_loaded_asset(mat)
    return mat


def mi(name, parent, base_map, tint=(1, 1, 1, 1), roughness=None, wind=None, folder=f'{BASE}/Materials'):
    path = f'{folder}/{name}'
    inst = A.load_asset(path) if A.does_asset_exist(path) else v2.TOOLS.create_asset(name, folder, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    MEL.set_material_instance_parent(inst, parent)
    MEL.set_material_instance_texture_parameter_value(inst, 'BaseColorMap', unreal.load_object(None, base_map) if isinstance(base_map, str) else base_map)
    MEL.set_material_instance_texture_parameter_value(inst, 'NormalMap', unreal.load_object(None, FLAT_NORMAL))
    MEL.set_material_instance_vector_parameter_value(inst, 'Tint', unreal.LinearColor(*tint))
    if roughness is not None:
        MEL.set_material_instance_scalar_parameter_value(inst, 'Roughness', roughness)
    if wind is not None:
        MEL.set_material_instance_static_switch_parameter_value(inst, 'Wind', wind)
    MEL.update_material_instance(inst)
    assert A.save_loaded_asset(inst)
    return inst


def voxelize(mesh):
    ns = mesh.get_editor_property('nanite_settings'); ns.enabled = True
    ns.shape_preservation = unreal.NaniteShapePreservation.VOXELIZE
    mesh.set_editor_property('nanite_settings', ns)
    assert A.save_loaded_asset(mesh)


def bounds(mesh):
    b = mesh.get_bounds()
    return dict(height_m=b.box_extent.z * .02, crown_m=2 * max(b.box_extent.x, b.box_extent.y) / 100, min_z_m=(b.origin.z - b.box_extent.z) / 100,
                min_m=[(b.origin.x - b.box_extent.x) / 100, (b.origin.y - b.box_extent.y) / 100, (b.origin.z - b.box_extent.z) / 100],
                max_m=[(b.origin.x + b.box_extent.x) / 100, (b.origin.y + b.box_extent.y) / 100, (b.origin.z + b.box_extent.z) / 100])


def palms(fol, out):
    parent_opaque = A.load_asset(OPAQUE_CV1)
    for a in v2.CAT['assets']:
        if a['species'] != 'palm':
            continue
        try:
            # (re)import the catalog geometry: OpaqueV2/palm with the v2 slot MIs (as import_veg_opaque_v2) and the CanopyV1 copy
            src = f"{v2.BASE}/palm/SM_{a['asset_id']}"
            mesh = v2.import_mesh(a['file']['path'], f'{v2.BASE}/palm', 'SM_' + a['asset_id'])
            texfiles = {Path(x[4:]).stem: 'data/assets/vegetation_procedural_v1/textures/' + x[4:] for x in a['slots'] if x.startswith('tex:')}
            for i, sm in enumerate(mesh.get_editor_property('static_materials')):
                mesh.set_material(i, v2.instance(str(sm.get_editor_property('material_slot_name')), A.load_asset(f'{v2.BASE}/M_VegBladeV2'), a.get('flat_colors_lin') or {}, texfiles))
            voxelize(mesh)
            kind = a['variant'].split('_')[0]
            dst = f"{CV1}/SM_{a['asset_id']}_CV1"
            mesh = v2.import_mesh(a['file']['path'], CV1, f"SM_{a['asset_id']}_CV1")
            assert mesh, dst
            pal = v2.texture(f'data/assets/vegetation_opaque_v2/palettes/T_v2pal_palm_{kind}_Frond.png')
            bark = A.load_asset(f'{v2.BASE}/Palettes/T_palm_{kind}_Bark_BaseColor') or v2.texture(f'data/assets/vegetation_procedural_v1/textures/T_palm_{kind}_Bark_BaseColor.jpg')
            fruit = (a.get('flat_colors_lin') or {}).get(f'palm_{kind}_Fruit', (.4, .35, .1))
            mats = {'tex': mi(f'MI_v3_palm_{kind}_Bark', parent_opaque, bark, roughness=.85),
                    'pal': mi(f'MI_v3_palm_{kind}_Frond', fol, pal, roughness=.7, wind=False),
                    'flat': mi(f'MI_v3_palm_{kind}_Fruit', parent_opaque, WHITE, tint=(fruit[0], fruit[1], fruit[2], 1), roughness=.6)}
            for i, slot in enumerate(a['slots']):
                mesh.set_material(i, mats['tex' if slot.startswith('tex:') else 'flat' if slot.startswith('flat:') else 'pal'])
            voxelize(mesh)
            out['palms'][a['asset_id']] = dict(mesh=mesh.get_path_name(), source=src, variant=a['variant'], kind=kind, young='_young_' in a['variant'],
                                               tris=a['tris'], license='CC0-1.0', **bounds(mesh))
            unreal.log(f'TRUTHTRACKS_VEG_V3_PALM {dst}')
        except Exception:
            out['failures'].append(dict(asset=a['asset_id'], error=traceback.format_exc()))
            unreal.log_error('TRUTHTRACKS_VEG_V3_FAILED ' + a['asset_id'] + ' ' + traceback.format_exc())


def shrubs(fol, out):
    mats = {}
    for name, a in CAT3['assets'].items():
        try:
            fam = a['family']
            if fam not in mats:
                diff = A.load_asset(f'/Game/Vegetation/Textures/T_{fam}_diff_2k')
                assert diff, fam
                mats[fam] = mi(f'MI_v3_{fam}', fol, diff, tint=(1, 1, 1, SHRUB_LAI), roughness=.75, wind=True)
            folder = f'{BASE}/{fam}'
            mesh = v2.import_mesh(a['file']['path'], folder, f'SM_{name}_V3')
            for i in range(len(mesh.get_editor_property('static_materials'))):
                mesh.set_material(i, mats[fam])
            voxelize(mesh)
            legacy = unreal.load_object(None, a['legacy_mesh'])
            out['shrubs'][name] = dict(mesh=mesh.get_path_name(), legacy_mesh=a['legacy_mesh'], tris=a['out_tris'], source_tris=a['source_tris'],
                                       bounds=bounds(mesh), legacy_bounds=bounds(legacy), license='CC0-1.0')
            unreal.log(f'TRUTHTRACKS_VEG_V3_SHRUB {mesh.get_path_name()}')
        except Exception:
            out['failures'].append(dict(asset=name, error=traceback.format_exc()))
            unreal.log_error('TRUTHTRACKS_VEG_V3_FAILED ' + name + ' ' + traceback.format_exc())


def main():
    out = dict(palms={}, shrubs={}, failures=[])
    fol = master()
    out['master'] = dict(path=fol.get_path_name(), source=SRC_MASTER, blend=str(fol.get_editor_property('blend_mode')),
                         shading=str(fol.get_editor_property('shading_model')), voxels=fol.get_editor_property('used_with_voxels'))
    palms(fol, out)
    shrubs(fol, out)
    out['scope'] = ('Opaque Nanite Foliage (Voxelize) vegetation: v2 procedural palms in the CanopyV1 convention; Poly Haven CC0 '
                    'shrubs/ferns cut along their own alpha (tools/opaque_cutout_v3.py).')
    (ROOT / 'data/assets/vegetation_opaque_v3/ue_imports_v3.json').write_text(json.dumps(out, indent=1) + '\n')
    unreal.log(f"TRUTHTRACKS_VEG_V3_DONE palms={len(out['palms'])} shrubs={len(out['shrubs'])} failures={len(out['failures'])}")


try:
    main()
except Exception:
    unreal.log_error('TRUTHTRACKS_VEG_V3_FAILED ' + traceback.format_exc())
