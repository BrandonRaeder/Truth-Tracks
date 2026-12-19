"""MIT. UE (commandlet) authoring of the canopy_trees_v1 tree set: Nanite Foliage copies of the tree proxies.

For every source tree mesh in MESHES a copy /Game/Vegetation/CanopyV1/<name>_CV1 is made (sources stay untouched for
scenes without canopy_trees_v1) with
  * Nanite shape preservation = Voxelize (UE 5.7+/5.8 Nanite Foliage: full geometry up close, an aggregated voxel
    representation for distant foliage instead of hand-made impostors or LOD cards),
  * material copies with Nanite + instanced + voxel usage and a canopy shading term:
    BaseColor x Tint (vector param, default 1) x PerInstanceCustomData[3] (per-tree shade, default 1).
    BiomeV1 instances are reparented to M_VegMasked_CV1 / M_VegOpaque_CV1 (copies of the masters with that term).
Run: ue_lock.py --label trees -- UnrealEditor-Cmd TruthTracks.uproject -run=pythonscript -script=tools/author_canopy_trees_v1.py
Writes reports/canopy_trees_v1_assets.json.
"""
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
A = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
DST = '/Game/Vegetation/CanopyV1'
MESHES = [
    '/Game/Vegetation/Meshes/SM_FirA', '/Game/Vegetation/Meshes/SM_FirB', '/Game/Vegetation/Meshes/SM_FirYoungA',
    '/Game/Vegetation/Meshes/SM_FirYoungB', '/Game/Vegetation/Meshes/SM_FirYoungC', '/Game/Vegetation/Meshes/SM_BroadleafA',
    '/Game/Vegetation/Meshes/SM_WarmBroadleafA', '/Game/Vegetation/Meshes/SM_WarmBroadleafA_Context', '/Game/Vegetation/Pines/SM_OpenPineB',
    '/Game/Vegetation/BiomeV1/tropical_shrub/SM_sf_tropical_shrub_2f093afb_1', '/Game/Vegetation/BiomeV1/tropical_shrub/SM_sf_tropical_shrub_6afe1892',
    '/Game/Vegetation/BiomeV1/palm/SM_palm_coconut_a', '/Game/Vegetation/BiomeV1/palm/SM_palm_coconut_b', '/Game/Vegetation/BiomeV1/palm/SM_palm_coconut_c',
    '/Game/Vegetation/BiomeV1/palm/SM_sf_palm_26e787f2', '/Game/Vegetation/BiomeV1/oak/SM_oak_a', '/Game/Vegetation/BiomeV1/oak/SM_oak_b',
    '/Game/Vegetation/BiomeV1/oak/SM_oak_c', '/Game/Vegetation/BiomeV1/birch/SM_birch_a', '/Game/Vegetation/BiomeV1/birch/SM_birch_b',
    '/Game/Vegetation/BiomeV1/birch/SM_birch_d', '/Game/Vegetation/BiomeV1/mangrove/SM_mangrove_a', '/Game/Vegetation/BiomeV1/mangrove/SM_mangrove_c',
]
TAG = 'CanopyV1 shade'
USAGES = [unreal.MaterialUsage.MATUSAGE_NANITE, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES, unreal.MaterialUsage.MATUSAGE_VOXELS]


def name_of(path):
    return path.rsplit('/', 1)[1].split('.')[0]


def add_shade(mat, with_tint):
    """BaseColor <- BaseColor x [Tint] x PerInstanceCustomData[3]. Idempotent (tagged multiply)."""
    base = MEL.get_material_property_input_node(mat, unreal.MaterialProperty.MP_BASE_COLOR)
    if base is None:
        return 'no_base_color'
    if isinstance(base, unreal.MaterialExpressionMultiply) and TAG in str(base.get_editor_property('desc')):
        return 'already'
    src = base
    if with_tint:
        tint = MEL.create_material_expression(mat, unreal.MaterialExpressionVectorParameter, -600, 200)
        tint.set_editor_property('parameter_name', 'Tint'); tint.set_editor_property('default_value', unreal.LinearColor(1, 1, 1, 1))
        m1 = MEL.create_material_expression(mat, unreal.MaterialExpressionMultiply, -400, 200)
        assert MEL.connect_material_expressions(src, '', m1, 'A') and MEL.connect_material_expressions(tint, '', m1, 'B')
        src = m1
    shade = MEL.create_material_expression(mat, unreal.MaterialExpressionPerInstanceCustomData, -400, 350)
    shade.set_editor_property('data_index', 3)
    one = MEL.create_material_expression(mat, unreal.MaterialExpressionConstant, -600, 400); one.set_editor_property('r', 1.0)
    assert MEL.connect_material_expressions(one, '', shade, 'DefaultValue')
    m2 = MEL.create_material_expression(mat, unreal.MaterialExpressionMultiply, -200, 250)
    m2.set_editor_property('desc', TAG)
    assert MEL.connect_material_expressions(src, '', m2, 'A') and MEL.connect_material_expressions(shade, '', m2, 'B')
    assert MEL.connect_material_property(m2, '', unreal.MaterialProperty.MP_BASE_COLOR)
    return 'shade+tint' if with_tint else 'shade'


def prepare_material(mat):
    for u in USAGES:
        MEL.set_material_usage(mat, u)
    MEL.recompile_material(mat)
    assert A.save_loaded_asset(mat)
    assert mat.get_editor_property('used_with_voxels'), mat.get_path_name()


masters = {}


def master_copy(parent):
    p = parent.get_path_name().split('.')[0]
    if p in masters:
        return masters[p]
    dst = f'{DST}/Materials/{name_of(p)}_CV1'
    mat = A.load_asset(dst) if A.does_asset_exist(dst) else A.duplicate_asset(p, dst)
    has_tint = 'Tint' in [str(n) for n in MEL.get_vector_parameter_names(mat)]
    state = add_shade(mat, not has_tint)
    prepare_material(mat)
    masters[p] = (mat, state)
    return masters[p]


def material_copy(src, records):
    p = src.get_path_name().split('.')[0]
    dst = f'{DST}/Materials/{name_of(p)}_CV1'
    if isinstance(src, unreal.MaterialInstanceConstant):
        parent = src.get_editor_property('parent')
        while isinstance(parent, unreal.MaterialInstance):
            parent = parent.get_editor_property('parent')
        master, state = master_copy(parent)
        mi = A.load_asset(dst) if A.does_asset_exist(dst) else A.duplicate_asset(p, dst)
        MEL.set_material_instance_parent(mi, master)
        assert A.save_loaded_asset(mi)
        records.append(dict(source=p, material=dst, parent=master.get_path_name(), shading=state))
        return mi
    mat = A.load_asset(dst) if A.does_asset_exist(dst) else A.duplicate_asset(p, dst)
    state = add_shade(mat, 'Tint' not in [str(n) for n in MEL.get_vector_parameter_names(mat)])
    prepare_material(mat)
    records.append(dict(source=p, material=dst, shading=state))
    return mat


def main():
    out = dict(meshes=[], materials=[], failures=[])
    done = {}
    for path in MESHES:
        try:
            dst = f'{DST}/{name_of(path)}_CV1'
            mesh = A.load_asset(dst) if A.does_asset_exist(dst) else A.duplicate_asset(path, dst)
            assert mesh, path
            for i, slot in enumerate(mesh.get_editor_property('static_materials')):
                src = slot.material_interface
                if src is None:
                    continue
                sp = src.get_path_name()
                if sp.startswith(DST):
                    continue
                if sp not in done:
                    done[sp] = material_copy(src, out['materials'])
                mesh.set_material(i, done[sp])
            ns = mesh.get_editor_property('nanite_settings')
            ns.enabled = True
            ns.shape_preservation = unreal.NaniteShapePreservation.VOXELIZE
            mesh.set_editor_property('nanite_settings', ns)
            assert A.save_loaded_asset(mesh)
            b = mesh.get_bounds()
            out['meshes'].append(dict(source=path, mesh=dst + '.' + name_of(dst), shape_preservation='Voxelize',
                                      height_m=b.box_extent.z * .02, crown_m=2 * max(b.box_extent.x, b.box_extent.y) / 100,
                                      min_z_m=(b.origin.z - b.box_extent.z) / 100,
                                      materials=[s.material_interface.get_path_name() for s in mesh.get_editor_property('static_materials')]))
            unreal.log('TRUTHTRACKS_CANOPY_V1_MESH ' + dst)
        except Exception:
            out['failures'].append(dict(mesh=path, error=traceback.format_exc()))
            unreal.log_error('TRUTHTRACKS_CANOPY_V1_FAILED ' + path + ' ' + traceback.format_exc())
    out['scope'] = ('Copies of CC0 / CC-BY (see data/assets/sketchfab_v1/ATTRIBUTION.md) tree proxies; same geometry and textures. '
                    'Nanite Foliage voxel far representation; base colour x Tint x per-instance shade (canopy self-shadow / crown variety).')
    (ROOT / 'reports/canopy_trees_v1_assets.json').write_text(json.dumps(out, indent=1))
    unreal.log(f"TRUTHTRACKS_CANOPY_V1_DONE meshes={len(out['meshes'])} failures={len(out['failures'])}")


main()
