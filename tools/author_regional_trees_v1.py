"""MIT. UE (commandlet) authoring of CanopyV1 Nanite Foliage copies for the regional trees v1 + BiomeV1 olive.

For each source mesh (RegionalV1 cypress / stone pine / eucalyptus a-d, BiomeV1 olive a-d) a copy
/Game/Vegetation/CanopyV1/SM_<name>_CV1 is made with the same treatment as tools/author_canopy_trees_v1.py:
  * Nanite enabled, shape preservation = Voxelize (Nanite Foliage),
  * material instance copies /Game/Vegetation/CanopyV1/Materials/MI_<x>_CV1 reparented to the EXISTING CanopyV1
    masters M_VegMasked_CV1 / M_VegOpaque_CV1 (copies of the BiomeV1 masters that already carry the canopy v1 shade term
    Tint x PerInstanceCustomData[3] and the canopy v2 in-crown extinction / PerInstanceCustomData[4..6] crown colour).
    The masters are only loaded, never modified, so whatever the canopy-trees owner authors on them applies here too.
Idempotent: existing copies are loaded and re-pointed, not duplicated again.
Writes reports/regional_trees_v1_canopy_assets.json.
"""
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
A = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
DST = '/Game/Vegetation/CanopyV1'
MASTER_COPY = {'M_VegMasked': f'{DST}/Materials/M_VegMasked_CV1', 'M_VegOpaque': f'{DST}/Materials/M_VegOpaque_CV1'}
MESHES = [f'/Game/Vegetation/RegionalV1/{sp}/SM_{sp}_{v}' for sp in ('cypress', 'stone_pine', 'eucalyptus') for v in 'abcd'] + \
         [f'/Game/Vegetation/BiomeV1/olive/SM_olive_{v}' for v in 'abcd']


def name_of(path):
    return path.rsplit('/', 1)[1].split('.')[0]


def root_parent(mi):
    p = mi.get_editor_property('parent')
    while isinstance(p, unreal.MaterialInstance):
        p = p.get_editor_property('parent')
    return p


def material_copy(src, records):
    assert isinstance(src, unreal.MaterialInstanceConstant), 'expected a BiomeV1-style material instance: ' + src.get_path_name()
    root = name_of(root_parent(src).get_path_name())
    assert root in MASTER_COPY, f'unexpected master {root} for {src.get_path_name()}'
    master = A.load_asset(MASTER_COPY[root])
    assert master, MASTER_COPY[root] + ' missing (run tools/author_canopy_trees_v1.py first)'
    p = src.get_path_name().split('.')[0]
    dst = f'{DST}/Materials/{name_of(p)}_CV1'
    mi = A.load_asset(dst) if A.does_asset_exist(dst) else A.duplicate_asset(p, dst)
    MEL.set_material_instance_parent(mi, master)
    assert A.save_loaded_asset(mi)
    records.append(dict(source=p, material=dst, parent=master.get_path_name()))
    return mi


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
                if src is None or src.get_path_name().startswith(DST):
                    continue
                sp = src.get_path_name()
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
                                      materials=[s.material_interface.get_path_name() for s in mesh.get_editor_property('static_materials')]))
            unreal.log('TRUTHTRACKS_REGIONAL_CV1_MESH ' + dst)
        except Exception:
            out['failures'].append(dict(mesh=path, error=traceback.format_exc()))
            unreal.log_error('TRUTHTRACKS_REGIONAL_CV1_FAILED ' + path + ' ' + traceback.format_exc())
    (ROOT / 'reports/regional_trees_v1_canopy_assets.json').write_text(json.dumps(out, indent=1))
    unreal.log(f"TRUTHTRACKS_REGIONAL_CV1_DONE meshes={len(out['meshes'])} failures={len(out['failures'])}")


main()
