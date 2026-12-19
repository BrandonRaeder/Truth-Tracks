"""MIT. UE (commandlet) check: load every regional trees v1 mesh (RegionalV1 sources + CanopyV1 copies + olive) and record
bounds, Nanite settings, triangle count and the material -> parent chain. Writes reports/regional_trees_v1_ue_verify.json
(read by tools/run_regional_trees_v1.py --species-table for the native height / crown diameter)."""
import json
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
A = unreal.EditorAssetLibrary
SOURCES = {f'{sp}_{v}': f'/Game/Vegetation/RegionalV1/{sp}/SM_{sp}_{v}' for sp in ('cypress', 'stone_pine', 'eucalyptus') for v in 'abcd'}
SOURCES.update({f'olive_{v}': f'/Game/Vegetation/BiomeV1/olive/SM_olive_{v}' for v in 'abcd'})


def chain(m):
    out = []
    while m is not None:
        out.append(m.get_path_name())
        m = m.get_editor_property('parent') if isinstance(m, unreal.MaterialInstance) else None
    return out


def info(path):
    mesh = A.load_asset(path)
    assert isinstance(mesh, unreal.StaticMesh), path
    b = mesh.get_bounds()
    ns = mesh.get_editor_property('nanite_settings')
    root_mats = [chain(s.material_interface)[-1] for s in mesh.get_editor_property('static_materials')]
    voxels = [bool(A.load_asset(r.split('.')[0]).get_editor_property('used_with_voxels')) for r in root_mats]
    try:
        tris = unreal.EditorStaticMeshLibrary.get_number_triangles(mesh, 0) if hasattr(unreal, 'EditorStaticMeshLibrary') else None
    except Exception:
        tris = None
    return dict(mesh=mesh.get_path_name(), bounds_min_m=[(b.origin.x - b.box_extent.x) / 100, (b.origin.y - b.box_extent.y) / 100, (b.origin.z - b.box_extent.z) / 100],
                bounds_max_m=[(b.origin.x + b.box_extent.x) / 100, (b.origin.y + b.box_extent.y) / 100, (b.origin.z + b.box_extent.z) / 100],
                height_m=round((b.origin.z + b.box_extent.z) / 100, 3), crown_diameter_m=round(2 * max(b.box_extent.x, b.box_extent.y) / 100, 3),
                nanite_enabled=bool(ns.enabled), shape_preservation=str(ns.shape_preservation), triangles_lod0=tris,
                materials=[chain(s.material_interface) for s in mesh.get_editor_property('static_materials')], root_used_with_voxels=voxels)


def main():
    out = dict(proxies={}, failures=[])
    for key, src in SOURCES.items():
        try:
            n = src.rsplit('/', 1)[1]
            rec = dict(source=info(src), canopy=info(f'/Game/Vegetation/CanopyV1/{n}_CV1'))
            c = rec['canopy']
            rec['ok'] = (c['nanite_enabled'] and 'VOXELIZE' in c['shape_preservation'].upper() and all(c['root_used_with_voxels'])
                         and all('/CanopyV1/' in m[0] and '_CV1' in m[-1] for m in c['materials']) and c['height_m'] > 1)
            out['proxies'][key] = rec
            unreal.log(f"TRUTHTRACKS_REGIONAL_VERIFY {key} ok={rec['ok']} h={c['height_m']} d={c['crown_diameter_m']} {c['shape_preservation']} tris={c['triangles_lod0']}")
        except Exception:
            out['failures'].append(dict(key=key, error=traceback.format_exc()))
            unreal.log_error('TRUTHTRACKS_REGIONAL_VERIFY_FAILED ' + key + ' ' + traceback.format_exc())
    (ROOT / 'reports/regional_trees_v1_ue_verify.json').write_text(json.dumps(out, indent=1))
    unreal.log(f"TRUTHTRACKS_REGIONAL_VERIFY_DONE ok={sum(r['ok'] for r in out['proxies'].values())}/{len(SOURCES)} failures={len(out['failures'])}")


main()
