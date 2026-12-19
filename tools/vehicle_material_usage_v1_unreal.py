"""MIT. UE entry (run by tools/check_vehicle_material_usage_v1.py inside ue_lock): vehicle material usage flags.

Every material reachable from a runtime ground-vehicle catalog row (body + wheel static-mesh slots, paint templates) must
carry the usage flags the renderer needs in -game, where missing flags cannot be set on the fly ("missing usage flag
InstancedStaticMeshes! Default Material will be used in game"): vehicles are drawn as static-mesh components AND as
(H)ISM instances (street furniture parked two-wheelers, any catalog mesh reused by an instanced layer).

TT_VEHICLE_USAGE_MODE=check (default) only reads; =fix sets the base-material usage on the root UMaterial (and clears an
instance override that disables it), recompiles and saves, then checks. Report: TT_VEHICLE_USAGE_REPORT (json).
"""
import json
import os
import traceback
from pathlib import Path

import unreal

ROOT = Path(unreal.Paths.project_dir()).resolve()
assets = unreal.EditorAssetLibrary
edit = unreal.MaterialEditingLibrary
CATALOGS = [ROOT / 'data/assets/vehicles/ground_catalog_v3.json']
REQUIRED = [('InstancedStaticMeshes', unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)]


def catalog_materials():
    """{material path: [row ids]} for every body/wheel slot material and paint template of every catalog row."""
    out, meshes = {}, {}
    for cat in CATALOGS:
        for rid, row in json.loads(cat.read_text(encoding='utf-8'))['models'].items():
            for path in [row.get('mesh_path')] + [w.get('mesh_path') for w in row.get('wheels') or []]:
                if path:
                    meshes.setdefault(path, set()).add(rid)
            for slot in row.get('paint_slots') or []:
                for key in ('template', 'source_material'):
                    if slot.get(key):
                        out.setdefault(slot[key], set()).add(rid)
    missing_meshes = []
    for path, rids in meshes.items():
        mesh = unreal.load_asset(path)
        if not mesh:
            missing_meshes.append(path); continue
        for s in mesh.get_editor_property('static_materials'):
            mat = s.get_editor_property('material_interface')
            if mat:
                out.setdefault(mat.get_path_name(), set()).update(rids)
    return out, missing_meshes


def root_material(mat):
    m = mat
    for _ in range(16):
        if isinstance(m, unreal.Material):
            return m
        m = m.get_editor_property('parent') if m else None
    return None


def fix(paths):
    roots, overrides = {}, []
    for path in paths:
        mat = unreal.load_asset(path)
        if not mat:
            continue
        for name, usage in REQUIRED:
            if edit.has_material_usage(mat, usage):
                continue
            base = root_material(mat)
            if base and not edit.has_material_usage(base, usage):
                roots.setdefault(base.get_path_name(), base)
            if isinstance(mat, unreal.MaterialInstanceConstant):
                overrides.append((mat, usage))
    for path, base in roots.items():
        for name, usage in REQUIRED:
            edit.set_base_material_usage(base, usage, True)
        edit.recompile_material(base)
        assert assets.save_loaded_asset(base, only_if_is_dirty=False), path
        unreal.log(f'TT_VEHICLE_USAGE_FIXED base {path}')
    for mi, usage in overrides:
        if not edit.has_material_usage(mi, usage):   # still off after the parent fix: an instance override disables it
            edit.set_material_usage_override(mi, usage, True, True)
            edit.update_material_instance(mi)
            assert assets.save_loaded_asset(mi, only_if_is_dirty=False), mi.get_path_name()
            unreal.log(f'TT_VEHICLE_USAGE_FIXED override {mi.get_path_name()}')
    return sorted(roots)


def main():
    mode = os.environ.get('TT_VEHICLE_USAGE_MODE', 'check')
    report_path = Path(os.environ.get('TT_VEHICLE_USAGE_REPORT', str(ROOT / 'Saved/vehicle_material_usage_v1.json')))
    mats, missing_meshes = catalog_materials()
    fixed = fix(sorted(mats)) if mode == 'fix' else []
    failures, missing = [], []
    for path in sorted(mats):
        mat = unreal.load_asset(path)
        if not mat:
            missing.append(path); continue
        lacking = [n for n, u in REQUIRED if not edit.has_material_usage(mat, u)]
        if lacking:
            failures.append(dict(material=path, rows=sorted(mats[path]), missing_usage=lacking))
    report = dict(schema='truthtracks_vehicle_material_usage_v1', mode=mode, catalogs=[c.relative_to(ROOT).as_posix() for c in CATALOGS],
                  required_usage=[n for n, _ in REQUIRED], materials_checked=len(mats), fixed_base_materials=fixed,
                  missing_meshes=missing_meshes, missing_materials=missing, failures=failures,
                  passed=not failures and not missing and not missing_meshes)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1) + '\n')
    unreal.log(f'TT_VEHICLE_USAGE_DONE passed={report["passed"]} checked={len(mats)} failures={len(failures)}')


try:
    main()
except Exception:
    unreal.log_error('TT_VEHICLE_USAGE_FAILED ' + traceback.format_exc())
