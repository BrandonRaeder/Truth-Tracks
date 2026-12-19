"""MIT. UE entry: import the port v1 meshes (Saved/AssetStaging/port_v1/SM_PORT_*.fbx, tools/port_v1_blender.py) into
/Game/PortV1 and bind the existing industrial v1 material instances by slot role (main / trim / steel / dark / rubber /
lamp / glass -> /Game/IndustrialV1/MI_IND_*). Nothing under /Game/IndustrialV1 is modified.

Run via tools/run_author_port_v1.py (inside tools/ue_lock.py). Writes data/assets/port_v1/port_assets_v1.json.
"""
import hashlib
import json
import os
import traceback

import unreal

ASSETS = unreal.EditorAssetLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
BASE = '/Game/PortV1'
PROJ = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
SRC = os.path.join(PROJ, 'Saved/AssetStaging/port_v1')
SLOTS = {'main': 'MI_IND_Main', 'trim': 'MI_IND_Trim', 'steel': 'MI_IND_Steel', 'dark': 'MI_IND_Dark', 'rubber': 'MI_IND_Rubber',
         'lamp': 'MI_IND_Lamp', 'glass': 'MI_IND_Glass'}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


try:
    if not ASSETS.does_directory_exist(BASE):
        ASSETS.make_directory(BASE)
    mi = {}
    for k, v in SLOTS.items():
        m = ASSETS.load_asset(f'/Game/IndustrialV1/{v}')
        assert m, 'missing industrial material ' + v
        mi[k] = m
    rows = {}
    for f in sorted(os.listdir(SRC)):
        if not (f.startswith('SM_PORT_') and f.endswith('.fbx')):
            continue
        name = f[:-4]; short = name[8:]; path = f'{BASE}/{name}'
        if ASSETS.does_asset_exist(path):
            ASSETS.delete_asset(path)
        task = unreal.AssetImportTask(); task.filename = os.path.join(SRC, f); task.destination_path = BASE
        task.destination_name = name; task.automated = True; task.save = True; task.replace_existing = True
        opt = unreal.FbxImportUI(); opt.import_mesh = True; opt.import_materials = False; opt.import_textures = False
        opt.import_as_skeletal = False; opt.static_mesh_import_data.combine_meshes = True
        opt.static_mesh_import_data.generate_lightmap_u_vs = False; opt.static_mesh_import_data.auto_generate_collision = False
        opt.static_mesh_import_data.set_editor_property('normal_import_method', unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
        task.options = opt; TOOLS.import_asset_tasks([task])
        mesh = ASSETS.load_asset(path); assert mesh, 'import failed ' + name
        slots = []
        for i, sm in enumerate(mesh.static_materials):
            sn = str(sm.material_slot_name).split('.')[0]
            key = next((k for k in mi if sn == k or sn.startswith(k)), None)
            slots.append(key or sn)
            if key:
                mesh.set_material(i, mi[key])
            else:
                unreal.log_warning(f'TRUTHTRACKS_PORT_UNBOUND_SLOT {short} {sn}')
        ns = mesh.get_editor_property('nanite_settings'); ns.set_editor_property('enabled', True); mesh.set_editor_property('nanite_settings', ns)
        assert ASSETS.save_loaded_asset(mesh)
        b = mesh.get_bounding_box()
        rows[short] = dict(mesh=f'{path}.{name}', slots=slots, nanite=True, fbx_sha256=sha(os.path.join(SRC, f)),
                           bounds_cm=[[b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z]])
        unreal.log(f'TRUTHTRACKS_PORT_MESH {short} slots={slots} min={b.min} max={b.max}')
    out = os.path.join(PROJ, 'data/assets/port_v1/port_assets_v1.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(dict(schema='truthtracks_port_assets_v1', generator='tools/port_v1_blender.py', author='tools/author_port_v1.py',
                       license='Original procedural meshes (MIT / CC0-equivalent); materials are the /Game/IndustrialV1 instances.',
                       meshes=rows), fh, indent=1)
    unreal.log('TRUTHTRACKS_PORT_V1_AUTHORED %d' % len(rows))
except Exception:
    unreal.log_error('TRUTHTRACKS_PORT_V1_FAILED ' + traceback.format_exc())
