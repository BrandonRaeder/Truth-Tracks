"""MIT. Blender (headless) export of the infrastructure v1 kit (tools/infrastructure_kit_v1.py geometry) to FBX.

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec \
        --python tools/infrastructure_kit_v1_blender.py -- Saved/AssetStaging/infrastructure_v1

One FBX per part (SM_INF_<part>.fbx), metres, Z up, same export axes as tools/street_furniture_v1_blender.py (local +X
forward, +Y left in Blender = ENU-local). The primary slot of each part is exported as material "main" (the native
role material replaces it); other slots keep their names (galv, ceramic, lens, glass, trim, ...).
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy

ARGS = sys.argv[sys.argv.index('--') + 1:]
OUT = Path(ARGS[0]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import infrastructure_kit_v1 as K  # noqa: E402


def export(name):
    m = K.build(name)
    primary = K.PRIMARY.get(name)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bm = bmesh.new(); uv = bm.loops.layers.uv.new('UVMap')
    vs = [bm.verts.new(v) for v in m.v]
    used = []
    for f, s in zip(m.f, m.s):
        slot = 'main' if (s == primary or (primary is None and s == m.s[0])) else s
        if slot not in used:
            used.append(slot)
        try:
            face = bm.faces.new([vs[i] for i in f])
        except ValueError:
            continue
        face.material_index = used.index(slot)
    bm.normal_update()
    for face in bm.faces:
        n = face.normal
        for l in face.loops:
            co = l.vert.co
            if abs(n.z) >= max(abs(n.x), abs(n.y)):
                l[uv].uv = (co.x, co.y)
            elif abs(n.x) >= abs(n.y):
                l[uv].uv = (co.y, co.z)
            else:
                l[uv].uv = (co.x, co.z)
    me = bpy.data.meshes.new('SM_INF_' + name)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new('SM_INF_' + name, me); bpy.context.collection.objects.link(ob)
    for s in used:
        me.materials.append(bpy.data.materials.get(s) or bpy.data.materials.new(s))
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
    except Exception:
        bpy.ops.object.shade_flat()
    bpy.ops.export_scene.fbx(filepath=str(OUT / f'SM_INF_{name}.fbx'), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                             apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                             use_mesh_modifiers=True, add_leaf_bones=False, bake_anim=False, path_mode='STRIP', embed_textures=False)
    print(f'INF_KIT {name} slots={used} tris={m.triangles()}', flush=True)


for name in K.KIT:
    export(name)
print('INF_KIT_DONE', len(K.KIT), flush=True)
