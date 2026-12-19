"""MIT. Blender (headless) export / preview of the rolling stock v1 parts (tools/rolling_stock_v1.py geometry).

    blender -b --factory-startup --disable-autoexec --python tools/rolling_stock_v1_blender.py -- export <out_dir> [part ...]
    blender -b --factory-startup --disable-autoexec --python tools/rolling_stock_v1_blender.py -- preview <png> <part> [<part> ...]

export: one FBX per part (SM_RS_<part>.fbx), metres, Z up, same axes as tools/infrastructure_kit_v1_blender.py (local +X
forward, +Y left in Blender = ENU-local). Material slots keep the rolling stock slot names (body, door, roof, under ...).
UV0 = box projection in metres, UV1 = (local x, local z), UV2 = (local y, zone) for the M_RS_Master livery / grime maths.
preview: assembles each car body with its running gear / pantographs / end gear (tools/rolling_stock_v1.attachments) in a
row and renders an Eevee still with plain slot colours (geometry review only; the UE materials are richer).
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

ARGS = sys.argv[sys.argv.index('--') + 1:]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rolling_stock_v1 as R  # noqa: E402

COLS = {'body': (.6, .62, .64), 'door': (.5, .52, .55), 'roof': (.3, .3, .31), 'under': (.05, .05, .05), 'frame': (.015, .015, .015),
        'gap': (.005, .005, .005), 'window': (.03, .04, .05), 'lamp_head': (1, 1, .9), 'lamp_tail': (.6, .02, .02), 'metal': (.25, .25, .26),
        'wheel': (.3, .28, .26), 'sign': (.02, .02, .02), 'grille': (.2, .2, .21), 'freight': (.25, .08, .05), 'container': (.05, .2, .45),
        'yellow': (.8, .6, .02), 'load': (.03, .03, .03)}


def mesh_object(name, m, mats=None):
    bm = bmesh.new()
    uv0 = bm.loops.layers.uv.new('UVMap'); uv1 = bm.loops.layers.uv.new('UV1'); uv2 = bm.loops.layers.uv.new('UV2')
    zl = bm.faces.layers.int.new('zone')
    vs = [bm.verts.new(v) for v in m.v]
    used = []
    for f, s, z in zip(m.f, m.s, m.zn):
        if s not in used:
            used.append(s)
        try:
            face = bm.faces.new([vs[i] for i in f])
        except ValueError:
            continue
        face.material_index = used.index(s)
        face[zl] = z
    bm.normal_update()
    for face in bm.faces:
        n = face.normal; zone = face[zl] if zl else 0
        for l in face.loops:
            co = l.vert.co
            if abs(n.z) >= max(abs(n.x), abs(n.y)):
                l[uv0].uv = (co.x, co.y)
            elif abs(n.x) >= abs(n.y):
                l[uv0].uv = (co.y, co.z)
            else:
                l[uv0].uv = (co.x, co.z)
            l[uv1].uv = (co.x, co.z)
            l[uv2].uv = (co.y, float(zone))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    for s in used:
        mat = bpy.data.materials.get(s) or bpy.data.materials.new(s)
        if mats is not None and s in COLS and not mat.get('_c'):
            mat['_c'] = 1; mat.use_nodes = True
            b = mat.node_tree.nodes.get('Principled BSDF')
            b.inputs['Base Color'].default_value = (*COLS[s], 1)
            b.inputs['Roughness'].default_value = .08 if s == 'window' else (.35 if s in ('body', 'door', 'freight') else .6)
            if s in ('metal', 'wheel'):
                b.inputs['Metallic'].default_value = .8
            if s in ('lamp_head', 'lamp_tail'):
                b.inputs['Emission Color'].default_value = (*COLS[s], 1); b.inputs['Emission Strength'].default_value = 5.
        me.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = True
    try:
        bpy.context.view_layer.objects.active = ob; ob.select_set(True)
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(30))
        ob.select_set(False)
    except Exception:
        pass
    return ob, used


def export(out, names):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for name in names:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        m, _ = R.build(name)
        ob, used = mesh_object('SM_RS_' + name, m)
        bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
        bpy.ops.export_scene.fbx(filepath=str(out / f'SM_RS_{name}.fbx'), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                                 apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                                 use_mesh_modifiers=True, add_leaf_bones=False, bake_anim=False, path_mode='STRIP', embed_textures=False)
        print(f'RS_PART {name} slots={used} tris={m.triangles()}', flush=True)
    print('RS_EXPORT_DONE', len(names), flush=True)


def place(name, M, mats):
    m, _ = R.build(name)
    ob, _ = mesh_object(name, m, mats)
    ob.matrix_world = M
    return ob


def preview(png, names, view='34'):
    import numpy as np
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; mats = {}
    x = 0.; rng = np.random.default_rng(1)
    for k, name in enumerate(names):
        flip = name.endswith('!'); name = name.rstrip('!')
        mt = R.meta(name)
        x -= mt['pitch'] / 2 if k else 0
        car = Matrix.Translation((x, 0, 0)) @ (Matrix.Rotation(math.pi, 4, 'Z') if flip else Matrix.Identity(4))
        place(name, car, mats)
        att = R.attachments(name, rng, 'contact_line', name.endswith('_na') or 'hood' in name or name in R.FREIGHT, 1.435, flipped=flip,
                            load=R.containers_for(name, rng, True) if name in ('rs_well', 'rs_flat', 'rs_flat_bulkhead', 'rs_coal', 'rs_gondola') else None)
        for a in att:
            q = a['q']; qq = Quaternion((q[3], q[0], q[1], q[2]))
            px, py, pz = a['p']
            if a['mode'] in (1, 2):
                px = -px if flip else px
                L = Matrix.Translation((x + px, py, pz)) @ Matrix.Diagonal((*a['s'], 1.))
            else:
                L = car @ Matrix.Translation((px, py, pz)) @ qq.to_matrix().to_4x4() @ Matrix.Diagonal((*a['s'], 1.))
            place(a['part'], L, mats)
        x -= mt['pitch'] / 2
    total = -x
    # ground + rails
    bpy.ops.mesh.primitive_plane_add(size=1, location=(-total / 2, 0, -.18)); g = bpy.context.object; g.scale = (total + 80, 60, 1)
    gm = bpy.data.materials.new('ground'); gm.use_nodes = True; gm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.18, .16, .13, 1)
    g.data.materials.append(gm)
    for y in (-.75, .75):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-total / 2, y, -.08)); r = bpy.context.object; r.scale = (total + 80, .07, .16)
    cam = bpy.data.cameras.new('cam'); co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co)
    if view == 'side':
        co.location = (-total / 2, -total * .55 - 6, 2.0); tgt = Vector((-total / 2, 0, 2.0)); cam.lens = 35
    elif view == 'front':
        h0 = R.meta(names[0].rstrip('!'))['hl']
        co.location = (h0 + 9, -6.5, 1.8); tgt = Vector((h0 - 3, 0, 2.0)); cam.lens = 30
    elif view == 'top':
        co.location = (-total / 2 + 30, -120, 90); tgt = Vector((-total / 2, 0, 2.0)); cam.lens = 50
    elif view == 'low':
        co.location = (-6, -5.5, 1.0); tgt = Vector((-12, 0, 1.2)); cam.lens = 24
    elif view == 'rear':
        co.location = (-total - 14, -9, 2.2); tgt = Vector((-total, 0, 1.9)); cam.lens = 35
    else:
        co.location = (16, -16, 3.5); tgt = Vector((-6, 0, 2.0)); cam.lens = 32
    co.rotation_euler = (tgt - co.location).to_track_quat('-Z', 'Y').to_euler(); sc.camera = co
    sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 4.; so = bpy.data.objects.new('sun', sun); sc.collection.objects.link(so)
    so.rotation_euler = (math.radians(50), math.radians(10), math.radians(-35))
    world = bpy.data.worlds.new('w'); sc.world = world; world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (.45, .55, .7, 1); world.node_tree.nodes['Background'].inputs['Strength'].default_value = .8
    sc.render.engine = 'BLENDER_EEVEE'; sc.render.resolution_x = 1600; sc.render.resolution_y = 900
    try:
        sc.view_settings.view_transform = 'AgX'
    except Exception:
        pass
    sc.render.filepath = png; bpy.ops.render.render(write_still=True)
    print('RS_PREVIEW', png, flush=True)


if ARGS[0] == 'export':
    export(ARGS[1], ARGS[2:] or R.part_names())
elif ARGS[0] == 'preview':
    view = '34'
    rest = ARGS[2:]
    if rest and rest[0].startswith('view='):
        view = rest[0][5:]; rest = rest[1:]
    preview(ARGS[1], rest, view)
