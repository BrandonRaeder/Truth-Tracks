"""MIT. Blender (headless) generator for traffic v2 signal-head meshes (original work, no external assets).

    blender -b --factory-startup --python tools/signal_heads_v2_blender.py -- <out_dir>

Writes three FBX files (metres, X = lens normal / facing, Z up, origin at the head centre; same export axes as
tools/vehicles_v2_blender.py):
  SM_SignalHeadV2.fbx      3-section 300 mm vehicle head: rounded housing + open-bottom visors (slot 0 housing)
  SM_SignalBackplateV2.fbx backplate with a separate 50 mm border ring (slot 0 plate, slot 1 border)
  SM_SignalLensV2.fbx      domed 290 mm lens disc facing +X (one per aspect; lit natively per state)
Dimensions follow common 300 mm three-aspect heads (housing ~0.36 x 1.06 m, visor ~0.25 m); horizontal heads are the
same mesh rolled 90 deg natively.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy

OUT = Path(sys.argv[sys.argv.index('--') + 1])
OUT.mkdir(parents=True, exist_ok=True)
ASPECT = 0.36       # aspect spacing (m)


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def obj_from_bm(bm, name, mats):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    for m in mats:
        mat = bpy.data.materials.get(m) or bpy.data.materials.new(m); me.materials.append(mat)
    return ob


def export(ob, name):
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
    bpy.ops.object.shade_smooth()
    bpy.ops.export_scene.fbx(filepath=str(OUT / f'{name}.fbx'), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                             apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                             use_mesh_modifiers=True, add_leaf_bones=False, bake_anim=False, path_mode='STRIP', embed_textures=False)


def head():
    clear()
    bm = bmesh.new()
    # housing: box x in [-0.26, 0], y +-0.18, z +-0.53
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = -0.13 + v.co.x * 0.26; v.co.y *= 0.36; v.co.z *= 1.06
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.03, segments=3, affect='EDGES')
    # visors: upper 3/4 of a cylinder shell in front of each aspect
    for k in (-1, 0, 1):
        zc = k * ASPECT
        seg = 20                                      # open at the bottom (-45..225 deg around the lens axis)
        verts = []
        for i in range(seg + 1):
            a = math.radians(-45 + 270 * i / seg)
            y, z = math.cos(a), math.sin(a)
            row = [bm.verts.new((x, r * y, zc + r * z)) for x, r in ((0.0, 0.165), (0.24, 0.165), (0.24, 0.155), (0.0, 0.155))]
            verts.append(row)
        for i in range(seg):
            a, b = verts[i], verts[i + 1]
            for j in range(4):
                bm.faces.new((a[j], b[j], b[(j + 1) % 4], a[(j + 1) % 4]))
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    export(obj_from_bm(bm, 'SM_SignalHeadV2', ['Housing']), 'SM_SignalHeadV2')


def backplate():
    clear()
    bm = bmesh.new()
    W, H, B, T = 0.64, 1.34, 0.05, 0.015
    x0 = -0.275

    def quad_box(y0, y1, z0, z1, xa, xb, mat):
        vs = [bm.verts.new((x, y, z)) for x in (xa, xb) for y in (y0, y1) for z in (z0, z1)]
        idx = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        for f in idx:
            face = bm.faces.new([vs[i] for i in f]); face.material_index = mat
    # plate with a rectangular hole for the housing (four bars), border ring in front
    hy, hz = 0.19, 0.545
    for y0, y1, z0, z1 in ((-W / 2, -hy, -H / 2, H / 2), (hy, W / 2, -H / 2, H / 2), (-hy, hy, hz, H / 2), (-hy, hy, -H / 2, -hz)):
        quad_box(y0, y1, z0, z1, x0 - T, x0, 0)
    for y0, y1, z0, z1 in ((-W / 2, -W / 2 + B, -H / 2, H / 2), (W / 2 - B, W / 2, -H / 2, H / 2),
                           (-W / 2 + B, W / 2 - B, H / 2 - B, H / 2), (-W / 2 + B, W / 2 - B, -H / 2, -H / 2 + B)):
        quad_box(y0, y1, z0, z1, x0, x0 + 0.004, 1)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    export(obj_from_bm(bm, 'SM_SignalBackplateV2', ['Backplate', 'Border']), 'SM_SignalBackplateV2')


def lens():
    clear()
    bm = bmesh.new()
    seg, rings, R, dome = 32, 5, 0.145, 0.025
    centre = bm.verts.new((dome, 0, 0))
    prev = [centre] * seg
    for r in range(1, rings + 1):
        f = r / rings
        x = dome * (1 - f * f)
        cur = [bm.verts.new((x, R * f * math.cos(2 * math.pi * i / seg), R * f * math.sin(2 * math.pi * i / seg))) for i in range(seg)]
        for i in range(seg):
            j = (i + 1) % seg
            if r == 1:
                bm.faces.new((centre, cur[i], cur[j]))
            else:
                bm.faces.new((prev[i], cur[i], cur[j], prev[j]))
        prev = cur
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    for fc in bm.faces:            # all faces must face +X
        fc.normal_update()
        if fc.normal.x < 0:
            fc.normal_flip()
    export(obj_from_bm(bm, 'SM_SignalLensV2', ['Lens']), 'SM_SignalLensV2')


head(); backplate(); lens()
print('TT_SIGNAL_HEADS_V2_OK')
