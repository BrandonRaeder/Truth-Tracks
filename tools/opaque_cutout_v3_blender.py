"""MIT. Blender side of opaque vegetation v3 (alpha cutout -> geometry; driven by tools/opaque_cutout_v3.py).

  dump  -- <source.fbx> <out.npz>                 mesh of the (single) imported object: local vertices, triangulated
                                                  corners (vertex index, uv, split normal), material slot per triangle
  build -- <source.fbx> <in.npz> <out.fbx>        re-imports the source (same object transform / axes / slots), replaces
                                                  its mesh with the cut geometry from <in.npz>, exports FBX (export
                                                  settings of tools/prepare_asset_blender.py)
Run: blender --factory-startup --background --disable-autoexec --python tools/opaque_cutout_v3_blender.py -- <mode> ...
"""
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:]


def load(src):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=src)
    obs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    assert len(obs) == 1, [o.name for o in obs]
    return obs[0]


def dump(src, out):
    ob = load(src); me = ob.data
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    tl = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('loops', tl)
    tv = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('vertices', tv)
    mat = np.empty(n, np.int32); me.loop_triangles.foreach_get('material_index', mat)
    V = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', V)
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get('uv', uv)
    nrm = np.empty(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get('vector', nrm)
    uv = uv.reshape(-1, 2); nrm = nrm.reshape(-1, 3)
    np.savez_compressed(out, V=V.reshape(-1, 3), T=tv.reshape(-1, 3), UV=uv[tl].reshape(-1, 3, 2), N=nrm[tl].reshape(-1, 3, 3), M=mat,
                        slots=np.array([m.name if m else '' for m in me.materials]), matrix=np.array(ob.matrix_world, np.float64))
    print('TT_CUT_DUMP', ob.name, n, len(me.vertices))


def build(src, inp, out):
    ob = load(src); me = ob.data
    d = np.load(inp)
    V, T, UV, N, M = d['V'], d['T'], d['UV'], d['N'], d['M']
    new = bpy.data.meshes.new(me.name + '_cut')
    new.from_pydata(V.tolist(), [], T.tolist())
    for m in me.materials:
        new.materials.append(m)
    new.polygons.foreach_set('material_index', M.astype(np.int32))
    new.polygons.foreach_set('use_smooth', np.ones(len(T), bool))
    layer = new.uv_layers.new(name=me.uv_layers.active.name)
    layer.data.foreach_set('uv', UV.reshape(-1).astype(np.float32))
    new.validate(clean_customdata=False)
    assert len(new.polygons) == len(T), (len(new.polygons), len(T))  # validate() must not drop faces (corner data order)
    new.normals_split_custom_set(N.reshape(-1, 3).tolist())
    ob.data = new
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
    bpy.context.scene.unit_settings.system = 'METRIC'; bpy.context.scene.unit_settings.scale_length = 1
    bpy.ops.export_scene.fbx(filepath=out, use_selection=True, object_types={'MESH'}, apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS',
                             axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False, path_mode='STRIP')
    print('TT_CUT_BUILD', ob.name, len(T), len(V))


if argv[0] == 'dump':
    dump(argv[1], argv[2])
else:
    build(argv[1], argv[2], argv[3])
