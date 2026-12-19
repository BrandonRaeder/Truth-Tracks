"""MIT. Blender half of tools/aircraft_gear_v1.py: underside height profiles of prepared aircraft bodies.

blender -b --factory-startup -P tools/aircraft_gear_v1_blender.py -- job.json out.json
job: {models: {id: {fbx, bounds_flu_m, stations_y: [..]}}}. For every model the Body FBX is imported, checked against the
catalogue FLU bounds (axis convention), and rays are cast straight up from 100 m below at every requested lateral
station y (FLU, +left) every 5 cm along x: first hit z (underside) or null.
"""
import json
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

job_path, out_path = sys.argv[sys.argv.index('--') + 1:][:2]
job = json.load(open(job_path))
out = {}
for mid, m in job['models'].items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=m['fbx'])
    objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    dg = bpy.context.evaluated_depsgraph_get()
    verts, polys = [], []
    for o in objs:
        me = o.evaluated_get(dg).to_mesh(); base = len(verts)
        verts += [o.matrix_world @ v.co for v in me.vertices]
        polys += [[base + i for i in p.vertices] for p in me.polygons]
    lo = [min(v[i] for v in verts) for i in range(3)]; hi = [max(v[i] for v in verts) for i in range(3)]
    exp = m['bounds_flu_m']
    err = max(abs(lo[i] - exp[0][i]) for i in range(3)) + max(abs(hi[i] - exp[1][i]) for i in range(3))
    flip = False
    if err > .05:   # Unreal-style Y right: mirror Y
        verts = [Vector((v.x, -v.y, v.z)) for v in verts]; flip = True
        lo = [min(v[i] for v in verts) for i in range(3)]; hi = [max(v[i] for v in verts) for i in range(3)]
        err = max(abs(lo[i] - exp[0][i]) for i in range(3)) + max(abs(hi[i] - exp[1][i]) for i in range(3))
    bvh = BVHTree.FromPolygons(verts, polys)
    prof = {}
    n = int((hi[0] - lo[0]) / .05) + 1
    for y in m['stations_y']:
        row = []
        for k in range(n):
            x = lo[0] + k * .05
            hit = bvh.ray_cast(Vector((x, y, lo[2] - 100)), Vector((0, 0, 1)), 400)
            row.append(None if hit[0] is None else round(hit[0].z, 4))
        prof[str(y)] = row
    out[mid] = dict(bounds_check_error_m=err, y_flipped=flip, x0=lo[0], dx=.05, lo=lo, hi=hi, profiles=prof)
    print('GEAR_PROFILE', mid, round(err, 4), flip)
json.dump(out, open(out_path, 'w'))
