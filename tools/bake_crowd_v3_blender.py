"""MIT. Crowd v3 assets: one rigged mesh per (body, outfit) + a vertex-animation-texture (VAT) atlas of every walk/idle/sit
pose, so the runtime blends poses on the GPU (no pose-mesh snapping, true per-vertex motion vectors via the previous-frame
WPO path) while keeping one Nanite instanced component per outfit. Also bakes CC0 seating props (bench, cafe chair, table).

Run (CPU only; MakeHuman CC0 data from tools/fetch_makehuman_cc0.py, detail atlas from tools/crowd_skin_atlas_v3.py):
  "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec \
      --python tools/bake_crowd_v3_blender.py -- [--phases 32] [--ratio 0.5] [--bodies fa,ma] [--preview]

Topology: each outfit mesh (tools/bake_crowd_v2_blender.py bodies/garments + the MakeHuman UV atlas in UV0) is decimated ONCE
in the rest pose, then deformed by the 19-bone crowd rig for every pose, so all poses share vertices. UV1 holds the vertex's
VAT texel (column, row-in-frame) as integers.
VAT atlas (OpenEXR half float, 2048 wide): texel (i % 2048, (outfit * NF + frame) * R + i // 2048) holds
  P: vertex offset from the reference pose (idle_stand), UE local centimetres (x fwd, y right, z up)
  N: vertex normal (UE local), xyz
Frames per outfit (NF): walk_slow_00..NN, walk_brisk_00..NN, idle_<5 kinds>, idle_sit.
Output: Saved/AssetStaging/crowd_v3/{<body>_<outfit>.fbx, T_CrowdV3_VAT_P.exr, T_CrowdV3_VAT_N.exr, props/*.fbx, bake_manifest.json}
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import crowd_gait  # noqa: E402
import makehuman_macro as mh  # noqa: E402
import bake_crowd_v2_blender as v2  # noqa: E402  (bodies, garments, rig, posing; its main() only runs as a script)

OUT = ROOT / 'Saved/AssetStaging/crowd_v3'
VAT_W = 2048
ROLES = v2.ROLES


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    out = dict(phases=32, ratio=.5, bodies=list(v2.BODIES), preview=False, props_only=False)
    i = 0
    while i < len(argv):
        k = argv[i]
        if k == '--phases': out['phases'] = int(argv[i + 1]); i += 2
        elif k == '--ratio': out['ratio'] = float(argv[i + 1]); i += 2
        elif k == '--bodies': out['bodies'] = argv[i + 1].split(','); i += 2
        elif k == '--preview': out['preview'] = True; i += 1
        elif k == '--props-only': out['props_only'] = True; i += 1
        else: raise SystemExit('unknown arg ' + k)
    return out


def build_outfit_mesh_uv(body, okey, o):
    """v2 outfit geometry (roles, hair/jacket/coat shells, skirts) + per-corner MakeHuman UVs (UV0)."""
    P, N, W = body.P, body.N, body.W
    UV, FUV = mh.base_uv()
    verts = []; vmap = {}; vweights = []; faces = []; mats = []; fuv = []
    def vid(i, layer=0, offset=0.):
        key = (i, layer)
        if key not in vmap:
            vmap[key] = len(verts); verts.append(tuple(P[i] + N[i] * offset)); vweights.append(W[i])
        return vmap[key]
    vert_vt = {}
    roles_face = []
    for f, fu, g in zip(body.faces, FUV, body.groups):
        if g == 'body':
            rs = [body.role(i, o) for i in f]
            role = max(set(rs), key=lambda r: (rs.count(r), r != 'Skin'))
            faces.append([vid(i) for i in f]); mats.append(ROLES.index(role)); fuv.append([tuple(UV[t]) for t in fu]); roles_face.append((f, fu, role))
            for i, t in zip(f, fu): vert_vt.setdefault(i, tuple(UV[t]))
        elif g in ('helper-l-eye', 'helper-r-eye'):
            faces.append([vid(i) for i in f]); mats.append(ROLES.index('Eye')); fuv.append([tuple(UV[t]) for t in fu])
    k = body.k
    hair_off = (.011 if o['hair'] == 'short' else .016) * k
    for f, fu, role in roles_face:
        if all(body.hair_vertex(i, o['hair']) for i in f):
            faces.append([vid(i, 1, hair_off) for i in f]); mats.append(ROLES.index('Hair')); fuv.append([tuple(UV[t]) for t in fu])
    if o['hair'] == 'long':
        rim = {}
        for f, fu, role in roles_face:
            inside = [body.hair_vertex(i, 'long') for i in f]
            if any(inside) and not all(inside):
                for i, ok in zip(f, inside):
                    if ok and P[i, 0] < body.head_centre[0] - .01 * k: rim[i] = True
        rim_ids = sorted(rim, key=lambda i: math.atan2(P[i, 1], -(P[i, 0] - body.head_centre[0])))
        z_end = body.rest['shoulder_z'] - .02 * k
        base_idx = []
        for i in rim_ids:
            top = P[i] + N[i] * hair_off; col = [top]
            for s in range(1, 6):
                t = s / 5; z = top[2] + (z_end - top[2]) * t
                radial = np.array([top[0] - body.head_centre[0], top[1], 0.]); rn = np.linalg.norm(radial) or 1
                xy = np.array([body.head_centre[0], 0.]) + radial[:2] / rn * (1 + .25 * t) * rn
                col.append(np.array([xy[0] - .02 * k * t, xy[1], z]))
            ids = []
            for s, p in enumerate(col):
                ids.append(len(verts)); verts.append(tuple(p))
                vweights.append(W[i] if s == 0 else ({'head': .5, 'neck': .5} if s < 3 else {'neck': .5, 'spine': .5}))
            base_idx.append(ids)
        for a in range(len(base_idx) - 1):
            A, B = base_idx[a], base_idx[a + 1]
            if np.linalg.norm(P[rim_ids[a]] - P[rim_ids[a + 1]]) > .05 * k: continue
            ua, ub = vert_vt.get(rim_ids[a], (0., 0.)), vert_vt.get(rim_ids[a + 1], (0., 0.))
            for s in range(len(A) - 1):
                faces.append([A[s], A[s + 1], B[s + 1], B[s]]); mats.append(ROLES.index('Hair')); fuv.append([ua, ua, ub, ub])
    if o.get('outer'):
        off = (.013 if o['outer'] == 'jacket' else .018) * k
        hem = body.z_belt - (.13 if o['outer'] == 'jacket' else .05) * k
        for f, fu, role in roles_face:
            ok = True
            for i in f:
                d = body.dom[i]; z = P[i, 2]; side = 'left' if d.endswith('left') else 'right'
                if d in ('head', 'hand_left', 'hand_right') or d.startswith('foot') or d.startswith('shin'): ok = False; break
                if d == 'neck' and z > body.rest['neck_z'] - .01 * k: ok = False; break
                if d.startswith('forearm') and body.along(i, 'elbow_' + side, 'hand_' + side) > .95: ok = False; break
                if (d.startswith('thigh') or d == 'pelvis') and z < hem: ok = False; break
            if ok: faces.append([vid(i, 2, off) for i in f]); mats.append(ROLES.index('Outer')); fuv.append([tuple(UV[t]) for t in fu])
    skirt = None
    if o['bottom'] in ('skirt', 'dress'): skirt = ('Bottom' if o['bottom'] == 'skirt' else 'Top', body.z_belt + .02 * k, body.z_knee - (.0 if o['bottom'] == 'skirt' else .06) * k, .004 * k)
    if o.get('outer') == 'coat': skirt = ('Outer', body.z_belt, body.z_knee - .04 * k, .022 * k)
    if skirt:
        role, ztop, zbot, off = skirt
        sk = [(f, fu) for f, fu, g in zip(body.faces, FUV, body.groups) if g == 'helper-skirt']
        SN = v2.vertex_normals(P, [f for f, _ in sk])
        for f, fu in sk:
            zs = P[f, 2]
            if zs.min() < zbot or zs.max() > ztop: continue
            ids = []
            for i in f:
                key = (i, 3)
                if key not in vmap: vmap[key] = len(verts); verts.append(tuple(P[i] + SN[i] * off)); vweights.append(W[i])
                ids.append(vmap[key])
            faces.append(ids); mats.append(ROLES.index(role)); fuv.append([tuple(UV[t]) for t in fu])
    mesh = bpy.data.meshes.new(f'Crowd3_{body.key}_{okey}')
    mesh.from_pydata(verts, [], faces)
    for r in ROLES: mesh.materials.append(bpy.data.materials.get(r) or bpy.data.materials.new(r))
    uvl = mesh.uv_layers.new(name='UVMap')
    for poly, m, uvs in zip(mesh.polygons, mats, fuv):
        poly.material_index = m
        for li, uv in zip(poly.loop_indices, uvs): uvl.data[li].uv = uv
    mesh.validate(); mesh.update()
    obj = bpy.data.objects.new(mesh.name, mesh); bpy.context.collection.objects.link(obj)
    groups = {}
    for vi, w in enumerate(vweights):
        for bname, val in w.items():
            if bname not in groups: groups[bname] = obj.vertex_groups.new(name=bname)
            groups[bname].add([vi], val, 'REPLACE')
    return obj


def decimate(obj, ratio):
    bpy.ops.object.select_all(action='DESELECT'); obj.select_set(True); bpy.context.view_layer.objects.active = obj
    if ratio < 1:
        dec = obj.modifiers.new('Decimate', 'DECIMATE'); dec.ratio = ratio; dec.use_collapse_triangulate = True; dec.use_symmetry = True; dec.symmetry_axis = 'Y'
        bpy.ops.object.modifier_apply(modifier=dec.name)
    for p in obj.data.polygons: p.use_smooth = True
    # Weights must survive the collapse (interpolated deform-vertex data).
    weighted = sum(1 for v in obj.data.vertices if len(v.groups))
    assert weighted > .98 * len(obj.data.vertices), ('decimation lost vertex weights', weighted, len(obj.data.vertices))


def evaluate(obj):
    dg = bpy.context.evaluated_depsgraph_get(); ev = obj.evaluated_get(dg); me = ev.to_mesh()
    n = len(me.vertices); P = np.zeros(n * 3, np.float32); Nn = np.zeros(n * 3, np.float32)
    me.vertices.foreach_get('co', P); me.vertex_normals.foreach_get('vector', Nn)
    ev.to_mesh_clear()
    return P.reshape(-1, 3), Nn.reshape(-1, 3)


def export_reference(obj, path):
    dg = bpy.context.evaluated_depsgraph_get()
    data = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    assert len(data.vertices) == len(obj.data.vertices)
    vat = data.uv_layers.new(name='VAT')
    vi = np.zeros(len(data.loops), np.int64); data.loops.foreach_get('vertex_index', vi)
    uv = np.column_stack(((vi % VAT_W).astype(np.float32), (vi // VAT_W).astype(np.float32))).ravel()
    vat.data.foreach_set('uv', uv)
    baked = bpy.data.objects.new(path.stem, data); bpy.context.collection.objects.link(baked)
    bpy.ops.object.select_all(action='DESELECT'); baked.select_set(True); bpy.context.view_layer.objects.active = baked
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                             apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                             path_mode='STRIP', use_mesh_modifiers=False, add_leaf_bones=False, bake_anim=False)
    tris = sum(len(p.vertices) - 2 for p in data.polygons)
    bpy.data.objects.remove(baked); bpy.data.meshes.remove(data)
    return tris


def write_exr(arr, path):
    """arr: (H, W, 4) float32, row 0 = top of the image (UE V=0)."""
    H, W, _ = arr.shape
    img = bpy.data.images.new(path.stem, W, H, alpha=True, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(np.ascontiguousarray(arr[::-1]).ravel())
    scene = bpy.context.scene; s = scene.render.image_settings
    s.file_format = 'OPEN_EXR'; s.color_mode = 'RGBA'; s.color_depth = '16'; s.exr_codec = 'ZIP'
    img.save_render(str(path), scene=scene)
    bpy.data.images.remove(img)
    # Read back: the stored half floats must equal the data (no colour transform).
    chk = bpy.data.images.load(str(path)); chk.colorspace_settings.name = 'Non-Color'
    back = np.zeros(H * W * 4, np.float32); chk.pixels.foreach_get(back); back = back.reshape(H, W, 4)[::-1]
    err = float(np.abs(back[..., :3] - arr[..., :3]).max()); bpy.data.images.remove(chk)
    tol = float(np.abs(arr[..., :3]).max()) * 1.5e-3 + 1e-3
    assert err <= tol, (path, err, tol)
    return err


# ------------------------------------------------------------------------------------------------ props (original CC0)
def props():
    def obj_from(name, build):
        bm = bmesh.new(); build(bm)
        me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
        for r in ('Accessory', 'Trim'): me.materials.append(bpy.data.materials.get(r) or bpy.data.materials.new(r))
        o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); return o
    def box(bm, c, s, mat, rot_y=0.):
        geo = bmesh.ops.create_cube(bm, size=1.)
        for v in geo['verts']:
            x, y, z = v.co.x * s[0], v.co.y * s[1], v.co.z * s[2]
            if rot_y: x, z = x * math.cos(rot_y) + z * math.sin(rot_y), -x * math.sin(rot_y) + z * math.cos(rot_y)
            v.co.x, v.co.y, v.co.z = x + c[0], y + c[1], z + c[2]
        for f in bm.faces:
            if all(v in geo['verts'] for v in f.verts): f.material_index = mat
    def bench(bm):  # 1.7 m park bench: slatted seat (top 0.45 m) and backrest on two cast frames; +x = front
        for i in range(4): box(bm, (.165 - i * .11, 0, .435), (.09, 1.7, .03), 0)
        for i in range(2): box(bm, (-.255 - i * .02, 0, .62 + i * .14), (.03, 1.7, .1), 0, rot_y=math.radians(-12))
        for y in (-.72, .72):
            box(bm, (.17, y, .21), (.05, .05, .42), 1); box(bm, (-.2, y, .42), (.05, .05, .84), 1, rot_y=math.radians(-6))
            box(bm, (0, y, .41), (.46, .05, .04), 1); box(bm, (0, y, .06), (.44, .04, .03), 1)
    def chair(bm):  # cafe chair, seat top 0.45 m, backrest behind (-x)
        box(bm, (0, 0, .435), (.42, .42, .03), 0)
        for x in (-.18, .18):
            for y in (-.18, .18): box(bm, (x, y, .21), (.03, .03, .42), 1)
        for y in (-.18, .18): box(bm, (-.2, y, .66), (.025, .025, .44), 1, rot_y=math.radians(-8))
        box(bm, (-.22, 0, .78), (.025, .4, .12), 0, rot_y=math.radians(-8))
    def table(bm):  # small round cafe table, top 0.74 m
        geo = bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=.33, radius2=.33, depth=.03)
        for v in geo['verts']: v.co.z += .725
        for f in bm.faces: f.material_index = 0
        geo = bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=.03, radius2=.03, depth=.7)
        for v in geo['verts']: v.co.z += .36
        geo2 = bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=.22, radius2=.18, depth=.03)
        for v in geo2['verts']: v.co.z += .015
        for f in bm.faces:
            if all(v in geo['verts'] or v in geo2['verts'] for v in f.verts): f.material_index = 1
    out = {}
    for name, build, info in (('bench', bench, dict(seats_y_m=[-.5, 0., .5], seat_top_m=.45, footprint_m=[.62, 1.76], note='+x front; sitters face +x at x=0')),
                              ('cafe_chair', chair, dict(seats_y_m=[0.], seat_top_m=.45, footprint_m=[.46, .46], note='+x front')),
                              ('cafe_table', table, dict(seats_y_m=[], seat_top_m=None, footprint_m=[.66, .66], note='round top 0.74 m'))):
        o = obj_from(name, build); path = OUT / 'props' / (name + '.fbx'); path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
        bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={'MESH'}, apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS',
                                 axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', path_mode='STRIP', use_mesh_modifiers=False, bake_anim=False)
        out[name] = dict(file=path.relative_to(ROOT).as_posix(), sha256=sha(path), triangles=sum(len(p.vertices) - 2 for p in o.data.polygons), **info)
    return out


def preview(objs, path):
    """Cycles CPU contact sheet with the detail atlas applied (Skin/Eye/Hair) to check faces and hands."""
    atlas = bpy.data.images.load(str(OUT / 'T_CrowdV3_Detail.png')); atlas.colorspace_settings.name = 'Non-Color'
    cols = {'Top': (.35, .1, .08), 'Bottom': (.06, .08, .2), 'Skin': (.45, .28, .19), 'Hair': (.05, .03, .02), 'Shoes': (.03, .03, .03), 'Outer': (.3, .25, .17), 'Eye': (.08, .05, .02)}
    for name, c in cols.items():
        m = bpy.data.materials.get(name); nt = m.node_tree; bsdf = nt.nodes['Principled BSDF']
        if name not in ('Skin', 'Eye', 'Hair'): bsdf.inputs['Base Color'].default_value = (*c, 1); continue
        tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = atlas
        sep = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(tex.outputs['Color'], sep.inputs['Color'])
        def mul(a, b):
            n = nt.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = 'MULTIPLY'; n.inputs['Factor'].default_value = 1.
            for s, v in ((6, a), (7, b)):
                if isinstance(v, tuple): n.inputs[s].default_value = (*v, 1)
                else: nt.links.new(v, n.inputs[s])
            return n.outputs[2]
        def mix(f, a, b):
            n = nt.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; nt.links.new(f, n.inputs['Factor'])
            for s, v in ((6, a), (7, b)):
                if isinstance(v, tuple): n.inputs[s].default_value = (*v, 1)
                else: nt.links.new(v, n.inputs[s])
            return n.outputs[2]
        two = nt.nodes.new('ShaderNodeMath'); two.operation = 'MULTIPLY'; two.inputs[1].default_value = 2.; nt.links.new(sep.outputs['Red'], two.inputs[0])
        if name == 'Skin':
            col = mul(c, two.outputs[0]); col = mix(sep.outputs['Green'], col, (c[0] * 1.1, c[1] * .55, c[2] * .5)); col = mix(sep.outputs['Blue'], col, cols['Hair'])
        elif name == 'Eye':
            col = mix(sep.outputs['Green'], (.75, .72, .68), c); col = mix(sep.outputs['Blue'], col, (.01, .01, .01))
        else:
            col = mul(cols['Hair'], two.outputs[0])
        nt.links.new(col, bsdf.inputs['Base Color'])
    st = bpy.context.scene.render.image_settings; st.file_format = 'PNG'; st.color_depth = '8'; st.color_mode = 'RGB'
    v2.render_preview(objs, path)


def main():
    a = args(); t0 = time.time()
    assert not bpy.context.preferences.filepaths.use_scripts_auto_execute
    bpy.ops.wm.read_factory_settings(use_empty=True)
    OUT.mkdir(parents=True, exist_ok=True)
    prop_records = props()
    if a['props_only']:
        m = json.loads((OUT / 'bake_manifest.json').read_text()); m['props'] = prop_records
        (OUT / 'bake_manifest.json').write_text(json.dumps(m, indent=1) + '\n'); print('CROWD3_PROPS_DONE'); return
    V0, faces, groups = mh.base()
    v2.WEIGHTS = mh.crowd_weights(len(V0))
    v2.BODY_MASK = np.zeros(len(V0), bool)
    for f, g in zip(faces, groups):
        if g == 'body': v2.BODY_MASK[f] = True
    poses = []
    for name, L in v2.STRIDES.items():
        for i in range(a['phases']): poses.append((f'walk_{name}_{i:02d}', 'walk', name, i / a['phases'], None))
    for kind in crowd_gait.IDLE_NAMES: poses.append((f'idle_{kind}', 'idle', None, None, kind))
    poses.append(('idle_sit', 'sit', None, None, 'sit'))
    NF = len(poses); ref_index = [p[0] for p in poses].index('idle_stand')
    outfits = []; bodies_out = {}; previews = []
    data_P = []; data_N = []
    for bkey in a['bodies']:
        spec = v2.BODIES[bkey]; body = v2.Body(bkey, spec); rig = v2.make_rig(body)
        stride = {n: round(L * body.k, 4) for n, L in v2.STRIDES.items()}
        binfo = dict(sex=spec['sex'], age=spec['age'], macro=dict(zip(('gender', 'age', 'muscle', 'weight'), spec['macro'])),
                     stature_m=round(body.height, 4), strides_m=stride, rest=body.rest, leg_scale=round(body.k, 4),
                     seat_contact_m=round(crowd_gait.SEAT_HEIGHT_M * body.k, 4),
                     head_radius_m=round(body.head_radius, 4), back_depth_m=round(body.back_depth, 4), hip_half_width_m=round(body.hip_half_width, 4),
                     outfits={}, frames={}, frames_hold={})
        def pose_of(kind, sname, ph, idle, hold):
            if kind == 'walk': return crowd_gait.walk_pose(ph, stride[sname], rest=body.rest, hold=hold)
            if kind == 'sit': return crowd_gait.sit_pose(rest=body.rest, hold=hold)
            return crowd_gait.idle_pose(idle, rest=body.rest, hold=hold)
        for okey, o in spec['outfits'].items():
            obj = build_outfit_mesh_uv(body, okey, o); decimate(obj, a['ratio'])
            mod = obj.modifiers.new('Armature', 'ARMATURE'); mod.object = rig; obj.parent = rig
            Ps = []; Ns = []; hold = o.get('hold'); fr_key = 'frames_hold' if hold else 'frames'
            for pn, kind, sname, ph, idle in poses:
                v2.set_pose(rig, body, pose_of(kind, sname, ph, idle, hold))
                P, Nn = evaluate(obj); Ps.append(P); Ns.append(Nn)
                binfo[fr_key].setdefault(pn, v2.frames(rig, body))
            v2.set_pose(rig, body, pose_of('idle', None, None, 'stand', hold))
            path = OUT / f'{bkey}_{okey}.fbx'; tris = export_reference(obj, path)
            if a['preview'] and okey == list(spec['outfits'])[0]:
                for pi in (8, NF - 1, ref_index):
                    pn, kind, sname, ph, idle = poses[pi]; v2.set_pose(rig, body, pose_of(kind, sname, ph, idle, hold))
                    previews.append(v2.snapshot(obj, f'prev_{bkey}_{okey}_{pi}', (len(previews) * .62 - 4, 0, 0), math.radians(-90) if pi == 8 else 0.))
            ref = Ps[ref_index]
            off = np.stack([(p - ref) for p in Ps]); nrm = np.stack(Ns)
            outfits.append(dict(body=bkey, outfit=okey, index=len(outfits), vertices=int(ref.shape[0]), triangles=tris, file=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                                max_offset_m=round(float(np.abs(off).max()), 4)))
            data_P.append(off); data_N.append(nrm)
            binfo['outfits'][okey] = dict(o)
            print('CROWD3_BAKE_OUTFIT', bkey, okey, ref.shape[0], round(time.time() - t0, 1), flush=True)
            obj.hide_render = True; obj.hide_set(True)
        bodies_out[bkey] = binfo
    R = max(1, math.ceil(max(o['vertices'] for o in outfits) / VAT_W)); H = len(outfits) * NF * R
    assert H <= 16384, ('VAT atlas too tall', H)
    texP = np.zeros((H, VAT_W, 4), np.float32); texN = np.zeros((H, VAT_W, 4), np.float32); texP[..., 3] = 1; texN[..., 3] = 1
    for o, off, nrm in zip(outfits, data_P, data_N):
        nv = off.shape[1]; cols = np.arange(nv) % VAT_W; rows = np.arange(nv) // VAT_W
        for f in range(NF):
            r = (o['index'] * NF + f) * R + rows
            texP[r, cols, 0] = off[f, :, 0] * 100; texP[r, cols, 1] = -off[f, :, 1] * 100; texP[r, cols, 2] = off[f, :, 2] * 100
            texN[r, cols, 0] = nrm[f, :, 0]; texN[r, cols, 1] = -nrm[f, :, 1]; texN[r, cols, 2] = nrm[f, :, 2]
        o['row_base'] = o['index'] * NF * R
    errP = write_exr(texP, OUT / 'T_CrowdV3_VAT_P.exr'); errN = write_exr(texN, OUT / 'T_CrowdV3_VAT_N.exr')
    if a['preview']: preview(previews, OUT / 'preview_v3.png')
    atlas = json.loads((OUT / 'detail_atlas.json').read_text())
    src = json.loads((ROOT / 'data/assets/crowd_v2/makehuman_sources.json').read_text())
    manifest = dict(schema_version=1, model='crowd_vat_v3',
                    generator=dict(file='tools/bake_crowd_v3_blender.py', sha256=sha(Path(__file__))),
                    garments=dict(file='tools/bake_crowd_v2_blender.py', sha256=sha(ROOT / 'tools/bake_crowd_v2_blender.py')),
                    gait=dict(file='tools/crowd_gait.py', sha256=sha(ROOT / 'tools/crowd_gait.py')),
                    macro=dict(file='tools/makehuman_macro.py', sha256=sha(ROOT / 'tools/makehuman_macro.py')),
                    source=dict(title='MakeHuman base mesh, UV atlas, macro targets, default skeleton weights', license='CC0-1.0', repository=src['source'], commit=src['commit'],
                                files_manifest='data/assets/crowd_v2/makehuman_sources.json'),
                    garments_license='CC0-1.0 (original procedural geometry, this repository)', detail_atlas=atlas,
                    phases=a['phases'], strides_m_reference=v2.STRIDES, idle=list(crowd_gait.IDLE_NAMES), sit='idle_sit', frames=[p[0] for p in poses],
                    frames_per_outfit=NF, reference_frame=ref_index, decimate_ratio=a['ratio'], roles=list(ROLES),
                    vat=dict(width=VAT_W, height=H, rows_per_frame=R, position=dict(file=(OUT / 'T_CrowdV3_VAT_P.exr').relative_to(ROOT).as_posix(), sha256=sha(OUT / 'T_CrowdV3_VAT_P.exr'), max_roundtrip_error=errP,
                             encoding='offset from reference frame, UE local cm'), normal=dict(file=(OUT / 'T_CrowdV3_VAT_N.exr').relative_to(ROOT).as_posix(), sha256=sha(OUT / 'T_CrowdV3_VAT_N.exr'), max_roundtrip_error=errN),
                             texel='column = vertex % width, row = row_base(outfit) + frame * rows_per_frame + vertex // width; UV1 = (column, vertex // width)'),
                    axes='Mesh: UE local cm (x forward, y right, z up), soles at z=0; bake frames below: metres +x forward, +y left, +z up',
                    frames_format='head/chest/pelvis: [px,py,pz, fx,fy,fz, ux,uy,uz]; hand_right: [head xyz, tail xyz] (bake frame, metres)',
                    bodies=bodies_out, outfits=outfits, props=prop_records, elapsed_s=round(time.time() - t0, 1))
    (OUT / 'bake_manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    print('CROWD3_BAKE_DONE', len(outfits), 'outfits', NF, 'frames', 'R', R, 'H', H, round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
