"""MIT. Wildlife v3 source preparation (Blender, headless, CPU): third-party CC0 / CC-BY animal meshes -> one decimated, re-UV'd
mesh per model with baked PBR textures, ready for tools/wildlife_v3_fit.py (rig fit) and tools/bake_wildlife_v3_blender.py (VAT).

Per model key of data/assets/wildlife_v3/sources_v3.json (source fetched by tools/fetch_sketchfab.py into data/assets/sketchfab_v1/<uid>):
  1. import the glTF, armatures to their rest pose, drop helper / excluded objects, join every mesh in world space (high-poly copy);
  2. orient (source up / forward axes -> +z / +x; mirrored transforms are undone, normals recomputed outside), centre x / y on the
     bounding box, ground (min z = 0);
  3. low-poly copy: merge coincident vertices, collapse-decimate until the UV-split vertex count fits the model budget, smart UV
     project;
  4. bake (Cycles, selected to active) base colour (diffuse colour pass) and a tangent-space normal map from the high-poly copy;
  5. write Saved/AssetStaging/wildlife_v3/src/<key>/: lo.npz (P loop-split vertices in metres, F, UV (v up), weld ids, source
     normals), albedo.png (sRGB), normal.png (linear, OpenGL +Y), prep.json, check.png (normalised side / front / top render).

Run: "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec \
         --python tools/prepare_wildlife_v3_blender.py -- [--models sheep,cattle]
"""
import glob
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'data/assets/wildlife_v3/sources_v3.json'
SRC = ROOT / 'data/assets/sketchfab_v1'
OUT = ROOT / 'Saved/AssetStaging/wildlife_v3/src'
DROP_DEFAULT = r'(?i)icosphere|saddle|bridle|rein|harness|horseshoe|collar|leash|tongue|teeth|tooth|gum|ground|plane|base|stand|pedestal|shadow'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    cfg = json.loads(CFG.read_text())['models']
    out = dict(models=[k for k in cfg if cfg[k].get('enabled', True)])
    i = 0
    while i < len(argv):
        if argv[i] == '--models': out['models'] = [s for s in argv[i + 1].split(',') if s]; i += 2
        else: raise SystemExit('unknown arg ' + argv[i])
    return out, cfg


AX = {'+x': (1, 0, 0), '-x': (-1, 0, 0), '+y': (0, 1, 0), '-y': (0, -1, 0), '+z': (0, 0, 1), '-z': (0, 0, -1)}


def orient_matrix(up, fwd):
    """Rotation taking source up -> +z and source forward -> +x."""
    u = mathutils.Vector(AX[up]); f = mathutils.Vector(AX[fwd]); l = u.cross(f)  # left = up x forward
    M = mathutils.Matrix((f, l, u))  # rows: new x, y, z expressed in source axes
    assert abs(M.determinant() - 1) < 1e-6, (up, fwd)
    return M.to_4x4()


# ------------------------------------------------------------------------------------------------ import + join
def import_source(c):
    d = SRC / c['uid']
    files = glob.glob(str(d / 'extracted/**/*.gltf'), recursive=True) + glob.glob(str(d / '*.glb'))
    assert files, ('source not fetched', c['uid'])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=files[0])
    for o in bpy.data.objects:
        if o.type == 'ARMATURE':
            o.data.pose_position = 'REST'
            if o.animation_data: o.animation_data.action = None
    bpy.context.view_layer.update()
    drop = re.compile(c.get('drop', DROP_DEFAULT))
    keep_mats = c.get('drop_materials')
    dg = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new(); mats = []; dropped = []
    for o in [o for o in bpy.data.objects if o.type == 'MESH']:
        names = [o.name] + [m.name for m in o.data.materials if m]
        if any(drop.search(n) for n in names[:1]) or (o.data.materials and all(m and drop.search(m.name) for m in o.data.materials)):
            dropped.append(o.name); continue
        e = o.evaluated_get(dg); me = e.to_mesh()
        me.transform(e.matrix_world)
        if e.matrix_world.determinant() < 0: me.flip_normals()
        off = len(mats)
        for s in o.material_slots: mats.append(s.material)  # originals (the evaluated mesh lists evaluated copies)
        if not o.material_slots: mats.append(None)
        tmp = bmesh.new(); tmp.from_mesh(me)
        for f in tmp.faces: f.material_index += off
        if keep_mats:
            rm = [f for f in tmp.faces if mats[f.material_index] and re.search(keep_mats, mats[f.material_index].name)]
            bmesh.ops.delete(tmp, geom=rm, context='FACES')
        me2 = bpy.data.meshes.new('tmp'); tmp.to_mesh(me2); tmp.free()
        bm.from_mesh(me2); bpy.data.meshes.remove(me2)
        e.to_mesh_clear()
    me = bpy.data.meshes.new('HI'); bm.to_mesh(me); bm.free()
    for m in mats: me.materials.append(m)
    hi = bpy.data.objects.new('HI', me); bpy.context.collection.objects.link(hi)
    for o in list(bpy.data.objects):  # unlink (not delete) the imported hierarchy: deleting armatures under evaluated meshes crashes 5.0
        if o is not hi:
            for col in list(o.users_collection): col.objects.unlink(o)
    bpy.context.view_layer.update()
    return hi, dropped


def normalise(hi, c):
    me = hi.data
    me.transform(orient_matrix(c['up'], c['forward']))
    P = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get('co', P); P = P.reshape(-1, 3)
    yaw = 0.
    if c.get('body', 'quadruped') in ('quadruped', 'bird_ground') and c.get('auto_yaw', True):
        # trunk band principal axis -> x (sources standing at an angle); the configured forward picks the sign (|yaw| <= 90 deg)
        z0, z1 = P[:, 2].min(), P[:, 2].max(); band = P[(P[:, 2] > z0 + .4 * (z1 - z0)) & (P[:, 2] < z0 + .7 * (z1 - z0)), :2]
        if len(band) > 50:
            ev_, evec = np.linalg.eigh(np.cov((band - band.mean(0)).T))
            ax_ = evec[:, np.argmax(ev_)]; yaw = math.atan2(ax_[1], ax_[0])
            if yaw > math.pi / 2: yaw -= math.pi
            if yaw < -math.pi / 2: yaw += math.pi
            me.transform(mathutils.Matrix.Rotation(-yaw, 4, 'Z'))
            me.vertices.foreach_get('co', P.ravel())
    P = P.reshape(-1, 3)
    lo, hi_ = P.min(0), P.max(0)
    me.transform(mathutils.Matrix.Translation((-(lo[0] + hi_[0]) / 2, -(lo[1] + hi_[1]) / 2, -lo[2])))
    me.update()
    return dict(source_bbox_m=[[round(float(x), 4) for x in lo], [round(float(x), 4) for x in hi_]], auto_yaw_deg=round(math.degrees(yaw), 2))


# ------------------------------------------------------------------------------------------------ low poly + UV
def split_count(me):
    """Number of unique (vertex, uv) pairs = VAT vertex count after UV-seam splitting."""
    uv = np.zeros(len(me.loops) * 2); me.uv_layers.active.data.foreach_get('uv', uv)
    vi = np.zeros(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', vi)
    key = np.column_stack((vi, np.round(uv.reshape(-1, 2) * 65536)))
    return len(np.unique(key, axis=0))


def make_lo(hi, budget):
    def build(ratio):
        lo = hi.copy(); lo.data = hi.data.copy(); lo.name = 'LO'; bpy.context.collection.objects.link(lo)
        bm = bmesh.new(); bm.from_mesh(lo.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5 * max(lo.dimensions))
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.to_mesh(lo.data); bm.free()
        for nm_ in [u.name for u in lo.data.uv_layers if not u.name.startswith(".")]:
            if nm_ in lo.data.uv_layers: lo.data.uv_layers.remove(lo.data.uv_layers[nm_])
        if ratio < 1:
            md = lo.modifiers.new('dec', 'DECIMATE'); md.decimate_type = 'COLLAPSE'; md.ratio = ratio; md.use_collapse_triangulate = True
            bpy.context.view_layer.objects.active = lo
            bpy.ops.object.select_all(action='DESELECT'); lo.select_set(True)
            bpy.ops.object.modifier_apply(modifier='dec')
        lo.data.uv_layers.new(name='bake')
        bpy.ops.object.select_all(action='DESELECT'); lo.select_set(True); bpy.context.view_layer.objects.active = lo
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.004, area_weight=.6, correct_aspect=True, scale_to_bounds=False)
        bpy.ops.uv.select_all(action='SELECT')
        try: bpy.ops.uv.pack_islands(rotate=True, margin=.004, shape_method='CONCAVE')
        except TypeError: bpy.ops.uv.pack_islands(rotate=True, margin=.004)
        bpy.ops.object.mode_set(mode='OBJECT')
        return lo
    nf = len(hi.data.polygons); tris = sum(len(p.vertices) - 2 for p in hi.data.polygons)
    ratio = min(1., budget * 1.25 / max(tris, 1))
    for it in range(12):
        lo = build(ratio)
        n = split_count(lo.data)
        print('WILDLIFE_V3_LO', 'ratio', round(ratio, 4), 'tris', len(lo.data.polygons), 'split_verts', n, 'budget', budget, flush=True)
        if n <= budget * .97: return lo, dict(decimate_ratio=round(ratio, 5), source_tris=int(tris), source_faces=int(nf))
        me = lo.data; bpy.data.objects.remove(lo); bpy.data.meshes.remove(me)
        ratio *= (budget * .92 / n)
    raise RuntimeError('cannot reach the vertex budget')


# ------------------------------------------------------------------------------------------------ bake
def bake(hi, lo, res, kind, path, ext):
    img = bpy.data.images.new(path.stem, res, res, alpha=False, float_buffer=(kind == 'NORMAL'))
    img.colorspace_settings.name = 'sRGB' if kind == 'DIFFUSE' else 'Non-Color'
    mat = bpy.data.materials.get('LOBAKE') or bpy.data.materials.new('LOBAKE')
    mat.use_nodes = True; nt = mat.node_tree
    for n in [n for n in nt.nodes if n.bl_idname == 'ShaderNodeTexImage']: nt.nodes.remove(n)
    tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = img; nt.nodes.active = tx
    lo.data.materials.clear(); lo.data.materials.append(mat)
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 4
    bk = sc.render.bake; bk.use_selected_to_active = True; bk.cage_extrusion = ext; bk.max_ray_distance = ext * 4; bk.margin = 16
    bk.margin_type = 'EXTEND'
    bpy.ops.object.select_all(action='DESELECT'); hi.select_set(True); lo.select_set(True); bpy.context.view_layer.objects.active = lo
    if kind == 'DIFFUSE':
        bk.use_pass_direct = False; bk.use_pass_indirect = False; bk.use_pass_color = True
        bpy.ops.object.bake(type='DIFFUSE', pass_filter={'COLOR'}, use_selected_to_active=True, cage_extrusion=ext, max_ray_distance=ext * 4, margin=16)
    elif kind == 'EMIT':
        bpy.ops.object.bake(type='EMIT', use_selected_to_active=True, cage_extrusion=ext, max_ray_distance=ext * 4, margin=16)
    else:
        bpy.ops.object.bake(type='NORMAL', normal_space='TANGENT', use_selected_to_active=True, cage_extrusion=ext, max_ray_distance=ext * 4, margin=16)
    px = np.zeros(res * res * 4, np.float32); img.pixels.foreach_get(px)
    arr = px.reshape(res, res, 4)[::-1].copy()  # row 0 = top
    img.filepath_raw = str(path); img.file_format = 'PNG'
    if kind == 'NORMAL':  # store 8-bit linear
        img8 = bpy.data.images.new(path.stem + '_8', res, res, alpha=False); img8.colorspace_settings.name = 'Non-Color'
        img8.pixels.foreach_set(px); img8.filepath_raw = str(path); img8.file_format = 'PNG'; img8.save(); bpy.data.images.remove(img8)
    else:
        img.save()
    bpy.data.images.remove(img)
    return arr


def alpha_materials(hi):
    """Swap the high-poly materials for copies that emit their opacity (glTF alpha: image alpha, or the BSDF alpha value) for an EMIT
    bake. Returns the original materials (restore afterwards) and whether any material has a textured alpha (hair / feather cards)."""
    orig = list(hi.data.materials); used = False
    for i, m in enumerate(orig):
        a = bpy.data.materials.new(f'ALPHA_{i}'); a.use_nodes = True; nt = a.node_tree
        for n in list(nt.nodes): nt.nodes.remove(n)
        out = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission'); em.inputs['Strength'].default_value = 1.
        nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
        val = 1.
        b = next((n for n in m.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None) if m and m.node_tree else None
        if b is not None:
            link = next((l for l in m.node_tree.links if l.to_node == b and l.to_socket.name == 'Alpha'), None)
            src = None
            if link is not None:  # upstream image (direct or through math / mix nodes)
                todo = [link.from_node]; seen = set()
                while todo and src is None:
                    n_ = todo.pop(0)
                    if n_.name in seen: continue
                    seen.add(n_.name)
                    if n_.bl_idname == 'ShaderNodeTexImage': src = n_
                    else: todo += [l.from_node for l in m.node_tree.links if l.to_node == n_]
            if src is not None and src.image is not None:
                tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = src.image
                nt.links.new(tx.outputs['Alpha'], em.inputs['Color']); used = True
            else:
                val = float(b.inputs['Alpha'].default_value)
        em.inputs['Color'].default_value = (val, val, val, 1)
        hi.data.materials[i] = a
    return orig, used


def fix_hi_materials(hi):
    """Bake the glTF base colour without alpha blending: alpha-clipped parts (eyelashes, feather cards) keep their colour where alpha >= .5."""
    for m in hi.data.materials:
        if not m or not m.use_nodes: continue
        b = next((n for n in m.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
        if not b:  # unlit glTF (KHR_materials_unlit: emission of the image) -> a principled BSDF with that image as base colour
            nt = m.node_tree; tx = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeTexImage' and n.image), None)
            out = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputMaterial'), None)
            if tx is None or out is None: continue
            b = nt.nodes.new('ShaderNodeBsdfPrincipled'); nt.links.new(tx.outputs['Color'], b.inputs['Base Color'])
            nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
        for l in list(m.node_tree.links):
            if l.to_node == b and l.to_socket.name in ('Alpha', 'Emission Color', 'Emission Strength', 'Metallic', 'Transmission Weight'): m.node_tree.links.remove(l)
        b.inputs['Alpha'].default_value = 1.
        b.inputs['Metallic'].default_value = 0.  # the diffuse colour pass is black on metals (some sources mark fur metallic)
        try: b.inputs['Transmission Weight'].default_value = 0.
        except KeyError: pass


# ------------------------------------------------------------------------------------------------ export
def export_lo(lo, path):
    me = lo.data
    me.calc_loop_triangles()
    nl = len(me.loops)
    vi = np.zeros(nl, np.int64); me.loops.foreach_get('vertex_index', vi)
    uv = np.zeros(nl * 2); me.uv_layers['bake'].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    P0 = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get('co', P0); P0 = P0.reshape(-1, 3)
    key = np.column_stack((vi, np.round(uv * 1048576)))
    uk, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    P = P0[vi[first]]; UV = uv[first]; weld = vi[first]
    lt = np.zeros(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get('loops', lt)
    F = inv[lt].reshape(-1, 3)
    # drop degenerate triangles
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    F = F[area > 1e-12]
    np.savez_compressed(path, P=P.astype(np.float64), F=F.astype(np.int64), UV=UV.astype(np.float64), weld=weld.astype(np.int64))
    return len(P), len(F)


def check_render(lo, path):
    """Normalised side / front / top views (orientation check: +x forward to the right in the side view)."""
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 8
    sc.render.resolution_x = 1200; sc.render.resolution_y = 400
    if sc.world is None: sc.world = bpy.data.worlds.new('W')
    sc.world.use_nodes = True; sc.world.node_tree.nodes['Background'].inputs[0].default_value = (.62, .65, .7, 1)
    d = lo.dimensions; ext = max(d) * 1.15
    sd = bpy.data.lights.new('S', 'SUN'); sd.energy = 3; so = bpy.data.objects.new('S', sd); sc.collection.objects.link(so)
    so.rotation_euler = (math.radians(45), 0, math.radians(-30))
    objs = []
    for i, (yaw, pitch) in enumerate(((0, 0), (90, 0), (0, 90))):
        o = lo.copy(); sc.collection.objects.link(o); objs.append(o)
        R = mathutils.Matrix.Rotation(math.radians(pitch), 4, 'X') @ mathutils.Matrix.Rotation(math.radians(yaw), 4, 'Z')
        o.matrix_world = mathutils.Matrix.Translation(((i - 1) * ext, 0, 0)) @ R
    cd = bpy.data.cameras.new('C'); cd.type = 'ORTHO'; cd.ortho_scale = ext * 3
    cam = bpy.data.objects.new('C', cd); sc.collection.objects.link(cam); sc.camera = cam
    cam.location = (0, -50, d[2] / 2 + ext * .0); cam.rotation_euler = (math.radians(90), 0, 0)
    lo.hide_render = True
    for o in bpy.data.objects:
        if o.name == 'HI': o.hide_render = True
    sc.render.filepath = str(path); bpy.ops.render.render(write_still=True)
    for o in objs + [cam, so]: bpy.data.objects.remove(o)
    lo.hide_render = False


def main():
    a, cfg = args()
    assert not bpy.context.preferences.filepaths.use_scripts_auto_execute
    for key in a['models']:
        t0 = time.time(); c = cfg[key]
        out = OUT / key; out.mkdir(parents=True, exist_ok=True)
        hi, dropped = import_source(c)
        info = dict(key=key, uid=c['uid'], dropped_objects=dropped, **normalise(hi, c))
        lo, dec = make_lo(hi, c['budget']); info.update(dec)
        ext = max(lo.dimensions) * .006
        res = c.get('texture_px', 2048)
        orig, used = alpha_materials(hi)
        if used:  # opacity of hair / feather cards -> alpha.png (masked material)
            al = bake(hi, lo, res, 'EMIT', out / 'alpha.png', ext)
            info['alpha_mask'] = dict(file='alpha.png', clipped_fraction=round(float((al[..., 0] < .5).mean()), 4))
        elif (out / 'alpha.png').exists(): (out / 'alpha.png').unlink()
        for i, m_ in enumerate(orig): hi.data.materials[i] = m_
        fix_hi_materials(hi)
        bake(hi, lo, res, 'DIFFUSE', out / 'albedo.png', ext)
        bake(hi, lo, res, 'NORMAL', out / 'normal.png', ext)
        # LO material for the check render: baked albedo
        mat = bpy.data.materials.new('CHK'); mat.use_nodes = True; nt = mat.node_tree
        tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = bpy.data.images.load(str(out / 'albedo.png'))
        uvn = nt.nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'bake'; nt.links.new(uvn.outputs['UV'], tx.inputs['Vector'])
        nt.links.new(tx.outputs['Color'], nt.nodes['Principled BSDF'].inputs['Base Color'])
        lo.data.materials.clear(); lo.data.materials.append(mat)
        nv, nf = export_lo(lo, out / 'lo.npz')
        check_render(lo, out / 'check.png')
        info.update(vertices=nv, triangles=nf, texture_px=res, dims_m=[round(x, 4) for x in lo.dimensions],
                    files={k: sha(out / k) for k in ('lo.npz', 'albedo.png', 'normal.png')}, generator=sha(Path(__file__)),
                    source_files={Path(p).name: sha(p) for p in glob.glob(str(SRC / c['uid'] / 'extracted/**/*.*'), recursive=True) if not p.endswith('.txt')})
        (out / 'prep.json').write_text(json.dumps(info, indent=1) + '\n')
        print('WILDLIFE_V3_PREP', key, nv, 'verts', nf, 'tris', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
