"""MIT. Wildlife v1 bake: original procedural (CC0) animated animals as vertex-animation textures (one mesh per model).

Bodies, rigs, gaits, skinning and colour patterns come from tools/wildlife_bodies_v1.py (pure numpy); this Blender entry point
turns them into the UE assets, reusing the crowd v4 conventions (tools/bake_crowd_v4_blender.py):
  * <model>.fbx: the reference pose (`stand`), Blender metres -> UE cm by the FBX export settings (+X forward, +Y right, +Z up in UE),
    one material slot `Body`, UV0 = base-colour atlas (variant tile 0, u in [0, 1/V)), UV1 = (VAT column, 0) where the column is the
    3D Hilbert rank of the reference-pose vertex (docs/CROWDS_V4.md section 1: Nanite-interpolated UV1 then still reads a nearby vertex).
  * T_WildlifeV1_<model>_VAT_P.exr: half RGBA, row r = frame r, column = Hilbert rank; offset from the reference pose in UE local cm
    (x*100, -y*100, z*100 of the Blender-metre offset).
  * T_WildlifeV1_<model>_VAT_N.png: RGBA8, normal * 0.5 + 0.5 in UE local axes.
  * T_WildlifeV1_<model>_BaseColor.png: sRGB 8-bit, V variant tiles side by side (tile i covers u in [i/V, (i+1)/V)).
  * bake_manifest.json (schema wildlife_bake_v1): per-model entries are merged, so `--models a,b` keeps the other models.

Run (CPU only):
  "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec \
      --python tools/bake_wildlife_v1_blender.py -- [--models pigeon,dog] [--preview] [--preview-only]
Output: Saved/AssetStaging/wildlife_v1/ (+ preview_<model>.png contact sheets and preview_all.png lineup with --preview).
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import wildlife_bodies_v1 as wb  # noqa: E402
import wildlife_bodies_v2  # noqa: E402,F401  (registers the v2 models: geese, swallows, swifts, storks, chickens, donkey, pig, squirrel)
import bake_crowd_v4_blender as v4  # noqa: E402  (hilbert_rank, export_reference_v4, write_png8; its main() only runs as a script)

v3 = v4.v3  # write_exr
OUT = ROOT / 'Saved/AssetStaging/wildlife_v1'
BUDGET = {'bird': 4000, 'small': 6000, 'large': 12000}
HARD_CAP = 16000


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(p): return Path(p).relative_to(ROOT).as_posix()


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    out = dict(models=list(wb.MODELS), preview=False, preview_only=False)
    i = 0
    while i < len(argv):
        k = argv[i]
        if k == '--models': out['models'] = [s for s in argv[i + 1].split(',') if s]; i += 2
        elif k == '--preview': out['preview'] = True; i += 1
        elif k == '--preview-only': out['preview'] = True; out['preview_only'] = True; i += 1
        else: raise SystemExit('unknown arg ' + k)
    for m in out['models']:
        if m not in wb.MODELS: raise SystemExit('unknown model ' + m)
    return out


# ------------------------------------------------------------------------------------------------ blender mesh helpers
def make_mesh(name, P, F, uv, N=None, mats=('Body',)):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(P)); me.vertices.foreach_set('co', np.ascontiguousarray(P, np.float32).ravel())
    nl = len(F) * 3
    me.loops.add(nl); me.loops.foreach_set('vertex_index', np.ascontiguousarray(F, np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, nl, 3, dtype=np.int32))
    me.update(calc_edges=True); me.validate(verbose=False)
    assert len(me.vertices) == len(P), (name, len(me.vertices), len(P))
    lay = me.uv_layers.new(name='UVMap')
    vi = np.zeros(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', vi)
    lay.data.foreach_set('uv', np.ascontiguousarray(uv[vi], np.float32).ravel())
    me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool))
    if N is not None:
        try: me.normals_split_custom_set_from_vertices(np.asarray(N, float).tolist())
        except Exception as e: print('WILDLIFE custom normals skipped:', e)
    for mn in mats: me.materials.append(bpy.data.materials.get(mn) or bpy.data.materials.new(mn))
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o)
    return o


UV1_ENCODING = 'col_mod_2048_div_2048'


def export_reference(obj, path, col):
    """export_reference_v4 (same FBX axis / unit settings) but UV1 = (column % 2048, column // 2048): UE stores UVs as half floats,
    exact for integers only up to 2048; the material decodes column = U + 2048 * V."""
    dg = bpy.context.evaluated_depsgraph_get()
    data = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    assert len(data.vertices) == len(obj.data.vertices)
    vat = data.uv_layers.new(name='VAT')
    vi = np.zeros(len(data.loops), np.int64); data.loops.foreach_get('vertex_index', vi)
    c = col[vi]
    uv = np.column_stack(((c % 2048).astype(np.float32), (c // 2048).astype(np.float32))).ravel()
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


def ue(v):
    """Blender metres (+y left) -> UE local cm (+y right)."""
    v = np.asarray(v, float); return np.stack((v[..., 0] * 100, -v[..., 1] * 100, v[..., 2] * 100), -1)


def budget_of(m): return BUDGET[getattr(m, 'size_class', 'bird' if m.body_class == 'bird' else 'large')]


# ------------------------------------------------------------------------------------------------ bake one model
def bake_model(name, preview):
    t0 = time.time()
    m = wb.build_model(name); ev = wb.evaluate(m); ch = ev['checks']
    n = len(m.mesh.V); tris_np = len(m.mesh.F)
    lim = budget_of(m)
    assert not ch['nan'], (name, 'NaN in frames')
    assert n <= lim and n <= HARD_CAP, (name, 'vertex budget', n, lim)
    assert ch['contact_max_err_m'] <= .02, (name, 'foot contact', ch['contact_worst'])
    assert ch['min_z_m'] >= -.02, (name, 'ground penetration', ch['min_z_m'])
    for cn, st in ch['stride'].items():
        assert st['rel_err'] is not None and st['rel_err'] <= .03, (name, 'stride', cn, st)
    names = ev['names']; F = len(names)
    ref_name = 'stand' if 'stand' in names else 'stand_00'; ref = names.index(ref_name)
    Pref = ev['P'][ref]; Nref = ev['N'][ref]
    # ---- base colour atlas
    tex, ctx, ao = wb.bake_texture(m)
    rgba = np.concatenate([tex, np.ones(tex.shape[:2] + (1,))], 2).astype(np.float32)
    p_bc = OUT / f'T_WildlifeV1_{name}_BaseColor.png'; err_bc = v4.write_png8(rgba, p_bc)
    # ---- reference mesh + FBX
    uv = wb.mesh_uv(m)
    obj = make_mesh(f'SM_WildlifeV1_{name}', Pref, m.mesh.F, uv, Nref)
    col = v4.hilbert_rank(Pref)
    assert len(np.unique(col)) == n
    p_fbx = OUT / f'{name}.fbx'; tris = export_reference(obj, p_fbx, col)
    # ---- VAT (one row per frame, column = Hilbert rank)
    off = ev['P'] - Pref[None]; nrm = ev['N']
    texP = np.zeros((F, n, 4), np.float32); texP[..., 3] = 1
    texN = np.full((F, n, 4), .5, np.float32); texN[..., 3] = 1
    texP[:, col, :3] = ue(off)
    un = ue(nrm) / 100.; un /= np.maximum(np.linalg.norm(un, axis=-1, keepdims=True), 1e-9)
    texN[:, col, :3] = un * .5 + .5
    p_vp = OUT / f'T_WildlifeV1_{name}_VAT_P.exr'; p_vn = OUT / f'T_WildlifeV1_{name}_VAT_N.png'
    errP = v3.write_exr(texP, p_vp); errN = v4.write_png8(texN, p_vn)
    # ---- manifest entry
    clips = {}; row = 0
    for c in m.clips:
        e = dict(row=row, count=c.count, loop=c.kind != 'pose', kind=c.kind)
        if c.kind == 'distance': e.update(stride_m=round(c.stride, 4), speed_mps=c.speed)
        if c.kind == 'time': e.update(rate_hz=c.rate)
        if c.frame_names: e['frame_names'] = c.frame_names
        if c.note: e['note'] = c.note
        clips[c.name] = e; row += c.count
    assert row == F
    bounds = []
    for P in ev['P']:
        U = ue(P); bounds.append([round(float(x), 2) for x in (*U.min(0), *U.max(0))])
    entry = dict(
        fbx=dict(file=rel(p_fbx), sha256=sha(p_fbx)),
        base_color=dict(file=rel(p_bc), sha256=sha(p_bc), variant_tiles=len(m.variants), variants=list(m.variants), tile_px=m.tile,
                        max_roundtrip_error=round(err_bc, 6)),
        vat_position=dict(file=rel(p_vp), sha256=sha(p_vp), encoding='offset from reference pose, UE local cm, half float RGBA', max_roundtrip_error=round(errP, 6)),
        vat_normal=dict(file=rel(p_vn), sha256=sha(p_vn), encoding='normal * 0.5 + 0.5, RGBA8, UE local axes', max_roundtrip_error=round(errN, 6)),
        vertices=int(n), triangles=int(tris), vat_width=int(n), uv1_encoding=UV1_ENCODING, vat_height=int(F), reference='stand',
        frames=names, clips=clips, dims_m=wb.dims(m, ev), frame_bounds_cm=bounds,
        body_class=m.body_class, locomotion=list(m.locomotion),
        checks=dict(vertex_budget=lim, foot_contact_max_err_m=ch['contact_max_err_m'], min_z_m=ch['min_z_m'],
                    stride={k: dict(stride_m=v['stride_m'], measured_m=v['measured_m'], rel_err=v['rel_err']) for k, v in ch['stride'].items()},
                    nan=ch['nan']),
    )
    if m.notes: entry['notes'] = list(m.notes)
    print('WILDLIFE_BAKE_MODEL', name, n, 'verts', tris, 'tris', F, 'frames', round(time.time() - t0, 1), 's', flush=True)
    if preview:
        contact_sheet(m, ev, p_bc, OUT / f'preview_{name}.png')
    obj.hide_render = True
    return entry


# ------------------------------------------------------------------------------------------------ preview
def preview_material(tex_path, V, variant, key):
    name = f'Prev_{key}_{variant}'
    mat = bpy.data.materials.get(name)
    if mat: return mat
    mat = bpy.data.materials.new(name); mat.use_nodes = True; nt = mat.node_tree
    bsdf = nt.nodes['Principled BSDF']; bsdf.inputs['Roughness'].default_value = .75
    img = bpy.data.images.get(tex_path.name) or bpy.data.images.load(str(tex_path)); img.colorspace_settings.name = 'sRGB'
    tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = img; tx.interpolation = 'Linear'
    uvn = nt.nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'UVMap'
    mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Location'].default_value = (variant / V, 0, 0)
    nt.links.new(uvn.outputs['UV'], mp.inputs['Vector']); nt.links.new(mp.outputs['Vector'], tx.inputs['Vector'])
    nt.links.new(tx.outputs['Color'], bsdf.inputs['Base Color'])
    return mat


def flat_material(name, rgb, emit=False):
    mat = bpy.data.materials.get(name)
    if mat: return mat
    mat = bpy.data.materials.new(name); mat.use_nodes = True
    b = mat.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*rgb, 1); b.inputs['Roughness'].default_value = .9
    if emit:
        b.inputs['Emission Color'].default_value = (*rgb, 1); b.inputs['Emission Strength'].default_value = 1.
    return mat


def instance(m, P, uv, mat, loc, yaw, nm):
    o = make_mesh(nm, P, m.mesh.F, uv, None, mats=())
    o.data.materials.append(mat)
    o.location = loc; o.rotation_euler = (0, 0, math.radians(yaw))
    return o


def box(nm, c, s, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=c); o = bpy.context.object; o.name = nm; o.scale = s
    o.data.materials.append(mat); return o


def label(text, loc, size, mat):
    cu = bpy.data.curves.new('lbl_' + text, 'FONT'); cu.body = text; cu.size = size
    o = bpy.data.objects.new('lbl_' + text, cu); bpy.context.collection.objects.link(o)
    o.location = loc; o.rotation_euler = (math.radians(90), 0, 0); o.data.materials.append(mat)
    return o


def render(objs, x0, x1, z0, z1, path, px_w=2400, samples=24):
    scene = bpy.context.scene; scene.render.engine = 'CYCLES'; scene.cycles.device = 'CPU'; scene.cycles.samples = samples
    try: scene.cycles.use_denoising = True
    except Exception: pass
    w = x1 - x0; h = z1 - z0
    scene.render.resolution_x = int(px_w); scene.render.resolution_y = max(64, int(px_w * h / w)); scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'; scene.render.image_settings.color_mode = 'RGB'; scene.render.image_settings.color_depth = '8'
    try: scene.view_settings.view_transform = 'Standard'
    except Exception: pass
    if scene.world is None: scene.world = bpy.data.worlds.new('W')
    scene.world.use_nodes = True; scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.62, .66, .72, 1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = .9
    cam_d = bpy.data.cameras.new('PrevCam'); cam_d.type = 'ORTHO'; cam_d.ortho_scale = max(w, h)
    cam_d.clip_start = .01; cam_d.clip_end = 1000
    cam = bpy.data.objects.new('PrevCam', cam_d); bpy.context.collection.objects.link(cam)
    cam.location = ((x0 + x1) / 2, -60, (z0 + z1) / 2); cam.rotation_euler = (math.radians(90), 0, 0); scene.camera = cam
    sun_d = bpy.data.lights.new('PrevSun', 'SUN'); sun_d.energy = 3.2; sun_d.angle = math.radians(8)
    sun = bpy.data.objects.new('PrevSun', sun_d); bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(55), math.radians(-25), math.radians(-30))
    keep = set(objs) | {cam, sun}
    for o in bpy.data.objects: o.hide_render = o not in keep
    scene.render.filepath = str(path); bpy.ops.render.render(write_still=True)
    for o in (cam, sun): bpy.data.objects.remove(o)


def contact_sheet(m, ev, tex_path, path):
    """Rows = clips (variant 0): side + 3/4 views of up to 4 frames each; last row = every variant (stand, 3/4)."""
    V = len(m.variants); uv = wb.mesh_uv(m); names = ev['names']
    ext = np.concatenate([ev['P'].min((0, 1)), ev['P'].max((0, 1))])
    horiz = max(float(np.abs(ev['P'][..., :2]).max()) * 2, .05)
    cell = horiz * 1.08; zmin = float(ev['P'][..., 2].min()); zmax = float(ev['P'][..., 2].max())
    rowh = (zmax - min(zmin, 0)) * 1.12 + horiz * .12
    mat0 = preview_material(tex_path, V, 0, m.name)
    dark = flat_material('PrevLine', (.03, .03, .03)); txt = flat_material('PrevText', (.02, .02, .02), True)
    objs = []; r = 0; maxc = 0
    lab_w = cell * 1.1
    for c in m.clips:
        rows = [i for i, nm in enumerate(names) if nm == c.name or nm.startswith(c.name + '_')]
        pick = rows if len(rows) <= 4 else [rows[int(round(j * len(rows) / 4))] for j in range(4)]
        zr = -r * rowh
        col = 0
        for fi in pick:
            for yaw in (0, 38):
                x = lab_w + col * cell + cell / 2
                objs.append(instance(m, ev['P'][fi], uv, mat0, (x, 0, zr), yaw, f'pv_{c.name}_{fi}_{yaw}'))
                col += 1
        maxc = max(maxc, col)
        objs.append(label(f'{c.name} ({c.count})', (cell * .05, horiz * .7, zr + rowh * .25), rowh * .14, txt))
        objs.append(box(f'gl_{r}', (lab_w + col * cell / 2, 0, zr - .0015 * rowh), (col * cell, horiz * 1.2, .003 * rowh), dark))
        r += 1
    zr = -r * rowh; ref = names.index('stand') if 'stand' in names else names.index('stand_00')
    for vi, vn in enumerate(m.variants):
        x = lab_w + vi * cell + cell / 2
        objs.append(instance(m, ev['P'][ref], uv, preview_material(tex_path, V, vi, m.name), (x, 0, zr), 38, f'pv_var_{vi}'))
    objs.append(label('variants', (cell * .05, horiz * .7, zr + rowh * .25), rowh * .14, txt))
    objs.append(box(f'gl_{r}', (lab_w + V * cell / 2, 0, zr - .0015 * rowh), (V * cell, horiz * 1.2, .003 * rowh), dark))
    maxc = max(maxc, V); r += 1
    render(objs, 0, lab_w + maxc * cell, -(r - 1) * rowh + min(zmin, 0) - rowh * .05, zmax + rowh * .05, path, px_w=min(3000, 300 * (maxc + 1)))
    for o in objs:
        d = o.data; bpy.data.objects.remove(o)
        try:
            if d.users == 0: (bpy.data.meshes if isinstance(d, bpy.types.Mesh) else bpy.data.curves).remove(d)
        except Exception: pass


def preview_all(manifest, path):
    """All baked models (stand, variant 0) at true relative scale next to a 1.75 m pole."""
    objs = []; x = 0.
    dark = flat_material('PrevLine', (.03, .03, .03)); pole = flat_material('PrevPole', (.55, .1, .08)); txt = flat_material('PrevText', (.02, .02, .02), True)
    zmax = 1.75
    for name in [n for n in wb.MODELS if n in manifest['models']]:
        e = manifest['models'][name]; tex = ROOT / e['base_color']['file']
        if not tex.exists(): continue
        m = wb.build_model(name); ev = wb.evaluate(m)
        ref = ev['names'].index('stand') if 'stand' in ev['names'] else ev['names'].index('stand_00')
        P = ev['P'][ref]; w = float(P[:, 0].max() - P[:, 0].min())
        x += max(w * .55, .12) + .1
        objs.append(instance(m, P, wb.mesh_uv(m), preview_material(tex, len(m.variants), 0, name), (x - float(P[:, 0].mean()), 0, 0), 0, f'all_{name}'))
        objs.append(label(name, (x - .1, -.5, -.18), .09, txt))
        zmax = max(zmax, float(P[:, 2].max()))
        x += max(w * .55, .12)
    x += .3
    bpy.ops.mesh.primitive_cylinder_add(radius=.03, depth=1.75, location=(x, 0, .875)); po = bpy.context.object; po.data.materials.append(pole); objs.append(po)
    objs.append(label('1.75 m', (x - .15, -.5, -.18), .09, txt))
    objs.append(box('gl_all', (x / 2 + .1, 0, -.003), (x + .5, 1.5, .006), dark))
    render(objs, -.2, x + .3, -.3, zmax + .15, path, px_w=3200, samples=20)


# ------------------------------------------------------------------------------------------------ main
def main():
    a = args(); t0 = time.time()
    assert not bpy.context.preferences.filepaths.use_scripts_auto_execute
    bpy.ops.wm.read_factory_settings(use_empty=True)
    OUT.mkdir(parents=True, exist_ok=True)
    mpath = OUT / 'bake_manifest.json'
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    if not a['preview_only']:
        models = dict(manifest.get('models', {}))

        def write():
            order = [n for n in wb.MODELS if n in models] + [n for n in models if n not in wb.MODELS]
            man = dict(schema='wildlife_bake_v1', license='CC0-1.0', author='original procedural (TruthTracks)',
                       generator=dict(file='tools/bake_wildlife_v1_blender.py', sha256=sha(Path(__file__)),
                                      bodies=dict(file='tools/wildlife_bodies_v1.py', sha256=sha(ROOT / 'tools/wildlife_bodies_v1.py')),
                                      bodies_v2=dict(file='tools/wildlife_bodies_v2.py', sha256=sha(ROOT / 'tools/wildlife_bodies_v2.py'))),
                       axes='UE local cm: x forward, y right, z up; origin on the ground under the body (birds: between the feet; swimmers: waterline)',
                       models={n: models[n] for n in order})
            mpath.write_text(json.dumps(man, indent=1) + '\n', encoding='utf-8')
            return man
        for name in a['models']:  # the manifest is rewritten after every model, so a failing model keeps the others
            models[name] = bake_model(name, a['preview'])
            manifest = write()
    else:
        for name in a['models']:
            if name not in manifest.get('models', {}): continue
            m = wb.build_model(name); ev = wb.evaluate(m)
            contact_sheet(m, ev, ROOT / manifest['models'][name]['base_color']['file'], OUT / f'preview_{name}.png')
    if a['preview']:
        preview_all(manifest, OUT / 'preview_all.png')
    print('WILDLIFE_BAKE_DONE', len(a['models']), 'models', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
