"""MIT. Wildlife v3 bake: fitted source animals (tools/wildlife_v3_fit.py) -> UE vertex-animation assets + model sheets.

Same VAT contract as wildlife v1 (tools/bake_wildlife_v1_blender.py, docs/WILDLIFE_V1.md): one mesh per model, UV1 = Hilbert-ranked
VAT column (col % 2048, col // 2048), one VAT row per frame, half-float position offsets from the reference ('stand') pose in UE
local cm, RGBA8 normals, the same clip table (rows, counts, distance strides / time rates) and frame bounds. New in v3:
  * T_WildlifeV3_<model>_VAT_T.png: RGBA8 tangent (xyz * .5 + .5) + bitangent sign (a) per frame -> the material rotates the baked
    tangent-space normal map with the pose;
  * T_WildlifeV3_<model>_BaseColor.png: colour variants in a power-of-two grid of tiles (cols x rows, tile i at column i % cols,
    row i // cols; mip-mapped, unlike a 5-wide strip); UV0 addresses tile 0;
  * T_WildlifeV3_<model>_Normal.png (OpenGL +Y, linear) and _Mask.png (R roughness, G fur / feather sheen, B 1, linear).
Writes Saved/AssetStaging/wildlife_v3/ (+ bake_manifest.json, schema wildlife_bake_v3) and model sheets:
  $TT_WORK_ROOT/Saved/Runs/_previews/wildlife_v3_<model>_before_after.jpg (procedural v1 top, v3 bottom: side + 3/4 stand, walk,
  run / flap frames) and wildlife_v3_<model>_clips.jpg (every clip, 4 frames).

Run: "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec \
         --python tools/bake_wildlife_v3_blender.py -- [--models sheep,cattle] [--no-preview]
"""
from tt_paths import WORK_ROOT  # release: configurable roots (tools/tt_paths.py)
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import bake_wildlife_v1_blender as b1  # noqa: E402  (make_mesh, export_reference, ue, render helpers; its main() only runs as a script)
import wildlife_bodies_v1 as wb  # noqa: E402

v4 = b1.v4; v3 = b1.v3
FIT = ROOT / 'Saved/AssetStaging/wildlife_v3/fit'
OUT = ROOT / 'Saved/AssetStaging/wildlife_v3'
V1 = ROOT / 'Saved/AssetStaging/wildlife_v1'
PREVIEWS = Path(str(WORK_ROOT / 'Saved/Runs/_previews'))
CFG = ROOT / 'data/assets/wildlife_v3/sources_v3.json'
BUDGET = dict(bird=7000, small=8000, large=12000)  # v3 birds carry the scanned wings + the procedural folded-wing blades


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p): return Path(p).relative_to(ROOT).as_posix()


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    cfg_ = json.loads(CFG.read_text())['models']
    out = dict(models=sorted(p.stem for p in FIT.glob('*.npz') if cfg_.get(p.stem, {}).get('enabled', True)), preview=True)
    i = 0
    while i < len(argv):
        if argv[i] == '--models': out['models'] = [s for s in argv[i + 1].split(',') if s]; i += 2
        elif argv[i] == '--no-preview': out['preview'] = False; i += 1
        else: raise SystemExit('unknown arg ' + argv[i])
    return out


def grid_of(V):
    cols = 1
    while cols * cols < V: cols *= 2
    rows = 1
    while rows * cols < V: rows *= 2
    return cols, rows


def load_png(path):
    img = bpy.data.images.load(str(path)); img.colorspace_settings.name = 'Non-Color'
    W, H = img.size; px = np.zeros(W * H * 4, np.float32); img.pixels.foreach_get(px); bpy.data.images.remove(img)
    return px.reshape(H, W, 4)[::-1]  # row 0 = top


def bake_model(key, cfg, preview):
    t0 = time.time()
    meta = json.loads((FIT / f'{key}_fit.json').read_text())
    z = np.load(FIT / f'{key}.npz')
    P = z['P'].astype(np.float64); N = z['N'].astype(np.float64); T = z['T'].astype(np.float64)
    F = z['F']; UV = z['UV']; names = [str(x) for x in z['names']]
    n = P.shape[1]; Fn = len(names)
    lim = BUDGET[meta['size_class']]
    ch = meta['checks']
    assert n <= lim, (key, 'vertex budget', n, lim)
    assert not ch['nan'] and ch.get('foot_contact_locomotion_m', ch['foot_contact_max_err_m']) <= .02 and ch['min_z_m'] >= -.02, (key, ch)
    for cn, st in ch['stride'].items(): assert st['rel_err'] is not None and st['rel_err'] <= (.06 if meta['body_class'] == 'bird' else .03), (key, cn, st)
    if ch['foot_slide']['p95_m'] is not None: assert ch['foot_slide']['p95_m'] <= .05, (key, ch['foot_slide'])
    ref = names.index('stand') if 'stand' in names else names.index('stand_00')
    Pref = P[ref]
    # ---- textures: variant grid atlas (power of two), normal, mask
    tex = meta['textures']; V = len(tex['variants']); tile = tex['tile_px']
    strip = load_png(FIT / f'{key}_basecolor.png')
    alpha_mask = bool(tex.get('alpha_mask'))
    if not alpha_mask: strip[..., 3] = 1
    cols, rows = grid_of(V)
    atlas = np.zeros((rows * tile, cols * tile, 4), np.float32); atlas[..., 3] = 1
    for i in range(V):
        r_, c_ = divmod(i, cols)
        atlas[r_ * tile:(r_ + 1) * tile, c_ * tile:(c_ + 1) * tile] = strip[:, i * tile:(i + 1) * tile]
    for i in range(V, cols * rows):  # unused tiles: repeat tile 0 (mip neighbours stay plausible)
        r_, c_ = divmod(i, cols); atlas[r_ * tile:(r_ + 1) * tile, c_ * tile:(c_ + 1) * tile] = strip[:, :tile]
    p_bc = OUT / f'T_WildlifeV3_{key}_BaseColor.png'; err_bc = v4.write_png8(atlas, p_bc)
    p_n = OUT / f'T_WildlifeV3_{key}_Normal.png'; shutil.copyfile(FIT / f'{key}_normal.png', p_n)
    p_m = OUT / f'T_WildlifeV3_{key}_Mask.png'; shutil.copyfile(FIT / f'{key}_mask.png', p_m)
    # ---- mesh: UV0 -> tile 0 of the grid (Blender v up: tile row 0 is the top of the image)
    uv0 = np.column_stack((UV[:, 0] / cols, 1 - (1 - UV[:, 1]) / rows))
    obj = b1.make_mesh(f'SM_WildlifeV3_{key}', Pref, F, uv0, N[ref])
    col = v4.hilbert_rank(Pref)
    p_fbx = OUT / f'{key}.fbx'; tris = b1.export_reference(obj, p_fbx, col)
    # ---- VAT: position offsets, normals, tangents (UE local axes)
    off = P - Pref[None]
    texP = np.zeros((Fn, n, 4), np.float32); texP[..., 3] = 1
    texN = np.full((Fn, n, 4), .5, np.float32); texN[..., 3] = 1
    texT = np.full((Fn, n, 4), .5, np.float32)
    texP[:, col, :3] = b1.ue(off)
    un = b1.ue(N) / 100.; un /= np.maximum(np.linalg.norm(un, axis=-1, keepdims=True), 1e-9)
    texN[:, col, :3] = un * .5 + .5
    ut = b1.ue(T[..., :3]) / 100.; ut /= np.maximum(np.linalg.norm(ut, axis=-1, keepdims=True), 1e-9)
    texT[:, col, :3] = ut * .5 + .5
    texT[:, col, 3] = (-T[..., 3] * .5 + .5)  # UE is left-handed (y mirrored): the bitangent sign flips
    p_vp = OUT / f'T_WildlifeV3_{key}_VAT_P.exr'; p_vn = OUT / f'T_WildlifeV3_{key}_VAT_N.png'; p_vt = OUT / f'T_WildlifeV3_{key}_VAT_T.png'
    errP = v3.write_exr(texP, p_vp); errN = v4.write_png8(texN, p_vn); errT = v4.write_png8(texT, p_vt)
    clips = {}; row = 0
    for c in meta['clips']:
        e = dict(row=row, count=c['count'], loop=c['kind'] != 'pose', kind=c['kind'])
        if c['kind'] == 'distance': e.update(stride_m=round(c['stride'], 4), speed_mps=c['speed'])
        if c['kind'] == 'time': e.update(rate_hz=c['rate'])
        if c.get('frame_names'): e['frame_names'] = c['frame_names']
        if c.get('note'): e['note'] = c['note']
        if c.get('base'): e.update(base=c['base'], turn_rad=c.get('turn_rad'))  # gait variant (runtime blend target of its base clip)
        clips[c['name']] = e; row += c['count']
    assert row == Fn
    bounds = []
    for Pf in P:
        U = b1.ue(Pf); bounds.append([round(float(x), 2) for x in (*U.min(0), *U.max(0))])
    src = cfg[key]; prov = json.loads((ROOT / f'data/assets/sketchfab_v1/{src["uid"]}/provenance.json').read_text())
    entry = dict(
        fbx=dict(file=rel(p_fbx), sha256=sha(p_fbx)),
        base_color=dict(file=rel(p_bc), sha256=sha(p_bc), variant_tiles=V, variants=tex['variants'], tile_px=tile, grid=[cols, rows],
                        source_variant=tex['variant0'], alpha_mask=alpha_mask, max_roundtrip_error=round(err_bc, 6)),
        normal=dict(file=rel(p_n), sha256=sha(p_n), encoding='tangent space, OpenGL (+Y up), linear 8-bit'),
        mask=dict(file=rel(p_m), sha256=sha(p_m), encoding='R roughness, G sheen (fur / feathers), B 1; linear 8-bit'),
        vat_position=dict(file=rel(p_vp), sha256=sha(p_vp), encoding='offset from reference pose, UE local cm, half float RGBA', max_roundtrip_error=round(errP, 6)),
        vat_normal=dict(file=rel(p_vn), sha256=sha(p_vn), encoding='normal * 0.5 + 0.5, RGBA8, UE local axes', max_roundtrip_error=round(errN, 6)),
        vat_tangent=dict(file=rel(p_vt), sha256=sha(p_vt), encoding='tangent * 0.5 + 0.5 (rgb), bitangent sign * 0.5 + 0.5 (a), RGBA8, UE local axes',
                         max_roundtrip_error=round(errT, 6)),
        vertices=int(n), triangles=int(tris), vat_width=int(n), uv1_encoding=b1.UV1_ENCODING, vat_height=int(Fn), reference='stand',
        frames=names, clips=clips, dims_m=meta['dims_m'], frame_bounds_cm=bounds, body_class=meta['body_class'], locomotion=meta['locomotion'],
        checks=dict(vertex_budget=lim, **ch), fit=dict(scale=meta['scale'], cpd=meta['cpd'], file=rel(FIT / f'{key}_fit.json'), sha256=sha(FIT / f'{key}_fit.json')),
        source=dict(uid=src['uid'], name=prov.get('name'), author=prov.get('author'), license=prov.get('license'), url=prov.get('source_url'),
                    attribution=prov.get('attribution'), archive_sha256=prov.get('archive_sha256')),
    )
    if meta.get('notes'): entry['notes'] = meta['notes']
    if meta.get('hybrid'): entry['hybrid'] = meta['hybrid']
    print('WILDLIFE_V3_BAKE_MODEL', key, n, 'verts', tris, 'tris', Fn, 'frames', round(time.time() - t0, 1), 's', flush=True)
    obj.hide_render = True
    if preview:
        sheets(key, meta, P, F, uv0, (cols, rows), p_bc, p_n, p_m, names)
    return entry


# ------------------------------------------------------------------------------------------------ previews
def v3_material(key, p_bc, p_n, p_m, grid, variant):
    name = f'PrevV3_{key}_{variant}'
    if bpy.data.materials.get(name): return bpy.data.materials[name]
    cols, rows = grid
    mat = bpy.data.materials.new(name); mat.use_nodes = True; nt = mat.node_tree; bsdf = nt.nodes['Principled BSDF']
    uvn = nt.nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'UVMap'
    mp = nt.nodes.new('ShaderNodeMapping'); r_, c_ = divmod(variant, cols)
    mp.inputs['Location'].default_value = (c_ / cols, -r_ / rows, 0)
    nt.links.new(uvn.outputs['UV'], mp.inputs['Vector'])
    bc = nt.nodes.new('ShaderNodeTexImage'); bc.image = bpy.data.images.get(p_bc.name) or bpy.data.images.load(str(p_bc)); bc.image.colorspace_settings.name = 'sRGB'
    nt.links.new(mp.outputs['Vector'], bc.inputs['Vector']); nt.links.new(bc.outputs['Color'], bsdf.inputs['Base Color'])
    nt.links.new(bc.outputs['Alpha'], bsdf.inputs['Alpha'])
    nm = nt.nodes.new('ShaderNodeTexImage'); nm.image = bpy.data.images.get(p_n.name) or bpy.data.images.load(str(p_n)); nm.image.colorspace_settings.name = 'Non-Color'
    nmap = nt.nodes.new('ShaderNodeNormalMap'); nmap.uv_map = 'UVMap'
    # the normal map uses the un-tiled UVs (one tile); the mesh UV0 is tile 0 of the grid -> rescale
    mp2 = nt.nodes.new('ShaderNodeMapping'); mp2.inputs['Scale'].default_value = (cols, rows, 1); mp2.inputs['Location'].default_value = (0, 1 - rows, 0)
    nt.links.new(uvn.outputs['UV'], mp2.inputs['Vector']); nt.links.new(mp2.outputs['Vector'], nm.inputs['Vector'])
    nt.links.new(nm.outputs['Color'], nmap.inputs['Color']); nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])
    mk = nt.nodes.new('ShaderNodeTexImage'); mk.image = bpy.data.images.get(p_m.name) or bpy.data.images.load(str(p_m)); mk.image.colorspace_settings.name = 'Non-Color'
    nt.links.new(mp2.outputs['Vector'], mk.inputs['Vector'])
    sep = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(mk.outputs['Color'], sep.inputs['Color'])
    nt.links.new(sep.outputs['Red'], bsdf.inputs['Roughness'])
    try:
        nt.links.new(sep.outputs['Green'], bsdf.inputs['Sheen Weight']); bsdf.inputs['Sheen Roughness'].default_value = .5
    except KeyError: pass
    bsdf.inputs['Specular IOR Level'].default_value = .4
    return mat


def to_jpeg(png):
    """Model sheets are kept as JPEG (Saved/Runs/_previews convention)."""
    img = bpy.data.images.load(str(png)); sc = bpy.context.scene; st = sc.render.image_settings
    st.file_format = 'JPEG'; st.quality = 90; st.color_mode = 'RGB'
    img.save_render(str(png.with_suffix('.jpg')), scene=sc); bpy.data.images.remove(img); png.unlink()
    st.file_format = 'PNG'


def mesh_obj(name, P, F, uv, mat):
    o = b1.make_mesh(name, P, F, uv, None, mats=()); o.data.materials.append(mat); return o


def pick_frames(names, clip):
    rows = [i for i, nm in enumerate(names) if nm == clip or nm.startswith(clip + '_')]
    return rows


def sheets(key, meta, P, F, uv0, grid, p_bc, p_n, p_m, names):
    """Before (procedural v1) / after (v3) sheet + v3 clip sheet."""
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    dark = b1.flat_material('PrevLine', (.03, .03, .03)); txt = b1.flat_material('PrevText', (.02, .02, .02), True)
    bird = meta['body_class'] == 'bird'
    # v1 procedural frames
    m = wb.build_model(key); ev = wb.evaluate(m); uv1 = wb.mesh_uv(m)
    p_v1 = V1 / f'T_WildlifeV1_{key}_BaseColor.png'
    mat1 = b1.preview_material(p_v1, len(m.variants), 0, 'v1_' + key)
    show = ['stand', 'walk', 'run' if 'run' in meta['locomotion'] else ('trot' if 'trot' in meta['locomotion'] else 'walk')]
    if bird: show = ['stand', 'walk' if any(n_.startswith('walk') for n_ in names) else 'hop', 'flap', 'glide']
    tex = meta['textures']
    v0i = tex['variants'].index(tex['variant0'])
    mat3 = v3_material(key, p_bc, p_n, p_m, grid, v0i)
    ext = float(np.abs(P[..., :2]).max()) * 2 * 1.05; zmax = float(P[..., 2].max()); rowh = zmax * 1.15 + ext * .1
    objs = []
    for r_, (lab, frames, Fm, uvm, mat, Pset) in enumerate((('procedural v1', ev['names'], m.mesh.F, uv1, mat1, ev['P']), ('v3', names, F, uv0, mat3, P))):
        x = ext * .9
        for cl in show:
            rows_ = pick_frames(frames, cl)
            if not rows_: continue
            fi = rows_[len(rows_) // 3] if len(rows_) > 1 else rows_[0]
            for yaw in (0, 35):
                o = b1.make_mesh(f'pv_{r_}_{cl}_{yaw}', Pset[fi], Fm, uvm, None, mats=()); o.data.materials.append(mat)
                o.location = (x, 0, -r_ * rowh); o.rotation_euler = (0, 0, math.radians(yaw)); objs.append(o); x += ext
        objs.append(b1.label(lab, (ext * .02, ext * .6, -r_ * rowh + rowh * .55), rowh * .09, txt))
        objs.append(b1.box(f'gl_{r_}', (x / 2, 0, -r_ * rowh - .002 * rowh), (x, ext * 1.2, .004 * rowh), dark))
    b1.render(objs, 0, x, -rowh - .05 * rowh, zmax + .05 * rowh, PREVIEWS / f'wildlife_v3_{key}_before_after.png', px_w=2400, samples=48)
    to_jpeg(PREVIEWS / f'wildlife_v3_{key}_before_after.png')
    for o in objs: bpy.data.objects.remove(o)
    if bird:  # close-up: the stand / peck frames at body scale (the wingspan-wide sheet makes small birds tiny)
        objs = []; ref_ = names.index('stand') if 'stand' in names else 0
        blen = float(np.ptp(P[ref_][:, 0])) * 1.25; hz = float(P[ref_][:, 2].max()) * 1.2
        for r_, (frames, Pset, Fm, uvm, mat) in enumerate(((ev['names'], ev['P'], m.mesh.F, uv1, mat1), (names, P, F, uv0, mat3))):
            x = blen * .6
            for cl, yaw in (('stand', 35), ('stand', 0), ('peck', 0), ('walk', 60)):
                rows_ = pick_frames(frames, cl)
                if not rows_: continue
                fi = rows_[len(rows_) // 2]
                o = b1.make_mesh(f'cu_{r_}_{cl}_{yaw}', Pset[fi], Fm, uvm, None, mats=()); o.data.materials.append(mat)
                o.location = (x, 0, -r_ * hz); o.rotation_euler = (0, 0, math.radians(yaw)); objs.append(o); x += blen
        b1.render(objs, 0, x, -hz * 1.05, hz, PREVIEWS / f'wildlife_v3_{key}_closeup.png', px_w=2400, samples=64)
        to_jpeg(PREVIEWS / f'wildlife_v3_{key}_closeup.png')
        for o in objs: bpy.data.objects.remove(o)
    # clip sheet (v3 only): every clip, up to 4 frames, side + 3/4; last row: every variant
    objs = []; r_ = 0; maxx = 0
    for cl in meta['clips']:
        rows_ = pick_frames(names, cl['name'])
        pick = rows_ if len(rows_) <= 4 else [rows_[int(round(j * len(rows_) / 4))] for j in range(4)]
        x = ext * .9
        for fi in pick:
            for yaw in (0, 35):
                o = mesh_obj(f'cs_{r_}_{fi}_{yaw}', P[fi], F, uv0, mat3); o.location = (x, 0, -r_ * rowh); o.rotation_euler = (0, 0, math.radians(yaw)); objs.append(o); x += ext
        objs.append(b1.label(f'{cl["name"]} ({cl["count"]})', (ext * .02, ext * .6, -r_ * rowh + rowh * .55), rowh * .09, txt))
        objs.append(b1.box(f'gc_{r_}', (x / 2, 0, -r_ * rowh - .002 * rowh), (x, ext * 1.2, .004 * rowh), dark))
        maxx = max(maxx, x); r_ += 1
    x = ext * .9; ref = names.index('stand') if 'stand' in names else 0
    for vi, vn in enumerate(tex['variants']):
        o = mesh_obj(f'cv_{vi}', P[ref], F, uv0, v3_material(key, p_bc, p_n, p_m, grid, vi)); o.location = (x, 0, -r_ * rowh); o.rotation_euler = (0, 0, math.radians(35)); objs.append(o); x += ext
    objs.append(b1.label('variants', (ext * .02, ext * .6, -r_ * rowh + rowh * .55), rowh * .09, txt))
    maxx = max(maxx, x); r_ += 1
    b1.render(objs, 0, maxx, -(r_ - 1) * rowh - .05 * rowh, zmax + .05 * rowh, PREVIEWS / f'wildlife_v3_{key}_clips.png', px_w=min(3600, int(300 * maxx / ext)), samples=32)
    to_jpeg(PREVIEWS / f'wildlife_v3_{key}_clips.png')
    for o in objs: bpy.data.objects.remove(o)


def main():
    a = args(); t0 = time.time()
    assert not bpy.context.preferences.filepaths.use_scripts_auto_execute
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cfg = json.loads(CFG.read_text())['models']
    OUT.mkdir(parents=True, exist_ok=True)
    mpath = OUT / 'bake_manifest.json'
    models = dict(json.loads(mpath.read_text()).get('models', {})) if mpath.exists() else {}
    models = {k: v for k, v in models.items() if cfg.get(k, {}).get('enabled', True)}  # disabled sources leave the manifest
    for key in a['models']:
        models[key] = bake_model(key, cfg, a['preview'])
        man = dict(schema='wildlife_bake_v3', author='third-party sources fitted to the procedural wildlife rig (TruthTracks)',
                   licenses=sorted({m_['source']['license'] for m_ in models.values()}),
                   generator=dict(file='tools/bake_wildlife_v3_blender.py', sha256=sha(Path(__file__)), fit=dict(file='tools/wildlife_v3_fit.py', sha256=sha(ROOT / 'tools/wildlife_v3_fit.py')),
                                  prepare=dict(file='tools/prepare_wildlife_v3_blender.py', sha256=sha(ROOT / 'tools/prepare_wildlife_v3_blender.py'))),
                   axes='UE local cm: x forward, y right, z up; origin on the ground under the body (birds: between the feet; swimmers: waterline)',
                   models={k: models[k] for k in sorted(models)})
        mpath.write_text(json.dumps(man, indent=1) + '\n', encoding='utf-8')
    write_attribution(json.loads(mpath.read_text())['models'], cfg)
    print('WILDLIFE_V3_BAKE_DONE', len(a['models']), 'models', round(time.time() - t0, 1), 's', flush=True)


def write_attribution(models, cfg):
    """data/assets/wildlife_v3/ATTRIBUTION.md: every third-party source shipped in the v3 manifest (CC-BY 4.0 requires credit)."""
    lines = ['# Wildlife v3 source attributions', '',
             'Animal meshes / textures fitted to the procedural wildlife rig (docs/WILDLIFE_V3.md). Licences were re-checked on each Sketchfab',
             'detail record at download (tools/fetch_sketchfab.py: CC0 / CC-BY 4.0 only); provenance notes in data/assets/wildlife_v3/sources_v3.json.',
             'Renders are AI / ML training data: none of these licences restricts that use (no NC / ND / SA, no AI clauses).', '',
             '| Model key | Source | Author | Licence | Changes |', '|---|---|---|---|---|']
    for k in sorted(models):
        src = models[k]['source']
        lines.append(f"| {k} | [{src['name']}]({src['url']}) | {src['author']} | {src['license']} | decimated, re-UV'd and re-baked; fitted to the "
                     f"procedural {k} rig and animated; colour variants re-coloured |")
    lines += ['', 'Attribution strings:', ''] + [f"- {models[k]['source']['attribution']}" for k in sorted(models)]
    rej = json.loads(CFG.read_text()).get('rejected', {})
    if rej:
        lines += ['', 'Reviewed and not used (licence / provenance):', ''] + [f'- {u}: {why}' for u, why in rej.items()]
    (ROOT / 'data/assets/wildlife_v3/ATTRIBUTION.md').write_text(chr(10).join(lines) + chr(10), encoding='utf-8')


if __name__ == '__main__':
    main()
