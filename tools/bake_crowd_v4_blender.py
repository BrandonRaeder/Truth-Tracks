"""MIT. Crowd v4 assets (builds on tools/bake_crowd_v3_blender.py): one rigged mesh per (body, outfit) animated by
vertex-animation textures, now with
  * close-range fixes: skirts / dresses / coat skirts flare (A-line, +6 cm at the hem); body faces hidden under garment shells
    take the shell's role (legs under skirts/dresses/coat skirts down to 6 cm below the hem,
    torso/arms under jackets and coats), so limbs that pass through a shell during a stride or a turn show the garment colour
    instead of skin / shirt patches; head, hands and eyes are protected from decimation (more facial / finger geometry);
  * body shape: the MakeHuman CC0 'weight' macro target (maxweight, same gender/age/muscle) is carried through the shared
    decimation as a per-vertex attribute and posed with the same rig for every frame -> a second VAT pair (position delta to
    the average body + heavy-body normal). The runtime blends it per agent with a BMI-derived morph weight
    (calibrated by body volume, see shape_calibration) instead of uniform width scaling;
  * cycling: 16 pedalling frames + one stopped astride frame on an original CC0 procedural city bike (tools/crowd_gait.py
    bike_geometry / ride_pose / ride_stop_pose), and the bike itself (frame, wheel, crank, pedal) + a CC0 bike helmet.

Run (CPU only; MakeHuman CC0 data from tools/fetch_makehuman_cc0.py, detail atlas from tools/crowd_skin_atlas_v3.py):
  "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec \
      --python tools/bake_crowd_v4_blender.py -- [--phases 32] [--ride-phases 16] [--ratio 0.55] [--bodies fa,ma] [--preview]

VAT atlases (2048 wide; rows per frame R_o = ceil(vertices / 2048) per outfit; row = row_base(outfit) + frame * R_o + vertex // 2048):
  T_CrowdV4_VAT_P.exr   half RGBA: vertex offset from the reference pose (idle_stand), UE local cm (x fwd, y right, z up)
  T_CrowdV4_VAT_N.png   RGBA8: vertex normal * 0.5 + 0.5 (UE local)
  T_CrowdV4_VAT_PW.exr  half RGBA: heavy-body position minus average-body position in the same pose (UE local cm)
  T_CrowdV4_VAT_NW.png  RGBA8: heavy-body normal * 0.5 + 0.5
Output: Saved/AssetStaging/crowd_v4/{<body>_<outfit>.fbx, VAT textures, props/*.fbx, bike/*.fbx, bake_manifest.json, preview_v4.png}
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
import bake_crowd_v2_blender as v2  # noqa: E402
import bake_crowd_v3_blender as v3  # noqa: E402

OUT = ROOT / 'Saved/AssetStaging/crowd_v4'
V3OUT = ROOT / 'Saved/AssetStaging/crowd_v3'
VAT_W = 2048
ROLES = v2.ROLES
BIKE_ROLES = ('BikePaint', 'BikeDark', 'BikeMetal')
KEEP_DOMS = ('head', 'hand_left', 'hand_right')
BMI_REF = 22.5  # BMI represented by the average-weight (macro weight 0.5) adult body; documented prior (MakeHuman 'average')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    out = dict(phases=32, ride_phases=16, ratio=.55, keep_factor=6., bodies=list(v2.BODIES), preview=False)
    i = 0
    while i < len(argv):
        k = argv[i]
        if k == '--phases': out['phases'] = int(argv[i + 1]); i += 2
        elif k == '--ride-phases': out['ride_phases'] = int(argv[i + 1]); i += 2
        elif k == '--ratio': out['ratio'] = float(argv[i + 1]); i += 2
        elif k == '--keep-factor': out['keep_factor'] = float(argv[i + 1]); i += 2
        elif k == '--bodies': out['bodies'] = argv[i + 1].split(','); i += 2
        elif k == '--preview': out['preview'] = True; i += 1
        else: raise SystemExit('unknown arg ' + k)
    return out


# ------------------------------------------------------------------------------------------------ outfit mesh
def body_volume(P, faces, groups):
    vol = 0.
    for f, g in zip(faces, groups):
        if g != 'body': continue
        a = P[f[0]]
        for i in range(1, len(f) - 1): vol += float(np.dot(a, np.cross(P[f[i]], P[f[i + 1]])))
    return abs(vol) / 6.


def shell_covers(body, i, o):
    """True if body vertex i lies under the jacket/coat upper shell of outfit o (same rule that builds the shell)."""
    k = body.k; d = body.dom[i]; z = body.P[i, 2]; side = 'left' if d.endswith('left') else 'right'
    hem = body.z_belt - (.13 if o['outer'] == 'jacket' else .05) * k
    if d in ('head', 'hand_left', 'hand_right') or d.startswith('foot') or d.startswith('shin'): return False
    if d == 'neck' and z > body.rest['neck_z'] - .01 * k: return False
    if d.startswith('forearm') and body.along(i, 'elbow_' + side, 'hand_' + side) > .95: return False
    if (d.startswith('thigh') or d == 'pelvis') and z < hem: return False
    return True


def build_outfit_mesh_v4(body, heavy, okey, o):
    """v3 outfit geometry (roles, shells, skirts, MakeHuman UVs) built twice in lock-step: positions of the average body and
    of the heavy body (same faces, same vertex order). Returns the Blender object with point attribute 'heavy' (heavy-body
    positions), vertex group 'keep' (head/hands/eyes, protected from decimation) and the role recolouring statistics."""
    UV, FUV = mh.base_uv()
    shapes = (body, heavy)
    verts = [[], []]; vmap = {}; vweights = []; vkeep = []; faces = []; mats = []; fuv = []
    def push(pa, ph, w, keep):
        verts[0].append(tuple(pa)); verts[1].append(tuple(ph)); vweights.append(w); vkeep.append(keep)
        return len(vweights) - 1
    def keep_of(i):
        # Protected from decimation: the face (head vertices outside this outfit's hair cap) and the hands.
        d = body.dom[i]
        return d in ('hand_left', 'hand_right') or (d == 'head' and not body.hair_vertex(i, o['hair']))
    def vid(i, layer=0, offset=0.):
        key = (i, layer)
        if key not in vmap:
            vmap[key] = push(*(s.P[i] + s.N[i] * offset for s in shapes), body.W[i], layer == 0 and keep_of(i))
        return vmap[key]
    k = body.k; stats = dict(recoloured_under_shell=0, recoloured_under_skirt=0)
    # Skirt / dress / coat-skirt span (body legs above the hem are hidden by the skirt shell).
    skirt = None
    if o['bottom'] in ('skirt', 'dress'): skirt = ('Bottom' if o['bottom'] == 'skirt' else 'Top', body.z_belt + .02 * k, body.z_knee - (.0 if o['bottom'] == 'skirt' else .06) * k, .004 * k)
    if o.get('outer') == 'coat': skirt = ('Outer', body.z_belt, body.z_knee - .04 * k, .022 * k)
    vert_vt = {}; roles_face = []
    for f, fu, g in zip(body.faces, FUV, body.groups):
        if g == 'body':
            rs = [body.role(i, o) for i in f]
            role = max(set(rs), key=lambda r: (rs.count(r), r != 'Skin'))
            if o.get('outer') and all(shell_covers(body, i, o) for i in f):
                if role != 'Outer': stats['recoloured_under_shell'] += 1
                role = 'Outer'
            elif skirt and all(body.dom[i].startswith(('thigh', 'shin')) or body.dom[i] == 'pelvis' for i in f) and \
                    min(body.P[i, 2] for i in f) > skirt[2] - .06 * k and max(body.P[i, 2] for i in f) < skirt[1] + .02 * k:
                if role != skirt[0]: stats['recoloured_under_skirt'] += 1
                role = skirt[0]
            faces.append([vid(i) for i in f]); mats.append(ROLES.index(role)); fuv.append([tuple(UV[t]) for t in fu]); roles_face.append((f, fu, role))
            for i, t in zip(f, fu): vert_vt.setdefault(i, tuple(UV[t]))
        elif g in ('helper-l-eye', 'helper-r-eye'):
            ids = []
            for i in f:
                key = (i, 0)
                if key not in vmap: vmap[key] = push(body.P[i], heavy.P[i], body.W[i], True)
                ids.append(vmap[key])
            faces.append(ids); mats.append(ROLES.index('Eye')); fuv.append([tuple(UV[t]) for t in fu])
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
                    if ok and body.P[i, 0] < body.head_centre[0] - .01 * k: rim[i] = True
        rim_ids = sorted(rim, key=lambda i: math.atan2(body.P[i, 1], -(body.P[i, 0] - body.head_centre[0])))
        base_idx = []
        for i in rim_ids:
            cols = []
            for s in shapes:
                z_end = s.rest['shoulder_z'] - .02 * s.k; off = (.011 if o['hair'] == 'short' else .016) * s.k
                top = s.P[i] + s.N[i] * off; col = [top]
                for st in range(1, 6):
                    t = st / 5; z = top[2] + (z_end - top[2]) * t
                    radial = np.array([top[0] - s.head_centre[0], top[1], 0.]); rn = np.linalg.norm(radial) or 1
                    xy = np.array([s.head_centre[0], 0.]) + radial[:2] / rn * (1 + .25 * t) * rn
                    col.append(np.array([xy[0] - .02 * s.k * t, xy[1], z]))
                cols.append(col)
            ids = []
            for st in range(6):
                w = body.W[i] if st == 0 else ({'head': .5, 'neck': .5} if st < 3 else {'neck': .5, 'spine': .5})
                ids.append(push(cols[0][st], cols[1][st], w, False))
            base_idx.append(ids)
        for a in range(len(base_idx) - 1):
            A, B = base_idx[a], base_idx[a + 1]
            if np.linalg.norm(body.P[rim_ids[a]] - body.P[rim_ids[a + 1]]) > .05 * k: continue
            ua, ub = vert_vt.get(rim_ids[a], (0., 0.)), vert_vt.get(rim_ids[a + 1], (0., 0.))
            for st in range(len(A) - 1):
                faces.append([A[st], A[st + 1], B[st + 1], B[st]]); mats.append(ROLES.index('Hair')); fuv.append([ua, ua, ub, ub])
    if o.get('outer'):
        off = (.013 if o['outer'] == 'jacket' else .018) * k
        for f, fu, role in roles_face:
            if all(shell_covers(body, i, o) for i in f):
                faces.append([vid(i, 2, off) for i in f]); mats.append(ROLES.index('Outer')); fuv.append([tuple(UV[t]) for t in fu])
    if skirt:
        role, ztop, zbot, off = skirt
        sk = [(f, fu) for f, fu, g in zip(body.faces, FUV, body.groups) if g == 'helper-skirt']
        SN = [v2.vertex_normals(s.P, [f for f, _ in sk]) for s in shapes]
        for f, fu in sk:
            zs = body.P[f, 2]
            if zs.min() < zbot or zs.max() > ztop: continue
            ids = []
            for i in f:
                key = (i, 3)
                if key not in vmap:
                    # A-line flare (0 at the waist -> 6 cm at the hem): striding legs stay inside the skirt shell
                    fl = off + .06 * k * min(1., max(0., (ztop - body.P[i, 2]) / max(1e-6, ztop - zbot))) ** 1.5
                    vmap[key] = push(body.P[i] + SN[0][i] * fl, heavy.P[i] + SN[1][i] * fl, body.W[i], False)
                ids.append(vmap[key])
            faces.append(ids); mats.append(ROLES.index(role)); fuv.append([tuple(UV[t]) for t in fu])
    mesh = bpy.data.meshes.new(f'Crowd4_{body.key}_{okey}')
    mesh.from_pydata(verts[0], [], faces)
    for r in ROLES: mesh.materials.append(bpy.data.materials.get(r) or bpy.data.materials.new(r))
    uvl = mesh.uv_layers.new(name='UVMap')
    for poly, m, uvs in zip(mesh.polygons, mats, fuv):
        poly.material_index = m
        for li, uv in zip(poly.loop_indices, uvs): uvl.data[li].uv = uv
    mesh.validate(); mesh.update()
    assert len(mesh.vertices) == len(verts[1]), ('validate changed the vertex count', len(mesh.vertices), len(verts[1]))
    att = mesh.attributes.new('heavy', 'FLOAT_VECTOR', 'POINT'); att.data.foreach_set('vector', np.asarray(verts[1], np.float32).ravel())
    obj = bpy.data.objects.new(mesh.name, mesh); bpy.context.collection.objects.link(obj)
    groups = {}
    for vi, w in enumerate(vweights):
        for bname, val in w.items():
            if bname not in groups: groups[bname] = obj.vertex_groups.new(name=bname)
            groups[bname].add([vi], val, 'REPLACE')
    keep = obj.vertex_groups.new(name='keep')
    keep.add([i for i, kp in enumerate(vkeep) if kp], 1., 'REPLACE')
    keep.add([i for i, kp in enumerate(vkeep) if not kp], 0., 'REPLACE')
    stats['keep_vertices_before'] = int(sum(vkeep)); stats['vertices_before'] = len(vkeep)
    return obj, stats


def decimate(obj, ratio, keep_factor):
    """Shared-topology decimation (symmetric); vertex group 'keep' (head, hands, eyes) is strongly protected: the collapse cost
    of an edge is multiplied by 1 + (2 - w1 - w2) x factor where w = 1 - keep (Blender decimate vertex-group semantics)."""
    bpy.ops.object.select_all(action='DESELECT'); obj.select_set(True); bpy.context.view_layer.objects.active = obj
    dec = obj.modifiers.new('Decimate', 'DECIMATE'); dec.ratio = ratio; dec.use_collapse_triangulate = True; dec.use_symmetry = True; dec.symmetry_axis = 'Y'
    dec.vertex_group = 'keep'; dec.invert_vertex_group = True; dec.vertex_group_factor = keep_factor
    bpy.ops.object.modifier_apply(modifier=dec.name)
    for p in obj.data.polygons: p.use_smooth = True
    gi = obj.vertex_groups['keep'].index
    weighted = sum(1 for v in obj.data.vertices if any(g.group != gi and g.weight > 0 for g in v.groups))
    assert weighted > .98 * len(obj.data.vertices), ('decimation lost vertex weights', weighted, len(obj.data.vertices))
    assert 'heavy' in obj.data.attributes, 'decimation dropped the heavy-shape attribute'


def evaluate_pair(obj, rest_avg, rest_heavy):
    """Posed (positions, normals) of the average body and of the heavy body (same armature pose)."""
    out = []
    for rest in (rest_avg, rest_heavy):
        obj.data.vertices.foreach_set('co', rest.ravel()); obj.data.update()
        out.append(v3.evaluate(obj))
    obj.data.vertices.foreach_set('co', rest_avg.ravel()); obj.data.update()
    return out


def hilbert_rank(P, bits=10):
    """Rank of every point along a 3D Hilbert curve (Skilling 2004, 'Programming the Hilbert curve'). Spatially adjacent vertices get
    nearby ranks, so a VAT texel index that Nanite interpolates between two collapsed neighbours still lands on a nearby vertex."""
    P = np.asarray(P, float); lo = P.min(0); span = max(float((P.max(0) - lo).max()), 1e-9)
    X = np.minimum(((P - lo) / span * (2 ** bits - 1)).astype(np.int64), 2 ** bits - 1)
    n = 3; M = 1 << (bits - 1)
    X = X.copy()
    Q = M
    while Q > 1:                       # inverse undo excess work
        Pm = Q - 1
        for i in range(n):
            hit = (X[:, i] & Q) != 0
            X[hit, 0] ^= Pm
            t = (X[:, 0] ^ X[:, i]) & Pm
            X[~hit, 0] ^= t[~hit]; X[~hit, i] ^= t[~hit]
        Q >>= 1
    for i in range(1, n): X[:, i] ^= X[:, i - 1]   # Gray encode
    t = np.zeros(len(X), np.int64); Q = M
    while Q > 1:
        hit = (X[:, n - 1] & Q) != 0
        t[hit] ^= Q - 1
        Q >>= 1
    for i in range(n): X[:, i] ^= t
    h = np.zeros(len(X), np.int64)   # interleave transposed bits -> Hilbert index
    for b in range(bits - 1, -1, -1):
        for i in range(n): h = (h << 1) | ((X[:, i] >> b) & 1)
    order = np.argsort(h, kind='stable'); rank = np.empty(len(X), np.int64); rank[order] = np.arange(len(X))
    return rank


def export_reference_v4(obj, path, col):
    """v3 export_reference with UV1 = (VAT column = Hilbert rank of the vertex, 0): one texture row per frame."""
    dg = bpy.context.evaluated_depsgraph_get()
    data = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    assert len(data.vertices) == len(obj.data.vertices)
    vat = data.uv_layers.new(name='VAT')
    vi = np.zeros(len(data.loops), np.int64); data.loops.foreach_get('vertex_index', vi)
    uv = np.column_stack((col[vi].astype(np.float32), np.zeros(len(vi), np.float32))).ravel()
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


def write_png8(arr, path):
    """arr: (H, W, 4) float32 in [0,1], row 0 = top of the image. 8-bit RGBA PNG, no colour transform; verified on reload."""
    H, W, _ = arr.shape
    img = bpy.data.images.new(path.stem, W, H, alpha=True, float_buffer=False)
    img.colorspace_settings.name = 'Non-Color'; img.alpha_mode = 'STRAIGHT'
    img.pixels.foreach_set(np.ascontiguousarray(arr[::-1]).ravel())
    scene = bpy.context.scene; s = scene.render.image_settings
    s.file_format = 'PNG'; s.color_mode = 'RGBA'; s.color_depth = '8'; s.compression = 15
    img.save_render(str(path), scene=scene)
    bpy.data.images.remove(img)
    chk = bpy.data.images.load(str(path)); chk.colorspace_settings.name = 'Non-Color'; chk.alpha_mode = 'STRAIGHT'
    back = np.zeros(H * W * 4, np.float32); chk.pixels.foreach_get(back); back = back.reshape(H, W, 4)[::-1]
    err = float(np.abs(back[..., :3] - arr[..., :3]).max()); bpy.data.images.remove(chk)
    assert err <= 1. / 255 + 1e-4, (path, err)
    return err


# ------------------------------------------------------------------------------------------------ bike + helmet (original CC0)
def _obj(name, build, roles):
    bm = bmesh.new(); build(bm)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for r in roles: me.materials.append(bpy.data.materials.get(r) or bpy.data.materials.new(r))
    for p in me.polygons: p.use_smooth = True
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); return o


def _tube(bm, a, b, r, mat, segs=10):
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; L = float(np.linalg.norm(d))
    if L < 1e-6: return
    geo = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r, radius2=r, depth=L)
    z = d / L; x = np.cross(z, [0, 0, 1.]) if abs(z[2]) < .95 else np.cross(z, [1., 0, 0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    c = (a + b) / 2
    for v in geo['verts']:
        p = np.array(v.co); w = c + x * p[0] + y * p[1] + z * p[2]; v.co = tuple(w)
    for f in bm.faces:
        if all(v in geo['verts'] for v in f.verts): f.material_index = mat


def _poly_tube(bm, pts, r, mat, segs=10):
    for a, b in zip(pts[:-1], pts[1:]): _tube(bm, a, b, r, mat, segs)
    for p in pts[1:-1]:
        geo = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=6, radius=r)
        for v in geo['verts']: v.co = tuple(np.array(v.co) + np.asarray(p))
        for f in bm.faces:
            if all(v in geo['verts'] for v in f.verts): f.material_index = mat


def _torus(bm, R, r, mat, segs=48, rsegs=8, y=0., arc=(0., 2 * math.pi), cx=0., cz=0.):
    """Torus in the x-z plane around the y axis (wheel plane), optional arc."""
    a0, a1 = arc; full = abs(a1 - a0 - 2 * math.pi) < 1e-6; n = segs if full else segs + 1
    rings = []
    for i in range(n):
        a = a0 + (a1 - a0) * i / segs; c = np.array([cx + R * math.cos(a), y, cz + R * math.sin(a)]); radial = np.array([math.cos(a), 0, math.sin(a)])
        ring = []
        for j in range(rsegs):
            b = 2 * math.pi * j / rsegs; p = c + radial * r * math.cos(b) + np.array([0, r * math.sin(b), 0]); ring.append(bm.verts.new(tuple(p)))
        rings.append(ring)
    for i in range(segs if full else segs):
        A, B = rings[i], rings[(i + 1) % n]
        for j in range(rsegs):
            f = bm.faces.new((A[j], A[(j + 1) % rsegs], B[(j + 1) % rsegs], B[j])); f.material_index = mat


def _box(bm, c, s, mat, rot=None):
    geo = bmesh.ops.create_cube(bm, size=1.)
    for v in geo['verts']:
        p = np.array(v.co) * np.asarray(s)
        if rot is not None: p = rot @ p
        v.co = tuple(p + np.asarray(c))
    for f in bm.faces:
        if all(v in geo['verts'] for v in f.verts): f.material_index = mat


def bike_parts():
    """Original procedural step-through city bike at the REST body scale (bike frame metres: origin on the ground midway
    between the wheel contacts, +x forward, +y left, +z up). Parts: frame (static, includes bars, saddle, mudguards, chain
    guard, rack, lamp), wheel (origin hub, spins about y), crank (origin bottom bracket, chainring + both arms; left arm up at
    phase 0), pedal (origin pedal axle point on the pedal top surface). Roles: BikePaint (per-instance colour), BikeDark, BikeMetal."""
    G = crowd_gait.bike_geometry(); P, D, M = 0, 1, 2
    rear, front, bb, sad = map(np.array, (G['rear_axle'], G['front_axle'], G['bb'], G['saddle']))
    a = math.radians(G['head_angle_deg']); ds = np.array([-math.cos(a), 0., math.sin(a)])
    crown = front + ds * .42 + np.array([.03, 0, 0]); head_top = crown + ds * .17; stem_top = head_top + ds * .1
    gl, gr = np.array(G['grip_left']), np.array(G['grip_right'])
    seat_top = bb + np.array(G['seat_dir']) * (np.dot(sad - bb, G['seat_dir']) - .12)
    def frame(bm):
        _tube(bm, crown, head_top, .022, P, 14)
        dt_mid = np.array([.08, 0., .36])
        _poly_tube(bm, [crown + ds * .03, dt_mid, bb + np.array([.02, 0, .02])], .021, P, 12)     # low step-through down tube
        _poly_tube(bm, [head_top - ds * .03, np.array([.1, 0., .63]), seat_top - np.array(G['seat_dir']) * .22], .016, P, 10)  # mixte top tube
        _tube(bm, bb, seat_top, .018, P, 12)
        _tube(bm, seat_top, sad - np.array(G['seat_dir']) * .045, .0135, M, 10)                     # seat post
        for y in (.06, -.06):
            _tube(bm, bb + [0, y * .6, 0], rear + [0, y, 0], .011, P, 8)                                  # chain stays
            _tube(bm, seat_top - np.array(G['seat_dir']) * .02 + [0, y * .4, 0], rear + [0, y, 0], .01, P, 8)  # seat stays
            _poly_tube(bm, [crown + [0, y * .85, 0], front + [-.02, y, .12], front + [0, y, 0]], .012, P, 8)    # fork legs
        _tube(bm, stem_top - ds * .12, stem_top, .013, M, 10)                                            # stem
        bar_c = stem_top + np.array([.04, 0, .02])
        for g, s in ((gl, 1), (gr, -1)):
            _poly_tube(bm, [bar_c, bar_c + [.03, s * .12, .02], g + [.05, -s * .05, -.005], g + [0, s * .03, 0]], .011, M, 10)
            _tube(bm, g - [0, s * .045, 0], g + [0, s * .075, 0], .017, D, 12)                            # grips
        # saddle: wide rear, narrow nose, top at the saddle point
        sbm = []
        for i in range(9):
            t = i / 8; x = -.16 + .27 * t; w = .1 * (1 - t) ** .7 + .03; z = -.012 - .02 * (1 - t) * t
            sbm.append((x, w, z))
        top = [bm.verts.new((sad[0] + x, w, sad[2] + z)) for x, w, z in sbm] + [bm.verts.new((sad[0] + x, -w, sad[2] + z)) for x, w, z in sbm]
        bot = [bm.verts.new((sad[0] + x, w * .8, sad[2] + z - .045)) for x, w, z in sbm] + [bm.verts.new((sad[0] + x, -w * .8, sad[2] + z - .045)) for x, w, z in sbm]
        n = len(sbm)
        for i in range(n - 1):
            for ring in (top, bot):
                f = bm.faces.new((ring[i], ring[i + 1], ring[n + i + 1], ring[n + i]) if ring is top else (ring[n + i], ring[n + i + 1], ring[i + 1], ring[i])); f.material_index = D
            for s in (0, n):
                f = bm.faces.new((top[s + i], bot[s + i], bot[s + i + 1], top[s + i + 1]) if s == 0 else (top[s + i + 1], bot[s + i + 1], bot[s + i], top[s + i])); f.material_index = D
        for s in (0, n - 1):
            f = bm.faces.new((top[s], top[n + s], bot[n + s], bot[s]) if s == 0 else (top[s], bot[s], bot[n + s], top[n + s])); f.material_index = D
        # mudguards, chain guard, rear rack, front lamp, chain
        for c, a0, a1 in ((rear, math.radians(-25), math.radians(185)), (front, math.radians(-10), math.radians(160))):
            _torus(bm, G['wheel_r'] + .03, .028, P, 40, 6, 0., (a0, a1), c[0], c[2])
        guard_y = -.085
        _box(bm, ((bb[0] + rear[0]) / 2 + .03, guard_y, bb[2] + .045), (.36, .006, .11), P)
        for y in (.1, -.1):
            _tube(bm, rear + [-.05, y, .4], rear + [.34, y, .4], .007, M, 6)
            _tube(bm, rear + [0, y, .02], rear + [-.03, y, .4], .006, M, 6)
        for x in (-.04, .1, .24): _tube(bm, rear + [x, .1, .4], rear + [x, -.1, .4], .005, M, 6)
        _box(bm, crown + ds * .05 + [.07, 0, 0], (.06, .07, .05), D)
        _box(bm, crown + ds * .05 + [.101, 0, 0], (.004, .05, .035), M)
        for z in (.09, -.09):
            _tube(bm, bb + [0, -.075, z], rear + [0, -.075, z * .4], .0045, M, 6)
    def wheel(bm):
        r = G['wheel_r']
        _torus(bm, r - .022, .022, D, 64, 10)                        # tyre (outer radius = wheel_r)
        _torus(bm, r - .048, .011, M, 64, 6)                         # rim
        _tube(bm, (0, -.05, 0), (0, .05, 0), .024, M, 16)            # hub
        for i in range(28):
            a = 2 * math.pi * i / 28; y = .035 if i % 2 else -.035
            _tube(bm, (.024 * math.cos(a), y, .024 * math.sin(a)), ((r - .055) * math.cos(a + .2), 0, (r - .055) * math.sin(a + .2)), .0016, M, 4)
    def crank(bm):
        L = G['crank']; py = G['pedal_y']
        _torus(bm, .085, .006, M, 40, 6, -.06)                     # chainring (right side)
        geo = bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=.08, radius2=.08, depth=.004)
        for v in geo['verts']: x, y, z = v.co; v.co = (x, -.06 + z, y)
        for f in bm.faces:
            if all(v in geo['verts'] for v in f.verts): f.material_index = D
        _tube(bm, (0, .075, 0), (0, .075, L), .012, M, 8)            # left arm up at phase 0
        _tube(bm, (0, -.075, 0), (0, -.075, -L), .012, M, 8)         # right arm down
        _tube(bm, (0, -.08, 0), (0, .08, 0), .014, M, 10)            # axle
        _tube(bm, (0, .075, L), (0, py - .03, L), .006, M, 6)
        _tube(bm, (0, -.075, -L), (0, -py + .03, -L), .006, M, 6)
    def pedal(bm):
        _box(bm, (0, 0, -.012), (.1, .085, .022), D)
        _box(bm, (0, 0, -.012), (.104, .02, .012), M)
    out = {}
    for name, build in (('frame', frame), ('wheel', wheel), ('crank', crank), ('pedal', pedal)):
        out[name] = _obj('Bike_' + name, build, BIKE_ROLES)
    return out, G


def helmet():
    """CC0 bike helmet in the head attachment frame (unit = head radius, like the v2 hats): vented shell + strap trim."""
    def build(bm):
        geo = bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=14, radius=1.12)
        for v in geo['verts']:
            v.co.z *= .78; v.co.x *= 1.12
        drop = [v for v in geo['verts'] if v.co.z < -.12 + .18 * max(0., v.co.x)]
        bmesh.ops.delete(bm, geom=drop, context='VERTS')
        for f in bm.faces: f.material_index = 0
        for f in bm.faces:
            c = f.calc_center_median()
            if c.z < .02 or (abs(c.y) < .08 and c.z > .5): f.material_index = 1
    return _obj('helmet', build, ('Accessory', 'Trim'))


def export_obj(o, path):
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={'MESH'}, apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS',
                             axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', path_mode='STRIP', use_mesh_modifiers=False, bake_anim=False)
    return dict(file=path.relative_to(ROOT).as_posix(), sha256=sha(path), triangles=sum(len(p.vertices) - 2 for p in o.data.polygons))


# ------------------------------------------------------------------------------------------------ preview
def preview(items, bike_objs, G, path):
    """Cycles CPU contact sheet: a few outfits (average + heavy) walking, plus riders on the bike."""
    st = bpy.context.scene.render.image_settings; st.file_format = 'PNG'; st.color_depth = '8'; st.color_mode = 'RGB'
    cols = {'BikePaint': (.05, .18, .12), 'BikeDark': (.02, .02, .02), 'BikeMetal': (.5, .5, .52)}
    for m in bpy.data.materials:
        if m.name in cols:
            m.use_nodes = True; m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (*cols[m.name], 1)
    v3.preview(items, path)


def main():
    a = args(); t0 = time.time()
    assert not bpy.context.preferences.filepaths.use_scripts_auto_execute
    bpy.ops.wm.read_factory_settings(use_empty=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # Detail atlas: reuse the v3 CC0 procedural atlas (tools/crowd_skin_atlas_v3.py) - copied into the v4 staging folder.
    atlas_rec = json.loads((V3OUT / 'detail_atlas.json').read_text())
    (OUT / 'T_CrowdV3_Detail.png').write_bytes((ROOT / atlas_rec['file']).read_bytes())
    prop_records = {}
    bobjs, G = bike_parts()
    bike = {name: export_obj(o, OUT / 'bike' / f'bike_{name}.fbx') for name, o in bobjs.items()}
    prop_records['helmet'] = export_obj(helmet(), OUT / 'props' / 'helmet.fbx')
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
    for i in range(a['ride_phases']): poses.append((f'ride_{i:02d}', 'ride', None, i / a['ride_phases'], None))
    poses.append(('ride_stop', 'ride_stop', None, None, None))
    NF = len(poses); ref_index = [p[0] for p in poses].index('idle_stand')
    outfits = []; bodies_out = {}; previews = []
    data = []
    for bkey in a['bodies']:
        spec = v2.BODIES[bkey]; body = v2.Body(bkey, spec)
        g_, age_, mus_, w_ = spec['macro']
        heavy = v2.Body(bkey, dict(spec, macro=(g_, age_, mus_, 1.)))
        ref05 = mh.morph(g_, age_, mus_, .5)
        Pref05 = mh.to_bake_frame(ref05, mh.landmarks(ref05)[2])
        vol = dict(average=body_volume(body.P, body.faces, body.groups), heavy=body_volume(heavy.P, body.faces, body.groups), weight05=body_volume(Pref05, body.faces, body.groups))
        # BMI calibration by body volume at (nearly) equal stature: mass ~ volume, BMI = mass / height^2.
        bmi_avg = BMI_REF * vol['average'] / vol['weight05'] if spec['age'] != 'child' else None
        h_ratio = (heavy.height / body.height) ** 2
        bmi_heavy = bmi_avg * vol['heavy'] / vol['average'] / h_ratio if bmi_avg else None
        rig = v2.make_rig(body)
        stride = {n: round(L * body.k, 4) for n, L in v2.STRIDES.items()}
        bk = crowd_gait.bike_geometry(body.rest)
        binfo = dict(sex=spec['sex'], age=spec['age'], macro=dict(zip(('gender', 'age', 'muscle', 'weight'), spec['macro'])),
                     stature_m=round(body.height, 4), strides_m=stride, rest=body.rest, leg_scale=round(body.k, 4),
                     seat_contact_m=round(crowd_gait.SEAT_HEIGHT_M * body.k, 4),
                     head_radius_m=round(body.head_radius, 4), back_depth_m=round(body.back_depth, 4), hip_half_width_m=round(body.hip_half_width, 4),
                     shape=dict(heavy_macro_weight=1., volume_m3={k_: round(v_, 5) for k_, v_ in vol.items()}, heavy_stature_m=round(heavy.height, 4),
                                bmi_average_body=round(bmi_avg, 3) if bmi_avg else None, bmi_heavy_body=round(bmi_heavy, 3) if bmi_heavy else None,
                                model='morph weight w = (BMI - bmi_average_body) / (bmi_heavy_body - bmi_average_body), clamped [-1, 3] (the MakeHuman maxweight target is mild, ~+14 % volume, so it is extrapolated linearly up to 3x; beyond that a residual width scale); '
                                      'BMI ~ body volume / stature^2 (MakeHuman macro weight 0.5 body = BMI 22.5 prior)'),
                     bike=dict(scale=round(bk['k'], 4), wheel_r_m=round(bk['wheel_r'], 4), crank_m=round(bk['crank'], 4), gear=bk['gear']),
                     outfits={}, frames={}, frames_hold={})
        def pose_of(kind, sname, ph, idle, hold):
            if kind == 'walk': return crowd_gait.walk_pose(ph, stride[sname], rest=body.rest, hold=hold)
            if kind == 'sit': return crowd_gait.sit_pose(rest=body.rest, hold=hold)
            if kind == 'ride': return crowd_gait.ride_pose(ph, rest=body.rest, bike=bk)
            if kind == 'ride_stop': return crowd_gait.ride_stop_pose(rest=body.rest, bike=bk)
            return crowd_gait.idle_pose(idle, rest=body.rest, hold=hold)
        for okey, o in spec['outfits'].items():
            obj, st = build_outfit_mesh_v4(body, heavy, okey, o); decimate(obj, a['ratio'], a['keep_factor'])
            n = len(obj.data.vertices)
            rest_avg = np.zeros(n * 3, np.float32); obj.data.vertices.foreach_get('co', rest_avg); rest_avg = rest_avg.reshape(-1, 3)
            rest_heavy = np.zeros(n * 3, np.float32); obj.data.attributes['heavy'].data.foreach_get('vector', rest_heavy); rest_heavy = rest_heavy.reshape(-1, 3)
            keepw = np.zeros(n, np.float32); gi = obj.vertex_groups['keep'].index
            for v in obj.data.vertices:
                for g in v.groups:
                    if g.group == gi: keepw[v.index] = g.weight
            obj.vertex_groups.remove(obj.vertex_groups['keep'])
            mod = obj.modifiers.new('Armature', 'ARMATURE'); mod.object = rig; obj.parent = rig
            Ps = []; Ns = []; PHs = []; NHs = []; hold = o.get('hold'); fr_key = 'frames_hold' if hold else 'frames'
            for pn, kind, sname, ph, idle in poses:
                hh = hold if kind in ('walk', 'idle', 'sit') else None
                v2.set_pose(rig, body, pose_of(kind, sname, ph, idle, hh))
                (P, Nn), (PH, NH) = evaluate_pair(obj, rest_avg, rest_heavy)
                Ps.append(P); Ns.append(Nn); PHs.append(PH); NHs.append(NH)
                binfo[fr_key].setdefault(pn, v2.frames(rig, body))
                if hold and kind in ('ride', 'ride_stop'): binfo['frames'].setdefault(pn, binfo[fr_key][pn])
            v2.set_pose(rig, body, pose_of('idle', None, None, 'stand', hold))
            col = hilbert_rank(rest_avg)
            path = OUT / f'{bkey}_{okey}.fbx'; tris = export_reference_v4(obj, path, col)
            if a['preview'] and okey in ('dress', 'jacket', 'coat_rain', 'tee_trousers') and bkey in ('fa', 'ma'):
                for pi, yaw, shape in ((8, -90, 0), (8, -90, 1), (2 * a['phases'] + 6 + a['ride_phases'] // 4, -90, 0), (ref_index, 0, 1)):
                    pn, kind, sname, ph, idle = poses[pi]; v2.set_pose(rig, body, pose_of(kind, sname, ph, idle, hold if kind in ('walk', 'idle', 'sit') else None))
                    if shape: obj.data.vertices.foreach_set('co', (rest_avg + 3. * (rest_heavy - rest_avg)).ravel()); obj.data.update()
                    loc = (len(previews) * .62 - 4, 0, 0)
                    previews.append(v2.snapshot(obj, f'prev_{bkey}_{okey}_{pi}_{shape}', loc, math.radians(yaw)))
                    obj.data.vertices.foreach_set('co', rest_avg.ravel()); obj.data.update()
                    if kind == 'ride':
                        theta = 2 * math.pi * ph
                        for name, place in (('frame', (0, 0, 0)), ('wheel', bk['rear_axle']), ('wheel', bk['front_axle']), ('crank', bk['bb'])):
                            dup = bobjs[name].copy(); dup.data = bobjs[name].data; bpy.context.collection.objects.link(dup)
                            dup.scale = (bk['k'],) * 3; dup.rotation_euler = (0, theta if name == 'crank' else 0, math.radians(yaw))
                            c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                            dup.location = (loc[0] + c * place[0] - s_ * place[1], loc[1] + s_ * place[0] + c * place[1], place[2])
                            previews.append(dup)
            ref = Ps[ref_index]
            off = np.stack([(p - ref) for p in Ps]); nrm = np.stack(Ns); dw = np.stack([(h - p) for h, p in zip(PHs, Ps)]); nw = np.stack(NHs)
            outfits.append(dict(body=bkey, outfit=okey, index=len(outfits), vertices=int(n), triangles=tris, file=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                                max_offset_m=round(float(np.abs(off).max()), 4), max_heavy_delta_m=round(float(np.abs(dw).max()), 4),
                                keep_vertices=int((keepw > .5).sum()), recoloured=st))
            data.append((off, nrm, dw, nw, col))
            binfo['outfits'][okey] = dict(o)
            print('CROWD4_BAKE_OUTFIT', bkey, okey, n, int((keepw > .5).sum()), st, round(time.time() - t0, 1), flush=True)
            obj.hide_render = True; obj.hide_set(True)
        bodies_out[bkey] = binfo
    # One row per frame (column = Hilbert rank of the vertex): Nanite may interpolate UV1 between collapsed neighbours, which then still
    # reads a spatially nearby vertex (row-wrapped layouts mixed unrelated rows and gave spikes in extreme poses).
    VW = int(math.ceil(max(o['vertices'] for o in outfits) / 64.) * 64); assert VW <= 16384, VW
    rows = 0
    for o in outfits:
        o['rows_per_frame'] = 1; o['row_base'] = rows; rows += NF
    H = rows; assert H <= 16384, ('VAT atlas too tall', H)
    texP = np.zeros((H, VW, 4), np.float32); texN = np.full((H, VW, 4), .5, np.float32); texPW = np.zeros((H, VW, 4), np.float32); texNW = np.full((H, VW, 4), .5, np.float32)
    for T in (texP, texN, texPW, texNW): T[..., 3] = 1
    for o, (off, nrm, dw, nw, col) in zip(outfits, data):
        nv = off.shape[1]; cols = col; rr = np.zeros(nv, np.int64); R = 1
        for f in range(NF):
            r = o['row_base'] + f * R + rr
            texP[r, cols, 0] = off[f, :, 0] * 100; texP[r, cols, 1] = -off[f, :, 1] * 100; texP[r, cols, 2] = off[f, :, 2] * 100
            texPW[r, cols, 0] = dw[f, :, 0] * 100; texPW[r, cols, 1] = -dw[f, :, 1] * 100; texPW[r, cols, 2] = dw[f, :, 2] * 100
            for T, Nv in ((texN, nrm[f]), (texNW, nw[f])):
                ln = np.linalg.norm(Nv, axis=1, keepdims=True); ln[ln < 1e-9] = 1; u = Nv / ln
                T[r, cols, 0] = u[:, 0] * .5 + .5; T[r, cols, 1] = -u[:, 1] * .5 + .5; T[r, cols, 2] = u[:, 2] * .5 + .5
    errP = v3.write_exr(texP, OUT / 'T_CrowdV4_VAT_P.exr'); errPW = v3.write_exr(texPW, OUT / 'T_CrowdV4_VAT_PW.exr')
    errN = write_png8(texN, OUT / 'T_CrowdV4_VAT_N.png'); errNW = write_png8(texNW, OUT / 'T_CrowdV4_VAT_NW.png')
    if a['preview']: preview(previews, bobjs, G, OUT / 'preview_v4.png')
    src = json.loads((ROOT / 'data/assets/crowd_v2/makehuman_sources.json').read_text())
    atlas = dict(atlas_rec, file=(OUT / 'T_CrowdV3_Detail.png').relative_to(ROOT).as_posix(), sha256=sha(OUT / 'T_CrowdV3_Detail.png'))
    def rec(p): return dict(file=p.relative_to(ROOT).as_posix(), sha256=sha(p))
    manifest = dict(schema_version=1, model='crowd_vat_v4',
                    generator=dict(file='tools/bake_crowd_v4_blender.py', sha256=sha(Path(__file__))),
                    v3_generator=dict(file='tools/bake_crowd_v3_blender.py', sha256=sha(ROOT / 'tools/bake_crowd_v3_blender.py')),
                    garments=dict(file='tools/bake_crowd_v2_blender.py', sha256=sha(ROOT / 'tools/bake_crowd_v2_blender.py')),
                    gait=dict(file='tools/crowd_gait.py', sha256=sha(ROOT / 'tools/crowd_gait.py')),
                    macro=dict(file='tools/makehuman_macro.py', sha256=sha(ROOT / 'tools/makehuman_macro.py')),
                    source=dict(title='MakeHuman base mesh, UV atlas, macro targets (incl. maxweight), default skeleton weights', license='CC0-1.0', repository=src['source'], commit=src['commit'],
                                files_manifest='data/assets/crowd_v2/makehuman_sources.json'),
                    garments_license='CC0-1.0 (original procedural geometry, this repository)', bike_license='CC0-1.0 (original procedural geometry, this repository)',
                    detail_atlas=atlas, phases=a['phases'], ride_phases=a['ride_phases'], strides_m_reference=v2.STRIDES, idle=list(crowd_gait.IDLE_NAMES), sit='idle_sit',
                    ride=[p[0] for p in poses if p[1] == 'ride'], ride_stop='ride_stop', frames=[p[0] for p in poses],
                    frames_per_outfit=NF, reference_frame=ref_index, decimate=dict(ratio=a['ratio'], protected='head, hands, eyes (vertex group factor %g)' % a['keep_factor']), roles=list(ROLES),
                    vat=dict(width=VW, height=H, rows_per_frame='per outfit (outfits[].rows_per_frame = 1)',
                             position=dict(**rec(OUT / 'T_CrowdV4_VAT_P.exr'), max_roundtrip_error=errP, encoding='offset from reference frame, UE local cm, half float'),
                             normal=dict(**rec(OUT / 'T_CrowdV4_VAT_N.png'), max_roundtrip_error=errN, encoding='normal * 0.5 + 0.5, RGBA8'),
                             heavy_position=dict(**rec(OUT / 'T_CrowdV4_VAT_PW.exr'), max_roundtrip_error=errPW, encoding='heavy-body minus average-body position in the same pose, UE local cm, half float'),
                             heavy_normal=dict(**rec(OUT / 'T_CrowdV4_VAT_NW.png'), max_roundtrip_error=errNW, encoding='heavy-body normal * 0.5 + 0.5, RGBA8'),
                             texel='column = Hilbert rank of the vertex rest position (spatially coherent), row = row_base(outfit) + frame; UV1 = (column, 0)'),
                    axes='Mesh: UE local cm (x forward, y right, z up), soles at z=0; bake frames below: metres +x forward, +y left, +z up',
                    frames_format='head/chest/pelvis: [px,py,pz, fx,fy,fz, ux,uy,uz]; hand_right: [head xyz, tail xyz] (bake frame, metres)',
                    bike=dict(parts=bike, geometry_reference={k_: (list(v_) if isinstance(v_, tuple) else v_) for k_, v_ in G.items()}, roles=list(BIKE_ROLES),
                              placement='frame at the agent origin (bike frame = agent frame); wheels at rear_axle/front_axle spinning about +y by distance / wheel_r; '
                                        'crank at bb rotated by the crank angle (left arm up at ride phase 0, turning forward); pedals at bb + crank x (sin, +-pedal_y, cos) of each '
                                        'arm angle; all scaled by bodies[].bike.scale x the agent stature scale'),
                    bodies=bodies_out, outfits=outfits, props=prop_records, elapsed_s=round(time.time() - t0, 1))
    (OUT / 'bake_manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    print('CROWD4_BAKE_DONE', len(outfits), 'outfits', NF, 'frames', 'H', H, round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
