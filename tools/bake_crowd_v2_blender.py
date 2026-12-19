"""MIT. Crowd v2 pose meshes: CC0 MakeHuman bodies (women, men, elderly, children) dressed with procedural garments,
rigged to the TruthTracks 19-bone crowd rig and baked into static walk/idle pose meshes (+ procedural accessories).

Run (CPU only, no Unreal; MakeHuman data from tools/fetch_makehuman_cc0.py):
  "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" -b --factory-startup --disable-autoexec \
      --python tools/bake_crowd_v2_blender.py -- [--phases 32] [--ratio 0.4] [--bodies fa,ma] [--preview] [--preview-only]

Bodies:   tools/makehuman_macro.py morphs the CC0 base mesh with the macro targets (gender/age/muscle/weight); joints come
          from the MakeHuman joint helpers; skin weights are the MakeHuman default weights folded onto the 19 crowd bones.
Garments: per-face roles on the body (Top/Bottom/Skin/Hair/Shoes/Outer/Eye; colours are per-instance at runtime) plus
          offset shells for hair, jackets and coats and the MakeHuman skirt helper for skirts, dresses and coat skirts.
Poses:    tools/crowd_gait.py with each body's own segment lengths (slide-free stance feet), 2 strides x N phases + 5 idles;
          rain outfits keep the right forearm raised (umbrella). Attachment frames (head/chest/pelvis/right hand) are recorded
          per pose so runtime accessories (hats, bags, backpacks, umbrellas) follow the baked body.
Output:   Saved/AssetStaging/crowd_v2/<body>_<outfit>/<pose>.fbx, accessories/*.fbx, bake_manifest.json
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
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import crowd_gait  # noqa: E402
import makehuman_macro as mh  # noqa: E402

OUT = ROOT / 'Saved/AssetStaging/crowd_v2'
ROLES = ('Top', 'Bottom', 'Skin', 'Hair', 'Shoes', 'Outer', 'Eye')
STRIDES = {'slow': 1.15, 'brisk': 1.38}  # at the v1 1.75 m reference body; scaled by each body's leg length
TWIST_DEG = {'upperarm': 0., 'forearm': 0., 'hand': 0.}
# Garment clo (insulation) values drive the runtime climate mix; 'rain' outfits are only used while it rains.
BODIES = {
    'fa': dict(sex='female', age='adult', macro=(0., .5, .5, .5), outfits={
        'tee_trousers': dict(top='tee', bottom='trousers', hair='long', clo=.5),
        'dress': dict(top='tee', bottom='dress', hair='long', clo=.4),
        'blouse_skirt': dict(top='long', bottom='skirt', hair='short', clo=.6),
        'jacket': dict(top='long', bottom='trousers', outer='jacket', hair='long', clo=.95),
        'coat_rain': dict(top='long', bottom='trousers', outer='coat', hair='long', clo=1.25, hold='right', rain=True)}),
    'ma': dict(sex='male', age='adult', macro=(1., .5, .5, .5), outfits={
        'tee_trousers': dict(top='tee', bottom='trousers', hair='short', clo=.5),
        'tee_shorts': dict(top='tee', bottom='shorts', hair='short', clo=.3),
        'shirt': dict(top='long', bottom='trousers', hair='short', clo=.65),
        'jacket': dict(top='long', bottom='trousers', outer='jacket', hair='short', clo=.95),
        'coat_rain': dict(top='long', bottom='trousers', outer='coat', hair='short', clo=1.25, hold='right', rain=True)}),
    'fo': dict(sex='female', age='elderly', macro=(0., .86, .42, .62), outfits={
        'blouse_trousers': dict(top='long', bottom='trousers', hair='short', clo=.65),
        'cardigan_skirt': dict(top='long', bottom='skirt', outer='jacket', hair='short', clo=.85),
        'coat': dict(top='long', bottom='trousers', outer='coat', hair='short', clo=1.25),
        'coat_rain': dict(top='long', bottom='trousers', outer='coat', hair='short', clo=1.25, hold='right', rain=True)}),
    'mo': dict(sex='male', age='elderly', macro=(1., .86, .45, .62), outfits={
        'shirt': dict(top='long', bottom='trousers', hair='short', clo=.65),
        'tee_trousers': dict(top='tee', bottom='trousers', hair='short', clo=.5),
        'jacket': dict(top='long', bottom='trousers', outer='jacket', hair='short', clo=.95),
        'coat_rain': dict(top='long', bottom='trousers', outer='coat', hair='short', clo=1.25, hold='right', rain=True)}),
    'fc': dict(sex='female', age='child', macro=(0., .1875, .5, .5), outfits={
        'tee_shorts': dict(top='tee', bottom='shorts', hair='long', clo=.3),
        'dress': dict(top='tee', bottom='dress', hair='long', clo=.4),
        'jacket': dict(top='long', bottom='trousers', outer='jacket', hair='long', clo=.95)}),
    'mc': dict(sex='male', age='child', macro=(1., .1875, .5, .5), outfits={
        'tee_shorts': dict(top='tee', bottom='shorts', hair='short', clo=.3),
        'tee_trousers': dict(top='tee', bottom='trousers', hair='short', clo=.5),
        'jacket': dict(top='long', bottom='trousers', outer='jacket', hair='short', clo=.95)}),
}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    out = dict(phases=32, ratio=.4, preview=False, preview_only=False, bodies=list(BODIES), twist=None, accessories_only=False)
    i = 0
    while i < len(argv):
        k = argv[i]
        if k == '--phases': out['phases'] = int(argv[i + 1]); i += 2
        elif k == '--ratio': out['ratio'] = float(argv[i + 1]); i += 2
        elif k == '--bodies': out['bodies'] = argv[i + 1].split(','); i += 2
        elif k == '--twist': out['twist'] = [float(x) for x in argv[i + 1].split(',')]; i += 2
        elif k == '--preview': out['preview'] = True; i += 1
        elif k == '--accessories-only': out['accessories_only'] = True; out['bodies'] = []; i += 1
        elif k == '--preview-only': out['preview'] = out['preview_only'] = True; i += 1
        else: raise SystemExit('unknown arg ' + k)
    return out


# ------------------------------------------------------------------------------------------------ body geometry
def vertex_normals(P, faces):
    N = np.zeros_like(P)
    for f in faces:
        a, b, c = P[f[0]], P[f[1]], P[f[2]]
        n = np.cross(b - a, c - a)
        if len(f) == 4: n = n + np.cross(c - a, P[f[3]] - a)
        N[f] += n
    L = np.linalg.norm(N, axis=1); L[L < 1e-12] = 1
    return N / L[:, None]


class Body:
    def __init__(self, key, spec):
        self.key = key; self.spec = spec
        V = mh.morph(*spec['macro'])
        self.j, self.rest, floor, self.height = mh.landmarks(V)
        _, self.faces, self.groups = mh.base()
        self.P = mh.to_bake_frame(V, floor)
        self.W = WEIGHTS
        self.dom = [max(w.items(), key=lambda kv: kv[1])[0] if w else 'spine' for w in self.W]
        body_faces = [f for f, g in zip(self.faces, self.groups) if g == 'body']
        # Garments are never transparent: smooth the nipple/areola relief under tops (Laplacian on MakeHuman breast weights).
        nbr = {}
        for f in body_faces:
            for x in range(len(f)): nbr.setdefault(f[x], set()).update((f[x - 1], f[(x + 1) % len(f)]))
        soft = sorted({i for b in ('breast.L', 'breast.R') for i, w in mh.weights()[b] if w > .02 and i in nbr})
        for _ in range(6):
            Q = self.P.copy()
            for i in soft: Q[i] = .5 * self.P[i] + .5 * self.P[list(nbr[i])].mean(0)
            self.P = Q
        self.N = vertex_normals(self.P, body_faces)
        self.k = (self.rest['thigh'] + self.rest['shin']) / (crowd_gait.REST['thigh'] + crowd_gait.REST['shin'])
        j = self.j; r = self.rest
        self.z_belt = r['pelvis_z'] + .07 * self.k
        self.z_knee = (j['knee_left'][2] + j['knee_right'][2]) / 2
        # Head geometry for the hair cap and hats.
        hv = np.array([i for i, d in enumerate(self.dom) if d == 'head' and self.groups_of_vertex_body(i)])
        H = self.P[hv]
        self.head_centre = np.array([float(np.median(H[:, 0])), 0., (r['head_z'] + self.height) / 2])
        top = H[H[:, 2] > self.head_centre[2]]
        self.head_radius = float(np.percentile(np.hypot(top[:, 0] - self.head_centre[0], top[:, 1]), 95))
        torso = self.P[(np.array(self.dom) == 'spine') & (np.abs(self.P[:, 2] - (r['pelvis_z'] + .6 * (r['neck_z'] - r['pelvis_z']))) < .04 * self.k)]
        self.back_depth = float(-torso[:, 0].min()) if len(torso) else .12 * self.k
        self.hip_half_width = float(np.abs(self.P[(np.abs(self.P[:, 2] - r['hip_z']) < .03 * self.k) & np.isin(np.array(self.dom), ['pelvis', 'thigh_left', 'thigh_right']), 1]).max())

    def groups_of_vertex_body(self, i):
        return i < len(BODY_MASK) and BODY_MASK[i]

    def along(self, i, a, b):
        A, B = self.j[a], self.j[b]; d = B - A
        return float(np.dot(self.P[i] - A, d) / max(1e-9, np.dot(d, d)))

    def role(self, i, o):
        d = self.dom[i]; z = self.P[i, 2]; r = self.rest
        side = 'left' if d.endswith('left') else 'right'
        if d in ('head',): return 'Skin'
        if d == 'neck': return 'Top' if z < r['neck_z'] - .025 * self.k else 'Skin'
        if d.startswith('foot') or (d.startswith('shin') and z < r['ankle_h'] + .03 * self.k): return 'Shoes'
        if d.startswith('hand'): return 'Skin'
        if d.startswith('upperarm'):
            return 'Top' if o['top'] == 'long' or self.along(i, 'shoulder_' + side, 'elbow_' + side) < .42 else 'Skin'
        if d.startswith('forearm'):
            return 'Top' if o['top'] == 'long' and self.along(i, 'elbow_' + side, 'hand_' + side) < .93 else 'Skin'
        if d.startswith('thigh') or d.startswith('shin'):
            if o['bottom'] == 'trousers': return 'Bottom'
            if o['bottom'] == 'shorts': return 'Bottom' if z > self.z_knee + .38 * (r['hip_z'] - self.z_knee) else 'Skin'
            return 'Skin' if z < r['hip_z'] - .05 * self.k else ('Top' if o['bottom'] == 'dress' else 'Bottom')
        # pelvis / spine / clavicle
        if z >= self.z_belt: return 'Top'
        return 'Top' if o['bottom'] == 'dress' else 'Bottom'

    def hair_vertex(self, i, style):
        if self.dom[i] != 'head' or not BODY_MASK[i]: return False
        d = self.P[i] - self.head_centre; n = np.linalg.norm(d)
        if n < 1e-6: return False
        front = d[0] / n; elev = d[2] / n
        thr = (.0 if style == 'short' else -.02) + .55 * max(0., front) - (.5 if style == 'long' else .45) * max(0., -front)
        return elev > thr


def build_outfit_mesh(body, okey, o):
    """Rigged outfit object: body faces with roles + garment shells, vertex groups from crowd weights."""
    P, N, W = body.P, body.N, body.W
    verts = []; vmap = {}; vweights = []; faces = []; mats = []
    def vid(i, layer=0, offset=0.):
        key = (i, layer)
        if key not in vmap:
            vmap[key] = len(verts); verts.append(tuple(P[i] + N[i] * offset)); vweights.append(W[i])
        return vmap[key]
    roles_face = []
    for f, g in zip(body.faces, body.groups):
        if g == 'body':
            rs = [body.role(i, o) for i in f]
            # Majority role; ties resolved toward the garment (covers hems).
            role = max(set(rs), key=lambda r: (rs.count(r), r != 'Skin'))
            faces.append([vid(i) for i in f]); mats.append(ROLES.index(role)); roles_face.append((f, role))
        elif g in ('helper-l-eye', 'helper-r-eye'):
            faces.append([vid(i) for i in f]); mats.append(ROLES.index('Eye'))
    k = body.k
    # Hair cap shell.
    hair_off = (.011 if o['hair'] == 'short' else .016) * k
    for f, role in roles_face:
        if all(body.hair_vertex(i, o['hair']) for i in f):
            faces.append([vid(i, 1, hair_off) for i in f]); mats.append(ROLES.index('Hair'))
    # Long hair: hang a curtain from the back/side rim of the cap down to the shoulders.
    if o['hair'] == 'long':
        rim = {}
        for f, role in roles_face:
            inside = [body.hair_vertex(i, 'long') for i in f]
            if any(inside) and not all(inside):
                for i, ok in zip(f, inside):
                    if ok and P[i, 0] < body.head_centre[0] - .01 * k: rim[i] = True
        # Curtain: for each rim vertex, a column of vertices dropping to shoulder height, following the head/neck outline.
        rim_ids = sorted(rim, key=lambda i: math.atan2(P[i, 1], -(P[i, 0] - body.head_centre[0])))
        z_end = body.rest['shoulder_z'] - .02 * k
        cols = []
        for i in rim_ids:
            top = P[i] + N[i] * hair_off; col = [top]
            steps = 5
            for s in range(1, steps + 1):
                t = s / steps; z = top[2] + (z_end - top[2]) * t
                radial = np.array([top[0] - body.head_centre[0], top[1], 0.]); rn = np.linalg.norm(radial) or 1
                spread = (1 + .25 * t) * rn
                xy = np.array([body.head_centre[0], 0.]) + radial[:2] / rn * spread
                col.append(np.array([xy[0] - .02 * k * t, xy[1], z]))
            cols.append(col)
        base_idx = []
        for col, i in zip(cols, rim_ids):
            ids = []
            for s, p in enumerate(col):
                ids.append(len(verts)); verts.append(tuple(p))
                wgt = W[i] if s == 0 else ({'head': .5, 'neck': .5} if s < 3 else {'neck': .5, 'spine': .5})
                vweights.append(wgt)
            base_idx.append(ids)
        for a in range(len(base_idx) - 1):
            A, B = base_idx[a], base_idx[a + 1]
            if np.linalg.norm(P[rim_ids[a]] - P[rim_ids[a + 1]]) > .05 * k: continue
            for s in range(len(A) - 1):
                faces.append([A[s], A[s + 1], B[s + 1], B[s]]); mats.append(ROLES.index('Hair'))
    # Jacket / coat upper shell over the Top region (sleeves to the wrist), offset outward.
    if o.get('outer'):
        off = (.013 if o['outer'] == 'jacket' else .018) * k
        hem = body.z_belt - (.13 if o['outer'] == 'jacket' else .05) * k
        for f, role in roles_face:
            ok = True
            for i in f:
                d = body.dom[i]; z = P[i, 2]
                side = 'left' if d.endswith('left') else 'right'
                if d in ('head', 'hand_left', 'hand_right') or d.startswith('foot') or d.startswith('shin'): ok = False; break
                if d == 'neck' and z > body.rest['neck_z'] - .01 * k: ok = False; break
                if d.startswith('forearm') and body.along(i, 'elbow_' + side, 'hand_' + side) > .95: ok = False; break
                if (d.startswith('thigh') or d == 'pelvis') and z < hem: ok = False; break
            if ok: faces.append([vid(i, 2, off) for i in f]); mats.append(ROLES.index('Outer'))
    # Skirt / dress / coat skirt from the MakeHuman skirt helper (weighted to legs/pelvis by MakeHuman).
    skirt = None
    if o['bottom'] in ('skirt', 'dress'): skirt = ('Bottom' if o['bottom'] == 'skirt' else 'Top', body.z_belt + .02 * k, body.z_knee - (.0 if o['bottom'] == 'skirt' else .06) * k, .004 * k)
    if o.get('outer') == 'coat': skirt = ('Outer', body.z_belt, body.z_knee - .04 * k, .022 * k)
    if skirt:
        role, ztop, zbot, off = skirt
        sk = [(f) for f, g in zip(body.faces, body.groups) if g == 'helper-skirt']
        SN = vertex_normals(P, sk)
        for f in sk:
            zs = P[f, 2]
            if zs.min() < zbot or zs.max() > ztop: continue
            ids = []
            for i in f:
                key = (i, 3)
                if key not in vmap:
                    vmap[key] = len(verts); verts.append(tuple(P[i] + SN[i] * off)); vweights.append(W[i])
                ids.append(vmap[key])
            faces.append(ids); mats.append(ROLES.index(role))
    mesh = bpy.data.meshes.new(f'Crowd_{body.key}_{okey}')
    mesh.from_pydata(verts, [], faces)
    for r in ROLES:
        m = bpy.data.materials.get(r) or bpy.data.materials.new(r); mesh.materials.append(m)
    for poly, m in zip(mesh.polygons, mats): poly.material_index = m
    mesh.validate(); mesh.update()
    obj = bpy.data.objects.new(mesh.name, mesh); bpy.context.collection.objects.link(obj)
    groups = {}
    for vi, w in enumerate(vweights):
        for bname, val in w.items():
            if bname not in groups: groups[bname] = obj.vertex_groups.new(name=bname)
            groups[bname].add([vi], val, 'REPLACE')
    return obj


def make_rig(body):
    j, r, k = body.j, body.rest, body.k
    up = Vector((0, 0, 1))
    V = lambda a: Vector(tuple(float(x) for x in a))
    specs = [('root', V((j['pelvis'][0], 0, 0)), V((j['pelvis'][0], 0, .15 * k)), None),
             ('pelvis', V(j['pelvis']), V(j['pelvis']) + up * .115 * k, 'root'),
             ('spine', V(j['pelvis']), V(j['neck']), 'pelvis'),
             ('neck', V(j['neck']), V(j['head']), 'spine'),
             ('head', V(j['head']), V(j['head']) + up * (body.height - r['head_z']) * .8, 'neck')]
    for s in ('left', 'right'):
        hand = V(j['hand_' + s]); tip = V(j['hand_tip_' + s])
        toe = V(j['toe_' + s]); ankle = V(j['ankle_' + s])
        specs += [('clavicle_' + s, V(j['clavicle_' + s]), V(j['shoulder_' + s]), 'spine'),
                  ('upperarm_' + s, V(j['shoulder_' + s]), V(j['elbow_' + s]), 'clavicle_' + s),
                  ('forearm_' + s, V(j['elbow_' + s]), hand, 'upperarm_' + s),
                  ('hand_' + s, hand, hand + (tip - hand) * .5, 'forearm_' + s),
                  ('thigh_' + s, V(j['hip_' + s]), V(j['knee_' + s]), 'pelvis'),
                  ('shin_' + s, V(j['knee_' + s]), ankle, 'thigh_' + s),
                  ('foot_' + s, ankle, Vector((toe.x, toe.y, max(toe.z, .02 * k))), 'shin_' + s)]
    arm = bpy.data.armatures.new('CrowdRig_' + body.key); rig = bpy.data.objects.new('CrowdRig_' + body.key, arm)
    bpy.context.collection.objects.link(rig); bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for name, head, tail, parent in specs:
        b = arm.edit_bones.new(name); b.head = head; b.tail = tail; b.roll = 0.; b.use_deform = name != 'root'; b.inherit_scale = 'NONE'
        if parent: b.parent = arm.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def targets(rig, body, pose):
    j = {k: Vector(v) for k, v in pose['joints_enu_m'].items()}
    up = (j['head'] - j['neck']).normalized()
    fwd = Vector((up.z, 0, -up.x)).normalized() if abs(up.x) > 1e-6 else Vector((1, 0, 0))
    floor = min(j['ankle_left'].z, j['ankle_right'].z) - body.rest['ankle_h']
    L = lambda n: rig.data.bones[n].length
    rj = body.j
    t = {'root': (Vector((j['pelvis'].x, j['pelvis'].y, floor)), None),
         'pelvis': (j['pelvis'], j['pelvis'] + up * L('pelvis')),
         'spine': (j['pelvis'], j['neck']), 'neck': (j['neck'], j['head']),
         'head': (j['head'], j['head'] + up * L('head'))}
    for side in ('left', 'right'):
        dz = rj['neck'][2] - rj['clavicle_' + side][2]; dx = rj['clavicle_' + side][0] - rj['neck'][0]; dy = rj['clavicle_' + side][1]
        t['clavicle_' + side] = (j['neck'] - up * dz + fwd * dx + Vector((0, dy, 0)), j['shoulder_' + side])
        t['upperarm_' + side] = (j['shoulder_' + side], j['elbow_' + side])
        t['forearm_' + side] = (j['elbow_' + side], j['hand_' + side])
        d = (j['hand_' + side] - j['elbow_' + side]).normalized()
        t['hand_' + side] = (j['hand_' + side], j['hand_' + side] + d * L('hand_' + side))
        t['thigh_' + side] = (j['hip_' + side], j['knee_' + side])
        t['shin_' + side] = (j['knee_' + side], j['ankle_' + side])
        f = Vector(pose['feet'][side]['forward']).normalized()
        flat = Vector((f.x, f.y, 0)).normalized(); lateral = Vector((0, 0, 1)).cross(flat).normalized(); n = f.cross(lateral).normalized()
        rest_foot = rig.data.bones['foot_' + side]; drop = rest_foot.head_local.z - rest_foot.tail_local.z
        horiz = math.sqrt(max(1e-6, rest_foot.length ** 2 - drop ** 2))
        t['foot_' + side] = (j['ankle_' + side], j['ankle_' + side] + f * horiz - n * drop)
    return t


def set_pose(rig, body, pose):
    tg = targets(rig, body, pose)
    for bone in rig.data.bones:  # parents first (creation order)
        head, tail = tg[bone.name]
        if tail is None: matrix = Matrix.Translation(head)
        else:
            rest = (bone.tail_local - bone.head_local).normalized(); direction = (tail - head).normalized()
            rotation = rest.rotation_difference(direction).to_matrix().to_4x4() @ bone.matrix_local.to_quaternion().to_matrix().to_4x4()
            twist = TWIST_DEG.get(bone.name.rsplit('_', 1)[0], 0.) * (1 if bone.name.endswith('_left') else -1)
            if twist: rotation = Matrix.Rotation(math.radians(twist), 4, direction) @ rotation
            scale = Matrix.Diagonal((1., (tail - head).length / bone.length, 1., 1.))
            matrix = Matrix.Translation(head) @ rotation @ scale
        rig.pose.bones[bone.name].matrix = matrix
        bpy.context.view_layer.update()


def frames(rig, body):
    """Attachment frames (bake frame, metres): position, forward, up for head/chest/pelvis; right hand position."""
    pb = rig.pose.bones; out = {}
    def fr(name, pos):
        m = pb[name].matrix; up = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
        f = Vector((1, 0, 0)); f = (f - up * f.dot(up)).normalized()
        return [round(x, 5) for x in (*pos, *f, *up)]
    out['head'] = fr('head', pb['head'].head)
    sp = pb['spine']; chest = sp.head.lerp(sp.tail, .62); out['chest'] = fr('spine', chest)
    out['pelvis'] = fr('pelvis', pb['pelvis'].head)
    out['hand_right'] = [round(x, 5) for x in (*pb['hand_right'].head, *pb['hand_right'].tail)]
    return out


def bake(obj, path, ratio):
    dg = bpy.context.evaluated_depsgraph_get()
    data = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), preserve_all_data_layers=False, depsgraph=dg)
    baked = bpy.data.objects.new(path.stem, data); bpy.context.collection.objects.link(baked)
    bpy.ops.object.select_all(action='DESELECT'); baked.select_set(True); bpy.context.view_layer.objects.active = baked
    if ratio < 1:
        dec = baked.modifiers.new('Decimate', 'DECIMATE'); dec.ratio = ratio; dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec.name)
    for p in baked.data.polygons: p.use_smooth = True
    vs = np.array([v.co[:] for v in baked.data.vertices])
    stats = dict(triangles=sum(len(p.vertices) - 2 for p in baked.data.polygons), vertices=len(vs),
                 min=[round(float(x), 4) for x in vs.min(0)], max=[round(float(x), 4) for x in vs.max(0)])
    assert np.isfinite(vs).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                             apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                             path_mode='STRIP', use_mesh_modifiers=False, add_leaf_bones=False, bake_anim=False)
    bpy.data.objects.remove(baked); bpy.data.meshes.remove(data)
    return stats


# ------------------------------------------------------------------------------------------------ accessories (original CC0)
def accessory_meshes():
    """Procedural accessories in their attachment frames (metres, +x forward, +z up). Slots: Accessory (main), Trim."""
    def obj_from(name, build):
        bm = bmesh.new(); build(bm)
        me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
        for r in ('Accessory', 'Trim'): me.materials.append(bpy.data.materials.get(r) or bpy.data.materials.new(r))
        o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); return o
    def sphere_cap(bm, r, z0, squash, mat, rings=8, segs=24, z_scale=1.):
        geo = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings * 2, radius=r)
        vs = geo['verts']
        for v in vs:
            v.co.z *= z_scale
        drop = [v for v in vs if v.co.z < -1e-4]
        bmesh.ops.delete(bm, geom=drop, context='VERTS')
        for v in bm.verts:
            if v.select or True: pass
        for v in bm.verts: v.co.z += z0
        for f in bm.faces: f.material_index = mat
    def cap(bm):  # baseball cap: crown + peak
        sphere_cap(bm, 1., 0., 1., 0, z_scale=.62)
        peak = bmesh.ops.create_circle(bm, cap_ends=True, segments=16, radius=.75)
        for v in peak['verts']: v.co.x = v.co.x * .9 + .62; v.co.y *= .95; v.co.z = .02 - .05 * max(0., v.co.x - .62)
        for f in bm.faces:
            if f.material_index == 0 and all(v.co.z < .05 and v.co.x > .5 for v in f.verts): f.material_index = 1
    def beanie(bm):
        sphere_cap(bm, 1.04, -.08, 1., 0, z_scale=.85)
        for f in bm.faces:
            if all(v.co.z < .12 for v in f.verts): f.material_index = 1
    def sunhat(bm):
        sphere_cap(bm, 1.02, 0., 1., 0, z_scale=.7)
        brim = bmesh.ops.create_circle(bm, cap_ends=True, segments=32, radius=1.9)
        for v in brim['verts']: v.co.z = -.02 - .08 * (v.co.length / 1.9) ** 2
        for f in bm.faces:
            if all(v.co.z < .03 for v in f.verts): f.material_index = 1
    def backpack(bm):
        bmesh.ops.create_cube(bm, size=1.)
        for v in bm.verts: v.co.x *= .13; v.co.y *= .3; v.co.z *= .4; v.co.z -= .02
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=.035, segments=2, affect='EDGES')
        for f in bm.faces: f.material_index = 0
    def bag(bm):
        bmesh.ops.create_cube(bm, size=1.)
        for v in bm.verts: v.co.x *= .26; v.co.y *= .07; v.co.z *= .2
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=.02, segments=2, affect='EDGES')
        strap = bmesh.ops.create_cube(bm, size=1.)
        for v in strap['verts']: v.co.x *= .025; v.co.y = v.co.y * .01 + (.04 if v.co.z > 0 else 0.); v.co.z = v.co.z * .42 + .3
        for f in bm.faces: f.material_index = 1 if all(v.co.z > .11 for v in f.verts) else 0
    def umbrella(bm):
        sphere_cap(bm, .52, .78, 1., 0, rings=6, segs=16, z_scale=.42)
        shaft = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=.008, radius2=.008, depth=.95)
        for v in shaft['verts']: v.co.z += .505
        handle = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=.016, radius2=.016, depth=.13)
        for v in handle['verts']: v.co.z += .0
        for f in bm.faces: f.material_index = 1 if all(v.co.z < .77 for v in f.verts) else 0
    return {'hat_cap': obj_from('hat_cap', cap), 'hat_beanie': obj_from('hat_beanie', beanie), 'hat_sun': obj_from('hat_sun', sunhat),
            'backpack': obj_from('backpack', backpack), 'shoulder_bag': obj_from('shoulder_bag', bag), 'umbrella': obj_from('umbrella', umbrella)}


ACCESSORY_INFO = {
    'hat_cap': dict(frame='head', unit='head_radius', note='baseball cap, unit radius scaled by head radius'),
    'hat_beanie': dict(frame='head', unit='head_radius', note='knit beanie'),
    'hat_sun': dict(frame='head', unit='head_radius', note='wide-brim sun hat'),
    'backpack': dict(frame='chest', unit='metres', note='origin at pack centre; placed behind the back'),
    'shoulder_bag': dict(frame='pelvis', unit='metres', note='hangs at the right hip'),
    'umbrella': dict(frame='hand_right', unit='metres', note='shaft through the raised right hand, canopy above'),
}


def render_preview(objs, path, rig_poses=None):
    scene = bpy.context.scene; scene.render.engine = 'CYCLES'; scene.cycles.device = 'CPU'; scene.cycles.samples = 16
    n = max(1, len(objs)); width = n * .62 + .6
    scene.render.resolution_x = int(min(7000, n * 150)); scene.render.resolution_y = int(scene.render.resolution_x * 2.1 / width); scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new('W'); scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.55, .58, .62, 1)
    cols = {'Top': (.55, .12, .1), 'Bottom': (.08, .1, .25), 'Skin': (.62, .44, .34), 'Hair': (.05, .03, .02), 'Shoes': (.03, .03, .03),
            'Outer': (.35, .3, .2), 'Eye': (.9, .9, .9), 'Accessory': (.15, .3, .15), 'Trim': (.02, .02, .02)}
    for m in bpy.data.materials:
        if m.name in cols:
            m.use_nodes = True; m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (*cols[m.name], 1)
    x0 = min(o.location.x for o in objs); x1 = max(o.location.x for o in objs)
    bpy.ops.object.camera_add(location=((x0 + x1) / 2, -14, .95)); cam = bpy.context.object
    cam.rotation_euler = (math.radians(90), 0, 0); cam.data.type = 'ORTHO'; cam.data.ortho_scale = width; scene.camera = cam
    bpy.ops.object.light_add(type='SUN', location=(0, -3, 5)); bpy.context.object.data.energy = 3
    bpy.context.object.rotation_euler = (math.radians(40), math.radians(20), 0)
    keep = set(objs) | {cam, bpy.context.object}
    for o in bpy.data.objects: o.hide_render = o not in keep
    scene.render.filepath = str(path); bpy.ops.render.render(write_still=True)


def snapshot(obj, name, loc, yaw=0.):
    dg = bpy.context.evaluated_depsgraph_get()
    data = bpy.data.meshes.new_from_object(obj.evaluated_get(dg), depsgraph=dg)
    o = bpy.data.objects.new(name, data); bpy.context.collection.objects.link(o); o.location = loc; o.rotation_euler = (0, 0, yaw)
    return o


WEIGHTS = None
BODY_MASK = None


def main():
    global WEIGHTS, BODY_MASK
    a = args(); t0 = time.time()
    if a['twist']: TWIST_DEG.update(zip(('upperarm', 'forearm', 'hand'), a['twist']))
    assert not bpy.context.preferences.filepaths.use_scripts_auto_execute
    bpy.ops.wm.read_factory_settings(use_empty=True)
    V0, faces, groups = mh.base()
    WEIGHTS = mh.crowd_weights(len(V0))
    BODY_MASK = np.zeros(len(V0), bool)
    for f, g in zip(faces, groups):
        if g == 'body': BODY_MASK[f] = True
    poses = []
    for name, L in STRIDES.items():
        for i in range(a['phases']): poses.append((f'walk_{name}_{i:02d}', 'walk', name, L, i / a['phases'], None))
    for kind in crowd_gait.IDLE_NAMES: poses.append((f'idle_{kind}', 'idle', None, None, None, kind))
    records = []; bodies_out = {}; previews = []
    for bi, bkey in enumerate(a['bodies']):
        spec = BODIES[bkey]; body = Body(bkey, spec); rig = make_rig(body)
        stride = {n: round(L * body.k, 4) for n, L in STRIDES.items()}
        binfo = dict(sex=spec['sex'], age=spec['age'], macro=dict(zip(('gender', 'age', 'muscle', 'weight'), spec['macro'])),
                     stature_m=round(body.height, 4), strides_m=stride, rest=body.rest, leg_scale=round(body.k, 4),
                     head_radius_m=round(body.head_radius, 4), back_depth_m=round(body.back_depth, 4), hip_half_width_m=round(body.hip_half_width, 4),
                     outfits={}, frames={}, frames_hold={})
        for okey, o in spec['outfits'].items():
            obj = build_outfit_mesh(body, okey, o)
            mod = obj.modifiers.new('Armature', 'ARMATURE'); mod.object = rig; obj.parent = rig
            binfo['outfits'][okey] = {k: v for k, v in o.items()}
            if a['preview']:
                for pi, (pn, kind, sname, L, ph, idle) in enumerate([poses[0], poses[a['phases'] // 4 + a['phases']], poses[-1]]):
                    pose = crowd_gait.walk_pose(ph, stride[sname], rest=body.rest, hold=o.get('hold')) if kind == 'walk' else crowd_gait.idle_pose(idle, rest=body.rest, hold=o.get('hold'))
                    set_pose(rig, body, pose)
                    previews.append(snapshot(obj, f'prev_{bkey}_{okey}_{pi}', (len(previews) * .62 - 7.4, 0, 0), math.radians(-90) if pi == 1 else 0.))
            if a['preview_only']: obj.hide_render = True; continue
            for pn, kind, sname, L, ph, idle in poses:
                pose = crowd_gait.walk_pose(ph, stride[sname], rest=body.rest, hold=o.get('hold')) if kind == 'walk' else crowd_gait.idle_pose(idle, rest=body.rest, hold=o.get('hold'))
                set_pose(rig, body, pose)
                fr = frames(rig, body)
                (binfo['frames_hold'] if o.get('hold') else binfo['frames']).setdefault(pn, fr)
                path = OUT / f'{bkey}_{okey}' / (pn + '.fbx')
                stats = bake(obj, path, a['ratio'])
                records.append(dict(body=bkey, outfit=okey, name=pn, kind=kind, set=sname, stride_m=stride.get(sname), phase=ph, idle=idle,
                                    file=path.relative_to(ROOT).as_posix(), sha256=sha(path), **stats))
            print('CROWD2_BAKE_OUTFIT', bkey, okey, len(records), round(time.time() - t0, 1), flush=True)
            obj.hide_render = True; obj.hide_set(True)
        bodies_out[bkey] = binfo
    if a['preview']:
        render_preview(previews, OUT / 'preview_bodies.png')
        if a['preview_only']: print('CROWD2_PREVIEW', OUT / 'preview_bodies.png'); return
    acc = accessory_meshes(); acc_records = {}
    for name, o in acc.items():
        path = OUT / 'accessories' / (name + '.fbx')
        bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
        path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={'MESH'}, apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS',
                                 axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', path_mode='STRIP', use_mesh_modifiers=False, bake_anim=False)
        acc_records[name] = dict(file=path.relative_to(ROOT).as_posix(), sha256=sha(path), triangles=sum(len(p.vertices) - 2 for p in o.data.polygons), **ACCESSORY_INFO[name])
    if a['accessories_only']:
        old = json.loads((OUT / 'bake_manifest.json').read_text()); old['accessories'] = acc_records
        old['generator'] = dict(file='tools/bake_crowd_v2_blender.py', sha256=sha(Path(__file__)))
        (OUT / 'bake_manifest.json').write_text(json.dumps(old, indent=1) + chr(10), encoding='utf-8'); print('CROWD2_ACCESSORIES_DONE'); return
    src = json.loads((ROOT / 'data/assets/crowd_v2/makehuman_sources.json').read_text())
    manifest = dict(schema_version=1, model='crowd_pose_meshes_v2',
                    generator=dict(file='tools/bake_crowd_v2_blender.py', sha256=sha(Path(__file__))),
                    gait=dict(file='tools/crowd_gait.py', sha256=sha(ROOT / 'tools/crowd_gait.py')),
                    macro=dict(file='tools/makehuman_macro.py', sha256=sha(ROOT / 'tools/makehuman_macro.py')),
                    source=dict(title='MakeHuman base mesh, macro targets, default skeleton weights', license='CC0-1.0', repository=src['source'], commit=src['commit'],
                                files_manifest='data/assets/crowd_v2/makehuman_sources.json'),
                    garments_license='CC0-1.0 (original procedural geometry, this repository)',
                    phases=a['phases'], strides_m_reference=STRIDES, idle=list(crowd_gait.IDLE_NAMES), decimate_ratio=a['ratio'], roles=list(ROLES),
                    axes='Local metres +X forward, +Y left, +Z up, soles at z=0; exported FBX axis_forward=-Y axis_up=Z',
                    frames_format='head/chest/pelvis: [px,py,pz, fx,fy,fz, ux,uy,uz]; hand_right: [head xyz, tail xyz] (bake frame, metres)',
                    bodies=bodies_out, accessories=acc_records, poses=records, elapsed_s=round(time.time() - t0, 1))
    (OUT / 'bake_manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    print('CROWD2_BAKE_DONE', len(records), round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
