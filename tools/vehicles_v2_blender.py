"""MIT. Blender 5.0 headless normalization of one glTF ground vehicle for traffic v2 (tools/prepare_vehicles_v2.py).

Run: blender -b --factory-startup --python-exit-code 1 -P tools/vehicles_v2_blender.py -- <job.json>

Job (written by prepare_vehicles_v2.py): gltf, out_dir, id, forward ('+X'|'-X'|'+Y'|'-Y' source forward after the glTF
importer's Y-up -> Z-up conversion), length_m (real-world reference length), body/wheel/exclude regexes, wheel_loose regex
(objects whose loose parts are searched for wheels), roles [[regex, role], ...] matched against "object|material",
material_defaults {name: role} from the glTF (glass / opaque), uv_transforms {material: [ox, oy, sx, sy, rot]}.

Output convention (identical to the existing ground catalog): metres, Z up, X forward, Y left (FBX export
axis_forward=-Y, axis_up=Z -> Unreal X forward, Y right), origin at the ground centre: assembled bounds centred in X/Y, min Z = 0.
Wheels are removed from the body: one front and one rear template wheel mesh (left side, origin at the wheel centre,
axle along Y); every wheel position is recorded with its radius, steer and mirror flags.
Roles: paint, opaque, glass, head, tail, brake, indicator, reverse, light_mixed (split by face position into head/tail), drop.
"""
import bpy
import bmesh
import json
import math
import re
import sys
from pathlib import Path
from mathutils import Matrix, Vector

job = json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text(encoding='utf-8'))
OUT = Path(job['out_dir']); OUT.mkdir(parents=True, exist_ok=True)
ID = job['id']
LAMP_ROLES = ('head', 'tail', 'brake', 'indicator', 'reverse')
log = {'warnings': []}


def meshes():
    return [o for o in bpy.context.scene.objects if o.type == 'MESH']


def bbox(objs):
    lo = Vector((1e9, 1e9, 1e9)); hi = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        for v in o.data.vertices:
            p = o.matrix_world @ v.co
            lo = Vector(map(min, lo, p)); hi = Vector(map(max, hi, p))
    return lo, hi


def base_image(m):
    if not (m and m.use_nodes):
        return None
    for n in m.node_tree.nodes:
        if n.type == 'BSDF_PRINCIPLED' and n.inputs['Base Color'].links:
            src = n.inputs['Base Color'].links[0].from_node
            while src and src.type != 'TEX_IMAGE' and src.inputs and any(i.links for i in src.inputs):
                src = next(i.links[0].from_node for i in src.inputs if i.links)
            return src.image if src and src.type == 'TEX_IMAGE' else None
    return None


def select_only(objs, active=None):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=job['gltf'])
source_tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes())

# 1. Selection (packs hold several vehicles: body regex picks one; wheels are kept when they sit under that body).
rx = lambda key: re.compile(job[key], re.I) if job.get(key) else None
body_rx, wheel_rx, excl_rx = rx('body'), rx('wheels'), rx('exclude')
cands = [o for o in meshes() if not (excl_rx and excl_rx.search(o.name))]
if job.get('exclude_mats'):   # traffic v3: drop backdrop/ground objects by material name
    xm = re.compile(job['exclude_mats'], re.I)
    cands = [o for o in cands if not (o.data.materials and all(m and xm.search(m.name) for m in o.data.materials))]
if job.get('wheel_mats'):     # traffic v3: wheel objects selected by material name (objects named Object_N in the source)
    wm = re.compile(job['wheel_mats'], re.I)
    for o in cands:
        if o.data.materials and all(m and wm.search(m.name) for m in o.data.materials):
            o.name = 'Wheel_' + o.name
    wheel_rx = re.compile('|'.join(x for x in (job.get('wheels'), r'^Wheel_') if x), re.I)
bodies = [o for o in cands if body_rx.search(o.name) and not (wheel_rx and wheel_rx.search(o.name))]
assert bodies, 'no body objects matched'
blo, bhi = bbox(bodies)
wheels_src = []
if wheel_rx:
    for o in cands:
        if o in bodies or not wheel_rx.search(o.name):
            continue
        lo, hi = bbox([o]); c = (lo + hi) / 2
        if blo.x - .3 * (bhi.x - blo.x) < c.x < bhi.x + .3 * (bhi.x - blo.x) and blo.y - .3 * (bhi.y - blo.y) < c.y < bhi.y + .3 * (bhi.y - blo.y):
            # wheel must lie within the body's footprint (expanded) - other pack members' wheels are elsewhere
            if (blo.x - .05 * (bhi.x - blo.x) <= c.x <= bhi.x + .05 * (bhi.x - blo.x)) and (blo.y - .05 * (bhi.y - blo.y) <= c.y <= bhi.y + .05 * (bhi.y - blo.y)):
                wheels_src.append(o)
keep = set(bodies) | set(wheels_src)
for o in list(bpy.context.scene.objects):
    if o.type == 'MESH' and o not in keep:
        bpy.data.objects.remove(o, do_unlink=True)
for o in keep:
    if o.data.users > 1:
        o.data = o.data.copy()
frame_yaw = 0.
if job.get('frame'):  # pack members are placed with object yaw: undo it so 'forward' is in the member's own frame
    fo = next(o for o in keep if re.search(job['frame'], o.name, re.I))
    R3 = fo.matrix_world.to_3x3().normalized()
    axes = [Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))]
    up = max(range(3), key=lambda i: abs((R3 @ axes[i]).z))
    w = R3 @ axes[[i for i in range(3) if i != up][0]]
    frame_yaw = math.degrees(math.atan2(w.y, w.x))
select_only(list(keep))
bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
for o in list(bpy.context.scene.objects):
    if o.type != 'MESH':
        bpy.data.objects.remove(o, do_unlink=True)
select_only(list(keep))
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# 2. Source forward -> +X.
yaw = {'+X': 0, '-X': 180, '+Y': -90, '-Y': 90}[job['forward']]
R = Matrix.Rotation(math.radians(yaw), 4, 'Z') @ Matrix.Rotation(math.radians(-frame_yaw), 4, 'Z')
for o in keep:
    o.data.transform(R); o.data.update()

# 2b. traffic v3 two-wheelers posed with a turned handlebar: rotate the steered assembly back about the steering axis
# (through the front wheel centre, raked backward) by the front wheel's measured yaw (PCA of its rim plane).
unsteer_deg = 0.
if job.get('unsteer'):
    us = job['unsteer']; srx = re.compile(us['objects'], re.I); wrx = re.compile(us['wheel'], re.I)
    fw = [o for o in keep if wrx.search(o.name)]
    if fw:
        import numpy as np
        pts = np.array([list(o.matrix_world @ v.co) for o in fw for v in o.data.vertices])
        c = pts.mean(0); xy = pts[:, :2] - c[:2]
        w_, vec = np.linalg.eigh(xy.T @ xy); major = vec[:, int(np.argmax(w_))]
        phi = math.atan2(major[1], major[0])
        phi = (phi + math.pi / 2) % math.pi - math.pi / 2           # direction ambiguity: keep within +-90 deg of +X
        rake = math.radians(us.get('rake_deg', 25.))
        delta = math.atan(math.tan(phi) / math.cos(rake))
        axis = Vector((-math.sin(rake), 0., math.cos(rake)))
        lo_, hi_ = bbox(fw); pivot = (lo_ + hi_) / 2
        M = Matrix.Translation(pivot) @ Matrix.Rotation(-delta, 4, axis) @ Matrix.Translation(-pivot)
        for o in keep:
            if srx.search(o.name):
                o.data.transform(M); o.data.update()
        unsteer_deg = math.degrees(delta)
log['unsteer_deg'] = round(unsteer_deg, 2)

# 3. Material roles per object slot (before joins, object names still meaningful). UV transforms baked.
role_rules = [(re.compile(p, re.I), r) for p, r in job.get('roles', [])]
defaults = job.get('material_defaults', {})
copies = {}


def source_name(mat):
    if mat is None:
        return None
    if mat.name in defaults or mat.name in job.get('uv_transforms', {}):
        return mat.name
    base = re.sub(r'\.\d{3}$', '', mat.name)
    return base if base in defaults else mat.name


def role_for(obj, mat):
    key = f'{obj.name}|{mat.name if mat else ""}'
    for pattern, role in role_rules:
        if pattern.search(key):
            return role
    return defaults.get(source_name(mat), 'opaque')


uvt_done = set()
for o in keep:
    me = o.data
    tf = job.get('uv_transforms', {})
    if me.uv_layers and me.name not in uvt_done:
        uvt_done.add(me.name)
        uv = me.uv_layers[0].data
        for poly in me.polygons:
            m = me.materials[poly.material_index] if me.materials else None
            t = tf.get(source_name(m)) if m else None
            if not t:
                continue
            ox, oy, sx, sy, rot = t
            c, s = math.cos(rot), math.sin(rot)
            for li in poly.loop_indices:
                u, v = uv[li].uv; v = 1 - v  # glTF convention
                u2, v2 = u * sx, v * sy
                u3, v3 = c * u2 + s * v2 + ox, -s * u2 + c * v2 + oy
                uv[li].uv = (u3, 1 - v3)
    if o in wheels_src:
        continue
    for i, slot in enumerate(o.material_slots):
        m = slot.material
        role = role_for(o, m)
        key = (m.name if m else '__none__', role)
        if key not in copies:
            nm = (m.copy() if m else bpy.data.materials.new('none'))
            nm.name = f'{key[0]}@{role}'
            nm['tt_source'] = source_name(m) if m else ''
            nm['tt_role'] = role
            copies[key] = nm
        slot.link = 'DATA'
        o.data.materials[i] = copies[key]

# 4. Wheels: loose-part search where wheels are baked into single meshes.
split_pieces = set()
if job.get('wheel_loose'):
    lrx = re.compile(job['wheel_loose'], re.I)
    for o in [b for b in meshes() if lrx.search(b.name)]:
        before = set(meshes())
        select_only([o]); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        if job.get('weld'):   # traffic v3: triangle-soup sources (unwelded faces) are welded before the loose-part split
            bpy.ops.mesh.remove_doubles(threshold=float(job['weld']))
        bpy.ops.mesh.separate(type='LOOSE'); bpy.ops.object.mode_set(mode='OBJECT')
        split_pieces |= (set(meshes()) - before) | {o}
    wheels_src = [o for o in meshes() if o in wheels_src or o in split_pieces and wheel_rx and wheel_rx.search(o.name)]
all_objs = meshes()
glo, ghi = bbox(all_objs)
H = ghi.z - glo.z
parts = {}
for o in all_objs:
    lo, hi = bbox([o]); parts[o.name] = (o, lo, hi)


def tire_like(lo, hi):
    dx, dy, dz = hi - lo
    return dz > .08 * H and abs(dx - dz) < .15 * max(dx, dz) and dy < .9 * dz and lo.z - glo.z < .05 * H


search = list(dict.fromkeys(list(wheels_src) + list(split_pieces)))
cands_t = []
for o in search:
    _, lo, hi = parts[o.name]
    if tire_like(lo, hi):
        cands_t.append(dict(c=(lo + hi) / 2, r=max(hi.x - lo.x, hi.z - lo.z) / 2, ylo=lo.y, yhi=hi.y, parts=[o]))
# Pieces of one tyre (tread, sidewalls) share the axle centre and overlap laterally; dual tyres are laterally disjoint.
tires = []
for t in cands_t:
    for u in tires:
        r = max(t['r'], u['r'])
        if Vector((t['c'].x - u['c'].x, 0, t['c'].z - u['c'].z)).length < .35 * r and t['ylo'] < u['yhi'] + .01 and u['ylo'] < t['yhi'] + .01:
            u['parts'] += t['parts']; u['r'] = r; u['ylo'] = min(u['ylo'], t['ylo']); u['yhi'] = max(u['yhi'], t['yhi']); u['c'].y = (u['ylo'] + u['yhi']) / 2
            break
    else:
        tires.append(t)
# One wheel per axle side: dual tyres and split tyre shells of an axle end rotate together as one wheel mesh.
mid_y = (glo.y + ghi.y) / 2
merged = []
for t in sorted(tires, key=lambda t: -t['r']):
    for u in merged:
        if abs(t['c'].x - u['c'].x) < .5 * max(t['r'], u['r']) and (1 if t['c'].y > mid_y + .3 * u['r'] else -1 if t['c'].y < mid_y - .3 * u['r'] else 0) == u['side']:
            u['parts'] += t['parts']; u['r'] = max(u['r'], t['r']); break
    else:
        merged.append(dict(t, side=(1 if t['c'].y > mid_y + .3 * t['r'] else -1 if t['c'].y < mid_y - .3 * t['r'] else 0)))
tires = merged
if job.get('min_tyre_ratio') and tires:   # traffic v3: sprockets/discs are not road wheels
    rmax = max(t['r'] for t in tires); tires = [t for t in tires if t['r'] >= job['min_tyre_ratio'] * rmax]
assert len(tires) >= job.get('min_wheels', 3), f'wheel detection found {len(tires)} tyres'
for o in search:
    if any(o in t['parts'] for t in tires):
        continue
    _, lo, hi = parts[o.name]; c = (lo + hi) / 2
    size = max(hi - lo)
    best = min(tires, key=lambda t: (Vector((c.x - t['c'].x, 0, c.z - t['c'].z))).length + abs(c.y - t['c'].y))
    near = Vector((c.x - best['c'].x, 0, c.z - best['c'].z)).length < .8 * best['r'] and abs(c.y - best['c'].y) < 1.2 * best['r'] and size <= 2.1 * best['r']
    if near or (o in wheels_src and Vector((c.x - best['c'].x, 0, c.z - best['c'].z)).length < 1.5 * best['r'] and abs(c.y - best['c'].y) < 1.5 * best['r']):
        best['parts'].append(o)
    elif o in wheels_src:
        log['warnings'].append(f'wheel object {o.name} not near a tyre: kept in body')
for t in tires:  # refine centre from tyre bounds
    lo, hi = bbox(t['parts']); t['c'] = (lo + hi) / 2; t['r'] = max(hi.x - lo.x, hi.z - lo.z) / 2
wheel_objs = {o for t in tires for o in t['parts']}
body_objs = [o for o in meshes() if o not in wheel_objs]

# 5. Uniform scale to the real-world reference length; origin at the ground centre.
lo, hi = bbox(meshes())
s = job['length_m'] / (hi.x - lo.x)
S = Matrix.Scale(s, 4)
for o in meshes():
    o.data.transform(S); o.data.update()
lo, hi = bbox(meshes())
T = Matrix.Translation(Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z)))
for o in meshes():
    o.data.transform(T); o.data.update()
for t in tires:
    l2, h2 = bbox(t['parts']); t['c'] = (l2 + h2) / 2; t['r'] = max(h2.x - l2.x, h2.z - l2.z) / 2
lo, hi = bbox(meshes())

steering = dict(side='either', basis='No modelled steering wheel identified; usable for either driving side.')
if job.get('steering_from'):
    sw = [o for o in body_objs if re.search(job['steering_from'], o.name, re.I)]
    if sw:
        l2, h2 = bbox(sw); y = (l2.y + h2.y) / 2
        side = 'LHD' if y > .1 else 'RHD' if y < -.1 else 'either'
        steering = dict(side=side, basis=f'Modelled steering wheel centre y={y:+.3f} m (Y left)')

# 5b. traffic v3 rider contact anchors (FLU metres, ground-centre origin) from the normalized geometry: seat top surface
# behind the wheelbase middle, handlebar grip ends (lateral extremes at bar height, below mirror heads), floorboard
# (scooters) or footpegs (motorcycles). Recipe overrides replace individual anchors (documented per model).
rider = None
if job.get('rider'):
    import numpy as np
    rj = job['rider']
    V = np.array([list(o.matrix_world @ v.co) for o in body_objs for v in o.data.vertices])
    xf = max(t['c'].x for t in tires); xr = min(t['c'].x for t in tires); rf = max(t['r'] for t in tires if t['c'].x == xf)
    from mathutils.bvhtree import BVHTree
    trees = [BVHTree.FromObject(o, bpy.context.evaluated_depsgraph_get()) for o in body_objs]
    def top(x, y, z0=4.):
        """First surface hit straight down from z0 (meshes are in their final frame: identity object transforms)."""
        best = None
        for t_ in trees:
            h = t_.ray_cast(Vector((x, y, z0)), Vector((0, 0, -1)))
            if h[0] is not None and (best is None or h[0].z > best):
                best = h[0].z
        return best
    def top_profile(ys, x0, x1, z0=4., step=.02):
        out = []
        for x in np.arange(x0, x1, step):
            zs_ = [z for z in (top(x + step / 2, y_, z0) for y_ in ys) if z is not None]
            if len(zs_) == len(ys):
                out.append((x + step / 2, float(np.median(zs_))))
        return out
    prof = top_profile((-.06, 0., .06), xr + .05 * (xf - xr), xr + rj.get('seat_max_frac', .62) * (xf - xr))
    zs = max(z for _, z in prof)
    seat_bins = [x for x, z in prof if z >= zs - .06]
    x_front = max(seat_bins); x_back = min(seat_bins)
    sx = rj['seat_x'] if 'seat_x' in rj else max(x_back + .05, x_front - rj.get('seat_from_front_m', .2))
    sz = top(sx, 0.) or zs
    anchors = {'seat': [sx, 0., sz]}
    for side, sgn in (('left', 1), ('right', -1)):
        m = (V[:, 0] > (xr + xf) / 2) & (V[:, 2] > sz + .08) & (V[:, 2] < sz + rj.get('bar_max_above_seat_m', .3)) & (sgn * V[:, 1] > .18) & (sgn * V[:, 1] < .5)
        if m.any():
            P = V[m]; k = int(np.argmax(sgn * P[:, 1]))
            near = P[np.linalg.norm(P - P[k], axis=1) < .05]
            g = near.mean(0); g[1] -= sgn * .05                       # hand ~5 cm inboard of the bar end
            anchors[side + '_grip'] = [float(g[0]), float(g[1]), float(g[2])]
        else:
            log['warnings'].append('rider grip not found: ' + side)
    if rj.get('kind') == 'scooter':
        # floorboard: rays from just below the seat (handlebar/leg shield above are skipped), lowest flat stretch
        fprof = top_profile((-.13, .13), sx + .12, xf - rf - .02, z0=sz - .05)
        fz = min(z for _, z in fprof) if fprof else .3
        cand = [x for x, z in fprof if z <= fz + .03]
        fx = float(np.mean(cand)) if cand else sx + .3
        for side, sgn in (('left', 1), ('right', -1)):
            anchors[side + '_foot'] = [fx, sgn * .13, fz]
    else:
        for side, sgn in (('left', 1), ('right', -1)):
            m = (sgn * V[:, 1] > .1) & (sgn * V[:, 1] < .32) & (V[:, 2] > .18) & (V[:, 2] < .5) & (np.abs(V[:, 0] - (sx + .05)) < .3)
            if m.any():
                P = V[m]; k = int(np.argmax(sgn * P[:, 1])); p = P[k]
                anchors[side + '_foot'] = [float(p[0]), float(sgn * max(.14, sgn * p[1] - .03)), float(p[2] + .02)]
            else:
                anchors[side + '_foot'] = [sx + .05, sgn * .18, .32]; log['warnings'].append('footpeg not found: ' + side)
    for k_, v_ in (rj.get('overrides') or {}).items():
        anchors[k_] = list(v_)
    rider = dict(kind=rj.get('kind', 'motorcycle'), anchors_flu_m={k_: [round(float(x), 4) for x in v_] for k_, v_ in anchors.items()},
                 torso_lean_deg=rj.get('torso_lean_deg', 12.), overrides=sorted((rj.get('overrides') or {}).keys()),
                 basis='Automatic from normalized geometry: seat = top surface behind the wheelbase middle (front of the seat minus '
                       'seat_from_front_m), grips = lateral bar ends at bar height (5 cm inboard), feet = floorboard minimum (scooter) or '
                       'lateral footpeg extremes (motorcycle); recipe overrides listed.')

# 6. Body join, light splits, dropped faces.
select_only(body_objs, body_objs[0]); bpy.ops.object.join()
body = bpy.context.view_layer.objects.active; body.name = ID + '_Body'; body.data.name = ID + '_Body'
mats = list(body.data.materials)
mixed = [i for i, m in enumerate(mats) if m and m.get('tt_role') == 'light_mixed']
if mixed:
    extra = {}
    for i in mixed:
        for side in ('head', 'tail'):
            m = mats[i].copy(); m.name = mats[i].name.replace('@light_mixed', '@' + side); m['tt_role'] = side
            body.data.materials.append(m); extra[(i, side)] = len(body.data.materials) - 1
    for p in body.data.polygons:
        if p.material_index in mixed:
            p.material_index = extra[(p.material_index, 'head' if p.center.x > 0 else 'tail')]
drop = {i for i, m in enumerate(body.data.materials) if m and m.get('tt_role') == 'drop'}
if drop:
    bm = bmesh.new(); bm.from_mesh(body.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in drop], context='FACES')
    bm.to_mesh(body.data); bm.free()
# Lamps painted into a texture atlas: classify small faces at the vehicle ends by their texel colour.
scan = set(job.get('lamp_scan', []))
lamp_scan_counts = {}
if scan and body.data.uv_layers:
    import numpy as np
    uvl = body.data.uv_layers[0].data
    L = hi.x - lo.x
    new_slots = {}
    for k, m in enumerate(list(body.data.materials)):
        if not m or m.get('tt_source') not in scan:
            continue
        img = base_image(m)
        if img is None:
            continue
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32); img.pixels.foreach_get(px); px = px.reshape(h, w, 4)
        for p in body.data.polygons:
            if p.material_index != k or p.area > .25:
                continue
            x, z = p.center.x, p.center.z
            front, rear = x > hi.x - .1 * L, x < lo.x + .1 * L
            if not (front or rear) or not (.2 < z < min(2.2, .6 * (hi.z - lo.z) + .4)):
                continue
            u = sum(uvl[li].uv[0] for li in p.loop_indices) / len(p.loop_indices) % 1.
            v = sum(uvl[li].uv[1] for li in p.loop_indices) / len(p.loop_indices) % 1.
            r, g, b, _ = px[min(h - 1, int(v * h)), min(w - 1, int(u * w))]
            role = None
            nx = p.normal.x
            if rear and nx < -.3 and r > .5 and g < .3 and b < .3 and r - g > .3:
                role = 'tail'
            elif abs(nx) > .3 and p.area < .03 and r > .7 and .3 < g < .65 and b < .25:
                role = 'indicator'
            elif front and nx > .5 and p.area < .03 and min(r, g, b) > .75:
                role = 'head'
            if role:
                if (k, role) not in new_slots:
                    nm = m.copy(); nm.name = m.name.split('@')[0] + '@' + role; nm['tt_role'] = role
                    body.data.materials.append(nm); new_slots[(k, role)] = len(body.data.materials) - 1
                p.material_index = new_slots[(k, role)]
                lamp_scan_counts[role] = lamp_scan_counts.get(role, 0) + 1
    log['lamp_scan'] = lamp_scan_counts
# remove unused slots
select_only([body]); bpy.ops.object.material_slot_remove_unused()
# Canonical slot names.
slots = []
for k, m in enumerate(body.data.materials):
    role = m.get('tt_role', 'opaque'); src = m.get('tt_source', '')
    faces = [p for p in body.data.polygons if p.material_index == k]
    area = sum(p.area for p in faces)
    cen = sum((p.center * p.area for p in faces), Vector()) / max(area, 1e-9)
    m.name = f'{ID}_M{k:02d}_{role}'
    slots.append(dict(name=m.name, role=role, source_material=src, faces=len(faces), area_m2=round(area, 4), centroid_m=[round(x, 3) for x in cen]))
# paint samples (face UV centroids in glTF UV convention)
uvl = body.data.uv_layers[0].data if body.data.uv_layers else None
for k, sl in enumerate(slots):
    if sl['role'] != 'paint' or uvl is None:
        continue
    samples = []
    import numpy as np
    img = base_image(body.data.materials[k]); px = None
    if img is not None and img.size[0] > 0:
        iw, ih = img.size; px = np.empty(iw * ih * 4, dtype=np.float32); img.pixels.foreach_get(px); px = px.reshape(ih, iw, 4)
    faces = [p for p in body.data.polygons if p.material_index == k]
    step = max(1, len(faces) // 20000)
    for p in faces[::step]:
        u = sum(uvl[li].uv[0] for li in p.loop_indices) / len(p.loop_indices)
        v = sum(uvl[li].uv[1] for li in p.loop_indices) / len(p.loop_indices)
        rgb = [float(x) for x in px[min(ih - 1, int(v % 1 * ih)), min(iw - 1, int(u % 1 * iw)), :3]] if px is not None else [1, 1, 1]
        samples.append([round(u, 5), round(1 - v, 5), round(p.area, 6), round(p.normal.z, 3), round(p.center.z, 3)] + [round(x, 4) for x in rgb])
    (OUT / f'paint_samples_{k:02d}.json').write_text(json.dumps(samples))
    sl['paint_samples'] = f'paint_samples_{k:02d}.json'

# 7. Wheels: positions, templates (left side), mirror/steer flags.
front_x = max(t['c'].x for t in tires)
rows = []
for t in tires:
    front = t['c'].x > front_x - .6 * t['r']
    rows.append(dict(t=t, front=front))
ys = [t['c'].y for t in tires]
centre_tol = .2
def pick(cands):
    return max(cands, key=lambda r: (r['t']['c'].y, -abs(r['t']['c'].x)))
fronts = [r for r in rows if r['front']]; rears = [r for r in rows if not r['front']]
templates = {'Front': pick(fronts)}
if rears:
    rear_x = min(r['t']['c'].x for r in rears)
    templates['Rear'] = pick([r for r in rears if r['t']['c'].x < rear_x + .6 * r['t']['r']])
wheel_files = {}
for role, r in templates.items():
    t = r['t']
    objs = [o for o in t['parts']]
    dup = []
    for o in objs:
        d = o.copy(); d.data = o.data.copy(); bpy.context.scene.collection.objects.link(d); dup.append(d)
    select_only(dup, dup[0]); bpy.ops.object.join()
    w = bpy.context.view_layer.objects.active; w.name = f'{ID}_Wheel{role}'; w.data.name = w.name
    w.data.transform(Matrix.Translation(-t['c'])); w.data.update()
    for k, m in enumerate(w.data.materials):
        if m:
            nm = m.copy(); nm['tt_source'] = source_name(m); nm['tt_role'] = 'wheel'; nm.name = f'{ID}_W{role}{k:02d}_wheel'; w.data.materials[k] = nm
    wheel_files[role] = w
wheels = []
for r in rows:
    t = r['t']; tmpl = 'Front' if r['front'] or 'Rear' not in templates else 'Rear'
    centre_side = abs(t['c'].y) < centre_tol * t['r'] * 2 and sum(1 for q in rows if abs(q['t']['c'].x - t['c'].x) < .5 * t['r']) == 1
    wheels.append(dict(template=tmpl, centre_flu_m=[round(x, 4) for x in t['c']], radius_m=round(t['r'], 4), steer=r['front'] and job.get('front_steer', True),
                       mirror=(not centre_side) and t['c'].y < 0))
wheels.sort(key=lambda w: (-w['centre_flu_m'][0], -w['centre_flu_m'][1]))

# 8. Preview render with all wheels in place (workbench, textured), then export.
sc = bpy.context.scene
sc.render.engine = 'BLENDER_WORKBENCH'; sc.display.shading.light = 'STUDIO'; sc.display.shading.color_type = 'TEXTURE'
sc.render.resolution_x, sc.render.resolution_y = 640, 400
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = 50
c = (lo + hi) / 2; size = (hi - lo).length
for k, d in enumerate([Vector((1, -.9, .45)), Vector((-1, .8, .4))]):
    cam.location = c + d.normalized() * size * 1.55
    cam.rotation_euler = (c - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = str(OUT / f'preview_{k}.png'); bpy.ops.render.render(write_still=True)
if rider:   # anchor review render: red spheres at the contact anchors, side view
    mk = bpy.data.materials.new('anchor'); mk.diffuse_color = (1, 0, 0, 1)
    for k_, p_ in rider['anchors_flu_m'].items():
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.035, location=p_); bpy.context.active_object.data.materials.append(mk)
    sc.display.shading.color_type = 'MATERIAL'
    for k, d in enumerate([Vector((0, -1, .15)), Vector((.6, -.7, .6))]):
        cam.location = c + d.normalized() * size * 1.4
        cam.rotation_euler = (c - cam.location).to_track_quat('-Z', 'Y').to_euler()
        sc.render.filepath = str(OUT / f'preview_rider_{k}.png'); bpy.ops.render.render(write_still=True)


def export(obj, path):
    select_only([obj])
    bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={'MESH'}, apply_unit_scale=True,
                             apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE',
                             use_mesh_modifiers=False, add_leaf_bones=False, bake_anim=False, path_mode='STRIP', embed_textures=False)


export(body, OUT / f'{ID}_Body.fbx')
wslots = {}
for role, w in wheel_files.items():
    export(w, OUT / f'{ID}_Wheel{role}.fbx')
    wl, wh = bbox([w])
    wslots[role] = dict(bounds_local_m=[list(wl), list(wh)], tris=sum(len(p.vertices) - 2 for p in w.data.polygons),
                        slots=[dict(name=m.name, role='wheel', source_material=m.get('tt_source', '')) for m in w.data.materials])
bl, bh = bbox([body])
report = dict(id=ID, source_tris=source_tris, scale=s, frame_yaw_deg=frame_yaw, body=dict(bounds_local_m=[list(bl), list(bh)], tris=sum(len(p.vertices) - 2 for p in body.data.polygons), slots=slots),
              assembled_bounds_flu_m=[list(lo), list(hi)], wheels=wheels, wheel_templates=wslots, warnings=log['warnings'],
              lamp_scan=log.get('lamp_scan'), steering=steering, rider=rider, unsteer_deg=log.get('unsteer_deg', 0.))
(OUT / 'blender_report.json').write_text(json.dumps(report, indent=1))
print('TT_VEHICLE_V2_DONE', ID, len(wheels), 'wheels')
